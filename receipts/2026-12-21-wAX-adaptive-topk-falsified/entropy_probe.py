"""Router-entropy falsifier for adaptive MoE top-k {4,6,8} (wAX).

Runs the qwen4_exp checkpoint's SparseMoeBlock gates over a prompt set and
records the per-token Shannon entropy of the full softmax routing
distribution — the exact quantity `_adaptive_call` thresholds on
(MLX_OMARCHY_MOE_ADAPTIVE_T4=1.0 / T6=2.0 nats). One host sync at the end.

Usage: python3 entropy_probe.py <model_dir> [max_prompts]
"""
import json
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load_model, load_tokenizer
from mlx_lm.models.qwen4_exp.layers import SparseMoeBlock

MODEL = sys.argv[1]  # local checkpoint path, e.g. a qwen4_exp 4-bit dir
MAX_PROMPTS = int(sys.argv[2]) if len(sys.argv) > 2 else 48

PROMPTS = [
    "Write a Python function that merges two sorted linked lists in O(n) time.",
    "Explain the difference between TCP and UDP to a junior engineer.",
    "```rust\nfn main() {\n    let v = vec![1, 2, 3];\n    println!(\"{:?}\", v.iter().sum::<i32>());\n}\n```\nWhat does this print?",
    "Summarize the causes of the 2008 financial crisis in three paragraphs.",
    "Derive the quadratic formula starting from ax^2 + bx + c = 0.",
    "Translate to French: 'The quick brown fox jumps over the lazy dog.'",
    "List the first ten prime numbers and prove there are infinitely many primes.",
    "What is the time complexity of binary search, and why?",
    "Write a haiku about autumn rain on a tin roof.",
    "Explain how HTTPS establishes a secure connection, step by step.",
    "```sql\nSELECT department, AVG(salary) FROM employees GROUP BY department HAVING AVG(salary) > 80000 ORDER BY 2 DESC;\n```\nWhat does this query return?",
    "Describe the water cycle for a 10-year-old.",
    "Implement a LRU cache in Python with O(1) get and put.",
    "What are the trade-offs between microservices and a monolith?",
    "Compute the integral of x^2 from 0 to 1.",
    "Write a shell command to find all .log files modified in the last 24 hours.",
    "Explain what a hash collision is and how SHA-256 resists them.",
    "Draft a professional email requesting a deadline extension.",
    "What is the capital of Australia, and why is it not Sydney?",
    "```javascript\nconst f = (a, b) => a?.b ?? c;\n```\nWhat does the optional chaining do here?",
    "Describe the plot of Romeo and Juliet in two sentences.",
    "How does a transformer attention mechanism work at a high level?",
    "Write a regex that matches a valid IPv4 address.",
    "Explain the difference between process and thread on Linux.",
    "What is Moore's law, and is it still holding?",
    "Create a study plan for learning Spanish in three months.",
    "```go\npackage main\n\nimport \"fmt\"\n\nfunc main() { fmt.Println(\"hello\") }\n```\nIs this valid Go?",
    "Explain quantum entanglement without math.",
    "Write a SQL query to find duplicate emails in a users table.",
    "What are the symptoms of vitamin D deficiency?",
    "Describe how a gasoline engine converts fuel into motion.",
    "Implement debounce in JavaScript.",
    "Explain the CAP theorem with an example.",
    "Write a Python one-liner to reverse a string.",
    "What is the difference between 'their', 'there', and 'they're'?",
    "Summarize the key ideas of the theory of relativity.",
    "```python\nxs = [x*x for x in range(10) if x % 2]\n```\nWhat is xs?",
    "How do vaccines train the immune system?",
    "Explain git rebase versus git merge with a diagram in words.",
    "Write a to-do list for planning a birthday party.",
    "What is the boiling point of water at sea level, in Celsius and Fahrenheit?",
    "Describe the lifecycle of a butterfly.",
    "```c\nint f(int n) { return n <= 1 ? 1 : n * f(n-1); }\n```\nWhat does f(5) return?",
    "Explain why the sky is blue using Rayleigh scattering.",
    "Write a bedtime story about a robot who learns to paint.",
    "What are the main differences between HTTP/1.1, HTTP/2, and HTTP/3?",
]
PROMPTS = PROMPTS[:MAX_PROMPTS]


class GateProbe(nn.Module):
    """Wraps a SparseMoeBlock.gate Linear; records per-row router entropy."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.ent = []

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.inner(x)
        p = mx.softmax(logits.astype(mx.float32), axis=-1)
        h = -(p * mx.log(mx.maximum(p, 1e-30))).sum(axis=-1)
        self.ent.append(h.astype(mx.float32))
        return logits


def main() -> None:
    print(f"loading {MODEL}", flush=True)
    from pathlib import Path
    model, _ = load_model(Path(MODEL), strict=False)
    tokenizer = load_tokenizer(Path(MODEL))
    mx.eval(model.parameters())

    probes = []
    mlp_count = 0
    for layer in model.model.pipeline_layers:
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, SparseMoeBlock):
            probe = GateProbe(mlp.gate)
            mlp.gate = probe
            probes.append(probe)
            mlp_count += 1
    print(f"probed {mlp_count} SparseMoeBlock gates", flush=True)
    assert mlp_count > 0

    n_tok_total = 0
    for i, prompt in enumerate(PROMPTS):
        ids = mx.array([tokenizer.encode(prompt)])
        n_tok_total += ids.shape[1]
        _ = model(ids)
        mx.eval([p.ent[-1] for p in probes])
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{len(PROMPTS)} prompts, {n_tok_total} tokens", flush=True)

    # Concatenate per-layer entropy across all calls: each entry is (1, T)
    # for prefill; flatten to (n_calls * T,) per layer.
    per_layer = []
    for li, probe in enumerate(probes):
        h = mx.concatenate([e.reshape(-1) for e in probe.ent])
        per_layer.append(h)
    mx.eval(per_layer)

    t4, t6 = 1.0, 2.0
    out = {"model": MODEL, "prompts": len(PROMPTS), "tokens": n_tok_total,
           "layers": mlp_count, "thresholds": {"t4": t4, "t6": t6}, "layers_out": []}
    all_h = []
    for li, h in enumerate(per_layer):
        hv = h.tolist()
        all_h.extend(hv)
        k4 = sum(1 for v in hv if v <= t4)
        k6 = sum(1 for v in hv if t4 < v <= t6)
        k8 = len(hv) - k4 - k6
        out["layers_out"].append({
            "layer": li, "n": len(hv),
            "k4": k4, "k6": k6, "k8": k8,
            "mean_h": sum(hv) / len(hv),
        })
    n = len(all_h)
    k4 = sum(1 for v in all_h if v <= t4)
    k6 = sum(1 for v in all_h if t4 < v <= t6)
    k8 = n - k4 - k6
    # entropy histogram, 0.25-nat bins
    hist = [0] * 24
    for v in all_h:
        b = min(int(v / 0.25), 23)
        hist[b] += 1
    out["total"] = {"n": n, "k4": k4, "k6": k6, "k8": k8,
                    "k8_frac": k8 / n, "mean_h": sum(all_h) / n,
                    "hist_0.25nats": hist}
    print(json.dumps(out["total"], indent=2))
    print("per-layer k8 fraction (first/mid/last):",
          out["layers_out"][0]["k8"] / out["layers_out"][0]["n"],
          out["layers_out"][len(out["layers_out"]) // 2]["k8"] / out["layers_out"][len(out["layers_out"]) // 2]["n"],
          out["layers_out"][-1]["k8"] / out["layers_out"][-1]["n"])
    with open("entropy-results.json", "w") as f:
        json.dump(out, f)
    print("wrote entropy-results.json")


if __name__ == "__main__":
    main()
