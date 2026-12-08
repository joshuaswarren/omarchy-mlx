#!/usr/bin/env python3
"""LoopAhead v1 gate on Inkling-2-Mini: 64 greedy tokens per prompt from
generate_step and from loopahead_generate_step must be identical.

Prints the provenance line, the hashes of the inkling2 files in use, and one
JSON line per prompt: identity, first differing index, LoopAhead counters
(steps, early exits, drafts kept, rows rolled back) and the wall time of each
run including prefill. v1 runs the rows of a step one by one, so its time is
not a speed result.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm.utils
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.inkling2 import loopahead

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mlx_provenance import installed_provenance, provenance_line

mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")

REPO = "mlx-community/Inkling-2-Mini-4bit"
TOKENS = 64
PROMPTS = {
    "chat": ("Explain in clear technical detail how Apple Silicon unified memory, SIMD group "
             "reductions, and speculative decoding with multi-token prediction work together "
             "to speed up local LLM inference."),
    "code": ("Rewrite the following Python code so that every function has a docstring and "
             "type hints. Return the full code only.\n\n"
             "def fib(n):\n"
             "    a, b = 0, 1\n"
             "    for _ in range(n):\n"
             "        a, b = b, a + b\n"
             "    return a\n\n"
             "def merge_sort(items):\n"
             "    if len(items) <= 1:\n"
             "        return items\n"
             "    mid = len(items) // 2\n"
             "    left, right = merge_sort(items[:mid]), merge_sort(items[mid:])\n"
             "    out = []\n"
             "    while left and right:\n"
             "        out.append(left.pop(0) if left[0] <= right[0] else right.pop(0))\n"
             "    return out + left + right\n"),
    "eng": ("Describe how a grouped quantized matrix-vector kernel for a 128-expert MoE model "
            "should lay out its scales and biases for coalesced loads on a unified-memory GPU."),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if prov["verified"] != "match":
        sys.exit(f"provenance refusal: {prov.get('mismatch')}")
    ink = Path(loopahead.__file__).resolve().parent
    print("inkling2 " + " ".join(f"{f}={sha(ink / f)}" for f in
                                 ("loopahead.py", "model.py", "layers.py")), flush=True)
    model, tok = load(REPO)
    ok = True
    for name, text in PROMPTS.items():
        ids = mx.array(tok.apply_chat_template([{"role": "user", "content": text}],
                                               add_generation_prompt=True))
        t0 = time.perf_counter()
        ref = [int(y) for y, _ in generate_step(ids, model, max_tokens=TOKENS)]
        ar_s = round(time.perf_counter() - t0, 2)
        stats = {}
        t0 = time.perf_counter()
        out = list(loopahead.loopahead_generate_step(ids, model, max_tokens=TOKENS, stats=stats))
        la_s = round(time.perf_counter() - t0, 2)
        toks = [t for t, _, _ in out]
        first = next((i for i, (a, b) in enumerate(zip(ref, toks)) if a != b), None)
        same = toks == ref
        ok &= same
        print(json.dumps({"prompt": name, "prompt_tokens": ids.size, "tokens": len(toks),
                          "identical": same, "first_diff": first, **stats,
                          "generate_step_s": ar_s, "loopahead_s": la_s,
                          "ids_sha256_16": hashlib.sha256(str(ref).encode()).hexdigest()[:16]}),
              flush=True)
    print("GATE " + ("PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
