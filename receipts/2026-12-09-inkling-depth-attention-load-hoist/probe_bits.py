#!/usr/bin/env python3
"""Compare depth attention and Inkling-2-Mini output bits between two builds.

dump OUT.json: hash the output bits of depth_attention and depth_attention_norm over N in {1, 5, 33}, Q in {1, 3, 4},
K in 1..12 and norm weights (D,) bf16, (Q, D) bf16 and (D,) f32 (432 cases, fixed seed, so every build sees the same
inputs); then Inkling-2-Mini on the chat prompt: the prefill logits and 24 greedy decode steps.
compare A.json B.json: print the cases and steps whose hashes differ and the counts; exit 1 if any differ.
"""
import hashlib
import json
import sys

D = 2304
REPO = "mlx-community/Inkling-2-Mini-4bit"
CHAT = "Explain why a looped transformer can reuse its core layers on every pass."


def digest(a):
    import mlx.core as mx
    import numpy as np

    view = mx.uint16 if a.dtype == mx.bfloat16 else mx.int32
    return hashlib.sha256(np.ascontiguousarray(np.array(a.view(view))).tobytes()).hexdigest()


def ops():
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(11)
    out = {}
    for N in (1, 5, 33):
        for Q in (1, 3, 4):
            for K in range(1, 13):
                blocks = mx.array(rng.standard_normal((K, N, D)).astype(np.float32) * 3.0)
                partial = mx.array(rng.standard_normal((N, D)).astype(np.float32) * 3.0)
                queries = mx.array(rng.standard_normal((Q, D)).astype(np.float32) * 0.02)
                weights = {
                    "bf16(D)": mx.array(rng.standard_normal((D,)).astype(np.float32)).astype(mx.bfloat16),
                    "bf16(Q,D)": mx.array(rng.standard_normal((Q, D)).astype(np.float32)).astype(mx.bfloat16),
                    "f32(D)": mx.array(rng.standard_normal((D,)).astype(np.float32)),
                }
                o = mx.fast.depth_attention(blocks, partial, queries, 0.5)
                mx.eval(o)
                out[f"depth_attention N={N} Q={Q} K={K}"] = digest(o)
                for wkey, w in weights.items():
                    o = mx.fast.depth_attention_norm(blocks, partial, queries, w, 0.5, 1e-6)
                    mx.eval(o)
                    out[f"depth_attention_norm {wkey} N={N} Q={Q} K={K}"] = digest(o)
    return out


def model():
    import mlx.core as mx
    import mlx_lm.utils
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    mlx_lm.utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    m, tok = load(REPO)
    ids = tok.apply_chat_template([{"role": "user", "content": CHAT}], add_generation_prompt=True)
    cache = make_prompt_cache(m)
    logits = m(mx.array(ids)[None], cache=cache)[:, -1, :]
    mx.eval(logits)
    steps = [digest(logits)]
    toks = []
    y = mx.argmax(logits, axis=-1)
    for _ in range(24):
        toks.append(int(y.item()))
        logits = m(y[None], cache=cache)[:, -1, :]
        mx.eval(logits)
        steps.append(digest(logits))
        y = mx.argmax(logits, axis=-1)
    return {"tokens": toks, "steps": steps}


def compare(pa, pb):
    with open(pa, encoding="utf-8") as f:
        a = json.load(f)
    with open(pb, encoding="utf-8") as f:
        b = json.load(f)
    if sorted(a["ops"]) != sorted(b["ops"]) or len(a["model"]["steps"]) != len(b["model"]["steps"]):
        print("the two dumps hold different cases")
        return 1
    bad_ops = [k for k in a["ops"] if a["ops"][k] != b["ops"][k]]
    for k in bad_ops:
        print(f"DIFF {k}")
    print(f"ops: {len(bad_ops)} of {len(a['ops'])} cases differ")
    print(f"model tokens equal: {a['model']['tokens'] == b['model']['tokens']}")
    bad_steps = [i for i, (x, y) in enumerate(zip(a["model"]["steps"], b["model"]["steps"])) if x != y]
    print(f"model: {len(bad_steps)} of {len(a['model']['steps'])} logits steps differ (prefill + 24 decode steps)")
    same = not bad_ops and not bad_steps and a["model"]["tokens"] == b["model"]["tokens"]
    return 0 if same else 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "dump":
        result = {"ops": ops(), "model": model()}
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            json.dump(result, f, indent=0, sort_keys=True)
        print(f"dumped {len(result['ops'])} op cases and {len(result['model']['steps'])} logits steps")
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        return compare(sys.argv[2], sys.argv[3])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
