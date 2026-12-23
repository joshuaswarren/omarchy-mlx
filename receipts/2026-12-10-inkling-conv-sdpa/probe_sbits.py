#!/usr/bin/env python3
"""Compare decode SDPA and Inkling-2-Mini output bits between two builds.

dump OUT.json: hash the output bits of mx.fast.scaled_dot_product_attention at decode shapes (24 query heads, 8 KV
heads, head dim 128, bf16): query rows 1, 2 and 8, key lengths 1 to 2048 (one dispatch up to 256 keys, the split
route past it), with and without an additive bf16 mask and sinks; fixed seed. Then Inkling-2-Mini on the chat prompt:
the prefill logits and 24 greedy decode steps. The dump records the loaded build: mx.__version__ and the sha256 of the
packaged libmlx.so.
compare A.json B.json: print the cases and steps whose hashes differ and the counts; exit 1 if any differ. Exit 2
without comparing when both arguments name one file, a dump carries no build, or both dumps hold the same libmlx.so.
"""
import hashlib
import json
import os
import sys

REPO = "mlx-community/Inkling-2-Mini-4bit"
CHAT = "Explain why a looped transformer can reuse its core layers on every pass."


def digest(a):
    import mlx.core as mx
    import numpy as np

    view = mx.uint16 if a.dtype == mx.bfloat16 else mx.int32
    return hashlib.sha256(np.ascontiguousarray(np.array(a.view(view))).tobytes()).hexdigest()


def build():
    import mlx.core as mx

    lib = os.path.join(os.path.dirname(mx.__file__), "lib", "libmlx.so")
    with open(lib, "rb") as f:
        return {"version": mx.__version__, "libmlx": hashlib.sha256(f.read()).hexdigest()}


def ops():
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(17)
    out = {}
    hq, hkv, d = 24, 8, 128

    def bf16(*shape):
        return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(mx.bfloat16)

    for q_len in (1, 2, 8):
        for k_len in (1, 7, 31, 32, 33, 64, 100, 127, 128, 129, 200, 255, 256, 257, 300, 512, 1000, 2048):
            q, k, v = bf16(1, hq, q_len, d), bf16(1, hkv, k_len, d), bf16(1, hkv, k_len, d)
            mask = bf16(1, hq, q_len, k_len)
            sinks = bf16(hq)
            for name, kw in {"plain": {}, "mask": {"mask": mask}, "mask+sinks": {"mask": mask, "sinks": sinks}}.items():
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=d ** -0.5, **kw)
                mx.eval(o)
                out[f"q_len={q_len} k_len={k_len} {name}"] = digest(o)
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
    if os.path.samefile(pa, pb):
        print(f"refuse: both arguments name {pa}")
        return 2
    with open(pa, encoding="utf-8") as f:
        a = json.load(f)
    with open(pb, encoding="utf-8") as f:
        b = json.load(f)
    ba, bb = a.get("build"), b.get("build")
    if not ba or not bb:
        print("refuse: a dump carries no build; dump both builds again")
        return 2
    if ba["libmlx"] == bb["libmlx"]:
        print(f"refuse: both dumps come from one libmlx.so ({ba['version']}, {bb['version']})")
        return 2
    print(f"A: {ba['version']} libmlx {ba['libmlx'][:16]}; B: {bb['version']} libmlx {bb['libmlx'][:16]}")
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
        result = {"build": build(), "ops": ops(), "model": model()}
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
