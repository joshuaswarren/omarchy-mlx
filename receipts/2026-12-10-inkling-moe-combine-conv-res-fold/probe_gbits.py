#!/usr/bin/env python3
"""Compare nvfp4 expert-gather and Inkling-2-Mini output bits between two builds.

dump OUT.json: hash the output bits of mx.gather_qmm (nvfp4, group 16, transpose) over Inkling-2-Mini shapes (gate_up
2304 x 2304, down 2304 x 1152), k in {1, 2, 8} experts, with a per-expert global scale and without, on the lanes-8 and
lanes-16 kernels (MLX_OMARCHY_GATHER_NVFP4_LANES); 24 cases, fixed seed. Then Inkling-2-Mini on the chat prompt: the
prefill logits and 24 greedy decode steps. The dump records the loaded build: mx.__version__ and the sha256 of the
packaged libmlx.so.
compare A.json B.json: print the cases and steps whose hashes differ and the counts; exit 1 if any differ. Exit 2
without comparing when both arguments name one file, a dump carries no build, or both dumps hold the same libmlx.so.
"""
import hashlib
import json
import os
import sys

E = 16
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

    rng = np.random.default_rng(13)
    out = {}
    for name, (rows, cols) in {"gate_up": (2304, 2304), "down": (2304, 1152)}.items():
        w = mx.array((rng.standard_normal((E, rows, cols)) * 0.02).astype(np.float32))
        gs = mx.max(mx.abs(w), axis=(-2, -1)).astype(mx.float32)
        plain = mx.quantize(w, 16, 4, mode="nvfp4")
        scaled = [mx.quantize(w[e], 16, 4, mode="nvfp4", global_scale=gs[e]) for e in range(E)]
        wq_s = mx.stack([q[0] for q in scaled])
        sc_s = mx.stack([q[1] for q in scaled])
        x = mx.array(rng.standard_normal((1, 1, 1, 1, cols)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(plain, wq_s, sc_s, gs, x)
        for k in (1, 2, 8):
            lhs = mx.zeros((1, 1, k), dtype=mx.uint32)
            rhs = mx.array(rng.permutation(E)[:k].astype(np.uint32)).reshape(1, 1, k)
            for lanes in ("8", "16"):
                os.environ["MLX_OMARCHY_GATHER_NVFP4_LANES"] = lanes
                o = mx.gather_qmm(x, plain[0], plain[1], None, lhs_indices=lhs, rhs_indices=rhs, transpose=True,
                                  group_size=16, bits=4, mode="nvfp4")
                mx.eval(o)
                out[f"{name} k={k} lanes={lanes} no-global-scale"] = digest(o)
                o = mx.gather_qmm(x, wq_s, sc_s, None, lhs_indices=lhs, rhs_indices=rhs, transpose=True,
                                  group_size=16, bits=4, mode="nvfp4", global_scale=gs)
                mx.eval(o)
                out[f"{name} k={k} lanes={lanes} global-scale"] = digest(o)
    os.environ.pop("MLX_OMARCHY_GATHER_NVFP4_LANES", None)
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
