#!/usr/bin/env python3
"""Capture real gated_delta_update prefill inputs (T > 1) from a model prefill into raw files."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402

out_dir = sys.argv[1]
want = [int(x) for x in sys.argv[2].split(",")]
os.makedirs(out_dir, exist_ok=True)

import defer_tokens_guard  # noqa: E402

defer_tokens_guard.pin_defer_tokens()
import mlx.core as mx  # noqa: E402
from mlx_lm.generate import stream_generate  # noqa: E402
from mlx_lm.utils import load  # noqa: E402

orig = mx.fast.gated_delta_update
calls = {"n": 0}


def raw(a):
    mx.eval(a)
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16)), "bf16"
    if a.dtype == mx.float32:
        return np.array(a), "f32"
    raise SystemExit(f"unexpected dtype {a.dtype}")


def patched(q, k, v, g, beta, state, mask=None):
    if q.shape[1] > 1:
        i = calls["n"]
        calls["n"] += 1
        if i in want:
            d = os.path.join(out_dir, f"call{i}")
            os.makedirs(d, exist_ok=True)
            meta = {"q": list(q.shape), "k": list(k.shape), "v": list(v.shape), "g": list(g.shape),
                    "beta": list(beta.shape), "state": list(state.shape), "mask": mask is not None}
            for name, arr in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("state", state)):
                a, dt = raw(arr)
                meta[name + "_dtype"] = dt
                a.tofile(os.path.join(d, name + ".bin"))
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
            print("captured call", i, meta, flush=True)
    return orig(q, k, v, g, beta, state, mask)


mx.fast.gated_delta_update = patched
model, tok = load(sys.argv[3])
seed = tok.encode("The quick brown fox jumps over the lazy dog while a patient engineer watches the profiler trace and counts every submission. ", add_special_tokens=False)
n = int(sys.argv[4])
ids = (seed * (n // len(seed) + 1))[:n]
tok.eos_token_ids = set()
for _ in stream_generate(model, tok, mx.array(ids), max_tokens=2, prefill_step_size=1024):
    pass
print("total prefill calls", calls["n"], hashlib.md5(b"x").hexdigest()[:0])
