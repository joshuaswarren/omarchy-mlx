#!/usr/bin/env python3
"""Time mx.fast.gated_delta_update on captured real inputs (prefill chunk), host-timed with eval."""
import hashlib
import json
import os
import sys
import time

import numpy as np
import mlx.core as mx

d = sys.argv[1]
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
meta = json.load(open(os.path.join(d, "meta.json")))


def ld(name):
    shape = meta[name]
    if meta[name + "_dtype"] == "bf16":
        return mx.array(np.fromfile(os.path.join(d, name + ".bin"), dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    return mx.array(np.fromfile(os.path.join(d, name + ".bin"), dtype=np.float32).reshape(shape))


q, k, v, g, beta, st = (ld(n) for n in ("q", "k", "v", "g", "beta", "state"))
mx.eval(q, k, v, g, beta, st)
out, s2 = mx.fast.gated_delta_update(q, k, v, g, beta, st, None)
mx.eval(out, s2)
h = int(hashlib.sha256(np.array(out.view(mx.uint16)).tobytes()).hexdigest()[:8], 16)
ts = []
for _ in range(reps):
    t0 = time.perf_counter()
    o, s = mx.fast.gated_delta_update(q, k, v, g, beta, st, None)
    mx.eval(o, s)
    ts.append((time.perf_counter() - t0) * 1e3)
ts.sort()
print(f"legacy={os.environ.get('MLX_OMARCHY_GDN_PREFILL_LEGACY', '0')} T={q.shape[1]} median {ts[len(ts)//2]:.3f} ms min {ts[0]:.3f} ms out_hash {h & 0xffffffff:08x}")
