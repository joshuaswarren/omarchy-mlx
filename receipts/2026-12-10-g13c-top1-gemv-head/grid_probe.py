#!/usr/bin/env python3
"""The X-grid case of tests/test_wave8d_qmm_q4_top1.py alone, for a dispatch trace.

usage: MLX_OMARCHY_Q4_TOP1_GEMV=1 MLX_OMARCHY_QMM_GEOM=2x4 MLX_OMARCHY_LM_R2S32=0 MLX_OMARCHY_LM_R2S16=0 \
         grid_probe.py

N 600000, K 64: an 8-column head GEMV would need 75000 workgroups along X. Row 599000 holds the answer (logit 960
raw; every other row is below 58). Prints MARK-START/MARK-END around each top-1 call (softcap 0 and 30) and the
tokens as JSON.
"""
import json

import mlx.core as mx
import numpy as np

N, K = 600000, 64
rng = np.random.default_rng(2083)
wq_np = rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32)
sc_np = rng.uniform(0.01, 0.05, size=(N, 1)).astype(np.float32)
bi_np = rng.uniform(-0.15, 0.15, size=(N, 1)).astype(np.float32)
wq_np[599000, :] = 0xFFFFFFFF
sc_np[599000, 0] = 1.0
bi_np[599000, 0] = 0.0
x = mx.ones((1, K), dtype=mx.bfloat16)
wq = mx.array(wq_np)
sc = mx.array(sc_np).astype(mx.bfloat16)
bi = mx.array(bi_np).astype(mx.bfloat16)
mx.eval(wq, sc, bi, x)
mx.synchronize()
out = {}
for softcap in (0.0, 30.0):
    print(f"MARK-START softcap={softcap}", flush=True)
    tok = mx.fast.qmm_q4_top1(x, wq, sc, bi, group_size=64, bits=4, unpadded_n=0, softcap=softcap)
    mx.eval(tok)
    mx.synchronize()
    print(f"MARK-END softcap={softcap}", flush=True)
    out[str(softcap)] = int(tok[0])
print("JSON:" + json.dumps(out), flush=True)
