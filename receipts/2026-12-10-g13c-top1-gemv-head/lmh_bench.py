#!/usr/bin/env python3
"""GPU cost of the Inkling-2-Mini vocabulary head shape (N 201024, K 2304, 4-bit, group 64) on one decode row.

usage: lmh_bench.py ARM ITERS
  top1: mx.fast.qmm_q4_top1 (the greedy path of an untied 4-bit head)
  qmm:  mx.quantized_matmul and then mx.argmax (the composed head)
Random weights with a fixed key; 5 warm calls, then ITERS evaluated calls. Prints the wall time per call and the
token of the last call. Run with MLX_OMARCHY_GPU_PROFILE for per-kernel GPU time.
"""
import sys
import time

import mlx.core as mx

N, K = 201024, 2304
arm, iters = sys.argv[1], int(sys.argv[2])
w = (mx.random.normal((N, K), key=mx.random.key(0)) * 0.02).astype(mx.bfloat16)
wq, s, b = mx.quantize(w, group_size=64, bits=4)
del w
x = mx.random.normal((1, K), key=mx.random.key(1)).astype(mx.bfloat16)
mx.eval(wq, s, b, x)


def run():
    if arm == "top1":
        return mx.fast.qmm_q4_top1(x, wq, s, b, group_size=64, bits=4)
    logits = mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4)
    return mx.argmax(logits, axis=-1)


for _ in range(5):
    mx.eval(run())
t = time.perf_counter()
for _ in range(iters):
    tok = run()
    mx.eval(tok)
dt = (time.perf_counter() - t) / iters
print(f"{arm} wall {dt * 1e3:.3f} ms per call, token {int(tok.reshape(-1)[0].item())}")
