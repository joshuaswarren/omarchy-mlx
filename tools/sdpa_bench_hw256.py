#!/usr/bin/env python3
"""Decode attention microbench at head width 256, one Mac, one process, the ledger stack.
usage: sdpa_bench_hw256.py REPEATS

The sdpa_bench_fine.py harness from receipts/2026-10-23-sdpa-split-decode with D=256 for the
G13D/G14D head-width-256 sweep (#482). Single-query grouped attention: q (1, 32, 1, 256)
against K and V (1, 8, KV, 256), bf16, scale 256^-0.5, no mask. Arms are chosen by the
environment (default / MLX_OMARCHY_SDPA_DECODE_SPLIT=1 / plus MLX_OMARCHY_SDPA_SPLIT_PV=1);
the driver script runs all three and labels the output lines.

Two shapes of work, each the median of REPEATS timed evaluations after one warm-up:
  independent: 36 calls on 36 distinct K and V sets in one evaluation;
  chain: 36 calls where each output is the next query (a decode step's dependency chain).
Lines start with SDPA256.
"""
import statistics
import sys
import time

import mlx.core as mx

reps = int(sys.argv[1])
HQ, HKV, D, N = 32, 8, 256, 36
SCALE = D**-0.5
print(f"SDPA256 mlx {mx.__version__} device {mx.default_device()}", flush=True)


def timed(fn):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), min(ts)


for kv in (128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 32768):
    ks = [mx.random.normal((1, HKV, kv, D), dtype=mx.bfloat16) for _ in range(N)]
    vs = [mx.random.normal((1, HKV, kv, D), dtype=mx.bfloat16) for _ in range(N)]
    q0 = mx.random.normal((1, HQ, 1, D), dtype=mx.bfloat16)
    mx.eval(ks, vs, q0)
    nbytes = 2 * HKV * kv * D * 2

    def independent():
        mx.eval([mx.fast.scaled_dot_product_attention(q0, ks[i], vs[i], scale=SCALE) for i in range(N)])

    def chain():
        q = q0
        for i in range(N):
            q = mx.fast.scaled_dot_product_attention(q, ks[i], vs[i], scale=SCALE)
        mx.eval(q)

    mi, bi = timed(independent)
    mc, bc = timed(chain)
    print(f"SDPA256 kv {kv}: independent {mi / N * 1e6:.1f} us per call ({nbytes / (mi / N) / 1e9:.1f} GB/s of K+V, best {bi / N * 1e6:.1f} us); chain {mc / N * 1e6:.1f} us per call (best {bc / N * 1e6:.1f})", flush=True)
    del ks, vs
print("SDPA256 done", flush=True)
