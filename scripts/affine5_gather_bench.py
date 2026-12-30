#!/usr/bin/env python3
"""Interleaved A/B of the 5-bit affine sorted MoE gather_qmm routes.

Arm A: MLX_OMARCHY_GATHER_QMM_COOPMAT16=1 (GatherQmmTileAffineCoopmat16BF16, opt-in).
Arm B: MLX_OMARCHY_GATHER_QMM_COOPMAT16=0 (the scalar gather_qmm kernel).
The route switch is read per dispatch, so both arms run in one process on
the same weights, alternating A B B A. Shape defaults follow jundot/omlx
#5830's gate_up microbench (top_k 8, K = N = 4096, 2048 and 8192 tokens);
--experts trades memory for fidelity to the 288-expert model.

Per arm it prints the median and min per-call milliseconds and a sha256 of
the output bytes; the digest must be the same on every rep of one arm.
The A-vs-B max abs diff is printed, not asserted: the arms differ in how
they round the dequantized weight (bf16 in the tile, f32 in the scalar).

  python3 scripts/affine5_gather_bench.py --tokens 2048 8192 --reps 10
"""

import argparse
import hashlib
import os
import statistics
import time

import mlx.core as mx
import numpy as np

ENV = "MLX_OMARCHY_GATHER_QMM_COOPMAT16"


def build(experts, tokens, top_k, k, n, group_size, seed):
    mx.random.seed(seed)
    w = (mx.random.normal((experts, n, k)) * 0.02).astype(mx.bfloat16)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=5)
    rows = tokens * top_k
    rhs = mx.sort(mx.random.randint(0, experts, (rows,)).astype(mx.uint32))
    x = mx.random.normal((rows, 1, k)).astype(mx.bfloat16)
    mx.eval(wq, scales, biases, rhs, x)
    return x, wq, scales, biases, rhs


def run(arm, args, x, wq, scales, biases, rhs):
    os.environ[ENV] = "1" if arm == "A" else "0"
    out = mx.gather_qmm(x, wq, scales, biases, rhs_indices=rhs, transpose=True,
                        group_size=args.group_size, bits=5, sorted_indices=True)
    mx.eval(out)
    t0 = time.perf_counter_ns()
    out = mx.gather_qmm(x, wq, scales, biases, rhs_indices=rhs, transpose=True,
                        group_size=args.group_size, bits=5, sorted_indices=True)
    mx.eval(out)
    ms = (time.perf_counter_ns() - t0) / 1e6
    host = np.asarray(out.astype(mx.float32))
    return ms, hashlib.sha256(host.tobytes()).hexdigest()[:16], host


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--tokens", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("-k", type=int, default=4096)
    ap.add_argument("-n", type=int, default=4096)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    for name, value in [("experts", args.experts), ("top_k", args.top_k),
                        ("k", args.k), ("n", args.n),
                        ("group_size", args.group_size), ("reps", args.reps)]:
        if value < 1:
            ap.error("--%s must be at least 1" % name.replace("_", "-"))
    if any(t < 1 for t in args.tokens):
        ap.error("--tokens values must be at least 1")
    print(f"mlx {mx.__version__} device {mx.default_device()}")
    for tokens in args.tokens:
        data = build(args.experts, tokens, args.top_k, args.k, args.n, args.group_size, tokens)
        times = {"A": [], "B": []}
        digests = {"A": set(), "B": set()}
        last = {}
        for _ in range(args.reps):
            for arm in "ABBA":
                ms, digest, host = run(arm, args, *data)
                times[arm].append(ms)
                digests[arm].add(digest)
                last[arm] = host
        os.environ.pop(ENV, None)
        diff = float(np.max(np.abs(last["A"] - last["B"])))
        for arm in "AB":
            print(f"tokens={tokens} arm={arm} median_ms={statistics.median(times[arm]):.3f} "
                  f"min_ms={min(times[arm]):.3f} digests={sorted(digests[arm])}")
        print(f"tokens={tokens} speedup_median={statistics.median(times['B']) / statistics.median(times['A']):.3f}x "
              f"max_abs_diff_A_vs_B={diff:.6g}")
        if len(digests["A"]) != 1 or len(digests["B"]) != 1:
            raise SystemExit("FAIL: an arm produced different bytes across reps")


if __name__ == "__main__":
    main()
