#!/usr/bin/env python3
"""lm_head GEMV probe: M=1, K=4096, N=151936, affine q4 g64, bf16 activations.

Prints one JSON line: median/min ms over timed iterations, GB/s over the bytes the
kernel must read (packed weights + scales + biases + x), and sha256 of the bf16
output so two builds can be compared bit-for-bit at the logit level.
Run with the Vulkan loader pinned to the Apple ICD only (see run wrapper).
"""
import argparse
import hashlib
import json
import statistics
import time

import mlx.core as mx
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--n", type=int, default=151936)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    mx.random.seed(args.seed)
    # Generate and quantize in row chunks: one fp32 normal of the full head is 2.5 GB,
    # over the 2 GiB maxStorageBufferRange a single binding may address on G18G.
    chunks = 8
    rows = (args.n + chunks - 1) // chunks
    parts = []
    for start in range(0, args.n, rows):
        n_rows = min(rows, args.n - start)
        w_part = (mx.random.normal((n_rows, args.k)) * 0.02).astype(mx.bfloat16)
        q = mx.quantize(w_part, group_size=args.group, bits=4)
        mx.eval(*q)
        parts.append(q)
        del w_part
    w = mx.concatenate([p[0] for p in parts], axis=0)
    scales = mx.concatenate([p[1] for p in parts], axis=0)
    biases = mx.concatenate([p[2] for p in parts], axis=0)
    del parts
    x = (mx.random.normal((1, args.k)) * 0.5).astype(mx.bfloat16)
    mx.eval(w, scales, biases, x)

    def step():
        return mx.quantized_matmul(x, w, scales, biases, transpose=True,
                                   group_size=args.group, bits=4)

    for _ in range(args.warmup):
        mx.eval(step())
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter_ns()
        y = step()
        mx.eval(y)
        times.append((time.perf_counter_ns() - t0) / 1e6)

    y = step()
    mx.eval(y)
    out_bytes = np.array(y.view(mx.uint16)).tobytes()
    nbytes = w.nbytes + scales.nbytes + biases.nbytes + x.nbytes
    med = statistics.median(times)
    print(json.dumps({
        "shape": [1, args.k, args.n], "group": args.group,
        "median_ms": round(med, 4), "min_ms": round(min(times), 4),
        "gbps_median": round(nbytes / med / 1e6, 2),
        "bytes_read": nbytes, "scales_dtype": str(scales.dtype),
        "out_sha256_16": hashlib.sha256(out_bytes).hexdigest()[:16],
        "device": str(mx.default_device()),
    }))


if __name__ == "__main__":
    main()
