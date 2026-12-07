#!/usr/bin/env python3
"""Q-major vec4 depth-attention grid A/B: one wheel, env-interleaved arms.

Arm A pins the (N, Q, 1) grid (MLX_OMARCHY_INKLING_DEPTH_QMAJOR=0). Arm B
takes the q-major (N * Q, 1, 1) default. The env is read at dispatch, so both
arms run in one process, alternating per sample. Each row prints the SHA-256
of both arms' output bytes (they must match) and the median ms per call.

    VK_ICD_FILENAMES=... python3 depth_qmajor_ab.py
"""
import hashlib
import os
import statistics
import time

import mlx.core as mx
import numpy as np

ENV = "MLX_OMARCHY_INKLING_DEPTH_QMAJOR"
D = 2304
# (op, K, N, Q): Q=3 is the full-attention layer's q/k/v input, Q=4 the looped
# MessageInput. N=1 is decode (grid unchanged), N=8 an MTP verify, N>=512
# prefill chunks.
SHAPES = [
    ("norm", 8, 1, 3),
    ("norm", 8, 8, 3),
    ("norm", 4, 512, 3),
    ("norm", 8, 512, 3),
    ("norm", 4, 2048, 3),
    ("norm", 8, 2048, 3),
    ("norm", 8, 8192, 3),
    ("plain", 8, 2048, 4),
    ("plain", 8, 8192, 4),
]
SAMPLES = 7


def call(op, blocks, partial, queries, nw, scale):
    if op == "norm":
        return mx.fast.depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6)
    return mx.fast.depth_attention(blocks, partial, queries, scale)


def timed(args, reps):
    t0 = time.perf_counter()
    for _ in range(reps):
        out = call(*args)
        mx.eval(out)
    return (time.perf_counter() - t0) / reps * 1e3, out


def digest(out):
    raw = out.view(mx.uint16) if out.dtype == mx.bfloat16 else out
    return hashlib.sha256(np.array(raw).tobytes()).hexdigest()[:16]


def main():
    print(f"mlx {getattr(mx, '__version__', '?')}  env {ENV} (A=0 pinned (N,Q) grid, B=unset q-major)")
    print(f"{'op':5s} {'K':>2s} {'N':>5s} {'Q':>2s} {'A_ms':>8s} {'B_ms':>8s} {'B/A':>6s} "
          f"{'digA':>16s} {'digB':>16s} match")
    for op, k, n, q in SHAPES:
        rng = np.random.default_rng(1207)
        blocks = mx.array(rng.standard_normal((k, 1, n, D)).astype(np.float32))
        partial = mx.array(rng.standard_normal((1, n, D)).astype(np.float32))
        queries = mx.array(rng.standard_normal((q, D)).astype(np.float32))
        nw = mx.array(rng.standard_normal((q, D)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(blocks, partial, queries, nw)
        args = (op, blocks, partial, queries, nw, D ** -0.5)
        reps = 200 if n <= 8 else (20 if n <= 2048 else 5)
        a_ms, b_ms, dig = [], [], {}
        for sample in range(SAMPLES + 1):
            for arm, times in (("A", a_ms), ("B", b_ms)):
                if arm == "A":
                    os.environ[ENV] = "0"
                else:
                    os.environ.pop(ENV, None)
                ms, out = timed(args, reps)
                if sample == 0:
                    dig[arm] = digest(out)  # sample 0 is the warmup
                else:
                    times.append(ms)
        os.environ.pop(ENV, None)
        a, b = statistics.median(a_ms), statistics.median(b_ms)
        same = "SAME" if dig["A"] == dig["B"] else "DIFF"
        print(f"{op:5s} {k:2d} {n:5d} {q:2d} {a:8.4f} {b:8.4f} {b / a:6.3f} "
              f"{dig['A']:>16s} {dig['B']:>16s} {same}")


if __name__ == "__main__":
    main()
