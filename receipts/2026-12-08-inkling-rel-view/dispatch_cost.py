#!/usr/bin/env python3
"""Wall cost of one small compute dispatch on the omarchy backend, without the GPU profiler.

Each sample evaluates N element-wise adds on bf16 vectors of `size` elements in one eval:
"chain" makes every add read the previous result (each dispatch waits for the last),
"fan" makes every add independent. Time per dispatch = sample time / dispatches counted;
the eval's fixed submit cost (about 0.15 ms) adds about 0.15 us per dispatch at N = 1000.
"""

import os
import re
import statistics
import subprocess
import sys
import time

import mlx.core as mx

N = 1000
SIZES = (1024, 8192, 65536)


def build(kind, size, seed):
    xs = [mx.full((size,), float(seed + i % 7), dtype=mx.bfloat16) for i in range(8)]
    mx.eval(xs)
    if kind == "chain":
        y = xs[0]
        for i in range(N):
            y = y + xs[1 + i % 7]
        return [y]
    return [xs[i % 8] + xs[(i + 1) % 8] for i in range(N)]


def sample(kind, size, seed):
    outs = build(kind, size, seed)
    t = time.perf_counter()
    mx.eval(outs)
    return time.perf_counter() - t


def child(kind, size):
    outs = build(kind, size, 0)
    print("MARK-START", file=sys.stderr, flush=True)
    mx.eval(outs)
    print("MARK-END", file=sys.stderr, flush=True)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child(sys.argv[2], int(sys.argv[3]))
        return
    print(f"mlx {mx.__version__}", flush=True)
    for size in SIZES:
        for kind in ("chain", "fan"):
            env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
            r = subprocess.run([sys.executable, __file__, "--child", kind, str(size)], env=env,
                               capture_output=True, text=True, timeout=300, check=False)
            i, j = r.stderr.find("MARK-START"), r.stderr.find("MARK-END")
            if r.returncode != 0 or i < 0 or j < i:
                sys.exit(f"{kind} size={size}: trace child failed: rc={r.returncode} "
                         f"MARK-START@{i} MARK-END@{j}\n{r.stderr[-800:]}")
            dispatches = len(re.findall(r"DISPATCH kernel=", r.stderr[i + len("MARK-START"):j]))
            if dispatches == 0:
                sys.exit(f"{kind} size={size}: trace window holds no dispatches")
            for seed in range(3):
                sample(kind, size, seed)  # warmup
            times = [sample(kind, size, seed) for seed in range(15)]
            med = statistics.median(times)
            print(f"{kind} size={size}: {dispatches} dispatches per sample, median {med * 1e3:.2f} ms, "
                  f"{med / dispatches * 1e6:.2f} us per dispatch", flush=True)


if __name__ == "__main__":
    main()
