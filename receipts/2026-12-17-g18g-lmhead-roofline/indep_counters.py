#!/usr/bin/env python3
"""Barrier counters and timing for 200 independent vs 200 dependent tiny dispatches (G18G).

If the independent graph emits ~no barriers yet costs the same per dispatch as the dependent
one (which gets one compute-scoped barrier per dispatch), the per-dispatch cost is launch
cost, not barrier cost.
"""
import json
import statistics
import time

import mlx.core as mx

from decode_counters import delta, lib, snap


def timed(fn, iters=100, warmup=10):
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        mx.eval(fn())
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return round(statistics.median(ts), 4)


def main():
    so = lib()
    a = mx.ones((4,), dtype=mx.float32)
    srcs = [mx.full((4,), float(i)) for i in range(200)]
    mx.eval(a, *srcs)

    def dep():
        b = a
        for _ in range(200):
            b = b * 1.0001
        return b

    def indep():
        return [s * 1.0001 for s in srcs]

    for label, fn in (("dep200", dep), ("indep200", indep)):
        mx.eval(fn())
        s0 = snap(so)
        mx.eval(fn())
        d = delta(s0, snap(so))
        print(json.dumps({"label": label, "median_ms": timed(fn), **d}), flush=True)


if __name__ == "__main__":
    main()
