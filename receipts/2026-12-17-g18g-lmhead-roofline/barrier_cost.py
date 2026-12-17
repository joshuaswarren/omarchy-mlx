#!/usr/bin/env python3
"""Is the ~18 us per dependent dispatch on G18G barrier/drain cost or launch cost?

  dep200   : 200 dependent tiny dispatches (100 x (mul, add) on one 4-element array)
  indep200 : 200 independent tiny dispatches (100 arrays, one (mul, add) each), one eval
  big_dep  : 20 dependent 64 MB elementwise passes (bandwidth-bound, for context)
One JSON line each: median ms over 100 evals.
"""
import json
import statistics
import time

import mlx.core as mx


def timed(fn, iters=100, warmup=10):
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        mx.eval(fn())
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), min(ts)


def main():
    a = mx.ones((4,), dtype=mx.float32)
    srcs = [mx.full((4,), float(i)) for i in range(100)]
    big = mx.ones((16 * 1024 * 1024,), dtype=mx.float32)
    mx.eval(a, big, *srcs)

    def dep():
        b = a
        for _ in range(100):
            b = b * 1.0001 + 1
        return b

    def indep():
        return [s * 1.0001 + 1 for s in srcs]

    def big_dep():
        b = big
        for _ in range(10):
            b = b * 1.0001 + 1
        return b

    for label, fn in (("tiny1", lambda: a + 1), ("dep200", dep), ("indep200", indep), ("big_dep20", big_dep)):
        med, mn = timed(fn)
        print(json.dumps({"label": label, "median_ms": round(med, 4), "min_ms": round(mn, 4)}), flush=True)


if __name__ == "__main__":
    main()
