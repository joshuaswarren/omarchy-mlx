#!/usr/bin/env python3
"""Fixed cost of one mx.eval round trip on the G18G, and how it scales with dispatches.

  tiny1    : eval of one elementwise op on a 4-element array (pure round trip)
  chain100 : eval of 100 dependent elementwise ops on a 4-element array (one submit)
  chain400 : same with 400 ops (about one decode token's dispatch count)
One JSON line each.
"""
import json
import statistics
import time

import mlx.core as mx


def timed(fn, iters=200, warmup=20):
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        mx.eval(fn())
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), min(ts), statistics.quantiles(ts, n=10)[-1]


def chain(a, n):
    for _ in range(n):
        a = a * 1.0001 + 1
    return a


def main():
    a = mx.ones((4,), dtype=mx.float32)
    mx.eval(a)
    for label, fn in (("tiny1", lambda: a + 1), ("chain100", lambda: chain(a, 100)),
                      ("chain400", lambda: chain(a, 400))):
        med, mn, p90 = timed(fn)
        print(json.dumps({"label": label, "median_ms": round(med, 4), "min_ms": round(mn, 4),
                          "p90_ms": round(p90, 4)}), flush=True)


if __name__ == "__main__":
    main()
