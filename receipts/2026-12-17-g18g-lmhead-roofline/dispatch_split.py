#!/usr/bin/env python3
"""Split the G18G per-dispatch cost into host (encode + submit) and wait (GPU + fence).

For each graph: t0 -> mx.async_eval(out) returns (t1) -> mx.eval(out) returns (t2).
host = t1 - t0 (wall) and its process CPU time; wait = t2 - t1 and its CPU time.
Graphs: 1, 200 and 800 independent tiny dispatches; one ~64 MB elementwise op alone;
the same op plus 200 independent tiny dispatches in one eval.
One JSON line per graph: medians over 100 runs.
"""
import json
import statistics
import time

import mlx.core as mx


def run(build, iters=100, warmup=10):
    rows = []
    for i in range(iters + warmup):
        t0, c0 = time.perf_counter_ns(), time.process_time_ns()
        out = build()
        mx.async_eval(out)
        t1, c1 = time.perf_counter_ns(), time.process_time_ns()
        mx.eval(out)
        t2, c2 = time.perf_counter_ns(), time.process_time_ns()
        if i >= warmup:
            rows.append(((t1 - t0) / 1e6, (c1 - c0) / 1e6, (t2 - t1) / 1e6, (c2 - c1) / 1e6))
    med = [round(statistics.median(r[k] for r in rows), 4) for k in range(4)]
    return dict(zip(("host_ms", "host_cpu_ms", "wait_ms", "wait_cpu_ms"), med),
                total_ms=round(med[0] + med[2], 4))


def main():
    srcs = [mx.full((4,), float(i)) for i in range(400)]
    big = mx.ones((16 * 1024 * 1024,), dtype=mx.float32)
    mx.eval(big, *srcs)
    tiny = lambda n: [s * 1.0001 for s in srcs[:n]]
    graphs = (
        ("tiny_x1", lambda: tiny(1)),
        ("tiny_x200", lambda: tiny(200)),
        ("tiny_x400", lambda: tiny(400)),
        ("big_alone", lambda: [big * 1.0001]),
        ("big_plus_tiny_x200", lambda: [big * 1.0001] + tiny(200)),
    )
    for label, build in graphs:
        print(json.dumps({"label": label, **run(build)}), flush=True)


if __name__ == "__main__":
    main()
