#!/usr/bin/env python3
"""Per-kernel and per-shape GPU time, and the longest single submission, from an
MLX_OMARCHY_GPU_PROFILE ndjson recorded by the diagnostics wheel (not valid for timing).
usage: profile_prefill.py PROFILE.jsonl"""
import collections
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
meta = next(r for r in rows if r["k"] == "meta")
names = next(r for r in rows if r["k"] == "kn")["names"]
period = meta["period_ns"]
disp = [r for r in rows if r.get("k") == "d"]
by_kernel = collections.defaultdict(float)
by_shape = collections.defaultdict(lambda: [0, 0.0])
subs = collections.defaultdict(lambda: [1 << 62, 0])
for r in disp:
    us = (r["t1"] - r["t0"]) * period / 1e3
    name = names[r["e"]]
    by_kernel[name] += us
    if "Qmm" in name and "Prefill" in name:
        key = (name, r["gx"], r["gy"])
        by_shape[key][0] += 1
        by_shape[key][1] += us
    s = subs[r["s"]]
    s[0] = min(s[0], r["t0"])
    s[1] = max(s[1], r["t1"])
total = sum(by_kernel.values())
print(f"dispatches={len(disp)} gpu_busy_ms={total / 1e3:.1f}")
for name, us in sorted(by_kernel.items(), key=lambda kv: -kv[1])[:8]:
    print(f"  {name:45s} {us / 1e3:9.1f} ms {100 * us / total:5.1f}%")
print("qmm prefill by (kernel, grid x, grid y):")
for (name, gx, gy), (n, us) in sorted(by_shape.items(), key=lambda kv: -kv[1][1])[:8]:
    print(f"  {name:32s} gx={gx:4d} gy={gy:3d} n={n:5d} mean={us / n:9.1f} us")
spans = sorted((v[1] - v[0]) * period / 1e6 for v in subs.values())
mx = max((r["t1"] - r["t0"]) * period / 1e6 for r in disp)
print(f"submissions={len(spans)} longest_submission_ms={spans[-1]:.1f} longest_dispatch_ms={mx:.2f}")
