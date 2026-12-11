#!/usr/bin/env python3
"""Per-shape GPU time of the nvfp4 gather kernels in a dispatch-mode (dt1) profile, decode phase only.

usage: gq_split.py PROFILE.jsonl MARKERS.jsonl
A dispatch's time is its end timestamp minus the previous end timestamp in the same submission (the dt1 rule of
scripts/profile_analyze.py), so it includes the barrier before it. A submission belongs to the phase of the latest
host marker before its close. Groups decode dispatches of every kernel whose name starts with GatherQmmNvfp4 by
(name, n, grid, weight binding size) and prints count, median and mean in microseconds.
"""
import bisect
import json
import statistics
import sys

prof, markers = sys.argv[1], sys.argv[2]
with open(markers) as f:
    marks = sorted((m["t"], m["p"]) for m in map(json.loads, f))
mark_t = [t for t, _ in marks]


def phase(t):
    i = bisect.bisect_right(mark_t, t) - 1
    return marks[i][1] if i >= 0 else ""


names = []
by_sub = {}
closed = {}
with open(prof) as f:
    for line in f:
        r = json.loads(line)
        if r.get("k") == "kn":
            names = r["names"]
        elif r.get("k") == "q":
            closed[r["s"]] = r["close"]
        elif r.get("k") == "d":
            by_sub.setdefault(r["s"], []).append(r)
groups = {}
for s, recs in by_sub.items():
    if phase(closed.get(s, 0)) not in ("decode_start", "tok"):
        continue
    recs.sort(key=lambda r: r["t1"])
    for prev, r in zip(recs, recs[1:]):
        name = names[r["e"]]
        if not name.startswith("GatherQmmNvfp4"):
            continue
        b = r.get("b", [])
        key = (name, r["n"], r["gx"], r["gz"], b[1][2] if len(b) > 1 else 0)
        groups.setdefault(key, []).append((r["t1"] - prev["t1"]) / 1000.0)
for key, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"{key[0]:36s} n={key[1]:<8d} gx={key[2]:<5d} gz={key[3]} wbytes={key[4]:<11d} count={len(v):<6d} "
          f"median={statistics.median(v):8.2f} mean={statistics.fmean(v):8.2f}")
