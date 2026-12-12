#!/usr/bin/env python3
# Compare two omarchy gpu-profiler jsonl files: per-kernel GPU time,
# dispatch counts, and the distinct (gx,gy,gz) grids observed.
# Usage: w99_prof.py FILE [FILE...]   (env: ONLY=substr filters names)
import json, os, sys

ONLY = os.environ.get("ONLY", "")
for path in sys.argv[1:]:
    names = []
    agg = {}
    total = 0
    for line in open(path):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        k = r.get("k")
        if k == "kn":
            names = r["names"]
        elif k == "d":
            n = names[r["e"]] if r["e"] < len(names) else str(r["e"])
            a = agg.setdefault(n, [0, 0, set()])
            a[0] += r.get("h", 0)
            a[1] += 1
            a[2].add((r.get("gx"), r.get("gy"), r.get("gz")))
            total += r.get("h", 0)
    print(f"=== {path} total_gpu={total/1e6:.1f}ms dispatches={sum(v[1] for v in agg.values())}")
    for n, (h, c, grids) in sorted(agg.items(), key=lambda x: -x[1][0]):
        if ONLY and ONLY not in n:
            continue
        gs = ",".join(f"{g[0]}x{g[1]}x{g[2]}" for g in sorted(grids)[:8])
        print(f"  {h/1e6:7.1f}ms {c:5d}disp {n[:60]:60s} [{gs}]")
