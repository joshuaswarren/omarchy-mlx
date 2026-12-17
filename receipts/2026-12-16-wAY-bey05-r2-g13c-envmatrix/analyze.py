#!/usr/bin/env python3
"""Summarize BEY-05 abba.py jsonl: per-arm tok/s stats + digest equality."""
import json, sys, statistics
from collections import defaultdict

path = sys.argv[1]
rows = [json.loads(l) for l in open(path) if l.strip()]
by_arm = defaultdict(list)
for r in rows:
    arm = r["tag"].rsplit("-p", 1)[0].split("-", 1)[1] if "-" in r["tag"] else r["tag"]
    # tag form: <cell>-<arm>-p<i>
    parts = r["tag"].split("-")
    arm = parts[1] if len(parts) > 2 else parts[-1]
    if r.get("tps"):
        by_arm[arm].append(r)

print(f"{'arm':10} {'n':>3} {'mean':>8} {'median':>8} {'min':>8} {'max':>8}  ids")
ids_by_arm = {}
for arm, rs in sorted(by_arm.items()):
    tps = [r["tps"] for r in rs]
    ids = {r.get("ids") for r in rs}
    ids_by_arm[arm] = ids
    print(f"{arm:10} {len(tps):>3} {statistics.mean(tps):8.2f} "
          f"{statistics.median(tps):8.2f} {min(tps):8.2f} {max(tps):8.2f}  "
          f"{sorted(x for x in ids if x)}")

base = ids_by_arm.get("ship", set())
for arm, ids in ids_by_arm.items():
    if arm != "ship":
        print(f"digest {arm} vs ship: {'IDENTICAL' if ids == base else 'DIFFERS ' + str(ids ^ base)}")
