import collections
import json
import sys

with open(sys.argv[1]) as fh:
    rows = [json.loads(line) for line in fh]
names = next(r for r in rows if r["k"] == "kn")["names"]
per = next(r for r in rows if r["k"] == "meta")["period_ns"]
d = collections.defaultdict(lambda: [0, 0.0])
sh = collections.defaultdict(lambda: [0, 0.0])
tot = 0
for r in rows:
    if r.get("k") != "d":
        continue
    us = (r["t1"] - r["t0"]) * per / 1e3
    n = names[r["e"]]
    d[n][0] += 1
    d[n][1] += us
    k = (n, r["gx"], r["gy"], r["gz"])
    sh[k][0] += 1
    sh[k][1] += us
    tot += us
print("busy ms", round(tot / 1e3, 1), "dispatches", sum(v[0] for v in d.values()))
top = int(sys.argv[2]) if len(sys.argv) > 2 else 14
for n, (c, t) in sorted(d.items(), key=lambda kv: -kv[1][1])[:top]:
    print(f"{n:46s} n={c:5d} {t/1e3:8.1f} ms {100*t/tot:5.1f}% mean {t/c:8.1f}")
if len(sys.argv) > 3:
    for k, (c, t) in sorted(sh.items(), key=lambda kv: -kv[1][1])[: int(sys.argv[3])]:
        print(k, c, round(t / c), "us", round(t / 1e3, 1), "ms")
