import collections
import json
import sys

SKIP = ("Qmm", "GatedDelta", "Matmul")
names = None
period = 1.0
agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
total = 0.0
with open(sys.argv[1]) as fh:
    for line in fh:
        r = json.loads(line)
        if r["k"] == "meta":
            period = r["period_ns"]
        elif r["k"] == "kn":
            names = r["names"]
        elif r["k"] == "d" and names:
            nm = names[r["e"]]
            us = (r["t1"] - r["t0"]) * period / 1e3
            total += us
            if nm.startswith(SKIP):
                continue
            # distinct buffers only (in/out aliasing repeats the same handle)
            seen = {}
            for b in r["b"]:
                seen[b[0]] = max(seen.get(b[0], 0), b[2])
            by = sum(seen.values())
            ideal = by / 456e3  # us at 456 GB/s
            a = agg[(nm, r["op"], r["n"])]
            a[0] += 1
            a[1] += us
            a[2] += min(us, ideal)
rows = sorted(agg.items(), key=lambda kv: -(kv[1][1] - kv[1][2]))
print("total busy us", round(total))
for (nm, op, n), (c, us, ideal) in rows[:int(sys.argv[2])]:
    print(f"{nm:34s} op{op:<3d} n={n:<9d} calls={c:<4d} t={us/1e3:7.1f}ms ideal={ideal/1e3:6.1f}ms excess={100*(us-ideal)/total:4.1f}%")
print("sum excess % of busy:", round(100 * sum(v[1] - v[2] for v in agg.values()) / total, 1))
