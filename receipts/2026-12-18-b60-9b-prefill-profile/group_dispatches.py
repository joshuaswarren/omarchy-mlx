import collections
import json
import sys

path, want = sys.argv[1], set(sys.argv[2].split(","))
names = None
agg = collections.defaultdict(lambda: [0, 0.0])
period = 1.0
with open(path) as fh:
    for line in fh:
        r = json.loads(line)
        if r["k"] == "meta":
            period = r["period_ns"]
        elif r["k"] == "kn":
            names = r["names"]
        elif r["k"] == "d" and names and names[r["e"]] in want:
            key = (names[r["e"]], r["op"], r["n"], r["gx"], tuple(b[2] for b in r["b"]))
            a = agg[key]
            a[0] += 1
            a[1] += (r["t1"] - r["t0"]) * period / 1e3
for key, (c, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:14]:
    print(key[0], "op", key[1], "n", key[2], "gx", key[3], "bufB", key[4], "calls", c,
          "mean_us", round(us / c, 1), "tot_ms", round(us / 1e3, 1))
