"""Pooled paired statistics of sw_bench samples: ratio to the stock sample of the same round."""
import json, statistics as st, sys, collections
for path in sys.argv[1:]:
    d = collections.OrderedDict()
    for line in open(path):
        r = json.loads(line); d.setdefault((r["kind"], r["N"], r["K"], r.get("layers", 1)), []).append(r["gpu_us"])
    print(path.split("/")[-1])
    for key, runs in d.items():
        out = []
        for arm in runs[0]:
            if arm == "stock": continue
            q = [a / b - 1 for r in runs for a, b in zip(r[arm], r["stock"])]
            out.append(f"{arm} {100*st.median(q):+.2f}% faster {sum(x < 0 for x in q)}/{len(q)}")
        us = {a: st.median([v for r in runs for v in r[a]]) for a in runs[0]}
        print(f"  {key[0]} {key[1]}x{key[2]} sets={key[3]} procs={len(runs)}: " + " | ".join(out) + " | median us " + ", ".join(f"{a} {v:.1f}" for a, v in us.items()))
