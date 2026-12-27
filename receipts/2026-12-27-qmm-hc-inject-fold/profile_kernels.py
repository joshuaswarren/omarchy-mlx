"""GPU time per kernel and decode step from MLX_OMARCHY_GPU_PROFILE streams, fold off (A) against on (B).

usage: profile_kernels.py 1A.ndjson 2B.ndjson 3B.ndjson 4A.ndjson ...
A dispatch that follows another in its submission is charged from that one's end to its own end (Honeykrisp stamps
overlap). The totals include one 8-token prefill, the same in both arms. After lane a1's script of the same name.
"""
import collections
import json
import statistics as st
import sys

STEPS = 63  # 64 tokens, the first one comes from the prefill
GEMV = "QmmVecQ4WordSubgroupBF16R2S4W2FastB1"
FUSED = GEMV + "HcInjectEpi"


def load(path):
    names, period, subs = [], 1.0, collections.OrderedDict()
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d["k"] == "meta":
                period = d["period_ns"]
            elif d["k"] == "kn":
                names = d["names"]
            elif d["k"] == "d":
                subs.setdefault(d["s"], []).append(d)
    us, calls = collections.Counter(), collections.Counter()
    for ds in subs.values():
        last = None
        for d in ds:
            start = d["t0"] if last is None else max(d["t0"], last)
            us[names[d["e"]]] += max(0, d["t1"] - start) * period / 1e3
            calls[names[d["e"]]] += 1
            last = d["t1"] if last is None else max(last, d["t1"])
    return us, calls


legs = {p.split("/")[-1].split(".")[0]: load(p) for p in sys.argv[1:]}
print("leg   GPU us per token   dispatches per token")
total = {}
for leg, (us, calls) in legs.items():
    total[leg] = sum(us.values()) / STEPS
    print(f"{leg}  {total[leg]:17.1f} {sum(calls.values()) / STEPS:22.2f}")
order = list(legs)
for i in range(0, len(order), 2):
    a, b = sorted(order[i:i + 2], key=lambda k: k[-1])
    print(f"pair {a}/{b}: GPU time per token {100 * (total[b] / total[a] - 1):+.2f}%")
arm = {a: [v for k, v in legs.items() if k.endswith(a)] for a in "AB"}


def mean(a, i, k):
    return st.fmean(leg[i][k] for leg in arm[a]) / STEPS


print("\nkernel                                              calls A  calls B     us A     us B  change us")
keys = {k for v in legs.values() for k in v[0]}
for k in sorted(keys, key=lambda k: -abs(mean("B", 0, k) - mean("A", 0, k)))[:12]:
    a, b = mean("A", 0, k), mean("B", 0, k)
    print(f"{k:50s} {mean('A', 1, k):8.2f} {mean('B', 1, k):8.2f} {a:8.1f} {b:8.1f} {b - a:+10.1f}")
moved = [k for k in keys if k in (GEMV, FUSED, "HcInjectBF16")]
a, b = (sum(mean(x, 0, k) for k in moved) for x in "AB")
print(f"\nprojection GEMVs + HcInject + fused: A {a:.1f} us, B {b:.1f} us, change {b - a:+.1f} us per token")
for k in moved:
    for x in "AB":
        if mean(x, 1, k):
            print(f"  {x} {k}: {mean(x, 0, k) / mean(x, 1, k):.2f} us per call")
