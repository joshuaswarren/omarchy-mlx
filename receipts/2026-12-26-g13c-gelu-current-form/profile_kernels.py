"""GPU time per kernel and decode step from MLX_OMARCHY_GPU_PROFILE streams, fold off (A) against on (B).

usage: profile_kernels.py 1A.ndjson 2B.ndjson 3B.ndjson 4A.ndjson
A dispatch that follows another in its submission is charged from that one's end to its own end (Honeykrisp stamps
overlap). A decode step is a run of submissions between two one-row lm_head passes; the first step is dropped.
"""
import collections
import json
import statistics as st
import sys

FOLD = ("GegluBF16", "FusedChainBF16", "ElementwiseBF16", "ElementwiseLiteBF16", "BinarySimpleBF16", "BinaryVecBF16")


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
steps = 63  # 64 tokens, the first one comes from the prefill
print("leg   GPU ms per token   dispatches per token   GELU and element-wise kernels, us per token")
for leg, (us, calls) in legs.items():
    print(f"{leg}  {sum(us.values()) / steps / 1e3:17.3f} {sum(calls.values()) / steps:22.1f} {sum(us[k] for k in FOLD) / steps:26.1f}")
arm = {a: [v for k, v in legs.items() if k.endswith(a)] for a in "AB"}
mean = lambda a, i, k: st.fmean(leg[i][k] for leg in arm[a]) / steps
print("\nkernel                                      calls A  calls B     us A     us B    change us")
keys = {k for v in legs.values() for k in v[0]}
for k in sorted(keys, key=lambda k: -abs(mean("B", 0, k) - mean("A", 0, k)))[:12]:
    a, b = mean("A", 0, k), mean("B", 0, k)
    print(f"{k:42s} {mean('A', 1, k):8.1f} {mean('B', 1, k):8.1f} {a:8.1f} {b:8.1f} {b - a:+12.1f}")
print("\nlargest kernels, arm A")
total = sum(mean("A", 0, k) for k in keys)
for k in sorted(keys, key=lambda k: -mean("A", 0, k))[:8]:
    print(f"{k:42s} {mean('A', 0, k):8.1f} us {100 * mean('A', 0, k) / total:5.1f}%")
