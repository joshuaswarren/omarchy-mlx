"""The registered verdict of the confirmation run. Written and hashed before the run.

usage: judge_confirm.py DECODE.json TEST_BLOCKS NULL_BLOCKS
Block gain = (A1 + A2) / (B1 + B2) - 1 from the median ms per token of the four legs of one A B B A block.
"""
import json
import random
import statistics as st
import sys

path, want_test, want_null = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(path) as f:
    legs = json.load(f)["legs"]
gains = {"test": [], "null": []}
for i in range(0, len(legs) - 3, 4):
    b = legs[i:i + 4]
    a1, b1, b2, a2 = (x["median_ms"] for x in b)
    gains[b[0]["kind"]].append((a1 + a2) / (b1 + b2) - 1)
bad = sum(not x["ids_ok"] for x in legs)
ci = {}
for kind, v in gains.items():
    random.seed(1)
    boot = sorted(st.mean(random.choices(v, k=len(v))) for _ in range(20000))
    ci[kind] = boot[500], boot[19499]
    print(f"BLOCKS {kind} {len(v)} mean {100 * st.mean(v):+.3f}% median {100 * st.median(v):+.3f}% sd {100 * st.stdev(v):.3f}% "
          f"faster {sum(x > 0 for x in v)}/{len(v)} 95% interval [{100 * ci[kind][0]:+.3f}, {100 * ci[kind][1]:+.3f}]")
if (len(gains["test"]), len(gains["null"])) != (want_test, want_null):
    print("VERDICT NO DATA: the run is not complete")
elif bad:
    print(f"VERDICT FAIL: {bad} legs with other tokens")
elif ci["null"][0] > 0:
    print("VERDICT FAIL: the null blocks show a gain too, so the method is biased")
elif ci["test"][0] > 0:
    print("VERDICT PASS: tokens identical and the 95% interval is above zero")
else:
    print("VERDICT FAIL: the 95% interval is not above zero")
