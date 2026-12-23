"""Decode-only per-kernel table: decode_table.py PROFILE.jsonl MARKERS [first_token]"""
import collections
import json
import sys

prof, marks = sys.argv[1], sys.argv[2]
skip = int(sys.argv[3]) if len(sys.argv) > 3 else 8
toks = [m["t"] for m in map(json.loads, open(marks)) if m["p"] == "tok"]
names, disp, subs = [], [], {}
for line in open(prof):
    d = json.loads(line)
    if d["k"] == "kn":
        names = d["names"]
    elif d["k"] == "d":
        disp.append(d)
    elif d["k"] == "q":
        subs[d["s"]] = d["queue_t0"]
lo, hi, n = toks[skip], toks[-2], len(toks) - 2 - skip
use = [d for d in disp if lo <= subs.get(d["s"], 0) < hi]
span = (hi - lo) / n / 1e6
print(f"{n} tokens, {span:.2f} ms/token (instrumented), {len(use)/n:.0f} dispatches, "
      f"{len({d['s'] for d in use})/n:.2f} submissions, {sum(d['bar'] for d in use)/n:.0f} barriers per token")
by = collections.defaultdict(list)
for d in use:
    by[names[d["e"]]].append((d["t1"] - d["t0"]) / 1e3)
total = sum(map(sum, by.values()))
print(f"sum of dispatch times {total/n/1e3:.2f} ms/token")
# union of busy time and idle time between submissions
iv = sorted((d["t0"], d["t1"], d["s"]) for d in use if d["t1"] > d["t0"])
busy, idle_in, idle_out, end, s = 0, 0, 0, iv[0][0], iv[0][2]
for a, b, sub in iv:
    if a > end:
        if sub == s:
            idle_in += a - end
        else:
            idle_out += a - end
    busy += max(0, b - max(a, end))
    end, s = max(end, b), sub
print(f"GPU busy {busy/n/1e6:.2f}, idle inside submissions {idle_in/n/1e6:.2f}, idle between submissions {idle_out/n/1e6:.2f} ms/token")
for name, v in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:26]:
    print(f"{sum(v)/n/1e3:7.3f} ms {100*sum(v)/total:5.1f}%  {len(v)/n:6.1f}x  {sum(v)/len(v):6.1f} us  {name}")
