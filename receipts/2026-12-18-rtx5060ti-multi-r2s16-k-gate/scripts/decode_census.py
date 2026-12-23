"""Decode-only per-kernel census of an MLX_OMARCHY_GPU_PROFILE trace.
A dispatch belongs to decode when its submission's host time lies between the decode_start and decode_done markers
(the analyzer's attribution rule). GPU time per dispatch is t1 - t0 (the timing mode used for non-Apple devices).
Usage: decode_census.py TRACE.ndjson MARKERS.jsonl [TOP]"""
import collections
import json
import sys


def main():
    trace, markers = sys.argv[1], sys.argv[2]
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    mk = {}
    ntok = 0
    for ln in open(markers, encoding="utf-8"):
        m = json.loads(ln)
        mk.setdefault(m["p"], m["t"])
        if m["p"] == "tok":
            ntok += 1
    lo, hi = mk["decode_start"], mk["decode_done"]
    names, submits, disp = None, {}, []
    for ln in open(trace, encoding="utf-8"):
        r = json.loads(ln)
        k = r.get("k")
        if k == "kn":
            names = r["names"]
        elif k == "s":
            submits[r["s"]] = r["t"]
        elif k == "d" and "t0" in r:
            disp.append(r)
    per = collections.defaultdict(lambda: [0, 0])
    shapes = collections.defaultdict(collections.Counter)
    total = n = 0
    for d in disp:
        t = submits.get(d["s"])
        if t is None or not lo <= t <= hi:
            continue
        ns = d["t1"] - d["t0"]
        nm = names[d["e"]]
        per[nm][0] += 1
        per[nm][1] += ns
        shapes[nm][(d["gx"], d["gy"], d["gz"])] += 1
        total += ns
        n += 1
    intervals = max(ntok - 1, 1)
    print(f"decode dispatches={n} tokens={ntok} per-token: dispatches={n / intervals:.1f} gpu-sum={total / intervals / 1e6:.3f} ms")
    print(f"{'kernel':58s} {'n/tok':>6s} {'us/tok':>9s} {'share':>6s} {'mean us':>8s}  top grid")
    for nm, (c, ns) in sorted(per.items(), key=lambda kv: -kv[1][1])[:top]:
        g, gc = shapes[nm].most_common(1)[0]
        print(f"{nm:58s} {c / intervals:6.1f} {ns / intervals / 1e3:9.1f} {100 * ns / total:5.1f}% {ns / c / 1e3:8.1f}  {g} x{gc}")


main()
