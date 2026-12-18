"""Inter-dispatch idle gaps inside decode tokens of an MLX_OMARCHY_GPU_PROFILE trace.
Dispatches are sorted by device start t0 inside the decode window; gap = t0[i+1] - t1[i]. Gaps are split by whether the two
dispatches share a submission (same 's'), because a gap across submissions includes host submit latency while a gap inside one
submission is the barrier/ramp bubble.
Usage: gap_census.py TRACE.ndjson MARKERS.jsonl"""
import json
import statistics
import sys


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def main():
    trace, markers = sys.argv[1], sys.argv[2]
    mk, ntok = {}, 0
    with open(markers, encoding="utf-8") as f:
        for ln in f:
            m = json.loads(ln)
            mk.setdefault(m["p"], m["t"])
            ntok += m["p"] == "tok"
    lo, hi = mk["decode_start"], mk["decode_done"]
    submits, disp = {}, []
    with open(trace, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            k = r.get("k")
            if k == "s":
                submits[r["s"]] = r["t"]
            elif k == "d" and "t0" in r:
                disp.append(r)
    d = [r for r in disp if lo <= submits.get(r["s"], -1) <= hi]
    d.sort(key=lambda r: r["t0"])
    same, cross, overlap = [], [], 0
    for a, b in zip(d, d[1:]):
        g = b["t0"] - a["t1"]
        if g < 0:
            overlap += 1
            continue
        (same if a["s"] == b["s"] else cross).append(g)
    iv = max(ntok - 1, 1)
    busy = sum(r["t1"] - r["t0"] for r in d)
    span = d[-1]["t1"] - d[0]["t0"]
    print(f"dispatches={len(d)} tokens={ntok} overlapping-pairs={overlap}")
    print(f"per token: busy={busy / iv / 1e6:.3f} ms span={span / iv / 1e6:.3f} ms idle={(span - busy) / iv / 1e6:.3f} ms")
    for name, v in (("same-submit", same), ("cross-submit", cross)):
        if v:
            print(f"{name:13s} n={len(v):6d} per-token={len(v) / iv:6.1f} sum/token={sum(v) / iv / 1e3:8.1f} us "
                  f"median={statistics.median(v) / 1e3:6.2f} p90={pct(v, .9) / 1e3:7.2f} p99={pct(v, .99) / 1e3:8.2f} max={max(v) / 1e3:9.1f} us")


main()
