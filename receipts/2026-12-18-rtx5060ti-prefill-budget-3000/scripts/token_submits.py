"""Work-groups and dispatch counts of every submission of one steady-state decode token of a GPU-profile trace.
Usage: token_submits.py TRACE.ndjson MARKERS.jsonl [TOKEN_INDEX=10]"""
import json
import sys


def main():
    trace, markers = sys.argv[1], sys.argv[2]
    tok = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    mk = {}
    with open(markers, encoding="utf-8") as f:
        for ln in f:
            m = json.loads(ln)
            mk.setdefault(m["p"], m["t"])
    lo, hi = mk["decode_start"], mk["decode_done"]
    names, submits, disp = [], {}, []
    with open(trace, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            k = r.get("k")
            if k == "kn":
                names = r["names"]
            elif k == "s":
                submits[r["s"]] = r["t"]
            elif k == "d":
                disp.append(r)
    dec = sorted((r for r in disp if lo <= submits.get(r["s"], -1) <= hi), key=lambda r: r["t0"] if "t0" in r else 0)
    ends = [i for i, r in enumerate(dec) if names[r["e"]] == "ArgReduceCombine"]
    a, b = ends[tok], ends[tok + 1]
    token = dec[a + 1 : b + 1]
    subs = []
    for r in token:
        if not subs or subs[-1][0] != r["s"]:
            subs.append([r["s"], 0, 0, names[r["e"]], names[r["e"]]])
        subs[-1][1] += 1
        subs[-1][2] += r["gx"] * r["gy"] * r["gz"]
        subs[-1][4] = names[r["e"]]
    print(f"token {tok}: dispatches={len(token)} work-groups={sum(s[2] for s in subs)} submissions={len(subs)}")
    for s in subs:
        print(f"  submission: dispatches={s[1]:4d} work-groups={s[2]:6d}  first={s[3]}  last={s[4]}")


main()
