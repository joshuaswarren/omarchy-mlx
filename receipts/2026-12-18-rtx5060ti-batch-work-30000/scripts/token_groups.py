"""Print one decode token's per-dispatch work-group counts (gx*gy*gz, in dispatch order) from a GPU-profile trace as a C++ array.
A token is cut between two consecutive ArgReduceCombine dispatches (the sampling tail).
Usage: token_groups.py TRACE.ndjson MARKERS.jsonl"""
import json
import sys


def main():
    trace, markers = sys.argv[1], sys.argv[2]
    mk = {}
    with open(markers, encoding="utf-8") as f:
        for ln in f:
            m = json.loads(ln)
            mk.setdefault(m["p"], m["t"])
    lo, hi = mk["decode_start"], mk["decode_done"]
    names, submits, disp = None, {}, []
    with open(trace, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            k = r.get("k")
            if k == "kn":
                names = r["names"]
            elif k == "s":
                submits[r["s"]] = r["t"]
            elif k == "d" and "t0" in r:
                disp.append(r)
    d = sorted((r for r in disp if lo <= submits.get(r["s"], -1) <= hi), key=lambda r: r["t0"])
    ends = [i for i, r in enumerate(d) if names[r["e"]] == "ArgReduceCombine"]
    a, b = ends[10], ends[11]  # a steady-state token well inside the window
    tok = d[a + 1 : b + 1]
    groups = [r["gx"] * r["gy"] * r["gz"] for r in tok]
    print(f"// dispatches={len(groups)} total work-groups={sum(groups)}", file=sys.stderr)
    print(", ".join(str(g) for g in groups))


main()
