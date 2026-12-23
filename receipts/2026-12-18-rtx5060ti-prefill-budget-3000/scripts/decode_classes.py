"""Decode window of a GPU-profile trace: which dispatches the scheduler classes as prefill work, and work-groups per submission.
Class rule = is_prefill_work_kernel_name in encoder.h. Decode window = dispatches whose submission lies between the decode_start and
decode_done markers. Usage: decode_classes.py TRACE.ndjson MARKERS.jsonl"""
import collections
import json
import statistics
import sys


def is_prefill(name):
    return (name.startswith(("QmmPrefill", "GatherQmmTile", "SdpaCausalFlash", "GatedDeltaPrefill"))
            or name in ("QmmF32", "QmmF16", "QmmBF16")
            or (name.startswith("Matmul") and not name.startswith("MatmulVec")))


def main():
    trace, markers = sys.argv[1], sys.argv[2]
    mk, ntok = {}, 0
    with open(markers, encoding="utf-8") as f:
        for ln in f:
            m = json.loads(ln)
            mk.setdefault(m["p"], m["t"])
            ntok += m["p"] == "tok"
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
    dec = [r for r in disp if lo <= submits.get(r["s"], -1) <= hi]
    iv = max(ntok - 1, 1)
    pre = collections.Counter(names[r["e"]] for r in dec if is_prefill(names[r["e"]]))
    wg_pre = sum(r["gx"] * r["gy"] * r["gz"] for r in dec if is_prefill(names[r["e"]]))
    wg_all = sum(r["gx"] * r["gy"] * r["gz"] for r in dec)
    print(f"decode: dispatches/token={len(dec) / iv:.1f} work-groups/token={wg_all / iv:.0f} "
          f"prefill-class dispatches/token={sum(pre.values()) / iv:.1f} work-groups/token={wg_pre / iv:.0f}")
    print("prefill-class kernels in decode (per token):", {n: round(c / iv, 2) for n, c in pre.most_common(8)})
    by_sub = collections.defaultdict(list)
    for r in dec:
        by_sub[r["s"]].append(r)
    sizes = [sum(d["gx"] * d["gy"] * d["gz"] for d in v) for v in by_sub.values()]
    flagged = sum(1 for v in by_sub.values() if any(is_prefill(names[d["e"]]) for d in v))
    print(f"submissions in window={len(sizes)} per token={len(sizes) / iv:.2f}; with a prefill-class kernel: {flagged}; "
          f"work-groups per submission median={statistics.median(sizes):.0f} max={max(sizes)}")


main()
