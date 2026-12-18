"""Which budget cuts a prefill pass: work-groups per submission and kernel classes in the prefill window of a GPU-profile trace.
The prefill window is every dispatch whose submission precedes the decode_start marker. A kernel counts as 'prefill-class' by the same
name rule as is_prefill_work_kernel_name in encoder.h.
Usage: prefill_submits.py TRACE.ndjson MARKERS.jsonl"""
import collections
import json
import sys


def is_prefill(name):
    return (name.startswith(("QmmPrefill", "GatherQmmTile", "SdpaCausalFlash", "GatedDeltaPrefill"))
            or name in ("QmmF32", "QmmF16", "QmmBF16")
            or (name.startswith("Matmul") and not name.startswith("MatmulVec")))


def main():
    trace, markers = sys.argv[1], sys.argv[2]
    mk = {}
    with open(markers, encoding="utf-8") as f:
        for ln in f:
            m = json.loads(ln)
            mk.setdefault(m["p"], m["t"])
    lo = mk["decode_start"]
    names, submits, disp = None, {}, []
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
    pre = [r for r in disp if submits.get(r["s"], 1 << 62) < lo]
    by_sub = collections.OrderedDict()
    for r in pre:
        by_sub.setdefault(r["s"], []).append(r)
    cls = collections.Counter()
    wg_cls = collections.Counter()
    for r in pre:
        nm = names[r["e"]]
        c = "prefill-class" if is_prefill(nm) else "other"
        cls[c] += 1
        wg_cls[c] += r["gx"] * r["gy"] * r["gz"]
    print(f"prefill window: dispatches={len(pre)} submissions={len(by_sub)}")
    print(f"dispatches by class: {dict(cls)}; work-groups by class: {dict(wg_cls)}")
    print("work-groups per submission (first 12):", [sum(d['gx'] * d['gy'] * d['gz'] for d in v) for v in list(by_sub.values())[:12]])
    firsts = []
    for v in list(by_sub.values())[:6]:
        nm = [names[d["e"]] for d in v]
        idx = next((i for i, n in enumerate(nm) if is_prefill(n)), None)
        wg_before = sum(d["gx"] * d["gy"] * d["gz"] for d in v[:idx]) if idx is not None else None
        firsts.append((len(v), idx, wg_before))
    print("per submission (dispatches, index of first prefill-class kernel, work-groups before it):", firsts)
    top = collections.Counter()
    for r in pre:
        top[names[r["e"]]] += r["gx"] * r["gy"] * r["gz"]
    print("top kernels by work-groups:", [(n, w) for n, w in top.most_common(6)])


main()
