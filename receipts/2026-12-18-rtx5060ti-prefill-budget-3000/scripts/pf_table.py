"""Summarise a prefill-budget dose sweep from its per-leg logs (leg-<model>-ctx<ctx>-<tag>-<arm>.log).
Per (model, ctx): median and mean prefill_tps per arm over the rotated rounds (warm leg excluded), each arm's median relative to arm N
(shipped row), the per-round paired ratio to N, and whether all legs share one greedy ids hash.
Arm labels are mapped to doses per pass: in the first pass P3/P5/P7/P10/P15 are 3000/5000/7500/10000/15000; in the low-dose pass
P05/P1/P15/P2/P3 are 500/1000/1500/2000/3000 (P15 there is 1500). Pass the pass name as the second argument.
Row-built pass ("rb"): N = base main, O = dense 15000 / prefill 10000, A3 = prefill 3000, A5 = prefill 5000 (separate release wheels, no env).
Usage: pf_table.py DIR pass1|pass3|rb [ROUNDS=3] [prefill|decode]"""
import collections
import pathlib
import re
import statistics
import sys

DOSES = {
    "pass1": {"N": 10000, "P3": 3000, "P5": 5000, "P7": 7500, "P10": 10000, "P15": 15000},
    "pass3": {"N": 10000, "P05": 500, "P1": 1000, "P15": 1500, "P2": 2000, "P3": 3000},
    "rb": {"N": 0, "B2": 1, "O": 2, "A3": 3, "A5": 4},
}
LABELS = {"rb": {"N": "base", "B2": "twin", "O": "d15000", "A3": "p3000", "A5": "p5000"}}
NAME = re.compile(r"^leg-(.+)-ctx(\d+)-(warm|r\d+)-(N|B2|O|A3|A5|P\d+)\.log$")
PF = re.compile(r'"prefill_tps": ([0-9.]+)')
SHA = re.compile(r"generated_ids sha256:([0-9a-f]+)")


def main():
    d = pathlib.Path(sys.argv[1])
    dose = DOSES[sys.argv[2]]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    metric = sys.argv[4] if len(sys.argv) > 4 else "prefill"
    global PF
    if metric == "decode":
        PF = re.compile(r'"decode_tps": ([0-9.]+)')
    tags = [f"r{i}" for i in range(1, rounds + 1)]
    cells = collections.defaultdict(dict)
    missing = []
    for p in sorted(d.glob("leg-*.log")):
        m = NAME.match(p.name)
        if not m:
            continue
        model, ctx, tag, arm = m.groups()
        text = p.read_text(encoding="utf-8", errors="replace")
        t, s = PF.search(text), SHA.search(text)
        if not (t and s):
            missing.append(p.name)
            continue
        cells[(model, int(ctx))][(arm, tag)] = (float(t.group(1)), s.group(1))
    for (model, ctx), legs in sorted(cells.items()):
        arms = sorted({a for a, _ in legs}, key=lambda a: (a != "N", dose[a]))
        shas = {v[1] for v in legs.values()}
        print(f"== {model} ctx{ctx}: legs={len(legs)} distinct-ids-hashes={len(shas)}")
        per = {a: [legs[(a, t)][0] for t in tags if (a, t) in legs] for a in arms}
        if not per.get("N"):
            print("   no N legs")
            continue
        base = statistics.median(per["N"])
        print(f"   {'arm':4s} {'dose':>6s} {'n':>2s} {'median':>8s} {'mean':>8s} {'min':>8s} {'max':>8s} {'vs N':>7s}  per-round ratio to N")
        for a in arms:
            v = per[a]
            if not v:
                continue
            ratios = [legs[(a, t)][0] / legs[("N", t)][0] for t in tags if (a, t) in legs and ("N", t) in legs]
            label = LABELS.get(sys.argv[2], {}).get(a) or ("shipped" if a == "N" else str(dose[a]))
            print(f"   {a:4s} {label:>6s} {len(v):2d} {statistics.median(v):8.1f} {statistics.mean(v):8.1f} {min(v):8.1f} {max(v):8.1f} "
                  f"{100 * (statistics.median(v) / base - 1):+6.2f}%  " + " ".join(f"{r:.3f}" for r in ratios))
    if missing:
        print("LEGS WITHOUT A RESULT:", *missing, sep="\n  ")


main()
