"""Summarise a batch-work dose sweep from its per-leg logs (leg-<model>-<tag>-<arm>.log in a directory).
Per model: median and mean tok/s per arm over the rotated rounds (warm leg excluded), each arm's median relative to arm N (shipped row),
the per-round paired ratio to N, and whether every leg shares one greedy ids hash.
Usage: dose_table.py DIR [ROUNDS=3]"""
import collections
import pathlib
import re
import statistics
import sys

NAME = re.compile(r"^leg-(.+)-(warm|r\d+)-(N|D\d+)\.log$")
TPS = re.compile(r"decode ([0-9.]+) tok/s over (\d+) tokens")
SHA = re.compile(r"generated_ids sha256:([0-9a-f]+)")


def main():
    d = pathlib.Path(sys.argv[1])
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tags = [f"r{i}" for i in range(1, rounds + 1)]
    rows = collections.defaultdict(dict)
    missing = []
    for p in sorted(d.glob("leg-*.log")):
        m = NAME.match(p.name)
        if not m:
            continue
        model, tag, arm = m.groups()
        text = p.read_text(encoding="utf-8", errors="replace")
        t, s = TPS.search(text), SHA.search(text)
        if not (t and s):
            missing.append(p.name)
            continue
        rows[model][(arm, tag)] = (float(t.group(1)), s.group(1))
    for model, legs in rows.items():
        arms = sorted({a for a, _ in legs}, key=lambda a: (a != "N", int(a[1:]) if a != "N" else 0))
        shas = {v[1] for v in legs.values()}
        print(f"== {model}: legs={len(legs)} distinct-ids-hashes={len(shas)} {sorted(shas)}")
        per = {a: [legs[(a, t)][0] for t in tags if (a, t) in legs] for a in arms}
        base = statistics.median(per["N"])
        print(f"{'arm':5s} {'n':>2s} {'median':>8s} {'mean':>8s} {'min':>8s} {'max':>8s} {'vs N':>7s}  per-round ratio to N")
        for a in arms:
            v = per[a]
            ratios = [legs[(a, t)][0] / legs[("N", t)][0] for t in tags if (a, t) in legs and ("N", t) in legs]
            print(f"{a:5s} {len(v):2d} {statistics.median(v):8.2f} {statistics.mean(v):8.2f} {min(v):8.2f} {max(v):8.2f} "
                  f"{100 * (statistics.median(v) / base - 1):+6.2f}%  " + " ".join(f"{r:.3f}" for r in ratios))
    if missing:
        print("LEGS WITHOUT A RESULT:", *missing, sep="\n  ")


main()
