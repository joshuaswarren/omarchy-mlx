"""Summarise the main (BB) vs B60 prefill budget 30000 (BF) row-built comparison from leg-<model>-ctx<ctx>-<warm|rN>-<BB|BF>.log.
Per (model, ctx) and metric (prefill_tps, decode_tps): median and mean over the rotated rounds for both arms (warm leg excluded), the
median of the paired per-round ratio BF/BB, how many rounds BF won, and whether every leg of the cell shares one greedy ids hash.
Usage: lat_table.py DIR [ROUNDS=5]"""
import collections
import pathlib
import re
import statistics
import sys

NAME = re.compile(r"^leg-(.+)-ctx(\d+)-(warm|r\d+)-(BB|BF)\.log$")
METRICS = {"prefill_tps": re.compile(r'"prefill_tps": ([0-9.]+)'), "decode_tps": re.compile(r'"decode_tps": ([0-9.]+)')}
SHA = re.compile(r"generated_ids sha256:([0-9a-f]+)")


def main():
    d = pathlib.Path(sys.argv[1])
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    tags = [f"r{i}" for i in range(1, rounds + 1)]
    cells = collections.defaultdict(dict)
    for p in sorted(d.glob("leg-*.log")):
        m = NAME.match(p.name)
        if not m:
            continue
        model, ctx, tag, arm = m.groups()
        text = p.read_text(encoding="utf-8", errors="replace")
        vals = {k: rx.search(text) for k, rx in METRICS.items()}
        s = SHA.search(text)
        if not (all(vals.values()) and s):
            print("LEG WITHOUT A RESUBF:", p.name)
            continue
        cells[(model, int(ctx))][(arm, tag)] = ({k: float(v.group(1)) for k, v in vals.items()}, s.group(1))
    allr = {k: [] for k in METRICS}
    for (model, ctx), legs in sorted(cells.items()):
        shas = {v[1] for v in legs.values()}
        print(f"== {model} ctx{ctx}: legs={len(legs)} distinct-ids-hashes={len(shas)}")
        for k in METRICS:
            lb = [legs[("BB", t)][0][k] for t in tags if ("BB", t) in legs]
            lt = [legs[("BF", t)][0][k] for t in tags if ("BF", t) in legs]
            ratios = [legs[("BF", t)][0][k] / legs[("BB", t)][0][k] for t in tags if ("BB", t) in legs and ("BF", t) in legs]
            allr[k].append(statistics.median(ratios))
            print(f"   {k:11s} BB med {statistics.median(lb):8.2f} mean {statistics.mean(lb):8.2f} | BF med {statistics.median(lt):8.2f} "
                  f"mean {statistics.mean(lt):8.2f} | median paired ratio {100 * (statistics.median(ratios) - 1):+6.2f}% "
                  f"wins {sum(r > 1 for r in ratios)}/{len(ratios)}  ratios " + " ".join(f"{r:.3f}" for r in ratios))
    for k, v in allr.items():
        print(f"cells: {k} median paired ratio per cell, min {100 * (min(v) - 1):+.2f}% mean {100 * (statistics.mean(v) - 1):+.2f}% max {100 * (max(v) - 1):+.2f}%")


main()
