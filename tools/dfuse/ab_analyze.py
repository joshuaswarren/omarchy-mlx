#!/usr/bin/env python3
"""DispatchFuse A/B analyzer: paired deltas, ranges, greedy-token overlap
(numerics gate), digest flags from a run_ab results dir.
usage: ab_analyze.py <results-dir> [results-dir ...]
Supply directories from one logical sweep. Repeated model/depth/round/arm
cells are ambiguous; analyze independent sweeps separately.
"""
import json
import re
import statistics
import sys
from pathlib import Path

LABEL = re.compile(r"^(?:\w+-)?d(\d+)-r(\d+)-(ctl|on|neu)(\d\w*)$")


class AmbiguousReceipt(ValueError):
    """Two complete receipts claim the same sweep cell."""


def main(argv=None):
    dirs = sys.argv[1:] if argv is None else argv
    rows = {}  # (model, depth, kind) -> list of (dir, label, round, rate, dig, toks)
    sources = {}  # (model, depth, round, kind) -> path to the complete receipt
    for d in dict.fromkeys(Path(arg).resolve() for arg in dirs):
        for p in sorted(d.glob("*.json")):
            lab = p.stem
            m = LABEL.match(lab)
            if not m:
                continue
            depth, rnd, kind, model = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            with p.open(encoding="utf-8") as f:
                r = json.load(f)
            rate = (r.get("decode_tok_rate") or {}).get("median")
            if rate is None:
                continue  # a partial cell: named like an arm but never finished a decode
            key = (model, depth, rnd, kind)
            if key in sources:
                raise AmbiguousReceipt(
                    f"ambiguous receipt for model={model} depth={depth} round={rnd} arm={kind}: "
                    f"{sources[key]} and {p}. Analyze independent sweeps separately."
                )
            sources[key] = p
            dig = r.get("ordered_records_sha256")
            toks = [rec.get("output_ids") or [] for rec in r.get("per_prompt", [])]
            rows.setdefault((model, depth, kind), []).append((d, lab, rnd, rate, dig, toks))
    for (model, depth) in sorted({(k[0], k[1]) for k in rows}):
        ctl = rows.get((model, depth, "ctl"), [])
        on = rows.get((model, depth, "on"), [])
        neu = rows.get((model, depth, "neu"), [])
        if not ctl and not on:
            continue
        cr = [x[3] for x in ctl]
        orr = [x[3] for x in on]
        print(f"\n== {model} d{depth}: n_ctl={len(cr)} n_on={len(orr)}")
        deltas = []
        overlaps = []
        ctl_by_round = {x[2]: x for x in ctl}
        on_by_round = {x[2]: x for x in on}
        # pair the run rounds, not file positions: a round saved on one side
        # only (or r10 sorting before r2) must not misalign every later pair
        for r in sorted(set(ctl_by_round) ^ set(on_by_round)):
            side = "ctl" if r in ctl_by_round else "on"
            print(f"  round r{r}: exists only on the {side} side - no pair, skipped")
        for r in sorted(set(ctl_by_round) & set(on_by_round)):
            _, _, _, orate, odig, otok = on_by_round[r]
            _, _, _, crate, cdig, ctok = ctl_by_round[r]
            if not crate:
                print(f"  round r{r}: ctl rate is 0 - no delta, skipped")
                continue
            deltas.append((orate - crate, crate))
            digest_state = "MISSING" if not odig or not cdig else "SAME" if odig == cdig else "DIFF"
            ov = 0.0
            if otok and ctok and len(otok) == len(ctok):
                tot = same = 0
                for a, b in zip(otok, ctok):
                    tot += max(len(a), len(b))
                    same += sum(1 for x, y in zip(a, b) if x == y)
                ov = 100.0 * same / tot if tot else 0.0
            overlaps.append((ov, digest_state == "SAME"))
            print(f"  pair r{r}: on={orate:.2f} ctl={crate:.2f} "
                  f"delta={100*(orate-crate)/crate:+.2f}% "
                  f"greedy_ident={ov:.2f}% digests_{digest_state}")
        if deltas:
            # the denominators are the SAME rounds that produced deltas — a
            # crate==0 skip mid-sequence must not shift later deltas onto the
            # wrong ctl rate (or divide by zero)
            med = statistics.median(d for d, _ in deltas)
            pct = statistics.median([100 * d / c for d, c in deltas])
            print(f"  CTL range [{min(cr):.2f},{max(cr):.2f}] med={statistics.median(cr):.2f} | "
                  f"ON range [{min(orr):.2f},{max(orr):.2f}] med={statistics.median(orr):.2f} | "
                  f"paired delta med={med:+.3f} tok/s = {pct:+.2f}%")
            disjoint = min(orr) > max(cr)
            print(f"  ranges_disjoint={disjoint} "
                  + (f"greedy_min_ident={min(o[0] for o in overlaps):.2f}% "
                     f"all_digests_same={all(o[1] for o in overlaps)}"
                     if overlaps else
                     "greedy_min_ident=n/a all_digests_same=n/a (no pairs compared)"))
        if neu:
            print(f"  NEU med={statistics.median([x[3] for x in neu]):.2f} "
                  f"n={len(neu)}")


if __name__ == "__main__":
    try:
        main()
    except AmbiguousReceipt as error:
        sys.exit(f"ab_analyze: {error}")
