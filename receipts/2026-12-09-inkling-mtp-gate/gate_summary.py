#!/usr/bin/env python3
"""wFK: summary of gate-speed.sh runs (A = main MTP, B = MTP with the plain-decode gate), per prompt and overall.

Each run file holds one JSON line per prompt from gate_speed.py. Per prompt: plain ms/token (median of all runs),
MTP ms/token per leg (mean of its runs), each leg's MTP/plain ratio against its own process's plain time, rounds,
plain tokens, and whether every run kept plain decode's ids (first_divergence null)."""
import collections
import json
import statistics
import sys
from pathlib import Path

runs = collections.defaultdict(list)
for f in sorted(Path(sys.argv[1]).glob("run*-*.jsonl")):
    leg = f.stem.split("-")[1]
    for line in f.read_text().splitlines():
        if line.startswith("{") and '"prompt"' in line:
            runs[leg].append(json.loads(line))
prompts = list(dict.fromkeys(r["prompt"] for r in runs["A"]))
print(f"{'prompt':8s} {'plain':>7s} {'A mtp':>7s} {'B mtp':>7s} {'A/plain':>8s} {'B/plain':>8s} {'B/A':>6s}"
      f" {'B rounds':>8s} {'B plain toks':>12s} ids")
tot = collections.Counter()
for p in prompts:
    a = [r for r in runs["A"] if r["prompt"] == p]
    b = [r for r in runs["B"] if r["prompt"] == p]
    plain = statistics.median([r["plain_ms_per_tok"] for r in a + b])
    am = statistics.mean(r["mtp_ms_per_tok"] for r in a)
    bm = statistics.mean(r["mtp_ms_per_tok"] for r in b)
    ar = statistics.mean(r["mtp_over_plain"] for r in a)
    br = statistics.mean(r["mtp_over_plain"] for r in b)
    same = all(r["first_divergence"] is None for r in a + b)
    tot["plain"] += plain
    tot["A"] += am
    tot["B"] += bm
    print(f"{p:8s} {plain:7.2f} {am:7.2f} {bm:7.2f} {ar:8.3f} {br:8.3f} {bm / am:6.3f}"
          f" {statistics.mean(r['rounds'] for r in b):8.1f} {statistics.mean(r['plain_tokens'] for r in b):12.1f}"
          f" {'same' if same else 'DIFFER'}")
print(f"sum of ms/token over prompts: plain {tot['plain']:.2f}, A {tot['A']:.2f}, B {tot['B']:.2f};"
      f" B/A {tot['B'] / tot['A']:.3f}, B/plain {tot['B'] / tot['plain']:.3f}, A/plain {tot['A'] / tot['plain']:.3f}")
