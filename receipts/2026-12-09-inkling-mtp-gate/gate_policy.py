#!/usr/bin/env python3
"""wFK: replay MTP/plain switching policies over always-MTP round traces (round_trace.py output).

Policy: every probe after a plain stretch starts a run of rounds; the probe round itself is untimed. With
"keep" on, a probe that accepted no draft ends the run at once. A run ends once it has at least MIN timed rounds
and their latest-W tokens-per-plain-step falls below X. The stretch doubles 8..SMAX after a run that ended within
MIN rounds and restarts at 8 after a longer run. The first run starts after an 8-token stretch. Tokens between the
position and the next traced round count as plain steps.
"""
import itertools
import json
import sys


def replay(rounds, plain_ms, total, W, MIN, X, SMAX, keep):
    starts, pos = [], 0
    for _, t, _ in rounds:
        starts.append(pos)
        pos += t
    pos, cost, i, stretch = 0, 0.0, 0, 8
    while pos < total:
        n = min(stretch, total - pos)
        cost += n * plain_ms
        pos += n
        run, probe = [], True
        while pos < total:
            while i < len(rounds) and starts[i] < pos:
                i += 1
            if i == len(rounds):
                cost += (total - pos) * plain_ms
                pos = total
                break
            cost += (starts[i] - pos) * plain_ms
            _, t, ms = rounds[i]
            cost += ms
            pos = starts[i] + t
            i += 1
            if probe:
                probe = False
                if keep and t == 1:
                    break
                continue
            run.append((t, ms))
            w = run[-W:]
            if len(run) >= MIN and sum(x for x, _ in w) * plain_ms / sum(m for _, m in w) < X:
                break
        stretch = min(2 * stretch, SMAX) if len(run) <= MIN else 8
    return cost / total


traces = [json.loads(line) for line in open(sys.argv[1]) if '"prompt"' in line]
grid = list(itertools.product((8,), (1, 2, 3), (1.0,), (64, 128), (False, True)))
rows = []
for W, MIN, X, SMAX, keep in grid:
    res = [replay(tr["rounds"], tr["plain_ms"], sum(t for _, t, _ in tr["rounds"]), W, MIN, X, SMAX, keep)
           / tr["plain_ms"] for tr in traces]
    rows.append((sum(res) / len(res), f"W{W} MIN{MIN} X{X} SMAX{SMAX} keep{int(keep)}", res))
print("ratio to plain (code, chat, sql); always-MTP: " + ", ".join(
    f"{sum(ms for _, _, ms in tr['rounds']) / sum(t for _, t, _ in tr['rounds']) / tr['plain_ms']:.3f}"
    for tr in traces))
for mean, name, res in sorted(rows):
    print(f"{name:32s} mean {mean:.3f}  " + "  ".join(f"{r:.3f}" for r in res))
