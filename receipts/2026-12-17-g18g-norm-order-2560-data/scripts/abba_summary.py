"""Summarize one ABBA directory of per-leg JSON files (legN-A.json / legN-B.json): per-leg prompt tok/s (median of the leg's
reps), the per-round B/A ratio, the overall ratio of arm medians, the resolved prefill steps, which mlx_lm tree each arm loaded,
peak memory, and whether the first-token logprobs and greedy ids agree within and across arms."""
import json
import re
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
legs = []
for p in sorted(d.glob("leg*-*.json"), key=lambda p: int(re.search(r"leg(\d+)-", p.name).group(1))):
    m = re.match(r"leg(\d+)-([AB])\.json", p.name)
    row = json.loads(p.read_text())
    legs.append({"n": int(m.group(1)), "arm": m.group(2), "tps": statistics.median(r["prompt_tps"] for r in row["rows"]),
                 "reps": [r["prompt_tps"] for r in row["rows"]], "lp": {r["first_logprobs_sha16"] for r in row["rows"]},
                 "ids": {r["ids_sha16"] for r in row["rows"]}, "peak_gib": row["peak_gib"],
                 "steps": row["resolved_steps"], "path": row["mlx_lm_path"], "mlx": row["mlx"]})
print(f"{'leg':>3} {'arm':>3} {'tok/s (median of reps)':>24} {'reps':>16} {'resolved step':>14} {'peak GiB':>9}")
for g in legs:
    print(f"{g['n']:>3} {g['arm']:>3} {g['tps']:>24.2f} {str(g['reps']):>16} {str(g['steps']):>14} {g['peak_gib']:>9}")
a = [g["tps"] for g in legs if g["arm"] == "A"]
b = [g["tps"] for g in legs if g["arm"] == "B"]
print(f"\nlegs: A={len(a)} B={len(b)}")
print(f"A median {statistics.median(a):.2f} mean {statistics.mean(a):.2f} range {min(a):.2f}-{max(a):.2f}")
print(f"B median {statistics.median(b):.2f} mean {statistics.mean(b):.2f} range {min(b):.2f}-{max(b):.2f}")
print(f"B/A of medians {statistics.median(b) / statistics.median(a):.4f}   B/A of means {statistics.mean(b) / statistics.mean(a):.4f}")
rounds = [legs[i:i + 4] for i in range(0, len(legs), 4)]
for i, r in enumerate(rounds, 1):
    ra = [g["tps"] for g in r if g["arm"] == "A"]
    rb = [g["tps"] for g in r if g["arm"] == "B"]
    if ra and rb:
        print(f"round {i} (B A A B): A {statistics.mean(ra):.2f}  B {statistics.mean(rb):.2f}  B/A {statistics.mean(rb) / statistics.mean(ra):.4f}")
print("resolved steps  A:", sorted({tuple(g['steps']) for g in legs if g['arm'] == 'A'}), " B:", sorted({tuple(g['steps']) for g in legs if g['arm'] == 'B'}))
print("mlx wheel       A:", sorted({g['mlx'] for g in legs if g['arm'] == 'A'}), " B:", sorted({g['mlx'] for g in legs if g['arm'] == 'B'}))
print("mlx_lm tree     A:", sorted({g['path'] for g in legs if g['arm'] == 'A'}), " B:", sorted({g['path'] for g in legs if g['arm'] == 'B'}))
print("first-token logprobs sha16  A:", sorted({x for g in legs if g['arm'] == 'A' for x in g['lp']}), " B:", sorted({x for g in legs if g['arm'] == 'B' for x in g['lp']}))
print("greedy ids sha16            A:", sorted({x for g in legs if g['arm'] == 'A' for x in g['ids']}), " B:", sorted({x for g in legs if g['arm'] == 'B' for x in g['ids']}))
print("peak GiB  A:", sorted({g['peak_gib'] for g in legs if g['arm'] == 'A'}), " B:", sorted({g['peak_gib'] for g in legs if g['arm'] == 'B'}))
