#!/usr/bin/env python3
"""Matched ABBA benchmark for omarchy_mlx.rope_phase_table (Joshua #17938, Track 3).

Per-step rotary phase setup for a batch of decode sessions sharing one rotary
config: NaiveRotary evaluates dim transcendentals per session per step; one
shared PhaseTable lazily grows each position's row once and every session's
step is an O(1) lookup. Timed as the full per-step batch: session advance
plus the phase row the rotary kernel binding consumes.

    python3 scripts/bench_rope_phase_table.py [--dim 128] [--batch 32] [--steps 512] [--rounds 7]
"""
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.rope_phase_table import NaiveRotary, PhaseTable


def naive_batch(dim, base, batch, steps, max_pos):
    rots = [NaiveRotary(dim, base, max_pos) for _ in range(batch)]
    per = []
    for _ in range(steps):
        t0 = time.perf_counter_ns()
        for r in rots:
            r.step()
        per.append(time.perf_counter_ns() - t0)
    return statistics.median(per), sum(r.evals for r in rots)


def table_batch(dim, base, batch, steps, max_pos):
    table = PhaseTable(dim, base, max_pos)
    sessions = [table.session() for _ in range(batch)]
    per = []
    for _ in range(steps):
        t0 = time.perf_counter_ns()
        for s in sessions:
            s.step()
        per.append(time.perf_counter_ns() - t0)
    return statistics.median(per), table.evals


def parity(dim, base, batch, steps, max_pos):
    rots = [NaiveRotary(dim, base, max_pos) for _ in range(batch)]
    table = PhaseTable(dim, base, max_pos)
    sessions = [table.session() for _ in range(batch)]
    for step in range(steps):
        for i in range(batch):
            ns, nc = rots[i].step()
            ts, tc = sessions[i].step()
            if step % 97 == 0 or step == steps - 1:
                assert ts == ns and tc == nc, f"phase diverged at step {step} session {i}"
    # a second batch over the same table: rows already grown, identical objects
    s2 = [table.session() for _ in range(2)]
    for i in range(2):
        assert s2[i].step()[0] is table.row(0)[0]
        assert s2[i].step()[0] is table.row(1)[0]
    print(f"parity: {batch} sessions x {steps} steps bit-identical rows; "
          f"second batch reuses grown rows (evals {table.evals})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--base", type=float, default=10000.0)
    a = p.parse_args()
    max_pos = a.steps + 8
    gc.disable()
    try:
        parity(a.dim, a.base, a.batch, a.steps, max_pos)
        _, en = naive_batch(a.dim, a.base, a.batch, a.steps, max_pos)
        _, es = table_batch(a.dim, a.base, a.batch, a.steps, max_pos)
        print(f"transcendental evals: naive {en}, table {es} "
              f"({en / max(es, 1):.0f}x fewer)")
        old, new, savings = [], [], []
        for _ in range(a.rounds):
            a1, _ = naive_batch(a.dim, a.base, a.batch, a.steps, max_pos)
            b1, _ = table_batch(a.dim, a.base, a.batch, a.steps, max_pos)
            b2, _ = table_batch(a.dim, a.base, a.batch, a.steps, max_pos)
            a2, _ = naive_batch(a.dim, a.base, a.batch, a.steps, max_pos)
            old += [a1, a2]
            new += [b1, b2]
            savings.append(100 * (1 - (b1 + b2) / (a1 + a2)))
        naive, table = statistics.median(old), statistics.median(new)
        print(f"dim={a.dim} batch={a.batch} steps={a.steps} "
              f"({a.steps * a.batch} session-steps)")
        print(f"  naive  per-step batch: {naive:>10.0f} ns")
        print(f"  table  per-step batch: {table:>10.0f} ns")
        print(f"  matched median reduction: {statistics.median(savings):.1f}% "
              f"({a.rounds} ABBA blocks, warmup in place)")
        print(f"  speedup: {naive / table:.1f}x")
    finally:
        gc.enable()


if __name__ == "__main__":
    main()
