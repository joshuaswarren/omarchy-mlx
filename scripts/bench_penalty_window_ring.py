#!/usr/bin/env python3
"""Matched ABBA benchmark for omarchy_mlx.penalty_window_ring (Joshua #17938).

Standalone Python bookkeeping, not a serving or logits benchmark. Each
timed push evicts a token. The naive window rebuilds ``Counter(hist[-W:])`` plus a handful
of membership probes every step - O(W) per session per token; the ring
keeps the count table incrementally - O(1) push, O(1) probes. Timed as
the full per-step batch: token append, frequency snapshot (a copy even
for the ring), and a fixed set of probes.

    python3 scripts/bench_penalty_window_ring.py [--window 512] [--batch 32] [--steps 512] [--rounds 7]
"""
import argparse
import gc
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.penalty_window_ring import NaivePenaltyWindow, PenaltyWindowRing

PROBES = 8  # per-token membership/count probes the penalty pass issues


def batch(cls, window, batch_size, steps, tokens):
    """One timed batch: identical work issued to both engines - same push
    order, same frequency-map reads, same probe set."""
    wins = [cls(window) for _ in range(batch_size)]
    for w in wins:
        for tok in tokens[:window]:
            w.push(tok)
    per = []
    for i in range(window, window + steps):
        t0 = time.perf_counter_ns()
        for w in wins:
            w.push(tokens[i])
            w.frequencies()
        probes = tokens[i + 1:i + 1 + PROBES]
        for w in wins:
            for tok in probes:
                w.contains(tok)
                w.count(tok)
        per.append(time.perf_counter_ns() - t0)
    return statistics.median(per)


def parity(window, batch_size, steps, tokens):
    naive = [NaivePenaltyWindow(window) for _ in range(batch_size)]
    rings = [PenaltyWindowRing(window) for _ in range(batch_size)]
    for i in range(window + steps):
        for s in range(batch_size):
            naive[s].push(tokens[i])
            rings[s].push(tokens[i])
            if i % 97 == 0 or i in (window, window + steps - 1):
                assert rings[s].frequencies() == naive[s].frequencies(), \
                    f"frequencies diverged at step {i} session {s}"
            for tok in tokens[max(0, i - 3):i + 1]:
                assert rings[s].contains(tok) == naive[s].contains(tok), \
                    f"contains({tok}) diverged at step {i} session {s}"
                assert rings[s].count(tok) == naive[s].count(tok), \
                    f"count({tok}) diverged at step {i} session {s}"
            assert len(rings[s]) == len(naive[s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--vocab", type=int, default=64)
    a = ap.parse_args()

    # sampled next-token ids, a smallish effective vocab so duplicate
    # hits (the eviction-decay edge) show up constantly
    rng = random.Random(0)
    tokens = [rng.randrange(a.vocab) for _ in range(a.window + a.steps + PROBES)]

    gc.disable()
    try:
        parity(a.window, a.batch, a.steps, tokens)
        batch(NaivePenaltyWindow, a.window, a.batch, a.steps, tokens)  # warmup
        batch(PenaltyWindowRing, a.window, a.batch, a.steps, tokens)
        old, new, savings = [], [], []
        for _ in range(a.rounds):
            a1 = batch(NaivePenaltyWindow, a.window, a.batch, a.steps, tokens)
            b1 = batch(PenaltyWindowRing, a.window, a.batch, a.steps, tokens)
            b2 = batch(PenaltyWindowRing, a.window, a.batch, a.steps, tokens)
            a2 = batch(NaivePenaltyWindow, a.window, a.batch, a.steps, tokens)
            old += [a1, a2]
            new += [b1, b2]
            savings.append(100 * (1 - (b1 + b2) / (a1 + a2)))
        naive, ring = statistics.median(old), statistics.median(new)
        print(f"standalone steady-state window={a.window} vocab={a.vocab} "
              f"batch={a.batch} steps={a.steps} "
              f"({a.steps * a.batch} session-steps)")
        print(f"  naive  per-step batch: {naive:>10.0f} ns")
        print(f"  ring   per-step batch: {ring:>10.0f} ns")
        print(f"  matched median reduction: {statistics.median(savings):.1f}% "
              f"({a.rounds} ABBA blocks, warmup in place)")
        print(f"  speedup: {naive / ring:.1f}x")
    finally:
        gc.enable()


if __name__ == "__main__":
    main()
