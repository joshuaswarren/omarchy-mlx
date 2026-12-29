#!/usr/bin/env python3
"""Matched ABBA benchmark for omarchy_mlx.ngram_block (Joshua #17938, Track 3).

Per-step no-repeat-n-gram blocking across a batch of decode sessions:
NaiveNgramBlock rebuilds the banned set by rescanning the whole history on
every step — O(len) per session per token; NgramBlockTable answers banned()
with one dict probe and push() with one fanout-count increment. Both timings
cover the whole per-step sequence: one banned() query plus one push per
session, exactly what a logits mask application costs.

    python3 scripts/bench_ngram_block.py [--batch 16] [--n 3] [--steps 768] [--rounds 7]
"""
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.ngram_block import NaiveNgramBlock, NgramBlockTable


def toks(session, step):
    """A deterministic token stream with enough repeats to make bans real."""
    return (session * 7919 + step * 37 + (step // 11) * 101 + (step // 29) * (session + 3)) % 131_072


def naive_fullstep(batch, n, steps):
    tabs = [NaiveNgramBlock(n) for _ in range(batch)]
    for s in range(batch):
        tabs[s].seed(range(256 + s))  # a committed prompt tail each
    per = []
    for step in range(steps):
        t0 = time.perf_counter_ns()
        for s in range(batch):
            tabs[s].banned()
            tabs[s].push(toks(s, step))
        per.append(time.perf_counter_ns() - t0)
    return statistics.median(per)


def table_fullstep(batch, n, steps):
    tabs = [NgramBlockTable(n) for _ in range(batch)]
    for s in range(batch):
        tabs[s].seed(range(256 + s))
    per = []
    for step in range(steps):
        t0 = time.perf_counter_ns()
        for s in range(batch):
            tabs[s].banned()
            tabs[s].push(toks(s, step))
        per.append(time.perf_counter_ns() - t0)
    return statistics.median(per)


def parity(batch, n, steps):
    naive = [NaiveNgramBlock(n) for _ in range(batch)]
    table = [NgramBlockTable(n) for _ in range(batch)]
    for s in range(batch):
        naive[s].seed(range(64 + s))
        table[s].seed(range(64 + s))
    for step in range(steps):
        for s in range(batch):
            tok = toks(s, step)
            assert table[s].banned() == naive[s].banned(), f"banned set diverged at step {step} session {s}"
            naive[s].push(tok)
            table[s].push(tok)
        if step % 13 == 0:  # spec-decode partial accept: drop the draft tail
            k = 1 + step % 4
            for s in range(batch):
                for _ in range(min(k, len(naive[s].hist))):
                    naive[s].pop()
                    table[s].pop()
                assert table[s].banned() == naive[s].banned(), "banned set diverged after rollback"
    print(f"parity: banned sets identical on every step across {batch} sessions "
          f"x {steps} tokens, incl. rollback past seeds")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--steps", type=int, default=768)
    p.add_argument("--rounds", type=int, default=7)
    a = p.parse_args()
    gc.disable()
    try:
        parity(a.batch, a.n, a.steps)
        naive_fullstep(a.batch, a.n, a.steps)   # warmup
        table_fullstep(a.batch, a.n, a.steps)
        old, new, savings = [], [], []
        for _ in range(a.rounds):
            a1 = naive_fullstep(a.batch, a.n, a.steps)
            b1 = table_fullstep(a.batch, a.n, a.steps)
            b2 = table_fullstep(a.batch, a.n, a.steps)
            a2 = naive_fullstep(a.batch, a.n, a.steps)
            old += [a1, a2]
            new += [b1, b2]
            savings.append(100 * (1 - (b1 + b2) / (a1 + a2)))
        naive, table = statistics.median(old), statistics.median(new)
        print(f"batch={a.batch} n={a.n} steps={a.steps} "
              f"({a.steps * a.batch} banned+push pairs at ~{256 + a.steps} history)")
        print(f"  naive   full step (banned+push): {naive:>10.0f} ns")
        print(f"  table   full step (banned+push): {table:>10.0f} ns")
        print(f"  matched median full-step reduction: {statistics.median(savings):.1f}% "
              f"({a.rounds} ABBA blocks, warmup in place)")
        print(f"  full-step speedup: {naive / table:.1f}x")
    finally:
        gc.enable()


if __name__ == "__main__":
    main()
