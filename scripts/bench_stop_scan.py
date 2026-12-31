#!/usr/bin/env python3
"""Matched ABBA benchmark for omarchy_mlx.stop_scan (Joshua #17938, Track 3).

Per-step stop-sequence checking across a batch of streaming decode sessions:
NaiveStopScan rescans the whole accumulated text for every stop string on
every feed — O(len x stops) per session per token; StopScan str.find-scans
only the new bytes plus a longest-stop tail window — O((piece + max_stop) x stops).
Both timings cover the whole per-step sequence: one feed() plus one match
query per session, exactly what a streaming response's stop check costs.

    python3 scripts/bench_stop_scan.py [--batch 16] [--stops 5] [--steps 2048] [--rounds 7]
"""
import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.stop_scan import NaiveStopScan, StopScan

STOP_SET = ["<|im_end|>", "<|endoftext|>", "\n\nHuman:", "</tool_call>", "STOP"]
WORDS = ("the quick brown fox jumps over a lazy dog while agents plan "
         "tools call search write read results stream").split()


def piece(session, step):
    """A deterministic detokenizer-like delta: a few characters per step."""
    w = WORDS[(session * 31 + step * 7) % len(WORDS)]
    return w[: 2 + (step * session + step) % 9]


def run(cls, batch, stops, steps):
    scans = [cls(stops) for _ in range(batch)]
    hits = 0
    for step in range(steps):
        for s in range(batch):
            r = scans[s].feed(piece(s, step))
            if r is not None:
                hits += 1
    return hits


def abba(cls_a, cls_b, batch, stops, steps, rounds):
    ta, tb = [], []
    for _ in range(rounds):
        gc.collect()
        t = time.perf_counter()
        ha = run(cls_a, batch, stops, steps)
        ta.append(time.perf_counter() - t)
        t = time.perf_counter()
        hb = run(cls_b, batch, stops, steps)
        tb.append(time.perf_counter() - t)
        t = time.perf_counter()
        hb2 = run(cls_b, batch, stops, steps)
        tb.append(time.perf_counter() - t)
        t = time.perf_counter()
        ha2 = run(cls_a, batch, stops, steps)
        ta.append(time.perf_counter() - t)
        assert ha == hb == ha2 == hb2, (ha, hb, ha2, hb2)
    return statistics.median(ta), statistics.median(tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--stops", type=int, default=len(STOP_SET))
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    stops = STOP_SET[: args.stops]
    a, b = abba(NaiveStopScan, StopScan, args.batch, stops, args.steps, args.rounds)
    print(f"sessions={args.batch} stops={len(stops)} feeds={args.steps}")
    print(f"naive rescan:   {a * 1e3:.1f} ms/round  ({a * 1e6 / (args.batch * args.steps):.0f} us/session-feed)")
    print(f"tail window scan:  {b * 1e3:.1f} ms/round  ({b * 1e6 / (args.batch * args.steps):.0f} us/session-feed)")
    print(f"speedup: {a / b:.1f}x   reduction: {100 * (1 - b / a):.1f}%")


if __name__ == "__main__":
    main()
