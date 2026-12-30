#!/usr/bin/env python3
"""Matched ABBA benchmark for omarchy_mlx.detok_fast (Joshua #18301).

Per-token detokenization across a batch of streaming decode sessions:
StockBPE (the vendored BPEStreamingDetokenizer) re-maps its accumulated
piece string through the byte-decoder dict char by char on every add_token;
FastBPE precomputes each piece's byte image once and only appends bytes.
Both timings cover what a streaming response costs per token: one
add_token() plus one last_segment read per session.

    python3 scripts/bench_detok_fast.py [--batch 16] [--steps 8192] [--rounds 7]
"""
import argparse
import copy
import gc
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omarchy_mlx.detok_fast import FastBPE, StockBPE, _byte_decoder


class _Vocab:
    """Deterministic byte-level-BPE-ish pieces over the decoder alphabet."""

    def __init__(self, n=32000):
        alphabet = list(_byte_decoder())
        rng = random.Random(0xBEEF)
        self.pieces = alphabet + [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 7)))
            for _ in range(n - len(alphabet))
        ]

    def __len__(self):
        return len(self.pieces)

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]


def run(proto, batch, steps):
    # Server pattern: one prototype detokenizer built at load; each request
    # gets copy.copy + reset, sharing the read-only tables. The prototype
    # is built outside the timed region (it is a model-load cost).
    detoks = [copy.copy(proto) for _ in range(batch)]
    for d in detoks:
        d.reset()
    rng = random.Random(0xC0DE)
    seg_chars = 0
    for _ in range(steps):
        for s in range(batch):
            detoks[s].add_token(rng.randrange(len(proto.tokenmap)))
            seg_chars += len(detoks[s].last_segment)
    for s in range(batch):
        detoks[s].finalize()
        seg_chars += len(detoks[s].last_segment)
    return seg_chars


def abba(proto_a, proto_b, batch, steps, rounds):
    ta, tb = [], []
    for _ in range(rounds):
        gc.collect()
        t = time.perf_counter()
        ha = run(proto_a, batch, steps)
        ta.append(time.perf_counter() - t)
        t = time.perf_counter()
        hb = run(proto_b, batch, steps)
        tb.append(time.perf_counter() - t)
        t = time.perf_counter()
        hb2 = run(proto_b, batch, steps)
        tb.append(time.perf_counter() - t)
        t = time.perf_counter()
        ha2 = run(proto_a, batch, steps)
        ta.append(time.perf_counter() - t)
        assert ha == hb == ha2 == hb2, (ha, hb, ha2, hb2)
    return statistics.median(ta), statistics.median(tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()
    vocab = _Vocab()
    t = time.perf_counter()
    proto_a, proto_b = StockBPE(vocab), FastBPE(vocab)
    init_s = time.perf_counter() - t
    a, b = abba(proto_a, proto_b, args.batch, args.steps, args.rounds)
    n = args.batch * args.steps
    print(f"sessions={args.batch} feeds={args.steps} vocab={len(vocab)}")
    print(f"stock decode:   {a * 1e3:.1f} ms/round  ({a * 1e6 / n:.0f} us/session-token)")
    print(f"piece bytes:    {b * 1e3:.1f} ms/round  ({b * 1e6 / n:.0f} us/session-token)")
    print(f"speedup: {a / b:.1f}x   reduction: {100 * (1 - b / a):.1f}%")
    print(f"(one-time table build {init_s * 1e3:.0f} ms for both prototypes, load-time)")


if __name__ == "__main__":
    main()
