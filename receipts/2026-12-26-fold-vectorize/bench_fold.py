#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ABBA bench: scalar vs vectorized wo_a-into-wo_b fold.

Arm A is ``_fold_wo_a_into_wo_b_ref`` -- the per-element triple loop the
module shipped. Arm B is the numpy rank-1-accumulation fold. Both run the
same generated operands each rep; the folded matrices must be bit-identical
(NaN-compared equal) every rep.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omarchy_mlx import phase_gate as pg


def same(x, y):
    return all(
        (a == b) or (math.isnan(a) and math.isnan(b))
        for rx, ry in zip(x, y)
        for a, b in zip(rx, ry)
    )


def build(k, n, m, seed):
    rng = random.Random(seed)
    w = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(k)]
    a = [[rng.uniform(-1, 1) for _ in range(m)] for _ in range(k)]
    return w, a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    w, a = build(args.k, args.n, args.m, args.seed)
    golden = pg._fold_wo_a_into_wo_b_ref(w, a)
    assert same(pg.fold_wo_a_into_wo_b(w, a), golden)

    a_ms, b_ms = [], []
    for rep in range(args.reps):
        order = ("ab" if rep % 2 == 0 else "ba")
        for tag in order:
            fn = (
                pg._fold_wo_a_into_wo_b_ref
                if tag == "a"
                else pg.fold_wo_a_into_wo_b
            )
            t0 = time.perf_counter()
            out = fn(w, a)
            ms = (time.perf_counter() - t0) * 1000.0
            assert same(out, golden), f"parity break rep {rep} arm {tag}"
            (a_ms if tag == "a" else b_ms).append(ms)
            print(f"rep {rep} {tag}: {ms:10.2f} ms")

    am, bm = statistics.median(a_ms), statistics.median(b_ms)
    print(f"\nk={args.k} n={args.n} m={args.m} reps={args.reps}")
    print(f"scalar   median {am:10.2f} ms")
    print(f"vector   median {bm:10.2f} ms")
    print(f"speedup {am / bm:8.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
