#!/usr/bin/env python3
"""Matched A/B for the wave-grouping rewrite: argsort vs unique+isin.

Asserts the new one-pass grouping produces exactly the old two-pass
grouping's waves and flat route positions over randomized route tables
(including the routed-but-unrouted-expert shapes the overlap test uses),
then times both paths on realistic per-layer-step route counts. The
receipt carries timings and the parity verdict only — no token text, no
host addresses.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np


def _old_plan(idx: np.ndarray, wave_size: int):
    unique = [int(e) for e in np.unique(idx)]
    waves = [unique[i : i + wave_size] for i in range(0, len(unique), wave_size)]
    positions = []
    for wave in waves:
        mask = np.isin(idx, wave)
        positions.append(np.nonzero(mask)[0])
    return waves, positions


def _new_plan(idx: np.ndarray, wave_size: int):
    order = np.argsort(idx, kind="stable")
    sorted_ids = idx[order]
    boundary = np.empty(sorted_ids.shape, dtype=bool)
    boundary[0] = True
    if sorted_ids.size > 1:
        boundary[1:] = sorted_ids[1:] != sorted_ids[:-1]
    starts = np.nonzero(boundary)[0]
    unique_ids = sorted_ids[starts]
    total = sorted_ids.size
    waves: list[list[int]] = []
    positions: list[np.ndarray] = []
    first = 0
    while first < unique_ids.size:
        last = min(first + wave_size, unique_ids.size)
        stop = starts[last] if last < starts.size else total
        waves.append([int(x) for x in unique_ids[first:last]])
        positions.append(np.sort(order[starts[first]:stop]))
        first = last
    return waves, positions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=40)
    ap.add_argument("--parity-trials", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    mismatches = 0
    for _ in range(args.parity_trials):
        unique_span = int(rng.integers(1, 200))
        n = int(rng.integers(1, 8000))
        idx = rng.integers(0, unique_span, size=n)
        wave_size = int(rng.integers(1, 20))
        old = _old_plan(idx, wave_size)
        new = _new_plan(idx, wave_size)
        same = old[0] == new[0] and len(old[1]) == len(new[1])
        if same:
            for x, y in zip(old[1], new[1]):
                if not np.array_equal(x, y):
                    same = False
                    break
        if not same:
            mismatches += 1

    timings = {}
    for n, experts in ((2048, 128), (8192, 128), (32768, 128)):
        idx = rng.integers(0, experts, size=n)
        wave_size = 8
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            _old_plan(idx, wave_size)
        old_s = (time.perf_counter() - t0) / args.repeat
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            _new_plan(idx, wave_size)
        new_s = (time.perf_counter() - t0) / args.repeat
        timings["routes_%d" % n] = {
            "old_us": round(old_s * 1e6, 1),
            "new_us": round(new_s * 1e6, 1),
            "speedup": round(old_s / new_s, 2) if new_s else None,
        }

    receipt = {
        "parity_trials": args.parity_trials,
        "mismatches": mismatches,
        "timings": timings,
    }
    print(json.dumps(receipt, indent=2))
    if mismatches:
        raise SystemExit("parity failed")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(receipt, fh, indent=2)


if __name__ == "__main__":
    main()
