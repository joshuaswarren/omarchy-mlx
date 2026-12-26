#!/usr/bin/env python3
"""Matched before/after benchmark for the ``dory2.gdp_step`` vector rewrite.

``gdp_step`` used to pay one ``_round_to`` per element — a per-element
``struct.pack``/``struct.unpack`` round trip for float32, or a per-element
``array('f')`` build for bfloat16, inside the [dv, dk] state loops of every
head of every step. The rewrite rounds each row through one packed pass
(``struct.unpack('>Nf')`` / a single big-integer bfloat16 lane op), keeping
the exact per-element arithmetic.

The bench streams ``steps`` recurrent steps over ``heads`` x [dv, dk]
states for both dtypes, in ABBA order, with the pre-change ``gdp_step``
below verbatim. States are asserted bit-identical (compared as packed
bits, NaN-safe) every round.

Usage:
    python3 scripts/bench_dory2_gdp.py --heads 16 --dv 32 --dk 64 --steps 64
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import omarchy_mlx.dory2 as d2  # noqa: E402


def _old_gdp_step(state, k, v, beta, decay, *, dtype=d2.STATE_DTYPE):
    """Pre-change gdp_step, verbatim: one _round_to per element."""
    if len(k) != len(state[0]) or len(v) != len(state):
        raise ValueError("k must match dk and v must match the state's dv dimension")
    out = []
    for r, row in enumerate(state):
        dec = [d2._round_to(dtype, x * decay) for x in row]
        dot = sum(dec[j] * k[j] for j in range(len(k)))
        upd = [d2._round_to(dtype, beta * d2._round_to(dtype, v[r] - d2._round_to(dtype, dot)) * k[j])
               for j in range(len(k))]
        out.append([d2._round_to(dtype, dec[j] + upd[j]) for j in range(len(k))])
    return out


def _bits(state):
    return b"".join(struct.pack(">d", x) for head in state for row in head for x in row)


def _lcg(seed):
    x = seed
    while True:
        x = (1103515245 * x + 12345) % (2**31)
        yield (x / 2**31) * 2.0 - 1.0


def _run(heads, dv, dk, steps, dtype, old):
    rand = _lcg(11)
    state = d2.new_gdp_state(heads, dv, dk)
    step = _old_gdp_step if old else d2.gdp_step
    for _ in range(steps):
        k = [1.0 + 0.25 * next(rand) for _ in range(dk)]
        v = [[next(rand) + 0.001 * j for j in range(dv)] for _ in range(heads)]
        beta, decay = 0.05, 0.99995
        for h in range(heads):
            state[h] = step(state[h], k, v[h], beta, decay, dtype=dtype)
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--dv", type=int, default=32)
    ap.add_argument("--dk", type=int, default=64)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args(argv)

    for dtype in ("float32", "bfloat16"):
        expected = _bits(_run(a.heads, a.dv, a.dk, a.steps, dtype, old=True))
        times = {"old": [], "new": []}
        for rnd in range(a.rounds):
            order = (("old", "new"), ("new", "old"))[rnd % 2]
            for arm in order:
                t0 = time.perf_counter()
                state = _run(a.heads, a.dv, a.dk, a.steps, dtype, arm == "old")
                times[arm].append(time.perf_counter() - t0)
                assert _bits(state) == expected, \
                    f"parity break in round {rnd} ({arm}, {dtype})"
        old_s = sum(times["old"]) / len(times["old"])
        new_s = sum(times["new"]) / len(times["new"])
        print(f"{dtype}: old {old_s*1000:.0f} ms  new {new_s*1000:.0f} ms  "
              f"speedup {old_s/new_s:.2f}x "
              f"({a.heads} heads x {a.dv}x{a.dk} x {a.steps} steps)")


if __name__ == "__main__":
    main()
