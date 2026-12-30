# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Matched ABBA for the gated_delta_seq extra-threadgroup SLC prefetch.

Interleaves legs A (MLX_OMARCHY_GDN_SEQ_PF=0) and B (pf=1) as A,B,B,A so
position effects cancel; each leg replays R reps of the sequential
gated-delta step on LFM3-shaped inputs (vectorized per-channel gamma forces
the seq kernel; T <= 8 and masks also route there).

The flag is a per-dispatch config read: legs pin it with
mx.config.scoped_update so env and thread caches cannot leak between
arms. mx.config accepts unknown keys, so the tool first checks that the
loaded MLX library carries the flag's name and exits with a named message
when it does not: against such a build both arms run one kernel and the
"speedup" is noise. Every rep's result is evaluated, so a leg times reps
kernel runs, not one. A companion parity contract lives in
scripts/check-gdn-seq-slc-pf-exact.py (bit-identical outputs, run it first —
a bench number against a divergent kernel is not evidence).

Usage: python3 tools/gdn-seq-pf-abba.py [--reps 64] [--legs 8] \
          [--hk 16] [--hv 32] [--t 4] [--masked] [--out receipt.json]
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import mlx.core as mx

# scripts/ holds the build check both gdn-seq-pf tools share.
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    os.pardir, "scripts"))
from gdn_seq_pf_build import require_flag  # noqa: E402


def make_inputs(b, t, hk, hv, dk, dv, vecg, masked):
    q = mx.random.normal((b, t, hk, dk)).astype(mx.bfloat16)
    k = mx.random.normal((b, t, hk, dk)).astype(mx.bfloat16)
    v = mx.random.normal((b, t, hv, dv)).astype(mx.bfloat16)
    g = mx.random.normal(
        (b, t, hv, dk) if vecg else (b, t, hv)).astype(mx.float32)
    beta = mx.random.normal((b, t, hv)).astype(mx.bfloat16)
    state = mx.random.normal((b, hv, dv, dk)).astype(mx.float32)
    # uniform's first positional argument is `low`; the shape is a keyword.
    mask = mx.random.uniform(shape=[b, t]) > 0.25 if masked else None
    mx.eval(q, k, v, g, beta, state, mask if mask is not None else mx.array(0))
    return q, k, v, g, beta, state, mask


def leg(pf, args, reps):
    outs = []
    t0 = time.perf_counter()
    with mx.config.scoped_update(MLX_OMARCHY_GDN_SEQ_PF=pf):
        for _ in range(reps):
            out, st = mx.fast.gated_delta_update(
                *args[:5], initial_state=args[5], mask=args[6])
            outs += [out, st]
        # Every rep's result, not the last one: a result nobody evaluates
        # never runs, so keeping only the final pair would time one kernel
        # and reps - 1 graph constructions.
        mx.eval(*outs)
    return time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--legs", type=int, default=8, help="even; default A B B A x2")
    p.add_argument("--b", type=int, default=1)
    p.add_argument("--t", type=int, default=4)
    p.add_argument("--hk", type=int, default=16)
    p.add_argument("--hv", type=int, default=32)
    p.add_argument("--dk", type=int, default=128)
    p.add_argument("--dv", type=int, default=128)
    p.add_argument("--scalar-g", action="store_true")
    p.add_argument("--masked", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if a.reps < 1:
        p.error("--reps must be at least 1: a leg's wall time is divided by reps, "
                "so 0 raises ZeroDivisionError and <0 times nothing")
    if a.legs < 4 or a.legs % 4:
        p.error("--legs must be a positive multiple of 4: the A B B A block is 4 legs, "
                "and a partial block leaves an arm untimed or unbalanced")

    if not hasattr(mx.fast, "gated_delta_update"):
        raise SystemExit("no gated_delta_update in this build")
    require_flag()

    mx.random.seed(0)
    args = make_inputs(a.b, a.t, a.hk, a.hv, a.dk, a.dv, not a.scalar_g, a.masked)

    # Warm both kernel variants before timing so compilation is not a leg.
    leg(0, args, 2)
    leg(1, args, 2)

    pattern = [0 if i % 4 in (0, 3) else 1 for i in range(a.legs)]
    times = {0: [], 1: []}
    for pf in pattern:
        times[pf].append(leg(pf, args, a.reps) / a.reps)

    ms = {pf: [1e3 * t for t in ts] for pf, ts in times.items()}
    med = lambda xs: sorted(xs)[len(xs) // 2]
    receipt = {
        "shape": dict(b=a.b, t=a.t, hk=a.hk, hv=a.hv, dk=a.dk, dv=a.dv,
                      vecg=not a.scalar_g, masked=a.masked),
        "reps_per_leg": a.reps,
        "legs": a.legs,
        "pattern": pattern,
        "pf0_ms": ms[0],
        "pf1_ms": ms[1],
        "median_pf0_ms": med(ms[0]),
        "median_pf1_ms": med(ms[1]),
        "speedup": med(ms[0]) / med(ms[1]),
        "platform": platform.platform(),
        "mlx_version": mx.__version__,
        "commit": subprocess.run(["git", "rev-parse", "--short=7", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(),
    }
    print(json.dumps(receipt, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(receipt, f, indent=2)


if __name__ == "__main__":
    main()
