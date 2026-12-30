#!/usr/bin/env python3
"""In-process ABBA of the EXL3 GEMV: single pass against K-slabs.

Each shape gets random trellis words and one input row. Arm A sets
MLX_OMARCHY_EXL3_KSLAB_MB=0 (single pass) and arm B sets it to --slab-mb, by
default "auto" (above 600 MiB, slabs of at most 512 MiB). Rounds run A B B A. Both arms must return the same bits or the run fails.

Shapes at or below 600 MiB are controls: "auto" runs the same
single pass in both arms there, so their delta is the noise floor.

Every arm's compute dispatches are counted, before the bit comparison and in
each timed block: one per call for the single pass, one per slab for K-slabs.
The run fails if an arm did not dispatch what it claims, so a switch that did
not take effect cannot report a delta.

    python3 scripts/exl3_kslab_ab_bench.py --out result.json
    python3 scripts/exl3_kslab_ab_bench.py --slab-mb 256 --shape 2560x248320x8
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from ab_dispatch_census import (
    check_kslab_arm,
    kslab_expected_dispatches,
    make_dispatch_reader,
)

KNOB = "MLX_OMARCHY_EXL3_KSLAB_MB"
SHAPES = (
    "2560x248320x7",
    "4096x151936x8",
    "2560x245760x8",
    "2560x248320x8",
    "4096x248320x6",
    "4096x248320x8",
)


def set_arm(value):
    if value is None:
        os.environ.pop(KNOB, None)
    else:
        os.environ[KNOB] = value


def measure(shape, slab_mb, rounds, calls, rng, dispatches):
    k_in, n_out, bits = (int(v) for v in shape.split("x"))
    words = k_in * n_out * bits // 16
    expected = {"A": 1, "B": kslab_expected_dispatches(words * 2, k_in // 128, slab_mb)}
    trellis = mx.array(rng.integers(0, 1 << 16, words, dtype=np.uint16))
    suh = mx.array(rng.choice([-1.0, 1.0], k_in).astype(np.float16))
    svh = mx.array(rng.uniform(0.5, 1.5, n_out).astype(np.float16))
    x = mx.array(rng.uniform(-2, 2, (1, k_in)).astype(np.float32))
    mx.eval(trellis, suh, svh, x)
    mib = words * 2 / 2**20

    def run():
        y = mx.fast.exl3_gemv_mr(x, trellis, suh, svh, k_in, n_out, bits)
        mx.eval(y)
        return y

    arms = {"A": "0", "B": slab_mb}
    bits_seen = {}
    per_call = {}
    for name, value in arms.items():
        set_arm(value)
        for _ in range(3):
            run()
        before = dispatches()
        y = run()
        per_call[name] = check_kslab_arm(name, dispatches() - before, expected[name], shape)
        bits_seen[name] = np.asarray(y).view(np.uint32).copy()
    diffs = int(np.count_nonzero(bits_seen["A"] != bits_seen["B"]))

    samples = {"A": [], "B": []}
    for _ in range(rounds):
        for name in "ABBA":
            set_arm(arms[name])
            run()  # the first call after a switch is not timed
            for _ in range(calls):
                before = dispatches()
                start = time.perf_counter()
                run()
                elapsed = time.perf_counter() - start
                check_kslab_arm(name, dispatches() - before, expected[name], shape)
                samples[name].append(elapsed * 1e6)
    set_arm(None)
    median = {name: statistics.median(v) for name, v in samples.items()}
    row = {
        "shape": shape,
        "mib": round(mib, 1),
        "bit_diffs": diffs,
        "single_dispatches": per_call["A"],
        "slab_dispatches": per_call["B"],
        "single_us": round(median["A"], 1),
        "slab_us": round(median["B"], 1),
        "single_gb_s": round(words * 2 / median["A"] / 1e3, 1),
        "slab_gb_s": round(words * 2 / median["B"] / 1e3, 1),
        "delta_pct": round((median["B"] / median["A"] - 1) * 100, 2),
        "samples_us": {k: [round(s, 1) for s in v] for k, v in samples.items()},
    }
    print(
        f"{shape:>16} {row['mib']:7.1f} MiB  single {row['single_us']:8.1f} us"
        f" ({row['single_gb_s']:6.1f} GB/s)  slab {row['slab_us']:8.1f} us"
        f" ({row['slab_gb_s']:6.1f} GB/s)  {row['delta_pct']:+6.2f}%"
        f"  slabs {per_call['B']}  bit diffs {diffs}",
        flush=True,
    )
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shape", action="append", help="K_INxN_OUTxBITS, repeatable")
    ap.add_argument("--slab-mb", default="auto", help="slab size in MiB, or auto")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--calls", type=int, default=20, help="timed calls per block")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.rounds < 1 or args.calls < 1:
        ap.error("--rounds and --calls must be at least 1: the medians need samples")
    shapes = args.shape or list(SHAPES)
    for s in shapes:
        parts = s.split("x")
        if len(parts) != 3 or not all(p.isdigit() and int(p) > 0 for p in parts):
            ap.error("--shape must be K_INxN_OUTxBITS with positive integers, "
                     "got %r" % s)

    provenance = Path(__file__).with_name("mlx_provenance.py")
    line = subprocess.run(
        [sys.executable, str(provenance)], capture_output=True, text=True, check=False
    ).stdout.strip()
    device = mx.device_info()
    print(line or "provenance: unavailable")
    print(f"device: {device.get('device_name', device)}  slab: {args.slab_mb}")

    rng = np.random.default_rng(332)
    dispatches = make_dispatch_reader()
    rows = [
        measure(shape, args.slab_mb, args.rounds, args.calls, rng, dispatches)
        for shape in shapes
    ]
    if args.out:
        args.out.write_text(
            json.dumps(
                {"provenance": line, "device": str(device), "slab_mb": args.slab_mb, "rows": rows},
                indent=1,
            )
            + "\n"
        )
    if any(row["bit_diffs"] for row in rows):
        sys.exit("FAIL: the arms returned different bits")


if __name__ == "__main__":
    main()
