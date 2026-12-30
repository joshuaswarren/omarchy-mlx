#!/usr/bin/env python3
"""In-process ABBA of the sandwich RMSNorm: composed graph against one dispatch.

Arm A leaves MLX_OMARCHY_SANDWICH_NORM off, so mx.fast.rms_norm_sandwich builds
the separate norms and the residual add. Arm B sets it to 1. Each timed graph
chains several boundaries, each one feeding the next, as a decoder does.
Rounds run A B B A. Both arms must return the same bits or the run fails.

Every arm's compute dispatches are counted, before the bit comparison and in
each timed block: one per boundary for the fused kernel, more for the separate
ops. The run fails if an arm did not dispatch what it claims, so a fused arm
that fell back cannot report a delta.

    python3 scripts/rms_norm_sandwich_ab_bench.py --out result.json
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
from ab_dispatch_census import check_sandwich_arm, make_dispatch_reader

KNOB = "MLX_OMARCHY_SANDWICH_NORM"


def set_arm(name):
    os.environ[KNOB] = "1" if name == "B" else "0"


def measure(rows, dims, chain, rounds, calls, rng, dispatches):
    what = f"rows {rows} D {dims}"

    def bf16(shape, scale):
        return mx.array(rng.normal(0, scale, shape).astype(np.float32), mx.bfloat16)

    h, residual = bf16((1, rows, dims), 1.0), bf16((1, rows, dims), 4.0)
    post_w, pre_w = bf16((dims,), 0.05), bf16((dims,), 0.05)
    mx.eval(h, residual, post_w, pre_w)

    def run():
        x, y = residual, h
        for _ in range(chain):
            x, y = mx.fast.rms_norm_sandwich(
                y, x, post_w, 1e-6, pre_w, 1e-5, post_offset=1.0, pre_offset=1.0
            )
        mx.eval(x, y)
        return x, y

    seen = {}
    per_graph = {}
    for name in "AB":
        set_arm(name)
        run()  # the switch applies from the next graph on
        before = dispatches()
        outputs = run()
        per_graph[name] = check_sandwich_arm(name, dispatches() - before, chain, what)
        seen[name] = [np.asarray(v.view(mx.uint16)).copy() for v in outputs]
    diffs = sum(int(np.count_nonzero(a != b)) for a, b in zip(seen["A"], seen["B"]))

    samples = {"A": [], "B": []}
    for _ in range(rounds):
        for name in "ABBA":
            set_arm(name)
            run()
            for _ in range(calls):
                before = dispatches()
                start = time.perf_counter()
                run()
                elapsed = time.perf_counter() - start
                check_sandwich_arm(name, dispatches() - before, chain, what)
                samples[name].append(elapsed * 1e6 / chain)
    set_arm("A")
    composed, fused = (statistics.median(samples[name]) for name in "AB")
    print(
        f"rows {rows:5d}  D {dims}  composed {composed:9.2f} us  fused {fused:9.2f} us"
        f"  {(fused / composed - 1) * 100:+7.2f}%  bit diffs {diffs}",
        flush=True,
    )
    return {
        "rows": rows,
        "dims": dims,
        "bit_diffs": diffs,
        "composed_dispatches": per_graph["A"],
        "fused_dispatches": per_graph["B"],
        "composed_us": round(composed, 2),
        "fused_us": round(fused, 2),
        "delta_pct": round((fused / composed - 1) * 100, 2),
        "samples_us": {k: [round(s, 2) for s in v] for k, v in samples.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dims", type=int, default=6656)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8, 64, 512, 2048])
    ap.add_argument("--chain", type=int, default=16, help="boundaries per graph")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--calls", type=int, default=10, help="timed calls per block")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.dims < 1:
        ap.error("--dims must be at least 1")
    if any(r < 1 for r in args.rows):
        ap.error("--rows values must be at least 1")
    if args.chain < 1:
        ap.error("--chain must be at least 1: per-boundary time divides by it")
    if args.rounds < 1 or args.calls < 1:
        ap.error("--rounds and --calls must be at least 1: the medians need samples")

    provenance = Path(__file__).with_name("mlx_provenance.py")
    line = subprocess.run(
        [sys.executable, str(provenance)], capture_output=True, text=True, check=False
    ).stdout.strip()
    device = mx.device_info()
    print(line or "provenance: unavailable")
    print(f"device: {device.get('device_name', device)}  per-boundary medians")

    rng = np.random.default_rng(835)
    dispatches = make_dispatch_reader()
    rows = [
        measure(r, args.dims, args.chain, args.rounds, args.calls, rng, dispatches)
        for r in args.rows
    ]
    if args.out:
        args.out.write_text(
            json.dumps(
                {"provenance": line, "device": str(device), "chain": args.chain, "rows": rows},
                indent=1,
            )
            + "\n"
        )
    if any(row["bit_diffs"] for row in rows):
        sys.exit("FAIL: the arms returned different bits")


if __name__ == "__main__":
    main()
