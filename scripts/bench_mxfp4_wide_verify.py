#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
"""Matched ABBA for the measured G17C BF16 MXFP4 wide verify crossover.

Use a provenance-checked omarchy-mlx wheel from this branch on G17C Vulkan::

    python scripts/bench_mxfp4_wide_verify.py --expect-wheel /path/to/branch.whl --out verify-abba.json

A is the normal floor; B is the shape-limited floor. The parity-only F leg
selects the existing forced NAX route. Only B versus F must be bit-exact in
changed cells: A may use a different reduction order. Output is per-op host
completion latency, not model throughput.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

WIDE = "MLX_OMARCHY_QMM_FP_NAX_WIDE_VERIFY"
FORCE = "MLX_OMARCHY_QMM_FP_NAX_BF16"
DEVICE_KEYS = ("device_name", "driver", "driver_version", "driver_sha", "vendor_id", "device_id")
CASES = ((8600, 8), (8600, 9), (8600, 12), (8600, 15), (8600, 16), (2304, 12))


def _leg(iterations):
    import mlx.core as mx
    import numpy as np

    mx.set_default_device(mx.gpu)
    device = mx.device_info()
    if "G17C" not in device.get("device_name", ""):
        raise RuntimeError(f"requires an Apple G17C Vulkan device, found {device!r}")
    k = 2304
    rows = []
    for n, m in CASES:
        rng = np.random.default_rng(n * 100 + m)
        weights = rng.integers(0, 2**32, (n, k // 8), dtype=np.uint32)
        scale_bytes = rng.integers(122, 128, (n, k // 32), dtype=np.uint8)
        activation = rng.standard_normal((m, k), dtype=np.float32)
        w = mx.array(weights)
        s = mx.array(scale_bytes)
        x = mx.array(activation).astype(mx.bfloat16)
        mx.eval(w, s, x)

        def project():
            return mx.quantized_matmul(x, w, s, transpose=True, group_size=32, bits=4, mode="mxfp4")

        result = project()
        mx.eval(result)
        digest = hashlib.sha256(np.asarray(result.view(mx.uint16)).tobytes()).hexdigest()
        for _ in range(5):
            mx.eval(project())
        samples = []
        for _ in range(iterations):
            pending = project()
            start = perf_counter_ns()
            mx.eval(pending)
            samples.append(perf_counter_ns() - start)
        rows.append({"m": m, "n": n, "k": k, "sha256_bf16": digest,
                     "median_us": median(samples) / 1000 if samples else None})
    identity = {key: device[key] for key in DEVICE_KEYS if key in device}
    print(json.dumps({"device": identity, "results": rows}, default=str))


def _run(arm, iterations):
    env = os.environ.copy()
    # Show the exact measured shader; an inherited geometry override would
    # otherwise make the control ambiguous. Disable profiler during timing.
    for flag in (WIDE, FORCE, "MLX_OMARCHY_QMM_TILE", "MLX_OMARCHY_GPU_PROFILE"):
        env.pop(flag, None)
    env["MLX_OMARCHY_QMM_FP_NAX_V2"] = "0"
    if arm == "F":
        env[FORCE] = "1"
    elif arm == "B":
        env[WIDE] = "1"
    output = subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), "--leg", str(iterations)],
        env=env, text=True, timeout=240,
    )
    result = json.loads(output)
    return {"arm": arm, **result}


def _assert_parity(baseline, tuned, forced):
    assert baseline["device"] == tuned["device"] == forced["device"], "device changed between arms"
    for a, b, f in zip(baseline["results"], tuned["results"], forced["results"], strict=True):
        assert (a["m"], a["n"], a["k"]) == (b["m"], b["n"], b["k"]) == (f["m"], f["n"], f["k"])
        changed = b["n"] == 8600 and 9 <= b["m"] < 16
        expected = f if changed else a
        if b["sha256_bf16"] != expected["sha256_bf16"]:
            raise RuntimeError(f"bit parity failed for m={b['m']}, n={b['n']} (changed={changed})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path("mxfp4-wide-verify-abba.json"))
    parser.add_argument("--expect-wheel", type=Path, help="exact branch-built wheel to verify")
    parser.add_argument("--leg", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.leg is not None:
        _leg(args.leg)
        return
    if args.cycles < 1 or args.iters < 1:
        parser.error("cycles and iters must be positive")
    from mlx_provenance import require_match

    provenance = require_match(args.expect_wheel)
    print(provenance)
    baseline, tuned, forced = [_run(arm, 0) for arm in ("A", "B", "F")]
    _assert_parity(baseline, tuned, forced)
    rounds = []
    pairs = [[] for _ in CASES]
    for _ in range(args.cycles):
        a1, b1, b2, a2 = [_run(arm, args.iters) for arm in "ABBA"]
        for a, b in ((a1, b1), (a2, b2)):
            _assert_parity(a, b, forced)
            # The timing leg must also reproduce the warm parity leg's A bits.
            for reference, current in zip(baseline["results"], a["results"], strict=True):
                if reference["sha256_bf16"] != current["sha256_bf16"]:
                    raise RuntimeError("baseline changed across legs")
        for i, (aa, bb, cc, dd) in enumerate(zip(
            a1["results"], b1["results"], b2["results"], a2["results"], strict=True,
        )):
            pairs[i].append((aa["median_us"] + dd["median_us"]) / (bb["median_us"] + cc["median_us"]))
        rounds.append((a1, b1, b2, a2))
    report = {
        "provenance": provenance,
        "clock": "host wall-clock around mx.eval, excluding graph construction",
        "order": "ABBA (A=baseline, B=wide, F=parity-only forced NAX)",
        "iterations_per_leg": args.iters,
        "parity": {"a": baseline, "b": tuned, "forced": forced},
        "paired": [{"m": m, "n": n, "median_speedup": median(samples),
                    "round_speedups": samples} for (n, m), samples in zip(CASES, pairs, strict=True)],
        "rounds": rounds,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for cell in report["paired"]:
        print(f"M={cell['m']:2d} N={cell['n']}: {cell['median_speedup']:.3f}x paired median")


if __name__ == "__main__":
    main()
