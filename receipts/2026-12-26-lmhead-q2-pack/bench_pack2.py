#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ABBA bench: scalar vs vectorized lmhead_q2_pack codec paths.

Arm A is the shipped per-element loops (``_pack2_ref`` /
``_dequant_affine_ref`` / ``_dequant2_ref``). Arm B is the row-chunked
vectorized versions. Both arms run identical inputs each rep; outputs
must be bit-identical (``array_equal``) every rep.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lmhead_q2_pack.py"


def load_module():
    spec = importlib.util.spec_from_file_location("lmhead_q2_pack", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", type=int, default=8192)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    m = load_module()
    rng = np.random.default_rng(args.seed)
    V, K = args.v, args.k

    results = {}

    # --- pack2: the repack hot loop -------------------------------------
    W = rng.standard_normal((V, K)).astype(np.float32)
    W[:8, :128] = 0.0  # dead-block rows like padded vocab slots
    golden_c, golden_s = m._pack2_ref(W)
    c, s = m.pack2(W)
    assert np.array_equal(c, golden_c) and np.array_equal(s, golden_s)

    a_ms, b_ms = [], []
    for rep in range(args.reps):
        for tag in "ab" if rep % 2 == 0 else "ba":
            fn = m._pack2_ref if tag == "a" else m.pack2
            t = time.perf_counter()
            oc, os_ = fn(W)
            dt = time.perf_counter() - t
            assert np.array_equal(oc, golden_c) and np.array_equal(os_, golden_s)
            (a_ms if tag == "a" else b_ms).append(dt * 1e3)
    results["pack2"] = (statistics.median(a_ms), statistics.median(b_ms))

    # --- dequant_affine: input-path codec --------------------------------
    words = K // 8
    group = 64
    weight = rng.integers(0, 2**32, (V, words), dtype=np.uint32)
    sc = rng.standard_normal((V, K // group)).astype(np.float32)
    bi = rng.standard_normal((V, K // group)).astype(np.float32)
    golden = m._dequant_affine_ref(weight, sc, bi, group=group, bits=4)
    got = m.dequant_affine(weight, sc, bi, group=group, bits=4)
    assert np.array_equal(got, golden)

    a_ms, b_ms = [], []
    for rep in range(args.reps):
        for tag in "ab" if rep % 2 == 0 else "ba":
            fn = m._dequant_affine_ref if tag == "a" else m.dequant_affine
            t = time.perf_counter()
            out = fn(weight, sc, bi, group=group, bits=4)
            dt = time.perf_counter() - t
            assert np.array_equal(out, golden)
            (a_ms if tag == "a" else b_ms).append(dt * 1e3)
    results["dequant_affine"] = (statistics.median(a_ms), statistics.median(b_ms))

    # --- dequant2: reference unpack --------------------------------------
    sc2 = np.abs(rng.standard_normal((V, K // 128))).astype(np.float64)
    golden = m._dequant2_ref(golden_c, sc2)
    got = m.dequant2(golden_c, sc2)
    assert np.array_equal(got, golden)

    a_ms, b_ms = [], []
    for rep in range(args.reps):
        for tag in "ab" if rep % 2 == 0 else "ba":
            fn = m._dequant2_ref if tag == "a" else m.dequant2
            t = time.perf_counter()
            out = fn(golden_c, sc2)
            dt = time.perf_counter() - t
            assert np.array_equal(out, golden)
            (a_ms if tag == "a" else b_ms).append(dt * 1e3)
    results["dequant2"] = (statistics.median(a_ms), statistics.median(b_ms))

    print(
        f"lmhead_q2_pack ABBA: V={V} K={K} reps={args.reps} "
        f"(median ms, parity asserted every rep)"
    )
    for name, (a, b) in results.items():
        print(f"  {name:<15} ref {a:9.1f} ms  vec {b:8.1f} ms  speedup {a / b:6.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
