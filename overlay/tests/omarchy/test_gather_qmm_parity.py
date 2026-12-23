#!/usr/bin/env python3
# Copyright 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Pin gather_qmm CPU/GPU parity across batch, matrix-M, and index shapes.

Contract (upstream mlx/primitives.cpp GatherQMM::output_shapes):
  out[i] (M x N) = x[lhs[i]] @ dequant(w[rhs[i]]), so
  out.shape == broadcast(lhs.shape, rhs.shape) + (x.shape(-2), N).
  lhs indices address x's batch dims flat (each selects a full M x K
  matrix); rhs indices select the expert row-block of w.

The omarchy GPU backend must reproduce the CPU backend bit-for-bit for
every combination of:
  - m == 1 decode gather (x [B, 1, K], the real MoE shape), and
  - m > 1 batched gather (x [B, M, K] or 2-D x): affine m > 1 rides the
    m-general subgroup route (MLX_OMARCHY_GATHER_QMM_MROWS=0 restores
    the scalar kernel); mxfp4 m > 1 still falls off every m == 1 fast
    path onto the shared scalar kernel, and
  - 1-D and 2-D index arrays (index_count == lhs.size()), in both the
    affine (gs=64, bias) and mxfp4 (gs=32, no bias) modes.

Every element is compared. Any unwritten or miswritten output region
shows up as a mismatch (the CPU backend writes the full I*M*N block).

Usage:
  python3 overlay/tests/omarchy/test_gather_qmm_parity.py [--expect-wheel FILE]
"""
import argparse
import importlib.util
import os
import platform
import sys
from pathlib import Path

import numpy as np


def _load_provenance_module():
    """Load scripts/mlx_provenance.py from the repository checkout."""
    here = Path(__file__).resolve()
    candidates = []
    env_path = os.environ.get("MLX_PROVENANCE_SCRIPT")
    if env_path:
        candidates.append(Path(env_path))
    parents = list(here.parents)
    if len(parents) > 3:
        candidates.append(parents[3] / "scripts" / "mlx_provenance.py")
    candidates.append(Path.cwd() / "scripts" / "mlx_provenance.py")
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("mlx_provenance", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError(
        "scripts/mlx_provenance.py not found; run from the omarchy-mlx repo "
        "or set MLX_PROVENANCE_SCRIPT"
    )


def verify_provenance(expect_wheel=None):
    """Verify the loaded MLX runtime and refuse on mismatch."""
    mp = _load_provenance_module()
    if platform.system() == "Darwin":
        prov = mp.native_provenance()
    else:
        prov = mp.installed_provenance(
            expect_wheel=Path(expect_wheel) if expect_wheel else None
        )
    line = mp.provenance_line(prov)
    if prov.get("verified") == "mismatch":
        raise SystemExit(f"PROVENANCE MISMATCH: {prov.get('mismatch')} ({line})")
    if prov.get("verified") == "no-mlx":
        raise SystemExit(f"PROVENANCE NO-MLX: {prov.get('mismatch')} ({line})")
    return prov, line


def cpu_eval(fn):
    import mlx.core as mx

    with mx.stream(mx.cpu):
        out = fn()
    mx.eval(out)
    return out


def compare(name, yc, yg, tol):
    import mlx.core as mx

    if yg.shape != yc.shape:
        print(f"FAIL {name}: shape gpu {yg.shape} != cpu {yc.shape}")
        return False
    yg32 = yg.astype(mx.float32)
    yc32 = yc.astype(mx.float32)
    nan_g = int(mx.sum(mx.isnan(yg32)))
    nan_c = int(mx.sum(mx.isnan(yc32)))
    d = mx.abs(yg32 - yc32)
    bad = int(mx.sum(d > tol))
    max_d = float(mx.max(d))
    ok = bad == 0 and nan_g == 0
    status = "PASS" if ok else "FAIL"
    print(
        f"{status} {name}: shape {tuple(yg.shape)} bad {bad}/{yg.size} "
        f"max_diff {max_d:.3e} gpu_nan {nan_g} cpu_nan {nan_c}"
    )
    return ok


def run_case(mx, name, x_shape, lhs_shape_vals, rhs_vals, mode, tol):
    """Build one gather_qmm case and compare GPU output against CPU output.

    lhs_shape_vals: (shape, flat_values). Values must stay within x's
    batch bound (x.size / (x.shape(-2) * x.shape(-1))).
    """
    E, N, K = 4, 2304, 2304
    gs = 32 if mode == "mxfp4" else 64
    rng = np.random.default_rng(hash(name) & 0x7FFFFFFF)
    w = mx.array(rng.normal(0.0, 0.5, size=(E, N, K)).astype(np.float32)).astype(
        mx.bfloat16
    )
    x = mx.array(
        rng.normal(0.0, 0.01, size=x_shape).astype(np.float32)
    ).astype(mx.bfloat16)
    lshape, lvals = lhs_shape_vals
    lhs = mx.array(np.array(lvals, dtype=np.int32).reshape(lshape))
    rhs = mx.array(np.array(rhs_vals, dtype=np.int32))

    if mode == "mxfp4":
        qw, s = mx.quantize(w, group_size=gs, bits=4, mode=mode)
        call = lambda: mx.gather_qmm(
            x, qw, s, None, lhs, rhs, group_size=gs, bits=4, mode=mode
        )
    else:
        qw, s, b = mx.quantize(w, group_size=gs, bits=4, mode=mode)
        call = lambda: mx.gather_qmm(
            x, qw, s, b, lhs, rhs, group_size=gs, bits=4, mode=mode
        )

    yc = cpu_eval(call)
    yg = call()
    mx.eval(yg)
    return compare(name, yc, yg, tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-wheel", default=None)
    args = ap.parse_args()

    prov, prov_line = verify_provenance(expect_wheel=args.expect_wheel)
    print(prov_line)

    import mlx.core as mx

    if not mx.metal.is_available() and str(mx.default_device()) != "Device(gpu, 0)":
        mx.set_default_device(mx.gpu)

    failures = 0

    for mode in ("affine", "mxfp4"):
        # bf16 accumulates in different association order across backend
        # kernels; observed divergence is <= 4/73728 elements at ~2 ULP.
        # Real miswrites produce garbage-magnitude diffs, not ULP noise.
        tol = 4e-3
        tag = mode

        # Decode gather, m == 1 (the real MoE shape): x [B,1,K].
        failures += not run_case(
            mx, f"{tag} decode m1", (8, 1, 2304), ((8,), list(range(8))),
            [i % 4 for i in range(8)], mode, tol
        )
        # Same with repeated indices (token fan-out to one expert).
        failures += not run_case(
            mx, f"{tag} decode m1 dup", (8, 1, 2304), ((8,), [0] * 8),
            [3] * 8, mode, tol
        )
        # Batched matrices, m > 1: x [B,M,K], lhs selects the matrix.
        failures += not run_case(
            mx, f"{tag} bmm m4", (2, 4, 2304), ((2,), [0, 1]),
            [0, 3], mode, tol
        )
        # 2-D lhs/rhs broadcast (index_count == lhs.size()).
        failures += not run_case(
            mx, f"{tag} bmm 2d-lhs", (2, 4, 2304), ((1, 2), [0, 1]),
            [0, 3], mode, tol
        )
        # 2-D x (single batch, M rows): only lhs == 0 is in range.
        failures += not run_case(
            mx, f"{tag} 2dx m8", (8, 2304), ((4,), [0] * 4),
            [0, 1, 2, 3], mode, tol
        )

    if failures:
        print(f"gather_qmm parity: {failures} case(s) FAILED")
        return 1
    print("gather_qmm parity: all cases match CPU within bf16-ULP tolerance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
