# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for Wave 9C coalesced uvec2/uvec4 exact-row
batch-2..4 affine 4-bit/group-64 quantized GEMV (QmmVecQ4Batch{2,3,4}W2S4BF16).

Offline tests validate shader/enum/CMake/dispatch contracts and wiring with
zero MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify 0-ULP bit-exact
parity against concatenated M=1 slices and legacy QmmVecQ4WordSubgroupBatch4BF16
across B=2..4, Inkling shapes (3072x2304, 1024x2304, 2304x3072, 384x2304,
24x2304, 128x128), 3D [B, 1, K] and 2D [1, B, K] layouts, and an independent
float64 NumPy reference (all GPU work runs in timeout-bounded subprocesses).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"


class Wave9CQmmBatchW2ContractTests(unittest.TestCase):
    def test_shader_and_wiring_present(self):
        shader = (SHADERS_DIR / "qmm_vec_q4_batch_w2.comp").read_text(
            encoding="utf-8"
        )
        self.assertIn("BATCH_ROWS", shader)
        self.assertIn("Q4_QUAD_INLINE", shader)
        self.assertIn("Q4_QUAD_NIB4", shader)
        self.assertIn("uvec2 values[]", shader)
        self.assertIn("uvec4 values[]", shader)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        for b in (2, 3, 4):
            self.assertIn(f"omarchy_shader(qmm_vec_q4_batch{b}_w2_s4_bf16 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        for b in (2, 3, 4):
            sym = f"QmmVecQ4Batch{b}W2S4BF16"
            self.assertIn(f"{sym},", compute_h)
            self.assertGreaterEqual(compute_cpp.count(f"case ComputeKernel::{sym}:"), 2)
            self.assertIn(sym, prims)
        self.assertIn("MLX_OMARCHY_QMV_BATCH_W2", prims)
        self.assertIn("(params.lhs_offset & 7u) == 0u", prims)
        self.assertIn("(params.rhs_offset & 1u) == 0u", prims)

    def test_wiring_script_passes(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_compute_kernel_wiring.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")


def _run_gpu_child(
    env_extra: dict[str, str], script: str, timeout_s: int = 120
) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"GPU child timed out after {timeout_s}s with env={env_extra}"
        ) from exc
    if proc.returncode != 0:
        raise AssertionError(
            f"GPU child failed rc={proc.returncode} env={env_extra}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("JSON:"):
            return json.loads(line[5:])
    raise AssertionError(
        f"Missing JSON line from GPU child:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def run_runtime_checks(require_runtime: bool = False) -> None:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    print(provenance_line(prov))
    if require_runtime and prov.get("verified") != "match":
        raise AssertionError(f"Provenance mismatch: {prov}")

    parity_script = r"""
import json, numpy as np, mlx.core as mx
cases = [
    ("q_3072x2304_2d", False, 3072, 2304),
    ("kv_1024x2304_3d", True, 1024, 2304),
    ("o_2304x3072_2d", False, 2304, 3072),
    ("r_384x2304_3d", True, 384, 2304),
    ("sink_24x2304_2d", False, 24, 2304),
    ("k128_n128_2d", False, 128, 128),
]
out = {}
for B in (2, 3, 4):
    for name, is3d, N, K in cases:
        rng = np.random.default_rng(500 + B * 17 + N + K)
        wq = mx.array(rng.integers(0, 2**32, size=(N, K // 8), dtype=np.uint32))
        sc = mx.array(rng.uniform(0.01, 0.05, size=(N, K // 64)).astype(np.float32)).astype(mx.bfloat16)
        bi = mx.array(rng.uniform(-0.1, 0.1, size=(N, K // 64)).astype(np.float32)).astype(mx.bfloat16)
        x_shape = (B, 1, K) if is3d else (1, B, K)
        x = mx.array(rng.standard_normal(x_shape).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(wq, sc, bi, x)
        y = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
        y1 = mx.concatenate([
            mx.quantized_matmul(
                x[i:i+1] if is3d else x[:, i:i+1, :],
                wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine"
            )
            for i in range(B)
        ], axis=0 if is3d else 1)
        mx.eval(y, y1)
        out[f"{name}_B{B}"] = {
            "exact_m1": bool(mx.array_equal(y, y1).item()),
            "u16_sum": int(np.sum(np.array(y.view(mx.uint16), dtype=np.uint64))),
        }

# Float64 NumPy reference case
rng = np.random.default_rng(2026)
N_r, K_r, B_r = 64, 256, 3
wf = mx.array(rng.standard_normal((N_r, K_r)).astype(np.float32)).astype(mx.bfloat16)
wqr, scr, bir = mx.quantize(wf, group_size=64, bits=4, mode="affine")
xr = mx.array(rng.standard_normal((1, B_r, K_r)).astype(np.float32)).astype(mx.bfloat16)
yr = mx.quantized_matmul(xr, wqr, scr, bir, transpose=True, group_size=64, bits=4, mode="affine")
mx.eval(wqr, scr, bir, xr, yr)
out["_f64"] = {
    "wq": np.array(wqr).tolist(),
    "sc": np.array(scr.astype(mx.float32)).tolist(),
    "bi": np.array(bir.astype(mx.float32)).tolist(),
    "x": np.array(xr.astype(mx.float32)).tolist(),
    "y": np.array(yr.astype(mx.float32)).tolist(),
}
print("JSON:" + json.dumps(out))
"""
    res_w2 = _run_gpu_child({}, parity_script)
    res_base = _run_gpu_child({"MLX_OMARCHY_QMV_BATCH_W2": "0"}, parity_script)

    checked = 0
    for k, info in res_w2.items():
        if k.startswith("_"):
            continue
        if not info["exact_m1"]:
            raise AssertionError(f"0-ULP mismatch vs M=1 on {k}")
        if info["u16_sum"] != res_base[k]["u16_sum"]:
            raise AssertionError(f"0-ULP mismatch vs legacy Batch4 on {k}")
        checked += 1
    print(f"PASS QmmVecQ4Batch{{2,3,4}}W2S4BF16: {checked}/{checked} cases 0-ULP vs M=1 and legacy Batch4")

    d = res_w2["_f64"]
    wq_u = np.asarray(d["wq"], dtype=np.uint32)
    nibs = np.stack([(wq_u >> (4 * i)) & 0xF for i in range(8)], axis=-1).reshape(64, 4, 64).astype(np.float64)
    sc64 = np.asarray(d["sc"], dtype=np.float64)[..., None]
    bi64 = np.asarray(d["bi"], dtype=np.float64)[..., None]
    w_deq = (nibs * sc64 + bi64).reshape(64, 256)
    x64 = np.asarray(d["x"], dtype=np.float64)[0]
    y64 = np.asarray(d["y"], dtype=np.float64)[0]
    ref = x64 @ w_deq.T
    max_rel = float(np.max(np.abs(y64 - ref) / np.maximum(np.abs(ref), 1.0)))
    if max_rel >= 0.02:
        raise AssertionError(f"float64 ref mismatch: max_rel={max_rel:.6f}")
    print(f"PASS float64 NumPy reference (max_rel={max_rel:.6f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        Wave9CQmmBatchW2ContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=args.require_runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
