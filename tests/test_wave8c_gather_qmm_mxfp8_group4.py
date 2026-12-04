# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for Wave 8C grouped duplicate-expert MXFP8
GatherQmm (GatherQmmExpertGroup4 + GatherQmmMxfp8W4Group4BF16).

Offline tests validate shader/enum/CMake/dispatch/capsim contracts with zero
MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify 0-ULP bit-exact
parity against GatherQmmFpWordBF16 and GatherQmmMxfp8W4R4S8BF16 across
unique/duplicate/cnt>4-split patterns, unaligned N, extreme +-2^127
cancellation, and an independent float64 NumPy reference (all GPU work runs in
timeout-bounded subprocesses).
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


class Wave8CMxfp8Group4ContractTests(unittest.TestCase):
    def test_shader_and_wiring_present(self):
        shader = (SHADERS_DIR / "gather_qmm_mxfp8_w4_group4.comp").read_text(
            encoding="utf-8"
        )
        self.assertIn("RUN_SINGLE_LOOP()", shader)
        self.assertIn("RUN_GROUPED_LOOP(2u)", shader)
        self.assertIn("RUN_GROUPED_LOOP(3u)", shader)
        self.assertIn("RUN_GROUPED_LOOP(4u)", shader)
        self.assertIn("e8m0_decode", shader)
        self.assertIn("fp8_pair_scaled", shader)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(gather_qmm_mxfp8_w4_group4_bf16 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        self.assertIn("GatherQmmMxfp8W4Group4BF16,", compute_h)

        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "gather_qmm_mxfp8_w4_group4_bf16.h"', compute_cpp)
        self.assertGreaterEqual(
            compute_cpp.count("case ComputeKernel::GatherQmmMxfp8W4Group4BF16:"), 2
        )

        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_GATHER_QMM_MXFP8_GROUP4", prims)
        self.assertIn("use_mxfp8_group4", prims)
        self.assertIn("GatherQmmMxfp8W4Group4BF16", prims)
        self.assertIn("kGatherQmmExpertGroup4SharedBytes", prims)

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
        f"Missing JSON line from GPU child:\n{proc.stdout}\n{proc.stderr}"
    )


def _fp8_e4m3_table() -> np.ndarray:
    tbl = np.zeros(256, dtype=np.float64)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = np.nan
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        tbl[b] = sign * val
    return tbl


def _e8m0_decode_np(sc: np.ndarray) -> np.ndarray:
    out = np.empty(sc.shape, dtype=np.float64)
    sc_i = sc.astype(np.int32)
    out[:] = np.where(sc_i == 255, np.nan, np.ldexp(1.0, sc_i - 127))
    return out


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

    cases = [
        ("mx8_L2_uniq", 32, 256, 256, 2, 8, "unique"),
        ("mx8_L4_dup2", 32, 255, 256, 4, 8, "dup2"),
        ("mx8_L4_real60", 64, 256, 256, 4, 8, "real60"),
        ("mx8_L4_dup4", 32, 129, 256, 4, 8, "dup4"),
        ("mx8_L5_real60", 64, 255, 384, 5, 8, "real60"),
        ("mx8_L5_allsame", 16, 130, 128, 5, 8, "allsame"),
        ("mx8_L8_real60", 64, 512, 512, 8, 8, "real60"),
        ("mx8_L8_dup4", 32, 256, 256, 8, 8, "dup4"),
        ("mx8_L16_dup4", 64, 160, 256, 16, 8, "dup4"),
        ("mx8_E1_allsame", 1, 131, 128, 4, 4, "allsame"),
    ]

    parity_script = f"""
import json, numpy as np, mlx.core as mx
cases = {cases!r}
out = {{}}
for name, E, N, K, L, k_top, dup_mode in cases:
    M = L * k_top
    rng = np.random.default_rng(200 + sum(ord(c) for c in name))
    w_f = mx.array(rng.standard_normal((E, N, K)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
    x = mx.array(rng.standard_normal((L, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    if dup_mode == "unique":
        rhs_np = (np.arange(M, dtype=np.uint32) % E).reshape(L, k_top)
    elif dup_mode == "dup2":
        base = rng.integers(0, E, size=(max(1, L // 2), k_top), dtype=np.uint32)
        rhs_np = np.repeat(base, 2, axis=0)[:L]
    elif dup_mode == "real60":
        pool = rng.integers(0, min(E, max(k_top + 2, int(M * 0.6))), size=(L, k_top), dtype=np.uint32)
        rhs_np = pool
    elif dup_mode == "dup4":
        base = rng.integers(0, E, size=(max(1, (L + 3) // 4), k_top), dtype=np.uint32)
        rhs_np = np.repeat(base, 4, axis=0)[:L]
    elif dup_mode == "allsame":
        rhs_np = np.tile(np.arange(k_top, dtype=np.uint32) % E, (L, 1))
    rhs = mx.array(rhs_np)
    mx.eval(wq, sc, x, rhs)
    y = mx.gather_qmm(x, wq, sc, None, rhs_indices=rhs, transpose=True, group_size=32, bits=8, mode="mxfp8")
    mx.eval(y)
    out[name] = np.array(y.view(mx.uint16)).tolist()
print("JSON:" + json.dumps(out))
"""

    res_group4 = _run_gpu_child({}, parity_script)
    res_w4 = _run_gpu_child({"MLX_OMARCHY_GATHER_QMM_MXFP8_GROUP4": "0"}, parity_script)
    res_word = _run_gpu_child({"MLX_OMARCHY_GATHER_QMM_MXFP8_W4": "0"}, parity_script)

    for name, *_ in cases:
        if res_group4[name] != res_w4[name]:
            raise AssertionError(f"{name}: Group4 != W4R4S8 (non-zero ULP diff)")
        if res_group4[name] != res_word[name]:
            raise AssertionError(f"{name}: Group4 != FpWord (non-zero ULP diff)")
    print(
        f"PASS 0-ULP bit-exact parity across {len(cases)} MXFP8 cases "
        f"(vs GatherQmmMxfp8W4R4S8BF16 and GatherQmmFpWordBF16)"
    )

    # Independent float64 NumPy reference + extreme +-2^127 cancellation
    ref_script = r"""
import json, numpy as np, mlx.core as mx
rng = np.random.default_rng(999)
E, N, K, L, k_top = 8, 65, 256, 4, 4
w_f = mx.array(rng.standard_normal((E, N, K)).astype(np.float32)).astype(mx.bfloat16)
wq, sc = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
x_np = rng.standard_normal((L, 1, 1, K)).astype(np.float32)
x = mx.array(x_np).astype(mx.bfloat16)
rhs_np = np.tile(np.arange(k_top, dtype=np.uint32), (L, 1))
rhs = mx.array(rhs_np)
mx.eval(wq, sc, x, rhs)
y = mx.gather_qmm(x, wq, sc, None, rhs_indices=rhs, transpose=True, group_size=32, bits=8, mode="mxfp8")
mx.eval(y)

# Extreme cancellation: +1.0 and -1.0 scaled by 2^120 canceling cleanly to 0
x_ext = np.zeros((4, 1, 1, 128), dtype=np.float32)
x_ext[:, 0, 0, 0] = 2.0 ** 60
x_ext[:, 0, 0, 1] = -(2.0 ** 60)
w_ext_bytes = np.zeros((4, 32, 128), dtype=np.uint8)
w_ext_bytes[:, :, 0] = 0x38  # +1.0 in fp8 e4m3
w_ext_bytes[:, :, 1] = 0x38  # +1.0 in fp8 e4m3
wq_ext = mx.array(w_ext_bytes.view(np.uint32))
sc_ext = mx.full((4, 32, 4), 127 + 60, dtype=mx.uint8)
rhs_ext = mx.array(np.tile(np.arange(4, dtype=np.uint32), (4, 1)))
y_ext = mx.gather_qmm(
    mx.array(x_ext).astype(mx.bfloat16),
    wq_ext, sc_ext, None, rhs_indices=rhs_ext,
    transpose=True, group_size=32, bits=8, mode="mxfp8",
)
mx.eval(y_ext)
print("JSON:" + json.dumps({
    "wq": np.array(wq).tolist(),
    "sc": np.array(sc).tolist(),
    "x": np.array(x.astype(mx.float32)).tolist(),
    "rhs": rhs_np.tolist(),
    "y": np.array(y.astype(mx.float32)).tolist(),
    "y_ext_max_abs": float(np.max(np.abs(np.array(y_ext.astype(mx.float32))))),
}))
"""
    ref_data = _run_gpu_child({}, ref_script)
    if ref_data["y_ext_max_abs"] != 0.0:
        raise AssertionError(
            f"Extreme +-2^120 cancellation expected 0.0, got {ref_data['y_ext_max_abs']}"
        )
    fp8_tbl = _fp8_e4m3_table()
    wq_bytes = np.asarray(ref_data["wq"], dtype=np.uint32).view(np.uint8)
    sc_f64 = _e8m0_decode_np(np.asarray(ref_data["sc"], dtype=np.uint8))
    w_deq = fp8_tbl[wq_bytes].reshape(8, 65, 256 // 32, 32) * sc_f64[..., None]
    w_deq = w_deq.reshape(8, 65, 256)
    x_f64 = np.asarray(ref_data["x"], dtype=np.float64)[:, 0, 0, :]
    rhs_arr = np.asarray(ref_data["rhs"], dtype=np.int64)
    y_gpu = np.asarray(ref_data["y"], dtype=np.float64)[:, :, 0, :]
    max_rel = 0.0
    for l_i in range(4):
        for k_i in range(4):
            e_i = rhs_arr[l_i, k_i]
            ref_v = w_deq[e_i] @ x_f64[l_i]
            diff = np.abs(y_gpu[l_i, k_i] - ref_v)
            denom = np.maximum(np.abs(ref_v), 1e-3)
            max_rel = max(max_rel, float(np.max(diff / denom)))
    if max_rel > 0.02:
        raise AssertionError(f"float64 ref max_rel={max_rel:.6f} > 0.02")
    print(
        f"PASS float64 NumPy reference (max_rel={max_rel:.5f}) + extreme +-2^120 cancellation (0.0)"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        Wave8CMxfp8Group4ContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=args.require_runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
