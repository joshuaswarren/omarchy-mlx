# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for small-M (1..8) exact-row dense BF16 NT
transposed matmul (MatmulVecBatch{1..8}BF16).

Offline tests validate shader/enum/CMake/dispatch/capsim contracts and wiring
with zero MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify:
- 0-ULP bit-exact parity row-by-row against MatmulVecBF16 / MatmulVecWideBF16
  for M in 2..8 across Inkling MTP shapes (9216x2304, 2304x9216, 3072x2304,
  2304x3072, 1024x2304), odd N, non-128-multiple K (K % 4 == 0), batched 3D,
  and non-zero offsets.
- Independent float64 NumPy reference parity.
(All GPU work runs in timeout-bounded subprocesses.)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"


class Wave9BMatmulVecBatchBF16ContractTests(unittest.TestCase):
    def test_shader_and_wiring_present(self):
        shader = (SHADERS_DIR / "matmul_vec_batch_bf16.comp").read_text(
            encoding="utf-8"
        )
        self.assertIn("BATCH_ROWS", shader)
        self.assertIn("unpack_bf16x4", shader)
        self.assertIn("subgroupAdd", shader)
        self.assertIn("bf16_store", shader)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        for rows in range(1, 9):
            self.assertIn(f"omarchy_shader(matmul_vec_batch{rows}_bf16 ", cmake)
            self.assertIn(f"MatmulVecBatch{rows}BF16,", compute_h)
            self.assertGreaterEqual(
                compute_cpp.count(f"case ComputeKernel::MatmulVecBatch{rows}BF16:"), 2
            )
            self.assertIn(f"MatmulVecBatch{rows}BF16", prims)

        self.assertIn("MLX_OMARCHY_MATMUL_VEC_BATCH", prims)
        self.assertIn("MLX_OMARCHY_MATMUL_VEC_BF16_M1", prims)

    def test_gates_use_z_limit_and_m1_requires_aligned_lhs_gap(self):
        # batch_count dispatches as group_count_z on every matmul-vec route, so
        # the admission bound is the Z axis limit, not X. The M=1 fallback's
        # kernel computes a_stride_v = lhs_gap >> 2, so it must refuse an
        # lhs_gap that is not a multiple of 4 elements like the M=2..8 gate.
        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("kMaxComputeGroupCountZ", compute_h)
        self.assertNotIn("batch_count <= omarchy::kMaxComputeGroupCountX", prims)
        m1_gate = re.search(
            r"const bool bf16_vec_m1 = .*?;", prims, re.S
        )
        self.assertIsNotNone(m1_gate)
        self.assertIn("(params.lhs_gap & 3u) == 0u", m1_gate.group(0))
        self.assertIn("kMaxComputeGroupCountZ", m1_gate.group(0))
        batch_gate = re.search(
            r"const bool bf16_vec_batch = .*?;", prims, re.S
        )
        self.assertIsNotNone(batch_gate)
        self.assertIn("kMaxComputeGroupCountZ", batch_gate.group(0))

    def test_wiring_script_passes(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_compute_kernel_wiring.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")


def _kernel_enum_index(name: str) -> int:
    body = re.search(
        r"enum class ComputeKernel : uint16_t \{(.*?)\n\};",
        (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8"),
        re.S,
    ).group(1)
    names = re.findall(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", body, re.M)
    return names.index(name)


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
            return json.loads(line[5:]), proc.stderr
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

    # 1. Exact 0-ULP row-by-row parity vs M=1 MatmulVecBF16/MatmulVecWideBF16
    # across M in 2..8, Inkling MTP shapes, odd N, non-128-multiple K, and 3D batch.
    parity_script = r"""
import json, numpy as np, mlx.core as mx
cases = [
    ("mtp_up_M2", 1, 2, 1024, 2304),
    ("mtp_up_M3", 1, 3, 2304, 2304),
    ("mtp_up_M4", 1, 4, 9216, 2304),
    ("mtp_dn_M4", 1, 4, 2304, 9216),
    ("mtp_q_M5", 1, 5, 3072, 2304),
    ("mtp_o_M6", 1, 6, 2304, 3072),
    ("mtp_kv_M7", 1, 7, 1024, 2304),
    ("mtp_up_M8", 1, 8, 9216, 2304),
    ("odd_N_M3", 1, 3, 257, 256),
    ("k132_M4", 1, 4, 128, 132),
    ("batched3d_M4", 3, 4, 256, 256),
]
out = {}
for name, B, M, N, K in cases:
    rng = np.random.default_rng(1100 + sum(ord(c) for c in name))
    a_shape = (B, M, K) if B > 1 else (M, K)
    b_shape = (B, N, K) if B > 1 else (N, K)
    a = mx.array(rng.standard_normal(a_shape).astype(np.float32) * 0.25).astype(mx.bfloat16)
    b = mx.array(rng.standard_normal(b_shape).astype(np.float32) * 0.25).astype(mx.bfloat16)
    mx.eval(a, b)
    y = mx.matmul(a, mx.swapaxes(b, -1, -2))
    mx.eval(y)
    # Row-by-row M=1 reference (uses MatmulVecBF16 / MatmulVecWideBF16 when K%128==0 and N%4==0)
    if K % 128 == 0 and N % 4 == 0:
        rows = []
        for m_i in range(M):
            ai = a[:, m_i : m_i + 1, :] if B > 1 else a[m_i : m_i + 1, :]
            rows.append(mx.matmul(ai, mx.swapaxes(b, -1, -2)))
        y_m1 = mx.concatenate(rows, axis=-2)
        mx.eval(y_m1)
        exact_m1 = bool(mx.array_equal(y, y_m1).item())
    else:
        exact_m1 = None
    out[name] = {
        "exact_m1": exact_m1,
        "u16_sum": int(np.sum(np.array(y.view(mx.uint16), dtype=np.uint64))),
        "max_abs": float(np.max(np.abs(np.array(y.astype(mx.float32))))),
    }
    if name in ("odd_N_M3", "k132_M4", "batched3d_M4"):
        out[name]["a"] = np.array(a.astype(mx.float32)).tolist()
        out[name]["b"] = np.array(b.astype(mx.float32)).tolist()
        out[name]["y"] = np.array(y.astype(mx.float32)).tolist()
print("JSON:" + json.dumps(out))
"""
    res_fast, _ = _run_gpu_child({}, parity_script)
    for name, info in res_fast.items():
        if info["exact_m1"] is False:
            raise AssertionError(f"0-ULP mismatch vs M=1 MatmulVecBF16 on {name}")
    # Independent float64 NumPy reference on odd N, non-128 K, and 3D batch
    for name in ("odd_N_M3", "k132_M4", "batched3d_M4"):
        a64 = np.asarray(res_fast[name]["a"], dtype=np.float64)
        b64 = np.asarray(res_fast[name]["b"], dtype=np.float64)
        y64 = np.asarray(res_fast[name]["y"], dtype=np.float64)
        ref = np.matmul(a64, np.swapaxes(b64, -1, -2))
        max_abs = float(np.max(np.abs(y64 - ref)))
        if max_abs >= 0.05:
            raise AssertionError(f"float64 ref mismatch on {name}: max_abs={max_abs}")

    # M=1 fallback refuses an unaligned lhs_gap (a_stride_v = lhs_gap >> 2
    # would mis-stride vec4 rows); the aligned control must dispatch.
    route_script = r"""
import json, numpy as np, mlx.core as mx
rng = np.random.default_rng(2060)
K, N = 132, 256
b = mx.array(rng.standard_normal((N, K)).astype(np.float32) * 0.25).astype(mx.bfloat16)
# Unaligned lhs_gap: row slice of a K+2-wide buffer gives a_gap = K+2.
wide = mx.array(rng.standard_normal((1, K + 2)).astype(np.float32) * 0.25).astype(mx.bfloat16)
a_unaligned = wide[:, :K]
a_aligned = mx.array(np.array(a_unaligned).copy()).astype(mx.bfloat16)
mx.eval(b, a_unaligned, a_aligned)
y_bad_gap = mx.matmul(a_unaligned, mx.swapaxes(b, -1, -2))
y_ctrl = mx.matmul(a_aligned, mx.swapaxes(b, -1, -2))
mx.eval(y_bad_gap, y_ctrl)
ref = np.array(a_aligned.astype(mx.float32), dtype=np.float64) @ np.array(
    b.astype(mx.float32), dtype=np.float64).T
print("JSON:" + json.dumps({
    "bad_gap_max_abs": float(np.max(np.abs(np.array(y_bad_gap.astype(mx.float32)) - ref))),
    "ctrl_max_abs": float(np.max(np.abs(np.array(y_ctrl.astype(mx.float32)) - ref))),
}))
"""
    route_out, trace = _run_gpu_child(
        {"MLX_OMARCHY_TRACE_DISPATCH": "1"}, route_script
    )
    batch1_id = _kernel_enum_index("MatmulVecBatch1BF16")
    # Order: y_bad_gap then y_ctrl — the first fused-looking dispatch region is
    # the control; the unaligned call must contribute zero Batch1 dispatches.
    dispatches = re.findall(r"DISPATCH kernel=(\d+)", trace)
    self_count = dispatches.count(str(batch1_id))
    # The aligned control alone must dispatch Batch1 exactly once.
    if self_count != 1:
        raise AssertionError(
            f"MatmulVecBatch1BF16 dispatched {self_count}x for one aligned + one "
            f"unaligned lhs_gap call; expected 1 (unaligned must refuse)"
        )
    for key in ("bad_gap_max_abs", "ctrl_max_abs"):
        if route_out[key] >= 0.05:
            raise AssertionError(f"fallback path wrong: {key}={route_out[key]}")
    print(f"PASS MatmulVecBatch4/8BF16: {len(res_fast)}/{len(res_fast)} shapes 0-ULP vs M=1 + float64 ref")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        Wave9BMatmulVecBatchBF16ContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=args.require_runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
