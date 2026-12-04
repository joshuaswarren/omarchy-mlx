# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and GPU parity tests for Wave 9A MTP verify fast-paths:
1. Parallel 128-thread GatherQmmExpertGroup4 (replaces single-thread O(M^2)
   scan with parallel rank + subgroupExclusiveAdd prefix sum + parallel pack).
2. Subgroup-32 InklingMessageGatePreDownBatchSg32BF16 (replaces 59..119
   workgroup barriers with 5 barriers via exact 256-lane subgroup fold).

Offline tests validate shader/enum/CMake/dispatch/capsim contracts and wiring
with zero MLX runtime dependency.

Run with --require-runtime on a Vulkan GPU host to verify 0-ULP bit-exact
parity across GatherQmm NVFP4/MXFP8 (unique/dup/cnt>4/allsame) and
InklingMessageGatePreDown (N=2..8 vs batch and row paths) plus an independent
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


class Wave9AVerifyFastContractTests(unittest.TestCase):
    def test_shaders_and_wiring_present(self):
        eg = (SHADERS_DIR / "gather_qmm_expert_group4.comp").read_text(
            encoding="utf-8"
        )
        self.assertIn("GL_KHR_shader_subgroup_arithmetic", eg)
        self.assertIn("subgroupExclusiveAdd", eg)
        self.assertIn("is_head", eg)

        mg = (SHADERS_DIR / "inkling_message_gate_pre_down_batch_sg32.comp").read_text(
            encoding="utf-8"
        )
        self.assertIn("GL_KHR_shader_subgroup_shuffle_relative", mg)
        self.assertIn("fold256_exact", mg)
        self.assertIn("subgroupShuffleDown", mg)

        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("omarchy_shader(inkling_message_gate_pre_down_batch_sg32_bf16 ", cmake)

        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        self.assertIn("InklingMessageGatePreDownBatchSg32BF16,", compute_h)

        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        self.assertGreaterEqual(
            compute_cpp.count("case ComputeKernel::GatherQmmExpertGroup4:"), 2
        )
        self.assertGreaterEqual(
            compute_cpp.count("case ComputeKernel::InklingMessageGatePreDownBatchSg32BF16:"), 2
        )

        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")
        self.assertIn("InklingMessageGatePreDownBatchSg32BF16", prims)
        self.assertIn("kMgPreDownBatchSg32SharedBytes", prims)
        self.assertIn("VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT", prims)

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

    # 1. Parallel GatherQmmExpertGroup4: 0-ULP parity across NVFP4 & MXFP8
    # including cnt > 4 (allsame, L=16 -> M=128) and mixed duplicates.
    eg_script = r"""
import json, numpy as np, mlx.core as mx
out = {}
cases = [
    ("nvfp4_L2_uniq", "nvfp4", 16, 4, 32, 128, 256, 2, 8, "unique"),
    ("nvfp4_L4_real60", "nvfp4", 16, 4, 64, 255, 256, 4, 8, "real60"),
    ("nvfp4_L8_allsame", "nvfp4", 16, 4, 16, 129, 256, 8, 8, "allsame"),
    ("nvfp4_L16_dup4_m128", "nvfp4", 16, 4, 32, 128, 256, 16, 8, "dup4"),
    ("mxfp8_L4_real60", "mxfp8", 32, 8, 64, 255, 256, 4, 8, "real60"),
    ("mxfp8_L8_allsame", "mxfp8", 32, 8, 16, 130, 256, 8, 8, "allsame"),
]
for name, mode, gs, bits, E, N, K, L, k_top, pat in cases:
    M = L * k_top
    rng = np.random.default_rng(700 + sum(ord(c) for c in name))
    w_f = mx.array(rng.standard_normal((E, N, K)).astype(np.float32) * 0.1).astype(mx.bfloat16)
    gsc = None
    if mode == "nvfp4":
        gsc = mx.max(mx.abs(w_f), axis=(-2, -1)).astype(mx.float32)
        qs = [mx.quantize(w_f[e], gs, bits, mode=mode, global_scale=gsc[e]) for e in range(E)]
        wq = mx.stack([q for q, _ in qs]); sc = mx.stack([s for _, s in qs])
    else:
        wq, sc = mx.quantize(w_f, group_size=gs, bits=bits, mode=mode)
    x = mx.array(rng.standard_normal((L, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    if pat == "unique":
        rhs_np = (np.arange(M, dtype=np.uint32) % E).reshape(L, k_top)
    elif pat == "real60":
        rhs_np = rng.integers(0, min(E, max(k_top + 2, int(M * 0.6))), size=(L, k_top), dtype=np.uint32)
    elif pat == "dup4":
        base = rng.integers(0, E, size=(max(1, (L + 3) // 4), k_top), dtype=np.uint32)
        rhs_np = np.repeat(base, 4, axis=0)[:L]
    else:
        rhs_np = np.tile(np.arange(k_top, dtype=np.uint32) % E, (L, 1))
    rhs = mx.array(rhs_np)
    mx.eval(wq, sc, x, rhs)
    kw = {"rhs_indices": rhs, "transpose": True, "group_size": gs, "bits": bits, "mode": mode}
    if gsc is not None:
        mx.eval(gsc)
        kw["global_scale"] = gsc
    y = mx.gather_qmm(x, wq, sc, None, **kw)
    mx.eval(y)
    out[name] = np.array(y.view(mx.uint16)).tolist()
print("JSON:" + json.dumps(out))
"""
    eg_g4 = _run_gpu_child({}, eg_script)
    eg_ref = _run_gpu_child(
        {
            "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "0",
            "MLX_OMARCHY_GATHER_QMM_MXFP8_GROUP4": "0",
        },
        eg_script,
    )
    for name in eg_g4:
        if eg_g4[name] != eg_ref[name]:
            raise AssertionError(f"GatherQmmExpertGroup4 mismatch on {name}")
    print(f"PASS GatherQmmExpertGroup4 parallel: {len(eg_g4)}/{len(eg_g4)} 0-ULP bit-exact")

    # 2. InklingMessageGatePreDownBatchSg32BF16: 0-ULP parity vs batch and row
    # across N in 2..8 + independent float64 NumPy reference.
    mg_script = r"""
import json, numpy as np, mlx.core as mx
out = {}
for N in (2, 3, 4, 5, 6, 7, 8):
    D, R = 2304, 64
    rng = np.random.default_rng(900 + N)
    h = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
    m = mx.array(rng.standard_normal((1, N, D)).astype(np.float32))
    w = mx.array(rng.standard_normal((R, 2 * D)).astype(np.float32) * 0.05).astype(mx.bfloat16)
    mx.eval(h, m, w)
    y = mx.fast.inkling_message_gate_pre_down(h, m, w, 1e-6)
    mx.eval(y)
    out[f"N{N}"] = np.array(y.view(mx.uint16)).tolist()
    if N == 4:
        out["_f64_case"] = {
            "h": np.array(h).tolist(),
            "m": np.array(m).tolist(),
            "w": np.array(w.astype(mx.float32)).tolist(),
            "y": np.array(y.astype(mx.float32)).tolist(),
        }
print("JSON:" + json.dumps(out))
"""
    mg_sg32 = _run_gpu_child({"MLX_OMARCHY_MG_PREDOWN": "batch_sg32"}, mg_script)
    mg_batch = _run_gpu_child({"MLX_OMARCHY_MG_PREDOWN": "batch"}, mg_script)
    mg_row = _run_gpu_child({"MLX_OMARCHY_MG_PREDOWN": "row"}, mg_script)
    for N in (2, 3, 4, 5, 6, 7, 8):
        k = f"N{N}"
        if mg_sg32[k] != mg_batch[k]:
            raise AssertionError(f"MessageGatePreDownBatchSg32 != batch on {k}")
        if mg_sg32[k] != mg_row[k]:
            raise AssertionError(f"MessageGatePreDownBatchSg32 != row on {k}")
    print("PASS InklingMessageGatePreDownBatchSg32BF16: N=2..8 0-ULP bit-exact vs batch and row")

    c = mg_sg32["_f64_case"]
    h64 = np.asarray(c["h"], dtype=np.float64)[0]
    m64 = np.asarray(c["m"], dtype=np.float64)[0]
    w64 = np.asarray(c["w"], dtype=np.float64)
    y64 = np.asarray(c["y"], dtype=np.float64)[0]
    h_norm = h64 / np.sqrt(np.mean(h64 * h64, axis=-1, keepdims=True) + 1e-6)
    m_norm = m64 / np.sqrt(np.mean(m64 * m64, axis=-1, keepdims=True) + 1e-6)
    hm = np.concatenate([h_norm, m_norm], axis=-1)
    ref = hm @ w64.T
    max_abs = float(np.max(np.abs(y64 - ref)))
    rmse = float(np.sqrt(np.mean((y64 - ref) ** 2)))
    if max_abs >= 0.05 or rmse >= 0.02:
        raise AssertionError(
            f"float64 ref mismatch: max_abs={max_abs:.6f} rmse={rmse:.6f}"
        )
    print(f"PASS float64 NumPy reference (max_abs={max_abs:.6f}, rmse={rmse:.6f})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        Wave9AVerifyFastContractTests
    )
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=args.require_runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
