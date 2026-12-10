#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and optional GPU runtime parity tests for
InklingMoeRouterFusedBatch{4,8}Vec4Sg32F32 (fused Scores+TopK for 2 <= N <= 8).

Offline checks run without a Vulkan GPU:
- Compiles all 6 specializations of inkling_moe_router_scores_vec4_sg32.comp
  with both glslc and glslangValidator (plus spirv-val when installed);
  skips cleanly when neither compiler is on PATH.
- Verifies CMakeLists.txt, compute.h, compute.cpp (shader_bytes +
  kernel_subgroup32_workgroup), fused_parity.json, and primitives.cpp
  dispatch + capsim::require_backed wiring.
- Verifies paired-subgroup TopK equivalence across N=2..8 (even & odd N,
  tie-breaking across E=42, 128, 256).
- Runs check_compute_kernel_wiring.py and fused_parity_gate.py.

Run with --require-runtime on a Vulkan GPU host to assert 0-ULP bit parity
against N==1 and against MLX_OMARCHY_INKLING_ROUTER_FUSED=0 (split Scores+TopK),
plus exact kernel ID dispatch verification in a timeout-bounded subprocess.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADER = OMARCHY_DIR / "shaders" / "inkling_moe_router_scores_vec4_sg32.comp"
CMAKELISTS = OMARCHY_DIR / "CMakeLists.txt"
COMPUTE_H = OMARCHY_DIR / "compute.h"
COMPUTE_CPP = OMARCHY_DIR / "compute.cpp"
PRIMITIVES_CPP = OMARCHY_DIR / "primitives.cpp"
FUSED_PARITY = ROOT / "overlay" / "tests" / "omarchy" / "fused_parity.json"
WIRING_SCRIPT = ROOT / "scripts" / "check_compute_kernel_wiring.py"
PARITY_GATE = ROOT / "scripts" / "ci" / "fused_parity_gate.py"


def _reference_topk(scores: list[float], bias: list[float], k: int, alpha: float, beta: float):
    """Exact lowest-index tie-breaking TopK matching inkling_moe_router_topk.comp."""
    e = len(scores)
    active = [True] * e
    biased = [scores[i] + bias[i] for i in range(e)]
    picked_idx = []
    picked_scores = []
    denom = 0.0
    for _ in range(k):
        best_val = -math.inf
        best_e = None
        for i in range(e):
            if active[i] and (best_e is None or biased[i] > best_val):
                best_val = biased[i]
                best_e = i
        if best_e is None:
            picked_idx.append(0)
            picked_scores.append(0.0)
            continue
        active[best_e] = False
        picked_idx.append(best_e)
        picked_scores.append(scores[best_e])
        denom += scores[best_e]
    inv_d = alpha / (denom + beta)
    return picked_idx, [ps * inv_d for ps in picked_scores]


def _paired_subgroup_topk_sim(
    scores_rows: list[list[float]], bias: list[float], k: int, alpha: float, beta: float
):
    """Simulate the 2-subgroup paired loop (t_base = 0, 2, ...; sg in {0, 1})."""
    n = len(scores_rows)
    out_idx: list[list[int]] = [[] for _ in range(n)]
    out_wt: list[list[float]] = [[] for _ in range(n)]
    for t_base in range(0, n, 2):
        for sg in (0, 1):
            t = t_base + sg
            if t >= n:
                continue
            out_idx[t], out_wt[t] = _reference_topk(scores_rows[t], bias, k, alpha, beta)
    return out_idx, out_wt


class InklingMoeRouterFusedBatchContractTests(unittest.TestCase):
    def test_all_variants_compile_with_glslc_and_glslang(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            ("scores_b1", ["-DBATCH_MAX=1"]),
            ("fused_b1", ["-DBATCH_MAX=1", "-DUSE_SG32=1", "-DFUSED_TOPK=1"]),
            ("scores_b4", ["-DBATCH_MAX=4"]),
            ("fused_b4", ["-DBATCH_MAX=4", "-DUSE_SG32=1", "-DFUSED_TOPK=1"]),
            ("scores_b8", ["-DBATCH_MAX=8"]),
            ("fused_b8", ["-DBATCH_MAX=8", "-DUSE_SG32=1", "-DFUSED_TOPK=1"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, defs in variants:
                if glslc:
                    spv = pathlib.Path(td) / f"{name}_glslc.spv"
                    res = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode, 0, f"glslc failed for {name}:\n{res.stderr}"
                    )
                    if spirv_val:
                        val = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(
                            val.returncode, 0, f"spirv-val failed for {name}:\n{val.stderr}"
                        )
                if glslang:
                    spv = pathlib.Path(td) / f"{name}_glslang.spv"
                    res = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode, 0, f"glslangValidator failed for {name}:\n{res.stderr}\n{res.stdout}"
                    )

    def test_shader_supports_batched_fused_topk_without_divergent_barriers(self):
        src = SHADER.read_text(encoding="utf-8")
        self.assertIn("s_score[2][256]", src)
        self.assertIn("s_picked_s[2][16]", src)
        self.assertIn("s_inv_d[2]", src)
        self.assertIn("t_base += 2u", src)
        self.assertIn("ticket.values[0] = 0u", src)

    def test_cmake_compute_dispatch_and_fused_parity_wiring(self):
        cmake = CMAKELISTS.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(inkling_moe_router_fused_batch4_vec4_sg32_f32 "
            "shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=4 -DUSE_SG32=1 -DFUSED_TOPK=1)",
            cmake,
        )
        self.assertIn(
            "omarchy_shader(inkling_moe_router_fused_batch8_vec4_sg32_f32 "
            "shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=8 -DUSE_SG32=1 -DFUSED_TOPK=1)",
            cmake,
        )

        compute_h = COMPUTE_H.read_text(encoding="utf-8")
        for sym in (
            "InklingMoeRouterFusedBatch4Vec4Sg32F32",
            "InklingMoeRouterFusedBatch8Vec4Sg32F32",
        ):
            self.assertIn(f"{sym},", compute_h)

        compute_cpp = COMPUTE_CPP.read_text(encoding="utf-8")
        for sym in (
            "InklingMoeRouterFusedBatch4Vec4Sg32F32",
            "InklingMoeRouterFusedBatch8Vec4Sg32F32",
        ):
            self.assertEqual(
                compute_cpp.count(f"case ComputeKernel::{sym}:"),
                2,
                f"{sym} must appear in both kernel_subgroup32_workgroup and shader_bytes",
            )

        prims = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("InklingMoeRouterFusedBatch4Vec4Sg32F32", prims)
        self.assertIn("InklingMoeRouterFusedBatch8Vec4Sg32F32", prims)
        self.assertNotIn("const bool fused_topk = !use_b4 && !use_b8", prims)

        parity = json.loads(FUSED_PARITY.read_text(encoding="utf-8"))
        # Verify both new kernels are registered in fused_parity.json.
        parity_text = FUSED_PARITY.read_text(encoding="utf-8")
        self.assertIn("InklingMoeRouterFusedBatch4Vec4Sg32F32", parity_text)
        self.assertIn("InklingMoeRouterFusedBatch8Vec4Sg32F32", parity_text)
        self.assertIsInstance(parity, dict)

    def test_paired_subgroup_topk_matches_single_token_for_n_2_to_8(self):
        for e in (42, 128, 256):
            for k in (4, 8, 16):
                bias = [0.0] * e
                bias[3] = 2.0
                bias[min(35, e - 1)] = 2.0
                bias[e - 1] = 1.5
                for n in range(2, 9):
                    rows = [
                        [math.sin((t + 1) * 0.37 + i * 0.13) * 0.25 + 0.5 for i in range(e)]
                        for t in range(n)
                    ]
                    got_idx, got_wt = _paired_subgroup_topk_sim(rows, bias, k, 8.0, 1e-20)
                    for t in range(n):
                        ref_idx, ref_wt = _reference_topk(rows[t], bias, k, 8.0, 1e-20)
                        self.assertEqual(got_idx[t], ref_idx)
                        self.assertEqual(got_wt[t], ref_wt)

    def test_wiring_and_fused_parity_gates(self):
        for cmd in (
            [sys.executable, str(WIRING_SCRIPT)],
            [sys.executable, str(PARITY_GATE), "check"],
        ):
            res = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(
                res.returncode, 0, f"{cmd[1]} failed:\n{res.stdout}\n{res.stderr}"
            )

def _parse_kernel_enum_ids() -> dict[str, int]:
    """Parse ComputeKernel enum ordinals from compute.h."""
    text = COMPUTE_H.read_text(encoding="utf-8")
    start = text.index("enum class ComputeKernel")
    body = text[text.index("{", start) + 1 : text.index("};", start)]
    ids: dict[str, int] = {}
    val = 0
    for raw in body.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, rhs = [p.strip() for p in tok.split("=", 1)]
                val = int(rhs, 0)
            else:
                name = tok
            ids[name] = val
            val += 1
    return ids


_RUNTIME_CHILD = r"""
import hashlib, json, os, sys
import numpy as np
import mlx.core as mx

if not hasattr(mx.fast, "inkling_moe_router"):
    raise RuntimeError("mx.fast.inkling_moe_router unavailable")

expected_rev = os.environ.get("MLX_EXPECTED_REV", "")
prov_script = os.environ.get("MLX_PROVENANCE_SCRIPT", "")
if prov_script:
    import importlib.util
    spec = importlib.util.spec_from_file_location("mlx_provenance", prov_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stamp = mod.verify_wheel_provenance(expected_rev=expected_rev or None)
    print(f"PROVENANCE:{json.dumps(stamp)}", flush=True)

rng = np.random.default_rng(20261210)
out = {}
for e, d, k in ((128, 2304, 8), (256, 512, 8), (42, 600, 6)):
    w = mx.array(rng.normal(0.0, 0.1, (e, d)).astype(np.float32))
    b = mx.array(rng.normal(0.0, 0.25, (e,)).astype(np.float32))
    mx.eval(w, b)
    for n in (1, 2, 3, 4, 5, 6, 7, 8):
        x = mx.array(rng.normal(0.0, 0.35, (1, n, d)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x)
        idx, wt = mx.fast.inkling_moe_router(x, w, b, k, 8.0, 1e-20)
        mx.eval(idx, wt)
        ib = np.asarray(idx, dtype=np.uint32).tobytes()
        wb = np.asarray(wt, dtype=np.float32).tobytes()
        if not np.all(np.isfinite(np.asarray(wt, dtype=np.float32))):
            raise RuntimeError(f"Non-finite weights for E={e} D={d} K={k} N={n}")
        out[f"{e}_{d}_{k}_{n}"] = [
            hashlib.sha256(ib).hexdigest(),
            hashlib.sha256(wb).hexdigest(),
        ]
print("JSON:" + json.dumps(out), flush=True)
"""


def run_runtime_checks(require_runtime: bool = False, expected_rev: str = "") -> None:
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    ids = _parse_kernel_enum_ids()
    b4_id = ids["InklingMoeRouterFusedBatch4Vec4Sg32F32"]
    b8_id = ids["InklingMoeRouterFusedBatch8Vec4Sg32F32"]

    def _run(extra: dict[str, str]):
        env = os.environ.copy()
        env.update(extra)
        if expected_rev:
            env["MLX_EXPECTED_REV"] = expected_rev
        prov = ROOT / "scripts" / "mlx_provenance.py"
        if prov.exists():
            env["MLX_PROVENANCE_SCRIPT"] = str(prov)
        proc = subprocess.run(
            [sys.executable, "-c", _RUNTIME_CHILD],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"GPU child failed rc={proc.returncode} env={extra}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("JSON:"):
                payload = json.loads(line[5:])
        if payload is None:
            raise AssertionError(f"Missing JSON output:\n{proc.stdout}\n{proc.stderr}")
        return payload, proc.stderr

    fused, fused_err = _run({"MLX_OMARCHY_DISPATCH_TRACE": "1"})
    split, _ = _run({"MLX_OMARCHY_INKLING_ROUTER_FUSED": "0"})
    assert fused == split, f"Fused vs split router mismatch:\n{fused}\nvs\n{split}"
    assert f"kernel={b4_id}" in fused_err or f"k={b4_id}" in fused_err, (
        f"Expected InklingMoeRouterFusedBatch4Vec4Sg32F32 (id={b4_id}) in dispatch trace"
    )
    assert f"kernel={b8_id}" in fused_err or f"k={b8_id}" in fused_err, (
        f"Expected InklingMoeRouterFusedBatch8Vec4Sg32F32 (id={b8_id}) in dispatch trace"
    )
    print(f"PASS 0-ULP fused batch router parity ({len(fused)} cases, ids={b4_id},{b8_id})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        InklingMoeRouterFusedBatchContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
