#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and live GPU parity tests for
QmmVecQ4Batch{5,6,7,8}W2InlineS8BF16 (coalesced uvec2/uvec4, inline Q4_NIB
zero-spill + next-weight/scale/bias prefetching for Q4 group-64 bf16 M=5..8,
0-ULP bit-exact to single-row M=1 QmmVecQ4WordSubgroupBF16)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = (
    ROOT
    / "overlay"
    / "mlx"
    / "backend"
    / "omarchy"
    / "shaders"
    / "qmm_vec_q4_batch_w2.comp"
)
CMAKE = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"
COMPUTE_H = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
COMPUTE_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp"


def _parse_kernel_enum_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:[^{]*\{(.*?)\};", text, re.DOTALL)
    if not m:
        raise RuntimeError("ComputeKernel enum not found in compute.h")
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, val = [p.strip() for p in tok.split("=", 1)]
                idx = int(val, 0)
                ids[name] = idx
                idx += 1
            else:
                ids[tok] = idx
                idx += 1
    return ids


def _parse_case_kernels(stderr: str) -> dict[str, list[int]]:
    cases: dict[str, list[int]] = {}
    cur: str | None = None
    for line in stderr.splitlines():
        if line.startswith("CASE_BEGIN:"):
            cur = line.split(":", 1)[1].strip()
            cases[cur] = []
        elif line.startswith("CASE_END:"):
            cur = None
        elif cur is not None:
            m = re.search(r"DISPATCH\s+kernel=(\d+)", line)
            if m:
                cases[cur].append(int(m.group(1)))
    return cases


def _resolve_expected_rev(explicit: str = "", require: bool = False) -> str:
    rev = explicit.strip() or os.environ.get("MLX_EXPECTED_REV", "").strip()
    if rev:
        return rev.lower()[:7]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            return out.lower()[:7]
    except Exception:
        pass
    if require:
        raise RuntimeError(
            "Could not resolve expected git revision; pass --expected-rev or MLX_EXPECTED_REV"
        )
    return ""


class QmmVecQ4B58W2InlineContractTests(unittest.TestCase):
    def test_shader_cmake_compute_and_dispatch_wiring(self) -> None:
        shader = SHADER.read_text(encoding="utf-8")
        for b in (5, 6, 7, 8):
            self.assertIn(f"#if BATCH_ROWS >= {b}", shader)
        self.assertIn("wv0_n", shader)
        self.assertIn("wv1_n", shader)

        cmake = CMAKE.read_text(encoding="utf-8")
        compute_h = COMPUTE_H.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP.read_text(encoding="utf-8")
        prim = PRIMITIVES_CPP.read_text(encoding="utf-8")
        for b in (5, 6, 7, 8):
            self.assertIn(f"qmm_vec_q4_batch{b}_w2_inline_s8_bf16", cmake)
            self.assertIn(f"QmmVecQ4Batch{b}W2InlineS8BF16", compute_h)
            self.assertIn(f"qmm_vec_q4_batch{b}_w2_inline_s8_bf16.h", compute_cpp)
            self.assertIn(f"QmmVecQ4Batch{b}W2InlineS8BF16", compute_cpp)
            self.assertIn(f"QmmVecQ4Batch{b}W2InlineS8BF16", prim)
        self.assertIn("MLX_OMARCHY_QMV_Q4_B58_W2", prim)

    def test_all_b58_w2_inline_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        variants = [
            [f"-DBATCH_ROWS={b}", "-DSLOTS_PER_GROUP=8u", "-DINLINE_B4=1"]
            for b in (5, 6, 7, 8)
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, defines in enumerate(variants):
                if glslc:
                    spv = os.path.join(td, f"glslc_{idx}.spv")
                    cmd = [glslc, "--target-env=vulkan1.3", "-O", *defines, str(SHADER), "-o", spv]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(r.returncode, 0, f"glslc failed ({defines}): {r.stderr}")
                    if spirv_val:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", spv],
                            capture_output=True, text=True, timeout=60, check=False,
                        )
                        self.assertEqual(vr.returncode, 0, f"spirv-val failed: {vr.stderr}")
                if glslang:
                    spv = os.path.join(td, f"glslang_{idx}.spv")
                    cmd = [
                        glslang, "-V", "--target-env", "vulkan1.3", "-S", "comp",
                        *defines, str(SHADER), "-o", spv,
                    ]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(r.returncode, 0, f"glslangValidator failed ({defines}): {r.stdout}\n{r.stderr}")
                    if spirv_val:
                        vr = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", spv],
                            capture_output=True, text=True, timeout=60, check=False,
                        )
                        self.assertEqual(vr.returncode, 0, f"spirv-val failed: {vr.stderr}")

    def test_kernel_ids_and_trace_parser(self) -> None:
        ids = _parse_kernel_enum_ids()
        for b in (5, 6, 7, 8):
            self.assertIn(f"QmmVecQ4Batch{b}W2InlineS8BF16", ids)
            self.assertIn(f"QmmVecQ4WordSubgroupBatch{b}R2S8BF16", ids)


_RUNTIME_CHILD = r"""
import hashlib, json, os, re, sys
import numpy as np
import mlx.core as mx

expected_rev = os.environ.get("MLX_EXPECTED_REV", "").strip().lower()[:7]
scripts_dir = os.environ.get("MLX_SCRIPTS_DIR", "")
if scripts_dir:
    sys.path.insert(0, scripts_dir)
    import mlx_provenance as mp
    prov = mp.installed_provenance()
    print("PROVENANCE=" + mp.provenance_line(prov), flush=True)
    if prov.get("verified") != "match":
        raise RuntimeError(f"provenance mismatch: {prov}")
    if expected_rev:
        dist_ver = str(prov.get("dist_version") or "")
        m = re.search(r"\+(?:diag\.)?([0-9a-fA-F]{7,})", dist_ver)
        got = m.group(1).lower()[:7] if m else "<missing>"
        if got != expected_rev:
            raise RuntimeError(
                f"wheel source stamp mismatch: installed={dist_ver!r} (got={got}) != expected={expected_rev}"
            )

rng = np.random.default_rng(20261210)
out = {}
# Cover Inkling-2-Mini qkv (2304->7424), o_proj (3072->2304), odd N tail (131, 448),
# strided [1, M, K] activation view, and [B, 1, K] multi-stream decode for M/B = 5, 6, 7, 8!
shapes = [
    ("qkv",    7424, 2304, False, False),
    ("o_proj", 2304, 3072, False, False),
    ("tailN", 132, 512, False, False),
    ("strided", 384, 2304, True,  False),
    ("b_dec",   384, 2304, False, True),
]
for sname, N, K, strided, is_b_dec in shapes:
    wf = mx.array(rng.normal(0.0, 0.2, (N, K)).astype(np.float32)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(wf, group_size=64, bits=4, mode="affine")
    mx.eval(wq, sc, bi)
    for M in (5, 6, 7, 8):
        name = f"{sname}_M{M}"
        if strided:
            big = mx.array(rng.normal(0.0, 0.5, (1, M, K + 64)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(big)
            x = big[:, :, :K]
        elif is_b_dec:
            x = mx.array(rng.normal(0.0, 0.5, (M, 1, K)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)
        else:
            x = mx.array(rng.normal(0.0, 0.5, (1, M, K)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)
        print(f"CASE_BEGIN:{name}", file=sys.stderr, flush=True)
        y = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
        mx.eval(y)
        print(f"CASE_END:{name}", file=sys.stderr, flush=True)
        arr = np.asarray(y.astype(mx.float32))
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite output for {name}")
        out[name] = hashlib.sha256(arr.tobytes()).hexdigest()

        # Also compute 1-by-1 M=1 reference hash on first pass (M=5..8 must be 0-ULP to M=1!)
        if os.environ.get("COMPUTE_M1_REF") == "1":
            rows = []
            for r in range(M):
                xr = x[r : r + 1] if is_b_dec else x[:, r : r + 1, :]
                yr = mx.quantized_matmul(xr, wq, sc, bi, transpose=True, group_size=64, bits=4, mode="affine")
                mx.eval(yr)
                rows.append(np.asarray(yr.astype(mx.float32)))
            ref = np.concatenate(rows, axis=0 if is_b_dec else 1)
            out[name + "_m1ref"] = hashlib.sha256(ref.tobytes()).hexdigest()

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
    exp_rev = _resolve_expected_rev(expected_rev, require=require_runtime)

    def _run(extra: dict[str, str]):
        env = os.environ.copy()
        env["MLX_SCRIPTS_DIR"] = str(ROOT / "scripts")
        if exp_rev:
            env["MLX_EXPECTED_REV"] = exp_rev
        env.update(extra)
        proc = subprocess.run(
            [sys.executable, "-c", _RUNTIME_CHILD],
            env=env, capture_output=True, text=True, timeout=180, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"GPU child failed rc={proc.returncode} env={extra}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                print(line, flush=True)
            elif line.startswith("JSON:"):
                payload = json.loads(line[5:])
        if payload is None:
            raise AssertionError(f"Missing JSON:\n{proc.stdout}\n{proc.stderr}")
        return payload, _parse_case_kernels(proc.stderr), proc.stderr

    w2_h, w2_k, w2_err = _run(
        {"MLX_OMARCHY_QMV_Q4_B58_W2": "1", "COMPUTE_M1_REF": "1", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )
    old_h, old_k, _ = _run(
        {"MLX_OMARCHY_QMV_Q4_B58_W2": "0", "MLX_OMARCHY_TRACE_DISPATCH": "1"}
    )

    checked = 0
    for name in old_h:
        M = int(name.rsplit("_M", 1)[1])
        want_new = ids[f"QmmVecQ4Batch{M}W2InlineS8BF16"]
        want_old = ids[f"QmmVecQ4WordSubgroupBatch{M}R2S8BF16"]
        assert w2_h[name] == old_h[name], f"0-ULP mismatch vs R2S8 for {name}"
        assert w2_h[name] == w2_h[name + "_m1ref"], f"0-ULP mismatch vs M=1 for {name}"
        assert w2_k.get(name) == [want_new], f"{name}: expected [{want_new}], got {w2_k.get(name)}\n{w2_err}"
        assert old_k.get(name) == [want_old], f"{name}: expected old [{want_old}], got {old_k.get(name)}"
        checked += 1

    print(
        f"RUNTIME_PASS: {checked}/20 cases 0-ULP bit-identical vs BOTH M=1 single-row and old R2S8 "
        f"(W2InlineS8 B5..8={[ids[f'QmmVecQ4Batch{b}W2InlineS8BF16'] for b in (5,6,7,8)]})"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default="")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ4B58W2InlineContractTests
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        run_runtime_checks(require_runtime=True, expected_rev=args.expected_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
