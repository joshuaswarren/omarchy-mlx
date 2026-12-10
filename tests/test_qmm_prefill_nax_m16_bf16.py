#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, wiring, and M5 Max NAX M16 verify parity test.

Covers QmmPrefillCoopmat16NaxM16BF16 (TM=16, TN=32, TK=32, 64 lanes, 1 acc,
5 KiB shmem, zero-copy strided-x) gated behind MLX_OMARCHY_QMM_NAX_VERIFY.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OMARCHY = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADER = OMARCHY / "shaders" / "qmm_prefill_coopmat16_nax_m16_bf16.comp"
COMPUTE_H = OMARCHY / "compute.h"
COMPUTE_CPP = OMARCHY / "compute.cpp"
CMAKE = OMARCHY / "CMakeLists.txt"
PRIMITIVES_CPP = OMARCHY / "primitives.cpp"
WIRING_SCRIPT = ROOT / "scripts" / "check_compute_kernel_wiring.py"


def _parse_kernel_id(name: str) -> int:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    if not m:
        raise AssertionError("ComputeKernel enum not found in compute.h")
    entries = []
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for item in line.split(","):
            tok = item.strip()
            if tok:
                entries.append(tok.split("=", 1)[0].strip())
    return entries.index(name)


def _glslc_supports_bf16(glslc: str) -> bool:
    probe = OMARCHY / "shaders" / "matmul_coopmat_direct.comp"
    with tempfile.TemporaryDirectory() as td:
        out_spv = Path(td) / "probe.spv"
        r = subprocess.run(
            [glslc, "--target-env=vulkan1.3", "-DUSE_BF16=1", str(probe), "-o", str(out_spv)],
            capture_output=True,
            text=True,
            check=False,
        )
        return r.returncode == 0


class QmmPrefillNaxM16ContractTests(unittest.TestCase):
    def test_shader_geometry_single_acc_and_strided_x(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader: {SHADER}")
        src = SHADER.read_text(encoding="utf-8")
        for token in (
            "#extension GL_KHR_cooperative_matrix : require",
            "#extension GL_EXT_bfloat16 : require",
            "const uint TM = 16u;",
            "const uint TN = 32u;",
            "const uint TK = 32u;",
            "layout(local_size_x = 64) in;",
            "shared bfloat16_t sX[TM * TK];",
            "shared bfloat16_t sW[TK * TN];",
            "shared float sDrain[2u * MAT_M * MAT_N];",
            "params.in_strides[0]",
            "coopMatMulAdd(mat_a, mat_b, acc0);",
        ):
            self.assertIn(token, src, f"missing {token!r} in {SHADER.name}")
        for forbidden in ("acc1", "acc2", "acc3"):
            self.assertNotIn(forbidden, src, f"unexpected extra accumulator {forbidden} in {SHADER.name}")

    def test_shader_compiles_with_glslc_and_spirv_val(self) -> None:
        glslc = shutil.which("glslc")
        if not glslc:
            self.skipTest("glslc not installed")
        if not _glslc_supports_bf16(glslc):
            self.skipTest("glslc lacks GL_EXT_bfloat16 support")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as td:
            spv = Path(td) / "nax_m16.spv"
            r = subprocess.run(
                [glslc, "-O", "--target-env=vulkan1.3", str(SHADER), "-o", str(spv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, f"glslc failed:\n{r.stderr}")
            if spirv_val:
                rv = subprocess.run(
                    [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(rv.returncode, 0, f"spirv-val failed:\n{rv.stderr}")

    def test_host_wiring_capsim_and_env_gate(self) -> None:
        ch = COMPUTE_H.read_text(encoding="utf-8")
        self.assertIn("QmmPrefillCoopmat16NaxM16BF16", ch)
        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn('#include "qmm_prefill_coopmat16_nax_m16_bf16.h"', cc)
        self.assertGreaterEqual(cc.count("ComputeKernel::QmmPrefillCoopmat16NaxM16BF16"), 3)
        cm = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(qmm_prefill_coopmat16_nax_m16_bf16 "
            "shaders/qmm_prefill_coopmat16_nax_m16_bf16.comp)",
            cm,
        )
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        for token in (
            "MLX_OMARCHY_QMM_NAX_VERIFY",
            "qmm_nax_verify_min_m",
            "qmm_nax_m16_device_ready",
            "QmmPrefillCoopmat16NaxM16BF16",
            "nax_verify_candidate",
        ):
            self.assertIn(token, pr, f"missing {token!r} in primitives.cpp")

    def test_wiring_gate_script(self) -> None:
        r = subprocess.run(
            [sys.executable, str(WIRING_SCRIPT)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, f"wiring gate failed:\n{r.stdout}\n{r.stderr}")

    def test_grid_and_shmem_budget_contract(self) -> None:
        tm, tn, tk, mat_m, mat_n = 16, 32, 32, 16, 16
        shmem = (tm * tk + tk * tn) * 2 + 2 * mat_m * mat_n * 4
        self.assertEqual(shmem, 5120)
        # On 40-core M5 Max, N=2304 produces 72 workgroups (1.8 WGs/core vs 18 on V2M128).
        self.assertEqual((2304 + tn - 1) // tn, 72)
        self.assertEqual((1024 + tn - 1) // tn, 32)
        self.assertEqual((8 + tm - 1) // tm, 1)


def _run_child(code: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def run_runtime_parity(require_runtime: bool) -> int:
    if importlib.util.find_spec("mlx.core") is None:
        if require_runtime:
            print("FAIL: mlx.core not importable", file=sys.stderr)
            return 1
        print("SKIP: mlx.core unavailable")
        return 0

    m16_id = _parse_kernel_id("QmmPrefillCoopmat16NaxM16BF16")
    copy_gen_id = _parse_kernel_id("CopyGeneralBF16")
    probe = _run_child(
        """
import mlx.core as mx
if not mx.metal.is_available() and not mx.default_device().type == mx.gpu:
    raise SystemExit(2)
info = mx.device_info()
name = str(info.get("device_name", ""))
print("DEVICE=" + name)
""",
        {},
    )
    if probe.returncode != 0:
        if require_runtime:
            print(f"FAIL: GPU probe failed:\n{probe.stderr}", file=sys.stderr)
            return 1
        print(f"SKIP: GPU probe unavailable: {probe.stderr.strip()}")
        return 0
    dev_name = ""
    for line in probe.stdout.splitlines():
        if line.startswith("DEVICE="):
            dev_name = line.split("=", 1)[1]
    if "G17C" not in dev_name and os.environ.get("MLX_OMARCHY_QMM_NAX_BF16") != "1":
        msg = f"device {dev_name!r} is not G17C (set MLX_OMARCHY_QMM_NAX_BF16=1 on BF16-coopmat hardware)"
        if require_runtime:
            print(f"FAIL: {msg}", file=sys.stderr)
            return 1
        print(f"SKIP: {msg}")
        return 0

    child_code = f"""
import os, numpy as np, mlx.core as mx
mx.random.seed(42)
M16_ID = {m16_id}
COPY_ID = {copy_gen_id}
mode = os.environ["TEST_MODE"]

def run_cases():
    results = {{}}
    for bits in (4, 8):
        for gs in (32, 64, 128):
            for m, n, k in ((5, 2304, 1024), (8, 2304, 1024), (7, 48, 256), (12, 128, 256), (16, 256, 256)):
                if k % gs != 0:
                    continue
                x = mx.random.normal((1, m, k)).astype(mx.bfloat16)
                wf = mx.random.normal((n, k)).astype(mx.bfloat16) * 0.25
                w, sc, bi = mx.quantize(wf, group_size=gs, bits=bits)
                mx.eval(x, w, sc, bi)
                y = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits)
                mx.eval(y)
                results[f"dense_b{{bits}}_g{{gs}}_m{{m}}_n{{n}}_k{{k}}"] = np.array(y.view(mx.uint16))
    # Strided [1, 8, 1024] slice (non-contiguous row stride > K)
    x_big = mx.random.normal((1, 8, 1536)).astype(mx.bfloat16)
    x_strided = x_big[:, :, :1024]
    wf = mx.random.normal((256, 1024)).astype(mx.bfloat16) * 0.25
    w, sc, bi = mx.quantize(wf, group_size=64, bits=4)
    mx.eval(x_big, w, sc, bi)
    print("STRIDED_BEGIN", file=__import__("sys").stderr, flush=True)
    y_s = mx.quantized_matmul(x_strided, w, sc, bi, transpose=True, group_size=64, bits=4)
    mx.eval(y_s)
    print("STRIDED_END", file=__import__("sys").stderr, flush=True)
    results["strided_q4_g64_m8"] = np.array(y_s.view(mx.uint16))
    # 3D batched [2, 8, 256]
    xb = mx.random.normal((2, 8, 256)).astype(mx.bfloat16)
    wb_f = mx.random.normal((2, 128, 256)).astype(mx.bfloat16) * 0.25
    wb, scb, bib = mx.quantize(wb_f, group_size=64, bits=4)
    mx.eval(xb, wb, scb, bib)
    yb = mx.quantized_matmul(xb, wb, scb, bib, transpose=True, group_size=64, bits=4)
    mx.eval(yb)
    results["batch3d_q4_g64_m8"] = np.array(yb.view(mx.uint16))
    np.savez(os.environ["OUT_NPZ"], **results)

run_cases()
"""
    with tempfile.TemporaryDirectory() as td:
        p_off = Path(td) / "off.npz"
        p_on = Path(td) / "on.npz"
        r_off = _run_child(
            child_code,
            {
                "TEST_MODE": "off",
                "MLX_OMARCHY_QMM_NAX_VERIFY": "0",
                "MLX_OMARCHY_NAX_V2": "0",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_off),
            },
        )
        r_on = _run_child(
            child_code,
            {
                "TEST_MODE": "on",
                "MLX_OMARCHY_QMM_NAX_VERIFY": "1",
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
                "OUT_NPZ": str(p_on),
            },
        )
        if r_off.returncode != 0 or r_on.returncode != 0:
            print(f"FAIL child rc off={r_off.returncode} on={r_on.returncode}\n{r_off.stderr}\n{r_on.stderr}", file=sys.stderr)
            return 1
        off_ids = [int(m) for m in re.findall(r"kernel=(\d+)", r_off.stderr)]
        if m16_id in off_ids:
            print(f"FAIL: kernel={m16_id} unexpectedly dispatched when MLX_OMARCHY_QMM_NAX_VERIFY=0", file=sys.stderr)
            return 1
        trace_ids = [int(m) for m in re.findall(r"kernel=(\d+)", r_on.stderr)]
        if m16_id not in trace_ids:
            print(f"FAIL: expected kernel={m16_id} in trace, saw {sorted(set(trace_ids))}", file=sys.stderr)
            return 1
        m_strided = re.search(r"STRIDED_BEGIN(.*?)STRIDED_END", r_on.stderr, re.DOTALL)
        if not m_strided:
            print("FAIL: missing STRIDED_BEGIN..STRIDED_END trace markers", file=sys.stderr)
            return 1
        strided_ids = [int(m) for m in re.findall(r"kernel=(\d+)", m_strided.group(1))]
        if m16_id not in strided_ids or copy_gen_id in strided_ids:
            print(f"FAIL: strided slice expected kernel={m16_id} without CopyGeneral({copy_gen_id}), saw {strided_ids}", file=sys.stderr)
            return 1
        import numpy as np

        d_off = np.load(p_off)
        d_on = np.load(p_on)
        for key in d_off.files:
            if "_m16_" in key:
                if not np.array_equal(d_off[key], d_on[key]):
                    print(f"FAIL {key}: expected 0-ULP exact match vs QmmPrefillCoopmat16NaxBF16", file=sys.stderr)
                    return 1
                continue
            a = d_off[key].astype(np.uint32) << 16
            b = d_on[key].astype(np.uint32) << 16
            fa = a.view(np.float32)
            fb = b.view(np.float32)
            if not (np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))):
                print(f"FAIL {key}: non-finite values detected", file=sys.stderr)
                return 1
            max_abs = float(np.max(np.abs(fa - fb)))
            if not np.isfinite(max_abs) or max_abs > 0.25:
                print(f"FAIL {key}: max_abs={max_abs}", file=sys.stderr)
                return 1
        print(f"PASS runtime parity ({len(d_off.files)} cases, M=16 0-ULP vs NaxBF16, zero CopyGeneral on strided, kernel={m16_id})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args, _ = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QmmPrefillNaxM16ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
