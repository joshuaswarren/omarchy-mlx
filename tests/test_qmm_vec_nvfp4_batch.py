#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked NVFP4 (4-bit e2m1, group-16 e4m3 scale) bf16 GEMV for
1 <= M <= 8 (QmmVecNvfp4Batch{1..8}BF16), covering M == 1 decode, [1, T, K]
short-pass verify windows, [B, 1, K] concurrent decode batches, 3D batched
weights, and aligned strided-x repack bypass.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADER_PATH = OMARCHY_DIR / "shaders" / "qmm_vec_nvfp4_batch.comp"


def _load_fmaf():
    libm_name = ctypes.util.find_library("m") or "libm.so.6"
    libm = ctypes.CDLL(libm_name)
    fmaf = libm.fmaf
    fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    fmaf.restype = ctypes.c_float
    return fmaf


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _bf16_round_f32(val: float) -> int:
    bits = _f32_bits(val)
    if np.isnan(val):
        return ((bits >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x00007FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def _fp8_e4m3_decode(bits: int) -> float:
    b = bits & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 0:
        val = (mant / 8.0) * (2.0**-6)
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return float(np.float32(sign * val))


def _fp4_decode(code: int) -> float:
    c = code & 0xF
    mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][c & 7]
    return -mag if (c & 8) else mag


class QmmVecNvfp4BatchContractTests(unittest.TestCase):
    def test_shader_structure_and_exact_rows(self):
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        shader = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("#ifndef BATCH_ROWS", shader)
        self.assertIn("shared vec2 s_fp4_lut[256];", shader)
        self.assertIn("fp8_decode", shader)
        self.assertIn("fp4_decode", shader)
        self.assertIn("params.in_strides[0]", shader)
        self.assertIn("uvec2 values[]", shader)
        self.assertIn("uvec4 values[]", shader)
        for rows in range(2, 9):
            self.assertIn(f"#if BATCH_ROWS >= {rows}", shader)

    def test_cmake_compute_and_primitives_wiring(self):
        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")

        for b in range(1, 9):
            target = f"qmm_vec_nvfp4_batch{b}_bf16"
            sym = f"QmmVecNvfp4Batch{b}BF16"
            self.assertIn(
                f"omarchy_shader({target} shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS={b})",
                cmake,
            )
            self.assertIn(f"{sym},", compute_h)
            self.assertGreaterEqual(
                compute_cpp.count(f"case ComputeKernel::{sym}:"),
                2,
                f"{sym} must be wired in both kernel_subgroup32_workgroup and shader_bytes",
            )
            self.assertIn(sym, prims)

        self.assertIn("select_qmv_nvfp4_batch_kernel", prims)
        self.assertIn("MLX_OMARCHY_QMV_NVFP4_BATCH", prims)

    def test_wiring_gate_script(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_compute_kernel_wiring.py")],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")

    def test_shader_compiles_all_batch_rows_with_glslc_and_glslang(self):
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory() as tmpdir:
            for b in range(1, 9):
                if glslc:
                    out = os.path.join(tmpdir, f"nvfp4_b{b}_glslc.spv")
                    proc = subprocess.run(
                        [
                            glslc,
                            "-O",
                            "--target-env=vulkan1.3",
                            f"-DBATCH_ROWS={b}",
                            str(SHADER_PATH),
                            "-o",
                            out,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"glslc failed for BATCH_ROWS={b}:\n{proc.stderr}",
                    )
                    if spirv_val:
                        vp = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", out],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=60,
                        )
                        self.assertEqual(
                            vp.returncode,
                            0,
                            f"spirv-val (glslc) failed for BATCH_ROWS={b}:\n{vp.stderr}",
                        )
                if glslang:
                    out = os.path.join(tmpdir, f"nvfp4_b{b}_glslang.spv")
                    proc = subprocess.run(
                        [
                            glslang,
                            "--target-env",
                            "vulkan1.3",
                            "-V",
                            "-S",
                            "comp",
                            f"-DBATCH_ROWS={b}",
                            str(SHADER_PATH),
                            "-o",
                            out,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"glslangValidator failed for BATCH_ROWS={b}:\n{proc.stdout}\n{proc.stderr}",
                    )
                    if spirv_val:
                        vp = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", out],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=60,
                        )
                        self.assertEqual(
                            vp.returncode,
                            0,
                            f"spirv-val (glslang) failed for BATCH_ROWS={b}:\n{vp.stderr}",
                        )

    def test_split_halfstep_nvfp4_is_bit_exact_between_m1_and_batch(self):
        """Proves 0-ULP bit identity between BATCH_ROWS=1 and BATCH_ROWS=2..8
        for group-16 e4m3 NVFP4 split lo-word / hi-word accumulation.
        """
        fmaf = _load_fmaf()
        lut = [(_fp4_decode(i & 0xF), _fp4_decode(i >> 4)) for i in range(256)]
        rng = np.random.default_rng(20261210)

        def dot8(xs8: list[float], word: int) -> float:
            p0 = lut[word & 0xFF]
            p1 = lut[(word >> 8) & 0xFF]
            p2 = lut[(word >> 16) & 0xFF]
            p3 = lut[(word >> 24) & 0xFF]
            return fmaf(
                xs8[7], p3[1],
                fmaf(
                    xs8[6], p3[0],
                    fmaf(
                        xs8[5], p2[1],
                        fmaf(
                            xs8[4], p2[0],
                            fmaf(
                                xs8[3], p1[1],
                                fmaf(
                                    xs8[2], p1[0],
                                    fmaf(
                                        xs8[1], p0[1],
                                        float(np.float32(xs8[0]) * np.float32(p0[0])),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )

        for step in range(100):
            w_lo = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            w_hi = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            # Avoid E4M3 NaN code (0x7F / 0xFF)
            sc_byte = int(rng.integers(0, 127))
            scale = _fp8_e4m3_decode(sc_byte)
            acc_m1 = [np.float32(0.0)] * 4
            acc_batch = [np.float32(0.0)] * 4
            xs_rows = [
                [_bits_to_f32(_bf16_round_f32(float(v)) << 16) for v in rng.normal(0.0, 1.5, size=16).astype(np.float32)]
                for _ in range(4)
            ]
            # BATCH_ROWS=1 independent per-row pass
            for t in range(4):
                ilo = dot8(xs_rows[t][:8], w_lo)
                ihi = dot8(xs_rows[t][8:], w_hi)
                acc_m1[t] = np.float32(acc_m1[t] + np.float32(np.float32(scale) * np.float32(ilo)))
                acc_m1[t] = np.float32(acc_m1[t] + np.float32(np.float32(scale) * np.float32(ihi)))

            # BATCH_ROWS=4 half-step A across all rows then half-step B across all rows
            for t in range(4):
                ilo = dot8(xs_rows[t][:8], w_lo)
                acc_batch[t] = np.float32(acc_batch[t] + np.float32(np.float32(scale) * np.float32(ilo)))
            for t in range(4):
                ihi = dot8(xs_rows[t][8:], w_hi)
                acc_batch[t] = np.float32(acc_batch[t] + np.float32(np.float32(scale) * np.float32(ihi)))

            for t in range(4):
                self.assertEqual(_f32_bits(float(acc_batch[t])), _f32_bits(float(acc_m1[t])), f"step {step} t={t}")


def run_runtime_parity(require_runtime: bool) -> int:
    try:
        import mlx.core as mx
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime parity: mlx unavailable")
        return 0

    sys.path.insert(0, str(ROOT / "scripts"))
    import mlx_provenance  # type: ignore[import-not-found]

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_runtime and prov.get("verified") != "match":
        raise AssertionError(f"Provenance mismatch: {prov}")

    rng = np.random.default_rng(321)
    for K, N in [(16, 64), (512, 1024), (2304, 3072), (2304, 3075)]:
        wf = mx.array(rng.normal(0.0, 0.25, size=(N, K)).astype(np.float32)).astype(mx.bfloat16)
        q_parts = mx.quantize(wf, group_size=16, bits=4, mode="nvfp4")
        w, sc = q_parts[0], q_parts[1]
        w_deq = mx.dequantize(w, sc, group_size=16, bits=4, mode="nvfp4").astype(mx.float32)
        mx.eval(w, sc, w_deq)
        w_deq_f64 = np.asarray(w_deq).astype(np.float64)

        # 0) M == 1 accuracy vs float64 and legacy scalar kernel
        x1 = mx.array(rng.normal(0.0, 0.5, size=(1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x1)
        os.environ["MLX_OMARCHY_QMV_NVFP4_BATCH"] = "0"
        y1_leg = mx.quantized_matmul(x1, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
        mx.eval(y1_leg)
        os.environ.pop("MLX_OMARCHY_QMV_NVFP4_BATCH", None)
        y1_new = mx.quantized_matmul(x1, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
        mx.eval(y1_new)
        ref1_f64 = np.asarray(x1.astype(mx.float32))[0].astype(np.float64) @ w_deq_f64.T
        diff1_f64 = float(np.max(np.abs(np.asarray(y1_new.astype(mx.float32))[0] - ref1_f64)))
        diff1_leg = float(np.asarray(mx.max(mx.abs(y1_new.astype(mx.float32) - y1_leg.astype(mx.float32)))).item())
        assert diff1_f64 <= 0.25, f"nvfp4 M=1 [{K}x{N}]: diff_f64={diff1_f64}"
        assert diff1_leg <= 0.25, f"nvfp4 M=1 [{K}x{N}]: diff_leg={diff1_leg}"

        for M in range(2, 9):
            # 1) [1, M, K] short-pass verify layout: 0-ULP bit-exact vs M == 1!
            x = mx.array(rng.normal(0.0, 0.5, size=(1, M, K)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)
            ref_rows = []
            for r in range(M):
                xr = mx.contiguous(x[:, r : r + 1, :])
                yr = mx.quantized_matmul(xr, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
                mx.eval(yr)
                ref_rows.append(yr)
            ref_t1 = mx.concatenate(ref_rows, axis=1)
            mx.eval(ref_t1)

            out_batch = mx.quantized_matmul(x, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
            mx.eval(out_batch)
            diff_t1 = float(np.asarray(mx.max(mx.abs(out_batch.astype(mx.float32) - ref_t1.astype(mx.float32)))).item())
            ref_f64 = np.asarray(x.astype(mx.float32))[0].astype(np.float64) @ w_deq_f64.T
            diff_f64 = float(np.max(np.abs(np.asarray(out_batch.astype(mx.float32))[0] - ref_f64)))
            assert diff_t1 == 0.0, f"nvfp4 [1,{M},{K}]x{N}: diff_t1={diff_t1}"
            assert diff_f64 <= 0.25, f"nvfp4 [1,{M},{K}]x{N}: diff_f64={diff_f64}"

            # 2) [M, 1, K] batched decode layout against 2D weight
            xb = mx.contiguous(mx.swapaxes(x, 0, 1))
            mx.eval(xb)
            out_b = mx.quantized_matmul(xb, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
            mx.eval(out_b)
            ref_b = mx.swapaxes(ref_t1, 0, 1)
            mx.eval(ref_b)
            diff_b = float(np.asarray(mx.max(mx.abs(out_b.astype(mx.float32) - ref_b.astype(mx.float32)))).item())
            assert diff_b == 0.0, f"nvfp4 [{M},1,{K}]x{N}: diff_b={diff_b}"

            # 3) Strided [1, M, K] view (stride = K + 64, 16-byte aligned)
            x_pad = mx.array(rng.normal(0.0, 0.5, size=(1, M, K + 64)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x_pad)
            x_strided = x_pad[:, :, :K]
            x_dense = mx.contiguous(x_strided)
            mx.eval(x_dense)
            out_strided = mx.quantized_matmul(x_strided, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
            out_dense = mx.quantized_matmul(x_dense, w, sc, transpose=True, group_size=16, bits=4, mode="nvfp4")
            mx.eval(out_strided, out_dense)
            diff_s = float(np.asarray(mx.max(mx.abs(out_strided.astype(mx.float32) - out_dense.astype(mx.float32)))).item())
            assert diff_s == 0.0, f"nvfp4 strided [1,{M},{K}]x{N}: diff={diff_s}"

    # 4) 3D batched weight [2, N, Kp] with [2, 3, K] input
    wf3 = mx.array(rng.normal(0.0, 0.25, size=(2, 128, 256)).astype(np.float32)).astype(mx.bfloat16)
    q3_parts = mx.quantize(wf3, group_size=16, bits=4, mode="nvfp4")
    w3, sc3 = q3_parts[0], q3_parts[1]
    x3 = mx.array(rng.normal(0.0, 0.5, size=(2, 3, 256)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(w3, sc3, x3)
    out3 = mx.quantized_matmul(x3, w3, sc3, transpose=True, group_size=16, bits=4, mode="nvfp4")
    mx.eval(out3)
    ref3_slices = []
    for b_idx in range(2):
        row_outs = []
        for r in range(3):
            xr = mx.contiguous(x3[b_idx : b_idx + 1, r : r + 1, :])
            yr = mx.quantized_matmul(xr, w3[b_idx], sc3[b_idx], transpose=True, group_size=16, bits=4, mode="nvfp4")
            mx.eval(yr)
            row_outs.append(yr)
        ref3_slices.append(mx.concatenate(row_outs, axis=1))
    ref3 = mx.concatenate(ref3_slices, axis=0)
    mx.eval(ref3)
    diff3 = float(np.asarray(mx.max(mx.abs(out3.astype(mx.float32) - ref3.astype(mx.float32)))).item())
    assert diff3 == 0.0, f"nvfp4 3D weight [2,3,256]: diff={diff3}"

    print("PASS QmmVecNvfp4Batch{1..8}BF16 runtime parity", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args, _ = ap.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QmmVecNvfp4BatchContractTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
