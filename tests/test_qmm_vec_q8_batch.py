#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked small-batch (2 <= B <= 8) affine 8-bit/group-64 bf16
quantized GEMV (QmmVecQ8G64Batch{2..8}BF16), covering both [1, T, K] short-pass
verify windows and [B, 1, K] concurrent decode batches plus strided-x bypass.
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
SHADER_PATH = OMARCHY_DIR / "shaders" / "qmm_vec_q8_batch.comp"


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


def _q8_byte_low(word: int, shift: int) -> float:
    field_unit = _bits_to_f32((150 - shift) << 23)
    raw = ((word & (0xFF << shift)) + ((150 - shift) << 23)) & 0xFFFFFFFF
    return float(np.float32(_bits_to_f32(raw)) - np.float32(field_unit))


def _q8_byte_ref(word: int, shift: int) -> float:
    if shift < 16:
        return _q8_byte_low(word, shift)
    return _q8_byte_low((word >> 16) & 0xFFFF, shift - 16)


def _q8_unpack4(word: int) -> tuple[float, float, float, float]:
    hi = (word >> 16) & 0xFFFF
    return (
        _q8_byte_low(word, 0),
        _q8_byte_low(word, 8),
        _q8_byte_low(hi, 0),
        _q8_byte_low(hi, 8),
    )


class QmmVecQ8BatchContractTests(unittest.TestCase):
    def test_shader_preunpack_exact_rows_and_strided_x(self):
        shader = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("#ifndef BATCH_ROWS", shader)
        self.assertIn("vec4 q8_unpack4(uint p)", shader)
        self.assertIn("params.in_strides[0]", shader)
        # Inner loop must not branch at runtime on B >= 2/3/4.
        self.assertNotIn("if (B >= 2u)", shader)
        self.assertNotIn("if (B >= 3u)", shader)
        self.assertNotIn("if (B >= 4u)", shader)
        # Pre-unpacked weight vectors must be consumed in Q8_BATCH_ROW rather
        # than re-running Q8_BYTE per token row.
        self.assertIn("vec4 w0_lo = q8_unpack4(w0.x);", shader)
        self.assertIn("vec4 w0_hi = q8_unpack4(w0.y);", shader)
        self.assertIn("vec4 w1_lo = q8_unpack4(w1.x);", shader)
        self.assertIn("vec4 w1_hi = q8_unpack4(w1.y);", shader)
        for rows in range(3, 9):
            self.assertIn(f"#if BATCH_ROWS >= {rows}", shader)

    def test_cmake_compute_and_primitives_wiring(self):
        cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        compute_h = (OMARCHY_DIR / "compute.h").read_text(encoding="utf-8")
        compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text(encoding="utf-8")
        prims = (OMARCHY_DIR / "primitives.cpp").read_text(encoding="utf-8")

        for b in range(2, 9):
            target = f"qmm_vec_q8_g64_batch{b}_bf16"
            sym = f"QmmVecQ8G64Batch{b}BF16"
            self.assertIn(
                f"omarchy_shader({target} shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS={b})",
                cmake,
            )
            self.assertIn(f"{sym},", compute_h)
            self.assertGreaterEqual(
                compute_cpp.count(f"case ComputeKernel::{sym}:"),
                2,
                f"{sym} must be wired in both kernel_subgroup32_workgroup and shader_bytes",
            )
            self.assertIn(sym, prims)

        self.assertIn("small_t_rows >= 2 && small_t_rows <= 8", prims)
        self.assertIn("select_qmv_q8_batch_kernel", prims)
        self.assertIn("MLX_OMARCHY_QMV_Q8_BATCH", prims)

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
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory() as tmpdir:
            for b in range(2, 9):
                if glslc:
                    out = os.path.join(tmpdir, f"q8_b{b}_glslc.spv")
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
                    out = os.path.join(tmpdir, f"q8_b{b}_glslang.spv")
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

    def test_preunpack_split_fma_is_bit_exact_with_single_row_q8(self):
        """Proves 0-ULP bit identity between QmmVecWordSubgroupBF16Q8G64's
        nested Q8_BYTE FMA chain and q8_unpack4 + split low-4/high-4 FMA chain.
        """
        fmaf = _load_fmaf()
        rng = np.random.default_rng(20261209)
        edge_words = [
            (0x00000000, 0x00000000),
            (0xFFFFFFFF, 0xFFFFFFFF),
            (0x01020304, 0x7F80FEFF),
            (0xFF00FF00, 0x00FF00FF),
        ]
        for step in range(200):
            if step < len(edge_words):
                lo, hi = edge_words[step]
            else:
                lo = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                hi = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            # Construct 8 exact bf16-rounded float32 activations.
            x_raw = rng.normal(0.0, 2.0, size=8).astype(np.float32)
            xs = [
                _bits_to_f32(_bf16_round_f32(float(v)) << 16)
                for v in x_raw
            ]
            scale = _bits_to_f32(_bf16_round_f32(float(rng.normal(0.0, 0.1))) << 16)
            bias = _bits_to_f32(_bf16_round_f32(float(rng.normal(0.0, 0.5))) << 16)

            # Reference: QmmVecWordSubgroupBF16Q8G64 nested FMA expression.
            ref_sum = np.float32(0.0)
            for xv in xs:
                ref_sum = np.float32(ref_sum + np.float32(xv))
            ref_dot = fmaf(
                xs[7], _q8_byte_ref(hi, 24),
                fmaf(
                    xs[6], _q8_byte_ref(hi, 16),
                    fmaf(
                        xs[5], _q8_byte_ref(hi, 8),
                        fmaf(
                            xs[4], _q8_byte_ref(hi, 0),
                            fmaf(
                                xs[3], _q8_byte_ref(lo, 24),
                                fmaf(
                                    xs[2], _q8_byte_ref(lo, 16),
                                    fmaf(
                                        xs[1], _q8_byte_ref(lo, 8),
                                        float(np.float32(xs[0]) * np.float32(_q8_byte_ref(lo, 0))),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            ref_res = fmaf(scale, ref_dot, float(np.float32(ref_sum) * np.float32(bias)))

            # Candidate: pre-unpacked q8_unpack4 + split low-4 / high-4 FMA.
            w_lo = _q8_unpack4(lo)
            w_hi = _q8_unpack4(hi)
            cand_sum = np.float32(0.0)
            for xv in xs[:4]:
                cand_sum = np.float32(cand_sum + np.float32(xv))
            cand_dot = fmaf(
                xs[3], w_lo[3],
                fmaf(
                    xs[2], w_lo[2],
                    fmaf(
                        xs[1], w_lo[1],
                        float(np.float32(xs[0]) * np.float32(w_lo[0])),
                    ),
                ),
            )
            for xv in xs[4:]:
                cand_sum = np.float32(cand_sum + np.float32(xv))
            cand_dot = fmaf(
                xs[7], w_hi[3],
                fmaf(
                    xs[6], w_hi[2],
                    fmaf(
                        xs[5], w_hi[1],
                        fmaf(xs[4], w_hi[0], cand_dot),
                    ),
                ),
            )
            cand_res = fmaf(scale, cand_dot, float(np.float32(cand_sum) * np.float32(bias)))

            self.assertEqual(_f32_bits(cand_dot), _f32_bits(ref_dot), f"step {step} dot mismatch")
            self.assertEqual(_f32_bits(cand_res), _f32_bits(ref_res), f"step {step} res mismatch")
            self.assertEqual(_bf16_round_f32(cand_res), _bf16_round_f32(ref_res), f"step {step} bf16 mismatch")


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

    rng = np.random.default_rng(77)
    for K, N in [(64, 128), (512, 1024), (2304, 3072), (2304, 3075)]:
        wf = mx.array(rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)).astype(mx.bfloat16)
        w, sc, bi = mx.quantize(wf, group_size=64, bits=8, mode="affine")
        w_deq = mx.dequantize(w, sc, bi, group_size=64, bits=8, mode="affine").astype(mx.float32)
        mx.eval(w, sc, bi, w_deq)
        w_deq_f64 = np.asarray(w_deq).astype(np.float64)

        for M in range(2, 9):
            # 1) [1, M, K] short-pass verify layout
            x = mx.array(rng.normal(0.0, 0.5, size=(1, M, K)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x)
            ref_rows = []
            for r in range(M):
                xr = mx.contiguous(x[:, r : r + 1, :])
                yr = mx.quantized_matmul(xr, w, sc, bi, transpose=True, group_size=64, bits=8)
                mx.eval(yr)
                ref_rows.append(yr)
            ref_t1 = mx.concatenate(ref_rows, axis=1)
            mx.eval(ref_t1)

            os.environ.pop("MLX_OMARCHY_QMV_Q8_BATCH", None)
            out_batch = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(out_batch)
            diff_t1 = float(np.asarray(mx.max(mx.abs(out_batch.astype(mx.float32) - ref_t1.astype(mx.float32)))).item())
            ref_f64 = np.asarray(x.astype(mx.float32))[0].astype(np.float64) @ w_deq_f64.T
            diff_f64 = float(np.max(np.abs(np.asarray(out_batch.astype(mx.float32))[0] - ref_f64)))
            assert diff_t1 == 0.0, f"[1,{M},{K}]x{N}: diff_t1={diff_t1}"
            assert diff_f64 <= 5e-2, f"[1,{M},{K}]x{N}: diff_f64={diff_f64}"

            # 2) [M, 1, K] batched decode layout
            xb = mx.contiguous(mx.swapaxes(x, 0, 1))
            mx.eval(xb)
            os.environ["MLX_OMARCHY_QMV_Q8_BATCH"] = "0"
            ref_b = mx.quantized_matmul(xb, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(ref_b)
            os.environ.pop("MLX_OMARCHY_QMV_Q8_BATCH", None)
            out_b = mx.quantized_matmul(xb, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(out_b)
            diff_b = float(np.asarray(mx.max(mx.abs(out_b.astype(mx.float32) - ref_b.astype(mx.float32)))).item())
            assert diff_b == 0.0, f"[{M},1,{K}]x{N}: diff_b={diff_b}"

            # 3) Strided [1, M, K] view (stride = K + 64, 16-byte aligned)
            x_pad = mx.array(rng.normal(0.0, 0.5, size=(1, M, K + 64)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(x_pad)
            x_strided = x_pad[:, :, :K]
            x_dense = mx.contiguous(x_strided)
            mx.eval(x_dense)
            out_strided = mx.quantized_matmul(x_strided, w, sc, bi, transpose=True, group_size=64, bits=8)
            out_dense = mx.quantized_matmul(x_dense, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(out_strided, out_dense)
            diff_s = float(np.asarray(mx.max(mx.abs(out_strided.astype(mx.float32) - out_dense.astype(mx.float32)))).item())
            assert diff_s == 0.0, f"strided [1,{M},{K}]x{N}: diff={diff_s}"

    print("PASS QmmVecQ8G64Batch{2..8}BF16 runtime parity", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args, _ = ap.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(QmmVecQ8BatchContractTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
