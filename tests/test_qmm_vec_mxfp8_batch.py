#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked low-register MXFP8 (8-bit e4m3, group-32 e8m0 scale)
bf16 GEMV for 1 <= M <= 8 (QmmVecMxfp8Batch{1..8}BF16,
shaders/qmm_vec_mxfp8_batch.comp).
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SHADER_PATH = (
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_mxfp8_batch.comp"
)
CMAKE_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
WIRING_SCRIPT = REPO_ROOT / "scripts/check_compute_kernel_wiring.py"

BATCH_ROWS = (1, 2, 3, 4, 5, 6, 7, 8)

_LIBM = ctypes.CDLL("libm.so.6" if sys.platform.startswith("linux") else None)
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    return _LIBM.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))


def bf16_round_to_f32(v: float) -> float:
    bits = f32_bits(v)
    if math.isnan(v):
        h = ((bits >> 16) | 0x40) & 0xFFFF
    else:
        h = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]


def bf16_store_u16(v: float) -> int:
    bits = f32_bits(v)
    if math.isnan(v):
        return ((bits >> 16) | 0x40) & 0xFFFF
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def fp16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def fp8_decode(byte_val: int) -> float:
    """Exact model of qmm_vec.comp / dequant.comp fp8_decode(uint bits)."""
    mag = f32(f32(fp16_bits_to_f32((byte_val & 127) << 7)) * f32(256.0))
    return f32(-mag) if (byte_val & 128) != 0 else mag


def e8m0_decode(byte_val: int) -> float:
    """Exact model of qmm_vec.comp / dequant.comp e8m0_decode(uint bits)."""
    bits = 0x400000 if byte_val == 0 else ((byte_val & 0xFF) << 23)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def mxfp8_halfstep_lane(
    xs_f32: list[list[float]],
    w_u32: list[int],
    scale_bytes: list[int],
    lane: int,
) -> list[float]:
    """Exact model of qmm_vec_mxfp8_batch.comp half-step pre-unpacked loop."""
    rows = len(xs_f32)
    lut = [fp8_decode(i) for i in range(256)]
    steps_per_row = len(w_u32) // 4
    accs = [f32(0.0) for _ in range(rows)]
    s = lane
    while s < steps_per_row:
        w0, w1, w2, w3 = w_u32[s * 4 : s * 4 + 4]
        sc = e8m0_decode(scale_bytes[s >> 1])
        base = s * 16
        # Half-step A: decode & pre-scale w0, w1 (8 FP8 bytes)
        wa = [
            f32(lut[w0 & 0xFF] * sc),
            f32(lut[(w0 >> 8) & 0xFF] * sc),
            f32(lut[(w0 >> 16) & 0xFF] * sc),
            f32(lut[(w0 >> 24) & 0xFF] * sc),
            f32(lut[w1 & 0xFF] * sc),
            f32(lut[(w1 >> 8) & 0xFF] * sc),
            f32(lut[(w1 >> 16) & 0xFF] * sc),
            f32(lut[(w1 >> 24) & 0xFF] * sc),
        ]
        for r in range(rows):
            x = xs_f32[r][base : base + 8]
            accs[r] = f32_fma(
                x[7],
                wa[7],
                f32_fma(
                    x[6],
                    wa[6],
                    f32_fma(
                        x[5],
                        wa[5],
                        f32_fma(
                            x[4],
                            wa[4],
                            f32_fma(
                                x[3],
                                wa[3],
                                f32_fma(
                                    x[2],
                                    wa[2],
                                    f32_fma(
                                        x[1],
                                        wa[1],
                                        f32_fma(x[0], wa[0], accs[r]),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        # Half-step B: decode & pre-scale w2, w3 (8 FP8 bytes)
        wb = [
            f32(lut[w2 & 0xFF] * sc),
            f32(lut[(w2 >> 8) & 0xFF] * sc),
            f32(lut[(w2 >> 16) & 0xFF] * sc),
            f32(lut[(w2 >> 24) & 0xFF] * sc),
            f32(lut[w3 & 0xFF] * sc),
            f32(lut[(w3 >> 8) & 0xFF] * sc),
            f32(lut[(w3 >> 16) & 0xFF] * sc),
            f32(lut[(w3 >> 24) & 0xFF] * sc),
        ]
        for r in range(rows):
            x = xs_f32[r][base + 8 : base + 16]
            accs[r] = f32_fma(
                x[7],
                wb[7],
                f32_fma(
                    x[6],
                    wb[6],
                    f32_fma(
                        x[5],
                        wb[5],
                        f32_fma(
                            x[4],
                            wb[4],
                            f32_fma(
                                x[3],
                                wb[3],
                                f32_fma(
                                    x[2],
                                    wb[2],
                                    f32_fma(
                                        x[1],
                                        wb[1],
                                        f32_fma(x[0], wb[0], accs[r]),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
        s += 32
    return accs


class QmmVecMxfp8BatchContractTests(unittest.TestCase):
    def test_shader_structure_and_exact_rows(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256) in;", src)
        self.assertIn("shared float s_fp8[256];", src)
        self.assertIn("#ifndef BATCH_ROWS", src)
        self.assertIn("params.in_strides[0]", src)
        self.assertIn("subgroupAdd", src)
        self.assertNotIn("if (b <", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for b in BATCH_ROWS:
            shader_target = f"qmm_vec_mxfp8_batch{b}_bf16"
            enum_name = f"QmmVecMxfp8Batch{b}BF16"
            self.assertIn(shader_target, cmake)
            self.assertIn(f"-DBATCH_ROWS={b}", cmake)
            self.assertIn(enum_name, compute_h)
            self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_QMV_MXFP8_BATCH", primitives_cpp)
        self.assertIn("select_qmv_mxfp8_batch_kernel", primitives_cpp)
        self.assertIn("mxfp8_batch_device_ready", primitives_cpp)

    def test_shader_compiles_all_batch_rows_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="mxfp8_spv_") as td:
            for b in BATCH_ROWS:
                if glslc:
                    out_spv = Path(td) / f"b{b}_glslc.spv"
                    cmd = [
                        glslc,
                        "--target-env=vulkan1.3",
                        "-O",
                        f"-DBATCH_ROWS={b}",
                        str(SHADER_PATH),
                        "-o",
                        str(out_spv),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    self.assertEqual(
                        res.returncode, 0, f"glslc failed for B={b}: {res.stderr}"
                    )
                    if spirv_val:
                        vres = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(out_spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            vres.returncode,
                            0,
                            f"spirv-val (glslc) failed for B={b}: {vres.stderr}",
                        )
                if glslang:
                    out_spv = Path(td) / f"b{b}_glslang.spv"
                    cmd = [
                        glslang,
                        "-V",
                        "--target-env",
                        "vulkan1.3",
                        f"-DBATCH_ROWS={b}",
                        str(SHADER_PATH),
                        "-o",
                        str(out_spv),
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    self.assertEqual(
                        res.returncode,
                        0,
                        f"glslangValidator failed for B={b}: {res.stderr}",
                    )
                    if spirv_val:
                        vres = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(out_spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            vres.returncode,
                            0,
                            f"spirv-val (glslang) failed for B={b}: {vres.stderr}",
                        )

    def test_halfstep_mxfp8_is_bit_exact_between_m1_and_batch(self) -> None:
        """Proves 0-ULP bit identity between BATCH_ROWS=1 and BATCH_ROWS=2..8."""
        rng = random.Random(20261210)
        for k in (32, 64, 512, 1024):
            w_u32 = [
                sum(((rng.randint(0, 126) | (rng.randint(0, 1) << 7)) << (8 * j)) for j in range(4))
                for _ in range(k // 4)
            ]
            scale_bytes = [rng.randint(120, 134) for _ in range(k // 32)]
            xs = [
                [bf16_round_to_f32(rng.gauss(0.0, 1.5)) for _ in range(k)]
                for _ in range(8)
            ]
            for lane in (0, 1, 15, 31):
                ref = [
                    mxfp8_halfstep_lane([xs[r]], w_u32, scale_bytes, lane)[0]
                    for r in range(8)
                ]
                got = mxfp8_halfstep_lane(xs, w_u32, scale_bytes, lane)
                for r in range(8):
                    self.assertEqual(f32_bits(got[r]), f32_bits(ref[r]))
                    self.assertEqual(bf16_store_u16(got[r]), bf16_store_u16(ref[r]))
        # Large finite bf16 activation (1e36) with tiny e8m0 scale (2^-30):
        # pre-scaling fp8 weights prevents unscaled dot-product overflow to inf.
        w_max = [0x7E7E7E7E] * 8  # fp8 e4m3 max finite (448.0) x 32 elements
        sc_tiny = [97]  # 2^(97-127) = 2^-30
        xs_big = [[bf16_round_to_f32(1e36)] * 32 for _ in range(4)]
        got_big = mxfp8_halfstep_lane(xs_big, w_max, sc_tiny, 0)
        for v in got_big:
            self.assertTrue(math.isfinite(v), f"expected finite value, got {v}")
            self.assertGreater(v, 0.0)

    def test_wiring_gate_script(self) -> None:
        res = subprocess.run(
            [sys.executable, str(WIRING_SCRIPT)],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
        )
        self.assertEqual(
            res.returncode, 0, f"wiring gate failed:\n{res.stdout}\n{res.stderr}"
        )


def run_runtime_parity(require_runtime: bool) -> int:
    try:
        import mlx.core as mx
    except ImportError as exc:
        if require_runtime:
            print(f"FAIL: mlx.core unavailable ({exc})", file=sys.stderr)
            return 2
        print(f"SKIP: mlx.core unavailable ({exc})")
        return 0

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        prov_mod = importlib.import_module("mlx_provenance")
        prov = prov_mod.installed_provenance()
        libs = " ".join(
            f"{Path(k).name}=sha256:{v[:16]}"
            for k, v in prov.get("loaded_sha256", {}).items()
        )
        print(
            f"provenance: mlx-omarchy {prov.get('dist_version')} "
            f"mx={prov.get('mx_version')} verified={prov.get('verified')} {libs}"
        )
    except ImportError:
        pass

    mx.random.seed(20261210)
    for n, k in ((64, 32), (131, 512), (2304, 3072), (3075, 512)):
        w = mx.random.normal((n, k), dtype=mx.float32) * 0.25
        q_parts = mx.quantize(w.astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
        wq, sc = q_parts[0], q_parts[1]
        mx.eval(wq, sc)
        for b in BATCH_ROWS:
            x = mx.random.normal((1, b, k), dtype=mx.float32).astype(mx.bfloat16)
            mx.eval(x)

            # M==1 single-row reference under our MXFP8 kernel
            os.environ["MLX_OMARCHY_QMV_MXFP8_BATCH"] = "1"
            refs = []
            for i in range(b):
                row = mx.contiguous(x[:, i : i + 1, :])
                mx.eval(row)
                refs.append(
                    mx.quantized_matmul(
                        row, wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
                    )
                )
            ref_1bk = mx.concatenate(refs, axis=1)
            out_1bk = mx.quantized_matmul(
                x, wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            out_2d = mx.quantized_matmul(
                x.reshape(b, k), wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            xb = mx.contiguous(mx.swapaxes(x, 0, 1))
            out_b1k = mx.quantized_matmul(
                xb, wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            mx.eval(ref_1bk, out_1bk, out_2d, out_b1k)

            if not bool(mx.array_equal(out_1bk, ref_1bk).item()):
                print(f"FAIL [1,{b},{k}] N={n}: not 0-ULP vs M==1", file=sys.stderr)
                return 1
            if not bool(mx.array_equal(out_2d, ref_1bk.reshape(b, n)).item()):
                print(f"FAIL [{b},{k}] N={n}: not 0-ULP", file=sys.stderr)
                return 1
            if not bool(mx.array_equal(out_b1k, mx.swapaxes(ref_1bk, 0, 1)).item()):
                print(f"FAIL [{b},1,{k}] N={n}: not 0-ULP", file=sys.stderr)
                return 1

            # Strided x view (repack bypass)
            x_pad = mx.random.normal((1, b, k + 64), dtype=mx.float32).astype(mx.bfloat16)
            mx.eval(x_pad)
            x_strided = x_pad[:, :, :k]
            x_dense = mx.contiguous(x_strided)
            mx.eval(x_dense)
            out_s = mx.quantized_matmul(
                x_strided, wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            out_d = mx.quantized_matmul(
                x_dense, wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            mx.eval(out_s, out_d)
            if not bool(mx.array_equal(out_s, out_d).item()):
                print(f"FAIL strided [1,{b},{k}] N={n}: not 0-ULP vs dense", file=sys.stderr)
                return 1

            # Numerical parity vs kill-switch fallback (QmmVecSubgroupFpBF16 / QmmTileFpBF16)
            os.environ["MLX_OMARCHY_QMV_MXFP8_BATCH"] = "0"
            out_off = mx.quantized_matmul(
                x, wq, sc, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
            mx.eval(out_off)
            os.environ.pop("MLX_OMARCHY_QMV_MXFP8_BATCH", None)
            err = mx.max(
                mx.abs(out_1bk.astype(mx.float32) - out_off.astype(mx.float32))
            ).item()
            if not (isinstance(err, (int, float)) and err <= 0.125):
                print(
                    f"FAIL kill-switch [1,{b},{k}] N={n}: max_abs={err}",
                    file=sys.stderr,
                )
                return 1

    # 3D batched weights [3, 64, 256]: evaluate y3_on BEFORE toggling kill switch!
    w3 = mx.random.normal((3, 64, 256), dtype=mx.float32) * 0.25
    q3_parts = mx.quantize(w3.astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8")
    wq3, sc3 = q3_parts[0], q3_parts[1]
    x3 = mx.random.normal((3, 4, 256), dtype=mx.float32).astype(mx.bfloat16)
    mx.eval(wq3, sc3, x3)
    os.environ["MLX_OMARCHY_QMV_MXFP8_BATCH"] = "1"
    y3_on = mx.quantized_matmul(
        x3, wq3, sc3, transpose=True, group_size=32, bits=8, mode="mxfp8"
    )
    mx.eval(y3_on)
    # Verify 0-ULP bit-identity of 3D batched M=4 vs per-row M=1 on the new route
    y3_m1_parts = []
    for i in range(4):
        row3 = mx.contiguous(x3[:, i : i + 1, :])
        mx.eval(row3)
        y3_m1_parts.append(
            mx.quantized_matmul(
                row3, wq3, sc3, transpose=True, group_size=32, bits=8, mode="mxfp8"
            )
        )
    y3_m1 = mx.concatenate(y3_m1_parts, axis=1)
    mx.eval(y3_m1)
    if not bool(mx.array_equal(y3_on, y3_m1).item()):
        print("FAIL 3D batched weights: M=4 not 0-ULP vs M=1", file=sys.stderr)
        return 1
    os.environ["MLX_OMARCHY_QMV_MXFP8_BATCH"] = "0"
    y3_off = mx.quantized_matmul(
        x3, wq3, sc3, transpose=True, group_size=32, bits=8, mode="mxfp8"
    )
    mx.eval(y3_off)
    os.environ.pop("MLX_OMARCHY_QMV_MXFP8_BATCH", None)
    err3 = mx.max(
        mx.abs(y3_on.astype(mx.float32) - y3_off.astype(mx.float32))
    ).item()
    if not (isinstance(err3, (int, float)) and err3 <= 0.125):
        print(f"FAIL 3D batched weights: max_abs={err3}", file=sys.stderr)
        return 1

    # Large finite bf16 activation with small e8m0 scale: pre-scaled weights
    # must remain finite (no unscaled dot-product overflow to inf/nan).
    w_tiny = mx.full((64, 64), 1e-6, dtype=mx.bfloat16)
    qt_parts = mx.quantize(w_tiny, group_size=32, bits=8, mode="mxfp8")
    wqt, sct = qt_parts[0], qt_parts[1]
    x_big = mx.full((1, 4, 64), 1e36, dtype=mx.bfloat16)
    mx.eval(wqt, sct, x_big)
    os.environ["MLX_OMARCHY_QMV_MXFP8_BATCH"] = "1"
    y_big_on = mx.quantized_matmul(
        x_big, wqt, sct, transpose=True, group_size=32, bits=8, mode="mxfp8"
    )
    mx.eval(y_big_on)
    os.environ["MLX_OMARCHY_QMV_MXFP8_BATCH"] = "0"
    y_big_off = mx.quantized_matmul(
        x_big, wqt, sct, transpose=True, group_size=32, bits=8, mode="mxfp8"
    )
    mx.eval(y_big_off)
    os.environ.pop("MLX_OMARCHY_QMV_MXFP8_BATCH", None)
    if not bool(mx.all(mx.isfinite(y_big_on)).item()):
        print("FAIL large finite bf16 x overflowed to non-finite!", file=sys.stderr)
        return 1
    if not bool(mx.array_equal(y_big_on, y_big_off).item()):
        print("FAIL large finite bf16 x mismatch vs fallback", file=sys.stderr)
        return 1

    print("PASS QmmVecMxfp8Batch{1..8}BF16 runtime parity")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecMxfp8BatchContractTests
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
