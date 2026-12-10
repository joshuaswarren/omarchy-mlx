#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked affine Q8 group-32 and group-128 bf16 GEMV for 2 <= M <= 8
(QmmVecQ8G{32,128}Batch{2..8}BF16, shaders/qmm_vec_q8_batch.comp -DQGROUP={32,128}).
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
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_q8_batch.comp"
)
CMAKE_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
WIRING_SCRIPT = REPO_ROOT / "scripts/check_compute_kernel_wiring.py"

GROUPS = (32, 128)
BATCH_ROWS = (2, 3, 4, 5, 6, 7, 8)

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


def q8_byte_low(p: int, shift: int) -> float:
    unit_bits = (150 - shift) << 23
    unit = struct.unpack("<f", struct.pack("<I", unit_bits))[0]
    val_bits = ((p & (0xFF << shift)) + unit_bits) & 0xFFFFFFFF
    val = struct.unpack("<f", struct.pack("<I", val_bits))[0]
    return f32(val - unit)


def q8_single_row_lane(
    x_f32: list[float],
    w_u32: list[int],
    scales_f32: list[float],
    biases_f32: list[float],
    group_size: int,
    lane: int,
) -> float:
    """Exact model of qmm_vec.comp Q8_X8 / Q8_BYTE loop for QGROUP=32/128."""
    steps_per_row = len(w_u32) // 2
    g_shift = 2 if group_size == 32 else 4
    acc = f32(0.0)
    w = lane
    while w < steps_per_row:
        lo = w_u32[2 * w]
        hi = w_u32[2 * w + 1]
        g = w >> g_shift
        scale = scales_f32[g]
        bias = biases_f32[g]
        xs = x_f32[w * 8 : w * 8 + 8]
        input_sum = f32(0.0)
        for xv in xs:
            input_sum = f32(input_sum + xv)
        b0 = q8_byte_low(lo, 0)
        b1 = q8_byte_low(lo, 8)
        b2 = q8_byte_low(lo >> 16, 0)
        b3 = q8_byte_low(lo >> 16, 8)
        b4 = q8_byte_low(hi, 0)
        b5 = q8_byte_low(hi, 8)
        b6 = q8_byte_low(hi >> 16, 0)
        b7 = q8_byte_low(hi >> 16, 8)
        dot = f32_fma(
            xs[7],
            b7,
            f32_fma(
                xs[6],
                b6,
                f32_fma(
                    xs[5],
                    b5,
                    f32_fma(
                        xs[4],
                        b4,
                        f32_fma(
                            xs[3],
                            b3,
                            f32_fma(
                                xs[2],
                                b2,
                                f32_fma(xs[1], b1, f32(xs[0] * b0)),
                            ),
                        ),
                    ),
                ),
            ),
        )
        bt = f32(input_sum * bias)
        acc = f32(acc + f32_fma(scale, dot, bt))
        w += 32
    return acc


def q8_batch_preunpack_lane(
    xs_f32: list[list[float]],
    w_u32: list[int],
    scales_f32: list[float],
    biases_f32: list[float],
    group_size: int,
    lane: int,
) -> list[float]:
    """Exact model of qmm_vec_q8_batch.comp for QGROUP=32/128."""
    rows = len(xs_f32)
    steps_per_row = len(w_u32) // 2
    g_shift = 2 if group_size == 32 else 4
    accs = [f32(0.0) for _ in range(rows)]
    w = lane
    while w < steps_per_row:
        lo = w_u32[2 * w]
        hi = w_u32[2 * w + 1]
        g = w >> g_shift
        scale = scales_f32[g]
        bias = biases_f32[g]
        w_lo = [
            q8_byte_low(lo, 0),
            q8_byte_low(lo, 8),
            q8_byte_low(lo >> 16, 0),
            q8_byte_low(lo >> 16, 8),
        ]
        w_hi = [
            q8_byte_low(hi, 0),
            q8_byte_low(hi, 8),
            q8_byte_low(hi >> 16, 0),
            q8_byte_low(hi >> 16, 8),
        ]
        for r in range(rows):
            xs = xs_f32[r][w * 8 : w * 8 + 8]
            input_sum = f32(0.0)
            for xv in xs[:4]:
                input_sum = f32(input_sum + xv)
            dot = f32_fma(
                xs[3],
                w_lo[3],
                f32_fma(xs[2], w_lo[2], f32_fma(xs[1], w_lo[1], f32(xs[0] * w_lo[0]))),
            )
            for xv in xs[4:]:
                input_sum = f32(input_sum + xv)
            dot = f32_fma(
                xs[7],
                w_hi[3],
                f32_fma(xs[6], w_hi[2], f32_fma(xs[5], w_hi[1], f32_fma(xs[4], w_hi[0], dot))),
            )
            bt = f32(input_sum * bias)
            accs[r] = f32(accs[r] + f32_fma(scale, dot, bt))
        w += 32
    return accs


class QmmVecQ8GroupBatchContractTests(unittest.TestCase):
    def test_shader_parameterizes_qgroup_and_exact_rows(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("#ifndef QGROUP", src)
        self.assertIn("#define QGROUP 64", src)
        self.assertIn("QGROUP == 32", src)
        self.assertIn("QGROUP == 128", src)
        self.assertIn("params.in_strides[0]", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for g in GROUPS:
            for b in BATCH_ROWS:
                shader_target = f"qmm_vec_q8_g{g}_batch{b}_bf16"
                enum_name = f"QmmVecQ8G{g}Batch{b}BF16"
                self.assertIn(shader_target, cmake)
                self.assertIn(f"-DQGROUP={g} -DBATCH_ROWS={b}", cmake)
                self.assertIn(enum_name, compute_h)
                self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)

    def test_shader_compiles_all_variants_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        with tempfile.TemporaryDirectory(prefix="q8grp_spv_") as td:
            for g in GROUPS:
                for b in BATCH_ROWS:
                    if glslc:
                        out_spv = Path(td) / f"g{g}_b{b}_glslc.spv"
                        cmd = [
                            glslc,
                            "--target-env=vulkan1.3",
                            "-O",
                            f"-DQGROUP={g}",
                            f"-DBATCH_ROWS={b}",
                            str(SHADER_PATH),
                            "-o",
                            str(out_spv),
                        ]
                        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                        self.assertEqual(
                            res.returncode, 0, f"glslc failed for G={g} B={b}: {res.stderr}"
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
                                f"spirv-val (glslc) failed for G={g} B={b}: {vres.stderr}",
                            )
                    if glslang:
                        out_spv = Path(td) / f"g{g}_b{b}_glslang.spv"
                        cmd = [
                            glslang,
                            "-V",
                            "--target-env",
                            "vulkan1.3",
                            f"-DQGROUP={g}",
                            f"-DBATCH_ROWS={b}",
                            str(SHADER_PATH),
                            "-o",
                            str(out_spv),
                        ]
                        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                        self.assertEqual(
                            res.returncode,
                            0,
                            f"glslangValidator failed for G={g} B={b}: {res.stderr}",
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
                                f"spirv-val (glslang) failed for G={g} B={b}: {vres.stderr}",
                            )

    def test_preunpack_q8_group_is_bit_exact_with_single_row(self) -> None:
        """Proves 0-ULP bit identity between qmm_vec.comp Q8G32/Q8G128 and batch."""
        rng = random.Random(20261210)
        for g in GROUPS:
            for k in (128, 256, 512, 1024):
                w_u32 = [rng.getrandbits(32) for _ in range(k // 4)]
                scales = [
                    bf16_round_to_f32(rng.uniform(-0.2, 0.2)) for _ in range(k // g)
                ]
                biases = [
                    bf16_round_to_f32(rng.uniform(-0.2, 0.2)) for _ in range(k // g)
                ]
                xs = [
                    [bf16_round_to_f32(rng.gauss(0.0, 1.5)) for _ in range(k)]
                    for _ in range(8)
                ]
                xs[0][0] = f32(-0.0)
                for lane in (0, 1, 15, 31):
                    ref = [
                        q8_single_row_lane(xs[r], w_u32, scales, biases, g, lane)
                        for r in range(8)
                    ]
                    got = q8_batch_preunpack_lane(xs, w_u32, scales, biases, g, lane)
                    for r in range(8):
                        self.assertEqual(f32_bits(got[r]), f32_bits(ref[r]))
                        self.assertEqual(bf16_store_u16(got[r]), bf16_store_u16(ref[r]))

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
    for g in GROUPS:
        for n, k in ((64, 128), (131, 512), (2304, 3072)):
            w = mx.random.normal((n, k), dtype=mx.float32) * 0.05
            q_parts = mx.quantize(w.astype(mx.bfloat16), group_size=g, bits=8)
            wq, sc, bi = q_parts[0], q_parts[1], q_parts[2]
            mx.eval(wq, sc, bi)

            for b in BATCH_ROWS:
                x = mx.random.normal((1, b, k), dtype=mx.float32).astype(mx.bfloat16)
                mx.eval(x)

                # M == 1 reference
                refs = []
                for i in range(b):
                    row = mx.contiguous(x[:, i : i + 1, :])
                    mx.eval(row)
                    refs.append(
                        mx.quantized_matmul(
                            row, wq, sc, bi, transpose=True, group_size=g, bits=8
                        )
                    )
                ref_1bk = mx.concatenate(refs, axis=1)
                mx.eval(ref_1bk)

                os.environ["MLX_OMARCHY_QMV_Q8_BATCH"] = "1"
                out_1bk = mx.quantized_matmul(
                    x, wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                out_2d = mx.quantized_matmul(
                    x.reshape(b, k), wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                xb = mx.contiguous(mx.swapaxes(x, 0, 1))
                out_b1k = mx.quantized_matmul(
                    xb, wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                mx.eval(out_1bk, out_2d, out_b1k)

                if not bool(mx.array_equal(out_1bk, ref_1bk).item()):
                    print(f"FAIL G={g} [1,{b},{k}] N={n}: not 0-ULP vs M==1", file=sys.stderr)
                    return 1
                if not bool(mx.array_equal(out_2d, ref_1bk.reshape(b, n)).item()):
                    print(f"FAIL G={g} [{b},{k}] N={n}: not 0-ULP", file=sys.stderr)
                    return 1
                if not bool(mx.array_equal(out_b1k, mx.swapaxes(ref_1bk, 0, 1)).item()):
                    print(f"FAIL G={g} [{b},1,{k}] N={n}: not 0-ULP", file=sys.stderr)
                    return 1

                # Strided x view (repack bypass)
                x_pad = mx.random.normal((1, b, k + 64), dtype=mx.float32).astype(
                    mx.bfloat16
                )
                mx.eval(x_pad)
                x_strided = x_pad[:, :, :k]
                x_dense = mx.contiguous(x_strided)
                mx.eval(x_dense)
                out_s = mx.quantized_matmul(
                    x_strided, wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                out_d = mx.quantized_matmul(
                    x_dense, wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                mx.eval(out_s, out_d)
                if not bool(mx.array_equal(out_s, out_d).item()):
                    print(f"FAIL G={g} strided [1,{b},{k}] N={n}: not 0-ULP vs dense", file=sys.stderr)
                    return 1

                # Kill switch parity
                os.environ["MLX_OMARCHY_QMV_Q8_BATCH"] = "0"
                out_off = mx.quantized_matmul(
                    x, wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                out_b_off = mx.quantized_matmul(
                    xb, wq, sc, bi, transpose=True, group_size=g, bits=8
                )
                mx.eval(out_off, out_b_off)
                os.environ.pop("MLX_OMARCHY_QMV_Q8_BATCH", None)
                if not bool(mx.array_equal(out_b1k, out_b_off).item()):
                    print(f"FAIL G={g} kill-switch [{b},1,{k}] N={n}: not 0-ULP", file=sys.stderr)
                    return 1
                err = mx.max(
                    mx.abs(out_1bk.astype(mx.float32) - out_off.astype(mx.float32))
                ).item()
                if not (isinstance(err, (int, float)) and err <= 0.125):
                    print(
                        f"FAIL G={g} kill-switch [1,{b},{k}] N={n}: max_abs={err}",
                        file=sys.stderr,
                    )
                    return 1

    print("PASS QmmVecQ8G{32,128}Batch{2..8}BF16 runtime parity")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ8GroupBatchContractTests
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
