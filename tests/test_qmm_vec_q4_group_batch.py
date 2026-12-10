#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked affine Q4 group-32 and group-128 bf16 GEMV for 2 <= M <= 8
(QmmVecQ4G{32,128}Batch{2..8}BF16, shaders/qmm_vec_q4_group_batch.comp).
"""

from __future__ import annotations

import argparse
import ctypes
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
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_q4_group_batch.comp"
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


def q4_nib(p: int, shift: int) -> float:
    unit_bits = (150 - shift) << 23
    unit = struct.unpack("<f", struct.pack("<I", unit_bits))[0]
    val_bits = ((p & (0xF << shift)) + unit_bits) & 0xFFFFFFFF
    val = struct.unpack("<f", struct.pack("<I", val_bits))[0]
    return f32(val - unit)


def q4_single_row_lane(
    x_f32: list[float],
    w_u32: list[int],
    scales_f32: list[float],
    biases_f32: list[float],
    group_size: int,
    lane: int,
) -> float:
    """Exact model of qmm_vec.comp Q4_ROWS 2-word fast loop for QGROUP=32/128."""
    words_per_row = len(w_u32)
    acc = f32(0.0)
    w = lane * 2
    while w < words_per_row:
        wa = w_u32[w]
        wb = w_u32[w + 1]
        group = w // (group_size // 8)
        scale = scales_f32[group]
        bias = biases_f32[group]
        dot = f32(0.0)
        input_sum = f32(0.0)
        base = w * 8
        for quad_idx, p in (
            (0, wa),
            (1, wa >> 16),
            (2, wb),
            (3, wb >> 16),
        ):
            x0, x1, x2, x3 = x_f32[base + quad_idx * 4 : base + quad_idx * 4 + 4]
            qsum = f32(f32(f32(x0 + x1) + x2) + x3)
            input_sum = f32(input_sum + qsum)
            qdot = f32_fma(
                x3,
                q4_nib(p, 12),
                f32_fma(
                    x2,
                    q4_nib(p, 8),
                    f32_fma(x1, q4_nib(p, 4), f32(x0 * q4_nib(p, 0))),
                ),
            )
            dot = f32(dot + qdot)
        bias_term = f32(input_sum * bias)
        acc = f32(acc + f32_fma(scale, dot, bias_term))
        w += 64
    return acc


def q4_batch_split_half_lane(
    xs_f32: list[list[float]],
    w_u32: list[int],
    scales_f32: list[float],
    biases_f32: list[float],
    group_size: int,
    lane: int,
) -> list[float]:
    """Exact model of qmm_vec_q4_group_batch.comp split-word pre-unpacked loop."""
    rows = len(xs_f32)
    words_per_row = len(w_u32)
    accs = [f32(0.0) for _ in range(rows)]
    w = lane * 2
    while w < words_per_row:
        wa = w_u32[w]
        wb = w_u32[w + 1]
        group = w // (group_size // 8)
        scale = scales_f32[group]
        bias = biases_f32[group]
        # Pre-unpack Word A once for all rows
        a_lo = [q4_nib(wa, 0), q4_nib(wa, 4), q4_nib(wa, 8), q4_nib(wa, 12)]
        wa_hi = wa >> 16
        a_hi = [q4_nib(wa_hi, 0), q4_nib(wa_hi, 4), q4_nib(wa_hi, 8), q4_nib(wa_hi, 12)]
        dots = [f32(0.0) for _ in range(rows)]
        sums = [f32(0.0) for _ in range(rows)]
        base = w * 8
        for r in range(rows):
            x = xs_f32[r]
            x0, x1, x2, x3 = x[base : base + 4]
            sums[r] = f32(sums[r] + f32(f32(f32(x0 + x1) + x2) + x3))
            dots[r] = f32(
                dots[r]
                + f32_fma(
                    x3,
                    a_lo[3],
                    f32_fma(x2, a_lo[2], f32_fma(x1, a_lo[1], f32(x0 * a_lo[0]))),
                )
            )
            x4, x5, x6, x7 = x[base + 4 : base + 8]
            sums[r] = f32(sums[r] + f32(f32(f32(x4 + x5) + x6) + x7))
            dots[r] = f32(
                dots[r]
                + f32_fma(
                    x7,
                    a_hi[3],
                    f32_fma(x6, a_hi[2], f32_fma(x5, a_hi[1], f32(x4 * a_hi[0]))),
                )
            )
        # Pre-unpack Word B once for all rows
        b_lo = [q4_nib(wb, 0), q4_nib(wb, 4), q4_nib(wb, 8), q4_nib(wb, 12)]
        wb_hi = wb >> 16
        b_hi = [q4_nib(wb_hi, 0), q4_nib(wb_hi, 4), q4_nib(wb_hi, 8), q4_nib(wb_hi, 12)]
        for r in range(rows):
            x = xs_f32[r]
            x8, x9, x10, x11 = x[base + 8 : base + 12]
            sums[r] = f32(sums[r] + f32(f32(f32(x8 + x9) + x10) + x11))
            dots[r] = f32(
                dots[r]
                + f32_fma(
                    x11,
                    b_lo[3],
                    f32_fma(x10, b_lo[2], f32_fma(x9, b_lo[1], f32(x8 * b_lo[0]))),
                )
            )
            x12, x13, x14, x15 = x[base + 12 : base + 16]
            sums[r] = f32(sums[r] + f32(f32(f32(x12 + x13) + x14) + x15))
            dots[r] = f32(
                dots[r]
                + f32_fma(
                    x15,
                    b_hi[3],
                    f32_fma(x14, b_hi[2], f32_fma(x13, b_hi[1], f32(x12 * b_hi[0]))),
                )
            )
            bias_term = f32(sums[r] * bias)
            accs[r] = f32(accs[r] + f32_fma(scale, dots[r], bias_term))
        w += 64
    return accs


class QmmVecQ4GroupBatchContractTests(unittest.TestCase):
    def test_shader_structure_and_exact_rows(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256) in;", src)
        self.assertIn("#ifndef QGROUP", src)
        self.assertIn("#ifndef BATCH_ROWS", src)
        self.assertIn("params.in_strides[0]", src)
        self.assertIn("subgroupAdd", src)
        self.assertNotIn("if (b <", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for g in GROUPS:
            for b in BATCH_ROWS:
                shader_target = f"qmm_vec_q4_g{g}_batch{b}_bf16"
                enum_name = f"QmmVecQ4G{g}Batch{b}BF16"
                self.assertIn(shader_target, cmake)
                self.assertIn(f"-DQGROUP={g} -DBATCH_ROWS={b}", cmake)
                self.assertIn(enum_name, compute_h)
                self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_QMV_Q4_GROUP_BATCH", primitives_cpp)
        self.assertIn("select_qmv_q4_group_batch_kernel", primitives_cpp)
        self.assertIn("q4_group_batch_device_ready", primitives_cpp)

    def test_shader_compiles_all_variants_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="q4grp_spv_") as td:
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
                            res.returncode,
                            0,
                            f"glslc failed for G={g} B={b}: {res.stderr}",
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

    def test_split_word_q4_group_is_bit_exact_with_single_row(self) -> None:
        """Proves 0-ULP bit identity between qmm_vec.comp Q4G32/Q4G128 and batch."""
        rng = random.Random(20261209)
        for g in GROUPS:
            for k in (128, 256, 512, 1024):
                w_u32 = [rng.getrandbits(32) for _ in range(k // 8)]
                scales = [
                    bf16_round_to_f32(rng.uniform(-0.5, 0.5)) for _ in range(k // g)
                ]
                biases = [
                    bf16_round_to_f32(rng.uniform(-0.5, 0.5)) for _ in range(k // g)
                ]
                xs = [
                    [bf16_round_to_f32(rng.gauss(0.0, 1.5)) for _ in range(k)]
                    for _ in range(8)
                ]
                # Inject signed zero & extreme bf16 values
                xs[0][0] = f32(-0.0)
                xs[1][7] = bf16_round_to_f32(-1e-4)
                for lane in (0, 1, 15, 31):
                    ref = [
                        q4_single_row_lane(xs[r], w_u32, scales, biases, g, lane)
                        for r in range(8)
                    ]
                    got = q4_batch_split_half_lane(xs, w_u32, scales, biases, g, lane)
                    for r in range(8):
                        self.assertEqual(
                            f32_bits(got[r]),
                            f32_bits(ref[r]),
                            f"G={g} K={k} lane={lane} row={r} mismatch",
                        )
                        self.assertEqual(
                            bf16_store_u16(got[r]),
                            bf16_store_u16(ref[r]),
                        )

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
        import importlib

        prov_mod = importlib.import_module("mlx_provenance")
        prov = prov_mod.installed_provenance(REPO_ROOT)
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

    mx.random.seed(20261209)
    for g in GROUPS:
        for n, k in ((64, 128), (136, 512), (2304, 3072)):
            w = mx.random.normal((n, k), dtype=mx.float32) * 0.2
            wq, sc, bi = mx.quantize(w.astype(mx.bfloat16), group_size=g, bits=4)
            mx.eval(wq, sc, bi)

            # 1) [1, B, K], [B, K], [B, 1, K] for B = 2..8: 0-ULP vs M == 1
            for b in BATCH_ROWS:
                x = mx.random.normal((1, b, k), dtype=mx.float32).astype(mx.bfloat16)
                mx.eval(x)

                # Reference: single-row M == 1 per token
                refs = []
                for i in range(b):
                    row = mx.contiguous(x[:, i : i + 1, :])
                    mx.eval(row)
                    refs.append(
                        mx.quantized_matmul(
                            row, wq, sc, bi, transpose=True, group_size=g, bits=4
                        )
                    )
                ref_1bk = mx.concatenate(refs, axis=1)
                mx.eval(ref_1bk)

                os.environ["MLX_OMARCHY_QMV_Q4_GROUP_BATCH"] = "1"
                out_1bk = mx.quantized_matmul(
                    x, wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                out_2d = mx.quantized_matmul(
                    x.reshape(b, k), wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                xb = mx.contiguous(mx.swapaxes(x, 0, 1))
                out_b1k = mx.quantized_matmul(
                    xb, wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                mx.eval(out_1bk, out_2d, out_b1k)

                if not bool(mx.array_equal(out_1bk, ref_1bk).item()):
                    diff = mx.max(
                        mx.abs(
                            out_1bk.astype(mx.float32) - ref_1bk.astype(mx.float32)
                        )
                    ).item()
                    print(
                        f"FAIL G={g} [1,{b},{k}] N={n}: not 0-ULP vs M==1 (max_abs={diff})",
                        file=sys.stderr,
                    )
                    return 1
                if not bool(mx.array_equal(out_2d, ref_1bk.reshape(b, n)).item()):
                    print(f"FAIL G={g} [{b},{k}] N={n}: not 0-ULP", file=sys.stderr)
                    return 1
                if not bool(
                    mx.array_equal(out_b1k, mx.swapaxes(ref_1bk, 0, 1)).item()
                ):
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
                    x_strided, wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                out_d = mx.quantized_matmul(
                    x_dense, wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                mx.eval(out_s, out_d)
                if not bool(mx.array_equal(out_s, out_d).item()):
                    print(
                        f"FAIL G={g} strided [1,{b},{k}] N={n}: not 0-ULP vs dense",
                        file=sys.stderr,
                    )
                    return 1

                # Kill switch parity (MLX_OMARCHY_QMV_Q4_GROUP_BATCH=0)
                os.environ["MLX_OMARCHY_QMV_Q4_GROUP_BATCH"] = "0"
                out_off = mx.quantized_matmul(
                    x, wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                out_b_off = mx.quantized_matmul(
                    xb, wq, sc, bi, transpose=True, group_size=g, bits=4
                )
                mx.eval(out_off, out_b_off)
                os.environ.pop("MLX_OMARCHY_QMV_Q4_GROUP_BATCH", None)
                # [B, 1, K] off runs per-slice M==1 -> 0-ULP exact
                if not bool(mx.array_equal(out_b1k, out_b_off).item()):
                    print(
                        f"FAIL G={g} kill-switch [{b},1,{k}] N={n}: not 0-ULP",
                        file=sys.stderr,
                    )
                    return 1
                # [1, B, K] off runs tile/coopmat -> numerical parity
                err = mx.max(
                    mx.abs(out_1bk.astype(mx.float32) - out_off.astype(mx.float32))
                ).item()
                if not (isinstance(err, (int, float)) and err <= 0.125):
                    print(
                        f"FAIL G={g} kill-switch [1,{b},{k}] N={n}: max_abs={err}",
                        file=sys.stderr,
                    )
                    return 1

        # Odd N (N % 8 != 0) must safely fall back and stay accurate
        w_odd = mx.random.normal((131, 256), dtype=mx.float32) * 0.2
        wq_o, sc_o, bi_o = mx.quantize(w_odd.astype(mx.bfloat16), group_size=g, bits=4)
        x_o = mx.random.normal((1, 4, 256), dtype=mx.float32).astype(mx.bfloat16)
        mx.eval(wq_o, sc_o, bi_o, x_o)
        os.environ["MLX_OMARCHY_QMV_Q4_GROUP_BATCH"] = "1"
        y_o1 = mx.quantized_matmul(
            x_o, wq_o, sc_o, bi_o, transpose=True, group_size=g, bits=4
        )
        os.environ["MLX_OMARCHY_QMV_Q4_GROUP_BATCH"] = "0"
        y_o0 = mx.quantized_matmul(
            x_o, wq_o, sc_o, bi_o, transpose=True, group_size=g, bits=4
        )
        mx.eval(y_o1, y_o0)
        os.environ.pop("MLX_OMARCHY_QMV_Q4_GROUP_BATCH", None)
        if not bool(mx.array_equal(y_o1, y_o0).item()):
            print(f"FAIL G={g} odd N=131 fallback mismatch", file=sys.stderr)
            return 1

    print("PASS QmmVecQ4G{32,128}Batch{2..8}BF16 runtime parity")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ4GroupBatchContractTests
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
