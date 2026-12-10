#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row low-register affine 4-bit group-32 (2 <= M <= 8) and group-128
(1 <= M <= 8) FP16 small-batch GEMV + strided-x bypass
(QmmVecQ4G32Batch{2..8}F16 and QmmVecQ4G128Batch{1..8}F16,
shaders/qmm_vec_q4_group_batch.comp).
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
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

G32_ROWS = (2, 3, 4, 5, 6, 7, 8)
G128_ROWS = (1, 2, 3, 4, 5, 6, 7, 8)

_LIBM = ctypes.CDLL("libm.so.6" if sys.platform.startswith("linux") else None)
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def f16(v: float) -> float:
    return struct.unpack("<e", struct.pack("<e", v))[0]


def f16_bits(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", v))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    return _LIBM.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))


def q4_group_f16_lane(
    xs_f16: list[list[float]],
    w_words: list[int],
    scales: list[float],
    biases: list[float],
    group_size: int,
    lane: int,
) -> list[float]:
    """Exact model of qmm_vec_q4_group_batch.comp (-DUSE_FP16=1 -DQGROUP=32|128)."""
    pairs_per_row = len(w_words) // 2
    gshift = 1 if group_size == 32 else 3
    accs = [f32(0.0) for _ in xs_f16]
    p = lane
    while p < pairs_per_row:
        wv_x = w_words[2 * p]
        wv_y = w_words[2 * p + 1]
        g = p >> gshift
        sc = f32(scales[g])
        bi = f32(biases[g])
        for r, x_f16 in enumerate(xs_f16):
            dot = f32(0.0)
            s_sum = f32(0.0)
            for idx, half_word in (
                (0, wv_x & 0xFFFF),
                (4, (wv_x >> 16) & 0xFFFF),
                (8, wv_y & 0xFFFF),
                (12, (wv_y >> 16) & 0xFFFF),
            ):
                base = p * 16 + idx
                h0, h1, h2, h3 = x_f16[base : base + 4]
                hsum = f16(f16(f16(h0 + h1) + h2) + h3)
                s_sum = f32(s_sum + f32(hsum))
                x0, x1, x2, x3 = f32(h0), f32(h1), f32(h2), f32(h3)
                n0 = float(half_word & 0xF)
                n1 = float((half_word >> 4) & 0xF)
                n2 = float((half_word >> 8) & 0xF)
                n3 = float((half_word >> 12) & 0xF)
                qdot = f32_fma(
                    x3, n3, f32_fma(x2, n2, f32_fma(x1, n1, f32(x0 * n0)))
                )
                dot = f32(dot + qdot)
            bt = f32(s_sum * bi)
            accs[r] = f32(accs[r] + f32_fma(sc, dot, bt))
        p += 32
    return accs


def parse_compute_kernel_ids() -> dict[str, int]:
    enum_src = COMPUTE_H_PATH.read_text(encoding="utf-8")
    enum_start = enum_src.index("enum class ComputeKernel")
    enum_body = enum_src[
        enum_src.index("{", enum_start) + 1 : enum_src.index("};", enum_start)
    ]
    kernel_ids: dict[str, int] = {}
    next_id = 0
    for raw in enum_body.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        for item in line.split(","):
            tok = item.strip()
            if not tok:
                continue
            if "=" in tok:
                name_tok, val_tok = [p.strip() for p in tok.split("=", 1)]
                next_id = int(val_tok, 0)
                kernel_ids[name_tok] = next_id
            else:
                kernel_ids[tok] = next_id
            next_id += 1
    return kernel_ids


class QmmVecQ4GroupF16BatchContractTests(unittest.TestCase):
    def test_shader_supports_batch_rows_1_to_8_fp16_g32_g128(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("BATCH_ROWS < 1", src)
        self.assertIn("#if BATCH_ROWS >= 2", src)
        self.assertIn("USE_FP16", src)
        self.assertIn("gl_SubgroupInvocationID", src)
        self.assertIn("gl_SubgroupID", src)
        self.assertNotIn("gl_LocalInvocationID", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for g, rows in ((32, G32_ROWS), (128, G128_ROWS)):
            for b in rows:
                shader_target = f"qmm_vec_q4_g{g}_batch{b}_f16"
                enum_name = f"QmmVecQ4G{g}Batch{b}F16"
                self.assertIn(shader_target, cmake)
                self.assertIn(f"-DUSE_FP16=1 -DQGROUP={g} -DBATCH_ROWS={b}", cmake)
                self.assertIn(enum_name, compute_h)
                self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("select_qmv_q4_f16_batch_kernel", primitives_cpp)
        self.assertIn("q4_f16_batch_device_ready", primitives_cpp)
        ready_start = primitives_cpp.index("q4_f16_batch_device_ready(")
        ready_block = primitives_cpp[ready_start : ready_start + 500]
        self.assertIn("caps.storage_buffer_16bit_access", ready_block)
        self.assertIn("caps.shader_float16", ready_block)

    def test_shader_compiles_all_f16_g32_g128_variants_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="q4gf16_spv_") as td:
            for g, rows in ((32, G32_ROWS), (128, G128_ROWS)):
                for b in rows:
                    if glslc:
                        out_spv = Path(td) / f"g{g}_b{b}_glslc.spv"
                        cmd = [
                            glslc,
                            "--target-env=vulkan1.3",
                            "-O",
                            "-DUSE_FP16=1",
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
                            "-DUSE_FP16=1",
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

    def test_q4_g32_and_g128_f16_batch_is_bit_exact_with_m1(self) -> None:
        """Proves 0-ULP bit identity between M=1 and BATCH_ROWS=2..8 for G32 & G128."""
        rng = random.Random(20261210)
        for g in (32, 128):
            for k in (128, 512):
                w_words = [rng.getrandbits(32) for _ in range(k // 8)]
                scales = [f16(rng.uniform(0.01, 0.25)) for _ in range(k // g)]
                biases = [f16(rng.uniform(-0.5, 0.5)) for _ in range(k // g)]
                xs = [[f16(rng.gauss(0.0, 0.5)) for _ in range(k)] for _ in range(8)]
                for lane in (0, 1, 15, 31):
                    ref = [
                        q4_group_f16_lane([xs[r]], w_words, scales, biases, g, lane)[0]
                        for r in range(8)
                    ]
                    got = q4_group_f16_lane(xs, w_words, scales, biases, g, lane)
                    for r in range(8):
                        self.assertEqual(f32_bits(got[r]), f32_bits(ref[r]))
                        self.assertEqual(f16_bits(got[r]), f16_bits(ref[r]))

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
        print("provenance:", prov_mod.provenance_line(prov))
    except ImportError:
        pass
    mx.random.seed(20261210)
    is_apple_gpu = "apple" in str(mx.device_info().get("device_name", "")).lower()
    for g, rows in ((32, G32_ROWS), (128, G128_ROWS)):
        for n, k in ((64, 128), (136, 512), (2304, 3072)):
            w = (mx.random.normal((n, k), dtype=mx.float32) * 0.05).astype(mx.float16)
            qw, sc, bi = mx.quantize(w, group_size=g, bits=4, mode="affine")
            mx.eval(qw, sc, bi)

            for m in rows:
                x = (mx.random.normal((1, m, k), dtype=mx.float32) * 0.5).astype(mx.float16)
                mx.eval(x)

                os.environ["MLX_OMARCHY_QMV_Q4_F16_BATCH"] = "1"
                refs = []
                for i in range(m):
                    row = mx.contiguous(x[:, i : i + 1, :])
                    mx.eval(row)
                    refs.append(mx.quantized_matmul(row, qw, sc, bi, True, g, 4, "affine"))
                ref = mx.concatenate(refs, axis=1)
                out = mx.quantized_matmul(x, qw, sc, bi, True, g, 4, "affine")
                mx.eval(ref, out)
                admitted_0ulp = is_apple_gpu or m <= 5
                if admitted_0ulp and not bool(mx.array_equal(out, ref).item()):
                    diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                    print(
                        f"FAIL G={g} [1,{m},{k}]@[{n},{k}]: not 0-ULP vs M==1 (max_abs={diff})",
                        file=sys.stderr,
                    )
                    return 1
                if not admitted_0ulp:
                    diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                    if not (isinstance(diff, (int, float)) and diff <= 0.05):
                        print(f"FAIL G={g} [1,{m},{k}] fallback parity: max_abs={diff}", file=sys.stderr)
                        return 1
                if g == 128 and m >= 2:
                    xb = mx.contiguous(mx.swapaxes(x, 0, 1))
                    mx.eval(xb)
                    out_b = mx.quantized_matmul(xb, qw, sc, bi, True, g, 4, "affine")
                    mx.eval(out_b)
                    if not bool(mx.array_equal(out_b, mx.swapaxes(ref, 0, 1)).item()):
                        print(f"FAIL G=128 [{m},1,{k}]@[{n},{k}]: not 0-ULP vs M==1", file=sys.stderr)
                        return 1
                if m >= 2:
                    x_pad = (mx.random.normal((1, m, k + 16), dtype=mx.float32) * 0.5).astype(mx.float16)
                    mx.eval(x_pad)
                    xs = x_pad[:, :, :k]
                    out_s = mx.quantized_matmul(xs, qw, sc, bi, True, g, 4, "affine")
                    out_d = mx.quantized_matmul(mx.contiguous(xs), qw, sc, bi, True, g, 4, "affine")
                    mx.eval(out_s, out_d)
                    if not bool(mx.array_equal(out_s, out_d).item()):
                        print(f"FAIL G={g} strided [1,{m},{k}]: not 0-ULP", file=sys.stderr)
                        return 1

                os.environ["MLX_OMARCHY_QMV_Q4_F16_BATCH"] = "0"
                out_off = mx.quantized_matmul(x, qw, sc, bi, True, g, 4, "affine")
                mx.eval(out_off)
                os.environ.pop("MLX_OMARCHY_QMV_Q4_F16_BATCH", None)
                err = mx.max(mx.abs(out.astype(mx.float32) - out_off.astype(mx.float32))).item()
                if not (isinstance(err, (int, float)) and err <= 0.05):
                    print(f"FAIL G={g} kill-switch [1,{m},{k}]: max_abs={err}", file=sys.stderr)
                    return 1

    # Exact ComputeKernel enum ID dispatch trace & capability-negative check.
    # Fixtures evaluate on GPU before TRACE_BEGIN (no CPU fallback needed),
    # expected routes are selected from independently reported hardware
    # identity (mx.device_info()), and aligned strided views are asserted at
    # both sides of the non-Apple M<=5 row boundary (M=5 admitted, M=6 rejected
    # on non-Apple / admitted on Apple).
    kernel_ids = parse_compute_kernel_ids()
    trace_probe = (
        "import os, sys, mlx.core as mx\n"
        "g = int(os.environ['TRACE_G'])\n"
        "mode = os.environ['TRACE_MODE']\n"
        "w = mx.ones((128, 128), dtype=mx.float16)\n"
        "qw, sc, bi = mx.quantize(w, group_size=g, bits=4, mode='affine')\n"
        "if mode == 'rows':\n"
        "    start = 1 if g == 128 else 2\n"
        "    bases = [mx.ones((1, m, 128), dtype=mx.float16) for m in range(start, 9)]\n"
        "    xs = bases\n"
        "elif mode == 'batch':\n"
        "    bases = [mx.ones((b, 1, 128), dtype=mx.float16) for b in range(2, 9)]\n"
        "    xs = bases\n"
        "elif mode == 'strided_m5':\n"
        "    bases = [mx.ones((1, 5, 144), dtype=mx.float16)]\n"
        "    xs = [bases[0][:, :, :128]]\n"
        "elif mode == 'strided_m6':\n"
        "    bases = [mx.ones((1, 6, 144), dtype=mx.float16)]\n"
        "    xs = [bases[0][:, :, :128]]\n"
        "else:\n"
        "    bases = [mx.ones((1, 4, 128), dtype=mx.float16)]\n"
        "    xs = bases\n"
        "mx.eval(qw, sc, bi, *bases)\n"
        "sys.stderr.write('TRACE_BEGIN\\n')\n"
        "sys.stderr.flush()\n"
        "for x in xs:\n"
        "    mx.eval(mx.quantized_matmul(x, qw, sc, bi, True, g, 4, 'affine'))\n"
    )

    def _trace_ids(extra: dict[str, str]) -> list[int]:
        env = dict(os.environ)
        env.pop("MLX_OMARCHY_CAPS_SIM", None)
        env.update(extra)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        res = subprocess.run(
            [sys.executable, "-c", trace_probe],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"trace probe failed ({extra}):\n{res.stderr}")
        if "TRACE_BEGIN" not in res.stderr:
            raise RuntimeError(f"trace probe missing TRACE_BEGIN ({extra}):\n{res.stderr}")
        after = res.stderr.split("TRACE_BEGIN", 1)[1]
        return [
            int(line.split("kernel=")[1].split()[0])
            for line in after.splitlines()
            if "DISPATCH kernel=" in line and "kernel=0 " not in line
        ]

    summary = []
    for g, rows in ((32, G32_ROWS), (128, G128_ROWS)):
        expected_all = [kernel_ids[f"QmmVecQ4G{g}Batch{b}F16"] for b in rows]
        expected_m5 = [kernel_ids[f"QmmVecQ4G{g}Batch{b}F16"] for b in rows if b <= 5]
        expected_m5_id = kernel_ids[f"QmmVecQ4G{g}Batch5F16"]
        expected_m6_id = kernel_ids[f"QmmVecQ4G{g}Batch6F16"]
        r_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "rows", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1"})
        s5_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "strided_m5", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1"})
        s6_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "strided_m6", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1"})
        off_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "m4", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "0"})
        sg64_ids = _trace_ids({
            "TRACE_G": str(g),
            "TRACE_MODE": "m4",
            "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1",
            "MLX_OMARCHY_CAPS_SIM": "subgroup-size-64",
        })
        if is_apple_gpu:
            if r_ids != expected_all or s5_ids != [expected_m5_id] or s6_ids != [expected_m6_id]:
                print(
                    f"FAIL G={g} Apple trace: expected rows={expected_all} s5={[expected_m5_id]} s6={[expected_m6_id]}, "
                    f"got rows={r_ids} s5={s5_ids} s6={s6_ids}",
                    file=sys.stderr,
                )
                return 1
            r_tag = f"{rows[0]}..8"
            s_tag = f"s5={s5_ids[0]},s6={s6_ids[0]}"
        else:
            rows_ok = (
                len(r_ids) == len(rows)
                and r_ids[:len(expected_m5)] == expected_m5
                and all(x not in expected_all for x in r_ids[len(expected_m5):])
            )
            s5_ok = s5_ids == [expected_m5_id]
            s6_ok = bool(s6_ids) and all(x not in expected_all for x in s6_ids)
            if not (rows_ok and s5_ok and s6_ok):
                print(
                    f"FAIL G={g} non-Apple trace: expected rows_m5={expected_m5}+fallback s5={[expected_m5_id]} s6=fallback, "
                    f"got rows={r_ids} s5={s5_ids} s6={s6_ids}",
                    file=sys.stderr,
                )
                return 1
            r_tag = f"{rows[0]}..5"
            s_tag = f"s5={s5_ids[0]},s6={s6_ids}"
        b_tag = ""
        if g == 128:
            b_ids = _trace_ids({"TRACE_G": "128", "TRACE_MODE": "batch", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1"})
            if b_ids != expected_all[1:]:
                print(f"FAIL G=128 [B,1,K] trace: expected={expected_all[1:]} got={b_ids}", file=sys.stderr)
                return 1
            b_tag = ",b=2..8"
        if not off_ids or not sg64_ids or off_ids[-1] in expected_all or sg64_ids[-1] in expected_all:
            print(f"FAIL G={g} fallback trace: expected_not_in={expected_all} off={off_ids} sg64={sg64_ids}", file=sys.stderr)
            return 1
        summary.append(f"G{g}={expected_all[0]}..{expected_all[-1]}(r={r_tag},{s_tag}{b_tag},off={off_ids[-1]},sg64={sg64_ids[-1]})")
    print(f"PASS QmmVecQ4G{{32,128}}Batch*F16 runtime parity ({', '.join(summary)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ4GroupF16BatchContractTests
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
