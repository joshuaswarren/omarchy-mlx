#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked affine 2-bit and 3-bit (group 32/64/128) BF16
small-batch GEMV for 2 <= M <= 8 (QmmVecQ2Batch{2..8}BF16 and
QmmVecQ3Batch{2..8}BF16, shaders/qmm_vec_q23_batch.comp).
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
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_q23_batch.comp"
)
CMAKE_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
WIRING_SCRIPT = REPO_ROOT / "scripts/check_compute_kernel_wiring.py"

BATCH_ROWS = (2, 3, 4, 5, 6, 7, 8)
BIT_WIDTHS = (2, 3)

_LIBM = ctypes.CDLL("libm.so.6" if sys.platform.startswith("linux") else None)
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def bf16_round_to_f32(v: float) -> float:
    bits = f32_bits(v)
    rb = 0x7FFF + ((bits >> 16) & 1)
    top = ((bits + rb) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", top << 16))[0]


def bf16_store_u16(v: float) -> int:
    bits = f32_bits(v)
    rb = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rb) >> 16) & 0xFFFF


def f32_fma(a: float, b: float, c: float) -> float:
    return _LIBM.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))


def q3_at(e: int, c0: int, c1: int, c2: int) -> int:
    if e == 0:
        return c0 & 7
    if e == 1:
        return (c0 >> 3) & 7
    if e == 2:
        return ((c0 >> 6) & 3) + ((c1 & 1) << 2)
    if e == 3:
        return (c1 >> 1) & 7
    if e == 4:
        return (c1 >> 4) & 7
    if e == 5:
        return ((c1 >> 7) & 1) + ((c2 & 3) << 1)
    if e == 6:
        return (c2 >> 2) & 7
    return (c2 >> 5) & 7


def q23_oct_codes_m1(bits: int, words: list[int], wp: int, oct_i: int) -> list[float]:
    if bits == 2:
        w = words[wp * 2 + (oct_i >> 1)]
        phalf = (w & 0xFFFF) if (oct_i & 1) == 0 else (w >> 16)
        return [float((phalf >> (2 * i)) & 3) for i in range(8)]
    wa, wb, wc = words[wp * 3], words[wp * 3 + 1], words[wp * 3 + 2]
    if oct_i == 0:
        c0, c1, c2 = wa & 0xFF, (wa >> 8) & 0xFF, (wa >> 16) & 0xFF
    elif oct_i == 1:
        c0, c1, c2 = (wa >> 24) & 0xFF, wb & 0xFF, (wb >> 8) & 0xFF
    elif oct_i == 2:
        c0, c1, c2 = (wb >> 16) & 0xFF, (wb >> 24) & 0xFF, wc & 0xFF
    else:
        c0, c1, c2 = (wc >> 8) & 0xFF, (wc >> 16) & 0xFF, (wc >> 24) & 0xFF
    return [float(q3_at(i, c0, c1, c2)) for i in range(8)]


def q23_oct_codes_batch(bits: int, words: list[int], wp: int, oct_i: int) -> list[float]:
    if bits == 2:
        w = words[wp * 2 + (oct_i >> 1)]
        phalf = (w & 0xFFFF) if (oct_i & 1) == 0 else (w >> 16)
        return [float((phalf >> (2 * i)) & 3) for i in range(8)]
    wa, wb, wc = words[wp * 3], words[wp * 3 + 1], words[wp * 3 + 2]
    if oct_i == 0:
        p24 = wa & 0xFFFFFF
    elif oct_i == 1:
        p24 = ((wa >> 24) | ((wb & 0xFFFF) << 8)) & 0xFFFFFF
    elif oct_i == 2:
        p24 = ((wb >> 16) | ((wc & 0xFF) << 16)) & 0xFFFFFF
    else:
        p24 = (wc >> 8) & 0xFFFFFF
    return [float((p24 >> (3 * i)) & 7) for i in range(8)]


def q23_lane_eval(
    xs_bf16: list[list[float]],
    words: list[int],
    scales: list[float],
    biases: list[float],
    bits: int,
    group_size: int,
    lane: int,
    use_batch_decode: bool,
) -> list[float]:
    k = len(xs_bf16[0])
    steps = k // 32
    accs = [f32(0.0) for _ in xs_bf16]
    wp = lane
    while wp < steps:
        g = (wp * 32) // group_size
        sc = scales[g]
        bi = biases[g]
        for oct_i in range(4):
            codes = (
                q23_oct_codes_batch(bits, words, wp, oct_i)
                if use_batch_decode
                else q23_oct_codes_m1(bits, words, wp, oct_i)
            )
            base = wp * 32 + oct_i * 8
            for r, x in enumerate(xs_bf16):
                xs = x[base : base + 8]
                dot = f32(xs[0] * codes[0])
                for i in range(1, 8):
                    dot = f32_fma(xs[i], codes[i], dot)
                s_sum = f32(0.0)
                for xv in xs:
                    s_sum = f32(s_sum + xv)
                bt = f32(s_sum * bi)
                accs[r] = f32(accs[r] + f32_fma(sc, dot, bt))
        wp += 32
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


class QmmVecQ23BatchContractTests(unittest.TestCase):
    def test_shader_structure_preunpack_and_portable_subgroup_ids(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256", src)
        self.assertIn("#ifndef QBITS", src)
        self.assertIn("#ifndef BATCH_ROWS", src)
        self.assertIn("gl_SubgroupInvocationID", src)
        self.assertIn("gl_SubgroupID", src)
        self.assertNotIn("gl_LocalInvocationID", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for bits in BIT_WIDTHS:
            for b in BATCH_ROWS:
                shader_target = f"qmm_vec_q{bits}_batch{b}_bf16"
                enum_name = f"QmmVecQ{bits}Batch{b}BF16"
                self.assertIn(shader_target, cmake)
                self.assertIn(f"-DQBITS={bits} -DBATCH_ROWS={b}", cmake)
                self.assertIn(enum_name, compute_h)
                self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_QMV_Q23_BATCH", primitives_cpp)
        self.assertIn("select_qmv_q23_batch_kernel", primitives_cpp)
        self.assertIn("q23_batch_device_ready", primitives_cpp)
        ready_start = primitives_cpp.index("q23_batch_device_ready(")
        ready_block = primitives_cpp[ready_start : ready_start + 500]
        self.assertIn("caps.storage_buffer_16bit_access", ready_block)
        self.assertIn("caps.shader_int16", ready_block)

    def test_shader_compiles_all_variants_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="q23bf16_spv_") as td:
            for bits in BIT_WIDTHS:
                for b in BATCH_ROWS:
                    if glslc:
                        out_spv = Path(td) / f"q{bits}_b{b}_glslc.spv"
                        cmd = [
                            glslc,
                            "--target-env=vulkan1.3",
                            "-O",
                            f"-DQBITS={bits}",
                            f"-DBATCH_ROWS={b}",
                            str(SHADER_PATH),
                            "-o",
                            str(out_spv),
                        ]
                        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                        self.assertEqual(
                            res.returncode, 0, f"glslc failed for Q{bits} B={b}: {res.stderr}"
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
                                f"spirv-val (glslc) failed for Q{bits} B={b}: {vres.stderr}",
                            )
                    if glslang:
                        out_spv = Path(td) / f"q{bits}_b{b}_glslang.spv"
                        cmd = [
                            glslang,
                            "-V",
                            "--target-env",
                            "vulkan1.3",
                            f"-DQBITS={bits}",
                            f"-DBATCH_ROWS={b}",
                            str(SHADER_PATH),
                            "-o",
                            str(out_spv),
                        ]
                        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                        self.assertEqual(
                            res.returncode,
                            0,
                            f"glslangValidator failed for Q{bits} B={b}: {res.stderr}",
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
                                f"spirv-val (glslang) failed for Q{bits} B={b}: {vres.stderr}",
                            )

    def test_q2_and_q3_batch_is_bit_exact_with_m1_all_group_sizes(self) -> None:
        """Proves 0-ULP bit identity with QmmVecQ{2,3}WordSubgroupBF16 for G=32/64/128."""
        rng = random.Random(20261210)
        for bits in BIT_WIDTHS:
            for gs in (32, 64, 128):
                for k in (128, 512):
                    n_words = (k * bits) // 32
                    words = [rng.getrandbits(32) for _ in range(n_words)]
                    scales = [bf16_round_to_f32(rng.uniform(0.01, 0.25)) for _ in range(k // gs)]
                    biases = [bf16_round_to_f32(rng.uniform(-0.5, 0.5)) for _ in range(k // gs)]
                    xs = [[bf16_round_to_f32(rng.gauss(0.0, 0.5)) for _ in range(k)] for _ in range(8)]
                    for lane in (0, 1, 15, 31):
                        ref = [
                            q23_lane_eval([xs[r]], words, scales, biases, bits, gs, lane, False)[0]
                            for r in range(8)
                        ]
                        got = q23_lane_eval(xs, words, scales, biases, bits, gs, lane, True)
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
    for bits in BIT_WIDTHS:
        for gs in (32, 64, 128):
            for n, k in ((64, 128), (131, 512)):
                w = (mx.random.normal((n, k), dtype=mx.float32) * 0.05).astype(mx.bfloat16)
                qw, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
                mx.eval(qw, sc, bi)

                for m in BATCH_ROWS:
                    x = (mx.random.normal((1, m, k), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
                    mx.eval(x)

                    # 1) [1, M, K] 0-ULP bit-identical to M==1 QmmVecQ{2,3}WordSubgroupBF16
                    os.environ["MLX_OMARCHY_QMV_Q23_BATCH"] = "1"
                    refs = []
                    for i in range(m):
                        row = mx.contiguous(x[:, i : i + 1, :])
                        mx.eval(row)
                        refs.append(mx.quantized_matmul(row, qw, sc, bi, True, gs, bits, "affine"))
                    ref = mx.concatenate(refs, axis=1)
                    out = mx.quantized_matmul(x, qw, sc, bi, True, gs, bits, "affine")
                    mx.eval(ref, out)
                    # On non-Apple GPUs (e.g. Arc Pro B60), Q2 M=7,8 stays on
                    # QmmBF16 fallback (numerical parity <= 0.1); all admitted
                    # shapes (all Q3 M=2..8, Apple Q2 M=2..8, B60 Q2 M=2..6)
                    # are 0-ULP bit-identical to M==1.
                    admitted_0ulp = (
                        bits == 3
                        or m <= 6
                        or os.environ.get("MLX_OMARCHY_FOREIGN_ICD", "0") != "1"
                    )
                    if admitted_0ulp and not bool(mx.array_equal(out, ref).item()):
                        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                        print(
                            f"FAIL Q{bits} G={gs} [1,{m},{k}]@[{n},{k}]: not 0-ULP vs M==1 (max_abs={diff})",
                            file=sys.stderr,
                        )
                        return 1
                    if not admitted_0ulp:
                        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                        if not (isinstance(diff, (int, float)) and diff <= 0.1):
                            print(f"FAIL Q{bits} G={gs} [1,{m},{k}] fallback max_abs={diff}", file=sys.stderr)
                            return 1

                    # 2) [B, 1, K] 0-ULP bit-identical to M==1 ref transposed
                    xb = mx.contiguous(mx.swapaxes(x, 0, 1))
                    mx.eval(xb)
                    out_b = mx.quantized_matmul(xb, qw, sc, bi, True, gs, bits, "affine")
                    mx.eval(out_b)
                    if not bool(mx.array_equal(out_b, mx.swapaxes(ref, 0, 1)).item()):
                        print(f"FAIL Q{bits} G={gs} [{m},1,{k}]@[{n},{k}]: not 0-ULP vs M==1", file=sys.stderr)
                        return 1
                    # 3) Strided x view (8-element aligned gap, bypasses CopyGeneral)
                    x_pad = (mx.random.normal((1, m, k + 16), dtype=mx.float32) * 0.5).astype(mx.bfloat16)
                    mx.eval(x_pad)
                    xs = x_pad[:, :, :k]
                    out_s = mx.quantized_matmul(xs, qw, sc, bi, True, gs, bits, "affine")
                    out_d = mx.quantized_matmul(mx.contiguous(xs), qw, sc, bi, True, gs, bits, "affine")
                    mx.eval(out_s, out_d)
                    if not bool(mx.array_equal(out_s, out_d).item()):
                        print(f"FAIL Q{bits} G={gs} strided [1,{m},{k}]: not 0-ULP", file=sys.stderr)
                        return 1

                    # 4) Kill switch numerical parity vs fallback
                    os.environ["MLX_OMARCHY_QMV_Q23_BATCH"] = "0"
                    out_off = mx.quantized_matmul(x, qw, sc, bi, True, gs, bits, "affine")
                    mx.eval(out_off)
                    os.environ.pop("MLX_OMARCHY_QMV_Q23_BATCH", None)
                    err = mx.max(mx.abs(out.astype(mx.float32) - out_off.astype(mx.float32))).item()
                    if not (isinstance(err, (int, float)) and err <= 0.1):
                        print(f"FAIL Q{bits} G={gs} kill-switch [1,{m},{k}]: max_abs={err}", file=sys.stderr)
                        return 1

    # 5) Exact ComputeKernel enum ID dispatch trace & capability-negative check
    #    Fixtures evaluate on GPU before TRACE_BEGIN (no CPU fallback needed),
    #    and Apple vs non-Apple routes are asserted per measured device.
    kernel_ids = parse_compute_kernel_ids()
    is_apple_gpu = "apple" in str(mx.device_info().get("device_name", "")).lower()
    trace_probe = (
        "import os, sys, mlx.core as mx\n"
        "bits = int(os.environ['TRACE_BITS'])\n"
        "mode = os.environ['TRACE_MODE']\n"
        "w = mx.ones((128, 128), dtype=mx.bfloat16)\n"
        "qw, sc, bi = mx.quantize(w, group_size=64, bits=bits, mode='affine')\n"
        "if mode == 'rows2..8':\n"
        "    bases = [mx.ones((1, m, 128), dtype=mx.bfloat16) for m in range(2, 9)]\n"
        "    xs = bases\n"
        "elif mode == 'batch2..8':\n"
        "    bases = [mx.ones((m, 1, 128), dtype=mx.bfloat16) for m in range(2, 9)]\n"
        "    xs = bases\n"
        "elif mode == 'strided':\n"
        "    bases = [mx.ones((1, 4, 144), dtype=mx.bfloat16)]\n"
        "    xs = [bases[0][:, :, :128]]\n"
        "elif mode == 'strided_batch':\n"
        "    bases = [mx.ones((4, 1, 144), dtype=mx.bfloat16)]\n"
        "    xs = [bases[0][:, :, :128]]\n"
        "else:\n"
        "    bases = [mx.ones((1, 4, 128), dtype=mx.bfloat16)]\n"
        "    xs = bases\n"
        "mx.eval(qw, sc, bi, *bases)\n"
        "sys.stderr.write('TRACE_BEGIN\\n')\n"
        "sys.stderr.flush()\n"
        "for x in xs:\n"
        "    mx.eval(mx.quantized_matmul(x, qw, sc, bi, True, 64, bits, 'affine'))\n"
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
    for bits in BIT_WIDTHS:
        expected = [kernel_ids[f"QmmVecQ{bits}Batch{b}BF16"] for b in BATCH_ROWS]
        expected_m1 = kernel_ids[f"QmmVecQ{bits}WordSubgroupBF16"]
        r_ids = _trace_ids({"TRACE_BITS": str(bits), "TRACE_MODE": "rows2..8", "MLX_OMARCHY_QMV_Q23_BATCH": "1"})
        b_ids = _trace_ids({"TRACE_BITS": str(bits), "TRACE_MODE": "batch2..8", "MLX_OMARCHY_QMV_Q23_BATCH": "1"})
        s_ids = _trace_ids({"TRACE_BITS": str(bits), "TRACE_MODE": "strided", "MLX_OMARCHY_QMV_Q23_BATCH": "1"})
        sb_ids = _trace_ids({"TRACE_BITS": str(bits), "TRACE_MODE": "strided_batch", "MLX_OMARCHY_QMV_Q23_BATCH": "1"})
        off_ids = _trace_ids({"TRACE_BITS": str(bits), "TRACE_MODE": "m4", "MLX_OMARCHY_QMV_Q23_BATCH": "0"})
        sg64_ids = _trace_ids({
            "TRACE_BITS": str(bits),
            "TRACE_MODE": "m4",
            "MLX_OMARCHY_QMV_Q23_BATCH": "1",
            "MLX_OMARCHY_CAPS_SIM": "subgroup-size-64",
        })
        if s_ids != [expected[2]]:
            print(f"FAIL Q{bits} strided trace: expected [{expected[2]}], got {s_ids}", file=sys.stderr)
            return 1
        # Device-specific assertion: Apple Silicon dispatches all M=2..8 on
        # rows, [B,1,K], and strided-[B,1,K]; non-Apple GPUs (Xe2/B60) keep
        # [B,1,K] + strided-[B,1,K] on M=1 and cap Q2 rows at M<=6.
        if is_apple_gpu:
            rows_ok = r_ids == expected
            batch_ok = b_ids == expected and sb_ids == [expected[2]]
            b_tag = f"batch,sb={sb_ids[0]}"
            r_tag = "2..8"
        else:
            rows_ok = (r_ids == expected) if bits == 3 else (
                len(r_ids) == len(BATCH_ROWS)
                and r_ids[:5] == expected[:5]
                and all(x not in expected for x in r_ids[5:])
            )
            batch_ok = (
                b_ids == [expected_m1] * len(BATCH_ROWS)
                and bool(sb_ids)
                and sb_ids[-1] == expected_m1
                and all(x not in expected for x in sb_ids)
            )
            b_tag = f"m1({expected_m1}),sb={sb_ids}"
            r_tag = "2..8" if bits == 3 else "2..6"
        if not rows_ok or not batch_ok:
            print(
                f"FAIL Q{bits} exact trace (apple={is_apple_gpu}): expected={expected} m1={expected_m1} rows={r_ids} batch={b_ids} sb={sb_ids}",
                file=sys.stderr,
            )
            return 1
        if not off_ids or not sg64_ids or off_ids[-1] in expected or sg64_ids[-1] in expected:
            print(
                f"FAIL Q{bits} fallback trace: expected_not_in={expected} off={off_ids} sg64={sg64_ids}",
                file=sys.stderr,
            )
            return 1
        summary.append(f"Q{bits}={expected[0]}..{expected[-1]}(r={r_tag},b={b_tag},off={off_ids[-1]},sg64={sg64_ids[-1]})")

    print(f"PASS QmmVecQ{{2,3}}Batch{{2..8}}BF16 runtime parity ({', '.join(summary)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ23BatchContractTests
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
