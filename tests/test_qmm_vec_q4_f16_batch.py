#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row low-register affine 4-bit group-64 FP16 small-batch GEMV for
2 <= M <= 8 (QmmVecQ4G64Batch{2..8}F16, shaders/qmm_vec_q4_group_batch.comp).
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

BATCH_ROWS = (2, 3, 4, 5, 6, 7, 8)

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


def q4_f16_lane_m1(
    x_f16: list[float],
    w_words: list[int],
    scales: list[float],
    biases: list[float],
    lane: int,
) -> float:
    """Exact model of qmm_vec.comp QmmVecQ4WordSubgroupF16 (K%64==0, N%8==0)."""
    words_per_row = len(w_words)
    acc = f32(0.0)
    w = lane * 2
    while w < words_per_row:
        dot = f32(0.0)
        s_sum = f32(0.0)
        for dw in (0, 1):
            word = w_words[w + dw]
            base = (w + dw) * 8
            for q in (0, 1):
                p = (word >> (16 * q)) & 0xFFFF
                h0, h1, h2, h3 = x_f16[base + 4 * q : base + 4 * q + 4]
                hsum = f16(f16(f16(h0 + h1) + h2) + h3)
                s_sum = f32(s_sum + f32(hsum))
                x0, x1, x2, x3 = f32(h0), f32(h1), f32(h2), f32(h3)
                n0 = float(p & 0xF)
                n1 = float((p >> 4) & 0xF)
                n2 = float((p >> 8) & 0xF)
                n3 = float((p >> 12) & 0xF)
                qdot = f32_fma(
                    x3, n3, f32_fma(x2, n2, f32_fma(x1, n1, f32(x0 * n0)))
                )
                dot = f32(dot + qdot)
        g = w >> 3
        bt = f32(s_sum * f32(biases[g]))
        acc = f32(acc + f32_fma(f32(scales[g]), dot, bt))
        w += 64
    return acc


def q4_f16_lane_batch(
    xs_f16: list[list[float]],
    w_words: list[int],
    scales: list[float],
    biases: list[float],
    lane: int,
) -> list[float]:
    """Exact model of qmm_vec_q4_group_batch.comp (-DUSE_FP16=1 -DQGROUP=64)."""
    pairs_per_row = len(w_words) // 2
    accs = [f32(0.0) for _ in xs_f16]
    p = lane
    while p < pairs_per_row:
        wv_x = w_words[2 * p]
        wv_y = w_words[2 * p + 1]
        g = p >> 2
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


class QmmVecQ4F16BatchContractTests(unittest.TestCase):
    def test_shader_structure_fp16_qgroup64_and_portable_subgroup_ids(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("USE_FP16", src)
        self.assertIn("QGROUP == 64", src)
        self.assertIn("unpackFloat2x16", src)
        self.assertIn("gl_SubgroupInvocationID", src)
        self.assertIn("gl_SubgroupID", src)
        self.assertNotIn("gl_LocalInvocationID", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for b in BATCH_ROWS:
            shader_target = f"qmm_vec_q4_g64_batch{b}_f16"
            enum_name = f"QmmVecQ4G64Batch{b}F16"
            self.assertIn(shader_target, cmake)
            self.assertIn(f"-DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS={b}", cmake)
            self.assertIn(enum_name, compute_h)
            self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_QMV_Q4_F16_BATCH", primitives_cpp)
        self.assertIn("select_qmv_q4_g64_f16_batch_kernel", primitives_cpp)
        self.assertIn("q4_f16_batch_device_ready", primitives_cpp)
        ready_start = primitives_cpp.index("q4_f16_batch_device_ready(")
        ready_block = primitives_cpp[ready_start : ready_start + 600]
        self.assertIn("caps.storage_buffer_16bit_access", ready_block)
        self.assertIn("caps.shader_float16", ready_block)

    def test_shader_compiles_all_f16_batch_rows_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="q4f16_spv_") as td:
            for b in BATCH_ROWS:
                if glslc:
                    out_spv = Path(td) / f"b{b}_glslc.spv"
                    cmd = [
                        glslc,
                        "--target-env=vulkan1.3",
                        "-O",
                        "-DUSE_FP16=1",
                        "-DQGROUP=64",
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
                        "-DUSE_FP16=1",
                        "-DQGROUP=64",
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

    def test_q4_g64_f16_batch_is_bit_exact_with_m1(self) -> None:
        """Proves 0-ULP bit identity between QmmVecQ4WordSubgroupF16 and batch."""
        rng = random.Random(20261210)
        for k in (64, 512, 1024):
            w_words = [rng.getrandbits(32) for _ in range(k // 8)]
            scales = [f16(rng.uniform(0.01, 0.25)) for _ in range(k // 64)]
            biases = [f16(rng.uniform(-0.5, 0.5)) for _ in range(k // 64)]
            xs = [[f16(rng.gauss(0.0, 0.5)) for _ in range(k)] for _ in range(8)]
            for lane in (0, 1, 15, 31):
                ref = [q4_f16_lane_m1(xs[r], w_words, scales, biases, lane) for r in range(8)]
                got = q4_f16_lane_batch(xs, w_words, scales, biases, lane)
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
    for n, k in ((64, 64), (136, 512), (2304, 3072)):
        w = (mx.random.normal((n, k), dtype=mx.float32) * 0.05).astype(mx.float16)
        qw, sc, bi = mx.quantize(w, group_size=64, bits=4, mode="affine")
        mx.eval(qw, sc, bi)

        for m in BATCH_ROWS:
            x = (mx.random.normal((1, m, k), dtype=mx.float32) * 0.5).astype(mx.float16)
            mx.eval(x)

            # 1) [1, M, K] 0-ULP bit-identical to M==1 QmmVecQ4WordSubgroupF16
            os.environ["MLX_OMARCHY_QMV_Q4_F16_BATCH"] = "1"
            refs = []
            for i in range(m):
                row = mx.contiguous(x[:, i : i + 1, :])
                mx.eval(row)
                refs.append(mx.quantized_matmul(row, qw, sc, bi, True, 64, 4, "affine"))
            ref = mx.concatenate(refs, axis=1)
            out = mx.quantized_matmul(x, qw, sc, bi, True, 64, 4, "affine")
            mx.eval(ref, out)
            if not bool(mx.array_equal(out, ref).item()):
                diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                print(
                    f"FAIL [1,{m},{k}]@[{n},{k}]: not 0-ULP vs M==1 (max_abs={diff})",
                    file=sys.stderr,
                )
                return 1

            # 2) [B, 1, K] stays 0-ULP bit-identical to [1, B, K] transposed
            #    (confirms batch-shared [1, M, K] matches QmmVecQ4WordSubgroupF16).
            xb = mx.contiguous(mx.swapaxes(x, 0, 1))
            mx.eval(xb)
            out_b = mx.quantized_matmul(xb, qw, sc, bi, True, 64, 4, "affine")
            mx.eval(out_b)
            if not bool(mx.array_equal(out_b, mx.swapaxes(out, 0, 1)).item()):
                print(f"FAIL [{m},1,{k}]@[{n},{k}]: not 0-ULP vs [1,{m},{k}]", file=sys.stderr)
                return 1

            # 3) Strided x view (8-element aligned gap, bypasses CopyGeneral)
            x_pad = (mx.random.normal((1, m, k + 16), dtype=mx.float32) * 0.5).astype(mx.float16)
            mx.eval(x_pad)
            xs = x_pad[:, :, :k]
            out_s = mx.quantized_matmul(xs, qw, sc, bi, True, 64, 4, "affine")
            out_d = mx.quantized_matmul(mx.contiguous(xs), qw, sc, bi, True, 64, 4, "affine")
            mx.eval(out_s, out_d)
            if not bool(mx.array_equal(out_s, out_d).item()):
                print(f"FAIL strided [1,{m},{k}]@[{n},{k}]: not 0-ULP", file=sys.stderr)
                return 1

            # 4) Kill switch numerical parity vs fallback
            os.environ["MLX_OMARCHY_QMV_Q4_F16_BATCH"] = "0"
            out_off = mx.quantized_matmul(x, qw, sc, bi, True, 64, 4, "affine")
            mx.eval(out_off)
            os.environ.pop("MLX_OMARCHY_QMV_Q4_F16_BATCH", None)
            err = mx.max(mx.abs(out.astype(mx.float32) - out_off.astype(mx.float32))).item()
            if not (isinstance(err, (int, float)) and err <= 0.05):
                print(f"FAIL kill-switch [1,{m},{k}]@[{n},{k}]: max_abs={err}", file=sys.stderr)
                return 1

    # 5) Live dispatch trace & capability-negative check
    trace_probe = (
        "import os, mlx.core as mx\n"
        "mode = os.environ['TRACE_MODE']\n"
        "w = mx.ones((128, 128), dtype=mx.float16, stream=mx.cpu)\n"
        "qw, sc, bi = mx.quantize(w, group_size=64, bits=4, mode='affine', stream=mx.cpu)\n"
        "mx.eval(qw, sc, bi)\n"
        "if mode == 'batch2..8':\n"
        "    for m in range(2, 9):\n"
        "        x = mx.ones((1, m, 128), dtype=mx.float16, stream=mx.cpu)\n"
        "        mx.eval(x)\n"
        "        mx.eval(mx.quantized_matmul(x, qw, sc, bi, True, 64, 4, 'affine'))\n"
        "elif mode == 'strided':\n"
        "    xp = mx.ones((1, 4, 144), dtype=mx.float16, stream=mx.cpu)\n"
        "    mx.eval(xp)\n"
        "    mx.eval(mx.quantized_matmul(xp[:, :, :128], qw, sc, bi, True, 64, 4, 'affine'))\n"
        "else:\n"
        "    x = mx.ones((1, 4, 128), dtype=mx.float16, stream=mx.cpu)\n"
        "    mx.eval(x)\n"
        "    mx.eval(mx.quantized_matmul(x, qw, sc, bi, True, 64, 4, 'affine'))\n"
    )

    def _trace(extra: dict[str, str]) -> list[str]:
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
        return [
            line for line in res.stderr.splitlines()
            if "DISPATCH kernel=" in line and "kernel=0 " not in line
        ]

    on_lines = _trace({"TRACE_MODE": "batch2..8", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1"})
    strided_lines = _trace({"TRACE_MODE": "strided", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1"})
    off_lines = _trace({"TRACE_MODE": "m4", "MLX_OMARCHY_QMV_Q4_F16_BATCH": "0"})
    sg64_lines = _trace({
        "TRACE_MODE": "m4",
        "MLX_OMARCHY_QMV_Q4_F16_BATCH": "1",
        "MLX_OMARCHY_CAPS_SIM": "subgroup-size-64",
    })
    if len(on_lines) != 7 or len(strided_lines) != 1 or not off_lines or not sg64_lines:
        print(
            f"FAIL trace: on={on_lines} strided={strided_lines} off={off_lines} sg64={sg64_lines}",
            file=sys.stderr,
        )
        return 1
    enum_src = COMPUTE_H_PATH.read_text(encoding="utf-8")
    enum_start = enum_src.index("enum class ComputeKernel")
    enum_body = enum_src[enum_src.index("{", enum_start) + 1 : enum_src.index("};", enum_start)]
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
    expected_batch_ids = [kernel_ids[f"QmmVecQ4G64Batch{b}F16"] for b in BATCH_ROWS]

    on_ids = [int(l.split("kernel=")[1].split()[0]) for l in on_lines]
    strided_id = int(strided_lines[0].split("kernel=")[1].split()[0])
    off_id = int(off_lines[-1].split("kernel=")[1].split()[0])
    sg64_id = int(sg64_lines[-1].split("kernel=")[1].split()[0])
    if on_ids != expected_batch_ids:
        print(f"FAIL expected exact QmmVecQ4G64Batch{{2..8}}F16 ids {expected_batch_ids}, got {on_ids}", file=sys.stderr)
        return 1
    if strided_id != expected_batch_ids[2]:
        print(f"FAIL strided M=4 expected {expected_batch_ids[2]}, got {strided_id} ({strided_lines})", file=sys.stderr)
        return 1
    if off_id in expected_batch_ids or sg64_id in expected_batch_ids:
        print(f"FAIL disabled/cap-negative dispatched batch kernel: expected={expected_batch_ids} off={off_id} sg64={sg64_id}", file=sys.stderr)
        return 1

    print(
        f"PASS QmmVecQ4G64Batch{{2..8}}F16 runtime parity "
        f"(batch={on_ids}, strided_m4={strided_id}, off={off_id}, sg64={sg64_id})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ4F16BatchContractTests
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
