#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row pre-unpacked affine 8-bit group-32 and group-64 FP16 small-batch GEMV
for 2 <= M <= 8 (QmmVecQ8G{32,64}Batch{2..8}F16, shaders/qmm_vec_q8_batch.comp).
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
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_q8_batch.comp"
)
CMAKE_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP_PATH = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
WIRING_SCRIPT = REPO_ROOT / "scripts/check_compute_kernel_wiring.py"

BATCH_ROWS = (2, 3, 4, 5, 6, 7, 8)
GROUP_SIZES = (32, 64)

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


def q8_f16_lane_m1(
    x_f16: list[float],
    w_words: list[int],
    scales: list[float],
    biases: list[float],
    group_size: int,
    lane: int,
) -> float:
    """Exact model of qmm_vec.comp QmmVecWordSubgroupF16Q8G{32,64}."""
    pairs_per_row = len(w_words) // 2
    gshift = 2 if group_size == 32 else 3
    acc = f32(0.0)
    w = lane
    while w < pairs_per_row:
        lo = w_words[2 * w]
        hi = w_words[2 * w + 1]
        xs = [f32(v) for v in x_f16[w * 8 : w * 8 + 8]]
        s_sum = f32(0.0)
        for xv in xs:
            s_sum = f32(s_sum + xv)
        b = [
            float(lo & 0xFF),
            float((lo >> 8) & 0xFF),
            float((lo >> 16) & 0xFF),
            float((lo >> 24) & 0xFF),
            float(hi & 0xFF),
            float((hi >> 8) & 0xFF),
            float((hi >> 16) & 0xFF),
            float((hi >> 24) & 0xFF),
        ]
        dot = f32(xs[0] * b[0])
        for i in range(1, 8):
            dot = f32_fma(xs[i], b[i], dot)
        g = w >> gshift
        bt = f32(s_sum * f32(biases[g]))
        acc = f32(acc + f32_fma(f32(scales[g]), dot, bt))
        w += 32
    return acc


def q8_f16_lane_batch(
    xs_f16: list[list[float]],
    w_words: list[int],
    scales: list[float],
    biases: list[float],
    group_size: int,
    lane: int,
) -> list[float]:
    """Exact model of qmm_vec_q8_batch.comp (-DUSE_FP16=1 -DQGROUP=32|64)."""
    pairs_per_row = len(w_words) // 2
    gshift = 2 if group_size == 32 else 3
    accs = [f32(0.0) for _ in xs_f16]
    w = lane
    while w < pairs_per_row:
        lo = w_words[2 * w]
        hi = w_words[2 * w + 1]
        b = [
            float(lo & 0xFF),
            float((lo >> 8) & 0xFF),
            float((lo >> 16) & 0xFF),
            float((lo >> 24) & 0xFF),
            float(hi & 0xFF),
            float((hi >> 8) & 0xFF),
            float((hi >> 16) & 0xFF),
            float((hi >> 24) & 0xFF),
        ]
        g = w >> gshift
        sc = f32(scales[g])
        bi = f32(biases[g])
        for r, x_f16 in enumerate(xs_f16):
            xs = [f32(v) for v in x_f16[w * 8 : w * 8 + 8]]
            s_sum = f32(0.0)
            for xv in xs:
                s_sum = f32(s_sum + xv)
            dot = f32(xs[0] * b[0])
            for i in range(1, 8):
                dot = f32_fma(xs[i], b[i], dot)
            bt = f32(s_sum * bi)
            accs[r] = f32(accs[r] + f32_fma(sc, dot, bt))
        w += 32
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


class QmmVecQ8F16BatchContractTests(unittest.TestCase):
    def test_shader_structure_fp16_and_portable_subgroup_ids(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("USE_FP16", src)
        self.assertIn("unpackHalf2x16", src)
        self.assertIn("gl_SubgroupInvocationID", src)
        self.assertIn("gl_SubgroupID", src)
        self.assertNotIn("gl_LocalInvocationID", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for g in GROUP_SIZES:
            for b in BATCH_ROWS:
                shader_target = f"qmm_vec_q8_g{g}_batch{b}_f16"
                enum_name = f"QmmVecQ8G{g}Batch{b}F16"
                self.assertIn(shader_target, cmake)
                self.assertIn(f"-DUSE_FP16=1 -DQGROUP={g} -DBATCH_ROWS={b}", cmake)
                self.assertIn(enum_name, compute_h)
                self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
                self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_QMV_Q8_F16_BATCH", primitives_cpp)
        self.assertIn("select_qmv_q8_f16_batch_kernel", primitives_cpp)
        self.assertIn("q8_f16_batch_device_ready", primitives_cpp)
        ready_start = primitives_cpp.index("q8_f16_batch_device_ready(")
        ready_block = primitives_cpp[ready_start : ready_start + 500]
        self.assertIn("caps.storage_buffer_16bit_access", ready_block)
        self.assertIn("caps.shader_float16", ready_block)

    def test_shader_compiles_all_f16_variants_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="q8f16_spv_") as td:
            for g in GROUP_SIZES:
                for b in BATCH_ROWS:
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

    def test_q8_g32_and_g64_f16_batch_is_bit_exact_with_m1(self) -> None:
        """Proves 0-ULP bit identity between QmmVecWordSubgroupF16Q8G{32,64} and batch."""
        rng = random.Random(20261210)
        for g in GROUP_SIZES:
            for k in (64, 512, 1024):
                w_words = [rng.getrandbits(32) for _ in range(k // 4)]
                scales = [f16(rng.uniform(0.01, 0.25)) for _ in range(k // g)]
                biases = [f16(rng.uniform(-0.5, 0.5)) for _ in range(k // g)]
                xs = [[f16(rng.gauss(0.0, 0.5)) for _ in range(k)] for _ in range(8)]
                for lane in (0, 1, 15, 31):
                    ref = [
                        q8_f16_lane_m1(xs[r], w_words, scales, biases, g, lane)
                        for r in range(8)
                    ]
                    got = q8_f16_lane_batch(xs, w_words, scales, biases, g, lane)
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
    for g in GROUP_SIZES:
        for n, k in ((64, 64), (131, 512), (2304, 3072)):
            w = (mx.random.normal((n, k), dtype=mx.float32) * 0.05).astype(mx.float16)
            qw, sc, bi = mx.quantize(w, group_size=g, bits=8, mode="affine")
            mx.eval(qw, sc, bi)

            for m in BATCH_ROWS:
                x = (mx.random.normal((1, m, k), dtype=mx.float32) * 0.5).astype(mx.float16)
                mx.eval(x)

                # 1) [1, M, K] 0-ULP bit-identical to M==1 QmmVecWordSubgroupF16Q8G{32,64}
                os.environ["MLX_OMARCHY_QMV_Q8_F16_BATCH"] = "1"
                refs = []
                for i in range(m):
                    row = mx.contiguous(x[:, i : i + 1, :])
                    mx.eval(row)
                    refs.append(mx.quantized_matmul(row, qw, sc, bi, True, g, 8, "affine"))
                ref = mx.concatenate(refs, axis=1)
                out = mx.quantized_matmul(x, qw, sc, bi, True, g, 8, "affine")
                mx.eval(ref, out)
                if not bool(mx.array_equal(out, ref).item()):
                    diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                    print(
                        f"FAIL G={g} [1,{m},{k}]@[{n},{k}]: not 0-ULP vs M==1 (max_abs={diff})",
                        file=sys.stderr,
                    )
                    return 1

                # 2) [B, 1, K] 0-ULP bit-identical to [1, B, K] transposed
                xb = mx.contiguous(mx.swapaxes(x, 0, 1))
                mx.eval(xb)
                out_b = mx.quantized_matmul(xb, qw, sc, bi, True, g, 8, "affine")
                mx.eval(out_b)
                if not bool(mx.array_equal(out_b, mx.swapaxes(out, 0, 1)).item()):
                    print(f"FAIL G={g} [{m},1,{k}]@[{n},{k}]: not 0-ULP vs [1,{m},{k}]", file=sys.stderr)
                    return 1

                # 3) Strided x view (8-element aligned gap, bypasses CopyGeneral)
                x_pad = (mx.random.normal((1, m, k + 16), dtype=mx.float32) * 0.5).astype(mx.float16)
                mx.eval(x_pad)
                xs = x_pad[:, :, :k]
                out_s = mx.quantized_matmul(xs, qw, sc, bi, True, g, 8, "affine")
                out_d = mx.quantized_matmul(mx.contiguous(xs), qw, sc, bi, True, g, 8, "affine")
                mx.eval(out_s, out_d)
                if not bool(mx.array_equal(out_s, out_d).item()):
                    print(f"FAIL G={g} strided [1,{m},{k}]@[{n},{k}]: not 0-ULP", file=sys.stderr)
                    return 1

                # 4) Kill switch numerical parity vs fallback
                os.environ["MLX_OMARCHY_QMV_Q8_F16_BATCH"] = "0"
                out_off = mx.quantized_matmul(x, qw, sc, bi, True, g, 8, "affine")
                mx.eval(out_off)
                os.environ.pop("MLX_OMARCHY_QMV_Q8_F16_BATCH", None)
                err = mx.max(mx.abs(out.astype(mx.float32) - out_off.astype(mx.float32))).item()
                if not (isinstance(err, (int, float)) and err <= 0.05):
                    print(f"FAIL G={g} kill-switch [1,{m},{k}]@[{n},{k}]: max_abs={err}", file=sys.stderr)
                    return 1

    # 5) Exact ComputeKernel enum ID dispatch trace & capability-negative check
    #    Fixtures are evaluated on GPU before TRACE_BEGIN so no CPU fallback is
    #    required, and [B,1,K] + strided-[B,1,K] routes are asserted per device.
    kernel_ids = parse_compute_kernel_ids()
    is_apple_gpu = "apple" in str(mx.device_info().get("device_name", "")).lower()
    trace_probe = (
        "import os, sys, mlx.core as mx\n"
        "g = int(os.environ['TRACE_G'])\n"
        "mode = os.environ['TRACE_MODE']\n"
        "w = mx.ones((128, 128), dtype=mx.float16)\n"
        "qw, sc, bi = mx.quantize(w, group_size=g, bits=8, mode='affine')\n"
        "if mode == 'rows2..8':\n"
        "    bases = [mx.ones((1, m, 128), dtype=mx.float16) for m in range(2, 9)]\n"
        "    xs = bases\n"
        "elif mode == 'batch2..8':\n"
        "    bases = [mx.ones((m, 1, 128), dtype=mx.float16) for m in range(2, 9)]\n"
        "    xs = bases\n"
        "elif mode == 'strided':\n"
        "    bases = [mx.ones((1, 4, 144), dtype=mx.float16)]\n"
        "    xs = [bases[0][:, :, :128]]\n"
        "elif mode == 'strided_batch':\n"
        "    bases = [mx.ones((4, 1, 144), dtype=mx.float16)]\n"
        "    xs = [bases[0][:, :, :128]]\n"
        "else:\n"
        "    bases = [mx.ones((1, 4, 128), dtype=mx.float16)]\n"
        "    xs = bases\n"
        "mx.eval(qw, sc, bi, *bases)\n"
        "sys.stderr.write('TRACE_BEGIN\\n')\n"
        "sys.stderr.flush()\n"
        "for x in xs:\n"
        "    mx.eval(mx.quantized_matmul(x, qw, sc, bi, True, g, 8, 'affine'))\n"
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
    for g in GROUP_SIZES:
        expected = [kernel_ids[f"QmmVecQ8G{g}Batch{b}F16"] for b in BATCH_ROWS]
        expected_m1 = kernel_ids[f"QmmVecWordSubgroupF16Q8G{g}"]
        r_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "rows2..8", "MLX_OMARCHY_QMV_Q8_F16_BATCH": "1", "MLX_OMARCHY_QMV_Q8_BATCH": "1"})
        b_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "batch2..8", "MLX_OMARCHY_QMV_Q8_F16_BATCH": "1", "MLX_OMARCHY_QMV_Q8_BATCH": "1"})
        s_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "strided", "MLX_OMARCHY_QMV_Q8_F16_BATCH": "1", "MLX_OMARCHY_QMV_Q8_BATCH": "1"})
        sb_ids = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "strided_batch", "MLX_OMARCHY_QMV_Q8_F16_BATCH": "1", "MLX_OMARCHY_QMV_Q8_BATCH": "1"})
        off_f16 = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "m4", "MLX_OMARCHY_QMV_Q8_F16_BATCH": "0"})
        off_q8 = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "m4", "MLX_OMARCHY_QMV_Q8_BATCH": "0"})
        sg64 = _trace_ids({"TRACE_G": str(g), "TRACE_MODE": "m4", "MLX_OMARCHY_QMV_Q8_F16_BATCH": "1", "MLX_OMARCHY_CAPS_SIM": "subgroup-size-64"})
        if r_ids != expected or s_ids != [expected[2]]:
            print(
                f"FAIL G={g} exact rows/strided trace: expected={expected} rows={r_ids} strided={s_ids}",
                file=sys.stderr,
            )
            return 1
        # Device-specific assertion: Apple GPUs (Honeykrisp/Borealis) dispatch
        # [B,1,K] and strided-[B,1,K] to QmmVecQ8G{32,64}Batch{2..8}F16;
        # non-Apple GPUs (Xe2/B60) keep both on legacy M=1 QmmVecWordSubgroupF16Q8G{32,64}.
        if is_apple_gpu:
            if b_ids != expected or sb_ids != [expected[2]]:
                print(
                    f"FAIL G={g} Apple [B,1,K] trace: expected batch={expected} strided_batch={[expected[2]]}, got batch={b_ids} strided_batch={sb_ids}",
                    file=sys.stderr,
                )
                return 1
            b_tag = f"batch,sb={sb_ids[0]}"
        else:
            if b_ids != [expected_m1] * len(BATCH_ROWS) or not sb_ids or sb_ids[-1] != expected_m1 or any(x in expected for x in sb_ids):
                print(
                    f"FAIL G={g} non-Apple [B,1,K] trace: expected m1={expected_m1} (no batch kernels), got batch={b_ids} strided_batch={sb_ids}",
                    file=sys.stderr,
                )
                return 1
            b_tag = f"m1({expected_m1}),sb={sb_ids}"
        if not off_f16 or not off_q8 or not sg64 or any(x in expected for x in (off_f16[-1], off_q8[-1], sg64[-1])):
            print(
                f"FAIL G={g} fallback trace: expected_not_in={expected} off_f16={off_f16} off_q8={off_q8} sg64={sg64}",
                file=sys.stderr,
            )
            return 1
        summary.append(f"G{g}={expected[0]}..{expected[-1]}(b={b_tag},off={off_f16[-1]},sg64={sg64[-1]})")

    print(f"PASS QmmVecQ8G{{32,64}}Batch{{2..8}}F16 runtime parity ({', '.join(summary)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        QmmVecQ8F16BatchContractTests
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
