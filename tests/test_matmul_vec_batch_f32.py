#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row dense FP32 NT small-batch GEMV for 1 <= M <= 8
(MatmulVecBatch{1..8}F32, shaders/matmul_vec_batch_f32.comp).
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
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/matmul_vec_batch_f32.comp"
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


def matmul_f32_vec4_lane(
    xs_f32: list[list[float]],
    w_f32: list[float],
    lane: int,
) -> list[float]:
    """Exact model of matmul_splitk_vec4_f32.comp & matmul_vec_batch_f32.comp."""
    rows = len(xs_f32)
    k_vecs = len(w_f32) // 4
    accs = [[f32(0.0)] * 4 for _ in range(rows)]
    kv = lane
    while kv < k_vecs:
        base = kv * 4
        b0, b1, b2, b3 = w_f32[base : base + 4]
        for r in range(rows):
            a0, a1, a2, a3 = xs_f32[r][base : base + 4]
            acc = accs[r]
            acc[0] = f32_fma(a0, b0, acc[0])
            acc[1] = f32_fma(a1, b1, acc[1])
            acc[2] = f32_fma(a2, b2, acc[2])
            acc[3] = f32_fma(a3, b3, acc[3])
        kv += 32
    return [f32(f32(acc[0] + acc[1]) + f32(acc[2] + acc[3])) for acc in accs]


class MatmulVecBatchF32ContractTests(unittest.TestCase):
    def test_shader_structure_and_exact_rows(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256", src)
        self.assertIn("#ifndef BATCH_ROWS", src)
        self.assertIn("vec4 values[];", src)
        self.assertIn("subgroupAdd", src)
        self.assertNotIn("if (M >=", src)
        self.assertIn("gl_SubgroupInvocationID", src)
        self.assertIn("gl_SubgroupID", src)
        self.assertNotIn("gl_LocalInvocationID", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for b in BATCH_ROWS:
            shader_target = f"matmul_vec_batch{b}_f32"
            enum_name = f"MatmulVecBatch{b}F32"
            self.assertIn(shader_target, cmake)
            self.assertIn(f"-DBATCH_ROWS={b}", cmake)
            self.assertIn(enum_name, compute_h)
            self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_MATMUL_VEC_F32_BATCH", primitives_cpp)
        self.assertIn("select_matmul_vec_f32_batch_kernel", primitives_cpp)

    def test_shader_compiles_all_batch_rows_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="mmf32_spv_") as td:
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

    def test_f32_vec4_batch_is_bit_exact_with_splitk_m1(self) -> None:
        """Proves 0-ULP bit identity between M=1 vec4 chain and BATCH_ROWS=2..8."""
        rng = random.Random(20261210)
        for k in (512, 516, 1024):
            w = [f32(rng.uniform(-1.0, 1.0)) for _ in range(k)]
            xs = [[f32(rng.gauss(0.0, 0.5)) for _ in range(k)] for _ in range(8)]
            for lane in (0, 1, 15, 31):
                ref = [matmul_f32_vec4_lane([xs[r]], w, lane)[0] for r in range(8)]
                got = matmul_f32_vec4_lane(xs, w, lane)
                for r in range(8):
                    self.assertEqual(f32_bits(got[r]), f32_bits(ref[r]))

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
    # 1) 2D [M, K] @ [N, K].T for M = 2..8: 0-ULP bit-identical to M == 1 (MatmulSplitKVec4F32)
    for n, k in ((515, 512), (2304, 3072), (3075, 1024)):
        w = mx.random.normal((n, k), dtype=mx.float32) * 0.05
        mx.eval(w)
        for m in (2, 3, 4, 5, 6, 7, 8):
            x = mx.random.normal((m, k), dtype=mx.float32) * 0.5
            mx.eval(x)

            os.environ["MLX_OMARCHY_MATMUL_VEC_F32_BATCH"] = "1"
            refs = []
            for i in range(m):
                row = mx.contiguous(x[i : i + 1, :])
                mx.eval(row)
                refs.append(row @ w.T)
            ref = mx.concatenate(refs, axis=0)
            out = x @ w.T
            mx.eval(ref, out)
            if not bool(mx.array_equal(out, ref).item()):
                diff = mx.max(mx.abs(out - ref)).item()
                print(
                    f"FAIL 2D [{m},{k}]@[{n},{k}].T: not 0-ULP vs M==1 (max_abs={diff})",
                    file=sys.stderr,
                )
                return 1

            # Strided A and B views (4-float aligned gap)
            x_pad = mx.random.normal((m, k + 16), dtype=mx.float32) * 0.5
            w_pad = mx.random.normal((n, k + 16), dtype=mx.float32) * 0.05
            mx.eval(x_pad, w_pad)
            xs = x_pad[:, :k]
            ws = w_pad[:, :k]
            out_s = xs @ ws.T
            out_d = mx.contiguous(xs) @ mx.contiguous(ws).T
            mx.eval(out_s, out_d)
            if not bool(mx.array_equal(out_s, out_d).item()):
                print(f"FAIL strided [{m},{k}]@[{n},{k}].T: not 0-ULP", file=sys.stderr)
                return 1

            # Kill switch numerical parity vs MatmulF32 / MatmulRbF32
            os.environ["MLX_OMARCHY_MATMUL_VEC_F32_BATCH"] = "0"
            out_off = x @ w.T
            mx.eval(out_off)
            os.environ.pop("MLX_OMARCHY_MATMUL_VEC_F32_BATCH", None)
            err = mx.max(mx.abs(out - out_off)).item()
            if not (isinstance(err, (int, float)) and err <= 1e-4):
                print(
                    f"FAIL kill-switch [{m},{k}]@[{n},{k}].T: max_abs={err}",
                    file=sys.stderr,
                )
                return 1

    # 2) 3D batched [3, M, 512] @ [3, 515, 512].T for M = 1..8: 0-ULP across M=1..8
    w3 = mx.random.normal((3, 515, 512), dtype=mx.float32) * 0.05
    mx.eval(w3)
    w3t = mx.swapaxes(w3, -1, -2)
    for m in BATCH_ROWS:
        x3 = mx.random.normal((3, m, 512), dtype=mx.float32) * 0.5
        mx.eval(x3)
        os.environ["MLX_OMARCHY_MATMUL_VEC_F32_BATCH"] = "1"
        y3_on = mx.matmul(x3, w3t)
        mx.eval(y3_on)
        y3_m1 = mx.concatenate(
            [mx.matmul(mx.contiguous(x3[:, i : i + 1, :]), w3t) for i in range(m)],
            axis=1,
        )
        mx.eval(y3_m1)
        if not bool(mx.array_equal(y3_on, y3_m1).item()):
            print(f"FAIL 3D batched M={m}: not 0-ULP vs M=1", file=sys.stderr)
            return 1
        os.environ["MLX_OMARCHY_MATMUL_VEC_F32_BATCH"] = "0"
        y3_off = mx.matmul(x3, w3t)
        mx.eval(y3_off)
        os.environ.pop("MLX_OMARCHY_MATMUL_VEC_F32_BATCH", None)
        err3 = mx.max(mx.abs(y3_on - y3_off)).item()
        if not (isinstance(err3, (int, float)) and err3 <= 1e-4):
            print(f"FAIL 3D batched M={m} vs fallback: max_abs={err3}", file=sys.stderr)
            return 1


    # Parse exact ComputeKernel enum IDs from compute.h (ignoring comments and
    # preprocessor directives) so we assert the exact MatmulVecBatch{1..8}F32
    # and MatmulF32 fallback IDs rather than arbitrary consecutive integers.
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
    expected_batch_ids = [kernel_ids[f"MatmulVecBatch{b}F32"] for b in BATCH_ROWS]
    expected_fallback_id = kernel_ids["MatmulF32"]

    trace_probe = (
        "import os, mlx.core as mx\n"
        "mode = os.environ['TRACE_MODE']\n"
        "w = mx.ones((2, 512, 512), dtype=mx.float32)\n"
        "mx.eval(w)\n"
        "wt = mx.swapaxes(w, -1, -2)\n"
        "if mode == 'batch1..8':\n"
        "    for m in range(1, 9):\n"
        "        x = mx.ones((2, m, 512), dtype=mx.float32)\n"
        "        mx.eval(x)\n"
        "        mx.eval(mx.matmul(x, wt))\n"
        "else:\n"
        "    x = mx.ones((2, 4, 512), dtype=mx.float32)\n"
        "    mx.eval(x)\n"
        "    mx.eval(mx.matmul(x, wt))\n"
    )

    def _trace(extra: dict[str, str]) -> list[str]:
        env = dict(os.environ)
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
            raise RuntimeError(f"trace probe failed:\n{res.stderr}")
        return [
            line for line in res.stderr.splitlines()
            if "DISPATCH kernel=" in line and "gz=2" in line
        ]

    on_lines = _trace({"TRACE_MODE": "batch1..8", "MLX_OMARCHY_MATMUL_VEC_F32_BATCH": "1", "MLX_OMARCHY_MATMUL_VEC_BATCH": "1"})
    off_global = _trace({"TRACE_MODE": "m4", "MLX_OMARCHY_MATMUL_VEC_BATCH": "0"})
    off_f32 = _trace({"TRACE_MODE": "m4", "MLX_OMARCHY_MATMUL_VEC_F32_BATCH": "0"})
    if len(on_lines) != 8 or not off_global or not off_f32:
        print(f"FAIL trace lines: on={on_lines} off_global={off_global} off_f32={off_f32}", file=sys.stderr)
        return 1
    on_ids = [int(l.split("kernel=")[1].split()[0]) for l in on_lines]
    off_global_id = int(off_global[-1].split("kernel=")[1].split()[0])
    off_f32_id = int(off_f32[-1].split("kernel=")[1].split()[0])
    if on_ids != expected_batch_ids:
        print(f"FAIL expected exact MatmulVecBatch{{1..8}}F32 ids {expected_batch_ids}, got {on_ids}", file=sys.stderr)
        return 1
    if off_global_id != expected_fallback_id or off_f32_id != expected_fallback_id:
        print(
            f"FAIL expected MatmulF32 fallback id {expected_fallback_id}, got off_global={off_global_id} off_f32={off_f32_id}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS MatmulVecBatch{{1..8}}F32 runtime parity (batch={on_ids}, fallback={off_global_id})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        MatmulVecBatchF32ContractTests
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
