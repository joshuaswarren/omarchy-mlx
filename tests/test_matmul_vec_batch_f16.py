#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, IEEE-754 bit-exact math, and GPU parity tests for
exact-row dense FP16 NT small-batch GEMV for 1 <= M <= 8
(MatmulVecBatch{1..8}F16, shaders/matmul_vec_batch_f16.comp).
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
    REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/matmul_vec_batch_f16.comp"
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


def f16_round_to_f32(v: float) -> float:
    return f32(struct.unpack("<e", struct.pack("<e", v))[0])


def f16_store_u16(v: float) -> int:
    return struct.unpack("<H", struct.pack("<e", v))[0]


def matmul_f16_lane(
    xs_f32: list[list[float]],
    w_f32: list[float],
    lane: int,
) -> list[float]:
    """Exact model of matmul_vec_batch_f16.comp per-lane FMA chain."""
    rows = len(xs_f32)
    k_vecs = len(w_f32) // 4
    accs = [f32(0.0) for _ in range(rows)]
    kv = lane
    while kv < k_vecs:
        base = kv * 4
        w0, w1, w2, w3 = w_f32[base : base + 4]
        for r in range(rows):
            x0, x1, x2, x3 = xs_f32[r][base : base + 4]
            a = f32_fma(w0, x0, accs[r])
            a = f32_fma(w1, x1, a)
            a = f32_fma(w2, x2, a)
            a = f32_fma(w3, x3, a)
            accs[r] = a
        kv += 32
    return accs


class MatmulVecBatchF16ContractTests(unittest.TestCase):
    def test_shader_structure_and_exact_rows(self) -> None:
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        src = SHADER_PATH.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256", src)
        self.assertIn("#ifndef BATCH_ROWS", src)
        self.assertIn("unpackHalf2x16", src)
        self.assertIn("packHalf2x16", src)
        self.assertIn("subgroupAdd", src)
        self.assertNotIn("if (M >=", src)

    def test_cmake_compute_and_primitives_wiring(self) -> None:
        cmake = CMAKE_PATH.read_text(encoding="utf-8")
        compute_h = COMPUTE_H_PATH.read_text(encoding="utf-8")
        compute_cpp = COMPUTE_CPP_PATH.read_text(encoding="utf-8")
        primitives_cpp = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        for b in BATCH_ROWS:
            shader_target = f"matmul_vec_batch{b}_f16"
            enum_name = f"MatmulVecBatch{b}F16"
            self.assertIn(shader_target, cmake)
            self.assertIn(f"-DBATCH_ROWS={b}", cmake)
            self.assertIn(enum_name, compute_h)
            self.assertIn(f'#include "{shader_target}.h"', compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", compute_cpp)
            self.assertIn(f"ComputeKernel::{enum_name}", primitives_cpp)
        self.assertIn("MLX_OMARCHY_MATMUL_VEC_F16_BATCH", primitives_cpp)
        self.assertIn("select_matmul_vec_f16_batch_kernel", primitives_cpp)
        f16_block_start = primitives_cpp.index("const bool f16_vec_batch =")
        f16_block_end = primitives_cpp.index("const bool bf16_vec =", f16_block_start)
        f16_block = primitives_cpp[f16_block_start:f16_block_end]
        self.assertIn("caps.storage_buffer_16bit_access", f16_block)
        self.assertIn("caps.shader_int16", f16_block)
        self.assertIn("hw.storage_buffer_16bit_access", f16_block)
        self.assertIn("hw.shader_int16", f16_block)

    def test_shader_compiles_all_batch_rows_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        self.assertTrue(SHADER_PATH.exists(), f"missing {SHADER_PATH}")
        with tempfile.TemporaryDirectory(prefix="mmf16_spv_") as td:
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

    def test_f16_batch_is_bit_exact_between_m1_and_batch(self) -> None:
        """Proves 0-ULP bit identity between BATCH_ROWS=1 and BATCH_ROWS=2..8."""
        rng = random.Random(20261210)
        for k in (64, 132, 512, 1024):
            w = [f16_round_to_f32(rng.uniform(-1.0, 1.0)) for _ in range(k)]
            xs = [
                [f16_round_to_f32(rng.gauss(0.0, 0.5)) for _ in range(k)]
                for _ in range(8)
            ]
            for lane in (0, 1, 15, 31):
                ref = [matmul_f16_lane([xs[r]], w, lane)[0] for r in range(8)]
                got = matmul_f16_lane(xs, w, lane)
                for r in range(8):
                    self.assertEqual(f32_bits(got[r]), f32_bits(ref[r]))
                    self.assertEqual(f16_store_u16(got[r]), f16_store_u16(ref[r]))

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
    for n, k in ((64, 64), (131, 516), (2304, 3072), (3075, 512)):
        w = (mx.random.normal((n, k), dtype=mx.float32) * 0.05).astype(mx.float16)
        mx.eval(w)

        for m in BATCH_ROWS:
            x = (mx.random.normal((m, k), dtype=mx.float32) * 0.5).astype(mx.float16)
            mx.eval(x)

            os.environ["MLX_OMARCHY_MATMUL_VEC_F16_BATCH"] = "1"
            refs = []
            for i in range(m):
                row = mx.contiguous(x[i : i + 1, :])
                mx.eval(row)
                refs.append(row @ w.T)
            ref = mx.concatenate(refs, axis=0)
            out = x @ w.T
            mx.eval(ref, out)

            if not bool(mx.array_equal(out, ref).item()):
                print(f"FAIL [{m},{k}]@[{n},{k}].T: not 0-ULP vs M==1", file=sys.stderr)
                return 1

            # Strided A and B views (4-element aligned gap)
            x_pad = (mx.random.normal((m, k + 16), dtype=mx.float32) * 0.5).astype(
                mx.float16
            )
            w_pad = (mx.random.normal((n, k + 16), dtype=mx.float32) * 0.05).astype(
                mx.float16
            )
            mx.eval(x_pad, w_pad)
            xs = x_pad[:, :k]
            ws = w_pad[:, :k]
            out_s = xs @ ws.T
            out_d = mx.contiguous(xs) @ mx.contiguous(ws).T
            mx.eval(out_s, out_d)
            if not bool(mx.array_equal(out_s, out_d).item()):
                print(f"FAIL strided [{m},{k}]@[{n},{k}].T: not 0-ULP", file=sys.stderr)
                return 1

            # Kill switch parity vs MatmulF16
            os.environ["MLX_OMARCHY_MATMUL_VEC_F16_BATCH"] = "0"
            out_off = x @ w.T
            mx.eval(out_off)
            os.environ.pop("MLX_OMARCHY_MATMUL_VEC_F16_BATCH", None)
            err = mx.max(
                mx.abs(out.astype(mx.float32) - out_off.astype(mx.float32))
            ).item()
            if not (isinstance(err, (int, float)) and err <= 0.05):
                print(
                    f"FAIL kill-switch [{m},{k}]@[{n},{k}].T: max_abs={err}",
                    file=sys.stderr,
                )
                return 1

    # 3D batched [3, 4, 256] @ [3, 128, 256].T and broadcast [3, 4, 256] @ [128, 256].T
    w3 = (mx.random.normal((3, 128, 256), dtype=mx.float32) * 0.05).astype(mx.float16)
    x3 = (mx.random.normal((3, 4, 256), dtype=mx.float32) * 0.5).astype(mx.float16)
    mx.eval(w3, x3)
    os.environ["MLX_OMARCHY_MATMUL_VEC_F16_BATCH"] = "1"
    y3_on = mx.matmul(x3, mx.swapaxes(w3, -1, -2))
    mx.eval(y3_on)
    y3_m1 = mx.concatenate(
        [mx.matmul(mx.contiguous(x3[:, i : i + 1, :]), mx.swapaxes(w3, -1, -2)) for i in range(4)],
        axis=1,
    )
    mx.eval(y3_m1)
    if not bool(mx.array_equal(y3_on, y3_m1).item()):
        print("FAIL 3D batched F16 matmul: M=4 not 0-ULP vs M=1", file=sys.stderr)
        return 1
    os.environ["MLX_OMARCHY_MATMUL_VEC_F16_BATCH"] = "0"
    y3_off = mx.matmul(x3, mx.swapaxes(w3, -1, -2))
    mx.eval(y3_off)
    os.environ.pop("MLX_OMARCHY_MATMUL_VEC_F16_BATCH", None)
    err3 = mx.max(mx.abs(y3_on.astype(mx.float32) - y3_off.astype(mx.float32))).item()
    if not (isinstance(err3, (int, float)) and err3 <= 0.05):
        print(f"FAIL 3D batched F16 matmul vs fallback: max_abs={err3}", file=sys.stderr)
        return 1

    # Parse exact ComputeKernel enum IDs from compute.h so trace assertions
    # verify exact MatmulVecBatch{1..8}F16 and MatmulF16 fallback IDs.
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
    expected_batch_ids = [kernel_ids[f"MatmulVecBatch{b}F16"] for b in BATCH_ROWS]
    expected_fallback_id = kernel_ids["MatmulF16"]

    # Capability-negative & dispatch-trace checks:
    # (1) Native M=1..8 dispatches exact MatmulVecBatch{1..8}F16 IDs.
    # (2) MLX_OMARCHY_CAPS_SIM=no-shader-int16 strips ONLY shaderInt16 while
    #     keeping storage_buffer_16bit_access enabled -> rc == 0 and exact
    #     MatmulF16 fallback kernel ID.
    # (3) MLX_OMARCHY_MATMUL_VEC_F16_BATCH=0 and MLX_OMARCHY_MATMUL_VEC_BATCH=0
    #     both fall back to exact MatmulF16 kernel ID.
    trace_probe = (
        "import os, mlx.core as mx\n"
        "mode = os.environ['TRACE_MODE']\n"
        "w = mx.ones((128, 128), dtype=mx.float16, stream=mx.cpu)\n"
        "mx.eval(w)\n"
        "if mode == 'batch1..8':\n"
        "    for m in range(1, 9):\n"
        "        x = mx.ones((m, 128), dtype=mx.float16, stream=mx.cpu)\n"
        "        mx.eval(x)\n"
        "        y = x @ w.T\n"
        "        mx.eval(y)\n"
        "        assert abs(float(y[0, 0].item()) - 128.0) < 0.5, y[0, 0].item()\n"
        "else:\n"
        "    x = mx.ones((4, 128), dtype=mx.float16, stream=mx.cpu)\n"
        "    mx.eval(x)\n"
        "    y = x @ w.T\n"
        "    mx.eval(y)\n"
        "    assert abs(float(y[0, 0].item()) - 128.0) < 0.5, y[0, 0].item()\n"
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
        return [
            int(line.split("kernel=")[1].split()[0])
            for line in res.stderr.splitlines()
            if "DISPATCH kernel=" in line and "kernel=0 " not in line
        ]

    on_ids = _trace_ids({"TRACE_MODE": "batch1..8", "MLX_OMARCHY_MATMUL_VEC_F16_BATCH": "1", "MLX_OMARCHY_MATMUL_VEC_BATCH": "1"})
    if on_ids != expected_batch_ids:
        print(f"FAIL expected exact MatmulVecBatch{{1..8}}F16 ids {expected_batch_ids}, got {on_ids}", file=sys.stderr)
        return 1
    no_int16_ids = _trace_ids({"TRACE_MODE": "m4", "MLX_OMARCHY_MATMUL_VEC_F16_BATCH": "1", "MLX_OMARCHY_CAPS_SIM": "no-shader-int16"})
    if no_int16_ids != [expected_fallback_id]:
        print(f"FAIL no-shader-int16 expected exact MatmulF16 id [{expected_fallback_id}], got {no_int16_ids}", file=sys.stderr)
        return 1
    off_f16_ids = _trace_ids({"TRACE_MODE": "m4", "MLX_OMARCHY_MATMUL_VEC_F16_BATCH": "0"})
    off_global_ids = _trace_ids({"TRACE_MODE": "m4", "MLX_OMARCHY_MATMUL_VEC_BATCH": "0"})
    if off_f16_ids != [expected_fallback_id] or off_global_ids != [expected_fallback_id]:
        print(
            f"FAIL disabled fallback expected [{expected_fallback_id}], got f16={off_f16_ids} global={off_global_ids}",
            file=sys.stderr,
        )
        return 1
    print(
        f"PASS MatmulVecBatch{{1..8}}F16 runtime parity "
        f"(batch={on_ids}, no-shader-int16={no_int16_ids[0]}, fallback={off_f16_ids[0]})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        MatmulVecBatchF16ContractTests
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
