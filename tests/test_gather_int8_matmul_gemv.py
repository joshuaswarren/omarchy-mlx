#!/usr/bin/env python3
"""Contract, SPIR-V compile, and live 0-ULP runtime tests for TurboNAX-adapted
GatherInt8MatmulGemvOp (fast::GatherInt8Matmul decode & small-batch MoE GEMV).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHADER = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/gather_int8_matmul_gemv.comp"
CMAKE = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel(?:\s*:\s*\w+)?\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        name = line.rstrip(",").strip()
        if not name:
            continue
        ids[name] = idx
        idx += 1
    return ids


def _has_gpu() -> bool:
    try:
        import mlx.core as mx  # type: ignore

        return mx.default_device().type == mx.gpu
    except (ImportError, RuntimeError):
        return False


class TestGatherInt8MatmulGemv(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader {SHADER}")
        cmake_t = CMAKE.read_text()
        ch_t = COMPUTE_H.read_text()
        cc_t = COMPUTE_CPP.read_text()
        pp_t = PRIMITIVES_CPP.read_text()

        self.assertEqual(ch_t.count("  Count,\n};"), 1)
        ids = _kernel_ids()
        self.assertIn("GatherInt8MatmulGemvOp", ids)
        self.assertLess(ids["GatherInt8MatmulGemvOp"], ids["Count"])
        self.assertIn(
            "omarchy_shader(gather_int8_matmul_gemv shaders/gather_int8_matmul_gemv.comp)",
            cmake_t,
        )
        self.assertIn('#include "gather_int8_matmul_gemv.h"', cc_t)
        self.assertIn("case ComputeKernel::GatherInt8MatmulGemvOp:", cc_t)
        self.assertIn("gather_int8_matmul_gemv_size", cc_t)
        self.assertIn("omarchy::ComputeKernel::GatherInt8MatmulGemvOp", pp_t)
        self.assertIn("MLX_OMARCHY_GATHER_INT8_GEMV", pp_t)
        self.assertIn('"GatherInt8MatmulGemvOp"', pp_t)
        self.assertIn("davidtai/turbonax", SHADER.read_text())

    def test_shader_compiles_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory() as td:
            if glslc is not None:
                spv = Path(td) / "ggemv.spv"
                p = subprocess.run(
                    [glslc, "-O", "--target-env=vulkan1.3", str(SHADER), "-o", str(spv)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(p.returncode, 0, f"glslc failed: {p.stderr}")
                if spirv_val is not None:
                    v = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(v.returncode, 0, f"spirv-val glslc failed: {v.stderr}")
            if glslang is not None:
                spv_g = Path(td) / "ggemv_g.spv"
                p = subprocess.run(
                    [glslang, "-V", "--target-env", "vulkan1.3", str(SHADER), "-o", str(spv_g)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(p.returncode, 0, f"glslangValidator failed: {p.stderr}")
                if spirv_val is not None:
                    v = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv_g)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(v.returncode, 0, f"spirv-val glslang failed: {v.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        if not _has_gpu():
            self.skipTest("no GPU available")
        import mlx.core as mx  # type: ignore

        dev_name = str(mx.device_info().get("device_name", ""))
        default_part = ("RADV GFX1201" in dev_name) or ("G14C" in dev_name) or ("BMG" in dev_name)
        ids = _kernel_ids()

        probe = """
import hashlib, json, sys, mlx.core as mx
mx.random.seed(2026)

cases = [
    # (rows, E, N, K, group, ws_group)
    (1, 8, 256, 256, 256, False),
    (4, 16, 131, 512, 64, True),
    (8, 32, 256, 1024, 128, False),
    (8, 32, 256, 2304, 256, True),
    (16, 16, 129, 1024, 512, True),
    (16, 16, 256, 2304, 2304, False),
    (32, 16, 256, 512, 128, True),
    (4, 8, 1, 2304, 256, True),
]

mode = sys.argv[1]
digests = []
for idx, (rows, e, n, k, group, ws_group) in enumerate(cases):
    x = mx.random.randint(-127, 128, (rows, k), dtype=mx.int8)
    w = mx.random.randint(-127, 128, (e, n, k), dtype=mx.int8)
    g = k // group
    xs = mx.random.uniform(0.002, 0.02, (rows, g), dtype=mx.float32)
    ws = mx.random.uniform(0.002, 0.02, (e, n, g) if ws_group else (e, n), dtype=mx.float32)
    # Sorted expert indices with both singleton runs and duplicate runs
    rhs_idx = mx.sort(mx.random.randint(0, e, (rows,), dtype=mx.uint32))
    mx.eval(x, w, xs, ws, rhs_idx)
    y = mx.fast.gather_int8_matmul(x, xs, w, ws, rhs_idx, group=group)
    mx.eval(y)
    digests.append((idx, y.view(mx.uint16).tolist()))

if mode == "hash":
    print("DIGEST:", hashlib.sha256(json.dumps(digests).encode()).hexdigest())
else:
    print("TRACED:", len(digests))
"""
        env_base = os.environ.copy()
        for k in ("MLX_OMARCHY_GATHER_INT8_GEMV", "MLX_OMARCHY_TRACE_DISPATCH"):
            env_base.pop(k, None)

        env_old = env_base.copy()
        env_old["MLX_OMARCHY_GATHER_INT8_GEMV"] = "0"
        p_old = subprocess.run(
            ["python3", "-c", probe, "hash"],
            env=env_old,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        old_hash = next(l for l in p_old.stdout.splitlines() if l.startswith("DIGEST:"))

        env_new = env_base.copy()
        if not default_part:
            env_new["MLX_OMARCHY_GATHER_INT8_GEMV"] = "1"
        p_new = subprocess.run(
            ["python3", "-c", probe, "hash"],
            env=env_new,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        new_hash = next(l for l in p_new.stdout.splitlines() if l.startswith("DIGEST:"))
        self.assertEqual(new_hash, old_hash, f"0-ULP mismatch on {dev_name}: new={new_hash} vs old={old_hash}")

        # Verify GatherInt8MatmulGemvOp exact kernel ID dispatched
        env_tr = env_new.copy()
        env_tr["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_tr = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_tr,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        dispatched = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_tr.stdout + "\n" + p_tr.stderr)}
        self.assertIn(ids["GatherInt8MatmulGemvOp"], dispatched)

        # Verify kill switch disables GatherInt8MatmulGemvOp
        env_off = env_old.copy()
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        dispatched_off = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_off.stdout + "\n" + p_off.stderr)}
        self.assertNotIn(ids["GatherInt8MatmulGemvOp"], dispatched_off)


if __name__ == "__main__":
    unittest.main()
