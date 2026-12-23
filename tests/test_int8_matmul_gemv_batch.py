#!/usr/bin/env python3
"""Contract, SPIR-V compile, and live 0-ULP runtime tests for TurboNAX-adapted
Int8MatmulGemvBatch{1..8}Op (1 <= M <= 8, plain + fused swiglu=True).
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
SHADER = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/int8_matmul_gemv_batch.comp"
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


class TestInt8MatmulGemvBatch(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        self.assertTrue(SHADER.is_file(), f"missing shader {SHADER}")
        cmake_t = CMAKE.read_text()
        ch_t = COMPUTE_H.read_text()
        cc_t = COMPUTE_CPP.read_text()
        pp_t = PRIMITIVES_CPP.read_text()

        self.assertEqual(ch_t.count("  Count,\n};"), 1)
        ids = _kernel_ids()
        for b in range(1, 9):
            kname = f"Int8MatmulGemvBatch{b}Op"
            self.assertIn(kname, ids)
            self.assertLess(ids[kname], ids["Count"])
            self.assertIn(
                f"omarchy_shader(int8_matmul_gemv_batch{b} shaders/int8_matmul_gemv_batch.comp -DBATCH_ROWS={b})",
                cmake_t,
            )
            self.assertIn(f'#include "int8_matmul_gemv_batch{b}.h"', cc_t)
            self.assertIn(f"case ComputeKernel::{kname}:", cc_t)
            self.assertIn(f"int8_matmul_gemv_batch{b}_size", cc_t)
            self.assertIn(f"omarchy::ComputeKernel::{kname}", pp_t)

        self.assertIn("MLX_OMARCHY_INT8_GEMV_BATCH", pp_t)
        self.assertIn('"Int8MatmulGemvBatchOp"', pp_t)
        self.assertIn("davidtai/turbonax", SHADER.read_text())

    def test_shader_compiles_all_batch_rows_and_validates(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory() as td:
            for b in range(1, 9):
                spv = Path(td) / f"b{b}.spv"
                if glslc is not None:
                    p = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", f"-DBATCH_ROWS={b}", str(SHADER), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, f"glslc b={b} failed: {p.stderr}")
                    if spirv_val is not None:
                        v = subprocess.run([spirv_val, "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True, timeout=60, check=False)
                        self.assertEqual(v.returncode, 0, f"spirv-val glslc b={b} failed: {v.stderr}")
                if glslang is not None and b in (1, 4, 8):
                    spv_g = Path(td) / f"b{b}_g.spv"
                    p = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", f"-DBATCH_ROWS={b}", str(SHADER), "-o", str(spv_g)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, f"glslangValidator b={b} failed: {p.stderr}")
                    if spirv_val is not None:
                        v = subprocess.run([spirv_val, "--target-env", "vulkan1.3", str(spv_g)], capture_output=True, text=True, timeout=60, check=False)
                        self.assertEqual(v.returncode, 0, f"spirv-val glslang b={b} failed: {v.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        if not _has_gpu():
            self.skipTest("no GPU available")
        import mlx.core as mx  # type: ignore

        dev_name = str(mx.device_info().get("device_name", ""))
        default_part = ("RADV GFX1201" in dev_name) or ("G14C" in dev_name) or ("BMG" in dev_name)
        ids = _kernel_ids()

        # Run comprehensive 0-ULP parity across M=1..8, all group modes,
        # ws per-channel & per-group, swiglu False & True, K=2304, odd N,
        # and exact kernel-ID trace in fresh subprocesses.
        probe = """
import os, sys, mlx.core as mx
mx.random.seed(1234)
dev = str(mx.device_info().get("device_name", ""))
print("DEV:", dev)

def make_inputs(m, n, k, group, ws_group, swiglu):
    rows_w = 2 * n if swiglu else n
    x = mx.random.randint(-127, 128, (m, k), dtype=mx.int8)
    w = mx.random.randint(-127, 128, (rows_w, k), dtype=mx.int8)
    g = k // group
    xs = mx.random.uniform(0.002, 0.02, (m, g), dtype=mx.float32)
    ws = mx.random.uniform(0.002, 0.02, (rows_w, g) if ws_group else (rows_w,), dtype=mx.float32)
    b = mx.random.uniform(-0.2, 0.2, (rows_w,), dtype=mx.float32)
    mx.eval(x, w, xs, ws, b)
    return x, xs, w, ws, b

cases = [
    # All BATCH_ROWS 1..8 across RF, HINT8-64/128/256/512, plain + swiglu, ws 1D + 2D
    (1, 256, 256, 256, False, False),
    (2, 131, 512, 64, True, False),
    (3, 192, 512, 128, False, True),
    (4, 256, 1024, 256, True, True),
    (5, 131, 1024, 1024, False, False),
    (6, 256, 2304, 2304, True, False),
    (7, 129, 2304, 2304, True, True),
    (8, 256, 2304, 2304, False, True),
    (2, 256, 1024, 512, False, False),
    (4, 256, 2304, 256, True, False),
    (3, 129, 2304, 64, True, True),
    (1, 1, 2304, 128, True, False),
    (1, 1, 2304, 128, True, True),
    (4, 256, 2048, 2048, True, False),
    (8, 256, 1024, 512, True, True),
]

mode = sys.argv[1]
digests = []
for idx, (m, n, k, group, ws_group, swiglu) in enumerate(cases):
    x, xs, w, ws, b = make_inputs(m, n, k, group, ws_group, swiglu)
    y = mx.fast.int8_matmul(x, xs, w, ws, b, group=group, swiglu=swiglu)
    mx.eval(y)
    raw = y.view(mx.uint16).tolist()
    digests.append((idx, m, raw))
if mode == "hash":
    import hashlib, json
    h = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
    print("DIGEST:", h)
elif mode == "trace":
    print("TRACED:", len(digests))
"""
        env_base = os.environ.copy()
        env_base.pop("MLX_OMARCHY_INT8_GEMV_BATCH", None)
        env_base.pop("MLX_OMARCHY_INT8_NAIVE", None)
        env_base.pop("MLX_OMARCHY_TRACE_DISPATCH", None)

        env_naive = env_base.copy()
        env_naive["MLX_OMARCHY_INT8_NAIVE"] = "1"
        p_ref = subprocess.run(
            ["python3", "-c", probe, "hash"],
            env=env_naive,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        ref_hash = next(l for l in p_ref.stdout.splitlines() if l.startswith("DIGEST:"))

        env_new = env_base.copy()
        if not default_part:
            env_new["MLX_OMARCHY_INT8_GEMV_BATCH"] = "1"
        p_new = subprocess.run(
            ["python3", "-c", probe, "hash"],
            env=env_new,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        new_hash = next(l for l in p_new.stdout.splitlines() if l.startswith("DIGEST:"))
        self.assertEqual(new_hash, ref_hash, f"0-ULP mismatch on {dev_name}: new={new_hash} vs naive={ref_hash}")

        # Verify exact dispatch kernel IDs for all 8 BATCH_ROWS (1..8)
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
        tr_out = p_tr.stdout + "\n" + p_tr.stderr
        dispatched = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", tr_out)}
        for b in range(1, 9):
            expected_id = ids[f"Int8MatmulGemvBatch{b}Op"]
            self.assertIn(
                expected_id,
                dispatched,
                f"Expected Int8MatmulGemvBatch{b}Op (id={expected_id}) in trace, got {sorted(dispatched)}",
            )

        # Verify kill switch MLX_OMARCHY_INT8_GEMV_BATCH=0 disables all 8 batch kernels
        env_off = env_base.copy()
        env_off["MLX_OMARCHY_INT8_GEMV_BATCH"] = "0"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        off_out = p_off.stdout + "\n" + p_off.stderr
        dispatched_off = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", off_out)}
        for b in range(1, 9):
            self.assertNotIn(
                ids[f"Int8MatmulGemvBatch{b}Op"],
                dispatched_off,
                f"Kill switch failed: Int8MatmulGemvBatch{b}Op still dispatched",
            )

        # On Apple M2 Max (G14C) default, multi-group M=8 falls back to
        # Int8MatmulF32CoopDirectOp (measured faster at M>4 multi-group), while
        # RADV GFX1201 dispatches Int8MatmulGemvBatch8Op for all M<=8.
        if default_part:
            mg8_probe = (
                "import mlx.core as mx\n"
                "x = mx.zeros((8, 512), dtype=mx.int8)\n"
                "w = mx.zeros((256, 512), dtype=mx.int8)\n"
                "xs = mx.ones((8, 2), dtype=mx.float32)\n"
                "ws = mx.ones((256, 2), dtype=mx.float32)\n"
                "b = mx.zeros((256,), dtype=mx.float32)\n"
                "y = mx.fast.int8_matmul(x, xs, w, ws, b, group=256, swiglu=False)\n"
                "mx.eval(y)\n"
            )
            env_mg8 = env_base.copy()
            env_mg8["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            p_mg8 = subprocess.run(
                ["python3", "-c", mg8_probe],
                env=env_mg8,
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            mg8_ids = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_mg8.stdout + "\n" + p_mg8.stderr)}
            if "G14C" in dev_name:
                self.assertNotIn(ids["Int8MatmulGemvBatch8Op"], mg8_ids)
            elif "RADV GFX1201" in dev_name:
                self.assertIn(ids["Int8MatmulGemvBatch8Op"], mg8_ids)


if __name__ == "__main__":
    unittest.main()
