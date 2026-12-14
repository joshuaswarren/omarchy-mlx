"""Expert-aligned blocks for the coopmat8 affine gather tile.

Contract: with MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT on, the sorted-expert affine
coopmat8 tile dispatches GatherQmmTileAffineCoopmat8Exp{BF16,F16} (per-expert
32-row chunks owned by the window their start falls in, so a chunk never
straddles two experts), and its output
bytes equal the fixed 32-row-block GatherQmmTileAffineCoopmat8{BF16,F16} output
(MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT=0). Both arms force the tile route with
MLX_OMARCHY_GATHER_QMM_COOPMAT8=1.

Runtime cases need a Vulkan device with 8x8x8 bf16/f16 cooperative matrices and
32-lane subgroups. Without one they skip, unless --require-runtime (or
MLX_REQUIRE_RUNTIME=1) is given, which turns the skip into a failure.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_affine_coopmat8.comp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
REQUIRE_RUNTIME = "--require-runtime" in sys.argv or os.environ.get("MLX_REQUIRE_RUNTIME") == "1"
if "--require-runtime" in sys.argv:
    sys.argv.remove("--require-runtime")

# (label, rows, experts, K, N, bits, group_size, dtype, hot_share): one hot expert
# takes hot_share of the rows (many chunks over many windows), the rest spread
# over the others, leaving some experts empty and runs that are not multiples
# of 8 or 32.
CASES = [
    ("q4g64_skew_bf16", 1024, 32, 2048, 512, 4, 64, "bfloat16", 0.4),
    ("q8g64_bf16", 512, 16, 512, 1024, 8, 64, "bfloat16", 0.1),
    ("q4g32_ragged_bf16", 200, 12, 256, 256, 4, 32, "bfloat16", 0.3),
    ("q4g128_f16", 1024, 32, 1024, 512, 4, 128, "float16", 0.25),
    ("q8g32_f16", 300, 7, 512, 256, 8, 32, "float16", 0.5),
]

CHILD = r"""
import hashlib, json, sys
import numpy as np
import mlx.core as mx
label, rows, e, k, n, bits, gs, dt, hot = json.loads(sys.argv[1])
dt = getattr(mx, dt)
mx.random.seed(rows * 31 + e)
x = (mx.random.normal((rows, 1, k)) * 0.5).astype(dt)
w = (mx.random.normal((e, n, k)) * 0.25).astype(dt)
wq, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
rng = np.random.default_rng(rows + e)
n_hot = int(rows * hot)
rest = rng.integers(0, e, size=rows - n_hot)
rest = rest[rest % 3 != 1] if e > 6 else rest  # leave every third expert mostly empty
idx = np.concatenate([np.full(n_hot, e // 2), rest, rng.integers(0, e, size=rows - n_hot - rest.size)])
rhs = mx.array(np.sort(idx.astype(np.uint32)))
y = mx.gather_qmm(x, wq, sc, bi, rhs_indices=rhs, transpose=True, group_size=gs,
                  bits=bits, mode="affine", sorted_indices=True)
mx.eval(y)
assert y.dtype == dt and y.shape == (rows, 1, n), (y.dtype, y.shape)
assert np.isfinite(np.array(y.astype(mx.float32))).all()
print("SHA", hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest())
print("DEV", mx.device_info().get("device_name", ""))
"""


def _kernel_ids():
    src = COMPUTE_H.read_text()
    body = src[src.index("enum class ComputeKernel"):]
    body = body[body.index("{") + 1: body.index("};")]
    names = [t.strip() for line in body.splitlines() for t in line.split("//")[0].split(",")
             if re.match(r"^[A-Za-z_]\w*$", t.strip())]
    return {name: i for i, name in enumerate(names)}


def _run_child(case, expert_env):
    env = dict(os.environ)
    env["MLX_OMARCHY_GATHER_QMM_COOPMAT8"] = "1"
    env["MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT"] = expert_env
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(case)],
        capture_output=True, text=True, timeout=300, env=env, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"{case[0]} expert={expert_env} failed:\n{proc.stdout}\n{proc.stderr[-4000:]}")
    match = re.search(r"^SHA (\w+)$", proc.stdout, re.MULTILINE)
    if match is None:
        raise AssertionError(f"{case[0]} expert={expert_env}: no SHA line:\n{proc.stdout}")
    kernels = [int(m) for m in re.findall(r"DISPATCH kernel=(\d+)", proc.stderr)]
    return match.group(1), kernels


def _runtime_device_admits():
    try:
        import mlx.core as mx

        info = mx.device_info()
    except (ImportError, RuntimeError) as exc:  # no mlx, or no usable GPU backend here
        return False, f"GPU runtime unavailable: {exc}"
    if "subgroup_size" in info and info["subgroup_size"] not in (32,):
        return False, f"subgroup_size={info['subgroup_size']}"
    return True, info.get("device_name", "")


class TestGatherQmmCoopmat8ExpertShader(unittest.TestCase):
    def test_shader_compiles_all_four_builds(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as tmp:
            for defs in ([], ["-DEXPERT_ALIGNED=1"], ["-DUSE_FP16=1"],
                         ["-DUSE_FP16=1", "-DEXPERT_ALIGNED=1"]):
                out = os.path.join(tmp, "k.spv")
                if glslc:
                    cmd = [glslc, "-O", "--target-env=vulkan1.3", *defs, str(SHADER), "-o", out]
                else:
                    cmd = [glslang, "-V", "--target-env", "vulkan1.3", "-S", "comp", *defs,
                           str(SHADER), "-o", out]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
                if proc.returncode != 0 and "bfloat16" in proc.stderr and "-DUSE_FP16=1" not in defs:
                    continue  # this glslang lacks GL_EXT_bfloat16; the f16 builds still compile
                self.assertEqual(proc.returncode, 0, f"{defs}: {proc.stderr}")
                if spirv_val:
                    proc = subprocess.run([spirv_val, "--target-env", "vulkan1.3", out],
                                          capture_output=True, text=True, timeout=120, check=False)
                    self.assertEqual(proc.returncode, 0, f"{defs}: {proc.stderr}")

    def test_kernels_declared_before_count(self):
        ids = _kernel_ids()
        for name in ("GatherQmmTileAffineCoopmat8ExpBF16", "GatherQmmTileAffineCoopmat8ExpF16"):
            self.assertIn(name, ids)
            self.assertLess(ids[name], ids["Count"])


class TestGatherQmmCoopmat8ExpertRuntime(unittest.TestCase):
    def setUp(self):
        ok, why = _runtime_device_admits()
        if not ok:
            if REQUIRE_RUNTIME:
                self.fail(f"--require-runtime: no admitting device ({why})")
            self.skipTest(why)

    def test_expert_blocks_match_fixed_block_bytes(self):
        ids = _kernel_ids()
        fixed = {ids["GatherQmmTileAffineCoopmat8BF16"], ids["GatherQmmTileAffineCoopmat8F16"]}
        expert = {ids["GatherQmmTileAffineCoopmat8ExpBF16"], ids["GatherQmmTileAffineCoopmat8ExpF16"]}
        ran = 0
        for case in CASES:
            with self.subTest(case=case[0]):
                sha_off, k_off = _run_child(case, "0")
                sha_on, k_on = _run_child(case, "1")
                if not (fixed & set(k_off)):
                    # The device does not take the coopmat8 tile route for this case.
                    if REQUIRE_RUNTIME:
                        self.fail(f"{case[0]}: fixed-block coopmat8 tile not dispatched")
                    continue
                self.assertTrue(expert & set(k_on), f"{case[0]}: expert-aligned tile not dispatched")
                self.assertFalse(fixed & set(k_on), f"{case[0]}: fixed-block tile ran with =1")
                self.assertFalse(expert & set(k_off), f"{case[0]}: expert-aligned tile ran with =0")
                self.assertEqual(sha_on, sha_off, f"{case[0]}: output bytes differ")
                ran += 1
        if REQUIRE_RUNTIME:
            self.assertEqual(ran, len(CASES))
        elif ran == 0:
            self.skipTest("device never took the coopmat8 tile route")


if __name__ == "__main__":
    unittest.main()
