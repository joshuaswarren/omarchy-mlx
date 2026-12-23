"""Row-blocked sorted-expert Q4 gather prefill (shaders/gather_qmm_q4_w2_rows.comp).

Contract: with MLX_OMARCHY_GATHER_Q4_ROWS on, sorted-expert affine Q4 group-64
gather_qmm prefill dispatches GatherQmmQ4W2RowsT3C4{BF16,F16} and its output bytes
equal the per-row GatherQmmQ4W2R4S8{BF16,F16} output (MLX_OMARCHY_GATHER_Q4_ROWS=0).

Runtime cases need a Vulkan device that admits the per-row W2 route (32-lane
subgroups, 256-lane workgroups). Without one they skip, unless --require-runtime
(or MLX_REQUIRE_RUNTIME=1) is given, which turns the skip into a failure.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2_rows.comp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
REQUIRE_RUNTIME = "--require-runtime" in sys.argv or os.environ.get("MLX_REQUIRE_RUNTIME") == "1"
if "--require-runtime" in sys.argv:
    sys.argv.remove("--require-runtime")

# (label, rows, experts, K, N, dtype): ragged sorted runs incl. singletons, blocks
# that straddle experts, a tail block shorter than 3 rows, N not a multiple of 32.
# All admitted cases sit at >= 4 rows per expert (the dispatch floor).
CASES = [
    ("gate_k2048_n512", 8 * 61, 64, 2048, 512, "bfloat16"),
    ("down_k512_n2048", 8 * 61, 64, 512, 2048, "bfloat16"),
    ("k1408_n520_tail", 65, 7, 1408, 520, "bfloat16"),
    ("few_experts_long_runs", 200, 3, 1024, 256, "bfloat16"),
    ("gate_k2048_n512_f16", 8 * 61, 64, 2048, 512, "float16"),
    ("k1408_n520_tail_f16", 65, 7, 1408, 520, "float16"),
]
# Below 4 rows per expert the per-row kernel stays, even when forced.
BELOW_FLOOR = ("below_floor", 8 * 61, 256, 2048, 512, "bfloat16")

CHILD = r"""
import hashlib, json, sys
import numpy as np
import mlx.core as mx
label, rows, e, k, n, dt = json.loads(sys.argv[1])
dt = getattr(mx, dt)
mx.random.seed(rows * 31 + e)
x = (mx.random.normal((rows, 1, k)) * 0.5).astype(dt)
w = (mx.random.normal((e, n, k)) * 0.25).astype(dt)
wq, sc, bi = mx.quantize(w, group_size=64, bits=4, mode="affine")
rng = np.random.default_rng(rows + e)
rhs = mx.array(np.sort(rng.integers(0, e, size=rows, dtype=np.uint32)))
y = mx.gather_qmm(x, wq, sc, bi, rhs_indices=rhs, transpose=True, group_size=64,
                  bits=4, mode="affine", sorted_indices=True)
mx.eval(y)
assert y.dtype == dt and y.shape == (rows, 1, n), (y.dtype, y.shape)
yf = np.array(y.astype(mx.float32))
assert np.isfinite(yf).all()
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


def _run_child(case, rows_env):
    env = dict(os.environ)
    env["MLX_OMARCHY_GATHER_Q4_ROWS"] = rows_env
    env["MLX_OMARCHY_GATHER_QMM_COOPMAT8"] = "0"
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    import json

    proc = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(case)],
        capture_output=True, text=True, timeout=300, env=env, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"{case[0]} rows={rows_env} failed:\n{proc.stdout}\n{proc.stderr[-4000:]}")
    match = re.search(r"^SHA (\w+)$", proc.stdout, re.MULTILINE)
    if match is None:
        raise AssertionError(f"{case[0]} rows={rows_env}: no SHA line:\n{proc.stdout}")
    sha = match.group(1)
    kernels = [int(m) for m in re.findall(r"DISPATCH kernel=(\d+)", proc.stderr)]
    return sha, kernels


def _runtime_device_admits():
    try:
        import mlx.core as mx

        info = mx.device_info()
    except (ImportError, RuntimeError) as exc:  # no mlx, or no usable GPU backend here
        return False, f"GPU runtime unavailable: {exc}"
    if "subgroup_size" in info and info["subgroup_size"] not in (32,):
        return False, f"subgroup_size={info['subgroup_size']}"
    return True, info.get("device_name", "")


class TestGatherQmmQ4RowsShader(unittest.TestCase):
    def test_shader_compiles_bf16_and_f16(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as tmp:
            for defs in (["-DTOK=3", "-DCOLS=4"], ["-DTOK=3", "-DCOLS=4", "-DUSE_FP16=1"]):
                out = os.path.join(tmp, "k.spv")
                if glslc:
                    cmd = [glslc, "-O", "--target-env=vulkan1.3", *defs, str(SHADER), "-o", out]
                else:
                    cmd = [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(SHADER), "-o", out]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                if spirv_val:
                    proc = subprocess.run([spirv_val, "--target-env", "vulkan1.3", out],
                                          capture_output=True, text=True, timeout=120, check=False)
                    self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_kernels_declared_before_count(self):
        ids = _kernel_ids()
        for name in ("GatherQmmQ4W2RowsT3C4BF16", "GatherQmmQ4W2RowsT3C4F16"):
            self.assertIn(name, ids)
            self.assertLess(ids[name], ids["Count"])


class TestGatherQmmQ4RowsRuntime(unittest.TestCase):
    def setUp(self):
        ok, why = _runtime_device_admits()
        if not ok:
            if REQUIRE_RUNTIME:
                self.fail(f"--require-runtime: no admitting device ({why})")
            self.skipTest(why)

    def test_rows_kernel_matches_per_row_bytes(self):
        ids = _kernel_ids()
        rows_ids = {ids["GatherQmmQ4W2RowsT3C4BF16"], ids["GatherQmmQ4W2RowsT3C4F16"]}
        per_row_ids = {ids["GatherQmmQ4W2R4S8BF16"], ids["GatherQmmQ4W2R4S8F16"]}
        ran = 0
        for case in CASES:
            with self.subTest(case=case[0]):
                sha_off, k_off = _run_child(case, "0")
                sha_on, k_on = _run_child(case, "1")
                if not (per_row_ids & set(k_off)):
                    # The device does not take the per-row W2 route for this case.
                    if REQUIRE_RUNTIME:
                        self.fail(f"{case[0]}: per-row W2 route not dispatched")
                    continue
                self.assertTrue(rows_ids & set(k_on), f"{case[0]}: rows kernel not dispatched")
                self.assertFalse(rows_ids & set(k_off), f"{case[0]}: rows kernel ran with =0")
                self.assertEqual(sha_on, sha_off, f"{case[0]}: output bytes differ")
                ran += 1
        if REQUIRE_RUNTIME:
            self.assertEqual(ran, len(CASES))
        elif ran == 0:
            self.skipTest("device never took the per-row W2 route")

    def test_below_four_rows_per_expert_keeps_per_row_kernel(self):
        ids = _kernel_ids()
        rows_ids = {ids["GatherQmmQ4W2RowsT3C4BF16"], ids["GatherQmmQ4W2RowsT3C4F16"]}
        per_row_ids = {ids["GatherQmmQ4W2R4S8BF16"], ids["GatherQmmQ4W2R4S8F16"]}
        sha_off, k_off = _run_child(BELOW_FLOOR, "0")
        sha_on, k_on = _run_child(BELOW_FLOOR, "1")
        if not (per_row_ids & set(k_off)):
            if REQUIRE_RUNTIME:
                self.fail("per-row W2 route not dispatched")
            self.skipTest("device does not take the per-row W2 route")
        self.assertFalse(rows_ids & set(k_on), "rows kernel ran below the floor")
        self.assertEqual(sha_on, sha_off)


if __name__ == "__main__":
    unittest.main()
