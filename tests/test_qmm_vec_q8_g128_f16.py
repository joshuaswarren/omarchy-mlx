"""Contract, shader-compile, and live 0-ULP parity/dispatch tests for FP16 Q8 G128 GEMV (M=1..8)."""

from __future__ import annotations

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
QMM_VEC_SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp"
Q8_BATCH_SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_q8_batch.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _kernel_ids() -> dict[str, int]:
    src = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", src, re.DOTALL)
    assert m is not None
    ids: dict[str, int] = {}
    idx = 0
    for line in m.group(1).splitlines():
        clean = line.split("//", 1)[0].strip()
        if not clean:
            continue
        name = clean.split(",", 1)[0].strip()
        if name:
            ids[name] = idx
            idx += 1
    return ids


_RUNTIME_CHILD = r"""
import json, sys
import numpy as np
import mlx.core as mx

mode = sys.argv[1]
mx.random.seed(901)
K, N = 512, 256
wf = (mx.random.normal((N, K)) * 0.1).astype(mx.float16)
wq, ws, wb = mx.quantize(wf, group_size=128, bits=8, mode="affine")
x8 = (mx.random.normal((8, K)) * 0.5).astype(mx.float16)
x_big = (mx.random.normal((4, K + 64)) * 0.5).astype(mx.float16)
xs = x_big[:, :K]
xs_dense = mx.array(np.array(xs))
xb4 = x8[:4].reshape(4, 1, K)
mx.eval(wq, ws, wb, x8, xs, xs_dense, xb4)
mx.synchronize()

out = {}
for m in range(1, 9):
    xm = x8[:m]
    mx.eval(xm)
    if mode == "trace":
        print(f"CASE m{m}", file=sys.stderr, flush=True)
    y = mx.quantized_matmul(xm, wq, ws, wb, transpose=True, group_size=128, bits=8, mode="affine")
    mx.eval(y)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE m{m}_done", file=sys.stderr, flush=True)
        continue
    yf = np.array(y.astype(mx.float32))
    out[f"m{m}"] = {
        "u16": np.array(y.view(mx.uint16)).reshape(m, N).tolist(),
        "nonfinite": int(np.sum(~np.isfinite(yf))),
    }

# Strided M=4 zero-copy check
if mode == "trace":
    print("CASE strided_m4", file=sys.stderr, flush=True)
ys = mx.quantized_matmul(xs, wq, ws, wb, transpose=True, group_size=128, bits=8, mode="affine")
mx.eval(ys)
mx.synchronize()
if mode == "trace":
    print("CASE strided_m4_done", file=sys.stderr, flush=True)
else:
    ys_d = mx.quantized_matmul(xs_dense, wq, ws, wb, transpose=True, group_size=128, bits=8, mode="affine")
    mx.eval(ys_d)
    mx.synchronize()
    out["strided_m4"] = np.array(ys.view(mx.uint16)).reshape(-1).tolist()
    out["strided_m4_dense"] = np.array(ys_d.view(mx.uint16)).reshape(-1).tolist()

# [B=4, 1, K] batched decode check
if mode == "trace":
    print("CASE b4_1_k", file=sys.stderr, flush=True)
yb = mx.quantized_matmul(xb4, wq, ws, wb, transpose=True, group_size=128, bits=8, mode="affine")
mx.eval(yb)
mx.synchronize()
if mode == "trace":
    print("CASE b4_1_k_done", file=sys.stderr, flush=True)
else:
    out["b4_1_k"] = np.array(yb.view(mx.uint16)).reshape(4, N).tolist()
    # Independent float64 reference for M=1..8
    wd = mx.dequantize(wq, ws, wb, group_size=128, bits=8, mode="affine", dtype=mx.float32)
    mx.eval(wd)
    ref8 = np.array(x8.astype(mx.float32), dtype=np.float64) @ np.array(wd, dtype=np.float64).T
    y8f = np.array(mx.quantized_matmul(x8, wq, ws, wb, transpose=True, group_size=128, bits=8, mode="affine").astype(mx.float32), dtype=np.float64)
    out["max_abs_f64"] = float(np.max(np.abs(y8f - ref8)))
    print(json.dumps(out))
"""


class TestQmmVecQ8G128F16(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        cmake = CMAKE.read_text()
        ch = COMPUTE_H.read_text()
        cc = COMPUTE_CPP.read_text()
        pr = PRIMITIVES_CPP.read_text()
        self.assertIn("omarchy_shader(qmm_vec_word_subgroup_f16_q8g128 ", cmake)
        self.assertIn("QmmVecWordSubgroupF16Q8G128,", ch)
        self.assertIn('#include "qmm_vec_word_subgroup_f16_q8g128.h"', cc)
        self.assertIn("case ComputeKernel::QmmVecWordSubgroupF16Q8G128:", cc)
        self.assertIn("QmmVecWordSubgroupF16Q8G128", pr)
        for b in range(2, 9):
            self.assertIn(f"omarchy_shader(qmm_vec_q8_g128_batch{b}_f16 ", cmake)
            self.assertIn(f"QmmVecQ8G128Batch{b}F16,", ch)
            self.assertIn(f'#include "qmm_vec_q8_g128_batch{b}_f16.h"', cc)
            self.assertIn(f"case ComputeKernel::QmmVecQ8G128Batch{b}F16:", cc)
            self.assertIn(f"QmmVecQ8G128Batch{b}F16", pr)

    def test_shaders_compile_all_eight_variants(self) -> None:
        glslc = shutil.which("glslc")
        spirv_val = shutil.which("spirv-val")
        if glslc is None:
            self.skipTest("glslc not installed")
        with tempfile.TemporaryDirectory() as td:
            spv_m1 = Path(td) / "q8_g128_m1_f16.spv"
            r = subprocess.run(
                [
                    glslc,
                    "--target-env=vulkan1.3",
                    "-DUSE_FP16=1",
                    "-DUSE_SUBGROUP=1",
                    "-DQMM_VEC_Q4_WORD=1",
                    "-DROWS_PER_SLOT=2",
                    "-DSLOTS_PER_GROUP=8",
                    "-DQBITS=8",
                    "-DQGROUP=128",
                    "-DQMM_W2=1",
                    str(QMM_VEC_SHADER),
                    "-o",
                    str(spv_m1),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            if spirv_val is not None:
                v = subprocess.run(
                    [spirv_val, "--target-env", "vulkan1.3", str(spv_m1)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(v.returncode, 0, msg=v.stderr)

            for b in range(2, 9):
                spv = Path(td) / f"q8_g128_b{b}_f16.spv"
                rb = subprocess.run(
                    [
                        glslc,
                        "--target-env=vulkan1.3",
                        "-DUSE_FP16=1",
                        "-DQGROUP=128",
                        f"-DBATCH_ROWS={b}",
                        str(Q8_BATCH_SHADER),
                        "-o",
                        str(spv),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(rb.returncode, 0, msg=f"b={b}: {rb.stderr}")
                if spirv_val is not None:
                    vb = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(vb.returncode, 0, msg=f"spirv-val b={b}: {vb.stderr}")

    def test_runtime_dispatch_0ulp_parity_and_strided_x(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")
        if not mx.metal.is_available() and not getattr(mx, "is_available", lambda _d: False)(mx.gpu):
            self.skipTest("no GPU available")
        info = mx.device_info()
        dev_name = str(info.get("device_name", ""))
        is_apple = "Apple" in dev_name
        kmap = _kernel_ids()

        def run_child(mode: str, extra_env: dict[str, str], trace: bool = False) -> subprocess.CompletedProcess[str]:
            env = dict(os.environ)
            env.update(extra_env)
            if trace:
                env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            else:
                env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            return subprocess.run(
                [sys.executable, "-c", _RUNTIME_CHILD, mode],
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )

        def parse_trace(stderr: str) -> dict[str, list[int]]:
            out: dict[str, list[int]] = {}
            cur: str | None = None
            for line in stderr.splitlines():
                if line.startswith("CASE "):
                    cur = line.split()[1]
                    out.setdefault(cur, [])
                elif cur is not None:
                    m = re.search(r"DISPATCH kernel=(\d+)", line)
                    if m:
                        out[cur].append(int(m.group(1)))
            return out

        tr_on = parse_trace(run_child("trace", {}, trace=True).stderr)
        tr_off_b = parse_trace(run_child("trace", {"MLX_OMARCHY_QMV_Q8_F16_BATCH": "0"}, trace=True).stderr)
        tr_off_w = parse_trace(run_child("trace", {"MLX_OMARCHY_QMM_VEC_Q4_WORD": "0"}, trace=True).stderr)

        m1_id = kmap["QmmVecWordSubgroupF16Q8G128"]
        self.assertEqual(tr_on.get("m1"), [m1_id], msg=f"m1 trace: {tr_on.get('m1')}")
        self.assertNotIn(m1_id, tr_off_w.get("m1", []), msg="MLX_OMARCHY_QMM_VEC_Q4_WORD=0 must bypass M=1 word kernel")
        for b in range(2, 9):
            bid = kmap[f"QmmVecQ8G128Batch{b}F16"]
            self.assertEqual(tr_on.get(f"m{b}"), [bid], msg=f"m{b} trace: {tr_on.get(f'm{b}')}")
            self.assertNotIn(bid, tr_off_b.get(f"m{b}", []), msg=f"batch=0 must bypass m{b}")
        b4_id = kmap["QmmVecQ8G128Batch4F16"]
        self.assertEqual(tr_on.get("strided_m4"), [b4_id], msg=f"strided_m4 must zero-copy: {tr_on.get('strided_m4')}")
        expected_b4 = [b4_id] if is_apple else [m1_id]
        self.assertEqual(tr_on.get("b4_1_k"), expected_b4, msg=f"b4_1_k trace ({dev_name}): {tr_on.get('b4_1_k')}")

        d_on = json.loads(run_child("eval", {}).stdout)
        self.assertLess(d_on["max_abs_f64"], 0.02, msg=f"f64 max_abs: {d_on['max_abs_f64']}")
        m1_row0 = d_on["m1"]["u16"][0]
        m8_rows = d_on["m8"]["u16"]
        self.assertEqual(m1_row0, m8_rows[0], msg="M=1 QmmVecWordSubgroupF16Q8G128 must be 0-ULP bit-identical to M=8 row 0")
        for m in range(2, 9):
            self.assertEqual(d_on[f"m{m}"]["nonfinite"], 0)
            self.assertEqual(d_on[f"m{m}"]["u16"], m8_rows[:m], msg=f"M={m} must be 0-ULP row-invariant vs M=8")
        self.assertEqual(d_on["strided_m4"], d_on["strided_m4_dense"], msg="strided_m4 must be 0-ULP identical to dense")
        self.assertEqual(d_on["b4_1_k"], m8_rows[:4], msg="[B=4,1,K] must be 0-ULP identical to [4,K]")


if __name__ == "__main__":
    unittest.main()
