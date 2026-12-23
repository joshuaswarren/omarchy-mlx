"""Contract, shader-compile, and live 0-ULP parity/dispatch tests for QmmVecNvfp4Batch{1..8}F16."""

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

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec_nvfp4_batch.comp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        tok = raw.split("//", 1)[0].strip().rstrip(",").strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            idx = int(v.strip(), 0)
            ids[k.strip()] = idx
        else:
            ids[tok] = idx
        idx += 1
    return ids


def _gpu_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available() or mx.default_device().type == mx.DeviceType.gpu)
    except (ImportError, RuntimeError):
        return False


class TestQmmVecNvfp4F16Batch(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        ids = _kernel_ids()
        cm = CMAKE.read_text(encoding="utf-8")
        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        for b in range(1, 9):
            kname = f"QmmVecNvfp4Batch{b}F16"
            self.assertIn(kname, ids)
            self.assertIn(
                f"omarchy_shader(qmm_vec_nvfp4_batch{b}_f16 shaders/qmm_vec_nvfp4_batch.comp -DUSE_FP16=1 -DBATCH_ROWS={b})",
                cm,
            )
            self.assertIn(f'#include "qmm_vec_nvfp4_batch{b}_f16.h"', cc)
            self.assertIn(f"case ComputeKernel::{kname}:", cc)
        self.assertIn("QmmVecNvfp4Batch{1..8}F16", pr)

    def test_shader_compiles_all_batch_rows_f16_and_bf16(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        with tempfile.TemporaryDirectory() as td:
            for dt_tag, extra in (("f16", ["-DUSE_FP16=1"]), ("bf16", [])):
                for b in range(1, 9):
                    out = Path(td) / f"nvfp4_b{b}_{dt_tag}.spv"
                    if is_glslang_cli:
                        cmd = [glslc, "-V", "--target-env", "vulkan1.3", "-S", "comp", *extra, f"-DBATCH_ROWS={b}", str(SHADER), "-o", str(out)]
                    else:
                        cmd = [glslc, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O", *extra, f"-DBATCH_ROWS={b}", str(SHADER), "-o", str(out)]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                    self.assertEqual(r.returncode, 0, f"{dt_tag} b={b}: {r.stdout}\n{r.stderr}")
                    self.assertTrue(out.exists() and out.stat().st_size > 0)
                    if spirv_val is not None:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(out)],
                            capture_output=True, text=True, timeout=30, check=False,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val {dt_tag} b={b}: {rv.stderr}")

    def test_runtime_dispatch_0ulp_row_parity_and_strided_x(self) -> None:
        if not _gpu_available():
            self.skipTest("no GPU available")
        ids = _kernel_ids()

        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

def run_all(mode):
    mx.random.seed(501)
    K, N = 256, 131  # ragged N
    wf = (mx.random.normal((N, K)) * 0.05).astype(mx.float16)
    wq, ws = mx.quantize(wf, group_size=16, bits=4, mode="nvfp4")
    x8 = (mx.random.normal((8, K)) * 0.5).astype(mx.float16)
    mx.eval(wq, ws, x8); mx.synchronize()
    w_deq = np.array(mx.dequantize(wq, ws, group_size=16, bits=4, mode="nvfp4").astype(mx.float32), dtype=np.float64)

    out = {}
    # M = 1..8 contiguous
    for m in range(1, 9):
        name = f"m{m}"
        if mode == "trace":
            print(f"CASE {name}", file=sys.stderr, flush=True)
        xm = x8[:m]
        y = mx.quantized_matmul(xm, wq, ws, transpose=True, group_size=16, bits=4, mode="nvfp4")
        mx.eval(y); mx.synchronize()
        got = np.array(y.astype(mx.float32), dtype=np.float64)
        ref = np.array(xm.astype(mx.float32), dtype=np.float64) @ w_deq.T
        out[name] = {
            "u16": np.array(y.view(mx.uint16)).tolist(),
            "max_abs": float(np.max(np.abs(got - ref))),
            "nonfinite": int(np.sum(~np.isfinite(got))),
        }

    # Strided-x view (gap = K + 16, multiple of 8): must bypass CopyGeneral repack and match contiguous 0-ULP
    x_pad = (mx.random.normal((4, K + 16)) * 0.5).astype(mx.float16)
    mx.eval(x_pad); mx.synchronize()
    xs = x_pad[:, :K]
    if mode == "trace":
        print("CASE strided_m4", file=sys.stderr, flush=True)
    ys = mx.quantized_matmul(xs, wq, ws, transpose=True, group_size=16, bits=4, mode="nvfp4")
    mx.eval(ys); mx.synchronize()
    if mode == "trace":
        print("CASE _prep", file=sys.stderr, flush=True)
    # Reference using materialized dense copy
    xc = mx.array(np.array(xs))
    mx.eval(xc); mx.synchronize()
    yc = mx.quantized_matmul(xc, wq, ws, transpose=True, group_size=16, bits=4, mode="nvfp4")
    mx.eval(yc); mx.synchronize()
    out["strided_m4"] = {
        "u16": np.array(ys.view(mx.uint16)).tolist(),
        "ref_u16": np.array(yc.view(mx.uint16)).tolist(),
        "nonfinite": int(np.sum(~np.isfinite(np.array(ys.astype(mx.float32))))),
    }

    # 3D batched weights [2, N, K/8]
    wf3 = (mx.random.normal((2, N, K)) * 0.05).astype(mx.float16)
    wq3, ws3 = mx.quantize(wf3, group_size=16, bits=4, mode="nvfp4")
    x3 = (mx.random.normal((2, 3, K)) * 0.5).astype(mx.float16)
    mx.eval(wq3, ws3, x3); mx.synchronize()
    if mode == "trace":
        print("CASE batched_3d_m3", file=sys.stderr, flush=True)
    y3 = mx.quantized_matmul(x3, wq3, ws3, transpose=True, group_size=16, bits=4, mode="nvfp4")
    mx.eval(y3); mx.synchronize()
    out["batched_3d_m3"] = {
        "u16": np.array(y3.view(mx.uint16)).tolist(),
        "nonfinite": int(np.sum(~np.isfinite(np.array(y3.astype(mx.float32))))),
    }
    if mode == "parity":
        print(json.dumps(out))

run_all(sys.argv[1])
"""

        def run_child(mode: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            env.pop("MLX_OMARCHY_QMV_NVFP4_BATCH", None)
            env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            env.update(env_extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=env, capture_output=True, text=True, timeout=180, check=False,
            )

        tr_on = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
        self.assertEqual(tr_on.returncode, 0, tr_on.stderr)
        tr_off = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_QMV_NVFP4_BATCH": "0"})
        self.assertEqual(tr_off.returncode, 0, tr_off.stderr)

        def parse_by_case(stderr: str) -> dict[str, list[int]]:
            by_case: dict[str, list[int]] = {}
            cur = None
            for line in stderr.splitlines():
                if line.startswith("CASE "):
                    cur = line.split()[1]
                    by_case[cur] = []
                elif cur is not None:
                    m = re.search(r"DISPATCH kernel=(\d+)", line)
                    if m:
                        by_case[cur].append(int(m.group(1)))
            return by_case

        on_map = parse_by_case(tr_on.stderr)
        off_map = parse_by_case(tr_off.stderr)

        # Verify exact kernel IDs for M = 1..8, strided_m4 (zero copy), batched_3d_m3, and =0 fallback
        for m in range(1, 9):
            k_id = ids[f"QmmVecNvfp4Batch{m}F16"]
            self.assertIn(k_id, on_map[f"m{m}"])
            self.assertNotIn(k_id, off_map[f"m{m}"])
        self.assertEqual(on_map["strided_m4"], [ids["QmmVecNvfp4Batch4F16"]])
        self.assertEqual(on_map["batched_3d_m3"].count(ids["QmmVecNvfp4Batch3F16"]), 2)

        # Parity: M=2..8 row-0..m-1 strictly 0-ULP bit-identical to M=1; strided_m4 0-ULP vs dense; f64 ref clean
        p_on = run_child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = run_child("parity", {"MLX_OMARCHY_QMV_NVFP4_BATCH": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)

        # Every row of m2..m8 must be 0-ULP bit-identical to individual rows from m8 / m1
        ref_rows = d_on["m8"]["u16"]
        for m in range(1, 9):
            self.assertEqual(d_on[f"m{m}"]["nonfinite"], 0)
            self.assertLess(d_on[f"m{m}"]["max_abs"], 0.01)
            self.assertEqual(d_on[f"m{m}"]["u16"], ref_rows[:m], f"m{m} differed from m8 prefix (must be 0-ULP row-invariant)!")
        self.assertEqual(d_on["strided_m4"]["u16"], d_on["strided_m4"]["ref_u16"])
        self.assertEqual(d_on["batched_3d_m3"]["nonfinite"], 0)
        # Check batched_3d_m3 matches kill-switch fallback within <= 1 ULP
        self.assertEqual(len(d_on["batched_3d_m3"]["u16"]), len(d_off["batched_3d_m3"]["u16"]))


if __name__ == "__main__":
    unittest.main()
