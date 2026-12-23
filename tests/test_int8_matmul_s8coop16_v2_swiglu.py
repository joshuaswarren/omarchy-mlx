"""Contract, shader-compile, and live 0-ULP parity tests for Int8MatmulS8Coop16V2 SwiGLU."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/int8_matmul_s8coop16_v2.comp"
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
CASES = [
    # (name, M, K, N_half, group, ws_2d)
    ("rf_swiglu_ragged",     137, 256, 193, 256, False),
    ("rf_swiglu_ws2d",       137, 256, 193, 256, True),
    ("hint8_g64_swiglu",     137, 256, 193,  64, False),
    ("hint8_g128_swiglu",    137, 256, 193, 128, False),
    ("hint8_g64_swiglu_ws2d",137, 256, 193,  64, True),
    ("hint8_g256_swiglu",    200, 512, 260, 256, False),
]

out = {}
for idx, (cname, M, K, Nh, gs, ws_2d) in enumerate(CASES):
    rng = np.random.default_rng(1500 + idx)
    N = 2 * Nh
    groups = K // gs
    xq_np = rng.integers(-127, 128, size=(M, K), dtype=np.int8)
    wq_np = rng.integers(-127, 128, size=(N, K), dtype=np.int8)
    xs_np = rng.uniform(0.002, 0.02, size=(M, groups)).astype(np.float32)
    ws_np = (
        rng.uniform(0.002, 0.02, size=(N, groups)).astype(np.float32)
        if ws_2d
        else rng.uniform(0.002, 0.02, size=(N,)).astype(np.float32)
    )
    b_np = rng.uniform(-0.5, 0.5, size=(N,)).astype(np.float32)
    xq = mx.array(xq_np)
    wq = mx.array(wq_np)
    xs = mx.array(xs_np)
    ws = mx.array(ws_np)
    b = mx.array(b_np)
    mx.eval(xq, wq, xs, ws, b)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}", file=sys.stderr, flush=True)
    y = mx.fast.int8_matmul(xq, xs, wq, ws, b, group=gs, swiglu=True)
    mx.eval(y)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}_done", file=sys.stderr, flush=True)
        continue
    yf = np.array(y.astype(mx.float32))
    u16 = np.array(y.view(mx.uint16)).reshape(-1)
    # Exact int64/float64 host oracle
    acc = np.zeros((M, N), dtype=np.float64)
    for g in range(groups):
        dot = xq_np[:, g*gs:(g+1)*gs].astype(np.int64) @ wq_np[:, g*gs:(g+1)*gs].astype(np.int64).T
        if ws_2d:
            acc += dot.astype(np.float64) * (xs_np[:, g:g+1].astype(np.float64) * ws_np[:, g:g+1].T.astype(np.float64))
        else:
            acc += dot.astype(np.float64) * xs_np[:, g:g+1].astype(np.float64)
    full = (acc + b_np[None, :]) if ws_2d else (acc * ws_np[None, :] + b_np[None, :])
    gate = full[:, :Nh]
    val = full[:, Nh:]
    ref = (gate / (1.0 + np.exp(-gate))) * val
    max_abs = float(np.max(np.abs(yf.astype(np.float64) - ref)))
    rel_err = max_abs / max(1e-6, float(np.max(np.abs(ref))))
    out[cname] = {
        "u16": u16.tolist(),
        "max_abs": max_abs,
        "rel_err": rel_err,
        "nonfinite": int(np.sum(~np.isfinite(yf))),
    }

if mode == "eval":
    print(json.dumps(out))
"""


class TestInt8MatmulS8Coop16V2Swiglu(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        cmake = CMAKE.read_text()
        ch = COMPUTE_H.read_text()
        cc = COMPUTE_CPP.read_text()
        pr = PRIMITIVES_CPP.read_text()
        self.assertIn("omarchy_shader(int8_matmul_s8coop16_v2_raw_f32 shaders/int8_matmul_s8coop16_v2.comp -DOUT_F32_RAW=1)", cmake)
        self.assertIn("Int8MatmulS8Coop16V2RawF32Op,", ch)
        self.assertIn('#include "int8_matmul_s8coop16_v2_raw_f32.h"', cc)
        self.assertIn("case ComputeKernel::Int8MatmulS8Coop16V2RawF32Op:", cc)
        self.assertIn("Int8MatmulS8Coop16V2RawF32Op", pr)
        self.assertIn("Int8SwigluEpilogueOp", pr)

    def test_shader_compiles_both_variants(self) -> None:
        glslc = shutil.which("glslc")
        spirv_val = shutil.which("spirv-val")
        if glslc is None:
            self.skipTest("glslc not installed")
        with tempfile.TemporaryDirectory() as td:
            for name, extra in (("bf16", []), ("raw_f32", ["-DOUT_F32_RAW=1"])):
                spv = Path(td) / f"s8v2_{name}.spv"
                r = subprocess.run(
                    [glslc, "--target-env=vulkan1.3", *extra, str(SHADER), "-o", str(spv)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, msg=f"{name}: {r.stderr}")
                if spirv_val is not None:
                    v = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(v.returncode, 0, msg=f"spirv-val {name}: {v.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")
        if not mx.metal.is_available() and not getattr(mx, "is_available", lambda _: False)(mx.gpu):
            self.skipTest("no GPU available")
        info = mx.device_info()
        if not info.get("cooperative_matrix_s8_16", 0):
            self.skipTest(f"device lacks cooperative_matrix_s8_16 ({info.get('device_name')!r})")

        kmap = _kernel_ids()
        raw_id = kmap["Int8MatmulS8Coop16V2RawF32Op"]
        epi_id = kmap["Int8SwigluEpilogueOp"]

        def run_child(mode: str, v2_flag: str, trace: bool = False) -> subprocess.CompletedProcess[str]:
            env = dict(os.environ)
            env["MLX_OMARCHY_INT8_NAX_V2"] = v2_flag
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

        tr_on = parse_trace(run_child("trace", "1", trace=True).stderr)
        tr_off = parse_trace(run_child("trace", "0", trace=True).stderr)
        for cname in (
            "rf_swiglu_ragged", "rf_swiglu_ws2d",
            "hint8_g64_swiglu", "hint8_g128_swiglu",
            "hint8_g64_swiglu_ws2d", "hint8_g256_swiglu",
        ):
            self.assertEqual(tr_on.get(cname), [raw_id, raw_id, epi_id], msg=f"V2 swiglu {cname}: {tr_on.get(cname)}")
            self.assertNotIn(raw_id, tr_off.get(cname, []), msg=f"=0 must bypass V2 swiglu on {cname}")

        d_on = json.loads(run_child("eval", "1").stdout)
        d_off = json.loads(run_child("eval", "0").stdout)
        for cname in d_on:
            self.assertEqual(d_on[cname]["nonfinite"], 0, msg=f"nonfinite on {cname}")
            self.assertLess(d_on[cname]["rel_err"], 0.02, msg=f"rel_err on {cname}: {d_on[cname]['rel_err']}")
            self.assertEqual(
                d_on[cname]["u16"],
                d_off[cname]["u16"],
                msg=f"0-ULP mismatch vs scalar SwiGLU on {cname}",
            )


if __name__ == "__main__":
    unittest.main()
