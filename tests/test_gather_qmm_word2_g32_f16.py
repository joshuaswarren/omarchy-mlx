"""Contract, shader-compile, and live parity/dispatch tests for GatherQmmWord2 g32 & F16."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_word.comp"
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
    ("bf16_q2_g32",       "bf16",  32, 16, 4, 256, 137),
    ("bf16_q2_g64",       "bf16",  64, 16, 4, 256, 137),
    ("bf16_q2_g128",      "bf16", 128, 16, 4, 256, 137),
    ("f16_q2_g32",        "f16",   32, 16, 4, 256, 137),
    ("f16_q2_g64",        "f16",   64, 16, 4, 256, 137),
    ("f16_q2_g128",       "f16",  128, 16, 4, 256, 137),
    ("bf16_q2_g32_wide",  "bf16",  32, 16, 8, 512, 256),
    ("f16_q2_g32_wide",   "f16",   32, 16, 8, 512, 256),
]

out = {}
for idx, (cname, dt_name, gs, E, tk, K, N) in enumerate(CASES):
    dt = mx.float16 if dt_name == "f16" else mx.bfloat16
    mx.random.seed(610 + idx)
    wf = (mx.random.normal((E, N, K)) * 0.1).astype(dt)
    wq, ws, wb = mx.quantize(wf, group_size=gs, bits=2, mode="affine")
    x = (mx.random.normal((1, 1, 1, K)) * 0.5).astype(dt)
    rhs = mx.array(np.random.default_rng(700 + idx).integers(0, E, size=(1, tk), dtype=np.uint32))
    mx.eval(wq, ws, wb, x, rhs)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}", file=sys.stderr, flush=True)
    y = mx.gather_qmm(x, wq, ws, wb, rhs_indices=rhs, transpose=True, group_size=gs, bits=2, mode="affine")
    mx.eval(y)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}_done", file=sys.stderr, flush=True)
        continue
    yf = np.array(y.astype(mx.float32)).reshape(tk, N)
    u16 = np.array(y.view(mx.uint16)).reshape(-1)
    wd = mx.dequantize(wq, ws, wb, group_size=gs, bits=2, mode="affine", dtype=mx.float32)
    mx.eval(wd)
    xd = np.array(x.astype(mx.float32), dtype=np.float64).reshape(1, K)
    wnp = np.array(wd, dtype=np.float64)
    rhs_np = np.array(rhs).reshape(-1)
    ref = np.einsum("k,tnk->tn", xd[0], wnp[rhs_np])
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


class TestGatherQmmWord2G32F16(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        cmake = CMAKE.read_text()
        ch = COMPUTE_H.read_text()
        cc = COMPUTE_CPP.read_text()
        pr = PRIMITIVES_CPP.read_text()
        self.assertIn("omarchy_shader(gather_qmm_word2_f16 shaders/gather_qmm_word.comp -DBITS2=1 -DUSE_FP16=1)", cmake)
        self.assertIn("GatherQmmWord2F16,", ch)
        self.assertIn('#include "gather_qmm_word2_f16.h"', cc)
        self.assertIn("case ComputeKernel::GatherQmmWord2F16:", cc)
        self.assertIn("GatherQmmWord2F16", pr)
        self.assertIn("group_size == 32u || group_size == 64u || group_size == 128u", pr)

    def test_shader_compiles_bf16_and_f16(self) -> None:
        glslc = shutil.which("glslc")
        spirv_val = shutil.which("spirv-val")
        if glslc is None:
            self.skipTest("glslc not installed")
        with tempfile.TemporaryDirectory() as td:
            for name, extra in (("bf16", []), ("f16", ["-DUSE_FP16=1"])):
                spv = Path(td) / f"gather_qmm_word2_{name}.spv"
                r = subprocess.run(
                    [glslc, "--target-env=vulkan1.3", "-DBITS2=1", *extra, str(SHADER), "-o", str(spv)],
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

    def test_runtime_dispatch_and_parity(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")
        if not mx.metal.is_available() and not getattr(mx, "is_available", lambda _: False)(mx.gpu):
            self.skipTest("no GPU available")
        kmap = _kernel_ids()
        w2_bf16 = kmap["GatherQmmWord2BF16"]
        w2_f16 = kmap["GatherQmmWord2F16"]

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
        tr_off_w2 = parse_trace(run_child("trace", {"MLX_OMARCHY_GATHER_QMM_WORD2": "0"}, trace=True).stderr)
        tr_off_sub = parse_trace(run_child("trace", {"MLX_OMARCHY_GATHER_QMM_SUB": "0"}, trace=True).stderr)

        for cname in (
            "bf16_q2_g32", "bf16_q2_g64", "bf16_q2_g128", "bf16_q2_g32_wide",
            "f16_q2_g32", "f16_q2_g64", "f16_q2_g128", "f16_q2_g32_wide",
        ):
            want = w2_f16 if cname.startswith("f16_") else w2_bf16
            self.assertEqual(tr_on.get(cname, [])[-1:], [want], msg=f"on {cname}: {tr_on.get(cname)}")
            self.assertNotIn(want, tr_off_w2.get(cname, []), msg=f"word2=0 must bypass {cname}")
            self.assertNotIn(want, tr_off_sub.get(cname, []), msg=f"sub=0 must bypass {cname}")

        d_on = json.loads(run_child("eval", {}).stdout)
        d_sub = json.loads(run_child("eval", {"MLX_OMARCHY_GATHER_QMM_WORD2": "0"}).stdout)
        d_scalar = json.loads(run_child("eval", {"MLX_OMARCHY_GATHER_QMM_SUB": "0"}).stdout)

        for cname in d_on:
            self.assertEqual(d_on[cname]["nonfinite"], 0, msg=f"nonfinite on {cname}")
            self.assertEqual(d_sub[cname]["nonfinite"], 0, msg=f"nonfinite on word2=0 {cname}")
            self.assertLess(d_on[cname]["rel_err"], 0.02, msg=f"rel_err on {cname}: {d_on[cname]['rel_err']}")
            self.assertLess(d_sub[cname]["rel_err"], 0.02, msg=f"rel_err on word2=0 {cname}: {d_sub[cname]['rel_err']}")
            max_ulp_sub = max(abs(a - b) for a, b in zip(d_on[cname]["u16"], d_sub[cname]["u16"]))
            max_ulp_sc = max(abs(a - b) for a, b in zip(d_on[cname]["u16"], d_scalar[cname]["u16"]))
            self.assertLessEqual(max_ulp_sub, 1, msg=f"ulp vs sub on {cname}: {max_ulp_sub}")
            self.assertLessEqual(max_ulp_sc, 1, msg=f"ulp vs scalar on {cname}: {max_ulp_sc}")


if __name__ == "__main__":
    unittest.main()
