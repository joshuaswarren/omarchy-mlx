"""Contract, shader-compile, and live 0-ULP parity/dispatch tests for QmmPrefill FP NAX V2."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_fp_coopmat16_nax_v2.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"

VARIANTS = (
    ("nvfp4", 0, "bf16", "QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16"),
    ("mxfp4", 1, "bf16", "QmmPrefillMxfp4Coopmat16NaxV2M128K32BF16"),
    ("mxfp8", 2, "bf16", "QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16"),
    ("nvfp4", 0, "f16", "QmmPrefillNvfp4Coopmat16NaxV2M128K32F16"),
    ("mxfp4", 1, "f16", "QmmPrefillMxfp4Coopmat16NaxV2M128K32F16"),
    ("mxfp8", 2, "f16", "QmmPrefillMxfp8Coopmat16NaxV2M128K32F16"),
)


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
import json, os, sys
import numpy as np
import mlx.core as mx

mode = sys.argv[1]
results = {}
CASES = [
    ("nvfp4_bf16_ragged", "bf16", 4, 16, "nvfp4", (1, 137, 256, 193), 1.0),
    ("mxfp4_bf16_ragged", "bf16", 4, 32, "mxfp4", (1, 137, 256, 193), 1.0),
    ("mxfp8_bf16_ragged", "bf16", 8, 32, "mxfp8", (1, 137, 256, 193), 1.0),
    ("nvfp4_f16_ragged",  "f16",  4, 16, "nvfp4", (1, 137, 256, 193), 1.0),
    ("mxfp4_f16_ragged",  "f16",  4, 32, "mxfp4", (1, 137, 256, 193), 1.0),
    ("mxfp8_f16_ragged",  "f16",  8, 32, "mxfp8", (1, 137, 256, 193), 1.0),
    ("nvfp4_bf16_m19",    "bf16", 4, 16, "nvfp4", (1, 19,  128, 256), 1.0),
    ("mxfp4_f16_3d",      "f16",  4, 32, "mxfp4", (2, 70,  128, 160), 1.0),
    ("mxfp8_bf16_3d",     "bf16", 8, 32, "mxfp8", (2, 70,  128, 160), 1.0),
    # Large weight scale (>65504) exercises deferred fp32 e8m0 scaling in F16 MXFP4/MXFP8.
    ("mxfp4_f16_bigscale","f16",  4, 32, "mxfp4", (1, 128, 128, 128), 32000.0),
    ("mxfp8_f16_bigscale","f16",  8, 32, "mxfp8", (1, 128, 128, 128), 32000.0),
]

for idx, (cname, dt_name, bits, gs, qm, (B, M, K, N), w_scale) in enumerate(CASES):
    dt = mx.float16 if dt_name == "f16" else mx.bfloat16
    mx.random.seed(700 + idx)
    wf = (mx.random.normal((B, N, K) if B > 1 else (N, K)) * 0.25).astype(dt)
    if w_scale != 1.0:
        # Quantize in fp32 so e8m0 scale reaches >65504 (overflows f16 if pre-scaled).
        wf32 = (mx.random.normal((N, K)) * w_scale).astype(mx.float32)
        wq, ws = mx.quantize(wf32, group_size=gs, bits=bits, mode=qm)
        x = (mx.random.normal((M, K)) * (1.0 / w_scale) * 0.1).astype(dt)
    else:
        wq, ws = mx.quantize(wf, group_size=gs, bits=bits, mode=qm)
        x = (mx.random.normal((B, M, K) if B > 1 else (M, K)) * 0.5).astype(dt)
    mx.eval(wq, ws, x)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}", file=sys.stderr, flush=True)
    y = mx.quantized_matmul(x, wq, ws, transpose=True, group_size=gs, bits=bits, mode=qm)
    mx.eval(y)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}_done", file=sys.stderr, flush=True)
        continue
    yf = np.array(y.astype(mx.float32))
    u16 = np.array(y.view(mx.uint16)).reshape(-1)
    # Independent float64 reference via dequantize
    wd = mx.dequantize(wq, ws, group_size=gs, bits=bits, mode=qm, dtype=mx.float32)
    mx.eval(wd)
    xd = np.array(x.astype(mx.float32), dtype=np.float64)
    w_np = np.array(wd, dtype=np.float64)
    if B > 1:
        ref = np.matmul(xd, np.swapaxes(w_np, -1, -2))
    else:
        ref = xd @ w_np.T
    max_abs = float(np.max(np.abs(yf.astype(np.float64) - ref)))
    rel_err = max_abs / max(1e-6, float(np.max(np.abs(ref))))
    results[cname] = {
        "u16": u16.tolist(),
        "max_abs": max_abs,
        "rel_err": rel_err,
        "nonfinite": int(np.sum(~np.isfinite(yf))),
    }

if mode == "eval":
    print(json.dumps(results))
"""


class TestQmmPrefillFpNaxV2(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        cmake = CMAKE.read_text()
        ch = COMPUTE_H.read_text()
        cc = COMPUTE_CPP.read_text()
        pr = PRIMITIVES_CPP.read_text()
        for fmt, fp_id, dt, kname in VARIANTS:
            target = f"qmm_prefill_{fmt}_coopmat16_nax_v2_m128k32_{dt}"
            self.assertIn(f"omarchy_shader({target} ", cmake)
            self.assertIn(f"-DFP_FORMAT={fp_id}", cmake)
            self.assertIn(f"{kname},", ch)
            self.assertIn(f'#include "{target}.h"', cc)
            self.assertIn(f"case ComputeKernel::{kname}:", cc)
            self.assertIn(kname, pr)
        self.assertIn("MLX_OMARCHY_QMM_FP_NAX_V2", pr)
        self.assertIn('"QmmPrefillFpCoopmat16NaxV2BF16"', pr)
        self.assertIn('"QmmPrefillFpCoopmat16NaxV2F16"', pr)

    def test_shader_compiles_all_six_variants(self) -> None:
        glslc = shutil.which("glslc")
        spirv_val = shutil.which("spirv-val")
        if glslc is None:
            self.skipTest("glslc not installed")
        with tempfile.TemporaryDirectory() as td:
            for fmt, fp_id, dt, _ in VARIANTS:
                spv = Path(td) / f"fp_v2_{fmt}_{dt}.spv"
                cmd = [glslc, "--target-env=vulkan1.3", f"-DFP_FORMAT={fp_id}"]
                if dt == "f16":
                    cmd.append("-DUSE_FP16=1")
                cmd += [str(SHADER), "-o", str(spv)]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                if r.returncode != 0 and dt == "bf16" and "GL_EXT_bfloat16" in (r.stderr + r.stdout):
                    self.skipTest("glslc lacks GL_EXT_bfloat16")
                self.assertEqual(r.returncode, 0, msg=f"{fmt}_{dt}: {r.stderr}")
                if spirv_val is not None:
                    v = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(v.returncode, 0, msg=f"spirv-val {fmt}_{dt}: {v.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")
        if not mx.metal.is_available() and not getattr(mx, "is_available", lambda _d: False)(mx.gpu):
            self.skipTest("no GPU available")
        info = mx.device_info()
        dev_name = str(info.get("device_name", ""))
        if "RADV GFX1201" not in dev_name and "G17C" not in dev_name:
            self.skipTest(f"coopmat16 FP NAX V2 requires RADV GFX1201 or G17C (got {dev_name!r})")

        kmap = _kernel_ids()
        env_on = dict(os.environ)
        env_on["MLX_OMARCHY_QMM_FP_NAX_V2"] = "1"
        env_off = dict(os.environ)
        env_off["MLX_OMARCHY_QMM_FP_NAX_V2"] = "0"

        def run_child(mode: str, env: dict[str, str], trace: bool = False) -> subprocess.CompletedProcess[str]:
            e = dict(env)
            if trace:
                e["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
            else:
                e.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            return subprocess.run(
                [sys.executable, "-c", _RUNTIME_CHILD, mode],
                env=e,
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

        tr_on = parse_trace(run_child("trace", env_on, trace=True).stderr)
        tr_off = parse_trace(run_child("trace", env_off, trace=True).stderr)

        expected_v2 = {
            "nvfp4_bf16_ragged": kmap["QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16"],
            "mxfp4_bf16_ragged": kmap["QmmPrefillMxfp4Coopmat16NaxV2M128K32BF16"],
            "mxfp8_bf16_ragged": kmap["QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16"],
            "nvfp4_f16_ragged": kmap["QmmPrefillNvfp4Coopmat16NaxV2M128K32F16"],
            "mxfp4_f16_ragged": kmap["QmmPrefillMxfp4Coopmat16NaxV2M128K32F16"],
            "mxfp8_f16_ragged": kmap["QmmPrefillMxfp8Coopmat16NaxV2M128K32F16"],
            "nvfp4_bf16_m19": kmap["QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16"],
            "mxfp4_f16_3d": kmap["QmmPrefillMxfp4Coopmat16NaxV2M128K32F16"],
            "mxfp8_bf16_3d": kmap["QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16"],
            "mxfp4_f16_bigscale": kmap["QmmPrefillMxfp4Coopmat16NaxV2M128K32F16"],
            "mxfp8_f16_bigscale": kmap["QmmPrefillMxfp8Coopmat16NaxV2M128K32F16"],
        }
        v1_bf16 = kmap["QmmPrefillFpCoopmat16NaxBF16"]
        v1_f16 = kmap["QmmPrefillFpCoopmat16NaxF16"]
        for cname, kid in expected_v2.items():
            n_slices = 2 if cname.endswith("_3d") else 1
            self.assertEqual(tr_on.get(cname), [kid] * n_slices, msg=f"V2 dispatch {cname}: {tr_on.get(cname)}")
            v1_id = v1_f16 if "_f16_" in cname else v1_bf16
            self.assertEqual(tr_off.get(cname), [v1_id] * n_slices, msg=f"V1 fallback {cname}: {tr_off.get(cname)}")

        d_on = json.loads(run_child("eval", env_on).stdout)
        d_off = json.loads(run_child("eval", env_off).stdout)
        for cname in expected_v2:
            self.assertEqual(d_on[cname]["nonfinite"], 0, msg=f"nonfinite on {cname}")
            self.assertLess(d_on[cname]["rel_err"], 0.02, msg=f"rel_err on {cname}: {d_on[cname]['rel_err']}")
            self.assertEqual(
                d_on[cname]["u16"],
                d_off[cname]["u16"],
                msg=f"0-ULP mismatch vs V1 on {cname}",
            )


if __name__ == "__main__":
    unittest.main()
