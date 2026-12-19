"""Contract, shader-compile, and live 0-ULP parity tests for RADV GFX1201 Q4 NAX V2 prefill."""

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
BACKEND = ROOT / "overlay/mlx/backend/omarchy"
SHADER = BACKEND / "shaders/qmm_prefill_coopmat16_nax_v2_radv.comp"
COMPUTE_H = BACKEND / "compute.h"
COMPUTE_CPP = BACKEND / "compute.cpp"
POLICY_H = BACKEND / "gather_tile_policy.h"
PRIMITIVES_CPP = BACKEND / "primitives.cpp"
CMAKE = BACKEND / "CMakeLists.txt"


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


class TestQmmPrefillNaxV2Radv(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        self.assertTrue(SHADER.exists())
        src = SHADER.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256) in;", src)
        self.assertIn("const uint SX_STRIDE = TK + 4u;", src)
        self.assertIn("shared float sDrain[2u * MAT * MAT];", src)

        ids = _kernel_ids()
        for name in (
            "QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16",
            "QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16",
        ):
            self.assertIn(name, ids)

        cm = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_f16 "
            "shaders/qmm_prefill_coopmat16_nax_v2_radv.comp -DUSE_FP16=1)",
            cm,
        )
        self.assertIn(
            "omarchy_shader(qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_bf16 "
            "shaders/qmm_prefill_coopmat16_nax_v2_radv.comp)",
            cm,
        )

        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn('#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_f16.h"', cc)
        self.assertIn('#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_bf16.h"', cc)
        self.assertIn("case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16:", cc)
        self.assertIn("case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16:", cc)

        ph = POLICY_H.read_text(encoding="utf-8")
        self.assertIn("qmm_prefill_q4_nax_v2_radv_default_part", ph)

        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16", pr)
        self.assertIn("QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16", pr)
        self.assertIn("coopmat_caps.shader_int16", pr)

    def test_shader_compiles_bf16_and_f16(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        with tempfile.TemporaryDirectory() as td:
            for label, extra in (("bf16", []), ("f16", ["-DUSE_FP16=1"])):
                out = Path(td) / f"radv_q4_{label}.spv"
                if is_glslang_cli:
                    cmd = [
                        glslc, "-V", "--target-env", "vulkan1.3", "-S", "comp",
                        *extra, str(SHADER), "-o", str(out),
                    ]
                else:
                    cmd = [
                        glslc, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O",
                        *extra, str(SHADER), "-o", str(out),
                    ]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(r.returncode, 0, f"{label}: {r.stdout}\n{r.stderr}")
                self.assertTrue(out.exists() and out.stat().st_size > 0)
                if spirv_val is not None:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(out)],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    self.assertEqual(rv.returncode, 0, f"spirv-val {label}: {rv.stderr}")

    @unittest.skipUnless(_gpu_available(), "no GPU available")
    def test_runtime_radv_dispatch_and_0ulp_parity(self) -> None:
        import mlx.core as mx

        dev_name = str(mx.metal.device_info().get("device_name", ""))
        if "RADV GFX1201" not in dev_name:
            self.skipTest(f"not RADV GFX1201 ({dev_name})")

        ids = _kernel_ids()
        radv_bf16 = ids["QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16"]
        radv_f16 = ids["QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16"]
        v1_bf16 = ids["QmmPrefillCoopmat16NaxBF16"]
        v1_f16 = ids["QmmPrefillCoopmat16NaxF16"]

        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

mode = sys.argv[1]
cases = [
    ("bf16_g64_full",  mx.bfloat16, 0, 256, 256, 256, 64, 201),
    ("bf16_g64_edge",  mx.bfloat16, 0, 451, 256, 192, 64, 202),
    ("bf16_g32_k96",   mx.bfloat16, 0, 130,  96, 150, 32, 203),
    ("bf16_g128_b2",   mx.bfloat16, 2, 130, 256, 256, 128, 204),
    ("f16_g64_full",   mx.float16,  0, 256, 256, 256, 64, 205),
    ("f16_g64_edge",   mx.float16,  0, 451, 256, 192, 64, 206),
    ("f16_g32_k96",    mx.float16,  0, 130,  96, 150, 32, 207),
    ("f16_g128_b2",    mx.float16,  2, 130, 256, 256, 128, 208),
]
out = {}
for name, dt, B, M, K, N, gs, seed in cases:
    if mode == "trace":
        print(f"CASE {name}", file=sys.stderr, flush=True)
    mx.random.seed(seed)
    w = (mx.random.normal((N, K)) * 0.05).astype(dt)
    wq, ws, wb = mx.quantize(w, group_size=gs, bits=4, mode="affine")
    shape_x = (M, K) if B == 0 else (B, M, K)
    x = (mx.random.normal(shape_x) * 0.5).astype(dt)
    mx.eval(wq, ws, wb, x); mx.synchronize()
    y = mx.quantized_matmul(x, wq, ws, wb, transpose=True, group_size=gs, bits=4, mode="affine")
    mx.eval(y); mx.synchronize()
    w_deq = np.array(mx.dequantize(wq, ws, wb, group_size=gs, bits=4, mode="affine").astype(mx.float32), dtype=np.float64)
    ref = np.array(x.astype(mx.float32), dtype=np.float64) @ w_deq.T
    got = np.array(y.astype(mx.float32), dtype=np.float64)
    out[name] = {
        "raw": np.array(y.view(mx.uint16)).tolist(),
        "max_abs": float(np.max(np.abs(got - ref))),
    }
if mode == "parity":
    print(json.dumps(out))
"""

        def child(mode: str, extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            for k in (
                "MLX_OMARCHY_NAX_V2",
                "MLX_OMARCHY_QMM_NAX_V2_K64",
                "MLX_OMARCHY_QMM_NAX_V2_PIPE",
                "MLX_OMARCHY_QMM_PREFILL_TILE_M",
                "MLX_OMARCHY_TRACE_DISPATCH",
            ):
                env.pop(k, None)
            env.update(extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=env, capture_output=True, text=True, timeout=180, check=False,
            )

        def parse_trace(stderr: str) -> dict[str, list[int]]:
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

        tr_on = child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
        self.assertEqual(tr_on.returncode, 0, tr_on.stderr)
        on_map = parse_trace(tr_on.stderr)
        for name in ("bf16_g64_full", "bf16_g64_edge", "bf16_g32_k96", "bf16_g128_b2"):
            self.assertIn(radv_bf16, on_map[name], (name, on_map[name]))
        for name in ("f16_g64_full", "f16_g64_edge", "f16_g32_k96", "f16_g128_b2"):
            self.assertIn(radv_f16, on_map[name], (name, on_map[name]))

        tr_off = child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(tr_off.returncode, 0, tr_off.stderr)
        off_map = parse_trace(tr_off.stderr)
        self.assertIn(v1_bf16, off_map["bf16_g64_full"])
        self.assertIn(v1_f16, off_map["f16_g64_full"])

        p_on = child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = child("parity", {"MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)
        for name in d_on:
            self.assertLess(d_on[name]["max_abs"], 0.1, f"{name} ref max_abs={d_on[name]['max_abs']}")
            self.assertEqual(d_on[name]["raw"], d_off[name]["raw"], f"{name}: differed from V1!")


if __name__ == "__main__":
    unittest.main()
