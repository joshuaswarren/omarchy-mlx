"""Contract, shader-compile, and live parity/dispatch tests for FP16 NAX V2 M128K32 QMM prefill."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp"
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


class TestQmmPrefillNaxV2F16(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        ids = _kernel_ids()
        for name in (
            "QmmPrefillCoopmat16NaxF16",
            "QmmPrefillQ4Coopmat16NaxV2M128K32F16",
            "QmmPrefillQ8Coopmat16NaxV2M128K32F16",
        ):
            self.assertIn(name, ids)

        cm = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16 "
            "shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp -DUSE_FP16=1 -DQMM_BITS=4 -DTILE_M=128 -DTILE_K=32)",
            cm,
        )
        self.assertIn(
            "omarchy_shader(qmm_prefill_q8_coopmat16_nax_v2_m128k32_f16 "
            "shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp -DUSE_FP16=1 -DQMM_BITS=8 -DTILE_M=128 -DTILE_K=32)",
            cm,
        )

        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn('#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16.h"', cc)
        self.assertIn('#include "qmm_prefill_q8_coopmat16_nax_v2_m128k32_f16.h"', cc)
        self.assertIn("case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32F16:", cc)
        self.assertIn("case ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32F16:", cc)

        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("QmmPrefillCoopmat16NaxV2F16", pr)
        self.assertIn("QmmPrefillQ4Coopmat16NaxV2M128K32F16", pr)
        self.assertIn("QmmPrefillQ8Coopmat16NaxV2M128K32F16", pr)

    def test_shader_compiles_f16_q4_and_q8(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        with tempfile.TemporaryDirectory() as td:
            for bits in (4, 8):
                out = Path(td) / f"v2_q{bits}_f16.spv"
                if is_glslang_cli:
                    cmd = [
                        glslc, "-V", "--target-env", "vulkan1.3", "-S", "comp",
                        "-DUSE_FP16=1", f"-DQMM_BITS={bits}", "-DTILE_M=128", "-DTILE_K=32",
                        str(SHADER), "-o", str(out),
                    ]
                else:
                    cmd = [
                        glslc, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O",
                        "-DUSE_FP16=1", f"-DQMM_BITS={bits}", "-DTILE_M=128", "-DTILE_K=32",
                        str(SHADER), "-o", str(out),
                    ]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(r.returncode, 0, f"bits={bits}: {r.stdout}\n{r.stderr}")
                self.assertTrue(out.exists() and out.stat().st_size > 0)
                if spirv_val is not None:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(out)],
                        capture_output=True, text=True, timeout=30,
                        check=False,
                    )
                    self.assertEqual(rv.returncode, 0, f"spirv-val bits={bits}: {rv.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        if not _gpu_available():
            self.skipTest("no GPU available")
        ids = _kernel_ids()
        v1_id = ids["QmmPrefillCoopmat16NaxF16"]
        v2_q4_ids = {
            ids["QmmPrefillQ4Coopmat16NaxV2M128K32F16"],
            ids["QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16"],
        }
        v2_q8_id = ids["QmmPrefillQ8Coopmat16NaxV2M128K32F16"]

        probe = r"""
import json, os, sys
import numpy as np
import mlx.core as mx

def run_case(B, M, K, N, bits, gs, seed, misalign_w=False):
    mx.random.seed(seed)
    w_f = (mx.random.normal((N, K)) * 0.05).astype(mx.float16)
    wq, ws, wb = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
    if misalign_w:
        wq_pad = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), wq.reshape(-1)], axis=0)
        mx.eval(wq_pad)
        wq = wq_pad[1:].reshape(wq.shape)
    shape_x = (M, K) if B == 0 else (B, M, K)
    x = (mx.random.normal(shape_x) * 0.5).astype(mx.float16)
    mx.eval(wq, ws, wb, x); mx.synchronize()
    y = mx.quantized_matmul(x, wq, ws, wb, transpose=True, group_size=gs, bits=bits, mode="affine")
    mx.eval(y); mx.synchronize()
    # Independent f64 dequant reference
    w_deq = np.array(mx.dequantize(wq, ws, wb, group_size=gs, bits=bits, mode="affine").astype(mx.float32), dtype=np.float64)
    x_np = np.array(x.astype(mx.float32), dtype=np.float64)
    ref = x_np @ w_deq.T
    got = np.array(y.astype(mx.float32), dtype=np.float64)
    max_abs = float(np.max(np.abs(got - ref)))
    raw_u16 = np.array(y.view(mx.uint16)).tolist()
    return raw_u16, max_abs

mode = sys.argv[1]
cases = [
    ("q4_g64_m257_n192", 0, 257, 256, 192, 4, 64, 101, False),
    ("q4_g32_m129_n256", 0, 129, 128, 256, 4, 32, 102, False),
    ("q4_g128_m65_n512", 0, 65, 256, 512, 4, 128, 103, False),
    ("q4_g128_b2_m129_n131", 2, 129, 384, 131, 4, 128, 110, False),
    ("q8_g64_m257_n192", 0, 257, 256, 192, 8, 64, 104, False),
    ("q8_g32_m129_n256", 0, 129, 128, 256, 8, 32, 105, False),
    ("q8_g128_m65_n512", 0, 65, 256, 512, 8, 128, 106, False),
    ("q4_batched_b2_m130", 2, 130, 128, 128, 4, 64, 107, False),
    ("q8_batched_b2_m130", 2, 130, 128, 128, 8, 64, 108, False),
    ("q4_misalign_w", 0, 128, 128, 128, 4, 64, 109, True),
]
out = {}
for name, *args in cases:
    if mode == "trace" and not name.startswith(("q4_", "q8_g64_m257_n192")):
        continue
    if mode == "trace":
        print(f"CASE {name}", file=sys.stderr, flush=True)
    raw, ma = run_case(*args)
    out[name] = {"raw": raw, "max_abs": ma}
if mode == "parity":
    print(json.dumps(out))
"""

        def run_child(mode: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            env.pop("MLX_OMARCHY_NAX_V2", None)
            env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            env.update(env_extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=env, capture_output=True, text=True, timeout=120,
                check=False,
            )

        # Trace default vs NAX_V2=0
        tr_on = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
        self.assertEqual(tr_on.returncode, 0, tr_on.stderr)
        tr_off = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(tr_off.returncode, 0, tr_off.stderr)

        def parse_by_case(stdout_stderr: str) -> dict[str, list[int]]:
            by_case: dict[str, list[int]] = {}
            cur = None
            for line in stdout_stderr.splitlines():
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
        if v1_id not in off_map.get("q4_g64_m257_n192", []):
            self.skipTest("device does not reach QmmPrefillCoopmat16NaxF16")

        for name in (
            "q4_g32_m129_n256",
            "q4_g64_m257_n192",
            "q4_g128_m65_n512",
            "q4_g128_b2_m129_n131",
        ):
            self.assertTrue(any(kid in v2_q4_ids for kid in on_map[name]), (name, on_map[name]))
        self.assertIn(v2_q8_id, on_map["q8_g64_m257_n192"])
        # Misaligned w (rhs_offset=1) must fall back cleanly to V1 (never dispatch V2 with unaligned uvec2 reads)
        self.assertIn(v1_id, on_map["q4_misalign_w"])
        self.assertFalse(
            any(kid in v2_q4_ids for kid in on_map["q4_misalign_w"]),
            on_map["q4_misalign_w"],
        )
        # Kill switch MLX_OMARCHY_NAX_V2=0 must fall back to V1 for both Q4 and Q8
        self.assertIn(v1_id, off_map["q4_g64_m257_n192"])
        self.assertIn(v1_id, off_map["q8_g64_m257_n192"])
        self.assertFalse(
            any(kid in v2_q4_ids for kid in off_map["q4_g64_m257_n192"]),
            off_map["q4_g64_m257_n192"],
        )
        self.assertNotIn(v2_q8_id, off_map["q8_g64_m257_n192"])

        # Full 0-ULP parity between V2 (default) and V1 (NAX_V2=0) + f64 reference
        p_on = run_child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = run_child("parity", {"MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)
        for name in d_on:
            self.assertLess(d_on[name]["max_abs"], 0.05, f"{name} ref max_abs={d_on[name]['max_abs']}")
            self.assertEqual(d_on[name]["raw"], d_off[name]["raw"], f"{name} V2 vs V1 differed!")


if __name__ == "__main__":
    unittest.main()
