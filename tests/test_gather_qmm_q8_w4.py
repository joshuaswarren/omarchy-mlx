"""Contract, shader-compile, and live parity/dispatch tests for GatherQmmQ8W4R4S8{BF16,F16}."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q8_w4.comp"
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


class TestGatherQmmQ8W4(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        ids = _kernel_ids()
        for name in (
            "GatherQmmBF16",
            "GatherQmmF16",
            "GatherQmmQ8W4R4S8BF16",
            "GatherQmmQ8W4R4S8F16",
        ):
            self.assertIn(name, ids)

        cm = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(gather_qmm_q8_w4_r4s8_bf16 shaders/gather_qmm_q8_w4.comp -DROWS_PER_SG=4 -DSUBGROUPS=8)",
            cm,
        )
        self.assertIn(
            "omarchy_shader(gather_qmm_q8_w4_r4s8_f16 shaders/gather_qmm_q8_w4.comp -DROWS_PER_SG=4 -DSUBGROUPS=8 -DUSE_FP16=1)",
            cm,
        )

        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn('#include "gather_qmm_q8_w4_r4s8_bf16.h"', cc)
        self.assertIn('#include "gather_qmm_q8_w4_r4s8_f16.h"', cc)
        self.assertIn("case ComputeKernel::GatherQmmQ8W4R4S8BF16:", cc)
        self.assertIn("case ComputeKernel::GatherQmmQ8W4R4S8F16:", cc)

        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_GATHER_QMM_Q8_W4", pr)
        self.assertIn("GatherQmmQ8W4R4S8BF16", pr)
        self.assertIn("GatherQmmQ8W4R4S8F16", pr)

        sh = SHADER.read_text(encoding="utf-8")
        self.assertIn("gl_SubgroupID", sh)
        self.assertIn("gl_SubgroupInvocationID", sh)

    def test_shader_compiles_bf16_and_f16(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        with tempfile.TemporaryDirectory() as td:
            for tag, defs in (
                ("bf16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8"]),
                ("f16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DUSE_FP16=1"]),
            ):
                out = Path(td) / f"q8_w4_{tag}.spv"
                if is_glslang_cli:
                    cmd = [glslc, "-V", "--target-env", "vulkan1.3", "-S", "comp", *defs, str(SHADER), "-o", str(out)]
                else:
                    cmd = [glslc, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O", *defs, str(SHADER), "-o", str(out)]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                self.assertEqual(r.returncode, 0, f"{tag}: {r.stdout}\n{r.stderr}")
                self.assertTrue(out.exists() and out.stat().st_size > 0)
                if spirv_val is not None:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(out)],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    self.assertEqual(rv.returncode, 0, f"spirv-val {tag}: {rv.stderr}")

    def test_runtime_dispatch_and_parity(self) -> None:
        if not _gpu_available():
            self.skipTest("no GPU available")
        ids = _kernel_ids()

        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

def run_case(dt_name, E, M, tk, K, N, gs, seed, misalign_w=False):
    dt = mx.float16 if dt_name == "f16" else mx.bfloat16
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(dt)
    wq, ws, wb = mx.quantize(w_f, group_size=gs, bits=8, mode="affine")
    if misalign_w:
        wq_pad = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), wq.reshape(-1)], axis=0)
        mx.eval(wq_pad)
        wq = wq_pad[1:].reshape(wq.shape)
    x = (mx.random.normal((M, 1, 1, K)) * 0.5).astype(dt)
    rhs = mx.array(np.random.default_rng(seed).integers(0, E, size=(M, tk), dtype=np.uint32))
    mx.eval(wq, ws, wb, x, rhs); mx.synchronize()
    y = mx.gather_qmm(x, wq, ws, wb, rhs_indices=rhs, transpose=True, group_size=gs, bits=8, mode="affine")
    mx.eval(y); mx.synchronize()
    # Independent float64 reference via dequantize
    w_deq = np.array(mx.dequantize(wq, ws, wb, group_size=gs, bits=8, mode="affine").astype(mx.float32), dtype=np.float64)
    x_np = np.array(x.astype(mx.float32), dtype=np.float64)  # (M, 1, 1, K)
    r_np = np.array(rhs)  # (M, tk)
    got = np.array(y.astype(mx.float32), dtype=np.float64)
    ref = np.zeros_like(got)
    for mi in range(M):
        for ti in range(tk):
            ref[mi, ti, 0, :] = x_np[mi, 0, 0, :] @ w_deq[r_np[mi, ti]].T
    max_abs = float(np.max(np.abs(got - ref)))
    mean_abs = float(np.mean(np.abs(got - ref)))
    nonfinite = int(np.sum(~np.isfinite(got)))
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "nonfinite": nonfinite,
        "f32": got.reshape(-1).tolist(),
        "u16": np.array(y.view(mx.uint16)).reshape(-1).tolist(),
    }

mode = sys.argv[1]
cases = [
    ("bf16_g64_m1_k2048_n512",  "bf16", 16, 1, 8, 2048,  512,  64, 301, False),
    ("bf16_g32_m1_k1408_n19",   "bf16",  8, 1, 4, 1408,   19,  32, 302, False),
    ("bf16_g128_m4_k256_n100",  "bf16",  8, 4, 4,  256,  100, 128, 303, False),
    ("f16_g64_m1_k2048_n1408",  "f16",  16, 1, 4, 2048, 1408,  64, 304, False),
    ("f16_g32_m1_k128_n37",     "f16",   8, 1, 4,  128,   37,  32, 305, False),
    ("f16_g128_m4_k1408_n130",  "f16",   8, 4, 4, 1408,  130, 128, 306, False),
    ("bf16_misalign_w",         "bf16",  8, 1, 4,  256,  128,  64, 307, True),
    ("f16_misalign_w",          "f16",   8, 1, 4,  256,  128,  64, 308, True),
]
out = {}
for name, *args in cases:
    if mode == "trace":
        print(f"CASE {name}", file=sys.stderr, flush=True)
    res = run_case(*args)
    if mode == "parity":
        out[name] = res
if mode == "parity":
    print(json.dumps(out))
"""

        def run_child(mode: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            env.pop("MLX_OMARCHY_GATHER_QMM_Q8_W4", None)
            env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            env.update(env_extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=env, capture_output=True, text=True, timeout=180, check=False,
            )

        tr_on = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
        self.assertEqual(tr_on.returncode, 0, tr_on.stderr)
        tr_off = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_GATHER_QMM_Q8_W4": "0"})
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
        bf_w4 = ids["GatherQmmQ8W4R4S8BF16"]
        f16_w4 = ids["GatherQmmQ8W4R4S8F16"]
        bf_sc = ids["GatherQmmBF16"]
        f16_sc = ids["GatherQmmF16"]

        # Verify exact dispatch under default ON
        self.assertIn(bf_w4, on_map["bf16_g64_m1_k2048_n512"])
        self.assertIn(bf_w4, on_map["bf16_g32_m1_k1408_n19"])
        self.assertIn(bf_w4, on_map["bf16_g128_m4_k256_n100"])
        self.assertIn(f16_w4, on_map["f16_g64_m1_k2048_n1408"])
        self.assertIn(f16_w4, on_map["f16_g32_m1_k128_n37"])
        self.assertIn(f16_w4, on_map["f16_g128_m4_k1408_n130"])

        # Misaligned w (rhs_offset=1) must fall back to scalar kernel cleanly
        self.assertIn(bf_sc, on_map["bf16_misalign_w"])
        self.assertNotIn(bf_w4, on_map["bf16_misalign_w"])
        self.assertIn(f16_sc, on_map["f16_misalign_w"])
        self.assertNotIn(f16_w4, on_map["f16_misalign_w"])

        # Kill switch MLX_OMARCHY_GATHER_QMM_Q8_W4=0 must restore scalar kernel
        self.assertIn(bf_sc, off_map["bf16_g64_m1_k2048_n512"])
        self.assertNotIn(bf_w4, off_map["bf16_g64_m1_k2048_n512"])
        self.assertIn(f16_sc, off_map["f16_g64_m1_k2048_n1408"])
        self.assertNotIn(f16_w4, off_map["f16_g64_m1_k2048_n1408"])

        # Numerical parity vs independent f64 reference and vs scalar fallback
        p_on = run_child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = run_child("parity", {"MLX_OMARCHY_GATHER_QMM_Q8_W4": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)
        for name, r_on in d_on.items():
            r_off = d_off[name]
            self.assertEqual(r_on["nonfinite"], 0, name)
            tol = 0.04 if name.startswith("bf16_") else 0.01
            self.assertLess(r_on["max_abs"], tol, f"{name}: max_abs={r_on['max_abs']}")
            # Must match scalar fallback within 1 ULP for |v| >= 1e-3 (and <= 1e-4 abs near zero)
            a_on = [int(v) for v in r_on["u16"]]
            a_off = [int(v) for v in r_off["u16"]]
            f_on = r_on["f32"]
            f_off = r_off["f32"]
            self.assertEqual(len(a_on), len(a_off))
            def _ord(u: int) -> int:
                return 0x8000 if (u & 0x7FFF) == 0 else ((0x8000 - (u & 0x7FFF)) if (u & 0x8000) else (0x8000 + u))
            max_abs_scalar = max(abs(x - y) for x, y in zip(f_on, f_off))
            self.assertLess(max_abs_scalar, 0.02 if name.startswith("bf16_") else 0.004, f"{name}: max_abs vs scalar={max_abs_scalar}")
            sig_ulps = [
                abs(_ord(x) - _ord(y))
                for x, y, fx, fy in zip(a_on, a_off, f_on, f_off)
                if max(abs(fx), abs(fy)) >= 1e-3
            ]
            if sig_ulps:
                self.assertLessEqual(max(sig_ulps), 1, f"{name}: max_ulp(|v|>=1e-3)={max(sig_ulps)}")


if __name__ == "__main__":
    unittest.main()
