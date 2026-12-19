"""Contract, shader-compile, and live GPU 0-ULP parity/dispatch tests for GatherQmmQ8W4Group4{BF16,F16}."""

from __future__ import annotations

import hashlib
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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q8_w4_group4.comp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(
        r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL
    )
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

        return bool(
            mx.metal.is_available() or mx.default_device().type == mx.DeviceType.gpu
        )
    except (ImportError, RuntimeError):
        return False


class TestGatherQmmQ8W4Group4(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        ids = _kernel_ids()
        for name in (
            "GatherQmmExpertGroup4",
            "GatherQmmQ8W4R4S8BF16",
            "GatherQmmQ8W4R4S8F16",
            "GatherQmmQ8W4Group4BF16",
            "GatherQmmQ8W4Group4F16",
        ):
            self.assertIn(name, ids)

        cm = CMAKE.read_text(encoding="utf-8")
        self.assertIn(
            "omarchy_shader(gather_qmm_q8_w4_group4_bf16 shaders/gather_qmm_q8_w4_group4.comp -DROWS_PER_SG=4 -DSUBGROUPS=8)",
            cm,
        )
        self.assertIn(
            "omarchy_shader(gather_qmm_q8_w4_group4_f16 shaders/gather_qmm_q8_w4_group4.comp -DROWS_PER_SG=4 -DSUBGROUPS=8 -DUSE_FP16=1)",
            cm,
        )

        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        self.assertIn('#include "gather_qmm_q8_w4_group4_bf16.h"', cc)
        self.assertIn('#include "gather_qmm_q8_w4_group4_f16.h"', cc)
        self.assertEqual(cc.count("case ComputeKernel::GatherQmmQ8W4Group4BF16:"), 2)
        self.assertEqual(cc.count("case ComputeKernel::GatherQmmQ8W4Group4F16:"), 2)

        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        self.assertIn("MLX_OMARCHY_GATHER_QMM_Q8_GROUP4", pr)
        self.assertIn("GatherQmmQ8W4Group4BF16", pr)
        self.assertIn("GatherQmmQ8W4Group4F16", pr)
        self.assertIn("VK_SUBGROUP_FEATURE_SHUFFLE_BIT", pr)

        sh = SHADER.read_text(encoding="utf-8")
        self.assertIn("GL_KHR_shader_subgroup_shuffle", sh)
        self.assertIn("lane_sum4_reg", sh)
        self.assertIn("subgroupShuffleXor", sh)

    def test_shader_compiles_bf16_and_f16(self) -> None:
        glsl = shutil.which("glslang") or shutil.which("glslangValidator") or shutil.which("glslc")
        if glsl is None:
            self.skipTest("no glslang/glslc installed")
        ver = subprocess.run(
            [glsl, "--version"], capture_output=True, text=True, timeout=15, check=False
        )
        is_glslang = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        with tempfile.TemporaryDirectory() as td:
            for tag, defs in (
                ("bf16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8"]),
                ("f16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DUSE_FP16=1"]),
            ):
                out = Path(td) / f"q8_g4_{tag}.spv"
                if is_glslang:
                    cmd = [
                        glsl, "-V", "--target-env", "vulkan1.3", "-S", "comp",
                        *defs, str(SHADER), "-o", str(out),
                    ]
                else:
                    cmd = [
                        glsl, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O",
                        *defs, str(SHADER), "-o", str(out),
                    ]
                r = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=60, check=False
                )
                self.assertEqual(r.returncode, 0, f"{tag}: {r.stdout}\n{r.stderr}")
                self.assertTrue(out.exists() and out.stat().st_size > 0)
                if spirv_val is not None:
                    rv = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(out)],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    self.assertEqual(
                        rv.returncode, 0, f"{tag} spirv-val: {rv.stdout}\n{rv.stderr}"
                    )

    def test_live_gpu_parity_and_dispatch(self) -> None:
        if not _gpu_available():
            if "--require-runtime" in sys.argv:
                self.fail("--require-runtime set but no GPU runtime available")
            self.skipTest("no live GPU runtime")

        ids = _kernel_ids()
        probe = r"""
import hashlib, json, os, sys
import mlx.core as mx

def run_cases(enable_g4):
    cases = [
        ("bf16_g64_overlap_64", mx.bfloat16, 64, 512, 160, 8, 8, 16, 101),
        ("bf16_g32_overlap_128", mx.bfloat16, 32, 256, 131, 16, 8, 24, 102),
        ("bf16_g128_all_same_32", mx.bfloat16, 128, 1024, 256, 4, 8, 1, 103),
        ("bf16_g64_unique_32", mx.bfloat16, 64, 512, 96, 4, 8, 32, 104),
        ("f16_g64_overlap_64", mx.float16, 64, 512, 130, 8, 8, 16, 105),
        ("f16_g32_unaligned_k", mx.float16, 32, 96, 67, 4, 4, 4, 106),
        ("bf16_g64_boundary_fallback_8", mx.bfloat16, 64, 512, 64, 1, 8, 8, 107),
    ]
    out = {}
    for name, dt, gs, k, n, m_tok, top_k, pool, seed in cases:
        mx.random.seed(seed)
        x = (mx.random.normal((m_tok, 1, 1, k)) * 0.25).astype(dt)
        w = (mx.random.normal((pool, n, k)) * 0.05).astype(dt)
        qw, qs, qb = mx.quantize(w, group_size=gs, bits=8)
        idx_n = m_tok * top_k
        if pool == idx_n:
            rhs = mx.arange(idx_n, dtype=mx.uint32).reshape(m_tok, top_k)
        else:
            rhs = mx.random.randint(0, pool, (m_tok, top_k)).astype(mx.uint32)
        lhs = mx.repeat(mx.arange(m_tok, dtype=mx.uint32)[:, None], top_k, axis=1)
        mx.eval(x, qw, qs, qb, lhs, rhs)
        y = mx.gather_qmm(
            x, qw, qs, qb, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=8, mode="affine",
        )
        mx.eval(y)
        raw = memoryview(y.view(mx.uint16)).tobytes()
        out[name] = hashlib.sha256(raw).hexdigest()
    return out

print(json.dumps(run_cases(os.environ.get("MLX_OMARCHY_GATHER_QMM_Q8_GROUP4") == "1")))
"""
        env_base = os.environ.copy()
        env_base.pop("MLX_OMARCHY_GATHER_QMM_Q8_GROUP4", None)
        env_base["MLX_OMARCHY_GATHER_QMM_Q8_W4"] = "1"
        r0 = subprocess.run(
            [sys.executable, "-c", probe],
            env=env_base, capture_output=True, text=True, timeout=120, check=True,
        )
        env_g4 = env_base.copy()
        env_g4["MLX_OMARCHY_GATHER_QMM_Q8_GROUP4"] = "1"
        env_g4["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        r1 = subprocess.run(
            [sys.executable, "-c", probe],
            env=env_g4, capture_output=True, text=True, timeout=120, check=True,
        )
        h0 = json.loads(r0.stdout.strip().splitlines()[-1])
        h1 = json.loads(r1.stdout.strip().splitlines()[-1])
        self.assertEqual(h0, h1, f"0-ULP SHA-256 mismatch:\nbase={h0}\ng4={h1}")

        trace = r1.stdout + "\n" + r1.stderr
        for kname in (
            "GatherQmmExpertGroup4",
            "GatherQmmQ8W4Group4BF16",
            "GatherQmmQ8W4Group4F16",
        ):
            kid = ids[kname]
            self.assertTrue(
                kname in trace or f"kernel={kid}" in trace or f"id={kid}" in trace,
                f"Expected {kname} (id={kid}) in dispatch trace",
            )


if __name__ == "__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg != "--require-runtime"])
