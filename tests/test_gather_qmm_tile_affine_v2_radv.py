"""Contract, shader-compile, and live 0-ULP parity tests for RADV GFX1201 Q4 affine gather_qmm V2."""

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
SHADER = BACKEND / "shaders/gather_qmm_tile_affine_coopmat16_v2_radv.comp"
COMPUTE_H = BACKEND / "compute.h"
COMPUTE_CPP = BACKEND / "compute.cpp"
POLICY_H = BACKEND / "gather_tile_policy.h"
PRIMITIVES_CPP = BACKEND / "primitives.cpp"
FUSED_CHAIN_CPP = BACKEND / "fused_chain.cpp"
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


class TestGatherQmmTileAffineV2Radv(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        self.assertTrue(SHADER.exists())
        src = SHADER.read_text(encoding="utf-8")
        self.assertIn("layout(local_size_x = 256) in;", src)
        self.assertIn("const uint SX_STRIDE = TK + 4u;", src)
        self.assertIn("shared float sDrain[2u * MAT * MAT];", src)
        self.assertIn("precise float f0 = sc * float(bitfieldExtract(ev,  0, 8)) + bi;", src)

        ids = _kernel_ids()
        for name in (
            "GatherQmmTileAffineQ4Coopmat16V2M64K32RadvF16",
            "GatherQmmTileAffineQ4Coopmat16V2M128K32RadvF16",
            "GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16",
            "GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16",
        ):
            self.assertIn(name, ids)
            self.assertLess(ids[name], ids["Count"])

        cm = CMAKE.read_text(encoding="utf-8")
        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        for dt, extra in (("f16", "-DUSE_FP16=1 "), ("bf16", "")):
            for tm in (64, 128):
                stem = f"gather_qmm_tile_affine_q4_coopmat16_v2_m{tm}k32_radv_{dt}"
                self.assertIn(
                    f"omarchy_shader({stem} shaders/gather_qmm_tile_affine_coopmat16_v2_radv.comp {extra}-DTILE_M={tm})",
                    cm,
                )
                self.assertIn(f'#include "{stem}.h"', cc)

        ph = POLICY_H.read_text(encoding="utf-8")
        self.assertIn("gather_qmm_tile_affine_q4_v2_radv_default_part", ph)
        self.assertIn("gather_qmm_tile_coopmat16_affine_min_rows_per_expert", ph)

        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        fc = FUSED_CHAIN_CPP.read_text(encoding="utf-8")
        self.assertIn("gather_qmm_tile_affine_q4_v2_radv_default_part", pr)
        self.assertIn("gather_qmm_tile_coopmat16_affine_min_rows_per_expert", pr)
        self.assertIn("gather_qmm_tile_coopmat16_affine_min_rows_per_expert", fc)

    def test_shader_compiles_all_variants(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        def compile_one(extra: list[str], out: Path) -> subprocess.CompletedProcess[str]:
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
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)

        with tempfile.TemporaryDirectory() as td:
            for label, extra in (
                ("f16_m64", ["-DUSE_FP16=1", "-DTILE_M=64"]),
                ("f16_m128", ["-DUSE_FP16=1", "-DTILE_M=128"]),
                ("bf16_m64", ["-DTILE_M=64"]),
                ("bf16_m128", ["-DTILE_M=128"]),
            ):
                out = Path(td) / f"radv_gqmm_{label}.spv"
                r = compile_one(extra, out)
                if label.startswith("bf16") and r.returncode != 0 and "GL_EXT_bfloat16" in (r.stdout + r.stderr):
                    continue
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

        dev_name = str(mx.device_info().get("device_name", ""))
        if "RADV GFX1201" not in dev_name:
            self.skipTest(f"not RADV GFX1201 ({dev_name})")

        ids = _kernel_ids()
        radv_f16_m64 = ids["GatherQmmTileAffineQ4Coopmat16V2M64K32RadvF16"]
        radv_f16_m128 = ids["GatherQmmTileAffineQ4Coopmat16V2M128K32RadvF16"]
        radv_bf16_m64 = ids["GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16"]
        radv_bf16_m128 = ids["GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16"]
        v1_f16 = ids["GatherQmmTileAffineCoopmat16F16"]
        v1_bf16 = ids["GatherQmmTileAffineCoopmat16BF16"]

        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

def run_case(dt_name, E, rows, K, N, gs, seed, skew=False):
    dt = mx.float16 if dt_name == "f16" else mx.bfloat16
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(dt)
    wq, ws, wb = mx.quantize(w_f, group_size=gs, bits=4, mode="affine")
    x = (mx.random.normal((rows, 1, K)) * 0.5).astype(dt)
    rng = np.random.default_rng(seed)
    if skew:
        # One hot expert with >128 rows, several empty experts, ragged remainder.
        hot = min(rows // 2, 170)
        rest = rng.integers(0, E, size=(rows - hot,), dtype=np.uint32)
        rest = np.where((rest % 3) == 1, 0, rest).astype(np.uint32)
        rhs_np = np.sort(np.concatenate([np.full(hot, E // 2, dtype=np.uint32), rest]))
    else:
        rhs_np = np.sort(rng.integers(0, E, size=(rows,), dtype=np.uint32))
    rhs_i = mx.array(rhs_np)
    mx.eval(wq, ws, wb, x, rhs_i); mx.synchronize()
    y = mx.gather_qmm(
        x, wq, ws, wb,
        rhs_indices=rhs_i,
        transpose=True, group_size=gs, bits=4, mode="affine",
        sorted_indices=True,
    )
    mx.eval(y); mx.synchronize()
    return np.array(y.view(mx.uint16)).tolist()

mode = sys.argv[1]
cases = [
    ("f16_m64_tail",     "f16",  60, 360, 256, 256,  64, 301, False),
    ("f16_m64_skew",     "f16",  16, 400, 256, 192,  64, 302, True),
    ("f16_m64_g32_k96",  "f16",  16, 256,  96, 192,  32, 303, False),
    ("f16_m128_g64",     "f16",   4, 320, 256, 256,  64, 304, True),
    ("f16_m128_g128",    "f16",   4, 320, 256, 256, 128, 305, False),
    ("bf16_m64_tail",    "bf16", 60, 360, 256, 256,  64, 306, False),
    ("bf16_m64_skew",    "bf16", 16, 400, 256, 256,  64, 307, True),
    ("bf16_m64_g32_k96", "bf16", 16, 256,  96, 256,  32, 308, False),
    ("bf16_m128_g64",    "bf16",  4, 320, 256, 256,  64, 309, True),
    ("bf16_m128_g128",   "bf16",  4, 320, 256, 256, 128, 310, False),
]
out = {}
for name, *args in cases:
    if mode == "trace":
        print(f"CASE {name}", file=sys.stderr, flush=True)
    raw = run_case(*args)
    if mode == "parity":
        out[name] = raw
if mode == "parity":
    print(json.dumps(out))
"""

        def child(mode: str, extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            for k in (
                "MLX_OMARCHY_NAX_V2",
                "MLX_OMARCHY_GATHER_AFFINE_V2_TM",
                "MLX_OMARCHY_GATHER_QMM_COOPMAT16",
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
        self.assertIn(radv_f16_m64, on_map["f16_m64_tail"])
        self.assertIn(radv_f16_m64, on_map["f16_m64_skew"])
        self.assertIn(radv_f16_m64, on_map["f16_m64_g32_k96"])
        self.assertIn(radv_f16_m128, on_map["f16_m128_g64"])
        self.assertIn(radv_f16_m128, on_map["f16_m128_g128"])
        self.assertIn(radv_bf16_m64, on_map["bf16_m64_tail"])
        self.assertIn(radv_bf16_m64, on_map["bf16_m64_skew"])
        self.assertIn(radv_bf16_m64, on_map["bf16_m64_g32_k96"])
        self.assertIn(radv_bf16_m128, on_map["bf16_m128_g64"])
        self.assertIn(radv_bf16_m128, on_map["bf16_m128_g128"])

        tr_off = child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(tr_off.returncode, 0, tr_off.stderr)
        off_map = parse_trace(tr_off.stderr)
        self.assertIn(v1_f16, off_map["f16_m64_skew"])
        self.assertIn(v1_bf16, off_map["bf16_m64_skew"])

        p_on = child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = child("parity", {"MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)
        for name in d_on:
            self.assertEqual(d_on[name], d_off[name], f"{name}: RADV V2 differed from V1!")


if __name__ == "__main__":
    unittest.main()
