"""Contract, shader-compile, and live 0-ULP parity/dispatch tests for V2 sorted-expert affine coopmat16 gather_qmm."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_affine_coopmat16_v2.comp"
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


class TestGatherQmmTileAffineV2(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        ids = _kernel_ids()
        names = (
            "GatherQmmTileAffineCoopmat16F16",
            "GatherQmmTileAffineCoopmat16BF16",
            "GatherQmmTileAffineQ4Coopmat16V2M64K32F16",
            "GatherQmmTileAffineQ8Coopmat16V2M64K32F16",
            "GatherQmmTileAffineQ4Coopmat16V2M128K32F16",
            "GatherQmmTileAffineQ8Coopmat16V2M128K32F16",
            "GatherQmmTileAffineQ4Coopmat16V2M64K32BF16",
            "GatherQmmTileAffineQ8Coopmat16V2M64K32BF16",
            "GatherQmmTileAffineQ4Coopmat16V2M128K32BF16",
            "GatherQmmTileAffineQ8Coopmat16V2M128K32BF16",
        )
        for name in names:
            self.assertIn(name, ids)

        cm = CMAKE.read_text(encoding="utf-8")
        cc = COMPUTE_CPP.read_text(encoding="utf-8")
        pr = PRIMITIVES_CPP.read_text(encoding="utf-8")
        for dt in ("f16", "bf16"):
            for bits in (4, 8):
                for tm in (64, 128):
                    stem = f"gather_qmm_tile_affine_q{bits}_coopmat16_v2_m{tm}k32_{dt}"
                    self.assertIn(f"omarchy_shader({stem} ", cm)
                    self.assertIn(f'#include "{stem}.h"', cc)
        self.assertIn("GatherQmmTileAffineCoopmat16V2F16", pr)
        self.assertIn("GatherQmmTileAffineCoopmat16V2BF16", pr)
        sh_src = SHADER.read_text(encoding="utf-8")
        self.assertIn("precise float wv = sc * float(q) + bi;", sh_src)

    def test_shader_compiles_all_variants(self) -> None:
        glslc = shutil.which("glslc")
        if glslc is None:
            self.skipTest("glslc not installed")
        ver = subprocess.run([glslc, "--version"], capture_output=True, text=True, timeout=15, check=False)
        is_glslang_cli = "Glslang Version:" in (ver.stdout + ver.stderr)
        spirv_val = shutil.which("spirv-val")

        def compile_one(extra_defs: list[str], out: Path) -> subprocess.CompletedProcess[str]:
            if is_glslang_cli:
                cmd = [glslc, "-V", "--target-env", "vulkan1.3", "-S", "comp", *extra_defs, str(SHADER), "-o", str(out)]
            else:
                cmd = [glslc, "-fshader-stage=compute", "--target-env=vulkan1.3", "-O", *extra_defs, str(SHADER), "-o", str(out)]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)

        with tempfile.TemporaryDirectory() as td:
            # F16 variants must always compile and validate.
            for bits in (4, 8):
                for tm in (64, 128):
                    out = Path(td) / f"f16_q{bits}_m{tm}.spv"
                    r = compile_one(["-DUSE_FP16=1", f"-DQMM_BITS={bits}", f"-DTILE_M={tm}", "-DTILE_K=32"], out)
                    self.assertEqual(r.returncode, 0, f"f16 q{bits} m{tm}: {r.stdout}\n{r.stderr}")
                    if spirv_val is not None:
                        rv = subprocess.run([spirv_val, "--target-env", "vulkan1.3", str(out)], capture_output=True, text=True, timeout=30, check=False)
                        self.assertEqual(rv.returncode, 0, f"spirv-val f16 q{bits} m{tm}: {rv.stderr}")
            # BF16 variants: skip cleanly if compiler lacks GL_EXT_bfloat16.
            bf_probe = Path(td) / "bf16_q4_m64.spv"
            r0 = compile_one(["-DQMM_BITS=4", "-DTILE_M=64", "-DTILE_K=32"], bf_probe)
            if r0.returncode != 0 and "GL_EXT_bfloat16" in (r0.stdout + r0.stderr):
                self.skipTest("glslc lacks GL_EXT_bfloat16")
            self.assertEqual(r0.returncode, 0, f"bf16 q4 m64: {r0.stdout}\n{r0.stderr}")
            for bits, tm in ((4, 128), (8, 64), (8, 128)):
                out = Path(td) / f"bf16_q{bits}_m{tm}.spv"
                r = compile_one([f"-DQMM_BITS={bits}", f"-DTILE_M={tm}", "-DTILE_K=32"], out)
                self.assertEqual(r.returncode, 0, f"bf16 q{bits} m{tm}: {r.stdout}\n{r.stderr}")
                if spirv_val is not None:
                    rv = subprocess.run([spirv_val, "--target-env", "vulkan1.3", str(out)], capture_output=True, text=True, timeout=30, check=False)
                    self.assertEqual(rv.returncode, 0, f"spirv-val bf16 q{bits} m{tm}: {rv.stderr}")

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        if not _gpu_available():
            self.skipTest("no GPU available")
        ids = _kernel_ids()

        probe = r"""
import json, sys
import numpy as np
import mlx.core as mx

def run_case(dt_name, E, rows, K, N, bits, gs, seed, misalign_w=False):
    dt = mx.float16 if dt_name == "f16" else mx.bfloat16
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(dt)
    wq, ws, wb = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
    if misalign_w:
        wq_pad = mx.concatenate([mx.zeros((1,), dtype=mx.uint32), wq.reshape(-1)], axis=0)
        mx.eval(wq_pad)
        wq = wq_pad[1:].reshape(wq.shape)
    x = (mx.random.normal((rows, 1, K)) * 0.5).astype(dt)
    # Build sorted expert assignments with varied run lengths (including ragged boundaries)
    rhs_np = np.sort(np.random.default_rng(seed).integers(0, E, size=(rows,), dtype=np.uint32))
    rhs_i = mx.array(rhs_np)
    mx.eval(wq, ws, wb, x, rhs_i); mx.synchronize()
    y = mx.gather_qmm(
        x, wq, ws, wb,
        rhs_indices=rhs_i,
        transpose=True, group_size=gs, bits=bits, mode="affine",
        sorted_indices=True,
    )
    mx.eval(y); mx.synchronize()
    return np.array(y.view(mx.uint16)).tolist()

mode = sys.argv[1]
cases = [
    ("f16_q4_g64_m64_ragged",  "f16", 16, 256, 256, 192, 4,  64, 201, False),
    ("f16_q4_g32_m128",        "f16",  4, 256, 128, 256, 4,  32, 202, False),
    ("f16_q8_g128_m64",        "f16", 16, 256, 256, 256, 8, 128, 203, False),
    ("f16_q8_g64_m128",        "f16",  4, 256, 128, 256, 8,  64, 204, False),
    ("f16_q4_misalign_w",      "f16",  4, 256, 128, 128, 4,  64, 205, True),
    ("bf16_q4_g64_m64",        "bf16", 16, 256, 256, 256, 4,  64, 206, False),
    ("bf16_q4_g32_m128",       "bf16",  4, 256, 128, 256, 4,  32, 207, False),
    ("bf16_q8_g64_m64",        "bf16", 16, 256, 256, 256, 8,  64, 208, False),
    ("bf16_q8_g128_m128",      "bf16",  4, 256, 256, 256, 8, 128, 209, False),
    # G17C prefill chunk regime (256 tokens x top-8 over 256 experts): ~8 rows per expert, the lowest
    # the tile route admits, so a 64-row window's ~8 runs spread over 8 workgroups.
    ("bf16_q4_g64_m64_8rows",  "bf16", 256, 2048, 256, 256, 4, 64, 210, False),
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

        def run_child(mode: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
            env = os.environ.copy()
            for k in ("MLX_OMARCHY_NAX_V2", "MLX_OMARCHY_GATHER_AFFINE_V2_TM", "MLX_OMARCHY_GATHER_V2_SLOTS",
                      "MLX_OMARCHY_TRACE_DISPATCH"):
                env.pop(k, None)
            env.update(env_extra)
            return subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=env, capture_output=True, text=True, timeout=180, check=False,
            )

        tr_on = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1"})
        self.assertEqual(tr_on.returncode, 0, tr_on.stderr)
        tr_off = run_child("trace", {"MLX_OMARCHY_TRACE_DISPATCH": "1", "MLX_OMARCHY_NAX_V2": "0"})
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
        v1_f16 = ids["GatherQmmTileAffineCoopmat16F16"]
        if v1_f16 not in off_map.get("f16_q4_g64_m64_ragged", []):
            self.skipTest("device does not reach GatherQmmTileAffineCoopmat16F16")

        # Verify exact V2 dispatch for F16 Q4/Q8 M64 & M128, plus V1 fallback on misalign & NAX_V2=0
        f16_q4_m64_ids = {
            ids["GatherQmmTileAffineQ4Coopmat16V2M64K32F16"],
            ids["GatherQmmTileAffineQ4Coopmat16V2M64K32RadvF16"],
        }
        f16_q4_m128_ids = {
            ids["GatherQmmTileAffineQ4Coopmat16V2M128K32F16"],
            ids["GatherQmmTileAffineQ4Coopmat16V2M128K32RadvF16"],
        }
        self.assertTrue(
            any(k in f16_q4_m64_ids for k in on_map["f16_q4_g64_m64_ragged"]),
            on_map["f16_q4_g64_m64_ragged"],
        )
        self.assertTrue(
            any(k in f16_q4_m128_ids for k in on_map["f16_q4_g32_m128"]),
            on_map["f16_q4_g32_m128"],
        )
        self.assertIn(ids["GatherQmmTileAffineQ8Coopmat16V2M64K32F16"], on_map["f16_q8_g128_m64"])
        self.assertIn(ids["GatherQmmTileAffineQ8Coopmat16V2M128K32F16"], on_map["f16_q8_g64_m128"])
        self.assertIn(v1_f16, on_map["f16_q4_misalign_w"])
        self.assertFalse(
            any(k in (f16_q4_m64_ids | f16_q4_m128_ids) for k in on_map["f16_q4_misalign_w"]),
            on_map["f16_q4_misalign_w"],
        )
        self.assertIn(v1_f16, off_map["f16_q4_g64_m64_ragged"])
        self.assertIn(v1_f16, off_map["f16_q8_g64_m128"])

        # Verify BF16 V2 dispatch when device supports BF16 coopmat16
        v1_bf16 = ids["GatherQmmTileAffineCoopmat16BF16"]
        if v1_bf16 in off_map.get("bf16_q4_g64_m64", []):
            bf16_q4_m64_ids = {
                ids["GatherQmmTileAffineQ4Coopmat16V2M64K32BF16"],
                ids["GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16"],
            }
            bf16_q4_m128_ids = {
                ids["GatherQmmTileAffineQ4Coopmat16V2M128K32BF16"],
                ids["GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16"],
            }
            self.assertTrue(
                any(k in bf16_q4_m64_ids for k in on_map["bf16_q4_g64_m64"]),
                on_map["bf16_q4_g64_m64"],
            )
            self.assertTrue(
                any(k in bf16_q4_m128_ids for k in on_map["bf16_q4_g32_m128"]),
                on_map["bf16_q4_g32_m128"],
            )
            self.assertIn(ids["GatherQmmTileAffineQ8Coopmat16V2M64K32BF16"], on_map["bf16_q8_g64_m64"])
            self.assertIn(ids["GatherQmmTileAffineQ8Coopmat16V2M128K32BF16"], on_map["bf16_q8_g128_m128"])
            self.assertTrue(
                any(k in bf16_q4_m64_ids for k in on_map["bf16_q4_g64_m64_8rows"]),
                on_map["bf16_q4_g64_m64_8rows"],
            )

        # 0-ULP bit-exact parity between V2 (default) and V1 (NAX_V2=0) across every case
        p_on = run_child("parity", {})
        self.assertEqual(p_on.returncode, 0, p_on.stderr)
        p_off = run_child("parity", {"MLX_OMARCHY_NAX_V2": "0"})
        self.assertEqual(p_off.returncode, 0, p_off.stderr)
        d_on = json.loads(p_on.stdout)
        d_off = json.loads(p_off.stdout)
        for name in d_on:
            self.assertEqual(d_on[name], d_off[name], f"{name}: V2 output differed from V1!")
        # The run slots (grid z) only reorder whole runs across workgroups: the serial walk (1) and an odd
        # stride (3, several runs per slot) must match the default bit for bit.
        for slots in ("1", "3"):
            p_s = run_child("parity", {"MLX_OMARCHY_GATHER_V2_SLOTS": slots})
            self.assertEqual(p_s.returncode, 0, p_s.stderr)
            d_s = json.loads(p_s.stdout)
            for name in d_on:
                self.assertEqual(d_on[name], d_s[name], f"{name}: {slots} run slots changed the output!")


if __name__ == "__main__":
    unittest.main()
