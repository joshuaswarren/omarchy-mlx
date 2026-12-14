#!/usr/bin/env python3
"""Contract, SPIR-V compile, and live parity/dispatch tests for Q2/Q3/Q6
cooperative-matrix prefill (Coopmat16 V2 M128xN128xK32 for RADV/NAX and
Coopmat8 F32 for Apple M1/M2/M3/M4).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHADER_V2 = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp"
SHADER_C8 = REPO_ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_coopmat_q236.comp"
CMAKE = REPO_ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = REPO_ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel(?:\s*:\s*\w+)?\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        name = line.rstrip(",").strip()
        if not name:
            continue
        ids[name] = idx
        idx += 1
    return ids


def _has_gpu() -> bool:
    try:
        import mlx.core as mx  # type: ignore

        return mx.default_device().type == mx.gpu
    except (ImportError, RuntimeError):
        return False


class TestQmmPrefillQ236Coopmat(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        cmake_t = CMAKE.read_text()
        ch_t = COMPUTE_H.read_text()
        cc_t = COMPUTE_CPP.read_text()
        pp_t = PRIMITIVES_CPP.read_text()

        self.assertEqual(ch_t.count("  Count,\n};"), 1)
        ids = _kernel_ids()
        for b in (2, 3, 6):
            for kname in (
                f"QmmPrefillCoopmatF16Q{b}",
                f"QmmPrefillCoopmatBF16X32Q{b}",
                f"QmmPrefillQ{b}Coopmat16NaxV2M128K32F16",
                f"QmmPrefillQ{b}Coopmat16NaxV2M128K32BF16",
            ):
                self.assertIn(kname, ids)
                self.assertLess(ids[kname], ids["Count"])
                self.assertIn(f"case ComputeKernel::{kname}:", cc_t)
                self.assertIn(kname, pp_t)

            self.assertIn(f"omarchy_shader(qmm_coopmat_f16_q{b} ", cmake_t)
            self.assertIn(f"omarchy_shader(qmm_coopmat_x32_q{b} ", cmake_t)
            self.assertIn(f"omarchy_shader(qmm_prefill_q{b}_coopmat16_nax_v2_m128k32_f16 ", cmake_t)
            self.assertIn(f"omarchy_shader(qmm_prefill_q{b}_coopmat16_nax_v2_m128k32_bf16 ", cmake_t)

    def test_shaders_compile_and_validate(self) -> None:
        glslc = shutil.which("glslc")
        spirv_val = shutil.which("spirv-val")
        if glslc is None:
            self.skipTest("glslc not installed")

        with tempfile.TemporaryDirectory() as td:
            for b in (2, 3, 6):
                for tag, src, defs in [
                    (f"c8_f16_q{b}", SHADER_C8, [f"-DQBITS={b}"]),
                    (f"c8_x32_q{b}", SHADER_C8, ["-DX_F32=1", "-DOUT_BF16=1", f"-DQBITS={b}"]),
                    (f"v2_f16_q{b}", SHADER_V2, ["-DUSE_FP16=1", f"-DQMM_BITS={b}", "-DTILE_M=128", "-DTILE_K=32"]),
                ]:
                    spv = Path(td) / f"{tag}.spv"
                    p = subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, str(src), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(p.returncode, 0, f"glslc {tag} failed: {p.stderr}")
                    if spirv_val is not None:
                        v = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            check=False,
                        )
                        self.assertEqual(v.returncode, 0, f"spirv-val {tag} failed: {v.stderr}")

                spv_bf = Path(td) / f"v2_bf16_q{b}.spv"
                p_bf = subprocess.run(
                    [glslc, "-O", "--target-env=vulkan1.3", f"-DQMM_BITS={b}", "-DTILE_M=128", "-DTILE_K=32", str(SHADER_V2), "-o", str(spv_bf)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if p_bf.returncode == 0 and spirv_val is not None:
                    v = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv_bf)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(v.returncode, 0, f"spirv-val v2_bf16_q{b} failed: {v.stderr}")

    def test_runtime_dispatch_and_parity(self) -> None:
        if not _has_gpu():
            self.skipTest("no GPU available")
        import mlx.core as mx  # type: ignore

        dev_name = str(mx.device_info().get("device_name", ""))
        ids = _kernel_ids()

        probe = """
import sys, numpy as np, mlx.core as mx
mx.random.seed(2026)

cases = [
    # (dtype, M, N, K, bits, group_size, batch)
    ("bf16", 65, 131, 256, 2, 64, 1),
    ("bf16", 65, 131, 256, 3, 64, 1),
    ("bf16", 65, 131, 256, 6, 64, 1),
    ("bf16", 33, 256, 256, 2, 32, 1),
    ("bf16", 33, 256, 256, 3, 128, 1),
    ("bf16", 33, 256, 2304, 6, 128, 1),
    ("f16",  65, 131, 256, 2, 64, 1),
    ("f16",  65, 131, 256, 3, 32, 1),
    ("f16",  65, 131, 256, 6, 128, 1),
    ("bf16", 32, 128, 256, 6, 64, 2),
    ("f16",  32, 128, 256, 3, 64, 2),
]

mode = sys.argv[1]
dtypes = {"bf16": mx.bfloat16, "f16": mx.float16}
outs = []
refs = []
for dt_s, m, n, k, bits, gs, batch in cases:
    dt = dtypes[dt_s]
    x_shape = (batch, m, k) if batch > 1 else (m, k)
    w_shape = (batch, n, k) if batch > 1 else (n, k)
    x = (mx.random.normal(x_shape) * 0.25).astype(dt)
    w = (mx.random.normal(w_shape) * 0.25).astype(dt)
    wq, sc, bi = mx.quantize(w, group_size=gs, bits=bits, mode="affine")
    mx.eval(x, wq, sc, bi)
    y = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=gs, bits=bits)
    mx.eval(y)
    # Reference: dequantize in f32 + exact f32 matmul
    wd = mx.dequantize(wq, sc, bi, group_size=gs, bits=bits, mode="affine").astype(mx.float32)
    ref = mx.matmul(x.astype(mx.float32), mx.swapaxes(wd, -1, -2)).astype(dt)
    mx.eval(ref)
    outs.append(np.array(y.astype(mx.float32)))
    refs.append(np.array(ref.astype(mx.float32)))

if mode == "parity":
    for idx, (o, r, c) in enumerate(zip(outs, refs, cases)):
        max_abs = float(np.max(np.abs(o - r)))
        tol = 0.08 if c[0] == "bf16" else 0.02
        assert np.all(np.isfinite(o)), f"non-finite output on case {c}"
        assert max_abs <= tol, f"parity error on {c}: max_abs={max_abs} > {tol}"
    print("PARITY_OK", len(cases))
else:
    print("TRACED", len(cases))
"""
        env_base = os.environ.copy()
        for k in ("MLX_OMARCHY_NO_COOPMAT", "MLX_OMARCHY_NAX_V2", "MLX_OMARCHY_TRACE_DISPATCH"):
            env_base.pop(k, None)

        p_par = subprocess.run(
            ["python3", "-c", probe, "parity"],
            env=env_base,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        self.assertIn("PARITY_OK", p_par.stdout)

        # Verify exact new Q2/Q3/Q6 coopmat kernels dispatched
        env_tr = env_base.copy()
        env_tr["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_tr = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_tr,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        dispatched = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_tr.stdout + "\n" + p_tr.stderr)}
        if "RADV GFX1201" in dev_name:
            for b in (2, 3, 6):
                self.assertIn(ids[f"QmmPrefillQ{b}Coopmat16NaxV2M128K32BF16"], dispatched)
                self.assertIn(ids[f"QmmPrefillQ{b}Coopmat16NaxV2M128K32F16"], dispatched)
        elif "G14C" in dev_name:
            for b in (2, 3, 6):
                self.assertIn(ids[f"QmmPrefillCoopmatBF16X32Q{b}"], dispatched)
                self.assertIn(ids[f"QmmPrefillCoopmatF16Q{b}"], dispatched)

        # Verify MLX_OMARCHY_NO_COOPMAT=1 disables all 12 new coopmat kernels
        env_off = env_base.copy()
        env_off["MLX_OMARCHY_NO_COOPMAT"] = "1"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_off = subprocess.run(
            ["python3", "-c", probe, "trace"],
            env=env_off,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        dispatched_off = {int(m.group(1)) for m in re.finditer(r"kernel=(\d+)", p_off.stdout + "\n" + p_off.stderr)}
        for b in (2, 3, 6):
            for kname in (
                f"QmmPrefillCoopmatF16Q{b}",
                f"QmmPrefillCoopmatBF16X32Q{b}",
                f"QmmPrefillQ{b}Coopmat16NaxV2M128K32F16",
                f"QmmPrefillQ{b}Coopmat16NaxV2M128K32BF16",
            ):
                self.assertNotIn(ids[kname], dispatched_off)


if __name__ == "__main__":
    unittest.main()
