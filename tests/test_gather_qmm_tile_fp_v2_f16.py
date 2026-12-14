"""Contract, shader-compile, and live 0-ULP parity/dispatch tests for GatherQmmTile FP V2 F16."""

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
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_fp_coopmat16_v2_bf16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"

VARIANTS = (
    ("nvfp4", 0, "GatherQmmTileNvfp4Coopmat16V2M128K32F16"),
    ("mxfp4", 1, "GatherQmmTileMxfp4Coopmat16V2M128K32F16"),
    ("mxfp8", 2, "GatherQmmTileMxfp8Coopmat16V2M128K32F16"),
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
import json, sys
import numpy as np
import mlx.core as mx

mode = sys.argv[1]
CASES = [
    ("f16_nvfp4_ragged",    4, 16, "nvfp4", 8, 273, 256, 193, None,        1.0),
    ("f16_nvfp4_gs_single", 4, 16, "nvfp4", 1, 192, 256, 256, "scalar",    1.0),
    ("f16_nvfp4_gs_expert", 4, 16, "nvfp4", 8, 273, 256, 193, "per_expert",1.0),
    ("f16_mxfp4_ragged",    4, 32, "mxfp4", 8, 273, 256, 193, None,        1.0),
    ("f16_mxfp8_ragged",    8, 32, "mxfp8", 8, 273, 256, 193, None,        1.0),
    ("f16_mxfp4_bigscale",  4, 32, "mxfp4", 4, 160, 128, 128, None,    32000.0),
    ("f16_mxfp8_bigscale",  8, 32, "mxfp8", 4, 160, 128, 128, None,    32000.0),
]

out = {}
for idx, (cname, bits, gs, qm, E, rows, K, N, gs_kind, w_scale) in enumerate(CASES):
    mx.random.seed(810 + idx)
    if w_scale != 1.0:
        wf32 = (mx.random.normal((E, N, K)) * w_scale).astype(mx.float32)
        wq, ws = mx.quantize(wf32, group_size=gs, bits=bits, mode=qm)
        x = (mx.random.normal((rows, 1, K)) * (1.0 / w_scale) * 0.1).astype(mx.float16)
    else:
        wf = (mx.random.normal((E, N, K)) * 0.25).astype(mx.float16)
        wq, ws = mx.quantize(wf, group_size=gs, bits=bits, mode=qm)
        x = (mx.random.normal((rows, 1, K)) * 0.5).astype(mx.float16)
    rng = np.random.default_rng(900 + idx)
    rhs_np = np.sort(rng.integers(0, E, size=(rows,), dtype=np.uint32))
    rhs_i = mx.array(rhs_np)
    gscales = None
    if gs_kind == "scalar":
        gscales = mx.array([2688.0 * 0.75], dtype=mx.float32)
    elif gs_kind == "per_expert":
        gscales = mx.array((2688.0 * np.linspace(0.5, 1.5, E)).astype(np.float32))
    mx.eval(wq, ws, x, rhs_i)
    if gscales is not None:
        mx.eval(gscales)
    mx.synchronize()

    if mode == "trace":
        print(f"CASE {cname}", file=sys.stderr, flush=True)
    kwargs = dict(rhs_indices=rhs_i, transpose=True, group_size=gs, bits=bits, mode=qm, sorted_indices=True)
    if gscales is not None:
        kwargs["global_scale"] = gscales
    y = mx.gather_qmm(x, wq, ws, None, **kwargs)
    mx.eval(y)
    mx.synchronize()
    if mode == "trace":
        print(f"CASE {cname}_done", file=sys.stderr, flush=True)
        continue
    yf = np.array(y.astype(mx.float32)).reshape(rows, N)
    u16 = np.array(y.view(mx.uint16)).reshape(-1)
    # Independent float64 reference via dequantize
    wd = mx.dequantize(wq, ws, group_size=gs, bits=bits, mode=qm, dtype=mx.float32)
    mx.eval(wd)
    xd = np.array(x.astype(mx.float32), dtype=np.float64).reshape(rows, K)
    wnp = np.array(wd, dtype=np.float64)
    ref = np.einsum("rk,rnk->rn", xd, wnp[rhs_np])
    if gs_kind == "scalar":
        ref *= 0.75
    elif gs_kind == "per_expert":
        gs_np = np.linspace(0.5, 1.5, E, dtype=np.float64)
        ref *= gs_np[rhs_np, None]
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


class TestGatherQmmTileFpV2F16(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        cmake = CMAKE.read_text()
        ch = COMPUTE_H.read_text()
        cc = COMPUTE_CPP.read_text()
        pr = PRIMITIVES_CPP.read_text()
        for fmt, fp_v, kname in VARIANTS:
            target = f"gather_qmm_tile_{fmt}_coopmat16_v2_m128k32_f16"
            self.assertIn(f"omarchy_shader({target} ", cmake)
            self.assertIn(f"-DUSE_FP16=1 -DFP_VARIANT={fp_v}", cmake)
            self.assertIn(f"{kname},", ch)
            self.assertIn(f'#include "{target}.h"', cc)
            self.assertIn(f"case ComputeKernel::{kname}:", cc)
            self.assertIn(kname, pr)
        self.assertIn('"GatherQmmTileFpCoopmat16V2F16"', pr)

    def test_shader_compiles_f16_and_bf16(self) -> None:
        glslc = shutil.which("glslc")
        spirv_val = shutil.which("spirv-val")
        if glslc is None:
            self.skipTest("glslc not installed")
        with tempfile.TemporaryDirectory() as td:
            for fmt, fp_v, _ in VARIANTS:
                spv_f16 = Path(td) / f"gfp_v2_{fmt}_f16.spv"
                r = subprocess.run(
                    [
                        glslc,
                        "--target-env=vulkan1.3",
                        "-DUSE_FP16=1",
                        f"-DFP_VARIANT={fp_v}",
                        "-DTILE_M=128",
                        "-DTILE_K=32",
                        str(SHADER),
                        "-o",
                        str(spv_f16),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, msg=f"{fmt} f16: {r.stderr}")
                if spirv_val is not None:
                    v = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", str(spv_f16)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(v.returncode, 0, msg=f"spirv-val {fmt} f16: {v.stderr}")

            spv_bf16 = Path(td) / "gfp_v2_nvfp4_bf16.spv"
            rb = subprocess.run(
                [
                    glslc,
                    "--target-env=vulkan1.3",
                    "-DFP_VARIANT=0",
                    "-DTILE_M=128",
                    "-DTILE_K=32",
                    str(SHADER),
                    "-o",
                    str(spv_bf16),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if rb.returncode != 0 and "GL_EXT_bfloat16" in (rb.stderr + rb.stdout):
                self.skipTest("glslc lacks GL_EXT_bfloat16")
            self.assertEqual(rb.returncode, 0, msg=rb.stderr)

    def test_runtime_dispatch_and_0ulp_parity(self) -> None:
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("mlx not installed")
        if not mx.metal.is_available() and not getattr(mx, "is_available", lambda _: False)(mx.gpu):
            self.skipTest("no GPU available")
        info = mx.device_info()
        dev_name = str(info.get("device_name", ""))
        if "RADV GFX1201" not in dev_name and "G17C" not in dev_name:
            self.skipTest(f"coopmat16 FP V2 F16 requires RADV GFX1201 or G17C (got {dev_name!r})")

        kmap = _kernel_ids()

        def run_child(mode: str, v2_flag: str, trace: bool = False) -> subprocess.CompletedProcess[str]:
            env = dict(os.environ)
            env["MLX_OMARCHY_NAX_V2"] = v2_flag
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

        v1_id = kmap["GatherQmmTileFpCoopmat16F16"]
        expected = {
            "f16_nvfp4_ragged": kmap["GatherQmmTileNvfp4Coopmat16V2M128K32F16"],
            "f16_nvfp4_gs_single": kmap["GatherQmmTileNvfp4Coopmat16V2M128K32F16"],
            "f16_nvfp4_gs_expert": kmap["GatherQmmTileNvfp4Coopmat16V2M128K32F16"],
            "f16_mxfp4_ragged": kmap["GatherQmmTileMxfp4Coopmat16V2M128K32F16"],
            "f16_mxfp8_ragged": kmap["GatherQmmTileMxfp8Coopmat16V2M128K32F16"],
            "f16_mxfp4_bigscale": kmap["GatherQmmTileMxfp4Coopmat16V2M128K32F16"],
            "f16_mxfp8_bigscale": kmap["GatherQmmTileMxfp8Coopmat16V2M128K32F16"],
        }
        for cname, kid in expected.items():
            self.assertEqual(tr_on.get(cname, [])[-1:], [kid], msg=f"V2 dispatch {cname}: {tr_on.get(cname)}")
            self.assertEqual(tr_off.get(cname, [])[-1:], [v1_id], msg=f"V1 fallback {cname}: {tr_off.get(cname)}")

        d_on = json.loads(run_child("eval", "1").stdout)
        d_off = json.loads(run_child("eval", "0").stdout)
        for cname in expected:
            self.assertEqual(d_on[cname]["nonfinite"], 0, msg=f"nonfinite on {cname}")
            self.assertLess(d_on[cname]["rel_err"], 0.02, msg=f"rel_err on {cname}: {d_on[cname]['rel_err']}")
            self.assertEqual(
                d_on[cname]["u16"],
                d_off[cname]["u16"],
                msg=f"0-ULP mismatch vs V1 on {cname}",
            )


if __name__ == "__main__":
    unittest.main()
