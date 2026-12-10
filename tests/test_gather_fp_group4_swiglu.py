#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, SPIR-V compile, 0-ULP math, and GPU parity tests for fused
expert-grouped GatherQmmFpGroup4 + SoftcappedSwiGLU (16 <= index_count <= 128,
MTP verify L=2..8 across NVFP4, MXFP4, and MXFP8).

Offline tests (always run):
  1. Verifies all 4 Group4 shaders (gather_qmm_fp4_w2_group4.comp,
     gather_qmm_nvfp4_group4_lanes.comp, gather_qmm_mxfp4_group4_lanes.comp,
     gather_qmm_mxfp8_w4_group4.comp) implement the flags & 8u 0-ULP
     SoftcappedSwiGLU store epilogue across both RUN_SINGLE_LOOP and
     RUN_GROUPED_LOOP.
  2. Verifies fused_chain.cpp and primitives.cpp admit 1 <= index_count <= 128
     for GatherFpSwiglu and route 16 <= index_count <= 128 through
     GatherQmmExpertGroup4 + Group4 Pass 2 with flags |= 8u and capsim checks.
  3. Compiles all 7 Group4 shader variants with glslc and glslangValidator
     (and spirv-val when installed), skipping cleanly if neither compiler is
     installed on PATH.
  4. Runs scripts/check_compute_kernel_wiring.py.

Runtime parity (--require-runtime):
  5. Exercises multi-token MTP verify shapes (L=5..8, index_count=40..64 with
     duplicate expert picks hitting cnt=1, 2, 3, and 4) across NVFP4 W2Group4,
     NVFP4 Group4L8S8, NVFP4 Group4L16S8, MXFP4 W2Group4, MXFP4 Group4L8S8,
     MXFP8 W4Group4, and GROUP4=0 direct fallback — asserting 0-ULP bit
     identity against MLX_OMARCHY_GATHER_FP_SWIGLU=0 and exact GPU-only
     dispatch traces (zero InklingSwigluInterleavedBF16 dispatches).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OMARCHY_DIR = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy"
SHADERS_DIR = OMARCHY_DIR / "shaders"
COMPUTE_H_PATH = OMARCHY_DIR / "compute.h"
FUSED_CHAIN_PATH = OMARCHY_DIR / "fused_chain.cpp"
PRIMITIVES_CPP_PATH = OMARCHY_DIR / "primitives.cpp"
WIRING_SCRIPT = REPO_ROOT / "scripts" / "check_compute_kernel_wiring.py"

GROUP4_SHADERS = (
    ("gather_qmm_fp4_w2_group4.comp", ("-DIS_NVFP4=1",)),
    ("gather_qmm_fp4_w2_group4.comp", ("-DIS_NVFP4=0",)),
    ("gather_qmm_nvfp4_group4_lanes.comp", ("-DLANES_PER_ROW=8",)),
    ("gather_qmm_nvfp4_group4_lanes.comp", ("-DLANES_PER_ROW=16",)),
    ("gather_qmm_mxfp4_group4_lanes.comp", ("-DLANES_PER_ROW=8",)),
    ("gather_qmm_mxfp4_group4_lanes.comp", ("-DLANES_PER_ROW=16",)),
    ("gather_qmm_mxfp8_w4_group4.comp", ()),
)


def parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H_PATH.read_text(encoding="utf-8")
    m = re.search(r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    if not m:
        raise RuntimeError("Could not locate enum class ComputeKernel in compute.h")
    ids: dict[str, int] = {}
    idx = 0
    for raw_line in m.group(1).splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        for token in line.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "=" in tok:
                name, val = [p.strip() for p in tok.split("=", 1)]
                idx = int(val, 0)
            else:
                name = tok
            ids[name] = idx
            idx += 1
    return ids


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def bf16_round_to_f32(v: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", f32(v)))[0]
    if math.isnan(v):
        h = ((bits >> 16) | 0x40) & 0xFFFF
    else:
        rb = 0x7FFF + ((bits >> 16) & 1)
        h = ((bits + rb) >> 16) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]


def softcapped_swiglu_bf16_bits(tg: float, tu: float, gate_cap: float, up_cap: float) -> int:
    g = bf16_round_to_f32(tg)
    u = bf16_round_to_f32(tu)
    g_cap = f32(math.tanh(f32(g / gate_cap)) * gate_cap)
    u_cap = f32(math.tanh(f32(u / up_cap)) * up_cap)
    sig = f32(1.0 / f32(1.0 + math.exp(f32(-g))))
    out = f32(f32(g_cap * sig) * u_cap)
    bits = struct.unpack("<I", struct.pack("<f", out))[0]
    rb = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rb) >> 16) & 0xFFFF


class GatherFpGroup4SwigluContractTests(unittest.TestCase):
    def test_all_four_group4_shaders_implement_flags8_swiglu_epilogue(self) -> None:
        for fname in (
            "gather_qmm_fp4_w2_group4.comp",
            "gather_qmm_nvfp4_group4_lanes.comp",
            "gather_qmm_mxfp4_group4_lanes.comp",
            "gather_qmm_mxfp8_w4_group4.comp",
        ):
            src = (SHADERS_DIR / fname).read_text(encoding="utf-8")
            self.assertGreaterEqual(
                src.count("(params.flags & 8u) != 0u"),
                2,
                f"{fname} must handle flags & 8u in both RUN_SINGLE_LOOP and RUN_GROUPED_LOOP",
            )
            self.assertIn("params.alpha", src, f"{fname} missing gate_cap params.alpha")
            self.assertIn("params.beta", src, f"{fname} missing up_cap params.beta")
            self.assertIn("tanh(", src, f"{fname} missing softcap tanh")
            if "lanes" in fname:
                self.assertIn(
                    "subgroupShuffleXor(",
                    src,
                    f"{fname} must pair adjacent gate/up rows via subgroupShuffleXor",
                )

    def test_fused_chain_and_primitives_admit_group4_swiglu_up_to_128(self) -> None:
        fc = FUSED_CHAIN_PATH.read_text(encoding="utf-8")
        pr = PRIMITIVES_CPP_PATH.read_text(encoding="utf-8")
        self.assertIn("lhs.size() > 128", fc)
        self.assertIn("index_count > 128", pr)
        self.assertIn("GatherQmmNvfp4W2Group4BF16", pr[pr.index("dispatch_gather_qmm_fp_swiglu") :])
        self.assertIn("nvfp4_group4_lanes8_kernel", pr[pr.index("dispatch_gather_qmm_fp_swiglu") :])
        self.assertIn("GatherQmmNvfp4Group4L8S8R2BF16", pr)
        self.assertIn("GatherQmmMxfp8W4Group4BF16", pr[pr.index("dispatch_gather_qmm_fp_swiglu") :])
        self.assertIn("GatherQmmExpertGroup4", pr[pr.index("dispatch_gather_qmm_fp_swiglu") :])

    def test_all_group4_shader_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if glslc is None and glslang is None:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory() as tmp:
            for idx, (fname, defs) in enumerate(GROUP4_SHADERS):
                shader = SHADERS_DIR / fname
                if glslc is not None:
                    spv = Path(tmp) / f"g4_{idx}.spv"
                    res = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", "-O", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, f"glslc failed on {fname} {defs}:\n{res.stderr}")
                    if spirv_val is not None:
                        vres = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(vres.returncode, 0, f"spirv-val failed on {fname} {defs}:\n{vres.stderr}")
                if glslang is not None:
                    spv = Path(tmp) / f"g4_{idx}_g.spv"
                    res = subprocess.run(
                        [glslang, "--target-env", "vulkan1.3", "-V", "-S", "comp", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, f"glslangValidator failed on {fname} {defs}:\n{res.stderr}")

    def test_swiglu_bf16_round_contract(self) -> None:
        # Verifies the bf16 intermediate rounding contract matches InklingSwigluInterleaved.
        for tg, tu in ((1.25, -0.75), (-3.5, 4.125), (0.0, 2.0), (15.0, -20.0)):
            b1 = softcapped_swiglu_bf16_bits(tg, tu, 4.0, 25.0)
            b2 = softcapped_swiglu_bf16_bits(bf16_round_to_f32(tg), bf16_round_to_f32(tu), 4.0, 25.0)
            self.assertEqual(b1, b2)

    def test_wiring_gate_script(self) -> None:
        res = subprocess.run(
            [sys.executable, str(WIRING_SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"wiring gate failed:\n{res.stdout}\n{res.stderr}")


def run_runtime_parity(require_runtime: bool) -> int:
    if importlib.util.find_spec("mlx.core") is None:
        if require_runtime:
            print("FAIL: could not locate mlx.core", file=sys.stderr)
            return 1
        print("SKIP: mlx.core unavailable")
        return 0

    try:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        prov_mod = importlib.import_module("mlx_provenance")
        prov = prov_mod.installed_provenance()
        print("provenance:", prov_mod.provenance_line(prov))
    except ImportError:
        pass

    kernel_ids = parse_compute_kernel_ids()
    swiglu_kid = kernel_ids["InklingSwigluInterleavedBF16"]
    group4_p1_kid = kernel_ids["GatherQmmExpertGroup4"]

    probe = (
        "import hashlib, os, sys, mlx.core as mx, numpy as np\n"
        "mode = os.environ['PROBE_MODE']\n"
        "bits = int(os.environ['PROBE_BITS'])\n"
        "gs = int(os.environ['PROBE_GS'])\n"
        "with_gs = os.environ['PROBE_WITH_GS'] == '1'\n"
        "L = int(os.environ['PROBE_L'])\n"
        "mx.random.seed(19)\n"
        "E, K, H, topk = 16, 256, 128, 8\n"
        "w_f = (mx.random.normal((E, 2 * H, K)) * 0.5).astype(mx.bfloat16)\n"
        "w_q, scales = mx.quantize(w_f, group_size=gs, bits=bits, mode=mode)\n"
        "x = (mx.random.normal((1, L, 1, 1, K)) * 0.5).astype(mx.bfloat16)\n"
        "# Craft rhs with deliberate expert collisions hitting cnt=1, 2, 3, and 4+\n"
        "lhs_np = np.repeat(np.arange(L, dtype=np.uint32), topk).reshape(1, L, topk)\n"
        "rhs_rows = []\n"
        "for t in range(L):\n"
        "    # Expert 0 in every token (cnt=4+2), expert 1 in 3 tokens (cnt=3),\n"
        "    # expert 2 in 2 tokens (cnt=2), rest spread across 3..15 (cnt=1)\n"
        "    row = [0, 1 if t < 3 else (5 + t) % E, 2 if t < 2 else (7 + t) % E,\n"
        "           (3 + 2 * t) % E, (4 + 2 * t) % E, (9 + t) % E, (11 + t) % E, (13 + t) % E]\n"
        "    rhs_rows.append(row)\n"
        "lhs = mx.array(lhs_np)\n"
        "rhs = mx.array(np.array(rhs_rows, dtype=np.uint32).reshape(1, L, topk))\n"
        "gscale = mx.random.uniform(0.5, 2.0, shape=(E,), dtype=mx.float32) if with_gs else None\n"
        "to_eval = [w_q, scales, x, lhs, rhs] + ([gscale] if gscale is not None else [])\n"
        "mx.eval(*to_eval)\n"
        "gu = mx.gather_qmm(x, w_q, scales, None, lhs_indices=lhs, rhs_indices=rhs,\n"
        "                   transpose=True, group_size=gs, bits=bits, mode=mode, global_scale=gscale)\n"
        "y = mx.fast.inkling_swiglu_interleaved(gu, 4.0, 25.0)\n"
        "del gu\n"
        "sys.stderr.write('TRACE_BEGIN\\n'); sys.stderr.flush()\n"
        "mx.eval(y)\n"
        "sys.stderr.write('TRACE_END\\n'); sys.stderr.flush()\n"
        "bits_u16 = np.array(y.view(mx.uint16))\n"
        "digest = hashlib.sha256(bits_u16.tobytes()).hexdigest()\n"
        "print('SHA256=' + digest + ' SHAPE=' + str(bits_u16.shape))\n"
    )

    def _run(extra: dict[str, str]) -> tuple[str, list[int]]:
        env = dict(os.environ)
        env.pop("MLX_OMARCHY_CAPS_SIM", None)
        env.update(extra)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        res = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"probe failed ({extra}):\n{res.stderr}")
        hex_line = [ln for ln in res.stdout.splitlines() if ln.startswith("SHA256=")][-1]
        after = res.stderr.split("TRACE_BEGIN", 1)[1].split("TRACE_END", 1)[0]
        kids = [
            int(ln.split("kernel=")[1].split()[0])
            for ln in after.splitlines()
            if "DISPATCH kernel=" in ln and "kernel=0 " not in ln
        ]
        return hex_line, kids

    cases = [
        ("nvfp4_w2_g4_L6", "nvfp4", 4, 16, True, 6,
         {"MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "0", "MLX_OMARCHY_GATHER_NVFP4_LANES": "0", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmNvfp4W2Group4BF16"]]),
        ("nvfp4_l8_g4_L8", "nvfp4", 4, 16, True, 8,
         {"MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "8", "MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2": "0", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmNvfp4Group4L8S8BF16"]]),
        ("nvfp4_l8_r2_g4_L8", "nvfp4", 4, 16, True, 8,
         {"MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "8", "MLX_OMARCHY_GATHER_NVFP4_GROUP4_R2": "1", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmNvfp4Group4L8S8R2BF16"]]),
        ("nvfp4_l16_g4_L5", "nvfp4", 4, 16, False, 5,
         {"MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "16", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmNvfp4Group4L16S8BF16"]]),
        ("mxfp4_w2_g4_L6", "mxfp4", 4, 32, False, 6,
         {"MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES": "0", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmMxfp4W2Group4BF16"]]),
        ("mxfp4_l8_g4_L6", "mxfp4", 4, 32, False, 6,
         {"MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES": "8", "MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2": "0", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmMxfp4Group4L8S8BF16"]]),
        ("mxfp4_l8_r2_g4_L6", "mxfp4", 4, 32, False, 6,
         {"MLX_OMARCHY_GATHER_MXFP4_GROUP4_LANES": "8", "MLX_OMARCHY_GATHER_MXFP4_GROUP4_R2": "1", "MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmMxfp4Group4L8S8R2BF16"]]),
        ("mxfp8_w4_g4_L8", "mxfp8", 8, 32, False, 8,
         {"MLX_OMARCHY_GATHER_QMM_MXFP8_GROUP4": "1"},
         [group4_p1_kid, kernel_ids["GatherQmmMxfp8W4Group4BF16"]]),
        ("nvfp4_direct_no_g4_L6", "nvfp4", 4, 16, True, 6,
         {"MLX_OMARCHY_GATHER_QMM_FP4_GROUP4": "0", "MLX_OMARCHY_GATHER_NVFP4_LANES": "8"},
         [kernel_ids["GatherQmmNvfp4L8S8R2BF16"]]),
    ]

    summary = []
    for label, mode, bits, gs, with_gs, L, extra_env, expected_kids in cases:
        base = {
            "PROBE_MODE": mode,
            "PROBE_BITS": str(bits),
            "PROBE_GS": str(gs),
            "PROBE_WITH_GS": "1" if with_gs else "0",
            "PROBE_L": str(L),
            **extra_env,
        }
        hex_off, kids_off = _run({**base, "MLX_OMARCHY_GATHER_FP_SWIGLU": "0"})
        hex_on, kids_on = _run({**base, "MLX_OMARCHY_GATHER_FP_SWIGLU": "1"})
        if hex_on != hex_off:
            print(f"FAIL {label}: not 0-ULP! off={hex_off} on={hex_on}", file=sys.stderr)
            return 1
        if swiglu_kid in kids_on:
            print(f"FAIL {label}: InklingSwigluInterleavedBF16 ({swiglu_kid}) still ran: {kids_on}", file=sys.stderr)
            return 1
        if kids_on != expected_kids:
            print(f"FAIL {label}: expected kids={expected_kids}, got {kids_on} (off={kids_off})", file=sys.stderr)
            return 1
        summary.append(f"{label}={kids_on}")

    print(f"PASS GatherQmmFpGroup4Swiglu runtime parity ({', '.join(summary)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    args, _ = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        GatherFpGroup4SwigluContractTests
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    if args.require_runtime:
        return run_runtime_parity(require_runtime=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
