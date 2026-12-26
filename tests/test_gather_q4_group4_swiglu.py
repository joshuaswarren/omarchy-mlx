# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, dual-compiler SPIR-V, and parity tests for:
1. GatherQmmQ4W2Group4Swiglu{BF16,F16} (active-expert grouped fused Q4 SwiGLU
   for multi-token MoE decode B>=2, 16 <= index_count <= 128).
2. Batched GdnEagerConvFold (B >= 2 full-chain GDN decode fold in
   gated_delta_decode_conv_coalesced.comp + fused_chain.cpp).
"""

import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHADERS = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"
FUSED_CHAIN = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "fused_chain.cpp"
COMPUTE_H = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
COMPUTE_CPP = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.cpp"
CMAKE_TXT = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "CMakeLists.txt"


class TestGroup4SwigluAndBatchedGdnContract(unittest.TestCase):
    def test_shader_files_and_wiring_present(self):
        self.assertTrue((SHADERS / "gather_qmm_q4_w2_group4_swiglu.comp").is_file())
        ch = COMPUTE_H.read_text()
        cc = COMPUTE_CPP.read_text()
        cm = CMAKE_TXT.read_text()
        fc = FUSED_CHAIN.read_text()
        for sym in (
            "GatherQmmQ4W2Group4SwigluBF16",
            "GatherQmmQ4W2Group4SwigluF16",
        ):
            self.assertIn(sym, ch)
            self.assertIn(sym, cc)
            self.assertIn(sym, fc)
        for target in (
            "gather_qmm_q4_w2_group4_swiglu_bf16",
            "gather_qmm_q4_w2_group4_swiglu_f16",
        ):
            self.assertIn(target, cm)
            self.assertIn(f'#include "{target}.h"', cc)
        # BF16 SwitchGLU B>=2 must use lhs_same + lhs_div_stride
        self.assertIn("is_div_arange_lhs", fc)
        self.assertIn("MLX_OMARCHY_GATHER_QMM_SWIGLU_GROUP4", fc)
        # Batched GdnEagerConvFold must propagate batch_size through template
        self.assertIn("uint32_t batch_size{1};", fc)
        self.assertIn("gdn_out.shape(0) < 1 || gdn_out.shape(0) > 64", fc)

    def test_dual_compiler_spirv_validation(self):
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("no GLSL compiler available")

        builds = [
            ("expert_group4", "gather_qmm_expert_group4.comp", []),
            ("swiglu_bf16", "gather_qmm_q4_w2_swiglu.comp", ["-DROWS_PER_SG=1", "-DSUBGROUPS=8"]),
            ("swiglu_f16", "gather_qmm_q4_w2_swiglu.comp", ["-DROWS_PER_SG=1", "-DSUBGROUPS=8", "-DUSE_FP16=1"]),
            ("group4_swiglu_bf16", "gather_qmm_q4_w2_group4_swiglu.comp", ["-DROWS_PER_SG=1u", "-DSUBGROUPS=8u"]),
            ("group4_swiglu_f16", "gather_qmm_q4_w2_group4_swiglu.comp", ["-DROWS_PER_SG=1u", "-DSUBGROUPS=8u", "-DUSE_FP16=1"]),
            ("gdn_sg32", "gated_delta_decode_conv_coalesced.comp", []),
            ("gdn_sg32_fast", "gated_delta_decode_conv_coalesced.comp", ["-DGDN_SG32_FAST=1", "-DGDN_POW2_TRIM=1"]),
            ("gdn_sg32_split4", "gated_delta_decode_conv_coalesced.comp", ["-DGDN_SG32_FAST=1", "-DGDN_POW2_TRIM=1", "-DGDN_DVSPLIT4=1"]),
            ("gdn_sg32_ba", "gated_delta_decode_conv_coalesced.comp", ["-DGDN_INPROJ_BA_FUSED=1"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            for name, rel, defs in builds:
                src = str(SHADERS / rel)
                if glslc:
                    spv = str(td_path / f"{name}_glslc.spv")
                    subprocess.run(
                        [glslc, "-O", "--target-env=vulkan1.3", *defs, src, "-o", spv],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    if spirv_val:
                        subprocess.run([spirv_val, spv], check=True, capture_output=True, text=True)
                if glslang:
                    spv = str(td_path / f"{name}_glslang.spv")
                    subprocess.run(
                        [glslang, "-V", "-Os", "--target-env", "vulkan1.3", *defs, src, "-o", spv],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    if spirv_val:
                        subprocess.run([spirv_val, spv], check=True, capture_output=True, text=True)

    def test_wiring_and_parity_gate_scripts(self):
        for cmd in (
            ["python3", str(ROOT / "scripts" / "check_compute_kernel_wiring.py")],
            ["python3", str(ROOT / "scripts" / "ci" / "fused_parity_gate.py"), "check"],
            ["python3", str(ROOT / "scripts" / "ci" / "fused_parity_gate.py"), "check", "--negative-control"],
        ):
            r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{cmd} failed:\n{r.stdout}\n{r.stderr}")


if __name__ == "__main__":
    unittest.main()
