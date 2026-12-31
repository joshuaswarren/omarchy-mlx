"""Offline shader and dispatch contracts for four-row fused Q4 MoE."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

OVERLAY = Path(__file__).resolve().parents[1] / "overlay"
BACKEND = OVERLAY / "mlx/backend/omarchy"


def test_rows4_shader_targets(tmp_path):
    glslc = shutil.which("glslc")
    glslang = shutil.which("glslangValidator")
    spirv_val = shutil.which("spirv-val")
    if not (glslc or glslang):
        pytest.skip("Vulkan shader compiler unavailable")
    cmake = (BACKEND / "CMakeLists.txt").read_text()
    shaders = BACKEND / "shaders"
    for op in ("swiglu", "wsum"):
        for dtype in ("bf16", "f16"):
            target = f"gather_qmm_q4_w2_r4s8_{op}_{dtype}"
            match = re.search(rf"^omarchy_shader\({target} (.+)\)$", cmake, re.MULTILINE)
            assert match, target
            src, *defines = match[1].split()
            assert "-DROWS_PER_SG=4" in defines and "-DSUBGROUPS=8" in defines
            assert ("-DGATHER_Q4_WSUM_ONLY=1" in defines) == (op == "wsum")
            assert ("-DUSE_FP16=1" in defines) == (dtype == "f16")
            out = tmp_path / f"{target}.spv"
            for command in (
                [glslc, "--target-env=vulkan1.1", "-O"] if glslc else None,
                [glslang, "-V", "--target-env", "vulkan1.1"] if glslang else None,
            ):
                if command:
                    subprocess.run(
                        [*command, f"-I{shaders}", *defines, str(BACKEND / src), "-o", str(out)],
                        check=True, timeout=60,
                    )
                    if spirv_val:
                        subprocess.run([spirv_val, "--target-env", "vulkan1.1", out], check=True)


def test_rows4_host_dispatch():
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    probe = subprocess.run(
        [compiler, "-E", "-xc++", "-"], input="#include <vulkan/vulkan.h>\n",
        text=True, capture_output=True, check=False, timeout=30,
    )
    if probe.returncode:
        pytest.skip("Vulkan headers unavailable")
    subprocess.run(
        [compiler, "-std=c++20", f"-I{OVERLAY}", "-fsyntax-only", "-xc++", "-"],
        input=r'''
#include "mlx/backend/omarchy/gather_q4_moe_tile.h"
using namespace mlx::core::omarchy;
using K = ComputeKernel;
static_assert(gather_q4_swiglu_tile(false, false).kernel == K::GatherQmmQ4W2R2S8SwigluBF16);
static_assert(gather_q4_swiglu_tile(false, true).kernel == K::GatherQmmQ4W2R4S8SwigluBF16);
static_assert(gather_q4_swiglu_tile(true, true).kernel == K::GatherQmmQ4W2R4S8SwigluF16);
static_assert(gather_q4_wsum_tile(false, false, false).kernel == K::GatherQmmQ4W2R2S8WsumBF16);
static_assert(gather_q4_wsum_tile(false, true, false).kernel == K::GatherQmmQ4W2R4S8WsumBF16);
static_assert(gather_q4_wsum_tile(true, true, false).kernel == K::GatherQmmQ4W2R4S8WsumF16);
static_assert(gather_q4_wsum_tile(false, true, true).kernel == K::GatherQmmQ4W2R2S4MoeEpiBF16);
static_assert(gather_q4_swiglu_tile(false, false).groups_per_item(136) == 17);
static_assert(gather_q4_wsum_tile(true, false, false).groups_per_item(136) == 9);
static_assert(gather_q4_wsum_tile(false, true, true).groups_per_item(136) == 17);
static_assert(gather_q4_swiglu_tile(false, true).groups_per_item(32) == 1);
static_assert(gather_q4_swiglu_tile(true, true).groups_per_item(33) == 2);
static_assert(gather_q4_wsum_tile(false, true, false).groups_per_item(32) == 1);
static_assert(gather_q4_wsum_tile(true, true, false).groups_per_item(33) == 2);
''',
        text=True, check=True, timeout=30,
    )
