"""Offline host admission for the standalone Q4_K Vulkan benchmark."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest


BENCH = Path(__file__).resolve().parents[1] / "overlay/benchmarks/omarchy"
HOST = BENCH / "matmul_attention.cpp"
SHADER = BENCH / "glsl/gemv_q4k.comp"


def test_benchmark_qualifies_the_selected_device_before_creating_it():
    source = HOST.read_text(encoding="utf-8")
    context_init = source.split("void init() {", 1)[1].split("~Context()", 1)[0]
    before_create = context_init.split("pCreateDevice(pd_,", 1)[0]
    gate = before_create.split("q4k_gemv_refusal(", 1)
    assert len(gate) == 2, "the Q4_K shader can be timed without a subgroup/Int8 check"
    assert "VkPhysicalDeviceSubgroupProperties subgroup" in gate[0]
    assert "subgroup_props.pNext = &subgroup;" in gate[0]
    assert "GetPhysicalDeviceProperties2(pd_, &subgroup_props)" in gate[0]
    args, enabled = gate[1].split("});", 1)
    for evidence in (
        "subgroup.subgroupSize",
        "subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT",
        "subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT",
        "subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT",
        "f12.shaderInt8 == VK_TRUE",
    ):
        assert evidence in args
    assert re.search(r"if \(reason\) \{\s*die\(", enabled)
    assert "enabled12.shaderInt8 = f12.shaderInt8;" in enabled
    assert "enabled_storage16.pNext = &enabled12;" in enabled
    assert not re.search(r"VkPhysicalDeviceShaderFloat16Int8Features\s+\w+\s*\{", before_create)


def test_q4k_shader_still_reduces_and_elects_within_its_32_lane_group():
    shader = SHADER.read_text(encoding="utf-8")
    assert re.search(r"layout\(local_size_x = 32, local_size_y = 1, local_size_z = 1\) in;", shader)
    assert "subgroupAdd(sum0)" in shader and "if (subgroupElect())" in shader
    assert "GL_EXT_shader_explicit_arithmetic_types_int8 : require" in shader


def test_admission_matrix_compiles_without_vulkan_or_mlx(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler unavailable")
    src = tmp_path / "q4k_contract.cpp"
    src.write_text(
        '#include "q4k_gemv_contract.h"\n'
        'using omarchy::bench::q4k_gemv_refusal;\n'
        'static_assert(q4k_gemv_refusal({32, true, true, true, true}) == nullptr);\n'
        'static_assert(q4k_gemv_refusal({0, true, true, true, true}) != nullptr);\n'
        'static_assert(q4k_gemv_refusal({16, true, true, true, true}) != nullptr);\n'
        'static_assert(q4k_gemv_refusal({64, true, true, true, true}) != nullptr);\n'
        'static_assert(q4k_gemv_refusal({32, false, true, true, true}) != nullptr);\n'
        'static_assert(q4k_gemv_refusal({32, true, false, true, true}) != nullptr);\n'
        'static_assert(q4k_gemv_refusal({32, true, true, false, true}) != nullptr);\n'
        'static_assert(q4k_gemv_refusal({32, true, true, true, false}) != nullptr);\n',
        encoding="utf-8",
    )
    result = subprocess.run([cxx, "-std=c++17", "-fsyntax-only", "-I", str(BENCH), str(src)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
