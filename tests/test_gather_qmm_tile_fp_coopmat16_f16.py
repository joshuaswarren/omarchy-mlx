#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for GatherQmmTileFpCoopmat16F16."""
import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_fp_coopmat16_f16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f16(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _e8m0(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", 0x400000 if bits == 0 else (bits << 23)))[0]


def _fp8(bits: int) -> float:
    sign = -1.0 if (bits & 0x80) else 1.0
    exp = (bits >> 3) & 0xF
    man = bits & 0x7
    val = ((man / 8.0) * (2.0 ** -6)) if exp == 0 else ((1.0 + man / 8.0) * (2.0 ** (exp - 7)))
    return sign * val


def test_wiring_and_structure() -> None:
    shader = SHADER.read_text()
    assert "GL_KHR_cooperative_matrix" in shader
    assert "GL_EXT_shader_explicit_arithmetic_types_float16" in shader
    assert "layout(local_size_x = 128) in;" in shader
    assert "acc0 = acc0 + p0 * sc_mat;" in shader
    assert "(params.flags & 4u) != 0u" in shader

    assert "omarchy_shader(gather_qmm_tile_fp_coopmat16_f16 shaders/gather_qmm_tile_fp_coopmat16_f16.comp)" in CMAKE.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("GatedDeltaPrefillCoopmat16NaxBF16") < entries.index("GatherQmmTileFpCoopmat16F16") < entries.index("Count")

    cc = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\([^)]*\)\s*\{(.*?)\n\}", cc, re.S)
    assert wg_m is not None
    assert "case ComputeKernel::GatherQmmTileFpCoopmat16F16:" in wg_m.group(1)

    prim = PRIMITIVES_CPP.read_text()
    assert "GatherQmmTileFpCoopmat16F16" in prim
    assert "kGatherQmmTileFpCoopmat16F16SharedBytes" in prim


def test_e8m0_post_scale_and_global_scale_parity() -> None:
    rng = random.Random(1607)
    for exp_byte in (127 - 24, 127 + 14, 127):
        sc = _e8m0(exp_byte)
        gs_factor = 0.875 / 2688.0
        x = [_f16(rng.uniform(-0.5, 0.5)) for _ in range(32)]
        ws = [_fp8(rng.randrange(0, 120)) for _ in range(32)]
        got = (sum(x[i] * _f16(ws[i]) for i in range(32)) * sc) * gs_factor
        ref = sum(x[i] * (ws[i] * sc) for i in range(32)) * gs_factor
        assert math.isfinite(got)
        assert abs(got - ref) / max(abs(ref), 1e-12) < 1e-6


if __name__ == "__main__":
    test_wiring_and_structure()
    test_e8m0_post_scale_and_global_scale_parity()
    print("ALL_GATHER_QMM_TILE_FP_COOPMAT16_F16_TESTS_PASS")
