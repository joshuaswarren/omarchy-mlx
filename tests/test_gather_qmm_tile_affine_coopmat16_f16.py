#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for GatherQmmTileAffineCoopmat16F16."""
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_affine_coopmat16_f16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f16(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def test_wiring_and_structure() -> None:
    shader = SHADER.read_text()
    assert "GL_KHR_cooperative_matrix" in shader
    assert "GL_EXT_shader_explicit_arithmetic_types_float16" in shader
    assert "layout(local_size_x = 128) in;" in shader
    assert "float16_t(fma(" in shader

    assert "omarchy_shader(gather_qmm_tile_affine_coopmat16_f16 shaders/gather_qmm_tile_affine_coopmat16_f16.comp)" in CMAKE.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("GatedDeltaPrefillCoopmat16NaxBF16") < entries.index("GatherQmmTileAffineCoopmat16F16") < entries.index("Count")

    cc = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\([^)]*\)\s*\{(.*?)\n\}", cc, re.S)
    assert wg_m is not None
    assert "case ComputeKernel::GatherQmmTileAffineCoopmat16F16:" in wg_m.group(1)

    prim = PRIMITIVES_CPP.read_text()
    assert "GatherQmmTileAffineCoopmat16F16" in prim
    assert "kGatherQmmTileAffineCoopmat16F16SharedBytes" in prim


def test_affine_dequant_parity() -> None:
    rng = random.Random(1608)
    for bits, gs in ((4, 32), (4, 64), (4, 128), (8, 64)):
        mask = (1 << bits) - 1
        k = 128
        xs = [[_f16(rng.uniform(-0.5, 0.5)) for _ in range(k)] for _ in range(16)]
        num = den = 0.0
        for _ in range(16):
            sc = [_f16(rng.uniform(0.01, 0.2)) for _ in range(k // gs)]
            bi = [_f16(rng.uniform(-0.5, 0.5)) for _ in range(k // gs)]
            q = [rng.randrange(mask + 1) for _ in range(k)]
            wf16 = [_f16(q[i] * sc[i // gs] + bi[i // gs]) for i in range(k)]
            wf32 = [q[i] * sc[i // gs] + bi[i // gs] for i in range(k)]
            for x in xs:
                got = _f16(sum(x[i] * wf16[i] for i in range(k)))
                ref = sum(x[i] * wf32[i] for i in range(k))
                num += (got - ref) ** 2
                den += ref * ref
        assert (num / den) ** 0.5 < 1e-3, f"bits={bits} gs={gs} rel_l2={(num/den)**0.5}"


if __name__ == "__main__":
    test_wiring_and_structure()
    test_affine_dequant_parity()
    print("ALL_GATHER_QMM_TILE_AFFINE_COOPMAT16_F16_TESTS_PASS")
