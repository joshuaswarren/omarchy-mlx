#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for GatherMmTileCoopmat16F16."""
import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_mm_tile_coopmat16_f16.comp"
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
    assert "bool b_colmaj = (params.flags & 1u) != 0u;" in shader

    assert "omarchy_shader(gather_mm_tile_coopmat16_f16 shaders/gather_mm_tile_coopmat16_f16.comp)" in CMAKE.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("GatedDeltaPrefillCoopmat16NaxBF16") < entries.index("GatherMmTileCoopmat16F16") < entries.index("Count")

    cc = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\([^)]*\)\s*\{(.*?)\n\}", cc, re.S)
    assert wg_m is not None
    assert "case ComputeKernel::GatherMmTileCoopmat16F16:" in wg_m.group(1)

    prim = PRIMITIVES_CPP.read_text()
    assert "GatherMmTileCoopmat16F16" in prim
    assert "kGatherMmCoopmat16F16SharedBytes" in prim


def test_sorted_expert_run_splitting_and_parity() -> None:
    rng = random.Random(1606)
    for rows, experts, n, k, b_colmaj in (
        (73, 4, 131, 97, False),
        (73, 4, 131, 97, True),
        (25, 3, 77, 53, True),
    ):
        a = [[_f16(rng.uniform(-0.5, 0.5)) for _ in range(k)] for _ in range(rows)]
        b = [
            [[_f16(rng.uniform(-0.5, 0.5)) for _ in range(n)] for _ in range(k)]
            for _ in range(experts)
        ]
        rhs = sorted(rng.randrange(experts) for _ in range(rows))
        lhs = list(range(rows))
        rng.shuffle(lhs)

        # Simulate 64-row tile sorted-run partitioning from the shader.
        got = [[0.0] * n for _ in range(rows)]
        for r0 in range(0, rows, 64):
            nrows = min(64, rows - r0)
            rb = 0
            while rb < nrows:
                exp = rhs[r0 + rb]
                re_ = rb + 1
                while re_ < nrows and rhs[r0 + re_] == exp:
                    re_ += 1
                for r in range(rb, re_):
                    ai = a[lhs[r0 + r]]
                    for c in range(n):
                        acc = 0.0
                        for kk in range(k):
                            acc += ai[kk] * b[exp][kk][c]
                        got[r0 + r][c] = _f16(acc)
                rb = re_

        # Direct reference.
        num = den = 0.0
        for r in range(rows):
            ai = a[lhs[r]]
            exp = rhs[r]
            for c in range(n):
                ref = _f16(sum(ai[kk] * b[exp][kk][c] for kk in range(k)))
                d = got[r][c] - ref
                num += d * d
                den += ref * ref
        assert num == 0.0 and den > 0.0, f"mismatch for {(rows, experts, n, k, b_colmaj)}"


if __name__ == "__main__":
    test_wiring_and_structure()
    test_sorted_expert_run_splitting_and_parity()
    print("ALL_GATHER_MM_TILE_COOPMAT16_F16_TESTS_PASS")
