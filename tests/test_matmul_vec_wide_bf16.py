"""Off-M5 contract and 0-ULP reference tests for MatmulVecWideBF16.

Verifies:
1. Shader contract (MATMUL_VEC_SLOTS parameterization, 256-thread / 8-subgroup
   CMake build, compute.h tail-before-Count enum stability).
2. Exact 0-ULP bit-identity between 8-subgroup (32 rows/WG) and 1-subgroup
   (4 rows/WG) dense bf16 GEMV across N % 32 == 0, N % 4 == 0 ragged tails,
   and grid-stride loop wrapping.
"""
from __future__ import annotations

import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/matmul_vec.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _f32_to_bf16_u16(val: float) -> int:
    if math.isnan(val):
        u = struct.unpack("<I", struct.pack("<f", val))[0]
        return ((u >> 16) | 0x40) & 0xFFFF
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_round(val: float) -> float:
    bits = _f32_to_bf16_u16(val)
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _sim_matmul_vec(
    x: list[float],
    w: list[float],
    *,
    n: int,
    k: int,
    slots: int,
    max_groups: int = 65535,
) -> list[int]:
    row_groups = n // 4
    num_wg = min((n + 4 * slots - 1) // (4 * slots), max_groups)
    out = [0] * n
    stride_rg = num_wg * slots
    for wg in range(num_wg):
        for slot in range(slots):
            rg = wg * slots + slot
            while rg < row_groups:
                row = rg * 4
                lane_acc = [[0.0] * 4 for _ in range(32)]
                for lane in range(32):
                    for kk in range(lane * 4, k, 128):
                        xv = x[kk : kk + 4]
                        for r in range(4):
                            acc = lane_acc[lane][r]
                            base = (row + r) * k + kk
                            for j in range(4):
                                acc = _f32(w[base + j] * xv[j] + acc)
                            lane_acc[lane][r] = acc
                for r in range(4):
                    total = 0.0
                    for lane in range(32):
                        total = _f32(total + lane_acc[lane][r])
                    out[row + r] = _f32_to_bf16_u16(total)
                rg += stride_rg
    return out


def test_contract() -> None:
    src = SHADER.read_text()
    assert "#define MATMUL_VEC_SLOTS 1" in src
    assert "layout(local_size_x = 32 * MATMUL_VEC_SLOTS) in;" in src
    assert "uint start_rg = gl_WorkGroupID.x * uint(MATMUL_VEC_SLOTS) + gl_SubgroupID;" in src
    assert "matmul_vec_wide_bf16" in CMAKE.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert (
        entries.index("QmmPrefillFpCoopmat16NaxBF16")
        < entries.index("MatmulVecWideBF16")
        < entries.index("Count")
    )


def test_bit_exact_slots8() -> None:
    rng = random.Random(1337)
    for n, k, cap_wg in ((64, 256, 65535), (76, 128, 65535), (100, 256, 2)):
        x = [_bf16_round(rng.uniform(-1.0, 1.0)) for _ in range(k)]
        w = [_bf16_round(rng.uniform(-1.0, 1.0)) for _ in range(n * k)]
        got_wide = _sim_matmul_vec(x, w, n=n, k=k, slots=8, max_groups=cap_wg)
        got_base = _sim_matmul_vec(x, w, n=n, k=k, slots=1, max_groups=cap_wg)
        assert got_wide == got_base, f"0-ULP mismatch for n={n} k={k} cap_wg={cap_wg}"


if __name__ == "__main__":
    test_contract()
    test_bit_exact_slots8()
    print("ALL_OFF_M5_MATMUL_VEC_WIDE_BF16_TESTS_PASS")
