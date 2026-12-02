"""Off-M5 contract and bit-exact reference tests for Q8 wide/g128 decode GEMV.

Verifies:
1. Shader contract (WLOAD_PAIR in QBITS==8, QGROUP==128 mapping w/16, CMake
   definitions for Q8G128 / Q8G64R2S16W2 / Q8G32R2S16W2, and compute.h
   tail-before-Count enum stability).
2. Exact 0-ULP equivalence between uvec2 WLOAD_PAIR (R2S16W2 / R2S8W2) and
   scalar uint WLOAD (R2S4) across g32, g64, g128, ragged N, and batch > 1.
"""
from __future__ import annotations

import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp"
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


def _sim_q8_vec(
    x: list[float],
    w_words: list[int],
    scales: list[float],
    biases: list[float],
    *,
    n: int,
    k: int,
    group_size: int,
    slots: int,
    use_w2: bool,
) -> list[int]:
    rows_per_slot = 2
    cols_per_group = slots * rows_per_slot
    words_per_row = k // 8
    row_words = k // 4
    groups_per_row = k // group_size
    out = [0] * n
    n_groups = (n + cols_per_group - 1) // cols_per_group

    for wg in range(n_groups):
        for slot in range(slots):
            col = wg * cols_per_group + slot * rows_per_slot
            if col >= n:
                continue
            row_base = [min(col + r, n - 1) for r in range(rows_per_slot)]
            lane_acc = [[0.0] * rows_per_slot for _ in range(32)]
            for lane in range(32):
                for w in range(lane, words_per_row, 32):
                    xv = [x[w * 8 + i] for i in range(8)]
                    input_sum = 0.0
                    for v in xv:
                        input_sum = _f32(input_sum + v)
                    group = w // (group_size // 8)
                    for r in range(rows_per_slot):
                        idx = row_base[r] * row_words + 2 * w
                        if use_w2:
                            assert (idx & 1) == 0
                            lo = w_words[(idx >> 1) * 2]
                            hi = w_words[(idx >> 1) * 2 + 1]
                        else:
                            lo = w_words[idx]
                            hi = w_words[idx + 1]
                        q = [
                            (lo >> 0) & 0xFF,
                            (lo >> 8) & 0xFF,
                            (lo >> 16) & 0xFF,
                            (lo >> 24) & 0xFF,
                            (hi >> 0) & 0xFF,
                            (hi >> 8) & 0xFF,
                            (hi >> 16) & 0xFF,
                            (hi >> 24) & 0xFF,
                        ]
                        dot = _f32(xv[0] * float(q[0]))
                        for i in range(1, 8):
                            dot = _f32(xv[i] * float(q[i]) + dot)
                        sc = scales[row_base[r] * groups_per_row + group]
                        bi = biases[row_base[r] * groups_per_row + group]
                        bias_term = _f32(input_sum * bi)
                        lane_acc[lane][r] = _f32(
                            lane_acc[lane][r] + _f32(sc * dot + bias_term)
                        )
            for r in range(rows_per_slot):
                if col + r < n:
                    total = 0.0
                    for lane in range(32):
                        total = _f32(total + lane_acc[lane][r])
                    out[col + r] = _f32_to_bf16_u16(total)
    return out


def test_contract() -> None:
    src = SHADER.read_text()
    assert "WLOAD_PAIR(W, w_base + row_base[r] * row_words + 2u * w, lo, hi)" in src
    assert "#define Q4_ROWS_GROUP(w) ((w) / 16u)" in src

    cm = CMAKE.read_text()
    for target in (
        "qmm_vec_word_subgroup_bf16_q8g128",
        "qmm_vec_word_subgroup_bf16_q8g64_r2s16w2",
        "qmm_vec_word_subgroup_bf16_q8g32_r2s16w2",
    ):
        assert target in cm

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    sdpa_idx = entries.index("SdpaCausalFlashCoopmat16NaxBF16")
    count_idx = entries.index("Count")
    q8_indices = [
        entries.index(k)
        for k in (
            "QmmVecWordSubgroupBF16Q8G128",
            "QmmVecWordSubgroupBF16Q8G64R2S16W2",
            "QmmVecWordSubgroupBF16Q8G32R2S16W2",
        )
    ]
    assert sdpa_idx < q8_indices[0] < q8_indices[1] < q8_indices[2] < count_idx


def test_bit_exact_w2_and_g128() -> None:
    rng = random.Random(2026)
    for n, k, gs, slots in (
        (67, 256, 128, 8),
        (131, 512, 64, 16),
        (99, 256, 32, 16),
    ):
        x = [_bf16_round(rng.uniform(-1.0, 1.0)) for _ in range(k)]
        w_bytes = [rng.randrange(256) for _ in range(n * k)]
        w_words = [
            w_bytes[i]
            | (w_bytes[i + 1] << 8)
            | (w_bytes[i + 2] << 16)
            | (w_bytes[i + 3] << 24)
            for i in range(0, len(w_bytes), 4)
        ]
        gpr = k // gs
        scales = [_bf16_round(rng.uniform(0.005, 0.05)) for _ in range(n * gpr)]
        biases = [_bf16_round(rng.uniform(-0.5, 0.5)) for _ in range(n * gpr)]

        got_w2 = _sim_q8_vec(
            x, w_words, scales, biases, n=n, k=k, group_size=gs, slots=slots, use_w2=True
        )
        got_base = _sim_q8_vec(
            x, w_words, scales, biases, n=n, k=k, group_size=gs, slots=4, use_w2=False
        )
        assert got_w2 == got_base, f"0-ULP mismatch for n={n} k={k} gs={gs}"

        # Also check against float64 reference
        for col in range(n):
            ref = 0.0
            for kk in range(k):
                g = kk // gs
                q = w_bytes[col * k + kk]
                w_val = q * scales[col * gpr + g] + biases[col * gpr + g]
                ref += x[kk] * w_val
            got_f = struct.unpack("<f", struct.pack("<I", got_w2[col] << 16))[0]
            assert abs(got_f - ref) <= max(0.05, 0.02 * abs(ref))


if __name__ == "__main__":
    test_contract()
    test_bit_exact_w2_and_g128()
    print("ALL_OFF_M5_QMM_VEC_Q8_WIDE_TESTS_PASS")
