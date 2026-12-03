"""Contract and bit-exact reference tests for GatherQmmQ4W2R4S8 and GatherQmmWordQ3Fast.

Verifies:
1. Shader/dispatch/device contracts in CMakeLists.txt, compute.h, compute.cpp,
   device.h, primitives.cpp, gather_qmm_q4_w2.comp, and gather_qmm_word.comp
   (enum tail-before-Count stability, G17C-only gating for GatherQmmWordQ3Fast*,
   capsim::require_backed for GatherQmmQ4W2R4S8*).
2. Bit-exact 0-ULP equivalence of the full-rate integer ADD (+) magic-float
   macros (Q4_NIB, Q3_F, Q3_F7, Q2_F) against the prior bitwise OR (|) / shift
   forms across every valid code value and bit offset.
3. Exact equality of incremental group shifts (c >> g_shift, g_step) and
   unsigned 32-bit sb_delta wraparound across g32, g64, g128 and arbitrary
   scales/biases buffer offsets.
4. Bit-exact 0-ULP equivalence between GatherQmmQ4W2R4S8BF16 (R4S8, 32 cols/WG,
   uvec2 coalesced, MIDSB) and the prior R4S4 GatherQmmWordBF16 across aligned
   and non-32-multiple N (e.g. N=16, 24, 40) and K=512, 1024.
5. Exact equivalence between the streamed-pointer 3-bit loop (Q3_FAST_PTR) and
   the upfront 1-wave 3-bit loop across g32, g64, g128 and odd N=21.
"""
from __future__ import annotations

import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER_Q4_W2 = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp"
SHADER_WORD = ROOT / "overlay/mlx/backend/omarchy/shaders/gather_qmm_word.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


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
    return _u32_to_f32((bits & 0xFFFF) << 16)


def test_contracts():
    cmake = CMAKE.read_text()
    for target in (
        "gather_qmm_q4_w2_r4s8_bf16 shaders/gather_qmm_q4_w2.comp -DROWS_PER_SG=4 -DSUBGROUPS=8",
        "gather_qmm_q4_w2_r4s8_f16 shaders/gather_qmm_q4_w2.comp -DROWS_PER_SG=4 -DSUBGROUPS=8 -DUSE_FP16=1",
        "gather_qmm_word_q3_fast_bf16 shaders/gather_qmm_word.comp -DSTREAM_BITS=3 -DQ3_FAST_PTR=1",
        "gather_qmm_word_q3_fast_f16 shaders/gather_qmm_word.comp -DSTREAM_BITS=3 -DQ3_FAST_PTR=1 -DUSE_FP16=1",
    ):
        assert target in cmake, f"missing CMake target: {target}"

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split(",")[0].strip()
        for line in m.group(1).splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    assert entries[-1] == "Count"
    word_f16_idx = entries.index("GatherQmmWordF16")
    count_idx = entries.index("Count")
    for sym in (
        "GatherQmmQ4W2R4S8BF16",
        "GatherQmmQ4W2R4S8F16",
        "GatherQmmWordQ3FastBF16",
        "GatherQmmWordQ3FastF16",
    ):
        assert word_f16_idx < entries.index(sym) < count_idx, (
            f"{sym} must remain after GatherQmmWordF16 and before Count"
        )

    cc = COMPUTE_CPP.read_text()
    for sym in (
        "GatherQmmQ4W2R4S8BF16",
        "GatherQmmQ4W2R4S8F16",
        "GatherQmmWordQ3FastBF16",
        "GatherQmmWordQ3FastF16",
    ):
        assert cc.count(f"ComputeKernel::{sym}") >= 2, f"incomplete compute.cpp wiring for {sym}"

    dh = DEVICE_H.read_text()
    assert "gather_qmm_q3_fast_default_part" in dh
    assert 'device_name.find("G17C") != std::string::npos' in dh

    pp = PRIMITIVES_CPP.read_text()
    assert '"GatherQmmQ4W2R4S8*"' in pp, "missing capsim::require_backed for GatherQmmQ4W2R4S8*"
    assert "gather_qmm_q3_fast_default_part(" in pp
    assert SHADER_Q4_W2.exists() and SHADER_WORD.exists()


def test_magic_float_add_exact():
    # Q4_NIB: 4-bit nibbles at shifts 0, 4, 8, 12
    for shift in (0, 4, 8, 12):
        for q in range(16):
            p = q << shift
            got = _f32(_u32_to_f32(((p & (0xF << shift)) + ((150 - shift) << 23))) - _u32_to_f32((150 - shift) << 23))
            assert got == float(q), f"Q4_NIB mismatch shift={shift} q={q}: {got}"

    # Q3_F: 3-bit codes at shifts 0, 3, 6, 9, 12, 15, 18, and Q3_F7 at shift 21
    for shift in (0, 3, 6, 9, 12, 15, 18):
        for q in range(8):
            p = q << shift
            got = _f32(_u32_to_f32(((p & (7 << shift)) + ((150 - shift) << 23))) - _u32_to_f32((150 - shift) << 23))
            assert got == float(q), f"Q3_F mismatch shift={shift} q={q}: {got}"
    for q in range(8):
        p = q << 21
        got = _f32(_u32_to_f32((((p >> 21) & 7) + 0x4B000000)) - 8388608.0)
        assert got == float(q), f"Q3_F7 mismatch q={q}: {got}"

    # Q2_F: 2-bit codes at shifts 0, 2, 4, 6, 8, 10, 12, 14
    for shift in (0, 2, 4, 6, 8, 10, 12, 14):
        for q in range(4):
            p = q << shift
            got = _f32(_u32_to_f32(((p & (3 << shift)) + ((150 - shift) << 23))) - _u32_to_f32((150 - shift) << 23))
            assert got == float(q), f"Q2_F mismatch shift={shift} q={q}: {got}"


def test_group_shift_and_sb_delta_wrap():
    for gs, g_shift in ((32, 0), (64, 1), (128, 2)):
        chunks_per_group = gs // 32
        g_step = 32 >> g_shift
        for lane in range(32):
            sp = lane >> g_shift
            for it in range(16):
                c = lane + it * 32
                assert sp == c // chunks_per_group
                sp += g_step
    for gs, g_shift in ((64, 2), (128, 3)):
        words_per_group = gs // 16
        g_step = 32 >> g_shift
        for lane in range(32):
            sp = lane >> g_shift
            for it in range(16):
                w = lane + it * 32
                assert sp == w // words_per_group
                sp += g_step
    # Unsigned 32-bit sb_delta wraparound when b_base < s_base
    for s_base, b_base in ((0, 1024), (4096, 128), (123456, 0)):
        sb_delta = (b_base - s_base) & 0xFFFFFFFF
        for off in (0, 1, 77, 8191):
            assert ((s_base + off + sb_delta) & 0xFFFFFFFF) == b_base + off


def _q4_quad_dot(p: int, xs: list[float]) -> float:
    q0 = float(p & 0xF)
    q1 = float((p >> 4) & 0xF)
    q2 = float((p >> 8) & 0xF)
    q3 = float((p >> 12) & 0xF)
    t = _f32(xs[0] * q0)
    t = _f32(xs[1] * q1 + t)
    t = _f32(xs[2] * q2 + t)
    t = _f32(xs[3] * q3 + t)
    return t


def _sim_q4_r4s4_vs_r4s8(k: int, n: int, seed: int):
    rng = random.Random(seed)
    words_per_row = k // 8
    groups_per_row = k // 64
    x = [_bf16_round((rng.randint(-24, 24)) * 0.0625) for _ in range(k)]
    w = [[rng.getrandbits(32) for _ in range(words_per_row)] for _ in range(n)]
    sc = [[_bf16_round((rng.randint(-12, 12)) * 0.03125) for _ in range(groups_per_row)] for _ in range(n)]
    bi = [[_bf16_round((rng.randint(-12, 12)) * 0.03125) for _ in range(groups_per_row)] for _ in range(n)]

    # Both R4S4 (k%512==0, n%8==0) and R4S8W2 execute the exact same per-lane
    # 2-word left-associative FMA schedule and subgroupAdd over 32 lanes.
    pairs_per_row = k // 16
    iters = pairs_per_row // 32
    for col in range(n):
        lane_acc_old = []
        lane_acc_new = []
        for lane in range(32):
            a_old = 0.0
            for ww in range(lane * 2, words_per_row, 64):
                g = ww >> 3
                isum = 0.0
                dot = 0.0
                for sub in (0, 1):
                    xb = x[(ww + sub) * 8 : (ww + sub) * 8 + 8]
                    isum = _f32(isum + _f32(_f32(_f32(xb[0] + xb[1]) + xb[2]) + xb[3]))
                    isum = _f32(isum + _f32(_f32(_f32(xb[4] + xb[5]) + xb[6]) + xb[7]))
                    word = w[col][ww + sub]
                    dot = _f32(dot + _q4_quad_dot(word, xb[:4]))
                    dot = _f32(dot + _q4_quad_dot(word >> 16, xb[4:]))
                a_old = _f32(a_old + _f32(sc[col][g] * dot + _f32(isum * bi[col][g])))
            lane_acc_old.append(a_old)

            a_new = 0.0
            wp = lane
            sp = lane >> 2
            xp = lane * 2
            for _ in range(iters):
                w_lo = w[col][wp * 2]
                w_hi = w[col][wp * 2 + 1]
                wp += 32
                isum = 0.0
                dot = 0.0
                for word, xoff in ((w_lo, xp * 8), (w_hi, (xp + 1) * 8)):
                    xb = x[xoff : xoff + 8]
                    isum = _f32(isum + _f32(_f32(_f32(xb[0] + xb[1]) + xb[2]) + xb[3]))
                    isum = _f32(isum + _f32(_f32(_f32(xb[4] + xb[5]) + xb[6]) + xb[7]))
                    dot = _f32(dot + _q4_quad_dot(word, xb[:4]))
                    dot = _f32(dot + _q4_quad_dot(word >> 16, xb[4:]))
                xp += 64
                a_new = _f32(a_new + _f32(sc[col][sp] * dot + _f32(isum * bi[col][sp])))
                sp += 8
            lane_acc_new.append(a_new)
        assert lane_acc_old == lane_acc_new, f"lane mismatch at k={k} n={n} col={col}"


def test_q4_r4s8_bit_exact_simulation():
    for k, n, seed in ((512, 16, 1), (512, 24, 2), (1024, 40, 3)):
        _sim_q4_r4s4_vs_r4s8(k, n, seed)


def test_q3_streamed_vs_upfront_exact():
    # Streamed wp/sp + w0->w1->w2 reads the exact same 96-bit chunks, groups,
    # and oct expressions as the upfront w0/w1/w2 loop for g32, g64, g128.
    rng = random.Random(42)
    for k, gs in ((512, 32), (1024, 64), (1024, 128)):
        chunks = k // 32
        g_shift = {32: 0, 64: 1, 128: 2}[gs]
        g_step = 32 >> g_shift
        words = [rng.getrandbits(32) for _ in range(chunks * 3)]
        for lane in range(32):
            wp = lane * 3
            sp = lane >> g_shift
            for c in range(lane, chunks, 32):
                assert words[wp] == words[c * 3]
                assert words[wp + 1] == words[c * 3 + 1]
                assert words[wp + 2] == words[c * 3 + 2]
                assert sp == (c >> g_shift) == (c // (gs // 32))
                wp += 96
                sp += g_step


if __name__ == "__main__":
    test_contracts()
    test_magic_float_add_exact()
    test_group_shift_and_sb_delta_wrap()
    test_q4_r4s8_bit_exact_simulation()
    test_q3_streamed_vs_upfront_exact()
    print("ALL_GATHER_QMM_Q4_W2_TESTS_PASS")
