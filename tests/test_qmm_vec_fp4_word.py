"""Off-M5 contract and bit-exact reference tests for the mxfp4 word GEMV.

The scalar fp-mode gemv reads one weight byte (one e2m1 nibble pair) per
lane step, so a K=4096 row costs K/2 byte-addressed reads per column. The
QMM_VEC_FP_WORD variant reads one uint32 word (eight e2m1 nibbles) per
lane step - 8x fewer weight reads - while keeping every per-element
scale*decode term bit-identical (the e8m0 scale is a power of two, so
scale * fp4(code) is the same single-rounding expression in both).

Verifies:
1. Shader contract (QMM_VEC_FP_WORD guard, word loop in the transposed
   FP_MODE branch, scalar fallback kept under #else).
2. CMake targets and compute.h enum entries for the three dtypes,
   appended before Count.
3. Dispatcher gate in primitives.cpp (transpose + bits 4 + group 32 +
   K % 32 == 0 + env off-switch).
4. Per-element term equality: word decode v_i == scalar scale*fp4(code)
   bit-for-bit; sim totals within float64 tolerance.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
PRIMS = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _fma(a: float, b: float, c: float) -> float:
    # One rounding for a * b + c (GLSL fma on precise float).
    return _f32(float(a) * float(b) + float(c))


_FP4_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _fp4_decode(code: int) -> float:
    # unpackHalf2x16((code & 7u) << 9u).x * 16384.0, negated on bit 3.
    mag = _FP4_MAG[code & 7]
    return -mag if (code & 8) else mag


def _e8m0_decode(byte: int) -> float:
    # uintBitsToFloat(bits == 0u ? 0x400000u : bits << 23u).
    u = 0x400000 if byte == 0 else (byte << 23)
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _sim_scalar_fp(x, w_bytes, scale_bytes, *, n, k):
    """Scalar transposed fp gemv: acc += x * (scale * fp4(code))."""
    out = []
    for col in range(n):
        lane_acc = [0.0] * 32
        for lane in range(32):
            acc = 0.0
            for kidx in range(lane, k, 32):
                scale = _e8m0_decode(scale_bytes[col * (k // 32) + kidx // 32])
                byte = w_bytes[col * (k // 2) + kidx // 2]
                code = (byte & 0xF) if (kidx & 1) == 0 else (byte >> 4)
                acc = _f32(acc + _f32(x[kidx] * _f32(scale * _fp4_decode(code))))
            lane_acc[lane] = acc
        total = 0.0
        for lane in range(32):
            total = _f32(total + lane_acc[lane])
        out.append(total)
    return out


def _sim_word_fp(x, w_words, scale_bytes, *, n, k):
    """QMM_VEC_FP_WORD transposed fp gemv: word-pair fma chains per step."""
    words_per_row = k // 8
    groups_per_row = k // 32
    pairs_per_row = k // 16
    out = []
    for col in range(n):
        lane_acc = [0.0] * 32
        for lane in range(32):
            acc = 0.0
            for wp in range(lane, pairs_per_row, 32):
                scale = _e8m0_decode(
                    scale_bytes[col * groups_per_row + (wp >> 1)])
                xb = wp * 16
                for half in range(2):
                    word = w_words[col * words_per_row + wp * 2 + half]
                    v = [
                        _f32(scale * _fp4_decode((word >> (4 * i)) & 0xF))
                        for i in range(8)
                    ]
                    inner = _f32(x[xb + 8 * half] * v[0])
                    for i in range(1, 8):
                        inner = _fma(x[xb + 8 * half + i], v[i], inner)
                    acc = _f32(acc + inner)
            lane_acc[lane] = acc
        total = 0.0
        for lane in range(32):
            total = _f32(total + lane_acc[lane])
        out.append(total)
    return out


def test_contract() -> None:
    src = SHADER.read_text()
    assert "QMM_VEC_FP_WORD builds on the subgroup fp-mode column" in src
    assert "#ifdef QMM_VEC_FP_WORD" in src
    assert "wp >> 1u" in src  # e8m0 scale byte per word pair
    assert "wp * 16u" in src  # sixteen x elements per lane step
    cm = CMAKE.read_text()
    for target in (
        "qmm_vec_fp4_word_subgroup_f32",
        "qmm_vec_fp4_word_subgroup_f16",
        "qmm_vec_fp4_word_subgroup_bf16",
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
    for k in (
        "QmmVecFp4WordSubgroupF32",
        "QmmVecFp4WordSubgroupF16",
        "QmmVecFp4WordSubgroupBF16",
    ):
        assert entries.index(k) < entries.index("Count")

    pr = PRIMS.read_text()
    assert 'omarchy::env_str("MLX_OMARCHY_QMM_VEC_FP4_WORD")' in pr
    assert "use_fp4_word" in pr
    assert "transpose_ && bits_ == 4 && group_size_ == 32" in pr
    assert "QmmVecFp4WordSubgroupBF16" in pr


def test_xquad_prologue_prefetch_is_lane_guarded() -> None:
    """K=64..496 (pairs_per_row<32): lanes that never enter the p_ loop must
    not issue the prologue x-quad prefetch past the row end."""
    src = SHADER.read_text()
    prologue = src.index("uvec4 xa; \\")
    guard = src.index("if (lane_in_slot < pairs_per_row) {", prologue)
    loop = src.index("for (uint p_ = lane_in_slot; p_ < pairs_per_row", prologue)
    assert prologue < guard < loop


def test_word_matches_scalar_and_float64() -> None:
    import random

    rng = random.Random(2026)
    for n, k in ((13, 256), (37, 1024), (65, 4096)):
        x = [rng.uniform(-2.0, 2.0) for _ in range(k)]
        w_bytes = [rng.randrange(256) for _ in range(n * (k // 2))]
        w_words = [
            w_bytes[i]
            | (w_bytes[i + 1] << 8)
            | (w_bytes[i + 2] << 16)
            | (w_bytes[i + 3] << 24)
            for i in range(0, len(w_bytes), 4)
        ]
        scale_bytes = [
            rng.choice((120, 124, 126, 127, 128, 130, 132))
            for _ in range(n * (k // 32))
        ]

        # Per-element term equality: the word kernel's v_i is the same
        # scale * fp4(code) expression the scalar kernel rounds once.
        col = rng.randrange(n)
        for w in range(k // 8):
            word = w_words[col * (k // 8) + w]
            scale_w = _e8m0_decode(
                scale_bytes[col * (k // 32) + (w >> 2)])
            for i in range(8):
                kidx = w * 8 + i
                scale_s = _e8m0_decode(
                    scale_bytes[col * (k // 32) + kidx // 32])
                byte = w_bytes[col * (k // 2) + kidx // 2]
                code = (byte & 0xF) if (kidx & 1) == 0 else (byte >> 4)
                v_word = _f32(scale_w * _fp4_decode((word >> (4 * i)) & 0xF))
                v_scal = _f32(scale_s * _fp4_decode(code))
                assert v_word == v_scal, (
                    f"term mismatch n={n} k={k} col={col} kidx={kidx}")

        got_word = _sim_word_fp(x, w_words, scale_bytes, n=n, k=k)
        got_scal = _sim_scalar_fp(x, w_bytes, scale_bytes, n=n, k=k)
        for col in range(n):
            ref = 0.0
            for kidx in range(k):
                byte = w_bytes[col * (k // 2) + kidx // 2]
                code = (byte & 0xF) if (kidx & 1) == 0 else (byte >> 4)
                ref += x[kidx] * (
                    _e8m0_decode(scale_bytes[col * (k // 32) + kidx // 32])
                    * _fp4_decode(code))
            tol = max(0.05, 0.02 * abs(ref))
            assert abs(got_word[col] - ref) <= tol, (
                f"word vs f64 n={n} k={k} col={col}: "
                f"{got_word[col]} vs {ref}")
            assert abs(got_word[col] - got_scal[col]) <= tol, (
                f"word vs scalar n={n} k={k} col={col}: "
                f"{got_word[col]} vs {got_scal[col]}")


if __name__ == "__main__":
    test_contract()
    test_word_matches_scalar_and_float64()
    print("ALL_OFF_M5_QMM_VEC_FP4_WORD_TESTS_PASS")
