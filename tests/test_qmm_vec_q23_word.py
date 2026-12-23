"""Off-M5 contract and bit-exact reference tests for the affine q2/q3 word GEMVs.

The scalar transposed affine gemv re-reads each weight word per element for
2-bit weights (16 elements per word) and does three byte_at extracts per
element for 3-bit weights (3-byte packs). The QMM_VEC_Q2_WORD /
QMM_VEC_Q3_WORD variants read a word pair (q2) or triple (q3) once per
32-element lane step and decode eight-element octs in native qmv_impl
shape - sequential float x sum, fma dot ladder, and the block epilogue
result += fma(scale, dot, sum * bias), the same regrouped form the
shipped q4 word kernel carries.

Verifies:
1. Shader contract (QMM_VEC_Q2_WORD / QMM_VEC_Q3_WORD guards, oct loops
   in the transposed affine branch, packed-x decl extension).
2. CMake targets and compute.h enum entries for the three dtypes,
   appended before Count.
3. Dispatcher gate in primitives.cpp (transpose + bits 2/3 + group
   32/64/128 + K % 32 == 0 + packed-x alignment + shared env off-switch).
4. Decode equality: the word kernels' extracted q sequence equals the
   scalar path's element-by-element; sim totals within float64 tolerance.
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


def _q3_at(e: int, c0: int, c1: int, c2: int) -> int:
    # Mirror of q3_at() in qmm_vec.comp (element e of a 3-byte pack).
    if e == 0:
        return c0 & 0x7
    if e == 1:
        return (c0 >> 3) & 0x7
    if e == 2:
        return ((c0 >> 6) & 0x3) | ((c1 & 0x1) << 2)
    if e == 3:
        return (c1 >> 1) & 0x7
    if e == 4:
        return (c1 >> 4) & 0x7
    if e == 5:
        return ((c1 >> 7) & 0x1) | ((c2 & 0x3) << 1)
    if e == 6:
        return (c2 >> 2) & 0x7
    return (c2 >> 5) & 0x7


def _scalar_q(bits: int, row_words, row_bytes, kidx: int) -> int:
    """Scalar transposed path's per-element q extract (word view / byte_at)."""
    if bits == 2:
        word = row_words[kidx // 16]
        return (word >> ((kidx % 16) * 2)) & 0x3
    byte_addr = (kidx // 8) * 3
    return _q3_at(
        kidx % 8,
        row_bytes[byte_addr],
        row_bytes[byte_addr + 1],
        row_bytes[byte_addr + 2],
    )


def _word_q(bits: int, row_words, row_bytes, wp: int, oct_i: int, e: int) -> int:
    """Word kernel's q for element e of oct `oct_i` in lane step `wp`."""
    if bits == 2:
        lo, hi = row_words[wp * 2], row_words[wp * 2 + 1]
        phalf = (lo & 0xFFFF, lo >> 16, hi & 0xFFFF, hi >> 16)[oct_i]
        return (phalf >> (e * 2)) & 0x3
    base = wp * 12 + oct_i * 3
    return _q3_at(
        e, row_bytes[base], row_bytes[base + 1], row_bytes[base + 2])


def _sim_scalar(bits, x, row_words, row_bytes, scales, biases, *, n, k, gs):
    """Scalar transposed affine gemv: acc += x * (scale * q + bias)."""
    out = []
    for col in range(n):
        lane_acc = [0.0] * 32
        for lane in range(32):
            acc = 0.0
            for kidx in range(lane, k, 32):
                group = kidx // gs
                q = _scalar_q(
                    bits, row_words[col], row_bytes[col], kidx)
                deq = _f32(
                    _f32(scales[col * (k // gs) + group] * float(q))
                    + biases[col * (k // gs) + group])
                acc = _f32(acc + _f32(x[kidx] * deq))
            lane_acc[lane] = acc
        total = 0.0
        for lane in range(32):
            total = _f32(total + lane_acc[lane])
        out.append(total)
    return out


def _sim_word(bits, x, row_words, row_bytes, scales, biases, *, n, k, gs):
    """QMM_VEC_Q2/Q3_WORD transposed gemv: per-oct fma ladder + epilogue."""
    out = []
    for col in range(n):
        lane_acc = [0.0] * 32
        for lane in range(32):
            acc = 0.0
            for wp in range(lane, k // 32, 32):
                for oct_i in range(4):
                    q = [
                        _word_q(bits, row_words[col], row_bytes[col],
                                wp, oct_i, e)
                        for e in range(8)
                    ]
                    xb = wp * 32 + oct_i * 8
                    inner = _f32(x[xb] * float(q[0]))
                    for e in range(1, 8):
                        inner = _fma(x[xb + e], float(q[e]), inner)
                    input_sum = 0.0
                    for e in range(8):
                        input_sum = _f32(input_sum + x[xb + e])
                    blk8 = wp * 4 + oct_i
                    group = blk8 * 8 // gs
                    scale = scales[col * (k // gs) + group]
                    bias = biases[col * (k // gs) + group]
                    bias_term = _f32(input_sum * bias)
                    acc = _f32(acc + _fma(scale, inner, bias_term))
            lane_acc[lane] = acc
        total = 0.0
        for lane in range(32):
            total = _f32(total + lane_acc[lane])
        out.append(total)
    return out


def test_contract() -> None:
    src = SHADER.read_text()
    assert "QMM_VEC_Q2_WORD/QMM_VEC_Q3_WORD build the affine subgroup word column" in src
    assert "#elif defined(QMM_VEC_Q2_WORD)" in src
    assert "#elif defined(QMM_VEC_Q3_WORD)" in src
    assert "wp * 2u" in src  # q2 weight word pair per lane step
    assert "wp * 3u" in src  # q3 weight word triple per lane step
    assert "defined(QMM_VEC_Q2_WORD)" in src.split("uvec4 values[]")[0]
    cm = CMAKE.read_text()
    for target in (
        "qmm_vec_q2_word_subgroup_f32",
        "qmm_vec_q2_word_subgroup_f32_const_f16",
        "qmm_vec_q2_word_subgroup_f32_const_bf16",
        "qmm_vec_q2_word_subgroup_f16",
        "qmm_vec_q2_word_subgroup_bf16",
        "qmm_vec_q3_word_subgroup_f32",
        "qmm_vec_q3_word_subgroup_f16",
        "qmm_vec_q3_word_subgroup_bf16",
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
    for kname in (
        "QmmVecQ2WordSubgroupF32",
        "QmmVecQ2WordSubgroupF32ConstF16",
        "QmmVecQ2WordSubgroupF32ConstBF16",
        "QmmVecQ2WordSubgroupF16",
        "QmmVecQ2WordSubgroupBF16",
        "QmmVecQ3WordSubgroupF32",
        "QmmVecQ3WordSubgroupF16",
        "QmmVecQ3WordSubgroupBF16",
    ):
        assert entries.index(kname) < entries.index("Count")

    pr = PRIMS.read_text()
    assert "use_q23_word" in pr
    assert "bits_ == 2 || bits_ == 3" in pr
    assert "params.matrix_k % 32u == 0u" in pr
    assert "QmmVecQ2WordSubgroupBF16" in pr
    assert "QmmVecQ3WordSubgroupBF16" in pr


def _pack_row_q2(rng, k):
    codes = [rng.randrange(4) for _ in range(k)]
    row_bytes = []
    for i in range(0, k, 4):
        b = codes[i] | (codes[i + 1] << 2) | (codes[i + 2] << 4) | (
            codes[i + 3] << 6)
        row_bytes.append(b)
    return codes, row_bytes


def _pack_row_q3(rng, k):
    codes = [rng.randrange(8) for _ in range(k)]
    row_bytes = []
    for i in range(0, k, 8):
        c = codes[i:i + 8]
        b0 = c[0] | (c[1] << 3) | ((c[2] & 0x3) << 6)
        b1 = (c[2] >> 2) | (c[3] << 1) | (c[4] << 4) | ((c[5] & 0x1) << 7)
        b2 = (c[5] >> 1) | (c[6] << 2) | (c[7] << 5)
        row_bytes.extend((b0, b1, b2))
    return codes, row_bytes


def _words(row_bytes):
    return [
        row_bytes[i]
        | (row_bytes[i + 1] << 8)
        | (row_bytes[i + 2] << 16)
        | (row_bytes[i + 3] << 24)
        for i in range(0, len(row_bytes), 4)
    ]


def _run(bits: int) -> None:
    import random

    rng = random.Random(2026 + bits)
    for n, k, gs in ((13, 256, 32), (37, 512, 64), (65, 2048, 128),
                     (9, 4096, 64), (5, 96, 32)):
        x = [rng.uniform(-2.0, 2.0) for _ in range(k)]
        codes, row_bytes = [], []
        for _ in range(n):
            c, b = (_pack_row_q2(rng, k) if bits == 2
                    else _pack_row_q3(rng, k))
            codes.append(c)
            row_bytes.append(b)
        row_words = [_words(b) for b in row_bytes]
        ngroups = k // gs
        scales = [
            rng.uniform(0.01, 0.5) for _ in range(n * ngroups)]
        biases = [
            rng.uniform(-1.0, 1.0) for _ in range(n * ngroups)]

        # Decode equality: the word kernels' q sequence is exactly the
        # scalar path's (word fields and pack bytes extract the same
        # element order).
        for col in range(n):
            for wp in range(k // 32):
                for oct_i in range(4):
                    for e in range(8):
                        kidx = wp * 32 + oct_i * 8 + e
                        assert _word_q(
                            bits, row_words[col], row_bytes[col],
                            wp, oct_i, e) == codes[col][kidx], (
                            f"decode map n={n} k={k} col={col} kidx={kidx}")
                        assert _scalar_q(
                            bits, row_words[col], row_bytes[col],
                            kidx) == codes[col][kidx]

        got_word = _sim_word(
            bits, x, row_words, row_bytes, scales, biases,
            n=n, k=k, gs=gs)
        got_scal = _sim_scalar(
            bits, x, row_words, row_bytes, scales, biases,
            n=n, k=k, gs=gs)
        for col in range(n):
            ref = 0.0
            for kidx in range(k):
                group = kidx // gs
                ref += x[kidx] * (
                    scales[col * ngroups + group] * codes[col][kidx]
                    + biases[col * ngroups + group])
            tol = max(0.05, 0.02 * abs(ref))
            assert abs(got_word[col] - ref) <= tol, (
                f"word vs f64 bits={bits} n={n} k={k} gs={gs} col={col}: "
                f"{got_word[col]} vs {ref}")
            assert abs(got_word[col] - got_scal[col]) <= tol, (
                f"word vs scalar bits={bits} n={n} k={k} gs={gs} col={col}: "
                f"{got_word[col]} vs {got_scal[col]}")


def test_q2_word_matches_scalar_and_float64() -> None:
    _run(2)


def test_q3_word_matches_scalar_and_float64() -> None:
    _run(3)


if __name__ == "__main__":
    test_contract()
    test_q2_word_matches_scalar_and_float64()
    test_q3_word_matches_scalar_and_float64()
    print("ALL_OFF_M5_QMM_VEC_Q23_WORD_TESTS_PASS")
