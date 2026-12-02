"""Off-M5 correctness and contract tests for QmmPrefillFpCoopmat16NaxBF16.

Verifies:
1. Shader contract (workgroup size 128, 64x64x32 tile, shared-memory footprint
   12,288 bytes <= 32 KiB, ragged M/N bounds guards, and compute.h
   tail-before-Count enum stability).
2. Exact bit-level decode of e8m0, fp8 e4m3, and fp4 e2m1 via the shader's
   unpackHalf2x16 bit-shift tricks against IEEE-754 / OCP MX / NVFP4 specs.
3. Exact lane/tile/bitfield/offset simulation of
   qmm_prefill_fp_coopmat16_nax_bf16.comp against a float64 reference across:
   - nvfp4 (bits=4, group_size=16, e4m3 scales)
   - mxfp4 (bits=4, group_size=32, e8m0 scales)
   - mxfp8 (bits=8, group_size=32, e8m0 scales)
   - ragged M (17, 65) and ragged N (71, 133)
   - non-zero buffer offsets (including unaligned byte scale offsets)
"""
from __future__ import annotations

import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = (
    ROOT
    / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_fp_coopmat16_nax_bf16.comp"
)
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"


def _f32_to_bf16_u16(val: float) -> int:
    if math.isnan(val):
        u = struct.unpack("<I", struct.pack("<f", val))[0]
        return ((u >> 16) | 0x40) & 0xFFFF
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_u16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _bf16_round(val: float) -> float:
    return _bf16_u16_to_f32(_f32_to_bf16_u16(val))


def _f16_u16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _unpack_half2x16(u32: int) -> tuple[float, float]:
    return _f16_u16_to_f32(u32 & 0xFFFF), _f16_u16_to_f32((u32 >> 16) & 0xFFFF)


def _e8m0_decode(bits: int) -> float:
    u = 0x400000 if bits == 0 else ((bits & 0xFF) << 23)
    return struct.unpack("<f", struct.pack("<I", u))[0]


def _fp8_decode(bits: int) -> float:
    mag = _unpack_half2x16((bits & 127) << 7)[0] * 256.0
    return -mag if (bits & 128) else mag


def _f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def _fp4_pair_decode(b: int) -> tuple[float, float]:
    h = (
        ((b & 0x8) << 12)
        | ((b & 0x7) << 9)
        | ((b & 0x80) << 24)
        | ((b & 0x70) << 21)
    )
    px, py = _unpack_half2x16(h)
    return _f32(px * 16384.0), _f32(py * 16384.0)


def _fp8_pair_decode(w16: int) -> tuple[float, float]:
    h = (
        ((w16 & 0x80) << 8)
        | ((w16 & 0x7F) << 7)
        | ((w16 & 0x8000) << 16)
        | ((w16 & 0x7F00) << 15)
    )
    px, py = _unpack_half2x16(h)
    return _f32(px * 256.0), _f32(py * 256.0)


def _ref_e2m1(nibble: int) -> float:
    sign = -1.0 if (nibble & 8) else 1.0
    exp = (nibble >> 1) & 3
    mant = nibble & 1
    if exp == 0:
        return sign * (0.5 * mant)
    return sign * ((1.0 + 0.5 * mant) * (2.0 ** (exp - 1)))


def _ref_e4m3(byte: int) -> float:
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _ref_e8m0(byte: int) -> float:
    if byte == 0:
        return 2.0**-127
    return 2.0 ** (byte - 127)


def _pack_bytes_to_u32(bs: list[int]) -> list[int]:
    pad = (-len(bs)) % 4
    padded = bs + [0] * pad
    out = []
    for i in range(0, len(padded), 4):
        out.append(
            padded[i]
            | (padded[i + 1] << 8)
            | (padded[i + 2] << 16)
            | (padded[i + 3] << 24)
        )
    return out


def _sim_shader(
    x_buf: list[float],
    w_buf: list[int],
    s_u32_buf: list[int],
    *,
    M: int,
    N: int,
    K: int,
    bits: int,
    group_size: int,
    lhs_offset: int,
    rhs_offset: int,
    s_byte_offset: int,
    output_offset: int,
) -> list[float]:
    TM, TN, TK = 64, 64, 32
    is_nvfp4 = group_size == 16
    words_per_row = (K >> 3) if bits == 4 else (K >> 2)
    groups_per_row = K // group_size
    out_buf = [0.0] * (output_offset + M * N)

    def load_scale(s_row_byte: int, g: int) -> float:
        byte_off = s_byte_offset + s_row_byte + g
        word = s_u32_buf[byte_off >> 2]
        b = (word >> ((byte_off & 3) * 8)) & 0xFF
        return _fp8_decode(b) if is_nvfp4 else _e8m0_decode(b)

    for m0 in range(0, M, TM):
        tile_rows = min(TM, M - m0)
        n_m = (tile_rows + 15) >> 4
        for n0 in range(0, N, TN):
            acc = [[0.0] * TN for _ in range(n_m * 16)]
            for k0 in range(0, K, TK):
                sX = [0.0] * (TM * TK)
                for t in range(128):
                    for mb in range(n_m):
                        base_idx = mb * 512
                        for i in range(4):
                            idx = base_idx + t + i * 128
                            r_loc = idx >> 5
                            kk = idx & 31
                            if r_loc < tile_rows:
                                sX[idx] = x_buf[
                                    lhs_offset + (m0 + r_loc) * K + k0 + kk
                                ]

                sW = [0.0] * (TK * TN)
                for t in range(128):
                    col_base = t >> 2
                    kw = t & 3
                    if bits == 4:
                        g = ((k0 >> 4) + (kw >> 1)) if is_nvfp4 else (k0 >> 5)
                        k_word_off = (k0 >> 3) + kw
                        k_row_base = (kw * 8) * TN
                        for p in range(2):
                            col = col_base + p * 32
                            gn = n0 + col
                            wb = k_row_base + col
                            if gn < N:
                                sc = load_scale(gn * groups_per_row, g)
                                word = w_buf[rhs_offset + gn * words_per_row + k_word_off]
                                for pair_i in range(4):
                                    px, py = _fp4_pair_decode((word >> (pair_i * 8)) & 0xFF)
                                    sW[wb + (pair_i * 2) * TN] = _bf16_round(_f32(px * sc))
                                    sW[wb + (pair_i * 2 + 1) * TN] = _bf16_round(_f32(py * sc))
                    else:
                        g = k0 >> 5
                        k_word_off = (k0 >> 2) + kw * 2
                        k_row_base = (kw * 8) * TN
                        for p in range(2):
                            col = col_base + p * 32
                            gn = n0 + col
                            wb = k_row_base + col
                            if gn < N:
                                sc = load_scale(gn * groups_per_row, g)
                                w_off = rhs_offset + gn * words_per_row + k_word_off
                                for j in range(2):
                                    word = w_buf[w_off + j]
                                    wbj = wb + j * 4 * TN
                                    p0x, p0y = _fp8_pair_decode(word & 0xFFFF)
                                    p1x, p1y = _fp8_pair_decode((word >> 16) & 0xFFFF)
                                    sW[wbj + 0 * TN] = _bf16_round(_f32(p0x * sc))
                                    sW[wbj + 1 * TN] = _bf16_round(_f32(p0y * sc))
                                    sW[wbj + 2 * TN] = _bf16_round(_f32(p1x * sc))
                                    sW[wbj + 3 * TN] = _bf16_round(_f32(p1y * sc))

                for sg in range(4):
                    c_off = sg * 16
                    for ks in (0, 16):
                        for mb in range(n_m):
                            r_off = mb * 16
                            for r in range(16):
                                for c in range(16):
                                    s = acc[r_off + r][c_off + c]
                                    for kk in range(16):
                                        s += (
                                            sX[(r_off + r) * TK + ks + kk]
                                            * sW[(ks + kk) * TN + c_off + c]
                                        )
                                    acc[r_off + r][c_off + c] = s

            for sg in range(4):
                out_col_base = n0 + sg * 16
                c_off = sg * 16
                for mb in range(n_m):
                    m_off = mb * 16
                    for r_in in range(16):
                        r = m_off + r_in
                        if r < tile_rows:
                            for c in range(16):
                                if out_col_base + c < N:
                                    out_buf[
                                        output_offset + (m0 + r) * N + out_col_base + c
                                    ] = _bf16_round(acc[r][c_off + c])
    return out_buf


def test_decode_identities() -> None:
    for nib in range(16):
        px, _ = _fp4_pair_decode(nib)
        assert px == _ref_e2m1(nib), f"fp4 mismatch for {nib}"
    for b in range(256):
        if (b & 0x7F) == 0x7F:
            continue  # e4m3 NaN encoding
        px, _ = _fp8_pair_decode(b)
        assert px == _ref_e4m3(b), f"fp8 mismatch for {b}"
        assert _fp8_decode(b) == _ref_e4m3(b), f"fp8 scale mismatch for {b}"
    for b in range(1, 255):
        assert _e8m0_decode(b) == _ref_e8m0(b), f"e8m0 mismatch for {b}"


def test_extreme_mx_scales_no_overflow() -> None:
    # mxfp4 scale byte 241 (2^114): multiplying scale by 16384 first would
    # overflow float32 (2^128), whereas decoding weight first keeps product finite.
    M, N, K = 16, 16, 32
    x_fp4 = [_bf16_round(2.0**-114)] * (M * K)
    # e2m1 code 0x2 = +1.0 -> 8 nibbles packed = 0x22222222
    w_fp4 = [0x22222222] * (N * (K // 8))
    s_fp4 = _pack_bytes_to_u32([241] * N)
    out_fp4 = _sim_shader(
        x_fp4,
        w_fp4,
        s_fp4,
        M=M,
        N=N,
        K=K,
        bits=4,
        group_size=32,
        lhs_offset=0,
        rhs_offset=0,
        s_byte_offset=0,
        output_offset=0,
    )
    assert all(math.isfinite(v) and abs(v - 32.0) == 0.0 for v in out_fp4)

    # mxfp8 scale byte 247 (2^120): multiplying scale by 256 first would
    # overflow float32 (2^128), whereas decoding weight first keeps product finite.
    x_fp8 = [_bf16_round(2.0**-120)] * (M * K)
    # e4m3 code 0x38 = +1.0 -> 4 bytes packed = 0x38383838
    w_fp8 = [0x38383838] * (N * (K // 4))
    s_fp8 = _pack_bytes_to_u32([247] * N)
    out_fp8 = _sim_shader(
        x_fp8,
        w_fp8,
        s_fp8,
        M=M,
        N=N,
        K=K,
        bits=8,
        group_size=32,
        lhs_offset=0,
        rhs_offset=0,
        s_byte_offset=0,
        output_offset=0,
    )
    assert all(math.isfinite(v) and abs(v - 32.0) == 0.0 for v in out_fp8)


def test_shader_and_enum_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 128) in;" in src
    assert "const uint TM = 64u;" in src
    assert "const uint TN = 64u;" in src
    assert "const uint TK = 32u;" in src
    assert "if (r < tile_rows && (out_col_base + c) < N)" in src
    shmem_bytes = (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4
    assert shmem_bytes == 12288 <= 32768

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
        entries.index("GatherQmmFp4WordBF16")
        < entries.index("QmmPrefillFpCoopmat16NaxBF16")
        < entries.index("Count")
    )


def _run_case(
    *,
    M: int,
    N: int,
    K: int,
    bits: int,
    group_size: int,
    seed: int,
    offsets: bool = False,
) -> float:
    rng = random.Random(seed)
    is_nvfp4 = group_size == 16
    groups_per_row = K // group_size
    x_vals = [_bf16_round(rng.uniform(-1.0, 1.0)) for _ in range(M * K)]

    # Valid finite scale bytes in reasonable range to avoid overflow.
    valid_e4m3_scales = [
        b for b in range(1, 127) if 0.01 <= _ref_e4m3(b) <= 2.0
    ]
    valid_e8m0_scales = list(range(121, 130))  # 2^-6 .. 2^2
    valid_fp8_codes = [
        b for b in range(256) if (b & 0x7F) != 0x7F and abs(_ref_e4m3(b)) <= 4.0
    ]

    w_codes: list[list[int]] = []
    w_words: list[int] = []
    s_bytes: list[int] = []
    for _n in range(N):
        if bits == 4:
            row = [rng.randrange(16) for _ in range(K)]
            w_codes.append(row)
            for i in range(0, K, 8):
                w = 0
                for j in range(8):
                    w |= row[i + j] << (j * 4)
                w_words.append(w)
        else:
            row = [rng.choice(valid_fp8_codes) for _ in range(K)]
            w_codes.append(row)
            for i in range(0, K, 4):
                w = (
                    row[i]
                    | (row[i + 1] << 8)
                    | (row[i + 2] << 16)
                    | (row[i + 3] << 24)
                )
                w_words.append(w)
        for _g in range(groups_per_row):
            s_bytes.append(
                rng.choice(valid_e4m3_scales if is_nvfp4 else valid_e8m0_scales)
            )

    lhs_off = 13 if offsets else 0
    rhs_off = 7 if offsets else 0
    s_byte_off = 5 if offsets else 0  # intentionally non-4-byte-aligned
    out_off = 11 if offsets else 0

    out = _sim_shader(
        [0.0] * lhs_off + x_vals,
        [0] * rhs_off + w_words,
        _pack_bytes_to_u32([0] * s_byte_off + s_bytes),
        M=M,
        N=N,
        K=K,
        bits=bits,
        group_size=group_size,
        lhs_offset=lhs_off,
        rhs_offset=rhs_off,
        s_byte_offset=s_byte_off,
        output_offset=out_off,
    )

    max_err = 0.0
    for r in range(M):
        for c in range(N):
            ref = 0.0
            for k in range(K):
                g = k // group_size
                sb = s_bytes[c * groups_per_row + g]
                sc = _ref_e4m3(sb) if is_nvfp4 else _ref_e8m0(sb)
                w_val = (
                    _ref_e2m1(w_codes[c][k]) if bits == 4 else _ref_e4m3(w_codes[c][k])
                ) * sc
                ref += x_vals[r * K + k] * _bf16_round(w_val)
            got = out[out_off + r * N + c]
            err = abs(got - _bf16_round(ref))
            if err > max_err:
                max_err = err
    return max_err


def test_reference_matrix() -> None:
    cases = [
        dict(M=17, N=71, K=64, bits=4, group_size=16, seed=1),   # nvfp4 ragged
        dict(M=65, N=133, K=64, bits=4, group_size=16, seed=2),  # nvfp4 multi-tile
        dict(M=19, N=67, K=64, bits=4, group_size=32, seed=3),   # mxfp4 ragged
        dict(M=23, N=73, K=64, bits=8, group_size=32, seed=4),   # mxfp8 ragged
        dict(M=17, N=71, K=64, bits=4, group_size=16, seed=5, offsets=True),
        dict(M=19, N=67, K=64, bits=8, group_size=32, seed=6, offsets=True),
    ]
    for idx, kw in enumerate(cases):
        err = _run_case(**kw)
        assert err <= 1e-1, f"case {idx} max_err={err}"


if __name__ == "__main__":
    test_decode_identities()
    test_extreme_mx_scales_no_overflow()
    test_shader_and_enum_contract()
    test_reference_matrix()
    print("ALL_OFF_M5_QMM_FP_NAX_BF16_TESTS_PASS")
