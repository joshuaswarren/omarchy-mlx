"""Off-M5 correctness and contract tests for QmmPrefillCoopmat16NaxBF16.

Verifies:
1. Shader contract (workgroup size, tile dimensions, shared-memory footprint,
   ragged-M/N bounds guards, and compute.h tail-before-Count enum stability).
2. Exact lane/tile/bitfield/offset/batch simulation of
   qmm_prefill_coopmat16_nax_bf16.comp against a float64 reference across
   q4 and q8, group_size in {32, 64, 128}, ragged M and N, 3-D batched weights,
   broadcast 2-D weights, and non-zero buffer offsets.
"""
from __future__ import annotations

import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_coopmat16_nax_bf16.comp"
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


def _pack_weights(q_rows: list[list[int]], bits: int) -> list[int]:
    per_w = 32 // bits
    words: list[int] = []
    for row in q_rows:
        for i in range(0, len(row), per_w):
            w = 0
            for j in range(per_w):
                w |= (row[i + j] & ((1 << bits) - 1)) << (j * bits)
            words.append(w)
    return words


def _sim_shader(
    x_buf: list[float],
    w_buf: list[int],
    s_buf: list[float],
    b_buf: list[float],
    *,
    batch: int,
    M: int,
    N: int,
    K: int,
    bits: int,
    group_size: int,
    lhs_offset: int,
    rhs_offset: int,
    aux_offset: int,
    aux_size: int,
    output_offset: int,
    w_batch_stride: int,
    sb_batch_stride: int,
) -> list[float]:
    TM, TN, TK = 64, 64, 32
    words_per_row = (K >> 3) if bits == 4 else (K >> 2)
    groups_per_row = K // group_size
    out_buf = [0.0] * (output_offset + batch * M * N)

    for bz in range(batch):
        x_base = lhs_offset + bz * M * K
        w_base = rhs_offset + bz * w_batch_stride
        s_base = aux_offset + bz * sb_batch_stride
        b_base = aux_size + bz * sb_batch_stride
        o_base = output_offset + bz * M * N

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
                                    sX[idx] = x_buf[x_base + (m0 + r_loc) * K + k0 + kk]

                    sW = [0.0] * (TK * TN)
                    g = k0 // group_size
                    for t in range(128):
                        col_base = t >> 2
                        kw = t & 3
                        if bits == 4:
                            k_word_off = (k0 >> 3) + kw
                            k_row_base = (kw * 8) * TN
                            for p in range(2):
                                col = col_base + p * 32
                                gn = n0 + col
                                wb = k_row_base + col
                                if gn < N:
                                    sb_idx = gn * groups_per_row + g
                                    sc = s_buf[s_base + sb_idx]
                                    bi = b_buf[b_base + sb_idx]
                                    word = w_buf[w_base + gn * words_per_row + k_word_off]
                                    for i in range(8):
                                        q = (word >> (i * 4)) & 0xF
                                        sW[wb + i * TN] = _bf16_round(q * sc + bi)
                        else:
                            k_word_off = (k0 >> 2) + kw * 2
                            k_row_base = (kw * 8) * TN
                            for p in range(2):
                                col = col_base + p * 32
                                gn = n0 + col
                                wb = k_row_base + col
                                if gn < N:
                                    sb_idx = gn * groups_per_row + g
                                    sc = s_buf[s_base + sb_idx]
                                    bi = b_buf[b_base + sb_idx]
                                    w_off = w_base + gn * words_per_row + k_word_off
                                    for j in range(2):
                                        word = w_buf[w_off + j]
                                        wbj = wb + j * 4 * TN
                                        for i in range(4):
                                            q = (word >> (i * 8)) & 0xFF
                                            sW[wbj + i * TN] = _bf16_round(q * sc + bi)

                    for ks in (0, 16):
                        for r in range(n_m * 16):
                            xr_base = r * TK + ks
                            for c in range(TN):
                                total = acc[r][c]
                                for kk in range(16):
                                    total += sX[xr_base + kk] * sW[(ks + kk) * TN + c]
                                acc[r][c] = total

                for sg in range(4):
                    out_col_base = n0 + sg * 16
                    for mb in range(n_m):
                        m_off = mb * 16
                        for lane in range(32):
                            for i in range(8):
                                idx = lane + i * 32
                                r = m_off + (idx >> 4)
                                c = idx & 15
                                if r < tile_rows and (out_col_base + c) < N:
                                    out_buf[o_base + (m0 + r) * N + out_col_base + c] = _bf16_round(
                                        acc[r][sg * 16 + c]
                                    )
    return out_buf[output_offset:]


def test_min_m_selector_wiring() -> None:
    # Phase-aware crossover floor (Workbook #136 / Joshua #14830, M5 Max
    # live op-level ABBA 2026-12-21): simdgroup batch kernels win the
    # decode/verify band M<=8, the NAX 64x64 tile wins M=9..15, so the
    # per-part helper returns 9 on G17C and 16 elsewhere. The bf16 and
    # f16 affine gates must both read it (env-forced arms keep floor 8).
    dh = (ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "device.h").read_text(
        encoding="utf-8"
    )
    assert "inline int qmm_prefill_nax_min_m_part" in dh
    assert "? 9 : 16" in dh
    assert "MLX_OMARCHY_QMM_NAX_MIN_M" in dh
    assert "inline int qmm_prefill_nax_min_m_requested" in dh
    pr = (ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "primitives.cpp").read_text(
        encoding="utf-8"
    )
    assert "nax_bf16_forced ? 8" in pr
    assert "nax_f16_forced ? 8" in pr
    assert pr.count("qmm_prefill_nax_min_m_requested(coopmat_caps.device_name)") == 2


def test_shader_contract_and_enum_tail() -> None:
    src = SHADER.read_text(encoding="utf-8")
    for token in (
        "GL_KHR_cooperative_matrix",
        "GL_EXT_bfloat16",
        "GL_EXT_shader_16bit_storage",
        "layout(local_size_x = 128) in;",
        "const uint TM = 64u;",
        "const uint TN = 64u;",
        "const uint TK = 32u;",
        "const uint MAT_M = 16u;",
        "if (gn < N)",
        "if (row_local < tile_rows)",
        "if (r < tile_rows && (out_col_base + c) < N)",
    ):
        assert token in src, f"missing contract token {token!r}"

    ch = COMPUTE_H.read_text(encoding="utf-8")
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert (
        entries.index("QmmVecWordSubgroupBF16Q8G32R2S16W2")
        < entries.index("GatedDeltaPrefillCoopmat16NaxBF16")
        < entries.index("QmmPrefillCoopmat16NaxBF16")
        < entries.index("Count")
    ), "QmmPrefillCoopmat16NaxBF16 must appear after QmmVecWordSubgroupBF16Q8G32R2S16W2 and GatedDeltaPrefillCoopmat16NaxBF16 and before Count"


def test_qmm_prefill_nax_bf16_reference_cases() -> None:
    rng = random.Random(20261202)
    cases = [
        # (batch, M, N, K, bits, group_size, batched_w, offsets)
        (1, 17, 66, 96, 4, 32, False, (0, 0, 0, 0, 0)),
        (1, 17, 96, 128, 4, 64, False, (5, 3, 7, 11, 9)),
        (1, 66, 130, 128, 4, 64, False, (0, 0, 0, 0, 0)),
        (1, 19, 70, 256, 4, 128, False, (0, 0, 0, 0, 0)),
        (1, 18, 68, 96, 8, 32, False, (0, 0, 0, 0, 0)),
        (1, 65, 130, 128, 8, 64, False, (3, 2, 5, 1, 4)),
        (1, 20, 70, 256, 8, 128, False, (0, 0, 0, 0, 0)),
        (3, 19, 70, 128, 4, 64, True, (4, 6, 2, 8, 3)),
        (2, 18, 68, 128, 8, 64, False, (2, 1, 3, 5, 7)),
    ]

    for batch, M, N, K, bits, gs, batched_w, (lo, ro, ao, asz, oo) in cases:
        groups_per_row = K // gs
        w_slices = batch if batched_w else 1
        qmax = (1 << bits) - 1

        x_vals = [_bf16_round(rng.uniform(-1.0, 1.0)) for _ in range(batch * M * K)]
        s_vals = [_bf16_round(rng.uniform(0.01, 0.05)) for _ in range(w_slices * N * groups_per_row)]
        b_vals = [_bf16_round(rng.uniform(-0.1, 0.1)) for _ in range(w_slices * N * groups_per_row)]
        q_all = [
            [[rng.randint(0, qmax) for _ in range(K)] for _ in range(N)]
            for _ in range(w_slices)
        ]
        w_words: list[int] = []
        for s in range(w_slices):
            w_words.extend(_pack_weights(q_all[s], bits))

        x_buf = [0.0] * lo + x_vals
        w_buf = [0] * ro + w_words
        s_buf = [0.0] * ao + s_vals
        b_buf = [0.0] * asz + b_vals

        w_stride = (len(w_words) // batch) if batched_w else 0
        sb_stride = (len(s_vals) // batch) if batched_w else 0

        got = _sim_shader(
            x_buf, w_buf, s_buf, b_buf,
            batch=batch, M=M, N=N, K=K, bits=bits, group_size=gs,
            lhs_offset=lo, rhs_offset=ro, aux_offset=ao, aux_size=asz, output_offset=oo,
            w_batch_stride=w_stride, sb_batch_stride=sb_stride,
        )

        # Float64 reference against exact bf16-dequantized weights (shader contract).
        ref: list[float] = []
        for bz in range(batch):
            ws = bz if batched_w else 0
            for m in range(M):
                x_row = x_vals[(bz * M + m) * K : (bz * M + m + 1) * K]
                for n in range(N):
                    q_row = q_all[ws][n]
                    sb_base = (ws * N + n) * groups_per_row
                    acc = 0.0
                    for k in range(K):
                        g = k // gs
                        w_deq = _bf16_round(q_row[k] * s_vals[sb_base + g] + b_vals[sb_base + g])
                        acc += x_row[k] * w_deq
                    ref.append(_bf16_round(acc))

        num = sum((a - b) * (a - b) for a, b in zip(got, ref))
        den = sum(b * b for b in ref)
        rel_l2 = math.sqrt(num / den) if den > 0.0 else math.sqrt(num)
        assert rel_l2 < 1e-3, (
            f"case (b={batch},M={M},N={N},K={K},q{bits},g{gs},bw={batched_w}) rel_l2={rel_l2}"
        )


if __name__ == "__main__":
    test_shader_contract_and_enum_tail()
    test_qmm_prefill_nax_bf16_reference_cases()
    print("ALL_OFF_M5_QMM_NAX_BF16_TESTS_PASS")
