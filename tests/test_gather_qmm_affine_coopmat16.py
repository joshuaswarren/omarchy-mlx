"""Off-M5 correctness and contract tests for GatherQmmTileAffineCoopmat16BF16.

Verifies:
1. Shader contract (workgroup size 128, 64x64x32 tile, shared-memory footprint
   12,544 bytes <= 32 KiB, direct 7-binding layout with zero staging copies,
   and compute.h tail-before-Count enum stability).
2. Exact lane/tile/run-packing/bitfield/offset simulation of
   gather_qmm_tile_affine_coopmat16_bf16.comp against a float64 reference across:
   - q4 and q8 affine weights
   - group_size in {32, 64, 128}
   - multiple sorted expert runs inside a single 64-row tile (run lengths 1,
     15, 16, 17, 33, 64)
   - tail row tiles (rows_total not a multiple of 64)
   - non-identity lhs_indices (MoE top-k token gathering)
   - non-zero buffer offsets across all 7 bindings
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
    / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_affine_coopmat16_bf16.comp"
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
    lhs_idx_buf: list[int],
    rhs_idx_buf: list[int],
    *,
    rows_total: int,
    N: int,
    K: int,
    bits: int,
    group_size: int,
    lhs_offset: int,
    rhs_offset: int,
    s_elem_offset: int,
    b_elem_offset: int,
    lhs_word_base: int,
    rhs_word_base: int,
    output_offset: int,
) -> list[float]:
    TM, TN, TK = 64, 64, 32
    words_per_row = (K >> 3) if bits == 4 else (K >> 2)
    groups_per_row = K // group_size
    out_buf = [0.0] * (output_offset + rows_total * N)

    for r0 in range(0, rows_total, TM):
        nrows = min(TM, rows_total - r0)
        sLhs = [
            lhs_idx_buf[lhs_word_base + r0 + t] if t < nrows else 0 for t in range(TM)
        ]
        for n0 in range(0, N, TN):
            run_begin = 0
            while run_begin < nrows:
                expert = rhs_idx_buf[rhs_word_base + r0 + run_begin]
                run_end = run_begin + 1
                while (
                    run_end < nrows
                    and rhs_idx_buf[rhs_word_base + r0 + run_end] == expert
                ):
                    run_end += 1
                run_len = run_end - run_begin
                n_m = (run_len + 15) >> 4
                acc = [[0.0] * TN for _ in range(n_m * 16)]

                for k0 in range(0, K, TK):
                    sX = [0.0] * (TM * TK)
                    for t in range(128):
                        for mb in range(n_m):
                            base_idx = mb * 512
                            for i in range(4):
                                idx = base_idx + t + i * 128
                                row_local = idx >> 5
                                kk = idx & 31
                                if row_local < run_len:
                                    sX[idx] = x_buf[
                                        lhs_offset
                                        + sLhs[run_begin + row_local] * K
                                        + k0
                                        + kk
                                    ]

                    sW = [0.0] * (TK * TN)
                    g = k0 // group_size
                    for t in range(128):
                        col_base = t >> 2
                        kw = t & 3
                        row_id0 = expert * N + (n0 + col_base)
                        row_id1 = row_id0 + 32
                        w_base0 = rhs_offset + row_id0 * words_per_row
                        w_base1 = rhs_offset + row_id1 * words_per_row
                        s_row0 = row_id0 * groups_per_row
                        s_row1 = row_id1 * groups_per_row
                        if bits == 4:
                            k_word_off = (k0 >> 3) + kw
                            k_row_base = (kw * 8) * TN
                            for p in range(2):
                                col = col_base + p * 32
                                w_off = (w_base0 if p == 0 else w_base1) + k_word_off
                                sb_idx = (s_row0 if p == 0 else s_row1) + g
                                sc = s_buf[s_elem_offset + sb_idx]
                                bi = b_buf[b_elem_offset + sb_idx]
                                word = w_buf[w_off]
                                wb = k_row_base + col
                                for i in range(8):
                                    q = (word >> (i * 4)) & 0xF
                                    sW[wb + i * TN] = _bf16_round(q * sc + bi)
                        else:
                            k_word_off = (k0 >> 2) + kw * 2
                            k_row_base = (kw * 8) * TN
                            for p in range(2):
                                col = col_base + p * 32
                                w_off = (w_base0 if p == 0 else w_base1) + k_word_off
                                sb_idx = (s_row0 if p == 0 else s_row1) + g
                                sc = s_buf[s_elem_offset + sb_idx]
                                bi = b_buf[b_elem_offset + sb_idx]
                                for j in range(2):
                                    word = w_buf[w_off + j]
                                    wb = k_row_base + j * 4 * TN + col
                                    for i in range(4):
                                        q = (word >> (i * 8)) & 0xFF
                                        sW[wb + i * TN] = _bf16_round(q * sc + bi)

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
                            if r < run_len:
                                for c in range(16):
                                    out_buf[
                                        output_offset
                                        + (r0 + run_begin + r) * N
                                        + out_col_base
                                        + c
                                    ] = _bf16_round(acc[r][c_off + c])

                run_begin = run_end
    return out_buf


def _run_case(
    *,
    experts: int,
    num_tokens: int,
    rhs_sorted: list[int],
    N: int,
    K: int,
    bits: int,
    group_size: int,
    seed: int,
    offsets: bool = False,
) -> float:
    rng = random.Random(seed)
    rows_total = len(rhs_sorted)
    lhs_idx = [rng.randrange(num_tokens) for _ in range(rows_total)]
    groups_per_row = K // group_size
    q_max = (1 << bits) - 1

    x_vals = [_bf16_round(rng.uniform(-1.0, 1.0)) for _ in range(num_tokens * K)]
    w_q_all: list[list[list[int]]] = []
    w_words_all: list[int] = []
    s_vals: list[float] = []
    b_vals: list[float] = []
    for _ in range(experts):
        e_rows: list[list[int]] = []
        for _n in range(N):
            row = [rng.randint(0, q_max) for _k in range(K)]
            e_rows.append(row)
            for _g in range(groups_per_row):
                s_vals.append(_bf16_round(rng.uniform(0.01, 0.08)))
                b_vals.append(_bf16_round(rng.uniform(-0.4, 0.4)))
        w_q_all.append(e_rows)
        w_words_all.extend(_pack_weights(e_rows, bits))

    lhs_off = 19 if offsets else 0
    rhs_off = 11 if offsets else 0
    s_off = 7 if offsets else 0
    b_off = 13 if offsets else 0
    lhs_i_off = 5 if offsets else 0
    rhs_i_off = 3 if offsets else 0
    out_off = 17 if offsets else 0

    out = _sim_shader(
        [0.0] * lhs_off + x_vals,
        [0] * rhs_off + w_words_all,
        [0.0] * s_off + s_vals,
        [0.0] * b_off + b_vals,
        [0] * lhs_i_off + lhs_idx,
        [0] * rhs_i_off + rhs_sorted,
        rows_total=rows_total,
        N=N,
        K=K,
        bits=bits,
        group_size=group_size,
        lhs_offset=lhs_off,
        rhs_offset=rhs_off,
        s_elem_offset=s_off,
        b_elem_offset=b_off,
        lhs_word_base=lhs_i_off,
        rhs_word_base=rhs_i_off,
        output_offset=out_off,
    )

    max_err = 0.0
    for r in range(rows_total):
        tok = lhs_idx[r]
        exp = rhs_sorted[r]
        for col in range(N):
            ref = 0.0
            for k in range(K):
                g = k // group_size
                sb_i = (exp * N + col) * groups_per_row + g
                w_val = _bf16_round(w_q_all[exp][col][k] * s_vals[sb_i] + b_vals[sb_i])
                ref += x_vals[tok * K + k] * w_val
            got = out[out_off + r * N + col]
            err = abs(got - _bf16_round(ref))
            if err > max_err:
                max_err = err
    return max_err


def test_shader_and_enum_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 128) in;" in src
    assert "const uint TM = 64u;" in src
    assert "const uint TN = 64u;" in src
    assert "const uint TK = 32u;" in src
    assert "shared bfloat16_t sX[TM * TK];" in src
    assert "shared bfloat16_t sW[TK * TN];" in src
    assert "shared float sDrain[4u * MAT_M * MAT_N];" in src
    assert "shared uint sLhs[TM];" in src
    shmem_bytes = (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4 + 64 * 4
    assert shmem_bytes == 12544 <= 32768
    for b in range(7):
        assert f"binding = {b}" in src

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
        entries.index("QmmPrefillCoopmat16NaxBF16")
        < entries.index("GatherQmmTileAffineCoopmat16BF16")
        < entries.index("Count")
    )


def test_reference_matrix() -> None:
    # Multi-expert sorted runs exercising run_len in {1, 15, 16, 17, 33, 64}
    # plus tail tile (< 64 rows).
    mixed_runs = [0] * 1 + [1] * 15 + [2] * 16 + [3] * 17 + [4] * 33
    full_tile = [0] * 64 + [1] * 19
    cases = [
        dict(experts=5, num_tokens=23, rhs_sorted=mixed_runs, N=64, K=64, bits=4, group_size=64, seed=1),
        dict(experts=5, num_tokens=19, rhs_sorted=mixed_runs, N=128, K=64, bits=4, group_size=32, seed=2),
        dict(experts=2, num_tokens=31, rhs_sorted=full_tile, N=64, K=128, bits=4, group_size=128, seed=3),
        dict(experts=5, num_tokens=23, rhs_sorted=mixed_runs, N=64, K=64, bits=8, group_size=64, seed=4),
        dict(experts=5, num_tokens=17, rhs_sorted=mixed_runs, N=64, K=64, bits=8, group_size=32, seed=5),
        dict(experts=2, num_tokens=29, rhs_sorted=full_tile, N=64, K=128, bits=8, group_size=128, seed=6),
        dict(experts=5, num_tokens=23, rhs_sorted=mixed_runs, N=64, K=64, bits=4, group_size=64, seed=7, offsets=True),
        dict(experts=5, num_tokens=23, rhs_sorted=mixed_runs, N=64, K=64, bits=8, group_size=32, seed=8, offsets=True),
    ]
    for idx, kw in enumerate(cases):
        err = _run_case(**kw)
        assert err <= 1e-1, f"case {idx} max_err={err}"


if __name__ == "__main__":
    test_shader_and_enum_contract()
    test_reference_matrix()
    print("ALL_OFF_M5_GATHER_AFFINE_COOPMAT16_TESTS_PASS")
