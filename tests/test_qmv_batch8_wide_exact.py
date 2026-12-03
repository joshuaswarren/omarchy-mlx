"""Off-M5 contract and bit-exact numerical tests for QmmVecQ4WordSubgroupBatch{5..8}R2S8{,W1}BF16."""

from __future__ import annotations

import pathlib
import re
import struct
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OMARCHY = REPO / "overlay" / "mlx" / "backend" / "omarchy"

EXPECTED_KERNELS = [
    ("QmmVecQ4WordSubgroupBatch5R2S8BF16", "qmm_vec_q4_word_subgroup_batch5_r2s8_bf16", 5, "2W"),
    ("QmmVecQ4WordSubgroupBatch5R2S8W1BF16", "qmm_vec_q4_word_subgroup_batch5_r2s8_w1_bf16", 5, "1W"),
    ("QmmVecQ4WordSubgroupBatch6R2S8BF16", "qmm_vec_q4_word_subgroup_batch6_r2s8_bf16", 6, "2W"),
    ("QmmVecQ4WordSubgroupBatch6R2S8W1BF16", "qmm_vec_q4_word_subgroup_batch6_r2s8_w1_bf16", 6, "1W"),
    ("QmmVecQ4WordSubgroupBatch7R2S8BF16", "qmm_vec_q4_word_subgroup_batch7_r2s8_bf16", 7, "2W"),
    ("QmmVecQ4WordSubgroupBatch7R2S8W1BF16", "qmm_vec_q4_word_subgroup_batch7_r2s8_w1_bf16", 7, "1W"),
    ("QmmVecQ4WordSubgroupBatch8R2S8BF16", "qmm_vec_q4_word_subgroup_batch8_r2s8_bf16", 8, "2W"),
    ("QmmVecQ4WordSubgroupBatch8R2S8W1BF16", "qmm_vec_q4_word_subgroup_batch8_r2s8_w1_bf16", 8, "1W"),
]


def _f32(x: float) -> float:
    return float(np.float32(x))


def _fma_f32(a: float, b: float, c: float) -> float:
    return _f32(_f32(a) * _f32(b) + _f32(c))


def _bf16_round_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", _f32(val)))[0]
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        return ((bits >> 16) | 0x40) & 0xFFFF
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _subgroup_add_32(lanes: list[float]) -> float:
    """Stride-1,2,4,8,16 hardware reduction order matching AGX subgroupAdd."""
    assert len(lanes) == 32
    vals = [_f32(v) for v in lanes]
    while len(vals) > 1:
        vals = [_f32(vals[i] + vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


def _sim_single_row_q4_word(
    x_u16: np.ndarray,
    w_u32: np.ndarray,
    s_u16: np.ndarray,
    b_u16: np.ndarray,
) -> np.ndarray:
    """Exact shader simulation of single-row QmmVecQ4WordSubgroupBF16."""
    n, words_per_row = w_u32.shape
    k = words_per_row * 8
    use_2w = (k % 64 == 0) and (n % 8 == 0)
    out = np.empty(n, dtype=np.uint16)
    for col in range(n):
        lane_acc = [0.0] * 32
        for lane in range(32):
            acc = _f32(0.0)
            if use_2w:
                for w in range(lane * 2, words_per_row, 64):
                    wa = int(w_u32[col, w])
                    wb = int(w_u32[col, w + 1])
                    g = w // 8
                    sc = _bf16_to_f32(int(s_u16[col, g]))
                    bi = _bf16_to_f32(int(b_u16[col, g]))
                    dot = _f32(0.0)
                    input_sum = _f32(0.0)
                    for word_idx, word in enumerate((wa, wb)):
                        base = w * 8 + word_idx * 8
                        for quad in (0, 1):
                            qbase = base + quad * 4
                            x0 = _bf16_to_f32(int(x_u16[qbase + 0]))
                            x1 = _bf16_to_f32(int(x_u16[qbase + 1]))
                            x2 = _bf16_to_f32(int(x_u16[qbase + 2]))
                            x3 = _bf16_to_f32(int(x_u16[qbase + 3]))
                            input_sum = _f32(input_sum + _f32(_f32(x0 + x1) + _f32(x2 + x3)))
                            sh = quad * 16
                            n0 = _f32((word >> (sh + 0)) & 0xF)
                            n1 = _f32((word >> (sh + 4)) & 0xF)
                            n2 = _f32((word >> (sh + 8)) & 0xF)
                            n3 = _f32((word >> (sh + 12)) & 0xF)
                            qdot = _fma_f32(x3, n3, _fma_f32(x2, n2, _fma_f32(x1, n1, _f32(x0 * n0))))
                            dot = _f32(dot + qdot)
                    bias_term = _f32(input_sum * bi)
                    acc = _f32(acc + _fma_f32(sc, dot, bias_term))
            else:
                for w in range(lane, words_per_row, 32):
                    wa = int(w_u32[col, w])
                    g = w // 8
                    sc = _bf16_to_f32(int(s_u16[col, g]))
                    bi = _bf16_to_f32(int(b_u16[col, g]))
                    dot = _f32(0.0)
                    input_sum = _f32(0.0)
                    base = w * 8
                    for quad in (0, 1):
                        qbase = base + quad * 4
                        x0 = _bf16_to_f32(int(x_u16[qbase + 0]))
                        x1 = _bf16_to_f32(int(x_u16[qbase + 1]))
                        x2 = _bf16_to_f32(int(x_u16[qbase + 2]))
                        x3 = _bf16_to_f32(int(x_u16[qbase + 3]))
                        input_sum = _f32(input_sum + _f32(_f32(x0 + x1) + _f32(x2 + x3)))
                        sh = quad * 16
                        n0 = _f32((wa >> (sh + 0)) & 0xF)
                        n1 = _f32((wa >> (sh + 4)) & 0xF)
                        n2 = _f32((wa >> (sh + 8)) & 0xF)
                        n3 = _f32((wa >> (sh + 12)) & 0xF)
                        qdot = _fma_f32(x3, n3, _fma_f32(x2, n2, _fma_f32(x1, n1, _f32(x0 * n0))))
                        dot = _f32(dot + qdot)
                    bias_term = _f32(input_sum * bi)
                    acc = _f32(acc + _fma_f32(sc, dot, bias_term))
            lane_acc[lane] = acc
        out[col] = _bf16_round_u16(_subgroup_add_32(lane_acc))
    return out


def _sim_batch_r2s8_exact(
    x_rows_u16: np.ndarray,
    w_u32: np.ndarray,
    s_u16: np.ndarray,
    b_u16: np.ndarray,
) -> np.ndarray:
    """Exact shader simulation of QmmVecQ4WordSubgroupBatch{5..8}R2S8{,W1}BF16."""
    rows, k = x_rows_u16.shape
    assert 5 <= rows <= 8
    n, words_per_row = w_u32.shape
    assert words_per_row * 8 == k
    fast_2w = (k % 64 == 0) and (n % 8 == 0)
    out = np.empty((rows, n), dtype=np.uint16)
    n_groups = (n + 15) // 16
    for wg in range(n_groups):
        for slot in range(8):
            column = wg * 16 + slot * 2
            column_active = column < n
            a0 = [[0.0] * 32 for _ in range(rows)]
            a1 = [[0.0] * 32 for _ in range(rows)]
            if column_active:
                r0 = column
                r1 = min(column + 1, n - 1)
                for lane in range(32):
                    if fast_2w:
                        for w in range(lane * 2, words_per_row, 64):
                            wa0, wb0 = int(w_u32[r0, w]), int(w_u32[r0, w + 1])
                            wa1, wb1 = int(w_u32[r1, w]), int(w_u32[r1, w + 1])
                            g = w // 8
                            sc0 = _bf16_to_f32(int(s_u16[r0, g]))
                            bi0 = _bf16_to_f32(int(b_u16[r0, g]))
                            sc1 = _bf16_to_f32(int(s_u16[r1, g]))
                            bi1 = _bf16_to_f32(int(b_u16[r1, g]))
                            for bt in range(rows):
                                dot0 = _f32(0.0)
                                dot1 = _f32(0.0)
                                input_sum = _f32(0.0)
                                for word_idx, (w0, w1) in enumerate(((wa0, wa1), (wb0, wb1))):
                                    base = w * 8 + word_idx * 8
                                    for quad in (0, 1):
                                        qbase = base + quad * 4
                                        x0 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 0]))
                                        x1 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 1]))
                                        x2 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 2]))
                                        x3 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 3]))
                                        input_sum = _f32(
                                            input_sum + _f32(_f32(x0 + x1) + _f32(x2 + x3))
                                        )
                                        sh = quad * 16
                                        for is_r1, ww in ((False, w0), (True, w1)):
                                            n0 = _f32((ww >> (sh + 0)) & 0xF)
                                            n1 = _f32((ww >> (sh + 4)) & 0xF)
                                            n2 = _f32((ww >> (sh + 8)) & 0xF)
                                            n3 = _f32((ww >> (sh + 12)) & 0xF)
                                            qd = _fma_f32(
                                                x3, n3, _fma_f32(x2, n2, _fma_f32(x1, n1, _f32(x0 * n0)))
                                            )
                                            if is_r1:
                                                dot1 = _f32(dot1 + qd)
                                            else:
                                                dot0 = _f32(dot0 + qd)
                                a0[bt][lane] = _f32(a0[bt][lane] + _fma_f32(sc0, dot0, _f32(input_sum * bi0)))
                                a1[bt][lane] = _f32(a1[bt][lane] + _fma_f32(sc1, dot1, _f32(input_sum * bi1)))
                    else:
                        for w in range(lane, words_per_row, 32):
                            wa0 = int(w_u32[r0, w])
                            wa1 = int(w_u32[r1, w])
                            g = w // 8
                            sc0 = _bf16_to_f32(int(s_u16[r0, g]))
                            bi0 = _bf16_to_f32(int(b_u16[r0, g]))
                            sc1 = _bf16_to_f32(int(s_u16[r1, g]))
                            bi1 = _bf16_to_f32(int(b_u16[r1, g]))
                            for bt in range(rows):
                                dot0 = _f32(0.0)
                                dot1 = _f32(0.0)
                                input_sum = _f32(0.0)
                                base = w * 8
                                for quad in (0, 1):
                                    qbase = base + quad * 4
                                    x0 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 0]))
                                    x1 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 1]))
                                    x2 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 2]))
                                    x3 = _bf16_to_f32(int(x_rows_u16[bt, qbase + 3]))
                                    input_sum = _f32(
                                        input_sum + _f32(_f32(x0 + x1) + _f32(x2 + x3))
                                    )
                                    sh = quad * 16
                                    for is_r1, ww in ((False, wa0), (True, wa1)):
                                        n0 = _f32((ww >> (sh + 0)) & 0xF)
                                        n1 = _f32((ww >> (sh + 4)) & 0xF)
                                        n2 = _f32((ww >> (sh + 8)) & 0xF)
                                        n3 = _f32((ww >> (sh + 12)) & 0xF)
                                        qd = _fma_f32(
                                            x3, n3, _fma_f32(x2, n2, _fma_f32(x1, n1, _f32(x0 * n0)))
                                        )
                                        if is_r1:
                                            dot1 = _f32(dot1 + qd)
                                        else:
                                            dot0 = _f32(dot0 + qd)
                                a0[bt][lane] = _f32(a0[bt][lane] + _fma_f32(sc0, dot0, _f32(input_sum * bi0)))
                                a1[bt][lane] = _f32(a1[bt][lane] + _fma_f32(sc1, dot1, _f32(input_sum * bi1)))
            for bt in range(rows):
                t0 = _subgroup_add_32(a0[bt])
                t1 = _subgroup_add_32(a1[bt])
                if column < n:
                    out[bt, column] = _bf16_round_u16(t0)
                if column + 1 < n:
                    out[bt, column + 1] = _bf16_round_u16(t1)
    return out


def test_kernel_wiring_and_default_on_contract() -> None:
    cmake = (OMARCHY / "CMakeLists.txt").read_text()
    compute_h = (OMARCHY / "compute.h").read_text()
    compute_cpp = (OMARCHY / "compute.cpp").read_text()
    device_h = (OMARCHY / "device.h").read_text()
    primitives = (OMARCHY / "primitives.cpp").read_text()
    shader = (OMARCHY / "shaders" / "qmm_vec.comp").read_text()

    # Every new kernel is built with R2S8 (SLOTS_PER_GROUP=8, ROWS_PER_SLOT=2),
    # QMM_BATCH_EXACT=1, and the matching 2W/1W specialization.
    for enum_name, shader_name, batch_n, mode in EXPECTED_KERNELS:
        mode_flag = "-DQMM_BATCH_2W_ONLY=1" if mode == "2W" else "-DQMM_BATCH_1W_ONLY=1"
        pat = (
            rf"omarchy_shader\({re.escape(shader_name)}\s+shaders/qmm_vec\.comp\s+"
            rf".*-DROWS_PER_SLOT=2\s+-DSLOTS_PER_GROUP=8\s+-DQMM_VEC_BATCH={batch_n}\s+"
            rf"-DQMM_BATCH_EXACT=1\s+{re.escape(mode_flag)}\)"
        )
        assert re.search(pat, cmake), f"missing CMakeLists rule for {shader_name}"
        assert f"  {enum_name}," in compute_h, f"missing enum {enum_name}"
        assert f'#include "{shader_name}.h"' in compute_cpp, f"missing include {shader_name}.h"
        assert f"case ComputeKernel::{enum_name}:" in compute_cpp

    # All 8 new kernels sit after GatherQmmFp4WordBF16 / QmmPrefillFpCoopmat16NaxBF16 and before Count.
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", compute_h, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    anchor_idx = entries.index("QmmPrefillFpCoopmat16NaxBF16")
    count_idx = entries.index("Count")
    for enum_name, _, _, _ in EXPECTED_KERNELS:
        idx = entries.index(enum_name)
        assert anchor_idx < idx < count_idx, f"{enum_name} not appended after anchor before Count"

    # All 8 new kernels are registered as 256-lane subgroup-32 workgroups.
    wg_block = compute_cpp.split("kernel_subgroup32_workgroup(", 1)[1].split("return 0u;", 1)[0]
    wg256_section = wg_block.split("return 128u;", 1)[1].split("return 256u;", 1)[0]
    for enum_name, _, _, _ in EXPECTED_KERNELS:
        assert f"case ComputeKernel::{enum_name}:" in wg256_section, (
            f"{enum_name} missing from 256-lane subgroup-32 table"
        )

    # Shader defines QMM_BATCH_EXACT branchless Q4_B2_IF macro and exact accumulator guards.
    assert "#ifdef QMM_BATCH_EXACT" in shader
    assert "#define Q4_B2_IF(BT, BODY) { BODY }" in shader
    for lvl in (5, 6, 7, 8):
        assert f"#if QMM_VEC_BATCH >= {lvl}" in shader

    # Default-on on all parts (including G17C): qmv_small_t_default_part returns 8,
    # and select_qmv_batch8_wide_kernel is wired into BOTH [B, 1, K] and [1, T, K].
    small_t_fn = device_h.split("qmv_small_t_default_part(", 1)[1].split("}", 1)[0]
    assert "return 8;" in small_t_fn
    assert primitives.count("select_qmv_batch8_wide_kernel(") == 3  # def + [B,1,K] + [1,T,K]
    assert "batch >= 2u && batch <= 8u" in primitives


def test_bit_exact_simulation_matches_single_row() -> None:
    rng = np.random.default_rng(20261202)
    # Cover 2W (K%64==0 & N%8==0, including K=2304/768/448), 1W (N%8!=0), and non-multiple-of-16 N.
    shapes = [
        (512, 16),   # 2W exact single R2S8 WG
        (512, 24),   # 2W non-multiple-of-16 N (partial second WG)
        (1024, 32),  # 2W multi-iter K
        (2304, 24),  # 2W K%512!=0 (Inkling-2-Mini hidden_size=2304)
        (768, 32),   # 2W K%512!=0 (partial tail)
        (448, 24),   # 2W sub-512 K, non-16 N
        (448, 19),   # 1W odd N
        (512, 19),   # 1W K%512==0 but N%8!=0
        (2304, 19),  # 1W K=2304 odd N
    ]
    for k, n in shapes:
        words_per_row = k // 8
        groups_per_row = k // 64
        w_u32 = rng.integers(0, 2**32, size=(n, words_per_row), dtype=np.uint32)
        s_f = rng.normal(0.0, 0.1, size=(n, groups_per_row)).astype(np.float32)
        b_f = rng.normal(0.0, 0.1, size=(n, groups_per_row)).astype(np.float32)
        s_u16 = np.vectorize(_bf16_round_u16, otypes=[np.uint16])(s_f)
        b_u16 = np.vectorize(_bf16_round_u16, otypes=[np.uint16])(b_f)
        for rows in (5, 6, 7, 8):
            x_f = rng.normal(0.0, 1.0, size=(rows, k)).astype(np.float32)
            x_u16 = np.vectorize(_bf16_round_u16, otypes=[np.uint16])(x_f)
            got = _sim_batch_r2s8_exact(x_u16, w_u32, s_u16, b_u16)
            want = np.stack(
                [_sim_single_row_q4_word(x_u16[r], w_u32, s_u16, b_u16) for r in range(rows)],
                axis=0,
            )
            diffs = int(np.count_nonzero(got != want))
            assert diffs == 0, f"mismatch for rows={rows} k={k} n={n}: {diffs} diffs"


if __name__ == "__main__":
    test_kernel_wiring_and_default_on_contract()
    test_bit_exact_simulation_matches_single_row()
    print("ALL_QMV_BATCH8_WIDE_EXACT_TESTS_PASS")
