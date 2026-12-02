"""Off-M5 contract and shader simulation tests for GatherMmTileCoopmat16BF16."""

from __future__ import annotations

import pathlib
import re
import struct
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
OMARCHY = REPO / "overlay" / "mlx" / "backend" / "omarchy"


def _bf16_round_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(np.float32(val))))[0]
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        return ((bits >> 16) | 0x40) & 0xFFFF
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_quant_f32(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    rounded = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16))
    return (rounded.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _sim_gather_mm_tile_coopmat16(
    a_buf: np.ndarray,
    b_buf: np.ndarray,
    lhs_idx: np.ndarray,
    rhs_idx: np.ndarray,
    b_colmaj: bool,
) -> np.ndarray:
    """Exact sorted-expert tile simulation of shaders/gather_mm_tile_coopmat16_bf16.comp."""
    tm, tn, tk, mat = 64, 64, 32, 16
    a_q = _bf16_quant_f32(a_buf)
    b_q = _bf16_quant_f32(b_buf)
    rows_total = len(lhs_idx)
    k = a_q.shape[1]
    n = b_q.shape[1] if b_colmaj else b_q.shape[2]
    out = np.zeros((rows_total, n), dtype=np.float32)

    for r0 in range(0, rows_total, tm):
        nrows = min(tm, rows_total - r0)
        for n0 in range(0, n, tn):
            run_begin = 0
            while run_begin < nrows:
                expert = int(rhs_idx[r0 + run_begin])
                run_end = run_begin + 1
                while run_end < nrows and int(rhs_idx[r0 + run_end]) == expert:
                    run_end += 1
                run_len = run_end - run_begin
                n_m = (run_len + mat - 1) // mat
                acc = [np.zeros((n_m, mat, mat), dtype=np.float32) for _ in range(4)]

                for k0 in range(0, k, tk):
                    sA = np.zeros(tm * tk, dtype=np.float32)
                    for rl in range(run_len):
                        src_r = int(lhs_idx[r0 + run_begin + rl])
                        for kk in range(tk):
                            if k0 + kk < k:
                                sA[rl * tk + kk] = a_q[src_r, k0 + kk]

                    sB = np.zeros(tk * tn, dtype=np.float32)
                    if not b_colmaj:
                        for kk in range(tk):
                            for cl in range(tn):
                                if k0 + kk < k and n0 + cl < n:
                                    sB[kk * tn + cl] = b_q[expert, k0 + kk, n0 + cl]
                    else:
                        for cl in range(tn):
                            for kk in range(tk):
                                if n0 + cl < n and k0 + kk < k:
                                    sB[cl * tk + kk] = b_q[expert, n0 + cl, k0 + kk]

                    for sg in range(4):
                        for ks in range(0, tk, mat):
                            if not b_colmaj:
                                mat_b = np.empty((mat, mat), dtype=np.float32)
                                for r in range(mat):
                                    base = (ks + r) * tn + sg * mat
                                    mat_b[r, :] = sB[base : base + mat]
                            else:
                                mat_b = np.empty((mat, mat), dtype=np.float32)
                                for c in range(mat):
                                    base = (sg * mat + c) * tk + ks
                                    mat_b[:, c] = sB[base : base + mat]
                            for mb in range(n_m):
                                mat_a = np.empty((mat, mat), dtype=np.float32)
                                for r in range(mat):
                                    base = (mb * mat + r) * tk + ks
                                    mat_a[r, :] = sA[base : base + mat]
                                acc[sg][mb] += mat_a @ mat_b

                for sg in range(4):
                    out_col_base = n0 + sg * mat
                    for mb in range(n_m):
                        m_off = mb * mat
                        for r in range(mat):
                            if m_off + r >= run_len:
                                continue
                            for c in range(mat):
                                if out_col_base + c >= n:
                                    continue
                                u16 = _bf16_round_u16(float(acc[sg][mb][r, c]))
                                out[r0 + run_begin + m_off + r, out_col_base + c] = struct.unpack(
                                    "<f", struct.pack("<I", u16 << 16)
                                )[0]
                run_begin = run_end
    return out


def test_wiring_and_default_on_contract() -> None:
    cmake = (OMARCHY / "CMakeLists.txt").read_text()
    compute_h = (OMARCHY / "compute.h").read_text()
    compute_cpp = (OMARCHY / "compute.cpp").read_text()
    device_h = (OMARCHY / "device.h").read_text()
    primitives = (OMARCHY / "primitives.cpp").read_text()
    shader = (OMARCHY / "shaders" / "gather_mm_tile_coopmat16_bf16.comp").read_text()

    assert "omarchy_shader(gather_mm_tile_coopmat16_bf16 shaders/gather_mm_tile_coopmat16_bf16.comp)" in cmake
    assert '#include "gather_mm_tile_coopmat16_bf16.h"' in compute_cpp
    assert "case ComputeKernel::GatherMmTileCoopmat16BF16:" in compute_cpp
    assert "GL_EXT_bfloat16" in shader
    assert "GL_KHR_cooperative_matrix" in shader
    assert "gl_CooperativeMatrixLayoutRowMajor" in shader
    assert "gl_CooperativeMatrixLayoutColumnMajor" in shader

    shmem_bytes = (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4 + 64 * 4
    assert shmem_bytes == 12544 <= 32768

    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", compute_h, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    idx = entries.index("GatherMmTileCoopmat16BF16")
    assert entries.index("QmmPrefillFpCoopmat16NaxBF16") < idx < entries.index("Count")

    wg_block = compute_cpp.split("kernel_subgroup32_workgroup(", 1)[1].split("return 128u;", 1)[0]
    assert "case ComputeKernel::GatherMmTileCoopmat16BF16:" in wg_block

    fn = device_h.split("gather_mm_tile_coopmat16_default_part(", 1)[1].split("\n}", 1)[0]
    assert "MLX_OMARCHY_GATHER_MM_COOPMAT16" in fn
    assert '"G17C"' in fn
    assert "omarchy::ComputeKernel::GatherMmTileCoopmat16BF16" in primitives
    assert "gather_mm_tile_coopmat16_default_part" in primitives


def test_simulation_sorted_experts_both_layouts_ragged() -> None:
    rng = np.random.default_rng(20261202)
    cases = [
        (85, 6, 131, 97, True),   # B[E, N, K] transposed (SwitchLinear), ragged N/K, multi-tile
        (73, 5, 97, 65, False),   # B[E, K, N] non-transposed, ragged N/K
        (19, 4, 64, 64, True),    # small sorted batch across 4 experts in 1 tile
        (64, 1, 128, 128, True),  # single expert filling exact 64-row tile
    ]
    for rows, experts, n, k, b_colmaj in cases:
        num_x = rows + 7
        a_buf = rng.normal(0.0, 0.5, size=(num_x, k)).astype(np.float32)
        b_shape = (experts, n, k) if b_colmaj else (experts, k, n)
        b_buf = rng.normal(0.0, 0.5, size=b_shape).astype(np.float32)
        lhs_idx = rng.integers(0, num_x, size=rows, dtype=np.uint32)
        # Sorted expert indices with non-uniform run lengths (including singletons and >16 runs).
        rhs_idx = np.sort(rng.integers(0, experts, size=rows, dtype=np.uint32))

        got = _sim_gather_mm_tile_coopmat16(a_buf, b_buf, lhs_idx, rhs_idx, b_colmaj=b_colmaj)

        a_q = _bf16_quant_f32(a_buf)
        b_q = _bf16_quant_f32(b_buf)
        ref = np.empty((rows, n), dtype=np.float32)
        for r in range(rows):
            x_row = a_q[int(lhs_idx[r])]
            w_mat = b_q[int(rhs_idx[r])].T if b_colmaj else b_q[int(rhs_idx[r])]
            ref[r] = _bf16_quant_f32(x_row @ w_mat)

        num = float(np.linalg.norm(got - ref))
        den = float(np.linalg.norm(ref))
        rel = num / den if den > 0.0 else num
        assert rel < 1e-3, f"mismatch rows={rows} n={n} k={k} b_colmaj={b_colmaj}: rel={rel}"


if __name__ == "__main__":
    test_wiring_and_default_on_contract()
    test_simulation_sorted_experts_both_layouts_ragged()
    print("ALL_GATHER_MM_TILE_COOPMAT16_BF16_TESTS_PASS")
