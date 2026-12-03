"""Off-M5 contract and shader simulation tests for MatmulBF16Coopmat16Nax."""

from __future__ import annotations

import math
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


def _sim_matmul_coopmat16_nax(
    a_buf: np.ndarray,
    b_buf: np.ndarray,
    m: int,
    n: int,
    k: int,
    a_colmaj: bool,
    b_colmaj: bool,
    alpha: float = 1.0,
) -> np.ndarray:
    """Exact tile-and-staging simulation of shaders/matmul_coopmat16_nax_bf16.comp."""
    tm, tn, tk, mat = 64, 64, 32, 16
    a_q = _bf16_quant_f32(a_buf)
    b_q = _bf16_quant_f32(b_buf)
    out = np.zeros((m, n), dtype=np.float32)
    m_tiles = (m + tm - 1) // tm
    n_tiles = (n + tn - 1) // tn

    for ty in range(m_tiles):
        m0 = ty * tm
        tile_rows = min(tm, m - m0)
        n_m = (tile_rows + mat - 1) // mat
        for tx in range(n_tiles):
            n0 = tx * tn
            # 4 subgroups each own a 16-col strip with n_m 16x16 f32 accumulators.
            acc = [np.zeros((n_m, mat, mat), dtype=np.float32) for _ in range(4)]
            for k0 in range(0, k, tk):
                # Stage sA exactly as in shader.
                sA = np.zeros(tm * tk, dtype=np.float32)
                if not a_colmaj:
                    for mb in range(n_m):
                        for rl_off in range(mat):
                            rl = mb * mat + rl_off
                            for kk in range(tk):
                                if rl < tile_rows and (k0 + kk) < k:
                                    sA[rl * tk + kk] = a_q[m0 + rl, k0 + kk]
                else:
                    for kk in range(tk):
                        for rl in range(tm):
                            if rl < tile_rows and (k0 + kk) < k:
                                sA[kk * tm + rl] = a_q[k0 + kk, m0 + rl]

                # Stage sB exactly as in shader.
                sB = np.zeros(tk * tn, dtype=np.float32)
                if not b_colmaj:
                    for kk in range(tk):
                        for cl in range(tn):
                            if (k0 + kk) < k and (n0 + cl) < n:
                                sB[kk * tn + cl] = b_q[k0 + kk, n0 + cl]
                else:
                    for cl in range(tn):
                        for kk in range(tk):
                            if (n0 + cl) < n and (k0 + kk) < k:
                                sB[cl * tk + kk] = b_q[n0 + cl, k0 + kk]

                for sg in range(4):
                    for ks in range(0, tk, mat):
                        if not b_colmaj:
                            # RowMajor stride=tn starting at ks*tn + sg*mat
                            mat_b = np.empty((mat, mat), dtype=np.float32)
                            for r in range(mat):
                                base = (ks + r) * tn + sg * mat
                                mat_b[r, :] = sB[base : base + mat]
                        else:
                            # ColumnMajor stride=tk starting at sg*mat*tk + ks
                            mat_b = np.empty((mat, mat), dtype=np.float32)
                            for c in range(mat):
                                base = (sg * mat + c) * tk + ks
                                mat_b[:, c] = sB[base : base + mat]

                        for mb in range(n_m):
                            if not a_colmaj:
                                # RowMajor stride=tk starting at mb*mat*tk + ks
                                mat_a = np.empty((mat, mat), dtype=np.float32)
                                for r in range(mat):
                                    base = (mb * mat + r) * tk + ks
                                    mat_a[r, :] = sA[base : base + mat]
                            else:
                                # ColumnMajor stride=tm starting at ks*tm + mb*mat
                                mat_a = np.empty((mat, mat), dtype=np.float32)
                                for c in range(mat):
                                    base = (ks + c) * tm + mb * mat
                                    mat_a[:, c] = sA[base : base + mat]
                            acc[sg][mb] += mat_a @ mat_b

            for sg in range(4):
                out_col_base = n0 + sg * mat
                for mb in range(n_m):
                    m_off = mb * mat
                    for r in range(mat):
                        if m_off + r >= tile_rows:
                            continue
                        for c in range(mat):
                            if out_col_base + c >= n:
                                continue
                            val = float(np.float32(acc[sg][mb][r, c]) * np.float32(alpha))
                            u16 = _bf16_round_u16(val)
                            out[m0 + m_off + r, out_col_base + c] = struct.unpack(
                                "<f", struct.pack("<I", u16 << 16)
                            )[0]
    return out


def test_wiring_and_default_on_contract() -> None:
    cmake = (OMARCHY / "CMakeLists.txt").read_text()
    compute_h = (OMARCHY / "compute.h").read_text()
    compute_cpp = (OMARCHY / "compute.cpp").read_text()
    device_h = (OMARCHY / "device.h").read_text()
    primitives = (OMARCHY / "primitives.cpp").read_text()
    shader = (OMARCHY / "shaders" / "matmul_coopmat16_nax_bf16.comp").read_text()

    assert "omarchy_shader(matmul_coopmat16_nax_bf16 shaders/matmul_coopmat16_nax_bf16.comp)" in cmake
    assert '#include "matmul_coopmat16_nax_bf16.h"' in compute_cpp
    assert "case ComputeKernel::MatmulBF16Coopmat16Nax:" in compute_cpp
    assert "GL_EXT_bfloat16" in shader
    assert "GL_KHR_cooperative_matrix" in shader
    assert "gl_CooperativeMatrixLayoutRowMajor" in shader
    assert "gl_CooperativeMatrixLayoutColumnMajor" in shader
    assert "params.alpha" in shader

    # Shared memory footprint fits well within 32 KiB.
    shmem_bytes = (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4
    assert shmem_bytes == 12288 <= 32768

    # Enum placed after QmmPrefillFpCoopmat16NaxBF16 and before Count.
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", compute_h, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    idx = entries.index("MatmulBF16Coopmat16Nax")
    assert entries.index("QmmPrefillFpCoopmat16NaxBF16") < idx < entries.index("Count")

    # Registered in 128-lane subgroup-32 workgroup table.
    wg_block = compute_cpp.split("kernel_subgroup32_workgroup(", 1)[1].split("return 128u;", 1)[0]
    assert "case ComputeKernel::MatmulBF16Coopmat16Nax:" in wg_block

    # Default-on on G17C with MLX_OMARCHY_MATMUL_NAX_BF16 override.
    fn = device_h.split("matmul_bf16_nax_default_part(", 1)[1].split("\n}", 1)[0]
    assert "MLX_OMARCHY_MATMUL_NAX_BF16" in fn
    assert '"G17C"' in fn
    assert "omarchy::ComputeKernel::MatmulBF16Coopmat16Nax" in primitives
    assert "matmul_bf16_nax_default_part" in primitives


def test_simulation_all_orientations_ragged_and_alpha() -> None:
    rng = np.random.default_rng(20261202)
    cases = [
        (17, 19, 23, False, False, 1.0),
        (65, 131, 97, False, True, 1.0),
        (33, 67, 49, True, False, 1.0),
        (49, 81, 63, True, True, 1.0),
        (32, 64, 256, False, True, 1.0 / math.sqrt(256.0)),  # SDPA head_dim=256 Q@K^T
        (32, 256, 64, False, False, 1.0),                    # SDPA head_dim=256 P@V
    ]
    for m, n, k, a_t, b_t, alpha in cases:
        a_shape = (k, m) if a_t else (m, k)
        b_shape = (n, k) if b_t else (k, n)
        a_buf = rng.normal(0.0, 0.5, size=a_shape).astype(np.float32)
        b_buf = rng.normal(0.0, 0.5, size=b_shape).astype(np.float32)

        got = _sim_matmul_coopmat16_nax(a_buf, b_buf, m, n, k, a_t, b_t, alpha=alpha)

        a_mat = _bf16_quant_f32(a_buf).T if a_t else _bf16_quant_f32(a_buf)
        b_mat = _bf16_quant_f32(b_buf).T if b_t else _bf16_quant_f32(b_buf)
        ref = _bf16_quant_f32((a_mat @ b_mat) * np.float32(alpha))

        num = float(np.linalg.norm(got - ref))
        den = float(np.linalg.norm(ref))
        rel = num / den if den > 0.0 else num
        assert rel < 1e-3, f"mismatch m={m} n={n} k={k} a_t={a_t} b_t={b_t}: rel={rel}"


if __name__ == "__main__":
    test_wiring_and_default_on_contract()
    test_simulation_all_orientations_ragged_and_alpha()
    print("ALL_MATMUL_BF16_COOPMAT16_NAX_TESTS_PASS")
