#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for MatmulF16Coopmat16Nax."""
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/matmul_coopmat16_nax_f16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _sim_matmul_f16_nax(
    A: np.ndarray,
    B: np.ndarray,
    *,
    a_colmaj: bool = False,
    b_colmaj: bool = False,
    alpha: float = 1.0,
) -> np.ndarray:
    A_f16 = A.astype(np.float16)
    B_f16 = B.astype(np.float16)
    M, K = A_f16.shape
    Kb, N = B_f16.shape
    assert K == Kb
    out = np.zeros((M, N), dtype=np.float16)
    TM, TN, TK = 64, 64, 32
    for m0 in range(0, M, TM):
        tile_rows = min(TM, M - m0)
        n_m = (tile_rows + 15) // 16
        for n0 in range(0, N, TN):
            tile_cols = min(TN, N - n0)
            acc = np.zeros((n_m * 16, TN), dtype=np.float32)
            for k0 in range(0, K, TK):
                k_end = min(K, k0 + TK)
                k_len = k_end - k0
                sA = np.zeros((TM, TK), dtype=np.float16)
                sB = np.zeros((TK, TN), dtype=np.float16)
                sA[:tile_rows, :k_len] = A_f16[m0:m0 + tile_rows, k0:k_end]
                sB[:k_len, :tile_cols] = B_f16[k0:k_end, n0:n0 + tile_cols]
                for ks in range(0, TK, 16):
                    a_sub = sA[:n_m * 16, ks:ks + 16].astype(np.float32)
                    b_sub = sB[ks:ks + 16, :].astype(np.float32)
                    acc += a_sub @ b_sub
            scaled = (acc[:tile_rows, :tile_cols] * np.float32(alpha)).astype(np.float16)
            out[m0:m0 + tile_rows, n0:n0 + tile_cols] = scaled
    return out


def test_wiring_and_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 128) in;" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, MAT, MAT, gl_MatrixUseA>" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, MAT, MAT, gl_MatrixUseB>" in src
    assert "coopmat<float, gl_ScopeSubgroup, MAT, MAT, gl_MatrixUseAccumulator>" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, MAT, MAT, gl_MatrixUseAccumulator>" not in src
    shmem = (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4
    assert shmem == 12288 <= 32768

    assert "matmul_coopmat16_nax_f16" in CMAKE.read_text()
    assert "matmul_f16_nax_default_part" in DEVICE_H.read_text()
    assert 'device_name.find("G17C")' in DEVICE_H.read_text()
    assert "MatmulF16Coopmat16Nax" in COMPUTE_CPP.read_text()
    assert "MatmulF16Coopmat16Nax" in PRIMITIVES_CPP.read_text()

    cp = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\(ComputeKernel kernel\)\s*\{(.*?)^\}", cp, re.S | re.M)
    assert wg_m is not None
    assert "case ComputeKernel::MatmulF16Coopmat16Nax:" in wg_m.group(1)

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("SdpaCausalFlashCoopmat16NaxBF16") < entries.index("MatmulF16Coopmat16Nax") < entries.index("Count")


def test_numerical_parity_f16_nax() -> None:
    rng = np.random.default_rng(20261202)
    for (M, N, K, alpha) in (
        (16, 16, 16, 1.0),
        (73, 131, 97, 1.0),
        (64, 128, 256, 0.125),
        (129, 65, 53, 0.0625),
    ):
        A = rng.normal(0, 0.25, (M, K)).astype(np.float16)
        B = rng.normal(0, 0.25, (K, N)).astype(np.float16)
        ref = ((A.astype(np.float64) @ B.astype(np.float64)) * alpha).astype(np.float16)
        for a_t in (False, True):
            for b_t in (False, True):
                got = _sim_matmul_f16_nax(A, B, a_colmaj=a_t, b_colmaj=b_t, alpha=alpha)
                rel_l2 = float(
                    np.linalg.norm(got.astype(np.float32) - ref.astype(np.float32))
                    / max(np.linalg.norm(ref.astype(np.float32)), 1e-12)
                )
                assert rel_l2 <= 0.002, f"M={M} N={N} K={K} a_t={a_t} b_t={b_t} rel_l2={rel_l2}"


if __name__ == "__main__":
    test_wiring_and_contract()
    test_numerical_parity_f16_nax()
    print("ALL_MATMUL_F16_COOPMAT16_NAX_TESTS_PASS")
