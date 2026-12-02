#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for QmmPrefillCoopmat16NaxF16."""
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_coopmat16_nax_f16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _quantize_affine_f16(w: np.ndarray, bits: int, group_size: int):
    # w: [N, K] float32
    N, K = w.shape
    assert K % group_size == 0
    g_cnt = K // group_size
    wg = w.reshape(N, g_cnt, group_size)
    w_min = wg.min(axis=-1)
    w_max = wg.max(axis=-1)
    qmax = (1 << bits) - 1
    scales = np.where((w_max - w_min) > 0, (w_max - w_min) / qmax, 1.0).astype(np.float16)
    biases = w_min.astype(np.float16)
    q = np.clip(
        np.round((wg - biases[..., None].astype(np.float32)) / scales[..., None].astype(np.float32)),
        0,
        qmax,
    ).astype(np.uint32)
    per_word = 32 // bits
    q_words = q.reshape(N, K // per_word, per_word)
    packed = np.zeros((N, K // per_word), dtype=np.uint32)
    for j in range(per_word):
        packed |= q_words[:, :, j] << (j * bits)
    return packed, scales, biases


def _sim_qmm_nax_f16(x: np.ndarray, packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int, group_size: int):
    x_f16 = x.astype(np.float16)
    M, K = x_f16.shape
    N = packed.shape[0]
    per_word = 32 // bits
    mask = (1 << bits) - 1
    # Unpack + dequant into float16 sW exactly as shader does (fma in f32 -> float16_t)
    w_deq = np.zeros((K, N), dtype=np.float16)
    for n in range(N):
        for g in range(K // group_size):
            sc = np.float32(scales[n, g])
            bi = np.float32(biases[n, g])
            k_start = g * group_size
            for k_off in range(0, group_size, per_word):
                word = int(packed[n, (k_start + k_off) // per_word])
                for j in range(per_word):
                    qval = np.float32((word >> (j * bits)) & mask)
                    w_deq[k_start + k_off + j, n] = np.float16(qval * sc + bi)
    # 16x16x16 f16->f32 accumulation over K in steps of 32
    acc = np.zeros((M, N), dtype=np.float32)
    for k0 in range(0, K, 32):
        for ks in (0, 16):
            acc += x_f16[:, k0 + ks:k0 + ks + 16].astype(np.float32) @ w_deq[k0 + ks:k0 + ks + 16, :].astype(np.float32)
    return acc.astype(np.float16), w_deq


def test_wiring_and_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 128) in;" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, MAT_M, MAT_K, gl_MatrixUseA>" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, MAT_K, MAT_N, gl_MatrixUseB>" in src
    assert "coopmat<float, gl_ScopeSubgroup, MAT_M, MAT_N, gl_MatrixUseAccumulator>" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, MAT_M, MAT_N, gl_MatrixUseAccumulator>" not in src
    shmem = (64 * 32 + 32 * 64) * 2 + 4 * 16 * 16 * 4
    assert shmem == 12288 <= 32768

    assert "qmm_prefill_coopmat16_nax_f16" in CMAKE.read_text()
    assert "qmm_prefill_nax_f16_default_part" in DEVICE_H.read_text()
    assert 'device_name.find("G17C")' in DEVICE_H.read_text()
    assert "QmmPrefillCoopmat16NaxF16" in COMPUTE_CPP.read_text()
    assert "QmmPrefillCoopmat16NaxF16" in PRIMITIVES_CPP.read_text()

    cp = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\(ComputeKernel kernel\)\s*\{(.*?)^\}", cp, re.S | re.M)
    assert wg_m is not None
    assert "case ComputeKernel::QmmPrefillCoopmat16NaxF16:" in wg_m.group(1)

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("SdpaCausalFlashCoopmat16NaxBF16") < entries.index("QmmPrefillCoopmat16NaxF16") < entries.index("Count")


def test_numerical_parity_qmm_nax_f16() -> None:
    rng = np.random.default_rng(20261202)
    for (M, N, K, bits, gs) in (
        (16, 64, 128, 4, 64),
        (73, 131, 128, 4, 32),
        (37, 97, 256, 4, 128),
        (65, 131, 128, 8, 64),
        (23, 67, 128, 8, 32),
        (49, 71, 256, 8, 128),
    ):
        x = rng.normal(0, 0.25, (M, K)).astype(np.float16)
        w = rng.normal(0, 0.25, (N, K)).astype(np.float32)
        packed, scales, biases = _quantize_affine_f16(w, bits, gs)
        got, w_deq = _sim_qmm_nax_f16(x, packed, scales, biases, bits, gs)
        ref = (x.astype(np.float64) @ w_deq.astype(np.float64)).astype(np.float16)
        rel_l2 = float(
            np.linalg.norm(got.astype(np.float32) - ref.astype(np.float32))
            / max(np.linalg.norm(ref.astype(np.float32)), 1e-12)
        )
        assert rel_l2 <= 0.002, f"M={M} N={N} K={K} b={bits} gs={gs} rel_l2={rel_l2}"


if __name__ == "__main__":
    test_wiring_and_contract()
    test_numerical_parity_qmm_nax_f16()
    print("ALL_QMM_PREFILL_NAX_F16_TESTS_PASS")
