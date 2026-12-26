#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for SdpaCausalFlashCoopmat16NaxBF16Hd256."""
from pathlib import Path
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/sdpa_prefill_flash_causal_coopmat16_nax_hd256.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _bf16_round(x: np.ndarray) -> np.ndarray:
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    rounded = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return rounded.view(np.float32)


def _ref_causal_sdpa(q, k, v, scale):
    lq, lk = q.shape[0], k.shape[0]
    koff = lk - lq
    scores = (q.astype(np.float64) @ k.astype(np.float64).T) * float(scale)
    r_idx = np.arange(lq)[:, None] + koff
    c_idx = np.arange(lk)[None, :]
    scores = np.where(c_idx <= r_idx, scores, -np.inf)
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    p /= np.sum(p, axis=-1, keepdims=True)
    return _bf16_round((p @ v.astype(np.float64)).astype(np.float32))


def _sim_hd256_nax(q, k, v, scale):
    lq, hd = q.shape
    lk = k.shape[0]
    assert hd == 256 and lk >= lq >= 16
    q_bf = _bf16_round(q)
    k_bf = _bf16_round(k)
    v_bf = _bf16_round(v)
    koff = lk - lq
    out = np.zeros((lq, hd), dtype=np.float32)
    NEGINF = np.float32(-3.4028234663852886e38)

    for row0 in range(0, lq, 16):
        valid_rows = min(16, lq - row0)
        q_tile = np.zeros((16, hd), dtype=np.float32)
        q_tile[:valid_rows] = q_bf[row0:row0 + valid_rows]
        acc_lo = np.zeros((16, 128), dtype=np.float32)
        acc_hi = np.zeros((16, 128), dtype=np.float32)
        m_run = np.full(16, NEGINF, dtype=np.float32)
        l_run = np.zeros(16, dtype=np.float32)
        last_key = row0 + valid_rows - 1 + koff
        tiles = last_key // 32 + 1

        for t in range(tiles):
            k0 = t * 32
            s_tile = np.zeros((16, 32), dtype=np.float32)
            for c in range(2):
                kb_base = k0 + c * 16
                if kb_base <= last_key:
                    k_blk = np.zeros((16, hd), dtype=np.float32)
                    cnt = max(0, min(16, lk - kb_base))
                    if cnt > 0:
                        k_blk[:cnt] = k_bf[kb_base:kb_base + cnt]
                    # Walk 16-wide column blocks in the shader's MMA order.
                    sc = np.zeros((16, 16), dtype=np.float32)
                    for d in range(0, hd, 16):
                        sc += q_tile[:, d:d+16] @ k_blk[:, d:d+16].T
                    s_tile[:, c * 16:(c + 1) * 16] = sc * np.float32(scale)

            p_hi_t = np.zeros((16, 32), dtype=np.float32)
            p_lo_t = np.zeros((16, 32), dtype=np.float32)
            corr = np.ones(16, dtype=np.float32)
            for r in range(16):
                row_valid = (row0 + r) < lq
                visible = row0 + r + koff
                s_row = np.full(32, NEGINF, dtype=np.float32)
                for j in range(32):
                    gk = k0 + j
                    if row_valid and gk <= visible and gk < lk:
                        s_row[j] = s_tile[r, j]
                mt = np.max(s_row)
                m_new = max(m_run[r], mt)
                c_r = np.float32(1.0) if m_new == m_run[r] else np.exp(m_run[r] - m_new)
                corr[r] = c_r
                pe = np.where(s_row > NEGINF, np.exp(s_row - m_new), np.float32(0.0))
                p_hi = _bf16_round(pe)
                p_lo = _bf16_round(pe - p_hi)
                p_hi_t[r] = p_hi
                p_lo_t[r] = p_lo
                l_run[r] = l_run[r] * c_r + np.sum(p_hi + p_lo, dtype=np.float32)
                m_run[r] = m_new

            acc_lo *= corr[:, None]
            acc_hi *= corr[:, None]
            for c in range(2):
                kb_base = k0 + c * 16
                if kb_base <= last_key:
                    v_blk = np.zeros((16, hd), dtype=np.float32)
                    cnt = max(0, min(16, lk - kb_base))
                    if cnt > 0:
                        v_blk[:cnt] = v_bf[kb_base:kb_base + cnt]
                    pa = p_hi_t[:, c * 16:(c + 1) * 16]
                    pb = p_lo_t[:, c * 16:(c + 1) * 16]
                    acc_lo += pa @ v_blk[:, :128] + pb @ v_blk[:, :128]
                    acc_hi += pa @ v_blk[:, 128:] + pb @ v_blk[:, 128:]

        safe_l = np.where(l_run > 0.0, l_run, np.float32(1.0))
        inv_l = np.where(l_run > 0.0, np.float32(1.0) / safe_l, np.float32(0.0)).astype(np.float32)
        full = np.concatenate([acc_lo, acc_hi], axis=1) * inv_l[:, None]
        out[row0:row0 + valid_rows] = _bf16_round(full[:valid_rows])
    return out


def test_wiring_and_contract() -> None:
    src = SHADER.read_text()
    assert "const uint HD = 256u;" in src
    assert "layout(local_size_x = 32) in;" in src
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>" in src
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>" in src
    assert "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" in src
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" not in src
    assert "s_kv[MAT * HD]" in src
    assert "s_kv, d * MAT, HD, gl_CooperativeMatrixLayoutColumnMajor" in src
    assert "s_kv, HALF_HD + d * MAT, HD, gl_CooperativeMatrixLayoutRowMajor" in src
    # Full-width Q and K/V tiles, upper accumulator, scores, p_hi/lo, and correction.
    shmem = 2 * 16 * 256 * 2 + 16 * 128 * 4 + 16 * 32 * (4 + 2 + 2) + 16 * 16 * 4
    select = PRIMITIVES_CPP.with_name("sdpa_prefill_select.h").read_text()
    assert f"kSdpaCausalNaxHd256SharedBytes = {shmem}u;" in select
    assert shmem <= 32768

    assert "sdpa_prefill_flash_causal_coopmat16_nax_hd256_bf16" in CMAKE.read_text()
    assert "SdpaCausalFlashCoopmat16NaxBF16Hd256" in COMPUTE_CPP.read_text()
    assert "SdpaCausalFlashCoopmat16NaxBF16Hd256" in PRIMITIVES_CPP.read_text()

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    assert entries.index("SdpaCausalFlashCoopmat16NaxBF16") < entries.index("SdpaCausalFlashCoopmat16NaxBF16Hd256") < entries.index("Count")


def test_numerical_parity_hd256() -> None:
    rng = np.random.default_rng(20261202)
    scale = 1.0 / math.sqrt(256.0)
    for lq, lk in ((16, 16), (16, 31), (17, 33), (64, 64), (73, 73), (37, 89), (128, 257)):
        q = rng.normal(0, 0.25, (lq, 256)).astype(np.float32)
        k = rng.normal(0, 0.25, (lk, 256)).astype(np.float32)
        v = rng.normal(0, 0.5, (lk, 256)).astype(np.float32)
        ref = _ref_causal_sdpa(_bf16_round(q), _bf16_round(k), _bf16_round(v), scale)
        got = _sim_hd256_nax(q, k, v, scale)
        assert np.all(np.isfinite(got))
        rel_l2 = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12))
        assert rel_l2 <= 0.002, f"hd256 lq={lq} lk={lk}: rel_l2={rel_l2}"


if __name__ == "__main__":
    test_wiring_and_contract()
    test_numerical_parity_hd256()
    print("ALL_SDPA_FLASH_COOPMAT16_NAX_HD256_BF16_TESTS_PASS")
