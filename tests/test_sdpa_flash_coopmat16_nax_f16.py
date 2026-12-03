#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for SdpaFlashCoopmat16NaxF16{Hd64,Hd128}."""
from pathlib import Path
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/sdpa_prefill_flash_coopmat16_nax_f16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _ref_sdpa(q, k, v, scale, causal):
    lq, lk = q.shape[0], k.shape[0]
    scores = (q.astype(np.float64) @ k.astype(np.float64).T) * float(scale)
    if causal:
        koff = lk - lq
        r = np.arange(lq)[:, None] + koff
        c = np.arange(lk)[None, :]
        scores = np.where(c <= r, scores, -np.inf)
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    p /= np.sum(p, axis=-1, keepdims=True)
    return (p @ v.astype(np.float64)).astype(np.float16)


def _sim_f16_nax(q, k, v, scale, causal):
    lq, hd = q.shape
    lk = k.shape[0]
    q16, k16, v16 = q.astype(np.float16), k.astype(np.float16), v.astype(np.float16)
    koff = (lk - lq) if causal else 0
    out = np.zeros((lq, hd), dtype=np.float16)
    NEGINF = np.float32(-3.4028234663852886e38)

    for row0 in range(0, lq, 16):
        vr = min(16, lq - row0)
        qt = np.zeros((16, hd), dtype=np.float16)
        qt[:vr] = q16[row0:row0 + vr]
        acc = np.zeros((16, hd), dtype=np.float32)
        m_run = np.full(16, NEGINF, dtype=np.float32)
        l_run = np.zeros(16, dtype=np.float32)
        last_key = (row0 + vr - 1 + koff) if causal else (lk - 1)
        tiles = last_key // 32 + 1

        for t in range(tiles):
            k0 = t * 32
            s_tile = np.zeros((16, 32), dtype=np.float32)
            for c in range(2):
                kb = k0 + c * 16
                if kb <= last_key:
                    k_blk = np.zeros((16, hd), dtype=np.float16)
                    cnt = max(0, min(16, lk - kb))
                    if cnt > 0:
                        k_blk[:cnt] = k16[kb:kb + cnt]
                    s_tile[:, c * 16:(c + 1) * 16] = (
                        qt.astype(np.float32) @ k_blk.astype(np.float32).T
                    ) * np.float32(scale)
            p16 = np.zeros((16, 32), dtype=np.float16)
            corr = np.ones(16, dtype=np.float32)
            for r in range(16):
                rv = (row0 + r) < lq
                vis = row0 + r + koff
                sr = np.full(32, NEGINF, dtype=np.float32)
                for j in range(32):
                    gk = k0 + j
                    if rv and (gk < lk) and ((not causal) or (gk <= vis)):
                        sr[j] = s_tile[r, j]
                mt = np.max(sr)
                m_new = max(m_run[r], mt)
                cr = np.float32(1.0) if m_new == m_run[r] else np.exp(m_run[r] - m_new)
                corr[r] = cr
                pe = np.where(sr > NEGINF, np.exp(sr - m_new), np.float32(0.0))
                pf16 = pe.astype(np.float16)
                p16[r] = pf16
                l_run[r] = l_run[r] * cr + np.sum(pf16.astype(np.float32), dtype=np.float32)
                m_run[r] = m_new
            acc *= corr[:, None]
            for c in range(2):
                kb = k0 + c * 16
                if kb <= last_key:
                    v_blk = np.zeros((16, hd), dtype=np.float16)
                    cnt = max(0, min(16, lk - kb))
                    if cnt > 0:
                        v_blk[:cnt] = v16[kb:kb + cnt]
                    acc += p16[:, c * 16:(c + 1) * 16].astype(np.float32) @ v_blk.astype(np.float32)
        safe_l = np.where(l_run > 0.0, l_run, np.float32(1.0))
        inv_l = np.where(l_run > 0.0, np.float32(1.0) / safe_l, np.float32(0.0))
        out[row0:row0 + vr] = (acc[:vr] * inv_l[:vr, None]).astype(np.float16)
    return out


def test_wiring_and_contract() -> None:
    src = SHADER.read_text()
    assert "layout(local_size_x = 32) in;" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>" in src
    assert "coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" in src
    assert "coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" not in src
    assert (16 * 64 * 2 + 16 * 32 * 4 + 16 * 32 * 2 + 16 * 16 * 4) == 6144
    assert (16 * 128 * 2 + 16 * 32 * 4 + 16 * 32 * 2 + 16 * 16 * 4) == 8192

    cmake_t = CMAKE.read_text()
    assert "sdpa_prefill_flash_coopmat16_nax_f16_hd64" in cmake_t
    assert "sdpa_prefill_flash_coopmat16_nax_f16_hd128" in cmake_t
    assert "sdpa_flash_coopmat16_nax_f16_default_part" in DEVICE_H.read_text()
    assert "SdpaFlashCoopmat16NaxF16Hd64" in PRIMITIVES_CPP.read_text()
    assert "SdpaFlashCoopmat16NaxF16Hd128" in PRIMITIVES_CPP.read_text()

    cp = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\(ComputeKernel kernel\)\s*\{(.*?)^\}", cp, re.S | re.M)
    assert wg_m is not None
    assert "case ComputeKernel::SdpaFlashCoopmat16NaxF16Hd64:" in wg_m.group(1)
    assert "case ComputeKernel::SdpaFlashCoopmat16NaxF16Hd128:" in wg_m.group(1)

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
        entries.index("GatedDeltaPrefillCoopmat16NaxBF16")
        < entries.index("SdpaFlashCoopmat16NaxF16Hd64")
        < entries.index("SdpaFlashCoopmat16NaxF16Hd128")
        < entries.index("Count")
    )


def test_numerical_parity_f16_sdpa() -> None:
    rng = np.random.default_rng(20261202)
    cases = [
        (64, 16, 16, True),
        (64, 73, 73, True),
        (64, 73, 150, False),
        (64, 80, 35, False),
        (64, 37, 1, False),
        (128, 64, 64, True),
        (128, 73, 129, True),
        (128, 64, 197, False),
        (128, 85, 19, False),
    ]
    for hd, lq, lk, causal in cases:
        scale = 1.0 / math.sqrt(float(hd))
        q = rng.normal(0, 0.3, (lq, hd)).astype(np.float16)
        k = rng.normal(0, 0.3, (lk, hd)).astype(np.float16)
        v = rng.normal(0, 0.5, (lk, hd)).astype(np.float16)
        ref = _ref_sdpa(q, k, v, scale, causal)
        got = _sim_f16_nax(q, k, v, scale, causal)
        assert np.all(np.isfinite(got))
        rel_l2 = float(
            np.linalg.norm(got.astype(np.float32) - ref.astype(np.float32))
            / max(np.linalg.norm(ref.astype(np.float32)), 1e-12)
        )
        assert rel_l2 <= 0.002, f"hd={hd} lq={lq} lk={lk} causal={causal}: rel_l2={rel_l2}"


if __name__ == "__main__":
    test_wiring_and_contract()
    test_numerical_parity_f16_sdpa()
    print("ALL_SDPA_FLASH_COOPMAT16_NAX_F16_TESTS_PASS")
