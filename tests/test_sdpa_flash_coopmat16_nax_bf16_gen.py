#!/usr/bin/env python3
"""Off-M5 contract and numerical parity tests for SdpaFlashCoopmat16NaxBF16Hd64
and SdpaFlashBidirCoopmat16NaxBF16Hd128."""
import math
import random
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/sdpa_prefill_flash_coopmat16_nax_bf16.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"


def _bf16_bits(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<I", _bf16_bits(x) << 16))[0]


def _flash_bf16_reference(q, k, v, scale: float, causal: bool):
    lq = len(q)
    lk = len(k)
    hd = len(q[0])
    koff = (lk - lq) if causal else 0
    out = [[0.0] * hd for _ in range(lq)]
    for qi in range(lq):
        visible = (qi + koff) if causal else (lk - 1)
        m_run = -3.4028234663852886e38
        l_run = 0.0
        acc = [0.0] * hd
        last_key = min(visible, lk - 1)
        tiles = last_key // 32 + 1
        for t in range(tiles):
            k0 = t * 32
            scores = []
            mt = -3.4028234663852886e38
            for e in range(32):
                gk = k0 + e
                if gk <= visible and gk < lk:
                    s = sum(q[qi][d] * k[gk][d] for d in range(hd)) * scale
                else:
                    s = -3.4028234663852886e38
                scores.append(s)
                if s > mt:
                    mt = s
            m_new = max(m_run, mt)
            corr = 1.0 if m_new == m_run else math.exp(m_run - m_new)
            acc = [a * corr for a in acc]
            s_sum = 0.0
            for e in range(32):
                gk = k0 + e
                if scores[e] > -3.4028234663852886e38:
                    pe = math.exp(scores[e] - m_new)
                    p_hi = _bf16_round(pe)
                    p_lo = _bf16_round(pe - p_hi)
                    s_sum += p_hi + p_lo
                    for d in range(hd):
                        acc[d] += p_hi * v[gk][d] + p_lo * v[gk][d]
            l_run = l_run * corr + s_sum
            m_run = m_new
        inv_l = (1.0 / l_run) if l_run > 0.0 else 0.0
        out[qi] = [_bf16_round(a * inv_l) for a in acc]
    return out


def _exact_f32_sdpa(q, k, v, scale: float, causal: bool):
    lq = len(q)
    lk = len(k)
    hd = len(q[0])
    koff = (lk - lq) if causal else 0
    out = []
    for qi in range(lq):
        visible = (qi + koff) if causal else (lk - 1)
        scores = [
            sum(q[qi][d] * k[gk][d] for d in range(hd)) * scale
            for gk in range(min(visible + 1, lk))
        ]
        m = max(scores)
        ws = [math.exp(s - m) for s in scores]
        inv = 1.0 / sum(ws)
        row = [0.0] * hd
        for gk, w in enumerate(ws):
            wn = w * inv
            for d in range(hd):
                row[d] += wn * v[gk][d]
        out.append(row)
    return out


def test_wiring_and_shader_structure() -> None:
    shader = SHADER.read_text()
    assert "GL_KHR_cooperative_matrix" in shader
    assert "GL_EXT_bfloat16" in shader
    assert "layout(local_size_x = 32) in;" in shader
    assert "#ifndef SDPA_HD" in shader
    assert "(params.flags & 1u) != 0u" in shader
    assert "HD_GROUPS = HD / 32u" in shader

    cmake = CMAKE.read_text()
    assert "omarchy_shader(sdpa_prefill_flash_coopmat16_nax_bf16_hd64 shaders/sdpa_prefill_flash_coopmat16_nax_bf16.comp -DSDPA_HD=64u)" in cmake
    assert "omarchy_shader(sdpa_prefill_flash_bidir_coopmat16_nax_bf16_hd128 shaders/sdpa_prefill_flash_coopmat16_nax_bf16.comp -DSDPA_HD=128u)" in cmake

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    for k in ("SdpaFlashCoopmat16NaxBF16Hd64", "SdpaFlashBidirCoopmat16NaxBF16Hd128"):
        assert entries.index("GatedDeltaPrefillCoopmat16NaxBF16") < entries.index(k) < entries.index("Count")

    cc = COMPUTE_CPP.read_text()
    wg_m = re.search(r"kernel_subgroup32_workgroup\([^)]*\)\s*\{(.*?)\n\}", cc, re.S)
    assert wg_m is not None
    for k in ("SdpaFlashCoopmat16NaxBF16Hd64", "SdpaFlashBidirCoopmat16NaxBF16Hd128"):
        assert f"case ComputeKernel::{k}:" in wg_m.group(1)

    prim = PRIMITIVES_CPP.read_text()
    assert "SdpaFlashCoopmat16NaxBF16Hd64" in prim
    assert "SdpaFlashBidirCoopmat16NaxBF16Hd128" in prim
    assert "params.flags = do_causal_ ? 1u : 0u;" in prim
    assert "kGenSharedBytes = gen_hd64 ? 7168u : 9216u;" in prim


def test_numerical_parity() -> None:
    rng = random.Random(20261202)
    cases = [
        # (lq, lk, hd, causal)
        (19, 19, 64, True),
        (21, 37, 64, True),
        (23, 17, 64, False),   # cross-attn lk < lq
        (35, 49, 64, False),   # bidir ragged
        (17, 13, 128, False),  # cross-attn hd=128 lk < lq
        (37, 51, 128, False),  # bidir ragged hd=128
    ]
    for lq, lk, hd, causal in cases:
        q = [[_bf16_round(rng.uniform(-0.6, 0.6)) for _ in range(hd)] for _ in range(lq)]
        k = [[_bf16_round(rng.uniform(-0.6, 0.6)) for _ in range(hd)] for _ in range(lk)]
        v = [[_bf16_round(rng.uniform(-0.6, 0.6)) for _ in range(hd)] for _ in range(lk)]
        scale = 1.0 / math.sqrt(hd)
        got = _flash_bf16_reference(q, k, v, scale, causal)
        ref = _exact_f32_sdpa(q, k, v, scale, causal)
        num = sum((got[i][j] - ref[i][j]) ** 2 for i in range(lq) for j in range(hd))
        den = sum(ref[i][j] ** 2 for i in range(lq) for j in range(hd))
        rel = math.sqrt(num / den)
        assert rel < 0.005, f"case {(lq, lk, hd, causal)} rel_l2={rel}"


if __name__ == "__main__":
    test_wiring_and_shader_structure()
    test_numerical_parity()
    print("ALL_SDPA_FLASH_COOPMAT16_NAX_BF16_GEN_TESTS_PASS")
