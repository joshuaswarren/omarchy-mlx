"""Off-M5 contract and online-softmax simulation tests for SdpaCausalFlashCoopmat16NaxBF16."""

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


def _bf16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _bf16_quant_f32(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32).view(np.uint32)
    rounded = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16))
    return (rounded.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _sim_sdpa_nax_bf16(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Exact shader simulation of sdpa_prefill_flash_causal_coopmat16_nax.comp."""
    lq, hd = q_f32.shape
    lk, _ = k_f32.shape
    assert hd == 128 and lk >= lq
    q = _bf16_quant_f32(q_f32)
    k = _bf16_quant_f32(k_f32)
    v = _bf16_quant_f32(v_f32)
    out = np.zeros((lq, hd), dtype=np.float32)
    koff = lk - lq
    neginf = np.float32(-3.4028234663852886e38)

    for row0 in range(0, lq, 16):
        valid_rows = min(16, lq - row0)
        q_tile = np.zeros((16, hd), dtype=np.float32)
        q_tile[:valid_rows] = q[row0 : row0 + valid_rows]

        acc = np.zeros((16, hd), dtype=np.float32)
        m_run = np.full(16, neginf, dtype=np.float32)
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
                    avail = min(16, lk - kb_base)
                    if avail > 0:
                        k_blk[:avail] = k[kb_base : kb_base + avail]
                    s_tile[:, c * 16 : (c + 1) * 16] = (q_tile @ k_blk.T) * np.float32(scale)

            p_hi = np.zeros((16, 32), dtype=np.float32)
            p_lo = np.zeros((16, 32), dtype=np.float32)
            corr = np.ones(16, dtype=np.float32)
            for r in range(16):
                row_valid = (row0 + r) < lq
                visible = row0 + r + koff
                s_row = np.full(32, neginf, dtype=np.float32)
                if row_valid:
                    for e in range(32):
                        gk = k0 + e
                        if gk <= visible and gk < lk:
                            s_row[e] = s_tile[r, e]
                mt = np.float32(np.max(s_row))
                m_new = np.maximum(m_run[r], mt)
                c_val = np.float32(1.0) if m_new == m_run[r] else np.float32(math.exp(float(m_run[r] - m_new)))
                corr[r] = c_val
                row_sum = np.float32(0.0)
                for e in range(32):
                    if s_row[e] > neginf:
                        pe = float(np.float32(math.exp(float(s_row[e] - m_new))))
                        hi_u16 = _bf16_round_u16(pe)
                        hi_f = _bf16_bits_to_f32(hi_u16)
                        lo_u16 = _bf16_round_u16(pe - hi_f)
                        lo_f = _bf16_bits_to_f32(lo_u16)
                        p_hi[r, e] = hi_f
                        p_lo[r, e] = lo_f
                        row_sum = np.float32(row_sum + np.float32(hi_f + lo_f))
                l_run[r] = np.float32(l_run[r] * c_val + row_sum)
                m_run[r] = m_new

            acc *= corr[:, None]
            for c in range(2):
                kb_base = k0 + c * 16
                if kb_base <= last_key:
                    v_blk = np.zeros((16, hd), dtype=np.float32)
                    avail = min(16, lk - kb_base)
                    if avail > 0:
                        v_blk[:avail] = v[kb_base : kb_base + avail]
                    acc += p_hi[:, c * 16 : (c + 1) * 16] @ v_blk
                    acc += p_lo[:, c * 16 : (c + 1) * 16] @ v_blk

        for r in range(valid_rows):
            inv_l = np.float32(1.0 / l_run[r]) if l_run[r] > 0.0 else np.float32(0.0)
            out[row0 + r] = _bf16_quant_f32(acc[r] * inv_l)
    return out


def test_wiring_and_default_on_contract() -> None:
    cmake = (OMARCHY / "CMakeLists.txt").read_text()
    compute_h = (OMARCHY / "compute.h").read_text()
    compute_cpp = (OMARCHY / "compute.cpp").read_text()
    device_h = (OMARCHY / "device.h").read_text()
    primitives = (OMARCHY / "primitives.cpp").read_text()
    shader = (OMARCHY / "shaders" / "sdpa_prefill_flash_causal_coopmat16_nax.comp").read_text()

    assert (
        "omarchy_shader(sdpa_prefill_flash_causal_coopmat16_nax_bf16 "
        "shaders/sdpa_prefill_flash_causal_coopmat16_nax.comp)"
    ) in cmake
    assert '#include "sdpa_prefill_flash_causal_coopmat16_nax_bf16.h"' in compute_cpp
    assert "case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16:" in compute_cpp
    assert "layout(local_size_x = 32) in;" in shader
    assert "coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>" not in shader

    shmem_bytes = 16 * 128 * 2 + 16 * 32 * 4 + 16 * 32 * 2 + 16 * 32 * 2 + 16 * 16 * 4
    assert shmem_bytes == 9216 <= 32768

    m = re.search(r"enum class ComputeKernel[^{]*\{(.*?)\};", compute_h, re.S)
    assert m is not None
    entries = [
        line.split("//")[0].strip().rstrip(",")
        for line in m.group(1).splitlines()
        if line.split("//")[0].strip()
    ]
    assert entries[-1] == "Count"
    idx = entries.index("SdpaCausalFlashCoopmat16NaxBF16")
    assert entries.index("MatmulVecWideBF16") < idx < entries.index("Count")

    wg_block = compute_cpp.split("kernel_subgroup32_workgroup(", 1)[1].split("return 32u;", 1)[0]
    assert "case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16:" in wg_block

    fn = device_h.split("sdpa_causal_flash_coopmat16_nax_default_part(", 1)[1].split("\n}", 1)[0]
    assert "MLX_OMARCHY_SDPA_FLASH_NAX_BF16" in fn
    assert '"G17C"' in fn
    assert "omarchy::ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16" in primitives


def test_simulation_causal_aligned_ragged_and_prefix() -> None:
    rng = np.random.default_rng(20261202)
    scale = 1.0 / math.sqrt(128.0)
    # Aligned, ragged q_len/k_len, prefix-cached (k_len > q_len), and single-tile ragged.
    for lq, lk in [(16, 16), (64, 64), (73, 73), (37, 89), (19, 53)]:
        q = rng.normal(0.0, 0.7, size=(lq, 128)).astype(np.float32)
        k = rng.normal(0.0, 0.7, size=(lk, 128)).astype(np.float32)
        v = rng.normal(0.0, 0.7, size=(lk, 128)).astype(np.float32)

        got = _sim_sdpa_nax_bf16(q, k, v, scale)

        # FP64 causal reference over the same bf16-rounded inputs.
        q64 = _bf16_quant_f32(q).astype(np.float64)
        k64 = _bf16_quant_f32(k).astype(np.float64)
        v64 = _bf16_quant_f32(v).astype(np.float64)
        scores = (q64 @ k64.T) * scale
        koff = lk - lq
        mask = np.triu(np.ones((lq, lk), dtype=bool), k=koff + 1)
        scores[mask] = -1e30
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ref = _bf16_quant_f32((probs @ v64).astype(np.float32))

        assert not np.any(np.isnan(got)), f"NaN in output for lq={lq} lk={lk}"
        num = float(np.linalg.norm(got - ref))
        den = float(np.linalg.norm(ref))
        rel = num / den if den > 0.0 else num
        assert rel < 2e-3, f"mismatch lq={lq} lk={lk}: rel={rel}"


if __name__ == "__main__":
    test_wiring_and_default_on_contract()
    test_simulation_causal_aligned_ragged_and_prefix()
    print("ALL_SDPA_FLASH_COOPMAT16_NAX_BF16_TESTS_PASS")
