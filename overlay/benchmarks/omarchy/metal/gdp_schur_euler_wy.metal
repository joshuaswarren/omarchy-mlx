// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Lean-4-certified 3-Stage Decoupled Parallel Schur-Euler WY Gated DeltaProduct
// (R = 3) Metal 4 (matmul2d, C = 16 => M = 48) and Metal 3 (simdgroup_float8x8,
// C = 8 => M = 24) prefill kernels, plus scalar sequential baseline (gdp_seq_bf16).
//
// Cross-pollinated from justrach/nanoattention PR #44 (`nc_m4_gdp_wy_*`) into
// MLX tensor layouts:
//   q     : bfloat[T, H, DK]          (pre-scaled by 1/sqrt(DK))
//   k     : bfloat[T * 3, H, DK]
//   v     : bfloat[T * 3, H, DV]
//   g     : float[T, H]               (post-exp decay gate in (0, 1])
//   beta  : float[T * 3, H]           (post-sigmoid gate in (0, 1])
//   h0/hf : float[H, DV, DK]
//   out   : bfloat[T, H, DV]
//
// Certified by `proofs/SchurEulerWy.lean`:
//   - `leaf4_wy_exact`, `block2x2_schur_euler_exact`, `block3x3_schur_euler_exact`
//   - `strict_lower_euler_exact`, `tree_ancestor_euler_exact`

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GdpParams {
    uint T;
    uint H;
    uint dk;
    uint dv;
    uint nChunks;
    uint pad0;
    uint pad1;
    uint pad2;
};

// ============================================================================
// Arm A (Baseline): Sequential Scalar Gated DeltaProduct (R = 3)
// Exact Metal twin of omarchy-mlx's shipped scalar `gated_delta_prefill.comp -DPRODUCT=1`:
// 4 lanes per Dv row, 32 Dv rows per 128-thread TG, register-resident state slice.
// Grid: (H, DV / 32, 1), TG: (128, 1, 1)
// ============================================================================
template <uint DK>
static inline void gdp_seq_bf16_impl(
    const device bfloat *q,
    const device bfloat *k,
    const device bfloat *v,
    const device float *g,
    const device float *beta,
    const device float *h0,
    device bfloat *out,
    device float *hf,
    constant GdpParams &p,
    uint2 tgp,
    uint lid,
    threadgroup float *sk,
    threadgroup float *sq)
{
    constexpr uint LANES = 4u;
    constexpr uint SLICE = DK / LANES; // 32 or 16
    constexpr uint ROWS_PER_TG = 32u;

    const uint h = tgp.x;
    const uint dv_base = tgp.y * ROWS_PER_TG;
    const uint row = lid / LANES;
    const uint sub = lid & (LANES - 1u);
    const uint dv = dv_base + row;
    const uint T = p.T;
    const uint H = p.H;
    const uint DV = p.dv;
    if (h >= H || dv >= DV) return;

    float st[SLICE];
    const ulong st_row = (ulong(h) * DV + dv) * DK + sub * SLICE;
    for (uint i = 0u; i < SLICE; ++i) {
        st[i] = h0[st_row + i];
    }

    for (uint t = 0u; t < T; ++t) {
        const float gt = g[ulong(t) * H + h];
        for (uint i = 0u; i < SLICE; ++i) {
            st[i] *= gt;
        }
        for (uint r = 0u; r < 3u; ++r) {
            const uint step = t * 3u + r;
            if (lid < DK) {
                sk[lid] = float(k[(ulong(step) * H + h) * DK + lid]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float part = 0.0f;
            const uint k0 = sub * SLICE;
            for (uint i = 0u; i < SLICE; ++i) {
                part = fma(st[i], sk[k0 + i], part);
            }
            // Sum across the 4 lanes owning this Dv row
            part += simd_shuffle_xor(part, 1u);
            part += simd_shuffle_xor(part, 2u);

            const float bt = beta[ulong(step) * H + h];
            const float vt = float(v[(ulong(step) * H + h) * DV + dv]);
            const float delta = (vt - part) * bt;
            for (uint i = 0u; i < SLICE; ++i) {
                st[i] = fma(delta, sk[k0 + i], st[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid < DK) {
            sq[lid] = float(q[(ulong(t) * H + h) * DK + lid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float opart = 0.0f;
        const uint k0 = sub * SLICE;
        for (uint i = 0u; i < SLICE; ++i) {
            opart = fma(st[i], sq[k0 + i], opart);
        }
        opart += simd_shuffle_xor(opart, 1u);
        opart += simd_shuffle_xor(opart, 2u);
        if (sub == 0u) {
            out[(ulong(t) * H + h) * DV + dv] = bfloat(opart);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < SLICE; ++i) {
        hf[st_row + i] = st[i];
    }
}

kernel void gdp_seq_bf16_dk128(
    const device bfloat *q [[buffer(0)]], const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], const device float *h0 [[buffer(5)]],
    device bfloat *out [[buffer(6)]], device float *hf [[buffer(7)]],
    constant GdpParams &p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup float sk[128u];
    threadgroup float sq[128u];
    gdp_seq_bf16_impl<128u>(q, k, v, g, beta, h0, out, hf, p, tgp, lid, sk, sq);
}

kernel void gdp_seq_bf16_dk64(
    const device bfloat *q [[buffer(0)]], const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], const device float *h0 [[buffer(5)]],
    device bfloat *out [[buffer(6)]], device float *hf [[buffer(7)]],
    constant GdpParams &p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup float sk[64u];
    threadgroup float sq[64u];
    gdp_seq_bf16_impl<64u>(q, k, v, g, beta, h0, out, hf, p, tgp, lid, sk, sq);
}

// ============================================================================
// Arm B1: Lean-4-Certified 3-Stage Decoupled Parallel Schur-Euler WY
// Metal 3 `simdgroup_float8x8` (C = 8, R = 3 => M = 24 = 3x8)
// Exact FP32 algorithmic twin of Vulkan `gated_delta_product_wy.comp`.
// ============================================================================
struct Wy24WsPtrs {
    device float *wkq;   // [N, 32, DK]
    device float *kend;  // [N, 24, DK]
    device float *uw;    // [N, n_dv8, 3, 64]
    device float *qk;    // [N, 3, 64]
    device float *qs;    // [N, n_dv8, 64]
    device float *meta;  // [N, 16]
};

static inline Wy24WsPtrs wy24_ws_layout(device float *ws, ulong N, ulong n_dv8, ulong DK) {
    Wy24WsPtrs w;
    ulong off = 0ul;
    w.wkq  = ws + off; off += N * 32ul * DK;
    w.kend = ws + off; off += N * 24ul * DK;
    w.uw   = ws + off; off += N * n_dv8 * 192ul;
    w.qk   = ws + off; off += N * 192ul;
    w.qs   = ws + off; off += N * n_dv8 * 64ul;
    w.meta = ws + off;
    return w;
}

template <uint DK>
static inline void gdp_wy24_prep_impl(
    const device bfloat *q,
    const device bfloat *k,
    const device bfloat *v,
    const device float *g,
    const device float *beta,
    device float *ws_raw,
    constant GdpParams &p,
    uint2 tgp,
    uint lid,
    threadgroup float *sKQ,
    threadgroup float *sBlk,
    threadgroup float *sT,
    threadgroup float *sZ20,
    threadgroup float *sDec,
    threadgroup float *sMeta)
{
    constexpr uint C = 8u;
    constexpr uint R = 3u;
    constexpr uint M = 24u;
    constexpr uint KSTEPS = DK / 8u;

    const uint T = p.T;
    const uint H = p.H;
    const uint DV = p.dv;
    const uint nChunks = p.nChunks;
    const uint h = tgp.x;
    const uint c = tgp.y;
    if (T == 0u || h >= H || c >= nChunks) return;

    const uint t0 = c * C;
    if (t0 >= T) return;
    const uint valid = min(C, T - t0);
    const uint m_eff = valid * R;
    const uint n_dv8 = DV >> 3u;

    const uint sg = lid >> 5u;
    const uint lane = lid & 31u;
    const uint e0 = lane * 2u;
    const uint r0 = e0 >> 3u;
    const uint c0 = e0 & 7u;

    const ulong N_tot = ulong(H) * ulong(nChunks);
    const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
    Wy24WsPtrs ws = wy24_ws_layout(ws_raw, N_tot, ulong(n_dv8), ulong(DK));

    // Phase 0: Stage K[24, DK], Q[8, DK], log-decay prefix sums, beta
    for (uint idx = lid; idx < M * DK; idx += 128u) {
        const uint p_idx = idx / DK;
        const uint d = idx - p_idx * DK;
        sKQ[idx] = (p_idx < m_eff) ? float(k[(ulong(t0 * R + p_idx) * H + h) * DK + d]) : 0.0f;
    }
    for (uint idx = lid; idx < C * DK; idx += 128u) {
        const uint r = idx / DK;
        const uint d = idx - r * DK;
        sKQ[M * DK + idx] = (r < valid) ? float(q[(ulong(t0 + r) * H + h) * DK + d]) : 0.0f;
    }
    if (sg == 0u) {
        float gv = 0.0f;
        if (lane < valid) {
            gv = log(max(g[ulong(t0 + lane) * H + h], 1.17549435e-38f));
        }
        const float g_inc = simd_prefix_inclusive_sum(gv);
        const float g_end = simd_shuffle(g_inc, ushort(valid - 1u));
        if (lane < C) {
            sMeta[lane] = g_inc;
            const float gam = (lane < valid) ? exp(g_inc) : 0.0f;
            sMeta[8u + lane] = gam;
            sMeta[16u + lane] = (lane < valid) ? exp(g_end - g_inc) : 0.0f;
            if (lane == valid - 1u) ws.meta[cid * 16ul] = gam;
        }
    }
    if (lid < M) {
        sMeta[24u + lid] = (lid < m_eff) ? beta[ulong(t0 * R + lid) * H + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Decay table + tiled K_end^T + tiled Gam_q * Q
    if (lid < 64u) {
        const uint tp = lid >> 3u;
        const uint tr = lid & 7u;
        sDec[lid] = (tr <= tp) ? exp(sMeta[tp] - sMeta[tr]) : 0.0f;
    }
    device float *kend_dst = ws.kend + cid * (M * DK);
    for (uint idx = lid; idx < M * DK; idx += 128u) {
        const uint blk = idx >> 6u;
        const uint e = idx & 63u;
        const uint kk = blk / 3u;
        const uint rb = blk - kk * 3u;
        const uint k_loc = e >> 3u;
        const uint p_loc = e & 7u;
        const uint p_idx = rb * 8u + p_loc;
        const float dec = (p_idx < m_eff) ? sMeta[16u + (p_idx / R)] : 0.0f;
        kend_dst[idx] = sKQ[p_idx * DK + kk * 8u + k_loc] * dec;
    }
    device float *wkq_dst = ws.wkq + cid * ((M + C) * DK);
    for (uint idx = lid; idx < C * DK; idx += 128u) {
        const uint kk = idx >> 6u;
        const uint e = idx & 63u;
        const uint r = e >> 3u;
        const uint kc = e & 7u;
        wkq_dst[(kk * 4u + 3u) * 64u + e] = sKQ[(M + r) * DK + kk * 8u + kc] * sMeta[8u + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Balanced lower-triangular [KK; QK] = [K; Q] @ K^T
    simdgroup_float8x8 ma, mb;
    if (sg < 3u) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        if (sg == 0u) {
            for (uint kk = 0u; kk < KSTEPS; ++kk) {
                simdgroup_load(mb, sKQ + 0u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
                simdgroup_load(ma, sKQ + 0u * 8u * DK + kk * 8u, DK, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
                simdgroup_load(ma, sKQ + 2u * 8u * DK + kk * 8u, DK, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            }
            simdgroup_store(acc0, sBlk + 0u * 64u, 8u);
            simdgroup_store(acc1, sBlk + 3u * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint p0 = r0, tp0 = p0 / R;
            const float bp0 = sMeta[24u + p0];
            sBlk[0u * 64u + e0]      = (c0 < r0 && p0 < m_eff) ? (bp0 * sDec[tp0 * 8u + (c0 / R)] * sBlk[0u * 64u + e0]) : 0.0f;
            sBlk[0u * 64u + e0 + 1u] = (c0 + 1u < r0 && p0 < m_eff) ? (bp0 * sDec[tp0 * 8u + ((c0 + 1u) / R)] * sBlk[0u * 64u + e0 + 1u]) : 0.0f;
            const uint p2 = 16u + r0, tp2 = p2 / R;
            const float bp2 = sMeta[24u + p2];
            sBlk[3u * 64u + e0]      = (p2 < m_eff) ? (bp2 * sDec[tp2 * 8u + (c0 / R)] * sBlk[3u * 64u + e0]) : 0.0f;
            sBlk[3u * 64u + e0 + 1u] = (p2 < m_eff) ? (bp2 * sDec[tp2 * 8u + ((c0 + 1u) / R)] * sBlk[3u * 64u + e0 + 1u]) : 0.0f;
        } else if (sg == 1u) {
            for (uint kk = 0u; kk < KSTEPS; ++kk) {
                simdgroup_load(ma, sKQ + 1u * 8u * DK + kk * 8u, DK, ulong2(0, 0), false);
                simdgroup_load(mb, sKQ + 0u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
                simdgroup_load(mb, sKQ + 1u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            }
            simdgroup_store(acc0, sBlk + 1u * 64u, 8u);
            simdgroup_store(acc1, sBlk + 2u * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint p1 = 8u + r0, tp1 = p1 / R;
            const float bp1 = sMeta[24u + p1];
            sBlk[1u * 64u + e0]      = (p1 < m_eff) ? (bp1 * sDec[tp1 * 8u + (c0 / R)] * sBlk[1u * 64u + e0]) : 0.0f;
            sBlk[1u * 64u + e0 + 1u] = (p1 < m_eff) ? (bp1 * sDec[tp1 * 8u + ((c0 + 1u) / R)] * sBlk[1u * 64u + e0 + 1u]) : 0.0f;
            sBlk[2u * 64u + e0]      = (c0 < r0 && p1 < m_eff) ? (bp1 * sDec[tp1 * 8u + ((8u + c0) / R)] * sBlk[2u * 64u + e0]) : 0.0f;
            sBlk[2u * 64u + e0 + 1u] = (c0 + 1u < r0 && p1 < m_eff) ? (bp1 * sDec[tp1 * 8u + ((8u + c0 + 1u) / R)] * sBlk[2u * 64u + e0 + 1u]) : 0.0f;
        } else {
            for (uint kk = 0u; kk < KSTEPS; ++kk) {
                simdgroup_load(ma, sKQ + 2u * 8u * DK + kk * 8u, DK, ulong2(0, 0), false);
                simdgroup_load(mb, sKQ + 1u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
                simdgroup_load(mb, sKQ + 2u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            }
            simdgroup_store(acc0, sBlk + 4u * 64u, 8u);
            simdgroup_store(acc1, sBlk + 5u * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint p2 = 16u + r0, tp2 = p2 / R;
            const float bp2 = sMeta[24u + p2];
            sBlk[4u * 64u + e0]      = (p2 < m_eff) ? (bp2 * sDec[tp2 * 8u + ((8u + c0) / R)] * sBlk[4u * 64u + e0]) : 0.0f;
            sBlk[4u * 64u + e0 + 1u] = (p2 < m_eff) ? (bp2 * sDec[tp2 * 8u + ((8u + c0 + 1u) / R)] * sBlk[4u * 64u + e0 + 1u]) : 0.0f;
            sBlk[5u * 64u + e0]      = (c0 < r0 && p2 < m_eff) ? (bp2 * sDec[tp2 * 8u + ((16u + c0) / R)] * sBlk[5u * 64u + e0]) : 0.0f;
            sBlk[5u * 64u + e0 + 1u] = (c0 + 1u < r0 && p2 < m_eff) ? (bp2 * sDec[tp2 * 8u + ((16u + c0 + 1u) / R)] * sBlk[5u * 64u + e0 + 1u]) : 0.0f;
        }
    } else {
        simdgroup_float8x8 qk0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 qk1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 qk2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint kk = 0u; kk < KSTEPS; ++kk) {
            simdgroup_load(ma, sKQ + M * DK + kk * 8u, DK, ulong2(0, 0), false);
            simdgroup_load(mb, sKQ + 0u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(qk0, ma, mb, qk0);
            simdgroup_load(mb, sKQ + 1u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(qk1, ma, mb, qk1);
            simdgroup_load(mb, sKQ + 2u * 8u * DK + kk * 8u, DK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(qk2, ma, mb, qk2);
        }
        simdgroup_store(qk0, sT + 0u * 64u, 8u);
        simdgroup_store(qk1, sT + 1u * 64u, 8u);
        simdgroup_store(qk2, sT + 2u * 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *qk_dst = ws.qk + cid * 192ul;
        const uint r_lim = R * (r0 + 1u);
        for (uint b = 0u; b < 3u; ++b) {
            const uint ri0 = b * 8u + c0;
            const uint ri1 = ri0 + 1u;
            qk_dst[b * 64u + e0]      = (r0 < valid && ri0 < r_lim) ? (sDec[r0 * 8u + (ri0 / R)] * sT[b * 64u + e0]) : 0.0f;
            qk_dst[b * 64u + e0 + 1u] = (r0 < valid && ri1 < r_lim) ? (sDec[r0 * 8u + (ri1 / R)] * sT[b * 64u + e0 + 1u]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3a: Exact FP32 1 -> 4 -> 8 Schur-Euler diagonal inversion + B*Gam*K
    if (sg < 3u) {
        const uint diag_slot = (sg == 0u) ? 0u : ((sg == 1u) ? 2u : 5u);
        threadgroup float *D = sBlk + diag_slot * 64u;
        threadgroup float *T_sg = sT + sg * 64u;
        if (lane < 2u) {
            const uint o = lane * 4u;
            const float l10 = D[(o + 1u) * 8u + (o + 0u)];
            const float l20 = D[(o + 2u) * 8u + (o + 0u)];
            const float l21 = D[(o + 2u) * 8u + (o + 1u)];
            const float l30 = D[(o + 3u) * 8u + (o + 0u)];
            const float l31 = D[(o + 3u) * 8u + (o + 1u)];
            const float l32 = D[(o + 3u) * 8u + (o + 2u)];
            const float q20 = l21 * l10;
            const float q30 = fma(l31, l10, l32 * l20);
            const float q31 = l32 * l21;
            D[(o + 0u) * 8u + (o + 0u)] = 1.0f;
            D[(o + 1u) * 8u + (o + 0u)] = -l10;
            D[(o + 1u) * 8u + (o + 1u)] = 1.0f;
            D[(o + 2u) * 8u + (o + 0u)] = -l20 + q20;
            D[(o + 2u) * 8u + (o + 1u)] = -l21;
            D[(o + 2u) * 8u + (o + 2u)] = 1.0f;
            D[(o + 3u) * 8u + (o + 0u)] = fma(-l32, q20, -l30 + q30);
            D[(o + 3u) * 8u + (o + 1u)] = -l31 + q31;
            D[(o + 3u) * 8u + (o + 2u)] = -l32;
            D[(o + 3u) * 8u + (o + 3u)] = 1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
            const uint r4 = lane >> 2u, c4 = lane & 3u;
            float s = 0.0f;
            for (uint k = 0u; k < 4u; ++k) s = fma(D[(4u + r4) * 8u + k], D[k * 8u + c4], s);
            T_sg[lane] = s;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
            const uint r4 = lane >> 2u, c4 = lane & 3u;
            float a_val = 0.0f;
            for (uint k = 0u; k < 4u; ++k) a_val = fma(D[(4u + r4) * 8u + (4u + k)], T_sg[k * 4u + c4], a_val);
            D[(4u + r4) * 8u + c4] = -a_val;
        }
    } else {
        for (uint p_idx = 0u; p_idx < M; ++p_idx) {
            const float bg = (p_idx < m_eff) ? (sMeta[24u + p_idx] * sMeta[8u + (p_idx / R)]) : 0.0f;
            for (uint d = lane; d < DK; d += 32u) sKQ[p_idx * DK + d] *= bg;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3b: Parallel 3-step Schur-Euler Merge (8 -> 24)
    if (sg < 3u) {
        const uint ls = (sg == 0u) ? 1u : ((sg == 1u) ? 3u : 4u);
        const uint rs = (sg == 2u) ? 2u : 0u;
        simdgroup_load(ma, sBlk + ls * 64u, 8u);
        simdgroup_load(mb, sBlk + rs * 64u, 8u);
        simdgroup_float8x8 tm;
        simdgroup_multiply(tm, ma, mb);
        simdgroup_store(tm, sT + sg * 64u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3u) {
        const uint ls = (sg == 0u) ? 2u : 5u;
        simdgroup_load(ma, sBlk + ls * 64u, 8u);
        simdgroup_load(mb, sT + sg * 64u, 8u);
        simdgroup_float8x8 res;
        simdgroup_multiply(res, ma, mb);
        res.thread_elements()[0] = -res.thread_elements()[0];
        res.thread_elements()[1] = -res.thread_elements()[1];
        if (sg == 1u) simdgroup_store(res, sZ20, 8u);
        else simdgroup_store(res, sBlk + ((sg == 0u) ? 1u : 4u) * 64u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        simdgroup_load(ma, sBlk + 4u * 64u, 8u);
        simdgroup_load(mb, sT + 0u * 64u, 8u);
        simdgroup_float8x8 prod;
        simdgroup_multiply(prod, ma, mb);
        simdgroup_store(prod, sT + 1u * 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        sBlk[3u * 64u + e0]      = sZ20[e0]      - sT[1u * 64u + e0];
        sBlk[3u * 64u + e0 + 1u] = sZ20[e0 + 1u] - sT[1u * 64u + e0 + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: Wk[24, DK] = A_inv @ (B*Gam*K)
    simdgroup_float8x8 a00, a10, a11, a20, a21, a22;
    simdgroup_load(a00, sBlk + 0u * 64u, 8u);
    simdgroup_load(a10, sBlk + 1u * 64u, 8u);
    simdgroup_load(a11, sBlk + 2u * 64u, 8u);
    simdgroup_load(a20, sBlk + 3u * 64u, 8u);
    simdgroup_load(a21, sBlk + 4u * 64u, 8u);
    simdgroup_load(a22, sBlk + 5u * 64u, 8u);

    device float *wk_dst = ws.wkq + cid * ((M + C) * DK);
    for (uint kk = sg; kk < KSTEPS; kk += 4u) {
        device float *tile_dst = wk_dst + kk * 256u;
        simdgroup_float8x8 bk0, bk1, bk2, w0, w1, w2;
        simdgroup_load(bk0, sKQ + 0u * 8u * DK + kk * 8u, DK);
        simdgroup_load(bk1, sKQ + 1u * 8u * DK + kk * 8u, DK);
        simdgroup_load(bk2, sKQ + 2u * 8u * DK + kk * 8u, DK);
        simdgroup_multiply(w0, a00, bk0);
        simdgroup_store(w0, tile_dst + 0u * 64u, 8u);
        simdgroup_multiply(w1, a10, bk0);
        simdgroup_multiply_accumulate(w1, a11, bk1, w1);
        simdgroup_store(w1, tile_dst + 1u * 64u, 8u);
        simdgroup_multiply(w2, a20, bk0);
        simdgroup_multiply_accumulate(w2, a21, bk1, w2);
        simdgroup_multiply_accumulate(w2, a22, bk2, w2);
        simdgroup_store(w2, tile_dst + 2u * 64u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5: U[24, DV] = A_inv @ (B*V)
    for (uint dv32 = 0u; dv32 < DV; dv32 += 32u) {
        const uint d_lim = min(32u, DV - dv32);
        for (uint idx = lid; idx < M * 32u; idx += 128u) {
            const uint p_idx = idx >> 5u;
            const uint d = idx & 31u;
            sKQ[idx] = (p_idx < m_eff && d < d_lim)
                ? (sMeta[24u + p_idx] * float(v[(ulong(t0 * R + p_idx) * H + h) * DV + dv32 + d]))
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint dv8 = (dv32 >> 3u) + sg;
        if (dv8 < n_dv8) {
            device float *uw_dst = ws.uw + (cid * ulong(n_dv8) + dv8) * 192ul;
            simdgroup_float8x8 bv0, bv1, bv2, u0, u1, u2;
            simdgroup_load(bv0, sKQ + 0u * 8u * 32u + sg * 8u, 32u);
            simdgroup_load(bv1, sKQ + 1u * 8u * 32u + sg * 8u, 32u);
            simdgroup_load(bv2, sKQ + 2u * 8u * 32u + sg * 8u, 32u);
            simdgroup_multiply(u0, a00, bv0);
            simdgroup_store(u0, uw_dst + 0u * 64u, 8u);
            simdgroup_multiply(u1, a10, bv0);
            simdgroup_multiply_accumulate(u1, a11, bv1, u1);
            simdgroup_store(u1, uw_dst + 1u * 64u, 8u);
            simdgroup_multiply(u2, a20, bv0);
            simdgroup_multiply_accumulate(u2, a21, bv1, u2);
            simdgroup_multiply_accumulate(u2, a22, bv2, u2);
            simdgroup_store(u2, uw_dst + 2u * 64u, 8u);
        }
        if (dv32 + 32u < DV) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint DK>
static inline void gdp_wy24_scan_impl(
    device float *ws_raw,
    const device float *h0,
    device float *hf,
    constant GdpParams &p,
    uint2 tgp)
{
    constexpr uint C = 8u;
    constexpr uint M = 24u;
    constexpr uint KSTEPS = DK / 8u;

    const uint T = p.T, H = p.H, DV = p.dv, nChunks = p.nChunks;
    const uint h = tgp.x;
    const uint dv8 = tgp.y;
    const uint dv0 = dv8 * 8u;
    if (T == 0u || h >= H || dv0 >= DV || nChunks == 0u) return;

    const uint n_dv8 = DV >> 3u;
    const ulong N_tot = ulong(H) * ulong(nChunks);
    Wy24WsPtrs ws = wy24_ws_layout(ws_raw, N_tot, ulong(n_dv8), ulong(DK));

    // Keep persistent FP32 state S^T[DK, 8] directly in simdgroup_float8x8 registers!
    // Zero threadgroup memory and zero barriers in the entire Stage 2 scan!
    simdgroup_float8x8 S_tile[KSTEPS];
    const device float *i_st = h0 + (ulong(h) * DV + dv0) * DK;
    for (uint kk = 0u; kk < KSTEPS; ++kk) {
        simdgroup_load(S_tile[kk], i_st + kk * 8u, DK, ulong2(0, 0), true);
    }

    for (uint c = 0u; c < nChunks; ++c) {
        const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
        const device float *wkq_c = ws.wkq + cid * ((M + C) * DK);
        const device float *kend_c = ws.kend + cid * (M * DK);
        device float *uw_c = ws.uw + (cid * ulong(n_dv8) + dv8) * 192ul;
        device float *qs_c = ws.qs + (cid * ulong(n_dv8) + dv8) * 64ul;
        const float gam_end = ws.meta[cid * 16ul];

        // Op 1: [Wk; GQ] @ S^T directly from contiguous 256B tiled device workspace
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

        for (uint kk = 0u; kk < KSTEPS; ++kk) {
            const device float *tile = wkq_c + kk * 256u;
            simdgroup_float8x8 ma;
            simdgroup_load(ma, tile + 0u * 64u, 8u);
            simdgroup_multiply_accumulate(acc0, ma, S_tile[kk], acc0);
            simdgroup_load(ma, tile + 1u * 64u, 8u);
            simdgroup_multiply_accumulate(acc1, ma, S_tile[kk], acc1);
            simdgroup_load(ma, tile + 2u * 64u, 8u);
            simdgroup_multiply_accumulate(acc2, ma, S_tile[kk], acc2);
            simdgroup_load(ma, tile + 3u * 64u, 8u);
            simdgroup_multiply_accumulate(acc3, ma, S_tile[kk], acc3);
        }

        simdgroup_float8x8 w0, w1, w2;
        simdgroup_load(w0, uw_c + 0u * 64u, 8u);
        simdgroup_load(w1, uw_c + 1u * 64u, 8u);
        simdgroup_load(w2, uw_c + 2u * 64u, 8u);
        w0.thread_elements()[0] -= acc0.thread_elements()[0];
        w0.thread_elements()[1] -= acc0.thread_elements()[1];
        w1.thread_elements()[0] -= acc1.thread_elements()[0];
        w1.thread_elements()[1] -= acc1.thread_elements()[1];
        w2.thread_elements()[0] -= acc2.thread_elements()[0];
        w2.thread_elements()[1] -= acc2.thread_elements()[1];
        simdgroup_store(w0, uw_c + 0u * 64u, 8u);
        simdgroup_store(w1, uw_c + 1u * 64u, 8u);
        simdgroup_store(w2, uw_c + 2u * 64u, 8u);
        simdgroup_store(acc3, qs_c, 8u);

        // Op 2: S^T = gam_end * S^T + K_end^T @ W (pre-transposed tiled 256B loads!)
        for (uint kk = 0u; kk < KSTEPS; ++kk) {
            const device float *tile = kend_c + kk * 192u;
            S_tile[kk].thread_elements()[0] *= gam_end;
            S_tile[kk].thread_elements()[1] *= gam_end;
            simdgroup_float8x8 ma;
            simdgroup_load(ma, tile + 0u * 64u, 8u);
            simdgroup_multiply_accumulate(S_tile[kk], ma, w0, S_tile[kk]);
            simdgroup_load(ma, tile + 1u * 64u, 8u);
            simdgroup_multiply_accumulate(S_tile[kk], ma, w1, S_tile[kk]);
            simdgroup_load(ma, tile + 2u * 64u, 8u);
            simdgroup_multiply_accumulate(S_tile[kk], ma, w2, S_tile[kk]);
        }
    }

    device float *o_st = hf + (ulong(h) * DV + dv0) * DK;
    for (uint kk = 0u; kk < KSTEPS; ++kk) {
        simdgroup_store(S_tile[kk], o_st + kk * 8u, DK, ulong2(0, 0), true);
    }
}

template <uint DK>
static inline void gdp_wy24_out_impl(
    device float *ws_raw,
    device bfloat *out,
    constant GdpParams &p,
    uint3 tgp,
    uint lane,
    threadgroup float *s_y)
{
    constexpr uint C = 8u;
    const uint T = p.T, H = p.H, DV = p.dv, nChunks = p.nChunks;
    const uint h = tgp.x, c = tgp.y, dv8 = tgp.z, dv0 = dv8 * 8u;
    if (T == 0u || h >= H || c >= nChunks || dv0 >= DV) return;
    const uint t0 = c * C;
    if (t0 >= T) return;
    const uint valid = min(C, T - t0);
    const uint n_dv8 = DV >> 3u;
    const ulong N_tot = ulong(H) * ulong(nChunks);
    const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
    Wy24WsPtrs ws = wy24_ws_layout(ws_raw, N_tot, ulong(n_dv8), ulong(DK));

    const device float *qk_c = ws.qk + cid * 192ul;
    const device float *w_c  = ws.uw + (cid * ulong(n_dv8) + dv8) * 192ul;
    const device float *qs_c = ws.qs + (cid * ulong(n_dv8) + dv8) * 64ul;

    simdgroup_float8x8 acc_y;
    simdgroup_load(acc_y, qs_c, 8u);
    for (uint b = 0u; b < 3u; ++b) {
        simdgroup_float8x8 ma, mb;
        simdgroup_load(ma, qk_c + b * 64u, 8u);
        simdgroup_load(mb, w_c + b * 64u, 8u);
        simdgroup_multiply_accumulate(acc_y, ma, mb, acc_y);
    }
    simdgroup_store(acc_y, s_y, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint e0 = lane * 2u, r0 = e0 >> 3u, c0 = e0 & 7u;
    if (r0 < valid) {
        const ulong base = (ulong(t0 + r0) * H + h) * DV + dv0 + c0;
        out[base]      = bfloat(s_y[e0]);
        out[base + 1u] = bfloat(s_y[e0 + 1u]);
    }
}

kernel void gdp_wy24_prep_dk128(
    const device bfloat *q [[buffer(0)]], const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *ws [[buffer(5)]],
    constant GdpParams &p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup float sKQ[32u * 128u];
    threadgroup float sBlk[6u * 64u];
    threadgroup float sT[3u * 64u];
    threadgroup float sZ20[64u];
    threadgroup float sDec[64u];
    threadgroup float sMeta[64u];
    gdp_wy24_prep_impl<128u>(q, k, v, g, beta, ws, p, tgp, lid, sKQ, sBlk, sT, sZ20, sDec, sMeta);
}

kernel void gdp_wy24_scan_dk128(
    device float *ws [[buffer(0)]], const device float *h0 [[buffer(1)]],
    device float *hf [[buffer(2)]], constant GdpParams &p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    gdp_wy24_scan_impl<128u>(ws, h0, hf, p, tgp);
}

kernel void gdp_wy24_out_dk128(
    device float *ws [[buffer(0)]], device bfloat *out [[buffer(1)]],
    constant GdpParams &p [[buffer(2)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_y[64u];
    gdp_wy24_out_impl<128u>(ws, out, p, tgp, lane, s_y);
}

kernel void gdp_wy24_prep_dk64(
    const device bfloat *q [[buffer(0)]], const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]], const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]], device float *ws [[buffer(5)]],
    constant GdpParams &p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup float sKQ[32u * 64u];
    threadgroup float sBlk[6u * 64u];
    threadgroup float sT[3u * 64u];
    threadgroup float sZ20[64u];
    threadgroup float sDec[64u];
    threadgroup float sMeta[64u];
    gdp_wy24_prep_impl<64u>(q, k, v, g, beta, ws, p, tgp, lid, sKQ, sBlk, sT, sZ20, sDec, sMeta);
}

kernel void gdp_wy24_scan_dk64(
    device float *ws [[buffer(0)]], const device float *h0 [[buffer(1)]],
    device float *hf [[buffer(2)]], constant GdpParams &p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]])
{
    gdp_wy24_scan_impl<64u>(ws, h0, hf, p, tgp);
}

kernel void gdp_wy24_out_dk64(
    device float *ws [[buffer(0)]], device bfloat *out [[buffer(1)]],
    constant GdpParams &p [[buffer(2)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_y[64u];
    gdp_wy24_out_impl<64u>(ws, out, p, tgp, lane, s_y);
}

// ============================================================================
// Arm B2: Lean-4-Certified 3-Stage Decoupled Parallel Schur-Euler WY
// Metal 4 NAX `mpp::tensor_ops::matmul2d` (C = 16, R = 3 => M = 48 = 3x16, DK = 128)
// Direct cross-pollination of justrach/nanoattention PR #44 (`nc_m4_gdp_wy_*`)
// adapted to MLX [T, H, D] BF16 Q/K/V + FP32 g/beta/state layout.
// ============================================================================
struct M4WyWsPtrs {
    device half *wkq;    // [N, 64, 128]      = N * 16384 B
    device half *kend;   // [N, 48, 128]      = N * 12288 B
    device half *uw;     // [N, n_vt, 48, 32] = N * n_vt * 3072 B
    device half *qk;     // [N, 3, 16, 16]    = N * 1536 B
    device float *qs;    // [N, n_vt, 16, 32] = N * n_vt * 2048 B
    device float *meta;  // [N, 16]           = N * 64 B
};

static inline M4WyWsPtrs m4_wy_ws_layout(device uchar *ws_raw, ulong N, ulong n_vt) {
    M4WyWsPtrs w;
    ulong off = 0ul;
    w.wkq  = reinterpret_cast<device half *>(ws_raw + off);  off += N * 16384ul;
    w.kend = reinterpret_cast<device half *>(ws_raw + off);  off += N * 12288ul;
    w.uw   = reinterpret_cast<device half *>(ws_raw + off);  off += N * n_vt * 3072ul;
    w.qk   = reinterpret_cast<device half *>(ws_raw + off);  off += N * 1536ul;
    w.qs   = reinterpret_cast<device float *>(ws_raw + off); off += N * n_vt * 2048ul;
    w.meta = reinterpret_cast<device float *>(ws_raw + off);
    return w;
}

kernel void gdp_m4_wy48_prep(
    const device bfloat *q [[buffer(0)]],
    const device bfloat *k [[buffer(1)]],
    const device bfloat *v [[buffer(2)]],
    const device float *g [[buffer(3)]],
    const device float *beta [[buffer(4)]],
    device uchar *ws_raw [[buffer(5)]],
    constant GdpParams &p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    constexpr uint TB = 16u;
    constexpr uint DB = 32u;
    constexpr uint DK = 128u;
    constexpr uint HS = 3u;
    constexpr uint MB = TB * HS; // 48

    const uint T = p.T, H = p.H, dv = p.dv, nChunks = p.nChunks;
    const uint h = tgp.x, c = tgp.y;
    if (T == 0u || h >= H || c >= nChunks || p.dk != DK || (dv & (DB - 1u)) != 0u || dv > 128u) return;

    const uint t0 = c * TB;
    if (t0 >= T) return;
    const uint tt = min(TB, T - t0);
    const uint m_eff = tt * HS;
    const uint n_vt = dv >> 5u;

    const uint sg = lid >> 5u;
    const uint lane = lid & 31u;

    const ulong N_tot = ulong(H) * ulong(nChunks);
    const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
    M4WyWsPtrs ws = m4_wy_ws_layout(ws_raw, N_tot, ulong(n_vt));

    alignas(16) threadgroup half sKQ[64u * 128u];
    alignas(16) threadgroup half sPool[3072u];
    alignas(16) threadgroup float sDec[16u * 16u];
    alignas(16) threadgroup float sMeta[128u];

    threadgroup float *sG = sMeta;
    threadgroup float *sGam = sMeta + 16u;
    threadgroup float *sBeta = sMeta + 32u;
    threadgroup float *sDecEnd = sMeta + 80u;
    threadgroup float *sRed = sMeta + 96u;

    threadgroup half *sBlk = sPool;
    threadgroup float *sDiag = reinterpret_cast<threadgroup float *>(sPool + 1536u);
    threadgroup half *sT = sPool + 1536u;
    threadgroup float *sTmpF = reinterpret_cast<threadgroup float *>(sKQ + MB * DK);

    using TGMat = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

    constexpr auto desc_16x32x128 = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x16x128 = matmul2d_descriptor(
        16, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x16x16 = matmul2d_descriptor(
        16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_16x128x16_mac = matmul2d_descriptor(
        16, 128, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_16x32x16_mac = matmul2d_descriptor(
        16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_16x32x128, execution_simdgroup> op_16x32x128;
    matmul2d<desc_16x16x128, execution_simdgroup> op_16x16x128;
    matmul2d<desc_16x16x16, execution_simdgroup> op_16x16x16;
    matmul2d<desc_16x128x16_mac, execution_simdgroups<4>> op_wk_mac;
    matmul2d<desc_16x32x16_mac, execution_simdgroup> op_u_mac;

    // Phase 0: Stage K[48, 128], Q[16, 128], log-decay prefix sums, beta
    for (uint idx = lid; idx < MB * 32u; idx += 128u) {
        const uint p_idx = idx >> 5u;
        const uint c4 = idx & 31u;
        half4 kv = half4(0.0f);
        if (p_idx < m_eff) {
            const device bfloat *kp = k + (ulong(t0 * HS + p_idx) * H + h) * DK + c4 * 4u;
            kv = half4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
        }
        reinterpret_cast<threadgroup half4 *>(sKQ + p_idx * DK)[c4] = kv;
    }
    for (uint idx = lid; idx < TB * 32u; idx += 128u) {
        const uint r = idx >> 5u;
        const uint c4 = idx & 31u;
        half4 qv = half4(0.0f);
        if (r < tt) {
            const device bfloat *qp = q + (ulong(t0 + r) * H + h) * DK + c4 * 4u;
            qv = half4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
        }
        reinterpret_cast<threadgroup half4 *>(sKQ + (MB + r) * DK)[c4] = qv;
    }
    if (sg == 0u) {
        float log_a = 0.0f;
        if (lane < tt) {
            log_a = log(max(g[ulong(t0 + lane) * H + h], 1.17549435e-38f));
        }
        const float g_val = simd_prefix_inclusive_sum(log_a);
        const float g_end = simd_shuffle(g_val, ushort(tt - 1u));
        if (lane < TB) {
            sG[lane] = g_val;
            const float gam = exp(g_val);
            sGam[lane] = gam;
            sDecEnd[lane] = (lane < tt) ? exp(min(g_end - g_val, 0.0f)) : 0.0f;
            if (lane == tt - 1u) ws.meta[cid * 16ul] = gam;
        }
    }
    if (lid < MB) {
        sBeta[lid] = (lid < m_eff) ? beta[ulong(t0 * HS + lid) * H + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: 16x16 decay table + K_end + Gam_q * Q
    for (uint kk = 0u; kk < 2u; ++kk) {
        const uint idx = kk * 128u + lid;
        const uint tp = idx >> 4u, tr = idx & 15u;
        sDec[idx] = (tr <= tp) ? exp(min(sG[tp] - sG[tr], 0.0f)) : 0.0f;
    }
    device half *kend_dst = ws.kend + cid * 6144ul;
    for (uint idx = lid; idx < MB * 32u; idx += 128u) {
        const uint p_idx = idx >> 5u, c4 = idx & 31u;
        const float dec = (p_idx < m_eff) ? sDecEnd[p_idx / HS] : 0.0f;
        const half4 kv = reinterpret_cast<threadgroup half4 *>(sKQ + p_idx * DK)[c4];
        reinterpret_cast<device half4 *>(kend_dst + p_idx * DK)[c4] = half4(float4(kv) * dec);
    }
    device half *gq_dst = ws.wkq + cid * 8192ul + 6144ul;
    for (uint idx = lid; idx < TB * 32u; idx += 128u) {
        const uint r = idx >> 5u, c4 = idx & 31u;
        const float gam = (r < tt) ? sGam[r] : 0.0f;
        const half4 qv = reinterpret_cast<threadgroup half4 *>(sKQ + (MB + r) * DK)[c4];
        reinterpret_cast<device half4 *>(gq_dst + r * DK)[c4] = half4(float4(qv) * gam);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Balanced [KK; QK] = [K; Q] @ K^T via Metal 4 matmul2d
    auto tK0 = TGMat(sKQ + 0u * (16u * DK), dextents<int32_t, 2>(128, 16));
    auto tK1 = TGMat(sKQ + 1u * (16u * DK), dextents<int32_t, 2>(128, 16));
    auto tK2 = TGMat(sKQ + 2u * (16u * DK), dextents<int32_t, 2>(128, 16));
    auto acc_kk = op_16x16x128.template get_destination_cooperative_tensor<TGMat, TGMat, float>();

    if (sg == 0u) {
        op_16x16x128.run(tK0, tK0, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]), ip = uint(idx[1]);
            sDiag[0u * 256u + ip * 16u + ir] =
                (ir < ip && ip < m_eff) ? (sBeta[ip] * sDec[(ip / HS) * 16u + (ir / HS)] * acc_kk[i]) : 0.0f;
        }
        op_16x16x128.run(tK2, tK0, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]), ip = uint(idx[1]), p_idx = 32u + ip;
            sBlk[3u * 256u + ip * 16u + ir] =
                half((p_idx < m_eff) ? (sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (ir / HS)] * acc_kk[i]) : 0.0f);
        }
    } else if (sg == 1u) {
        op_16x16x128.run(tK1, tK0, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]), ip = uint(idx[1]), p_idx = 16u + ip;
            sBlk[1u * 256u + ip * 16u + ir] =
                half((p_idx < m_eff) ? (sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (ir / HS)] * acc_kk[i]) : 0.0f);
        }
        op_16x16x128.run(tK1, tK1, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]), ip = uint(idx[1]), p_idx = 16u + ip, r_idx = 16u + ir;
            sDiag[1u * 256u + ip * 16u + ir] =
                (ir < ip && p_idx < m_eff) ? (sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (r_idx / HS)] * acc_kk[i]) : 0.0f;
        }
    } else if (sg == 2u) {
        op_16x16x128.run(tK2, tK1, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]), ip = uint(idx[1]), p_idx = 32u + ip, r_idx = 16u + ir;
            sBlk[4u * 256u + ip * 16u + ir] =
                half((p_idx < m_eff) ? (sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (r_idx / HS)] * acc_kk[i]) : 0.0f);
        }
        op_16x16x128.run(tK2, tK2, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint ir = uint(idx[0]), ip = uint(idx[1]), p_idx = 32u + ip, r_idx = 32u + ir;
            sDiag[2u * 256u + ip * 16u + ir] =
                (ir < ip && p_idx < m_eff) ? (sBeta[p_idx] * sDec[(p_idx / HS) * 16u + (r_idx / HS)] * acc_kk[i]) : 0.0f;
        }
    } else {
        device half *qk_dst = ws.qk + cid * 768ul;
        auto tQ = TGMat(sKQ + MB * DK, dextents<int32_t, 2>(128, 16));
        auto tK01 = TGMat(sKQ, dextents<int32_t, 2>(128, 32));
        auto acc_qk = op_16x32x128.template get_destination_cooperative_tensor<TGMat, TGMat, float>();
        op_16x32x128.run(tQ, tK01, acc_qk);
        for (uint16_t i = 0u; i < acc_qk.get_capacity(); ++i) {
            if (!acc_qk.is_valid_element(i)) continue;
            const auto idx = acc_qk.get_multidimensional_index(i);
            const uint r_idx = uint(idx[0]), t_loc = uint(idx[1]);
            const float qkv = (t_loc < tt && r_idx < HS * (t_loc + 1u))
                ? (sDec[t_loc * 16u + (r_idx / HS)] * acc_qk[i]) : 0.0f;
            qk_dst[(r_idx >> 4u) * 256u + t_loc * 16u + (r_idx & 15u)] = half(qkv);
        }
        op_16x16x128.run(tQ, tK2, acc_kk);
        for (uint16_t i = 0u; i < acc_kk.get_capacity(); ++i) {
            if (!acc_kk.is_valid_element(i)) continue;
            const auto idx = acc_kk.get_multidimensional_index(i);
            const uint rc = uint(idx[0]), t_loc = uint(idx[1]), r_idx = 32u + rc;
            const float qkv = (t_loc < tt && r_idx < HS * (t_loc + 1u))
                ? (sDec[t_loc * 16u + (r_idx / HS)] * acc_kk[i]) : 0.0f;
            qk_dst[2u * 256u + t_loc * 16u + rc] = half(qkv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3a: Exact FP32 1 -> 4 -> 8 -> 16 Schur-Euler on sgs 0..2 + B*Gam*K on sg 3
    if (sg < 3u) {
        threadgroup float *D = sDiag + sg * 256u;
        threadgroup float *T_sg = sTmpF + sg * 64u;
        if (lane < 4u) {
            const uint o = lane * 4u;
            const float l10 = D[(o + 1u) * 16u + (o + 0u)];
            const float l20 = D[(o + 2u) * 16u + (o + 0u)];
            const float l21 = D[(o + 2u) * 16u + (o + 1u)];
            const float l30 = D[(o + 3u) * 16u + (o + 0u)];
            const float l31 = D[(o + 3u) * 16u + (o + 1u)];
            const float l32 = D[(o + 3u) * 16u + (o + 2u)];
            const float q20 = l21 * l10;
            const float q30 = fma(l31, l10, l32 * l20);
            const float q31 = l32 * l21;
            D[(o + 0u) * 16u + (o + 0u)] = 1.0f;
            D[(o + 1u) * 16u + (o + 0u)] = -l10;
            D[(o + 1u) * 16u + (o + 1u)] = 1.0f;
            D[(o + 2u) * 16u + (o + 0u)] = -l20 + q20;
            D[(o + 2u) * 16u + (o + 1u)] = -l21;
            D[(o + 2u) * 16u + (o + 2u)] = 1.0f;
            D[(o + 3u) * 16u + (o + 0u)] = fma(-l32, q20, -l30 + q30);
            D[(o + 3u) * 16u + (o + 1u)] = -l31 + q31;
            D[(o + 3u) * 16u + (o + 2u)] = -l32;
            D[(o + 3u) * 16u + (o + 3u)] = 1.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint blk4 = lane >> 4u, cell = lane & 15u, r4 = cell >> 2u, c4 = cell & 3u;
            const uint o0 = blk4 * 8u, o1 = o0 + 4u;
            float s = 0.0f;
            for (uint kk = 0u; kk < 4u; ++kk) s = fma(D[(o1 + r4) * 16u + (o0 + kk)], D[(o0 + kk) * 16u + (o0 + c4)], s);
            T_sg[lane] = s;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float av = 0.0f;
            for (uint kk = 0u; kk < 4u; ++kk) av = fma(D[(o1 + r4) * 16u + (o1 + kk)], T_sg[blk4 * 16u + kk * 4u + c4], av);
            D[(o1 + r4) * 16u + (o0 + c4)] = -av;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint cell = hi * 32u + lane, r8 = cell >> 3u, c8 = cell & 7u;
            float s = 0.0f;
            for (uint kk = 0u; kk < 8u; ++kk) s = fma(D[(8u + r8) * 16u + kk], D[kk * 16u + c8], s);
            T_sg[cell] = s;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint cell = hi * 32u + lane, r8 = cell >> 3u, c8 = cell & 7u;
            float av = 0.0f;
            for (uint kk = 0u; kk < 8u; ++kk) av = fma(D[(8u + r8) * 16u + (8u + kk)], T_sg[kk * 8u + c8], av);
            D[(8u + r8) * 16u + c8] = -av;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint diag_slot = (sg == 0u) ? 0u : ((sg == 1u) ? 2u : 5u);
        threadgroup half *dst_blk = sBlk + diag_slot * 256u;
        for (uint kk = 0u; kk < 8u; ++kk) dst_blk[kk * 32u + lane] = half(D[kk * 32u + lane]);
    } else {
        for (uint p_idx = 0u; p_idx < MB; ++p_idx) {
            const float bg = (p_idx < m_eff) ? (sBeta[p_idx] * sGam[p_idx / HS]) : 0.0f;
            threadgroup half4 *krow4 = reinterpret_cast<threadgroup half4 *>(sKQ + p_idx * DK);
            krow4[lane] = half4(float4(krow4[lane]) * bg);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3b: Parallel 3-step Metal 4 matmul2d Schur-Euler Merge (16 -> 48)
    auto acc_m = op_16x16x16.template get_destination_cooperative_tensor<TGMat, TGMat, float>();
    if (sg < 3u) {
        const uint ls = (sg == 0u) ? 1u : ((sg == 1u) ? 3u : 4u);
        const uint rs = (sg == 2u) ? 2u : 0u;
        auto tL = TGMat(sBlk + ls * 256u, dextents<int32_t, 2>(16, 16));
        auto tR = TGMat(sBlk + rs * 256u, dextents<int32_t, 2>(16, 16));
        op_16x16x16.run(tL, tR, acc_m);
        threadgroup half *dstT = sT + sg * 256u;
        for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
            if (!acc_m.is_valid_element(i)) continue;
            const auto idx = acc_m.get_multidimensional_index(i);
            dstT[uint(idx[1]) * 16u + uint(idx[0])] = half(acc_m[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3u) {
        const uint ls = (sg == 0u) ? 2u : 5u;
        auto tL = TGMat(sBlk + ls * 256u, dextents<int32_t, 2>(16, 16));
        auto tR = TGMat(sT + sg * 256u, dextents<int32_t, 2>(16, 16));
        op_16x16x16.run(tL, tR, acc_m);
        if (sg == 1u) {
            for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
                if (!acc_m.is_valid_element(i)) continue;
                const auto idx = acc_m.get_multidimensional_index(i);
                sTmpF[uint(idx[1]) * 16u + uint(idx[0])] = -acc_m[i];
            }
        } else {
            threadgroup half *dstA = sBlk + ((sg == 0u) ? 1u : 4u) * 256u;
            for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
                if (!acc_m.is_valid_element(i)) continue;
                const auto idx = acc_m.get_multidimensional_index(i);
                dstA[uint(idx[1]) * 16u + uint(idx[0])] = half(-acc_m[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        auto tL = TGMat(sBlk + 4u * 256u, dextents<int32_t, 2>(16, 16));
        auto tR = TGMat(sT + 0u * 256u, dextents<int32_t, 2>(16, 16));
        op_16x16x16.run(tL, tR, acc_m);
        threadgroup half *dstA20 = sBlk + 3u * 256u;
        for (uint16_t i = 0u; i < acc_m.get_capacity(); ++i) {
            if (!acc_m.is_valid_element(i)) continue;
            const auto idx = acc_m.get_multidimensional_index(i);
            const uint pos = uint(idx[1]) * 16u + uint(idx[0]);
            dstA20[pos] = half(sTmpF[pos] - acc_m[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: Wk[48, 128] = A_inv @ (B*Gam*K) -> ws.wkq[cid, 0..47]
    {
        device half *wk_dst = ws.wkq + cid * 8192ul;
        auto tBK0 = TGMat(sKQ + 0u * (16u * DK), dextents<int32_t, 2>(128, 16));
        auto tBK1 = TGMat(sKQ + 1u * (16u * DK), dextents<int32_t, 2>(128, 16));
        auto tBK2 = TGMat(sKQ + 2u * (16u * DK), dextents<int32_t, 2>(128, 16));
        auto tA00 = TGMat(sBlk + 0u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA10 = TGMat(sBlk + 1u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA11 = TGMat(sBlk + 2u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA20 = TGMat(sBlk + 3u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA21 = TGMat(sBlk + 4u * 256u, dextents<int32_t, 2>(16, 16));
        auto tA22 = TGMat(sBlk + 5u * 256u, dextents<int32_t, 2>(16, 16));
        auto acc_wk = op_wk_mac.template get_destination_cooperative_tensor<TGMat, TGMat, float>();

        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) if (acc_wk.is_valid_element(i)) acc_wk[i] = 0.0f;
        op_wk_mac.run(tA00, tBK0, acc_wk);
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (!acc_wk.is_valid_element(i)) continue;
            const auto idx = acc_wk.get_multidimensional_index(i);
            const uint p_idx = uint(idx[1]);
            wk_dst[ulong(p_idx) * DK + ulong(uint(idx[0]))] = (p_idx < m_eff) ? half(acc_wk[i]) : half(0.0f);
        }

        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) if (acc_wk.is_valid_element(i)) acc_wk[i] = 0.0f;
        op_wk_mac.run(tA10, tBK0, acc_wk);
        op_wk_mac.run(tA11, tBK1, acc_wk);
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (!acc_wk.is_valid_element(i)) continue;
            const auto idx = acc_wk.get_multidimensional_index(i);
            const uint p_idx = 16u + uint(idx[1]);
            wk_dst[ulong(p_idx) * DK + ulong(uint(idx[0]))] = (p_idx < m_eff) ? half(acc_wk[i]) : half(0.0f);
        }

        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) if (acc_wk.is_valid_element(i)) acc_wk[i] = 0.0f;
        op_wk_mac.run(tA20, tBK0, acc_wk);
        op_wk_mac.run(tA21, tBK1, acc_wk);
        op_wk_mac.run(tA22, tBK2, acc_wk);
        for (uint16_t i = 0u; i < acc_wk.get_capacity(); ++i) {
            if (!acc_wk.is_valid_element(i)) continue;
            const auto idx = acc_wk.get_multidimensional_index(i);
            const uint p_idx = 32u + uint(idx[1]);
            wk_dst[ulong(p_idx) * DK + ulong(uint(idx[0]))] = (p_idx < m_eff) ? half(acc_wk[i]) : half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5: U[48, dv] = A_inv @ (B*V) with exponent-safe dynamic FP16 scale sc_U
    threadgroup half *sBV = sKQ;
    auto acc_u = op_u_mac.template get_destination_cooperative_tensor<TGMat, TGMat, float>();
    for (uint vt = 0u; vt < n_vt; ++vt) {
        const uint v0 = vt * DB;
        float bv_loc[12];
        float local_mx_v = 0.0f;
        for (uint kk = 0u; kk < 12u; ++kk) {
            const uint idx = kk * 128u + lid;
            const uint p_idx = idx >> 5u, d_loc = idx & 31u;
            const float val = (p_idx < m_eff)
                ? (sBeta[p_idx] * float(v[(ulong(t0 * HS + p_idx) * H + h) * dv + v0 + d_loc]))
                : 0.0f;
            bv_loc[kk] = val;
            local_mx_v = max(local_mx_v, fabs(val));
        }
        const float sg_mx_v = simd_max(local_mx_v);
        if (lane == 0u) sRed[sg] = sg_mx_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tg_mx_v = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));
        const float sc_U = (tg_mx_v == 0.0f) ? 0.0f
            : ((tg_mx_v > 256.0f || (tg_mx_v > 1e-12f && tg_mx_v < 1e-2f)) ? (tg_mx_v * 0.0625f) : 1.0f);
        const float inv_sc_U = (sc_U > 0.0f && sc_U != 1.0f) ? (1.0f / sc_U) : 1.0f;
        if (lid == 0u) ws.meta[cid * 16ul + 1ul + ulong(vt)] = sc_U;

        for (uint kk = 0u; kk < 12u; ++kk) sBV[kk * 128u + lid] = half(bv_loc[kk] * inv_sc_U);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg >= 1u) {
            for (uint16_t i = 0u; i < acc_u.get_capacity(); ++i) if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
            auto tV0 = TGMat(sBV + 0u * 512u, dextents<int32_t, 2>(32, 16));
            auto tV1 = TGMat(sBV + 1u * 512u, dextents<int32_t, 2>(32, 16));
            auto tV2 = TGMat(sBV + 2u * 512u, dextents<int32_t, 2>(32, 16));
            if (sg == 1u) {
                auto tA = TGMat(sBlk + 0u * 256u, dextents<int32_t, 2>(16, 16));
                op_u_mac.run(tA, tV0, acc_u);
            } else if (sg == 2u) {
                auto tA0 = TGMat(sBlk + 1u * 256u, dextents<int32_t, 2>(16, 16));
                auto tA1 = TGMat(sBlk + 2u * 256u, dextents<int32_t, 2>(16, 16));
                op_u_mac.run(tA0, tV0, acc_u);
                op_u_mac.run(tA1, tV1, acc_u);
            } else {
                auto tA0 = TGMat(sBlk + 3u * 256u, dextents<int32_t, 2>(16, 16));
                auto tA1 = TGMat(sBlk + 4u * 256u, dextents<int32_t, 2>(16, 16));
                auto tA2 = TGMat(sBlk + 5u * 256u, dextents<int32_t, 2>(16, 16));
                op_u_mac.run(tA0, tV0, acc_u);
                op_u_mac.run(tA1, tV1, acc_u);
                op_u_mac.run(tA2, tV2, acc_u);
            }
            const uint b_blk = sg - 1u;
            device half *u_dst = ws.uw + (cid * ulong(n_vt) + ulong(vt)) * 1536ul + ulong(b_blk) * 512ul;
            for (uint16_t i = 0u; i < acc_u.get_capacity(); ++i) {
                if (!acc_u.is_valid_element(i)) continue;
                const auto idx = acc_u.get_multidimensional_index(i);
                const uint m_loc = uint(idx[1]), d_loc = uint(idx[0]);
                u_dst[m_loc * DB + d_loc] = ((b_blk * 16u + m_loc) < m_eff)
                    ? half(clamp(acc_u[i], -65504.0f, 65504.0f)) : half(0.0f);
            }
        }
        if (vt + 1u < n_vt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gdp_m4_wy48_scan(
    device uchar *ws_raw [[buffer(0)]],
    const device float *h0 [[buffer(1)]],
    device float *hf [[buffer(2)]],
    constant GdpParams &p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    constexpr uint TB = 16u, DB = 32u, DK = 128u, HS = 3u;
    const uint T = p.T, H = p.H, dv = p.dv, nChunks = p.nChunks;
    const uint h = tgp.x, vt = tgp.y, v0 = vt * DB;
    if (T == 0u || h >= H || p.dk != DK || (dv & (DB - 1u)) != 0u || dv > 128u || v0 >= dv || nChunks == 0u) return;

    const uint n_vt = dv >> 5u, sg = lid >> 5u, lane = lid & 31u;
    const ulong N_tot = ulong(H) * ulong(nChunks);
    M4WyWsPtrs ws = m4_wy_ws_layout(ws_raw, N_tot, ulong(n_vt));

    alignas(16) threadgroup half sS[32u * 128u];
    alignas(16) threadgroup half sWT[3u * 32u * 16u];
    alignas(16) threadgroup float sRed[16u];

    using TGMat = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using DevMat = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

    constexpr auto desc_wkq = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_state = matmul2d_descriptor(
        32, 128, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<desc_wkq, execution_simdgroup> op_wkq;
    matmul2d<desc_state, execution_simdgroups<4>> op_state;

    auto acc_S = op_state.template get_destination_cooperative_tensor<TGMat, DevMat, float>();
    const ulong st_base = (ulong(h) * ulong(dv) + ulong(v0)) * ulong(DK);

    float local_mx_s = 0.0f;
    for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
        if (!acc_S.is_valid_element(i)) continue;
        const auto idx = acc_S.get_multidimensional_index(i);
        const float sv = h0[st_base + ulong(uint(idx[1])) * ulong(DK) + ulong(uint(idx[0]))];
        acc_S[i] = sv;
        local_mx_s = max(local_mx_s, fabs(sv));
    }
    const float init_sg_mx = simd_max(local_mx_s);
    if (lane == 0u) sRed[sg] = init_sg_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tS_tg = TGMat(sS, dextents<int32_t, 2>(128, 32));
    auto acc_wkq = op_wkq.template get_destination_cooperative_tensor<DevMat, TGMat, float>();

    for (uint c = 0u; c < nChunks; ++c) {
        const uint t0 = c * TB;
        if (t0 >= T) break;
        const uint tt = min(TB, T - t0), m_eff = tt * HS;
        const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);

        const float tg_mx_s = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));
        const float sc_S = (tg_mx_s == 0.0f) ? 0.0f
            : ((tg_mx_s > 256.0f || (tg_mx_s > 1e-12f && tg_mx_s < 1e-2f)) ? (tg_mx_s * 0.0625f) : 1.0f);
        const float inv_sc_S = (sc_S > 0.0f && sc_S != 1.0f) ? (1.0f / sc_S) : 1.0f;
        for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
            if (!acc_S.is_valid_element(i)) continue;
            const auto idx = acc_S.get_multidimensional_index(i);
            sS[uint(idx[1]) * DK + uint(idx[0])] = half(acc_S[i] * inv_sc_S);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tWkQ_sg = DevMat(ws.wkq + cid * 8192ul + ulong(sg) * 2048ul, dextents<int32_t, 2>(128, 16));
        op_wkq.run(tWkQ_sg, tS_tg, acc_wkq);

        const float gend = ws.meta[cid * 16ul];
        const float sc_U = ws.meta[cid * 16ul + 1ul + ulong(vt)];
        const float sc_W_raw = max(sc_U, sc_S);
        const float sc_W = (sc_W_raw > 0.0f) ? sc_W_raw : 1.0f;
        const float inv_sc_W = (sc_W != 1.0f) ? (1.0f / sc_W) : 1.0f;
        if (lid == 0u) ws.meta[cid * 16ul + 8ul + ulong(vt)] = sc_W;

        if (sg < 3u) {
            device half *uw_blk = ws.uw + (cid * ulong(n_vt) + ulong(vt)) * 1536ul + ulong(sg) * 512ul;
            threadgroup half *wt_blk = sWT + sg * 512u;
            const uint p_base = sg * 16u;
            for (uint16_t i = 0u; i < acc_wkq.get_capacity(); ++i) {
                if (!acc_wkq.is_valid_element(i)) continue;
                const auto idx = acc_wkq.get_multidimensional_index(i);
                const uint d_loc = uint(idx[0]), m_loc = uint(idx[1]);
                half w_h = half(0.0f);
                if (p_base + m_loc < m_eff) {
                    const float u_val = float(uw_blk[m_loc * DB + d_loc]) * sc_U;
                    const float w_val = fma(-sc_S, acc_wkq[i], u_val);
                    w_h = half(clamp(w_val * inv_sc_W, -65504.0f, 65504.0f));
                }
                uw_blk[m_loc * DB + d_loc] = w_h;
                wt_blk[d_loc * 16u + m_loc] = w_h;
            }
        } else {
            device float *qs_dst = ws.qs + (cid * ulong(n_vt) + ulong(vt)) * 512ul;
            for (uint16_t i = 0u; i < acc_wkq.get_capacity(); ++i) {
                if (!acc_wkq.is_valid_element(i)) continue;
                const auto idx = acc_wkq.get_multidimensional_index(i);
                const uint d_loc = uint(idx[0]), t_loc = uint(idx[1]);
                qs_dst[t_loc * DB + d_loc] = (t_loc < tt) ? (acc_wkq[i] * sc_S) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float s_fac = gend * inv_sc_W;
        for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
            if (acc_S.is_valid_element(i)) acc_S[i] *= s_fac;
        }
        device half *kend_c = ws.kend + cid * 6144ul;
        for (uint b_blk = 0u; b_blk < 3u; ++b_blk) {
            auto tWT = TGMat(sWT + b_blk * 512u, dextents<int32_t, 2>(16, 32));
            auto tKE = DevMat(kend_c + ulong(b_blk) * 2048ul, dextents<int32_t, 2>(128, 16));
            op_state.run(tWT, tKE, acc_S);
        }

        float nxt_mx = 0.0f;
        for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
            if (!acc_S.is_valid_element(i)) continue;
            const float sv = (sc_W != 1.0f) ? (acc_S[i] * sc_W) : acc_S[i];
            acc_S[i] = sv;
            nxt_mx = max(nxt_mx, fabs(sv));
        }
        const float nxt_sg_mx = simd_max(nxt_mx);
        if (lane == 0u) sRed[sg] = nxt_sg_mx;
        if (c + 1u < nChunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0u; i < acc_S.get_capacity(); ++i) {
        if (!acc_S.is_valid_element(i)) continue;
        const auto idx = acc_S.get_multidimensional_index(i);
        hf[st_base + ulong(uint(idx[1])) * ulong(DK) + ulong(uint(idx[0]))] = acc_S[i];
    }
}

kernel void gdp_m4_wy48_out(
    device uchar *ws_raw [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant GdpParams &p [[buffer(2)]],
    uint3 tgp [[threadgroup_position_in_grid]])
{
    constexpr uint TB = 16u, DB = 32u, DK = 128u;
    const uint T = p.T, H = p.H, dv = p.dv, nChunks = p.nChunks;
    const uint h = tgp.x, c = tgp.y, vt = tgp.z, v0 = vt * DB;
    if (T == 0u || h >= H || c >= nChunks || p.dk != DK || (dv & (DB - 1u)) != 0u || dv > 128u || v0 >= dv) return;

    const uint t0 = c * TB;
    if (t0 >= T) return;
    const uint tt = min(TB, T - t0);
    const uint n_vt = dv >> 5u;
    const ulong N_tot = ulong(H) * ulong(nChunks);
    const ulong cid = ulong(h) * ulong(nChunks) + ulong(c);
    M4WyWsPtrs ws = m4_wy_ws_layout(ws_raw, N_tot, ulong(n_vt));

    using DevMat = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    constexpr auto desc_y = matmul2d_descriptor(
        16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_y, execution_simdgroup> op_y;
    auto acc_Y = op_y.template get_destination_cooperative_tensor<DevMat, DevMat, float>();
    for (uint16_t i = 0u; i < acc_Y.get_capacity(); ++i) if (acc_Y.is_valid_element(i)) acc_Y[i] = 0.0f;

    device half *qk_c = ws.qk + cid * 768ul;
    device half *w_c = ws.uw + (cid * ulong(n_vt) + ulong(vt)) * 1536ul;
    for (uint b_blk = 0u; b_blk < 3u; ++b_blk) {
        auto tQK = DevMat(qk_c + ulong(b_blk) * 256ul, dextents<int32_t, 2>(16, 16));
        auto tW  = DevMat(w_c + ulong(b_blk) * 512ul, dextents<int32_t, 2>(32, 16));
        op_y.run(tQK, tW, acc_Y);
    }

    const float sc_W = ws.meta[cid * 16ul + 8ul + ulong(vt)];
    const device float *qs_c = ws.qs + (cid * ulong(n_vt) + ulong(vt)) * 512ul;
    for (uint16_t i = 0u; i < acc_Y.get_capacity(); ++i) {
        if (!acc_Y.is_valid_element(i)) continue;
        const auto idx = acc_Y.get_multidimensional_index(i);
        const uint d_loc = uint(idx[0]), t_loc = uint(idx[1]);
        if (t_loc < tt) {
            const float yv = fma(sc_W, acc_Y[i], qs_c[t_loc * DB + d_loc]);
            out[(ulong(t0 + t_loc) * ulong(H) + ulong(h)) * ulong(dv) + ulong(v0 + d_loc)] = bfloat(yv);
        }
    }
}
