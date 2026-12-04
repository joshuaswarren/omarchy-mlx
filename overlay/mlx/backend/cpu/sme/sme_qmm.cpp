// Copyright © 2026 Omarchy
//
// SME2 quantized-matmul kernels for ARM SoCs that implement SME without SVE
// (Apple M6: sme2 + sme2p1 + smef8f16/f32 + smelutv2, no sve flag).
//
// THIS FILE MUST COMPILE WITH -march=armv9-a+nosve+sme+sme2+sme-lutv2 on aarch64
// (wired via set_source_files_properties in mlx/backend/cpu/CMakeLists.txt).
// On SME-without-SVE silicon every SVE-encoded instruction is legal only in
// streaming mode: all vector code lives in __arm_streaming functions and the
// entry points are noinline so the smstart/smstop boundary cannot collapse
// into a non-streaming caller.
//
// Hooked from _qmm_dispatch_transpose (quantized.cpp), bf16 + transposed_w +
// bits==4 + group_size % 64 == 0:
//   * M <= 16 (decode / GEMV): each packed weight element is dequanted
//     exactly once per call; activation rows stay L1-resident across n.
//   * M > 16: ZA-tile outer products (BF16 2-way MOPA) sharing one dequanted
//     weight panel across every 16-row activation tile -- _qmm_t_simd
//     re-unpacks every weight for every activation row.
//
// Runtime gate: qmm_sme_available() checks HWCAP2_SME|SME2; M1/M2/x86 return
// false and keep the existing NEON/cblas paths untouched.

#include "mlx/backend/cpu/sme/sme_qmm.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_SME)

#include <arm_neon.h>
#include <arm_sme.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>

#ifndef HWCAP2_SME
#define HWCAP2_SME (1UL << 23)
#endif
#ifndef HWCAP2_SME2
#define HWCAP2_SME2 (1UL << 37)
#endif
#ifndef HWCAP2_SME_LUTV2
#define HWCAP2_SME_LUTV2 (1UL << 54)
#endif

namespace mlx::core::cpu::sme {

namespace {

constexpr int kSvlS = 16; // SVL_s on Apple M6 (512-bit stream)

unsigned long hwcap2() {
  static const unsigned long v = getauxval(AT_HWCAP2);
  return v;
}

// Streaming vector length in bytes. Called from non-streaming code through a
// noinline boundary (an inlined cntb in a normal-mode caller SIGILLs on
// SME-without-SVE silicon).
__attribute__((noinline)) int svl_bytes() __arm_streaming {
  return (int)svcntb();
}

// ---------------------------------------------------------------------------
// dequant 32 packed bytes (64 nibbles) -> 64 bf16: out = nibble * scale + bias
// Byte j of a row holds elements 2j (low nibble) and 2j+1 (high nibble).
// Caller guarantees out has >=64 elems and group_size % 64 == 0.
// ---------------------------------------------------------------------------

__attribute__((noinline)) void dequant64_bf16(
    bfloat16_t* out, const uint8_t* packed, float scale, float bias)
    __arm_streaming {
  // SVL is 512-bit on M6: 32 packed bytes -> 64 nibbles -> 64 bf16.
  // svcvt_bf16_f32 writes each result into the low half of a 32-bit
  // container (even bf16 lanes), so a uzp1 compacts to 16 lanes per block.
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg16h = svwhilelt_b16_u64(0, 16);
  svbool_t pg32 = svptrue_b32();
  svuint8_t bytes = svld1_u8(pg8h, packed);
  svuint8_t nib_lo = svand_n_u8_x(svptrue_b8(), bytes, 0x0f);
  svuint8_t nib_hi = svlsr_n_u8_x(svptrue_b8(), bytes, 4);
  svuint8_t nibs = svzip1_u8(nib_lo, nib_hi); // e0..e63 in element order
  svuint16_t w16lo = svunpklo_u16(nibs);      // e0..31
  svuint16_t w16hi = svunpkhi_u16(nibs);      // e32..63
  svfloat32_t biasv = svdup_n_f32(bias);
  svfloat32_t f;
  f = svmla_n_f32_x(
      pg32, biasv, svcvt_f32_u32_x(pg32, svunpklo_u32(w16lo)), scale);
  svst1_bf16(
      pg16h, out + 0,
      svuzp1_bf16(svcvt_bf16_f32_x(pg32, f), svcvt_bf16_f32_x(pg32, f)));
  f = svmla_n_f32_x(
      pg32, biasv, svcvt_f32_u32_x(pg32, svunpkhi_u32(w16lo)), scale);
  svst1_bf16(
      pg16h, out + 16,
      svuzp1_bf16(svcvt_bf16_f32_x(pg32, f), svcvt_bf16_f32_x(pg32, f)));
  f = svmla_n_f32_x(
      pg32, biasv, svcvt_f32_u32_x(pg32, svunpklo_u32(w16hi)), scale);
  svst1_bf16(
      pg16h, out + 32,
      svuzp1_bf16(svcvt_bf16_f32_x(pg32, f), svcvt_bf16_f32_x(pg32, f)));
  f = svmla_n_f32_x(
      pg32, biasv, svcvt_f32_u32_x(pg32, svunpkhi_u32(w16hi)), scale);
  svst1_bf16(
      pg16h, out + 48,
      svuzp1_bf16(svcvt_bf16_f32_x(pg32, f), svcvt_bf16_f32_x(pg32, f)));
}

// ---------------------------------------------------------------------------
// GEMV path, bf16 in/out: result[m,n] = sum_k x[m,k] * w[n,k], M <= 16.
// Requires K % 64 == 0 and group_size % 64 == 0.
// When LUTV2 is present, the group's 16-entry lookup table lives in ZT0:
// nibbles index bf16 lanes 0-15 directly and each index byte emits
// {lane[lo], lane[hi]}, so a single svcvt_bf16_f32 of the v*s+b ramp
// writes the table and one svluti4_lane_zt_bf16_x4 call turns 64 packed
// bytes into 128 in-order bf16 elements (x2 covers a 32-byte tail).
// ---------------------------------------------------------------------------

__arm_new("zt0")
__attribute__((noinline)) void gemv_bf16(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const bfloat16_t* scales, const bfloat16_t* biases,
    int M, int N, int K, int group_size, bfloat16_t* wd, bool lutv2)
    __arm_streaming {
  const int groups = K / group_size;
  const int chunks = group_size / 64;
  const int packed = group_size / 2;
  svbool_t pg8f = svptrue_b8();
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  for (int n = 0; n < N; n++) {
    const uint8_t* wrow = (const uint8_t*)w + (size_t)n * (K / 2);
    const bfloat16_t* srow = scales + (size_t)n * groups;
    const bfloat16_t* brow = biases + (size_t)n * groups;
    for (int g = 0; g < groups; g++) {
      const float s = (float)srow[g], b = (float)brow[g];
      if (lutv2) {
        svfloat32_t vf = svcvt_f32_u32_x(
            pg32, svunpklo_u32(svindex_u16(0, 1)));
        vf = svmla_n_f32_x(pg32, svdup_n_f32(b), vf, s);
        svwrite_zt_bf16(0, svcvt_bf16_f32_x(pg32, vf));
        const uint8_t* gp = wrow + g * packed;
        int c = 0;
        for (; c + 64 <= packed; c += 64) {
          svuint8_t idx = svld1_u8(pg8f, gp + c);
          svbfloat16x4_t r4 = svluti4_lane_zt_bf16_x4(0, idx, 0);
          bfloat16_t* dst = wd + g * group_size + c * 2;
          svst1_bf16(pg16, dst, svget4_bf16(r4, 0));
          svst1_bf16(pg16, dst + 32, svget4_bf16(r4, 1));
          svst1_bf16(pg16, dst + 64, svget4_bf16(r4, 2));
          svst1_bf16(pg16, dst + 96, svget4_bf16(r4, 3));
        }
        if (c < packed) {
          svuint8_t idx = svld1_u8(pg8h, gp + c);
          svbfloat16x2_t r2 = svluti4_lane_zt_bf16_x2(0, idx, 0);
          bfloat16_t* dst = wd + g * group_size + c * 2;
          svst1_bf16(pg16, dst, svget2_bf16(r2, 0));
          svst1_bf16(pg16, dst + 32, svget2_bf16(r2, 1));
        }
      } else {
        for (int c = 0; c < chunks; c++) {
          dequant64_bf16(
              wd + g * group_size + c * 64,
              wrow + g * (group_size / 2) + c * 32, s, b);
        }
      }
    }
    for (int m = 0; m < M; m++) {
      const bfloat16_t* xr = x + (size_t)m * K;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = 0; k < K; k += svcnth()) {
        svbfloat16_t wd_v = svld1_bf16(pg16, wd + k);
        svbfloat16_t x_v = svld1_bf16(pg16, xr + k);
        acc = svbfdot_f32(acc, wd_v, x_v);
      }
      result[(size_t)m * N + n] = (bfloat16_t)svaddv_f32(pg32, acc);
    }
  }
}

// M == 1 fused path: 4 weight rows per block; LUTI4 dequant feeds svbfdot
// directly in registers, no scratch round-trip. Per (group, chunk): 2 x
// loads shared across all 4 rows; one ZT0 table write per (row, group).
__arm_new("zt0")
__attribute__((noinline)) void gemv1_bf16_lut(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const bfloat16_t* scales, const bfloat16_t* biases,
    int N, int K, int group_size) __arm_streaming {
  const int groups = K / group_size;
  const int packed = group_size / 2;
  svbool_t pg8f = svptrue_b8();
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  svfloat32_t bias0 = svdup_f32(0.0f);
  svuint16_t vidx = svindex_u16(0, 1);
  int nb = 0;
  for (; nb + 4 <= N; nb += 4) {
    svfloat32_t a0 = bias0, a1 = bias0, a2 = bias0, a3 = bias0;
    svfloat32_t b0 = bias0, b1 = bias0, b2 = bias0, b3 = bias0;
    // ZT0 bf16 tables can only live at base 0: one group's table at a time,
    // so the order is g -> row -> chunk (a row's table must cover all its
    // chunks for that group). Four accumulators keep bfdot chains parallel.
    const size_t rowk = K / 2;
    for (int g = 0; g < groups; g++) {
      for (int r = 0; r < 4; r++) {
        float s = (float)scales[(size_t)(nb + r) * groups + g];
        float b = (float)biases[(size_t)(nb + r) * groups + g];
        svfloat32_t vf = svmla_n_f32_x(
            pg32, svdup_n_f32(b),
            svcvt_f32_u32_x(pg32, svunpklo_u32(vidx)), s);
        svwrite_zt_bf16(0, svcvt_bf16_f32_x(pg32, vf));
        const uint8_t* rp =
            (const uint8_t*)w + (size_t)(nb + r) * rowk + g * packed;
        int c = 0;
        for (; c + 64 <= packed; c += 64) {
          const bfloat16_t* xp = x + g * group_size + c * 2;
          svuint8_t idx = svld1_u8(pg8f, rp + c);
          svbfloat16x4_t r4 = svluti4_lane_zt_bf16_x4(0, idx, 0);
          svbfloat16_t d0 = svld1_bf16(pg16, xp);
          svbfloat16_t d1 = svld1_bf16(pg16, xp + 32);
          svbfloat16_t d2 = svld1_bf16(pg16, xp + 64);
          svbfloat16_t d3 = svld1_bf16(pg16, xp + 96);
          switch (r) {
            case 0:
              a0 = svbfdot_f32(a0, svget4_bf16(r4, 0), d0);
              b0 = svbfdot_f32(b0, svget4_bf16(r4, 1), d1);
              a0 = svbfdot_f32(a0, svget4_bf16(r4, 2), d2);
              b0 = svbfdot_f32(b0, svget4_bf16(r4, 3), d3);
              break;
            case 1:
              a1 = svbfdot_f32(a1, svget4_bf16(r4, 0), d0);
              b1 = svbfdot_f32(b1, svget4_bf16(r4, 1), d1);
              a1 = svbfdot_f32(a1, svget4_bf16(r4, 2), d2);
              b1 = svbfdot_f32(b1, svget4_bf16(r4, 3), d3);
              break;
            case 2:
              a2 = svbfdot_f32(a2, svget4_bf16(r4, 0), d0);
              b2 = svbfdot_f32(b2, svget4_bf16(r4, 1), d1);
              a2 = svbfdot_f32(a2, svget4_bf16(r4, 2), d2);
              b2 = svbfdot_f32(b2, svget4_bf16(r4, 3), d3);
              break;
            default:
              a3 = svbfdot_f32(a3, svget4_bf16(r4, 0), d0);
              b3 = svbfdot_f32(b3, svget4_bf16(r4, 1), d1);
              a3 = svbfdot_f32(a3, svget4_bf16(r4, 2), d2);
              b3 = svbfdot_f32(b3, svget4_bf16(r4, 3), d3);
              break;
          }
        }
        if (c < packed) {
          const bfloat16_t* xp = x + g * group_size + c * 2;
          svuint8_t idx = svld1_u8(pg8h, rp + c);
          svbfloat16x2_t r2 = svluti4_lane_zt_bf16_x2(0, idx, 0);
          svbfloat16_t d0 = svld1_bf16(pg16, xp);
          svbfloat16_t d1 = svld1_bf16(pg16, xp + 32);
          switch (r) {
            case 0:
              a0 = svbfdot_f32(a0, svget2_bf16(r2, 0), d0);
              b0 = svbfdot_f32(b0, svget2_bf16(r2, 1), d1);
              break;
            case 1:
              a1 = svbfdot_f32(a1, svget2_bf16(r2, 0), d0);
              b1 = svbfdot_f32(b1, svget2_bf16(r2, 1), d1);
              break;
            case 2:
              a2 = svbfdot_f32(a2, svget2_bf16(r2, 0), d0);
              b2 = svbfdot_f32(b2, svget2_bf16(r2, 1), d1);
              break;
            default:
              a3 = svbfdot_f32(a3, svget2_bf16(r2, 0), d0);
              b3 = svbfdot_f32(b3, svget2_bf16(r2, 1), d1);
              break;
          }
        }
      }
    }
    result[nb + 0] = (bfloat16_t)svaddv_f32(pg32, svadd_f32_x(pg32, a0, b0));
    result[nb + 1] = (bfloat16_t)svaddv_f32(pg32, svadd_f32_x(pg32, a1, b1));
    result[nb + 2] = (bfloat16_t)svaddv_f32(pg32, svadd_f32_x(pg32, a2, b2));
    result[nb + 3] = (bfloat16_t)svaddv_f32(pg32, svadd_f32_x(pg32, a3, b3));
  }
  for (; nb < N; nb++) {
    svfloat32_t a0 = bias0;
    const uint8_t* wrow = (const uint8_t*)w + (size_t)nb * (K / 2);
    const bfloat16_t* srow = scales + (size_t)nb * groups;
    const bfloat16_t* brow = biases + (size_t)nb * groups;
    for (int g = 0; g < groups; g++) {
      float s = (float)srow[g], b = (float)brow[g];
      svfloat32_t vf = svmla_n_f32_x(
          pg32, svdup_n_f32(b), svcvt_f32_u32_x(pg32, svunpklo_u32(vidx)), s);
      svwrite_zt_bf16(0, svcvt_bf16_f32_x(pg32, vf));
      const uint8_t* rp = wrow + g * packed;
      int c = 0;
      for (; c + 64 <= packed; c += 64) {
        const bfloat16_t* xp = x + g * group_size + c * 2;
        svuint8_t idx = svld1_u8(pg8f, rp + c);
        svbfloat16x4_t r4 = svluti4_lane_zt_bf16_x4(0, idx, 0);
        a0 = svbfdot_f32(a0, svget4_bf16(r4, 0), svld1_bf16(pg16, xp));
        a0 = svbfdot_f32(a0, svget4_bf16(r4, 1),
                         svld1_bf16(pg16, xp + 32));
        a0 = svbfdot_f32(a0, svget4_bf16(r4, 2),
                         svld1_bf16(pg16, xp + 64));
        a0 = svbfdot_f32(a0, svget4_bf16(r4, 3),
                         svld1_bf16(pg16, xp + 96));
      }
      if (c < packed) {
        const bfloat16_t* xp = x + g * group_size + c * 2;
        svuint8_t idx = svld1_u8(pg8h, rp + c);
        svbfloat16x2_t r2 = svluti4_lane_zt_bf16_x2(0, idx, 0);
        a0 = svbfdot_f32(svbfdot_f32(a0, svget2_bf16(r2, 0),
                                     svld1_bf16(pg16, xp)),
                         svget2_bf16(r2, 1), svld1_bf16(pg16, xp + 32));
      }
    }
    result[nb] = (bfloat16_t)svaddv_f32(pg32, a0);
  }
}

// ---------------------------------------------------------------------------
// MOPA path (M > 16). BF16 2-way MOPA: each 32-bit container of both operand
// vectors packs two consecutive-k elements, so panels store k-pairs adjacent:
//   xt[t][r] = {x[m0+r][2t], x[m0+r][2t+1]}   (rows = activation tile)
//   wd[t][j] = {w[n0+j][2t], w[n0+j][2t+1]}  (cols = weight tile)
// Packing stays in non-streaming scalar code (no libc/vec work in streaming
// fns except the loads feeding svmopa).
// ---------------------------------------------------------------------------

__arm_new("za")
__attribute__((noinline)) void mopa_tile_bf16(
    float* ct, const bfloat16_t* xt, const bfloat16_t* wd, int K)
    __arm_streaming {
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  svzero_mask_za(0x1);
  for (int t = 0; t < K / 2; t++) {
    svbfloat16_t va = svld1_bf16(pg16, xt + (size_t)t * kSvlS * 2);
    svbfloat16_t vb = svld1_bf16(pg16, wd + (size_t)t * kSvlS * 2);
    svmopa_za32_bf16_m(0, pg16, pg16, va, vb);
  }
  for (int r = 0; r < kSvlS; r++) {
    svst1_f32(pg32, ct + (size_t)r * kSvlS,
              svread_hor_za32_f32_m(svundef_f32(), pg32, 0, (uint32_t)r));
  }
}

static void pack_wd_pair(
    bfloat16_t* dst, const uint8_t* w, const bfloat16_t* scales,
    const bfloat16_t* biases, int n_base, int cols, int N, int K,
    int group_size, bfloat16_t* col) {
  const int groups = K / group_size;
  for (int j = 0; j < kSvlS; j++) {
    if (j < cols) {
      const uint8_t* wrow = w + (size_t)(n_base + j) * (K / 2);
      const bfloat16_t* srow = scales + (size_t)(n_base + j) * groups;
      const bfloat16_t* brow = biases + (size_t)(n_base + j) * groups;
      int g = 0;
      for (int k = 0; k < K;) {
        float s = (float)srow[g], b = (float)brow[g];
        for (int t = 0; t < group_size; t++, k++) {
          uint8_t byte = wrow[k >> 1];
          uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0f);
          col[k] = (bfloat16_t)(s * nib + b);
        }
        g++;
      }
    } else {
      memset(col, 0, (size_t)K * sizeof(bfloat16_t));
    }
    for (int t = 0; t < K / 2; t++) {
      dst[(size_t)t * kSvlS * 2 + j * 2] = col[2 * t];
      dst[(size_t)t * kSvlS * 2 + j * 2 + 1] = col[2 * t + 1];
    }
  }
}

static void pack_xt_pair(
    bfloat16_t* dst, const bfloat16_t* x, int m_base, int M, int K) {
  for (int t = 0; t < K / 2; t++) {
    for (int r = 0; r < kSvlS; r++) {
      int m = m_base + r;
      dst[(size_t)t * kSvlS * 2 + r * 2] =
          (m < M) ? x[(size_t)m * K + 2 * t] : (bfloat16_t)0.0f;
      dst[(size_t)t * kSvlS * 2 + r * 2 + 1] =
          (m < M) ? x[(size_t)m * K + 2 * t + 1] : (bfloat16_t)0.0f;
    }
  }
}

static bool gemm_bf16(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const bfloat16_t* scales, const bfloat16_t* biases,
    int M, int N, int K, int group_size) {
  bfloat16_t* wd = (bfloat16_t*)malloc((size_t)K * kSvlS * 2);
  bfloat16_t* xt = (bfloat16_t*)malloc((size_t)K * kSvlS * 2);
  bfloat16_t* col = (bfloat16_t*)malloc((size_t)K * 2);
  float* ct = (float*)malloc((size_t)kSvlS * kSvlS * 4);
  if (!wd || !xt || !col || !ct) {
    free(wd);
    free(xt);
    free(col);
    free(ct);
    return false;
  }
  for (int n0 = 0; n0 < N; n0 += kSvlS) {
    int cols = (N - n0 < kSvlS) ? N - n0 : kSvlS;
    pack_wd_pair(
        wd, (const uint8_t*)w, scales, biases, n0, cols, N, K, group_size,
        col);
    for (int m0 = 0; m0 < M; m0 += kSvlS) {
      int rows = (M - m0 < kSvlS) ? M - m0 : kSvlS;
      pack_xt_pair(xt, x, m0, M, K);
      mopa_tile_bf16(ct, xt, wd, K);
      for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
          result[(size_t)(m0 + r) * N + n0 + c] =
              (bfloat16_t)ct[(size_t)r * kSvlS + c];
        }
      }
    }
  }
  free(wd);
  free(xt);
  free(col);
  free(ct);
  return true;
}

} // namespace

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

bool qmm_sme_available() {
  const unsigned long h = hwcap2();
  return (h & HWCAP2_SME) != 0 && (h & HWCAP2_SME2) != 0;
}

bool qmm_sme_lutv2_available() {
  return qmm_sme_available() && (hwcap2() & HWCAP2_SME_LUTV2) != 0;
}

bool qmm_t_sme_bf16(
    void* result, const void* x, const uint32_t* w, const void* scales,
    const void* biases, int M, int N, int K, int group_size) {
  // Every inner loop below is written for SVL = 512-bit (32 bf16 / 64 u8
  // lanes: lut windows, dequant64 blocks and MOPA tile sizing all assume it).
  // A shorter-SVL SME part must fall back rather than run them half-read.
  if (!qmm_sme_available() || svl_bytes() != 64 || M <= 0 || (K % 64) != 0 ||
      (group_size % 64) != 0) {
    return false;
  }
  bfloat16_t* r = (bfloat16_t*)result;
  const bfloat16_t* xv = (const bfloat16_t*)x;
  const bfloat16_t* s = (const bfloat16_t*)scales;
  const bfloat16_t* b = (const bfloat16_t*)biases;
  const bool lutv2 = qmm_sme_lutv2_available();
  if (M == 1 && lutv2) {
    gemv1_bf16_lut(r, xv, w, s, b, N, K, group_size);
    return true;
  }
  if (M <= kSvlS) {
    bfloat16_t* wd = (bfloat16_t*)malloc((size_t)K * 2);
    if (!wd) {
      return false;
    }
    gemv_bf16(r, xv, w, s, b, M, N, K, group_size, wd, lutv2);
    free(wd);
    return true;
  }
  return gemm_bf16(r, xv, w, s, b, M, N, K, group_size);
}

} // namespace mlx::core::cpu::sme

#else // __aarch64__ && __ARM_FEATURE_SME

// Non-SME hosts (x86, M1/M2-era aarch64, or compilers without +sme2): keep
// the symbols so quantized.cpp's unconditional call site links, and always
// decline so the existing simd/cblas paths run.
namespace mlx::core::cpu::sme {

bool qmm_sme_available() {
  return false;
}

bool qmm_sme_lutv2_available() {
  return false;
}

bool qmm_t_sme_bf16(
    void*, const void*, const uint32_t*, const void*, const void*, int, int,
    int, int) {
  return false;
}

} // namespace mlx::core::cpu::sme

#endif // __aarch64__ && __ARM_FEATURE_SME
