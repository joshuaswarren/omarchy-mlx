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
// svtbl dequant: out = nibble * scale + bias (same bf16 values the scalar
// reference and the LUTV2 tables produce), but the 16-entry table lives in a
// plain vector register (byte-split into lo/hi tables), so no ZT0 write and
// no arithmetic unpack chain. Runs on any SME2 part.
// Caller guarantees out has >=count elems, count % 64 == 0.
// ---------------------------------------------------------------------------

__attribute__((noinline)) void dequant_bf16_tbl(
    bfloat16_t* out, const uint8_t* packed, float scale, float bias, int count)
    __arm_streaming {
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg8 = svptrue_b8();
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  svfloat32_t vf = svcvt_f32_u32_x(
      pg32, svunpklo_u32(svindex_u16(0, 1)));
  vf = svmla_n_f32_x(pg32, svdup_n_f32(bias), vf, scale);
  svuint8_t tabb =
      svreinterpret_u8_bf16(svuzp1_bf16(svcvt_bf16_f32_x(pg32, vf),
                                      svcvt_bf16_f32_x(pg32, vf)));
  svuint8_t lo_tab = svuzp1_u8(tabb, tabb);
  svuint8_t hi_tab = svuzp2_u8(tabb, tabb);
  for (int i = 0; i < count; i += 64) {
    svuint8_t w8 = svld1_u8(pg8h, packed + i / 2);
    svuint8_t nlo = svand_n_u8_x(pg8, w8, 0x0f);
    svuint8_t nhi = svlsr_n_u8_x(pg8, w8, 4);
    svuint8_t nib = svzip1_u8(nlo, nhi); // e0..e63 indices in order
    svuint8_t lob = svtbl_u8(lo_tab, nib);
    svuint8_t hib = svtbl_u8(hi_tab, nib);
    svst1_bf16(
        pg16, out + i,
        svreinterpret_bf16_u8(svzip1_u8(lob, hib)));
    svst1_bf16(
        pg16, out + i + 32,
        svreinterpret_bf16_u8(svzip2_u8(lob, hib)));
  }
}

// ---------------------------------------------------------------------------
// GEMV path, bf16 in/out: result[m,n] = sum_k x[m,k] * w[n,k], M <= 16.
// Requires K % 64 == 0 and group_size % 64 == 0.
// When LUTV2 is present, the group's 16-entry lookup table lives in ZT0:
// entries sit in even bf16 lanes (32-bit slots), so a single
// svcvt_bf16_f32 of the v*s+b ramp writes the table directly and each
// svluti4_lane call turns 16 packed bytes into 32 in-order bf16 elements.
// ---------------------------------------------------------------------------

__arm_new("zt0")
__attribute__((noinline)) void gemv_bf16(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const bfloat16_t* scales, const bfloat16_t* biases,
    int M, int N, int K, int group_size, bfloat16_t* wd, bool lutv2)
    __arm_streaming {
  const int groups = K / group_size;
  const int chunks = group_size / 64;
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
        const uint8_t* gp = wrow + g * (group_size / 2);
        for (int c = 0; c < chunks; c++) {
          svuint8_t idx = svld1_u8(pg8h, gp + c * 32);
          bfloat16_t* dst = wd + g * group_size + c * 64;
          svst1_bf16(pg16, dst, svluti4_lane_zt_bf16(0, idx, 0));
          svst1_bf16(pg16, dst + 32, svluti4_lane_zt_bf16(0, idx, 1));
        }
      } else {
        dequant_bf16_tbl(
            wd + g * group_size, wrow + g * (group_size / 2), s, b,
            group_size);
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
  const int chunks = group_size / 64;
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  svfloat32_t bias0 = svdup_f32(0.0f);
  svuint16_t vidx = svindex_u16(0, 1);
  int nb = 0;
  for (; nb + 4 <= N; nb += 4) {
    svfloat32_t a0 = bias0, a1 = bias0, a2 = bias0, a3 = bias0;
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
            (const uint8_t*)w + (size_t)(nb + r) * rowk + g * (group_size / 2);
        for (int c = 0; c < chunks; c++) {
          const bfloat16_t* xp = x + g * group_size + c * 64;
          svuint8_t idx = svld1_u8(pg8h, rp + c * 32);
          svbfloat16_t o0 = svluti4_lane_zt_bf16(0, idx, 0);
          svbfloat16_t o1 = svluti4_lane_zt_bf16(0, idx, 1);
          switch (r) {
            case 0:
              a0 = svbfdot_f32(
                  svbfdot_f32(a0, o0, svld1_bf16(pg16, xp)),
                  o1, svld1_bf16(pg16, xp + 32));
              break;
            case 1:
              a1 = svbfdot_f32(
                  svbfdot_f32(a1, o0, svld1_bf16(pg16, xp)),
                  o1, svld1_bf16(pg16, xp + 32));
              break;
            case 2:
              a2 = svbfdot_f32(
                  svbfdot_f32(a2, o0, svld1_bf16(pg16, xp)),
                  o1, svld1_bf16(pg16, xp + 32));
              break;
            default:
              a3 = svbfdot_f32(
                  svbfdot_f32(a3, o0, svld1_bf16(pg16, xp)),
                  o1, svld1_bf16(pg16, xp + 32));
              break;
          }
        }
      }
    }
    result[nb + 0] = (bfloat16_t)svaddv_f32(pg32, a0);
    result[nb + 1] = (bfloat16_t)svaddv_f32(pg32, a1);
    result[nb + 2] = (bfloat16_t)svaddv_f32(pg32, a2);
    result[nb + 3] = (bfloat16_t)svaddv_f32(pg32, a3);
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
      for (int c = 0; c < chunks; c++) {
        const bfloat16_t* xp = x + g * group_size + c * 64;
        svuint8_t idx =
            svld1_u8(pg8h, wrow + g * (group_size / 2) + c * 32);
        a0 = svbfdot_f32(a0, svluti4_lane_zt_bf16(0, idx, 0),
                         svld1_bf16(pg16, xp));
        a0 = svbfdot_f32(a0, svluti4_lane_zt_bf16(0, idx, 1),
                         svld1_bf16(pg16, xp + 32));
      }
    }
    result[nb] = (bfloat16_t)svaddv_f32(pg32, a0);
  }
}

// M == 1 fused path without ZT0: same table values as gemv1_bf16_lut but the
// 16 bf16 entries live in plain vector registers as lo/hi byte tables and
// svtbl does the lookup. No serializing ZT0 write, works on any SME2 part.
// Order is g -> c -> r (tables for all 4 rows live in registers at once, and
// the two x loads per (g, c) are shared across all four rows).
static inline void bf16_byte_tabs(
    svuint8_t* lt, svuint8_t* ht, svfloat32_t vidx, float s, float b,
    svbool_t pg32) __arm_streaming {
  svfloat32_t vf = svmla_n_f32_x(pg32, svdup_n_f32(b), vidx, s);
  svuint8_t tabb =
      svreinterpret_u8_bf16(svuzp1_bf16(svcvt_bf16_f32_x(pg32, vf),
                                      svcvt_bf16_f32_x(pg32, vf)));
  *lt = svuzp1_u8(tabb, tabb);
  *ht = svuzp2_u8(tabb, tabb);
}

__attribute__((noinline)) void gemv1_bf16_tbl(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const bfloat16_t* scales, const bfloat16_t* biases,
    int N, int K, int group_size) __arm_streaming {
  const int groups = K / group_size;
  const int chunks = group_size / 64;
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg8 = svptrue_b8();
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  const svfloat32_t vidx =
      svcvt_f32_u32_x(pg32, svunpklo_u32(svindex_u16(0, 1)));
  const size_t rowk = K / 2;
  const bfloat16_t* srow = scales;
  const bfloat16_t* brow = biases;
  int nb = 0;
  for (; nb + 4 <= N; nb += 4) {
    svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    for (int g = 0; g < groups; g++) {
      const size_t go = (size_t)nb * groups + g;
      svuint8_t lt0, lt1, lt2, lt3, ht0, ht1, ht2, ht3;
      bf16_byte_tabs(&lt0, &ht0, vidx, (float)srow[go + 0 * groups],
                     (float)brow[go + 0 * groups], pg32);
      bf16_byte_tabs(&lt1, &ht1, vidx, (float)srow[go + 1 * groups],
                     (float)brow[go + 1 * groups], pg32);
      bf16_byte_tabs(&lt2, &ht2, vidx, (float)srow[go + 2 * groups],
                     (float)brow[go + 2 * groups], pg32);
      bf16_byte_tabs(&lt3, &ht3, vidx, (float)srow[go + 3 * groups],
                     (float)brow[go + 3 * groups], pg32);
      for (int c = 0; c < chunks; c++) {
        const bfloat16_t* xp = x + g * group_size + c * 64;
        svbfloat16_t x0 = svld1_bf16(pg16, xp);
        svbfloat16_t x1 = svld1_bf16(pg16, xp + 32);
        const uint8_t* gp =
            (const uint8_t*)w + g * (group_size / 2) + c * 32;
        for (int r = 0; r < 4; r++) {
          svuint8_t w8 = svld1_u8(pg8h, gp + (size_t)(nb + r) * rowk);
          svuint8_t nib = svzip1_u8(
              svand_n_u8_x(pg8, w8, 0x0f), svlsr_n_u8_x(pg8, w8, 4));
          svuint8_t lob, hib;
          switch (r) {
            case 0:
              lob = svtbl_u8(lt0, nib);
              hib = svtbl_u8(ht0, nib);
              a0 = svbfdot_f32(
                  svbfdot_f32(
                      a0, svreinterpret_bf16_u8(svzip1_u8(lob, hib)), x0),
                  svreinterpret_bf16_u8(svzip2_u8(lob, hib)), x1);
              break;
            case 1:
              lob = svtbl_u8(lt1, nib);
              hib = svtbl_u8(ht1, nib);
              a1 = svbfdot_f32(
                  svbfdot_f32(
                      a1, svreinterpret_bf16_u8(svzip1_u8(lob, hib)), x0),
                  svreinterpret_bf16_u8(svzip2_u8(lob, hib)), x1);
              break;
            case 2:
              lob = svtbl_u8(lt2, nib);
              hib = svtbl_u8(ht2, nib);
              a2 = svbfdot_f32(
                  svbfdot_f32(
                      a2, svreinterpret_bf16_u8(svzip1_u8(lob, hib)), x0),
                  svreinterpret_bf16_u8(svzip2_u8(lob, hib)), x1);
              break;
            default:
              lob = svtbl_u8(lt3, nib);
              hib = svtbl_u8(ht3, nib);
              a3 = svbfdot_f32(
                  svbfdot_f32(
                      a3, svreinterpret_bf16_u8(svzip1_u8(lob, hib)), x0),
                  svreinterpret_bf16_u8(svzip2_u8(lob, hib)), x1);
              break;
          }
        }
      }
    }
    result[nb + 0] = (bfloat16_t)svaddv_f32(pg32, a0);
    result[nb + 1] = (bfloat16_t)svaddv_f32(pg32, a1);
    result[nb + 2] = (bfloat16_t)svaddv_f32(pg32, a2);
    result[nb + 3] = (bfloat16_t)svaddv_f32(pg32, a3);
  }
  for (; nb < N; nb++) {
    svfloat32_t a0 = svdup_f32(0.0f);
    const uint8_t* wrow = (const uint8_t*)w + (size_t)nb * rowk;
    const bfloat16_t* srow = scales + (size_t)nb * groups;
    const bfloat16_t* brow = biases + (size_t)nb * groups;
    for (int g = 0; g < groups; g++) {
      float s = (float)srow[g], b = (float)brow[g];
      svfloat32_t vf = svmla_n_f32_x(pg32, svdup_n_f32(b), vidx, s);
      svuint8_t tabb = svreinterpret_u8_bf16(
          svuzp1_bf16(svcvt_bf16_f32_x(pg32, vf), svcvt_bf16_f32_x(pg32, vf)));
      svuint8_t lt = svuzp1_u8(tabb, tabb);
      svuint8_t ht = svuzp2_u8(tabb, tabb);
      for (int c = 0; c < chunks; c++) {
        const bfloat16_t* xp = x + g * group_size + c * 64;
        svuint8_t w8 =
            svld1_u8(pg8h, wrow + g * (group_size / 2) + c * 32);
        svuint8_t nib = svzip1_u8(
            svand_n_u8_x(pg8, w8, 0x0f), svlsr_n_u8_x(pg8, w8, 4));
        svuint8_t lob = svtbl_u8(lt, nib);
        svuint8_t hib = svtbl_u8(ht, nib);
        a0 = svbfdot_f32(
            a0, svreinterpret_bf16_u8(svzip1_u8(lob, hib)),
            svld1_bf16(pg16, xp));
        a0 = svbfdot_f32(
            a0, svreinterpret_bf16_u8(svzip2_u8(lob, hib)),
            svld1_bf16(pg16, xp + 32));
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

// ---------------------------------------------------------------------------
// FP-quantized modes: Mxfp4 (e2m1, g32, e8m0 scales), Nvfp4 (e2m1, g16,
// e4m3 scales), Mxfp8 (e4m3, g32, e8m0 scales). Same transposed-w layout as
// the affine path; scales are one byte per group, no biases.
//
// The scale is folded into the dequantized element and that fold is exact:
// e8m0 is a power of two; e4m3 carries <=4 significand bits and FP4_LUT
// entries <=2, so their product fits bf16's 8-bit significand without
// rounding. What remains vs the scalar reference's scale * gsum is f32
// summation-order drift only (same class as the affine kernels above).
// ---------------------------------------------------------------------------

static const float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Byte-scale decode, matching dequantize_scale in cpu/quantized.cpp:
// group_size 16 -> e4m3 (bit trick into f16, x256); else e8m0 (bf16 bits).
static inline float fp_scale_decode(uint8_t s, int group_size) {
  if (group_size == 16) {
    uint16_t v = s & 0x7f;
    uint16_t u = (uint16_t)(
        (v << 7) | (((v + 1) >> 7) << 14) | ((uint16_t)(s & 0x80) << 8));
    __fp16 h;
    memcpy(&h, &u, sizeof(h));
    return (float)h * 256.0f;
  }
  // e8m0 sits in the bf16 exponent field; bf16 is the top half of f32, so
  // (s<<7)<<16 == s<<23 gives the f32 pattern directly — no 16-bit memcpy.
  uint32_t u = (s == 0) ? 0x400000u : ((uint32_t)s << 23);
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

// fp4 scratch GEMV, M <= 16: each group's ZT0 table is s * FP4_LUT. A 32-byte
// packed group (g32) fills one svluti4 output vector; a 16-elem group (g16)
// fills the low 16 lanes and the masked store drops the rest.
__arm_new("zt0")
__attribute__((noinline)) void gemv_fp4(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const uint8_t* scales, int M, int N, int K, int group_size,
    bfloat16_t* wd) __arm_streaming {
  const int groups = K / group_size;
  const int in_bytes = group_size / 2;
  svbool_t pg8i = svwhilelt_b8_u64(0, (uint64_t)in_bytes);
  svbool_t pg16g = svwhilelt_b16_u64(0, (uint64_t)group_size);
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  for (int n = 0; n < N; n++) {
    const uint8_t* wrow = (const uint8_t*)w + (size_t)n * (K / 2);
    const uint8_t* srow = scales + (size_t)n * groups;
    for (int g = 0; g < groups; g++) {
      float s = fp_scale_decode(srow[g], group_size);
      svwrite_zt_bf16(
          0,
          svcvt_bf16_f32_x(
              pg32,
              svmul_n_f32_x(pg32, svld1_f32(pg32, kFp4Lut), s)));
      svuint8_t idx = svld1_u8(pg8i, wrow + (size_t)g * in_bytes);
      svst1_bf16(
          pg16g, wd + (size_t)g * group_size, svluti4_lane_zt_bf16(0, idx, 0));
    }
    for (int m = 0; m < M; m++) {
      const bfloat16_t* xr = x + (size_t)m * K;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = 0; k < K; k += svcnth()) {
        acc = svbfdot_f32(
            acc, svld1_bf16(pg16, wd + k), svld1_bf16(pg16, xr + k));
      }
      result[(size_t)m * N + n] = (bfloat16_t)svaddv_f32(pg32, acc);
    }
  }
}

// fp4 M == 1 fused path: four rows per block, per-(row, group) ZT0 table.
// For g16 the sel-zeroed index load zeroes bytes 8..15 of lane 0, so outputs 16..31
// are table[0] = s * 0 = 0 and the masked x load keeps the last group's
// upper half in bounds.
__arm_new("zt0")
__attribute__((noinline)) void gemv1_fp4(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const uint8_t* scales, int N, int K, int group_size) __arm_streaming {
  const int groups = K / group_size;
  const int in_bytes = group_size / 2;
  svbool_t pg8i = svwhilelt_b8_u64(0, (uint64_t)in_bytes);
  svbool_t pg16g = svwhilelt_b16_u64(0, (uint64_t)group_size);
  svbool_t pg32 = svptrue_b32();
  const size_t rowk = K / 2;
  int nb = 0;
  for (; nb + 4 <= N; nb += 4) {
    svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    for (int g = 0; g < groups; g++) {
      const bfloat16_t* xp = x + (size_t)g * group_size;
      svbfloat16_t xv = svld1_bf16(pg16g, xp);
      for (int r = 0; r < 4; r++) {
        float s = fp_scale_decode(
            scales[(size_t)(nb + r) * groups + g], group_size);
        svwrite_zt_bf16(
            0,
            svcvt_bf16_f32_x(
                pg32,
                svmul_n_f32_x(pg32, svld1_f32(pg32, kFp4Lut), s)));
        svuint8_t idx = svsel_u8(
            pg8i,
            svld1_u8(
                pg8i, (const uint8_t*)w + (size_t)(nb + r) * rowk +
                    (size_t)g * in_bytes),
            svdup_n_u8(0));
        svbfloat16_t o = svluti4_lane_zt_bf16(0, idx, 0);
        switch (r) {
          case 0:
            a0 = svbfdot_f32(a0, o, xv);
            break;
          case 1:
            a1 = svbfdot_f32(a1, o, xv);
            break;
          case 2:
            a2 = svbfdot_f32(a2, o, xv);
            break;
          default:
            a3 = svbfdot_f32(a3, o, xv);
            break;
        }
      }
    }
    result[nb + 0] = (bfloat16_t)svaddv_f32(pg32, a0);
    result[nb + 1] = (bfloat16_t)svaddv_f32(pg32, a1);
    result[nb + 2] = (bfloat16_t)svaddv_f32(pg32, a2);
    result[nb + 3] = (bfloat16_t)svaddv_f32(pg32, a3);
  }
  for (; nb < N; nb++) {
    svfloat32_t a0 = svdup_f32(0.0f);
    const uint8_t* wrow = (const uint8_t*)w + (size_t)nb * rowk;
    const uint8_t* srow = scales + (size_t)nb * groups;
    for (int g = 0; g < groups; g++) {
      float s = fp_scale_decode(srow[g], group_size);
      svwrite_zt_bf16(
          0,
          svcvt_bf16_f32_x(
              pg32,
              svmul_n_f32_x(pg32, svld1_f32(pg32, kFp4Lut), s)));
      svuint8_t idx = svsel_u8(
          pg8i, svld1_u8(pg8i, wrow + (size_t)g * in_bytes), svdup_n_u8(0));
      svbfloat16_t o = svluti4_lane_zt_bf16(0, idx, 0);
      a0 = svbfdot_f32(
          a0, o, svld1_bf16(pg16g, x + (size_t)g * group_size));
    }
    result[nb] = (bfloat16_t)svaddv_f32(pg32, a0);
  }
}

// e4m3 (mxfp8) dequant of 32 packed bytes -> 32 bf16 scaled elements.
// Vector form of detail::FromFP8: f16 bits = (v&0x7f)<<7 |
// (((v&0x7f)+1)>>7)<<14 | sign<<15, then *256. The scale applies in a
// second multiply so the intermediate stays at e4m3 range — a folded
// scale*256 would overflow f32 for scale exponents >= 248 while the
// true element scale*e4m3 is still finite (matches the GEMM pack path).
__attribute__((noinline)) svbfloat16_t dequant32_fp8(
    const uint8_t* packed, float scale) __arm_streaming {
  svbool_t pg8h = svwhilelt_b8_u64(0, 32);
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  svuint16_t v = svunpklo_u16(svld1_u8(pg8h, packed));
  svuint16_t vm = svand_n_u16_x(pg16, v, 0x7f);
  svuint16_t u = svorr_u16_x(
      pg16,
      svorr_u16_x(
          pg16,
          svlsl_n_u16_x(pg16, vm, 7),
          svlsl_n_u16_x(
              pg16, svlsr_n_u16_x(pg16, svadd_n_u16_x(pg16, vm, 1), 7), 14)),
      svlsl_n_u16_x(pg16, svlsr_n_u16_x(pg16, v, 7), 15));
  svfloat16_t h = svreinterpret_f16_u16(u);
  // Widening fcvt reads the EVEN lanes of its f16 source; zip1/zip2 arrange
  // elements 0..15 / 16..31 there so each cvt sees a contiguous half.
  svfloat32_t lo = svmul_n_f32_x(
      pg32,
      svmul_n_f32_x(pg32, svcvt_f32_f16_x(pg32, svzip1_f16(h, h)), 256.0f),
      scale);
  svfloat32_t hi = svmul_n_f32_x(
      pg32,
      svmul_n_f32_x(pg32, svcvt_f32_f16_x(pg32, svzip2_f16(h, h)), 256.0f),
      scale);
  return svuzp1_bf16(
      svcvt_bf16_f32_x(pg32, lo), svcvt_bf16_f32_x(pg32, hi));
}

// fp8 scratch GEMV, M <= 16.
__attribute__((noinline)) void gemv_fp8(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const uint8_t* scales, int M, int N, int K, int group_size,
    bfloat16_t* wd) __arm_streaming {
  const int groups = K / group_size;
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  for (int n = 0; n < N; n++) {
    const uint8_t* wrow = (const uint8_t*)w + (size_t)n * K;
    const uint8_t* srow = scales + (size_t)n * groups;
    for (int g = 0; g < groups; g++) {
      float s = fp_scale_decode(srow[g], group_size);
      svst1_bf16(
          pg16, wd + (size_t)g * group_size,
          dequant32_fp8(wrow + (size_t)g * group_size, s));
    }
    for (int m = 0; m < M; m++) {
      const bfloat16_t* xr = x + (size_t)m * K;
      svfloat32_t acc = svdup_f32(0.0f);
      for (int k = 0; k < K; k += svcnth()) {
        acc = svbfdot_f32(
            acc, svld1_bf16(pg16, wd + k), svld1_bf16(pg16, xr + k));
      }
      result[(size_t)m * N + n] = (bfloat16_t)svaddv_f32(pg32, acc);
    }
  }
}

// fp8 M == 1 fused path: four rows per block, dequant feeds bfdot directly.
__attribute__((noinline)) void gemv1_fp8(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const uint8_t* scales, int N, int K, int group_size) __arm_streaming {
  const int groups = K / group_size;
  svbool_t pg16 = svptrue_b16();
  svbool_t pg32 = svptrue_b32();
  const size_t rowk = K;
  int nb = 0;
  for (; nb + 4 <= N; nb += 4) {
    svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    for (int g = 0; g < groups; g++) {
      svbfloat16_t xv = svld1_bf16(pg16, x + (size_t)g * group_size);
      for (int r = 0; r < 4; r++) {
        float s = fp_scale_decode(
            scales[(size_t)(nb + r) * groups + g], group_size);
        svbfloat16_t o = dequant32_fp8(
            (const uint8_t*)w + (size_t)(nb + r) * rowk +
                (size_t)g * group_size,
            s);
        switch (r) {
          case 0:
            a0 = svbfdot_f32(a0, o, xv);
            break;
          case 1:
            a1 = svbfdot_f32(a1, o, xv);
            break;
          case 2:
            a2 = svbfdot_f32(a2, o, xv);
            break;
          default:
            a3 = svbfdot_f32(a3, o, xv);
            break;
        }
      }
    }
    result[nb + 0] = (bfloat16_t)svaddv_f32(pg32, a0);
    result[nb + 1] = (bfloat16_t)svaddv_f32(pg32, a1);
    result[nb + 2] = (bfloat16_t)svaddv_f32(pg32, a2);
    result[nb + 3] = (bfloat16_t)svaddv_f32(pg32, a3);
  }
  for (; nb < N; nb++) {
    svfloat32_t a0 = svdup_f32(0.0f);
    const uint8_t* wrow = (const uint8_t*)w + (size_t)nb * rowk;
    const uint8_t* srow = scales + (size_t)nb * groups;
    for (int g = 0; g < groups; g++) {
      float s = fp_scale_decode(srow[g], group_size);
      a0 = svbfdot_f32(
          a0,
          dequant32_fp8(wrow + (size_t)g * group_size, s),
          svld1_bf16(pg16, x + (size_t)g * group_size));
    }
    result[nb] = (bfloat16_t)svaddv_f32(pg32, a0);
  }
}

// fp-mode scalar pack for the MOPA path (M > 16): col[k] = scale * element.
static void pack_wd_pair_fp(
    bfloat16_t* dst, const uint8_t* w, const uint8_t* scales, int n_base,
    int cols, int N, int K, int group_size, int bits, bfloat16_t* col) {
  const int groups = K / group_size;
  const int row_bytes = (bits == 4) ? K / 2 : K;
  for (int j = 0; j < kSvlS; j++) {
    if (j < cols) {
      const uint8_t* wrow = w + (size_t)(n_base + j) * row_bytes;
      const uint8_t* srow = scales + (size_t)(n_base + j) * groups;
      int g = 0;
      for (int k = 0; k < K;) {
        float s = fp_scale_decode(srow[g], group_size);
        for (int t = 0; t < group_size; t++, k++) {
          float wv;
          if (bits == 4) {
            uint8_t byte = wrow[k >> 1];
            uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0f);
            wv = s * kFp4Lut[nib];
          } else {
            wv = s * fp_scale_decode(wrow[k], 16);
          }
          col[k] = (bfloat16_t)wv;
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

static bool gemm_fp(
    bfloat16_t* result, const bfloat16_t* x, const uint32_t* w,
    const uint8_t* scales, int M, int N, int K, int group_size, int bits) {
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
    pack_wd_pair_fp(
        wd, (const uint8_t*)w, scales, n0, cols, N, K, group_size, bits,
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
  if (M == 1) {
    if (lutv2) {
      gemv1_bf16_lut(r, xv, w, s, b, N, K, group_size);
    } else {
      gemv1_bf16_tbl(r, xv, w, s, b, N, K, group_size);
    }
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

bool fp_qmm_t_sme_bf16(
    void* result, const void* x, const uint32_t* w, const uint8_t* scales,
    int M, int N, int K, int group_size, int bits) {
  // Same SVL = 512-bit assumption as the affine paths above, plus
  // K % 64 so every group/chunk boundary lands on a full vector.
  if (!qmm_sme_available() || svl_bytes() != 64 || M <= 0 || group_size <= 0 ||
      (K % 64) != 0 || (K % group_size) != 0) {
    return false;
  }
  if (bits == 4) {
    if (!qmm_sme_lutv2_available() ||
        (group_size != 16 && group_size != 32)) {
      return false;
    }
  } else if (bits != 8 || group_size != 32) {
    return false;
  }
  bfloat16_t* r = (bfloat16_t*)result;
  const bfloat16_t* xv = (const bfloat16_t*)x;
  if (bits == 4) {
    if (M == 1) {
      gemv1_fp4(r, xv, w, scales, N, K, group_size);
      return true;
    }
    if (M <= kSvlS) {
      bfloat16_t* wd = (bfloat16_t*)malloc((size_t)K * 2);
      if (!wd) {
        return false;
      }
      gemv_fp4(r, xv, w, scales, M, N, K, group_size, wd);
      free(wd);
      return true;
    }
    return gemm_fp(r, xv, w, scales, M, N, K, group_size, 4);
  }
  if (M == 1) {
    gemv1_fp8(r, xv, w, scales, N, K, group_size);
    return true;
  }
  if (M <= kSvlS) {
    bfloat16_t* wd = (bfloat16_t*)malloc((size_t)K * 2);
    if (!wd) {
      return false;
    }
    gemv_fp8(r, xv, w, scales, M, N, K, group_size, wd);
    free(wd);
    return true;
  }
  return gemm_fp(r, xv, w, scales, M, N, K, group_size, 8);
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

bool fp_qmm_t_sme_bf16(
    void*, const void*, const uint32_t*, const uint8_t*, int, int, int, int,
    int) {
  return false;
}

} // namespace mlx::core::cpu::sme

#endif // __aarch64__ && __ARM_FEATURE_SME
