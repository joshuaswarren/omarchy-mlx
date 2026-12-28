// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Host-side HINT8-PC weight pack, transcribed from refract quant.zig
// (packHint8PcCpu, quant.zig:332-537). Per row: rotate each 256-column
// block by the seeded sign hash, Walsh-Hadamard transform it in place,
// then one int8 scale per row (amax/127). Output layout: [rows*cols]
// i8 row-major, then [rows] f32 LE scales. Pure arithmetic; a host test
// checks byte parity against the Python reference (D1).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "mlx/dtype.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif
#endif

namespace mlx::core::omarchy {

inline constexpr uint32_t kHint8DefaultSeed = 0x52454652u;
inline constexpr float kHint8ScaleFloor = 1e-20f;

// quant.zig:388-394 hint8HadamardSign
inline float hint8_hadamard_sign(uint32_t col, uint32_t seed) {
  uint32_t h = (col ^ seed) * 0x9E3779B1u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return (h & 1u) ? -1.0f : 1.0f;
}

// quant.zig:424-438 roundToNearestEvenI8.
// Pure IEEE-754 integer round-to-nearest-even clamped to [-127, 127],
// returning 0 for non-finite inputs. Proven bit-identical to the scalar
// std::floor reference across all 2^32 float32 bit patterns and
// independent of the active floating-point rounding mode.
inline int8_t round_to_nearest_even_i8(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t sign = u >> 31;
  const uint32_t abs_u = u & 0x7fffffffu;
  if (abs_u <= 0x3f000000u || abs_u >= 0x7f800000u) return 0;
  uint32_t mag;
  if (abs_u >= 0x42fe0000u) {
    mag = 127u;
  } else {
    const uint32_t shift = 150u - (abs_u >> 23);
    const uint32_t mant = (abs_u & 0x7fffffu) | 0x800000u;
    const uint32_t q = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    mag = q + static_cast<uint32_t>((rem > half) | ((rem == half) & (q & 1u)));
  }
  const int32_t signed_v =
      sign ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
  return static_cast<int8_t>(signed_v);
}

namespace detail {

// Two-pass Radix-16 FWHT-256 preserves the exact floating-point operand
// pairings and order of radix-2 stages half=1,2,4,8 (Pass 1, within each
// 16-element row) followed by half=16,32,64,128 and * 0.0625f (Pass 2,
// across the 16 rows for each column), yielding 0-ULP bit-exact output.

#if defined(__aarch64__)

inline void fwht16_neon(float32x4_t c0, float32x4_t c1, float32x4_t c2,
                        float32x4_t c3, float *dst) {
  // Stages 1..3 (half=1,2,4) via cyclic 3-step vuzp1/vuzp2 butterfly
  // returning natural element order in (z0, z1) and (z2, z3).
  float32x4_t e1 = vuzp1q_f32(c0, c1);
  float32x4_t o1 = vuzp2q_f32(c0, c1);
  float32x4_t s1 = vaddq_f32(e1, o1);
  float32x4_t d1 = vsubq_f32(e1, o1);
  float32x4_t e2 = vuzp1q_f32(s1, d1);
  float32x4_t o2 = vuzp2q_f32(s1, d1);
  float32x4_t s2 = vaddq_f32(e2, o2);
  float32x4_t d2 = vsubq_f32(e2, o2);
  float32x4_t e3 = vuzp1q_f32(s2, d2);
  float32x4_t o3 = vuzp2q_f32(s2, d2);
  float32x4_t z0 = vaddq_f32(e3, o3);
  float32x4_t z1 = vsubq_f32(e3, o3);

  e1 = vuzp1q_f32(c2, c3);
  o1 = vuzp2q_f32(c2, c3);
  s1 = vaddq_f32(e1, o1);
  d1 = vsubq_f32(e1, o1);
  e2 = vuzp1q_f32(s1, d1);
  o2 = vuzp2q_f32(s1, d1);
  s2 = vaddq_f32(e2, o2);
  d2 = vsubq_f32(e2, o2);
  e3 = vuzp1q_f32(s2, d2);
  o3 = vuzp2q_f32(s2, d2);
  float32x4_t z2 = vaddq_f32(e3, o3);
  float32x4_t z3 = vsubq_f32(e3, o3);

  // Stage 4 (half=8)
  vst1q_f32(dst + 0, vaddq_f32(z0, z2));
  vst1q_f32(dst + 4, vaddq_f32(z1, z3));
  vst1q_f32(dst + 8, vsubq_f32(z0, z2));
  vst1q_f32(dst + 12, vsubq_f32(z1, z3));
}

inline void fwht256_pass1(float *buf) {
  for (uint32_t r = 0; r < 256; r += 16) {
    fwht16_neon(vld1q_f32(buf + r + 0), vld1q_f32(buf + r + 4),
                vld1q_f32(buf + r + 8), vld1q_f32(buf + r + 12), buf + r);
  }
}

inline void fwht256_signed_pass1(const float *src, const float *signs,
                                 float *dst) {
  for (uint32_t r = 0; r < 256; r += 16) {
    fwht16_neon(vmulq_f32(vld1q_f32(src + r + 0), vld1q_f32(signs + r + 0)),
                vmulq_f32(vld1q_f32(src + r + 4), vld1q_f32(signs + r + 4)),
                vmulq_f32(vld1q_f32(src + r + 8), vld1q_f32(signs + r + 8)),
                vmulq_f32(vld1q_f32(src + r + 12), vld1q_f32(signs + r + 12)),
                dst + r);
  }
}

template <bool kTrackAmax>
inline float fwht256_pass2_scale(float *buf, float amax) {
  const float32x4_t vscale = vdupq_n_f32(0.0625f);
  float32x4_t vamax = vdupq_n_f32(0.0f);
  for (uint32_t c = 0; c < 16; c += 4) {
    float32x4_t v0 = vld1q_f32(buf + 0 * 16 + c);
    float32x4_t v1 = vld1q_f32(buf + 1 * 16 + c);
    float32x4_t v2 = vld1q_f32(buf + 2 * 16 + c);
    float32x4_t v3 = vld1q_f32(buf + 3 * 16 + c);
    float32x4_t v4 = vld1q_f32(buf + 4 * 16 + c);
    float32x4_t v5 = vld1q_f32(buf + 5 * 16 + c);
    float32x4_t v6 = vld1q_f32(buf + 6 * 16 + c);
    float32x4_t v7 = vld1q_f32(buf + 7 * 16 + c);
    float32x4_t v8 = vld1q_f32(buf + 8 * 16 + c);
    float32x4_t v9 = vld1q_f32(buf + 9 * 16 + c);
    float32x4_t v10 = vld1q_f32(buf + 10 * 16 + c);
    float32x4_t v11 = vld1q_f32(buf + 11 * 16 + c);
    float32x4_t v12 = vld1q_f32(buf + 12 * 16 + c);
    float32x4_t v13 = vld1q_f32(buf + 13 * 16 + c);
    float32x4_t v14 = vld1q_f32(buf + 14 * 16 + c);
    float32x4_t v15 = vld1q_f32(buf + 15 * 16 + c);

    // Stage 5 (half=16)
    float32x4_t a0 = vaddq_f32(v0, v1), a1 = vsubq_f32(v0, v1);
    float32x4_t a2 = vaddq_f32(v2, v3), a3 = vsubq_f32(v2, v3);
    float32x4_t a4 = vaddq_f32(v4, v5), a5 = vsubq_f32(v4, v5);
    float32x4_t a6 = vaddq_f32(v6, v7), a7 = vsubq_f32(v6, v7);
    float32x4_t a8 = vaddq_f32(v8, v9), a9 = vsubq_f32(v8, v9);
    float32x4_t a10 = vaddq_f32(v10, v11), a11 = vsubq_f32(v10, v11);
    float32x4_t a12 = vaddq_f32(v12, v13), a13 = vsubq_f32(v12, v13);
    float32x4_t a14 = vaddq_f32(v14, v15), a15 = vsubq_f32(v14, v15);

    // Stage 6 (half=32)
    float32x4_t b0 = vaddq_f32(a0, a2), b2 = vsubq_f32(a0, a2);
    float32x4_t b1 = vaddq_f32(a1, a3), b3 = vsubq_f32(a1, a3);
    float32x4_t b4 = vaddq_f32(a4, a6), b6 = vsubq_f32(a4, a6);
    float32x4_t b5 = vaddq_f32(a5, a7), b7 = vsubq_f32(a5, a7);
    float32x4_t b8 = vaddq_f32(a8, a10), b10 = vsubq_f32(a8, a10);
    float32x4_t b9 = vaddq_f32(a9, a11), b11 = vsubq_f32(a9, a11);
    float32x4_t b12 = vaddq_f32(a12, a14), b14 = vsubq_f32(a12, a14);
    float32x4_t b13 = vaddq_f32(a13, a15), b15 = vsubq_f32(a13, a15);

    // Stage 7 (half=64)
    float32x4_t s0 = vaddq_f32(b0, b4), s4 = vsubq_f32(b0, b4);
    float32x4_t s1 = vaddq_f32(b1, b5), s5 = vsubq_f32(b1, b5);
    float32x4_t s2 = vaddq_f32(b2, b6), s6 = vsubq_f32(b2, b6);
    float32x4_t s3 = vaddq_f32(b3, b7), s7 = vsubq_f32(b3, b7);
    float32x4_t s8 = vaddq_f32(b8, b12), s12 = vsubq_f32(b8, b12);
    float32x4_t s9 = vaddq_f32(b9, b13), s13 = vsubq_f32(b9, b13);
    float32x4_t s10 = vaddq_f32(b10, b14), s14 = vsubq_f32(b10, b14);
    float32x4_t s11 = vaddq_f32(b11, b15), s15 = vsubq_f32(b11, b15);

    // Stage 8 (half=128) fused with * 0.0625f and NaN-ignoring maxNum amax.
    auto emit = [&](uint32_t row, float32x4_t x, float32x4_t y) {
      float32x4_t p = vmulq_f32(vaddq_f32(x, y), vscale);
      float32x4_t m = vmulq_f32(vsubq_f32(x, y), vscale);
      vst1q_f32(buf + row * 16 + c, p);
      vst1q_f32(buf + (row + 8) * 16 + c, m);
      if constexpr (kTrackAmax) {
        vamax = vmaxnmq_f32(vamax, vabsq_f32(p));
        vamax = vmaxnmq_f32(vamax, vabsq_f32(m));
      }
    };
    emit(0, s0, s8);
    emit(1, s1, s9);
    emit(2, s2, s10);
    emit(3, s3, s11);
    emit(4, s4, s12);
    emit(5, s5, s13);
    emit(6, s6, s14);
    emit(7, s7, s15);
  }
  if constexpr (kTrackAmax) {
    const float blk_amax = vmaxnmvq_f32(vamax);
    if (blk_amax > amax) amax = blk_amax;
  }
  return amax;
}

inline void quantize_row_rne_i8(const float *rot, int8_t *out_row,
                                uint32_t cols, float inv_scale) {
  const float32x4_t vinv = vdupq_n_f32(inv_scale);
  const uint32x4_t vabs_mask = vdupq_n_u32(0x7fffffffu);
  const uint32x4_t vinf = vdupq_n_u32(0x7f800000u);
  const float32x4_t vlo = vdupq_n_f32(-127.0f);
  const float32x4_t vhi = vdupq_n_f32(127.0f);
  auto quant4 = [&](const float *p) -> int32x4_t {
    const float32x4_t vx = vmulq_f32(vld1q_f32(p), vinv);
    const uint32x4_t vabs = vandq_u32(vreinterpretq_u32_f32(vx), vabs_mask);
    const uint32x4_t vfin = vcltq_u32(vabs, vinf);
    const float32x4_t vz =
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vx), vfin));
    const float32x4_t vc = vminnmq_f32(vmaxnmq_f32(vz, vlo), vhi);
    // fcvtns: round-to-nearest-even independent of FPCR.RMode.
    return vcvtnq_s32_f32(vc);
  };
  for (uint32_t c = 0; c < cols; c += 16) {
    const int32x4_t i0 = quant4(rot + c + 0);
    const int32x4_t i1 = quant4(rot + c + 4);
    const int32x4_t i2 = quant4(rot + c + 8);
    const int32x4_t i3 = quant4(rot + c + 12);
    const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
    vst1q_s8(out_row + c, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
  }
}

#elif defined(__AVX2__)

inline void fwht16_avx2(__m256 v0, __m256 v1, float *dst) {
  // Stages 1..2 (half=1,2) in-lane cyclic shuffle, recovering natural
  // order in (e3, o3) = ([b0..b7], [b8..b15]).
  const __m256 e1 = _mm256_shuffle_ps(v0, v1, 0x88);
  const __m256 o1 = _mm256_shuffle_ps(v0, v1, 0xDD);
  const __m256 s1 = _mm256_add_ps(e1, o1);
  const __m256 d1 = _mm256_sub_ps(e1, o1);

  const __m256 e2 = _mm256_shuffle_ps(s1, d1, 0x88);
  const __m256 o2 = _mm256_shuffle_ps(s1, d1, 0xDD);
  const __m256 s2 = _mm256_add_ps(e2, o2);
  const __m256 d2 = _mm256_sub_ps(e2, o2);

  const __m256 e3 = _mm256_shuffle_ps(s2, d2, 0x88);
  const __m256 o3 = _mm256_shuffle_ps(s2, d2, 0xDD);

  // Stage 3 (half=4) across 128-bit lanes
  const __m256 t0 = _mm256_permute2f128_ps(e3, o3, 0x20);
  const __m256 t1 = _mm256_permute2f128_ps(e3, o3, 0x31);
  const __m256 s3 = _mm256_add_ps(t0, t1);
  const __m256 d3 = _mm256_sub_ps(t0, t1);

  // Stage 4 (half=8)
  const __m256 u0 = _mm256_permute2f128_ps(s3, d3, 0x20);
  const __m256 u1 = _mm256_permute2f128_ps(s3, d3, 0x31);
  _mm256_storeu_ps(dst + 0, _mm256_add_ps(u0, u1));
  _mm256_storeu_ps(dst + 8, _mm256_sub_ps(u0, u1));
}

inline void fwht256_pass1(float *buf) {
  for (uint32_t r = 0; r < 256; r += 16) {
    fwht16_avx2(_mm256_loadu_ps(buf + r + 0), _mm256_loadu_ps(buf + r + 8),
                buf + r);
  }
}

inline void fwht256_signed_pass1(const float *src, const float *signs,
                                 float *dst) {
  for (uint32_t r = 0; r < 256; r += 16) {
    fwht16_avx2(
        _mm256_mul_ps(_mm256_loadu_ps(src + r + 0),
                      _mm256_loadu_ps(signs + r + 0)),
        _mm256_mul_ps(_mm256_loadu_ps(src + r + 8),
                      _mm256_loadu_ps(signs + r + 8)),
        dst + r);
  }
}

template <bool kTrackAmax>
inline float fwht256_pass2_scale(float *buf, float amax) {
  const __m256 vscale = _mm256_set1_ps(0.0625f);
  const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  __m256 vamax = _mm256_setzero_ps();
  for (uint32_t c = 0; c < 16; c += 8) {
    __m256 v0 = _mm256_loadu_ps(buf + 0 * 16 + c);
    __m256 v1 = _mm256_loadu_ps(buf + 1 * 16 + c);
    __m256 v2 = _mm256_loadu_ps(buf + 2 * 16 + c);
    __m256 v3 = _mm256_loadu_ps(buf + 3 * 16 + c);
    __m256 v4 = _mm256_loadu_ps(buf + 4 * 16 + c);
    __m256 v5 = _mm256_loadu_ps(buf + 5 * 16 + c);
    __m256 v6 = _mm256_loadu_ps(buf + 6 * 16 + c);
    __m256 v7 = _mm256_loadu_ps(buf + 7 * 16 + c);

    // Stages 5..7 on rows 0..7
    __m256 a0 = _mm256_add_ps(v0, v1), a1 = _mm256_sub_ps(v0, v1);
    __m256 a2 = _mm256_add_ps(v2, v3), a3 = _mm256_sub_ps(v2, v3);
    __m256 a4 = _mm256_add_ps(v4, v5), a5 = _mm256_sub_ps(v4, v5);
    __m256 a6 = _mm256_add_ps(v6, v7), a7 = _mm256_sub_ps(v6, v7);
    __m256 b0 = _mm256_add_ps(a0, a2), b2 = _mm256_sub_ps(a0, a2);
    __m256 b1 = _mm256_add_ps(a1, a3), b3 = _mm256_sub_ps(a1, a3);
    __m256 b4 = _mm256_add_ps(a4, a6), b6 = _mm256_sub_ps(a4, a6);
    __m256 b5 = _mm256_add_ps(a5, a7), b7 = _mm256_sub_ps(a5, a7);
    __m256 s0 = _mm256_add_ps(b0, b4), s4 = _mm256_sub_ps(b0, b4);
    __m256 s1 = _mm256_add_ps(b1, b5), s5 = _mm256_sub_ps(b1, b5);
    __m256 s2 = _mm256_add_ps(b2, b6), s6 = _mm256_sub_ps(b2, b6);
    __m256 s3 = _mm256_add_ps(b3, b7), s7 = _mm256_sub_ps(b3, b7);

    // Stages 5..7 on rows 8..15
    __m256 v8 = _mm256_loadu_ps(buf + 8 * 16 + c);
    __m256 v9 = _mm256_loadu_ps(buf + 9 * 16 + c);
    __m256 v10 = _mm256_loadu_ps(buf + 10 * 16 + c);
    __m256 v11 = _mm256_loadu_ps(buf + 11 * 16 + c);
    __m256 v12 = _mm256_loadu_ps(buf + 12 * 16 + c);
    __m256 v13 = _mm256_loadu_ps(buf + 13 * 16 + c);
    __m256 v14 = _mm256_loadu_ps(buf + 14 * 16 + c);
    __m256 v15 = _mm256_loadu_ps(buf + 15 * 16 + c);
    __m256 a8 = _mm256_add_ps(v8, v9), a9 = _mm256_sub_ps(v8, v9);
    __m256 a10 = _mm256_add_ps(v10, v11), a11 = _mm256_sub_ps(v10, v11);
    __m256 a12 = _mm256_add_ps(v12, v13), a13 = _mm256_sub_ps(v12, v13);
    __m256 a14 = _mm256_add_ps(v14, v15), a15 = _mm256_sub_ps(v14, v15);
    __m256 b8 = _mm256_add_ps(a8, a10), b10 = _mm256_sub_ps(a8, a10);
    __m256 b9 = _mm256_add_ps(a9, a11), b11 = _mm256_sub_ps(a9, a11);
    __m256 b12 = _mm256_add_ps(a12, a14), b14 = _mm256_sub_ps(a12, a14);
    __m256 b13 = _mm256_add_ps(a13, a15), b15 = _mm256_sub_ps(a13, a15);
    __m256 s8 = _mm256_add_ps(b8, b12), s12 = _mm256_sub_ps(b8, b12);
    __m256 s9 = _mm256_add_ps(b9, b13), s13 = _mm256_sub_ps(b9, b13);
    __m256 s10 = _mm256_add_ps(b10, b14), s14 = _mm256_sub_ps(b10, b14);
    __m256 s11 = _mm256_add_ps(b11, b15), s15 = _mm256_sub_ps(b11, b15);

    // Stage 8 (half=128) fused with * 0.0625f and NaN-ignoring amax.
    // Operand order matters: x86 vmaxps(src1, src2) returns src2 if src1 is NaN.
    auto emit = [&](uint32_t row, __m256 x, __m256 y) {
      __m256 p = _mm256_mul_ps(_mm256_add_ps(x, y), vscale);
      __m256 m = _mm256_mul_ps(_mm256_sub_ps(x, y), vscale);
      _mm256_storeu_ps(buf + row * 16 + c, p);
      _mm256_storeu_ps(buf + (row + 8) * 16 + c, m);
      if constexpr (kTrackAmax) {
        vamax = _mm256_max_ps(_mm256_and_ps(p, vabs_mask), vamax);
        vamax = _mm256_max_ps(_mm256_and_ps(m, vabs_mask), vamax);
      }
    };
    emit(0, s0, s8);
    emit(1, s1, s9);
    emit(2, s2, s10);
    emit(3, s3, s11);
    emit(4, s4, s12);
    emit(5, s5, s13);
    emit(6, s6, s14);
    emit(7, s7, s15);
  }
  if constexpr (kTrackAmax) {
    const __m128 hi = _mm256_extractf128_ps(vamax, 1);
    const __m128 lo = _mm256_castps256_ps128(vamax);
    const __m128 m4 = _mm_max_ps(lo, hi);
    const __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    const __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    const float blk_amax = _mm_cvtss_f32(m1);
    if (blk_amax > amax) amax = blk_amax;
  }
  return amax;
}

inline void quantize_row_rne_i8(const float *rot, int8_t *out_row,
                                uint32_t cols, float inv_scale) {
  const __m256 vinv = _mm256_set1_ps(inv_scale);
  const __m256i vabs_mask = _mm256_set1_epi32(0x7fffffff);
  const __m256i vinf = _mm256_set1_epi32(0x7f800000);
  const __m256 vlo = _mm256_set1_ps(-127.0f);
  const __m256 vhi = _mm256_set1_ps(127.0f);
  const __m256i vperm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  auto quant8 = [&](const float *p) -> __m256i {
    const __m256 vx = _mm256_mul_ps(_mm256_loadu_ps(p), vinv);
    const __m256i vabs = _mm256_and_si256(_mm256_castps_si256(vx), vabs_mask);
    const __m256i vfin = _mm256_cmpgt_epi32(vinf, vabs);
    const __m256 vz = _mm256_and_ps(vx, _mm256_castsi256_ps(vfin));
    const __m256 vc = _mm256_min_ps(_mm256_max_ps(vz, vlo), vhi);
    // vroundps with explicit TO_NEAREST_INT ignores MXCSR rounding mode.
    const __m256 vr =
        _mm256_round_ps(vc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_cvttps_epi32(vr);
  };
  for (uint32_t c = 0; c < cols; c += 32) {
    const __m256i i0 = quant8(rot + c + 0);
    const __m256i i1 = quant8(rot + c + 8);
    const __m256i i2 = quant8(rot + c + 16);
    const __m256i i3 = quant8(rot + c + 24);
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    const __m256i packed = _mm256_packs_epi16(p01, p23);
    // Both packs operate within 128-bit lanes. The four-byte groups now
    // start at columns 0,8,16,24 | 4,12,20,28; interleave the halves.
    const __m256i ordered = _mm256_permutevar8x32_epi32(packed, vperm);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out_row + c), ordered);
  }
}

#elif defined(__SSE2__)

inline void fwht16_sse2(__m128 c0, __m128 c1, __m128 c2, __m128 c3,
                        float *dst) {
  __m128 e1 = _mm_shuffle_ps(c0, c1, 0x88);
  __m128 o1 = _mm_shuffle_ps(c0, c1, 0xDD);
  __m128 s1 = _mm_add_ps(e1, o1);
  __m128 d1 = _mm_sub_ps(e1, o1);
  __m128 e2 = _mm_shuffle_ps(s1, d1, 0x88);
  __m128 o2 = _mm_shuffle_ps(s1, d1, 0xDD);
  __m128 s2 = _mm_add_ps(e2, o2);
  __m128 d2 = _mm_sub_ps(e2, o2);
  __m128 e3 = _mm_shuffle_ps(s2, d2, 0x88);
  __m128 o3 = _mm_shuffle_ps(s2, d2, 0xDD);
  __m128 z0 = _mm_add_ps(e3, o3);
  __m128 z1 = _mm_sub_ps(e3, o3);

  e1 = _mm_shuffle_ps(c2, c3, 0x88);
  o1 = _mm_shuffle_ps(c2, c3, 0xDD);
  s1 = _mm_add_ps(e1, o1);
  d1 = _mm_sub_ps(e1, o1);
  e2 = _mm_shuffle_ps(s1, d1, 0x88);
  o2 = _mm_shuffle_ps(s1, d1, 0xDD);
  s2 = _mm_add_ps(e2, o2);
  d2 = _mm_sub_ps(e2, o2);
  e3 = _mm_shuffle_ps(s2, d2, 0x88);
  o3 = _mm_shuffle_ps(s2, d2, 0xDD);
  __m128 z2 = _mm_add_ps(e3, o3);
  __m128 z3 = _mm_sub_ps(e3, o3);

  _mm_storeu_ps(dst + 0, _mm_add_ps(z0, z2));
  _mm_storeu_ps(dst + 4, _mm_add_ps(z1, z3));
  _mm_storeu_ps(dst + 8, _mm_sub_ps(z0, z2));
  _mm_storeu_ps(dst + 12, _mm_sub_ps(z1, z3));
}

inline void fwht256_pass1(float *buf) {
  for (uint32_t r = 0; r < 256; r += 16) {
    fwht16_sse2(_mm_loadu_ps(buf + r + 0), _mm_loadu_ps(buf + r + 4),
                _mm_loadu_ps(buf + r + 8), _mm_loadu_ps(buf + r + 12),
                buf + r);
  }
}

inline void fwht256_signed_pass1(const float *src, const float *signs,
                                 float *dst) {
  for (uint32_t r = 0; r < 256; r += 16) {
    fwht16_sse2(
        _mm_mul_ps(_mm_loadu_ps(src + r + 0), _mm_loadu_ps(signs + r + 0)),
        _mm_mul_ps(_mm_loadu_ps(src + r + 4), _mm_loadu_ps(signs + r + 4)),
        _mm_mul_ps(_mm_loadu_ps(src + r + 8), _mm_loadu_ps(signs + r + 8)),
        _mm_mul_ps(_mm_loadu_ps(src + r + 12), _mm_loadu_ps(signs + r + 12)),
        dst + r);
  }
}

template <bool kTrackAmax>
inline float fwht256_pass2_scale(float *buf, float amax) {
  const __m128 vscale = _mm_set1_ps(0.0625f);
  const __m128 vabs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
  __m128 vamax = _mm_setzero_ps();
  for (uint32_t c = 0; c < 16; c += 4) {
    __m128 v0 = _mm_loadu_ps(buf + 0 * 16 + c);
    __m128 v1 = _mm_loadu_ps(buf + 1 * 16 + c);
    __m128 v2 = _mm_loadu_ps(buf + 2 * 16 + c);
    __m128 v3 = _mm_loadu_ps(buf + 3 * 16 + c);
    __m128 v4 = _mm_loadu_ps(buf + 4 * 16 + c);
    __m128 v5 = _mm_loadu_ps(buf + 5 * 16 + c);
    __m128 v6 = _mm_loadu_ps(buf + 6 * 16 + c);
    __m128 v7 = _mm_loadu_ps(buf + 7 * 16 + c);

    __m128 a0 = _mm_add_ps(v0, v1), a1 = _mm_sub_ps(v0, v1);
    __m128 a2 = _mm_add_ps(v2, v3), a3 = _mm_sub_ps(v2, v3);
    __m128 a4 = _mm_add_ps(v4, v5), a5 = _mm_sub_ps(v4, v5);
    __m128 a6 = _mm_add_ps(v6, v7), a7 = _mm_sub_ps(v6, v7);
    __m128 b0 = _mm_add_ps(a0, a2), b2 = _mm_sub_ps(a0, a2);
    __m128 b1 = _mm_add_ps(a1, a3), b3 = _mm_sub_ps(a1, a3);
    __m128 b4 = _mm_add_ps(a4, a6), b6 = _mm_sub_ps(a4, a6);
    __m128 b5 = _mm_add_ps(a5, a7), b7 = _mm_sub_ps(a5, a7);
    __m128 s0 = _mm_add_ps(b0, b4), s4 = _mm_sub_ps(b0, b4);
    __m128 s1 = _mm_add_ps(b1, b5), s5 = _mm_sub_ps(b1, b5);
    __m128 s2 = _mm_add_ps(b2, b6), s6 = _mm_sub_ps(b2, b6);
    __m128 s3 = _mm_add_ps(b3, b7), s7 = _mm_sub_ps(b3, b7);

    __m128 v8 = _mm_loadu_ps(buf + 8 * 16 + c);
    __m128 v9 = _mm_loadu_ps(buf + 9 * 16 + c);
    __m128 v10 = _mm_loadu_ps(buf + 10 * 16 + c);
    __m128 v11 = _mm_loadu_ps(buf + 11 * 16 + c);
    __m128 v12 = _mm_loadu_ps(buf + 12 * 16 + c);
    __m128 v13 = _mm_loadu_ps(buf + 13 * 16 + c);
    __m128 v14 = _mm_loadu_ps(buf + 14 * 16 + c);
    __m128 v15 = _mm_loadu_ps(buf + 15 * 16 + c);
    __m128 a8 = _mm_add_ps(v8, v9), a9 = _mm_sub_ps(v8, v9);
    __m128 a10 = _mm_add_ps(v10, v11), a11 = _mm_sub_ps(v10, v11);
    __m128 a12 = _mm_add_ps(v12, v13), a13 = _mm_sub_ps(v12, v13);
    __m128 a14 = _mm_add_ps(v14, v15), a15 = _mm_sub_ps(v14, v15);
    __m128 b8 = _mm_add_ps(a8, a10), b10 = _mm_sub_ps(a8, a10);
    __m128 b9 = _mm_add_ps(a9, a11), b11 = _mm_sub_ps(a9, a11);
    __m128 b12 = _mm_add_ps(a12, a14), b14 = _mm_sub_ps(a12, a14);
    __m128 b13 = _mm_add_ps(a13, a15), b15 = _mm_sub_ps(a13, a15);
    __m128 s8 = _mm_add_ps(b8, b12), s12 = _mm_sub_ps(b8, b12);
    __m128 s9 = _mm_add_ps(b9, b13), s13 = _mm_sub_ps(b9, b13);
    __m128 s10 = _mm_add_ps(b10, b14), s14 = _mm_sub_ps(b10, b14);
    __m128 s11 = _mm_add_ps(b11, b15), s15 = _mm_sub_ps(b11, b15);

    auto emit = [&](uint32_t row, __m128 x, __m128 y) {
      __m128 p = _mm_mul_ps(_mm_add_ps(x, y), vscale);
      __m128 m = _mm_mul_ps(_mm_sub_ps(x, y), vscale);
      _mm_storeu_ps(buf + row * 16 + c, p);
      _mm_storeu_ps(buf + (row + 8) * 16 + c, m);
      if constexpr (kTrackAmax) {
        vamax = _mm_max_ps(_mm_and_ps(p, vabs_mask), vamax);
        vamax = _mm_max_ps(_mm_and_ps(m, vabs_mask), vamax);
      }
    };
    emit(0, s0, s8);
    emit(1, s1, s9);
    emit(2, s2, s10);
    emit(3, s3, s11);
    emit(4, s4, s12);
    emit(5, s5, s13);
    emit(6, s6, s14);
    emit(7, s7, s15);
  }
  if constexpr (kTrackAmax) {
    const __m128 m2 = _mm_max_ps(vamax, _mm_movehl_ps(vamax, vamax));
    const __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    const float blk_amax = _mm_cvtss_f32(m1);
    if (blk_amax > amax) amax = blk_amax;
  }
  return amax;
}

inline void quantize_row_rne_i8(const float *rot, int8_t *out_row,
                                uint32_t cols, float inv_scale) {
  const __m128 vinv = _mm_set1_ps(inv_scale);
  const __m128i vabs_mask = _mm_set1_epi32(0x7fffffff);
  const __m128i vinf = _mm_set1_epi32(0x7f800000);
  const __m128 vlo = _mm_set1_ps(-127.0f);
  const __m128 vhi = _mm_set1_ps(127.0f);
#if !defined(__SSE4_1__)
  const __m128 vhalf = _mm_set1_ps(0.5f);
  const __m128i vone = _mm_set1_epi32(1);
#endif
  auto quant4 = [&](const float *p) -> __m128i {
    const __m128 vx = _mm_mul_ps(_mm_loadu_ps(p), vinv);
    const __m128i vabs_i = _mm_and_si128(_mm_castps_si128(vx), vabs_mask);
    const __m128i vfin = _mm_cmpgt_epi32(vinf, vabs_i);
    const __m128 vz = _mm_and_ps(vx, _mm_castsi128_ps(vfin));
    const __m128 vc = _mm_min_ps(_mm_max_ps(vz, vlo), vhi);
#if defined(__SSE4_1__)
    const __m128 vr =
        _mm_round_ps(vc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm_cvttps_epi32(vr);
#else
    // Rounding-mode-independent SSE2 RNE: |vc| in [0, 127], so |vc| - trunc(|vc|)
    // is exact by Sterbenz's Lemma under every MXCSR rounding mode.
    const __m128 vabs = _mm_and_ps(vc, _mm_castsi128_ps(vabs_mask));
    const __m128i vq = _mm_cvttps_epi32(vabs);
    const __m128 vrem = _mm_sub_ps(vabs, _mm_cvtepi32_ps(vq));
    const __m128i vgt = _mm_castps_si128(_mm_cmpgt_ps(vrem, vhalf));
    const __m128i veq = _mm_castps_si128(_mm_cmpeq_ps(vrem, vhalf));
    const __m128i vodd = _mm_cmpeq_epi32(_mm_and_si128(vq, vone), vone);
    const __m128i vinc = _mm_or_si128(vgt, _mm_and_si128(veq, vodd));
    // True comparison lanes are all ones (-1), so subtraction adds one.
    const __m128i vmag = _mm_sub_epi32(vq, vinc);
    const __m128i vneg = _mm_srai_epi32(_mm_castps_si128(vc), 31);
    return _mm_sub_epi32(_mm_xor_si128(vmag, vneg), vneg);
#endif
  };
  for (uint32_t c = 0; c < cols; c += 16) {
    const __m128i i0 = quant4(rot + c + 0);
    const __m128i i1 = quant4(rot + c + 4);
    const __m128i i2 = quant4(rot + c + 8);
    const __m128i i3 = quant4(rot + c + 12);
    const __m128i p01 = _mm_packs_epi32(i0, i1);
    const __m128i p23 = _mm_packs_epi32(i2, i3);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out_row + c),
                     _mm_packs_epi16(p01, p23));
  }
}

#else

inline void fwht16_scalar(float x0, float x1, float x2, float x3, float x4,
                          float x5, float x6, float x7, float x8, float x9,
                          float x10, float x11, float x12, float x13, float x14,
                          float x15, float *dst) {
  // Stage 1 (half=1)
  float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
  float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
  float a8 = x8 + x9, a9 = x8 - x9, a10 = x10 + x11, a11 = x10 - x11;
  float a12 = x12 + x13, a13 = x12 - x13, a14 = x14 + x15, a15 = x14 - x15;
  // Stage 2 (half=2)
  float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  float b8 = a8 + a10, b10 = a8 - a10, b9 = a9 + a11, b11 = a9 - a11;
  float b12 = a12 + a14, b14 = a12 - a14, b13 = a13 + a15, b15 = a13 - a15;
  // Stage 3 (half=4)
  float c0 = b0 + b4, c4 = b0 - b4, c1 = b1 + b5, c5 = b1 - b5;
  float c2 = b2 + b6, c6 = b2 - b6, c3 = b3 + b7, c7 = b3 - b7;
  float c8 = b8 + b12, c12 = b8 - b12, c9 = b9 + b13, c13 = b9 - b13;
  float c10 = b10 + b14, c14 = b10 - b14, c11 = b11 + b15, c15 = b11 - b15;
  // Stage 4 (half=8)
  dst[0] = c0 + c8;   dst[8] = c0 - c8;
  dst[1] = c1 + c9;   dst[9] = c1 - c9;
  dst[2] = c2 + c10;  dst[10] = c2 - c10;
  dst[3] = c3 + c11;  dst[11] = c3 - c11;
  dst[4] = c4 + c12;  dst[12] = c4 - c12;
  dst[5] = c5 + c13;  dst[13] = c5 - c13;
  dst[6] = c6 + c14;  dst[14] = c6 - c14;
  dst[7] = c7 + c15;  dst[15] = c7 - c15;
}

inline void fwht256_pass1(float *buf) {
  for (uint32_t r = 0; r < 256; r += 16) {
    float *p = buf + r;
    fwht16_scalar(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                  p[10], p[11], p[12], p[13], p[14], p[15], p);
  }
}

inline void fwht256_signed_pass1(const float *src, const float *signs,
                                 float *dst) {
  for (uint32_t r = 0; r < 256; r += 16) {
    const float *s = src + r;
    const float *g = signs + r;
    fwht16_scalar(s[0] * g[0], s[1] * g[1], s[2] * g[2], s[3] * g[3],
                  s[4] * g[4], s[5] * g[5], s[6] * g[6], s[7] * g[7],
                  s[8] * g[8], s[9] * g[9], s[10] * g[10], s[11] * g[11],
                  s[12] * g[12], s[13] * g[13], s[14] * g[14], s[15] * g[15],
                  dst + r);
  }
}

template <bool kTrackAmax>
inline float fwht256_pass2_scale(float *buf, float amax) {
  for (uint32_t c = 0; c < 16; ++c) {
    float v0 = buf[0 * 16 + c], v1 = buf[1 * 16 + c];
    float v2 = buf[2 * 16 + c], v3 = buf[3 * 16 + c];
    float v4 = buf[4 * 16 + c], v5 = buf[5 * 16 + c];
    float v6 = buf[6 * 16 + c], v7 = buf[7 * 16 + c];
    float v8 = buf[8 * 16 + c], v9 = buf[9 * 16 + c];
    float v10 = buf[10 * 16 + c], v11 = buf[11 * 16 + c];
    float v12 = buf[12 * 16 + c], v13 = buf[13 * 16 + c];
    float v14 = buf[14 * 16 + c], v15 = buf[15 * 16 + c];

    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
    float a8 = v8 + v9, a9 = v8 - v9, a10 = v10 + v11, a11 = v10 - v11;
    float a12 = v12 + v13, a13 = v12 - v13, a14 = v14 + v15, a15 = v14 - v15;

    float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
    float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
    float b8 = a8 + a10, b10 = a8 - a10, b9 = a9 + a11, b11 = a9 - a11;
    float b12 = a12 + a14, b14 = a12 - a14, b13 = a13 + a15, b15 = a13 - a15;

    float s0 = b0 + b4, s4 = b0 - b4, s1 = b1 + b5, s5 = b1 - b5;
    float s2 = b2 + b6, s6 = b2 - b6, s3 = b3 + b7, s7 = b3 - b7;
    float s8 = b8 + b12, s12 = b8 - b12, s9 = b9 + b13, s13 = b9 - b13;
    float s10 = b10 + b14, s14 = b10 - b14, s11 = b11 + b15, s15 = b11 - b15;

    auto emit = [&](uint32_t row, float x, float y) {
      float p = (x + y) * 0.0625f;
      float m = (x - y) * 0.0625f;
      buf[row * 16 + c] = p;
      buf[(row + 8) * 16 + c] = m;
      if constexpr (kTrackAmax) {
        float ap = std::fabs(p);
        float am = std::fabs(m);
        if (ap > amax) amax = ap;
        if (am > amax) amax = am;
      }
    };
    emit(0, s0, s8);
    emit(1, s1, s9);
    emit(2, s2, s10);
    emit(3, s3, s11);
    emit(4, s4, s12);
    emit(5, s5, s13);
    emit(6, s6, s14);
    emit(7, s7, s15);
  }
  return amax;
}

inline void quantize_row_rne_i8(const float *rot, int8_t *out_row,
                                uint32_t cols, float inv_scale) {
  for (uint32_t c = 0; c < cols; ++c) {
    out_row[c] = round_to_nearest_even_i8(rot[c] * inv_scale);
  }
}

#endif

} // namespace detail

// quant.zig:398-414 fwht256InPlace: radix-2 butterfly then *= 1/sqrt(256) = 0.0625.
inline void fwht256_in_place(float *buf) {
  detail::fwht256_pass1(buf);
  detail::fwht256_pass2_scale<false>(buf, 0.0f);
}

// quant.zig:416-422 rotateHint8BlockForward: sign-hash multiply, then FWHT.
// quant.zig:418 hashes the ABSOLUTE column (@intCast(col_base + j)), matching
// int8_kernels.zig:196 and the act-side rademacher_bit(col_base + i) rotation;
// a block-local index breaks the rotation pairing in every block >= 1.
inline void rotate_hint8_block_forward(const float *src, float *dst,
                                       uint32_t col_base, uint32_t seed) {
  alignas(32) float signs[256];
  for (uint32_t c = 0; c < 256; ++c) {
    signs[c] = hint8_hadamard_sign(col_base + c, seed);
  }
  detail::fwht256_signed_pass1(src + col_base, signs, dst);
  detail::fwht256_pass2_scale<false>(dst, 0.0f);
}

// quant.zig:490-537 packHint8PcCpu tail. Returns [rows*cols] i8
// row-major then [rows] f32 LE scales.
inline void pack_hint8_pc(const float *src, uint32_t rows, uint32_t cols,
                          uint32_t seed, std::vector<int8_t> &out_i8,
                          std::vector<float> &out_scales) {
  // quant.zig validateHint8Dims (error.InvalidShape): without this the
  // block loop writes past the rotation buffer on widths like
  // Inkling-2-Mini's 1152-col MoE down-proj.
  if (rows == 0 || cols == 0 || cols % 256 != 0)
    throw std::runtime_error("[omarchy] hint8 cols must be a positive multiple of 256");
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  out_i8.resize(total);
  out_scales.resize(rows);

  // Hoist the column-only sign hash outside the row loop: O(cols) instead of
  // O(rows * cols) hashes.
  std::vector<float> signs(cols);
  for (uint32_t c = 0; c < cols; ++c) {
    signs[c] = hint8_hadamard_sign(c, seed);
  }

  std::vector<float> rot(cols);
  for (uint32_t r = 0; r < rows; ++r) {
    const float *src_row = src + static_cast<size_t>(r) * cols;
    int8_t *out_row = out_i8.data() + static_cast<size_t>(r) * cols;
    float amax = 0.0f;
    for (uint32_t g = 0; g < cols; g += 256) {
      detail::fwht256_signed_pass1(src_row + g, signs.data() + g,
                                   rot.data() + g);
      amax = detail::fwht256_pass2_scale<true>(rot.data() + g, amax);
    }
    const bool positive = amax > 0.0f && std::isfinite(amax);
    const float scale = positive ? amax / 127.0f : 0.0f;
    out_scales[r] = scale;
    if (!positive) {
      std::memset(out_row, 0, cols);
    } else {
      const float inv_scale = 127.0f / std::max(amax, kHint8ScaleFloor);
      detail::quantize_row_rne_i8(rot.data(), out_row, cols, inv_scale);
    }
  }
}

} // namespace mlx::core::omarchy
