// Standalone correctness+timing driver for the fp-mode paths in sme_qmm.cpp.
// Compares fp_qmm_t_sme_bf16 vs a float scalar reference over the fp
// transposed layout (mxfp4 g32/e8m0, nvfp4 g16/e4m3, mxfp8 g32/e8m0).
#include "mlx/backend/cpu/sme/sme_qmm.h"
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <initializer_list>

using mlx::core::cpu::sme::fp_qmm_t_sme_bf16;
using mlx::core::cpu::sme::qmm_sme_available;
using mlx::core::cpu::sme::qmm_sme_lutv2_available;

static const float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// mirrors detail::FromFP8 (e4m3 -> float)
static float from_fp8(uint8_t s) {
  uint16_t v = s & 0x7f;
  uint16_t u = (uint16_t)(
      (v << 7) | (((v + 1) >> 7) << 14) | ((uint16_t)(s & 0x80) << 8));
  __fp16 h;
  memcpy(&h, &u, sizeof(h));
  return (float)h * 256.0f;
}

// mirrors dequantize_scale: g16 -> e4m3, else e8m0
static float scale_decode(uint8_t s, int gs) {
  if (gs == 16) {
    return from_fp8(s);
  }
  uint16_t bits = (s == 0) ? (uint16_t)0x40 : (uint16_t)(s << 7);
  __bf16 f;
  memcpy(&f, &bits, sizeof(f));
  return (float)f;
}

// scalar reference in float: sum += scale * (x . dequant(group))
static void ref_fp_qmm_t(
    float* out, const __bf16* x, const uint32_t* w, const uint8_t* scales,
    int M, int N, int K, int gs, int bits) {
  int groups = K / gs;
  int row_bytes = (bits == 4) ? K / 2 : K;
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      const uint8_t* wrow = (const uint8_t*)w + (size_t)n * row_bytes;
      float sum = 0.f;
      for (int g = 0; g < groups; g++) {
        float s = scale_decode(scales[(size_t)n * groups + g], gs);
        float gsum = 0.f;
        for (int t = 0; t < gs; t++) {
          int k = g * gs + t;
          float wv;
          if (bits == 4) {
            uint8_t byte = wrow[k >> 1];
            wv = kFp4Lut[(k & 1) ? (byte >> 4) : (byte & 0x0f)];
          } else {
            wv = from_fp8(wrow[k]);
          }
          gsum += (float)x[(size_t)m * K + k] * wv;
        }
        sum += s * gsum;
      }
      out[(size_t)m * N + n] = sum;
    }
}

static int run_case(int M, int gs, int bits) {
  int N = 256, K = 512;
  int groups = K / gs;
  int row_bytes = (bits == 4) ? K / 2 : K;
  auto* x = new __bf16[(size_t)M * K];
  auto* w = new uint8_t[(size_t)N * row_bytes];
  auto* s = new uint8_t[(size_t)N * groups];
  auto* out = new __bf16[(size_t)M * N];
  auto* ref = new float[(size_t)M * N];
  srand(42 + bits * 100 + gs);
  for (size_t i = 0; i < (size_t)M * K; i++)
    x[i] = (__bf16)((rand() % 17 - 8) * 0.125f);
  for (size_t i = 0; i < (size_t)N * row_bytes; i++) {
    uint8_t b = (uint8_t)(rand() * 2654435761u + 0x9e3779b9u);
    // e4m3 NaN encodings 0x7f/0xff break the parity compare (fabsf(NaN) is
    // NaN, not an error magnitude) — the nonfinite case below covers them.
    if (bits == 8 && (b & 0x7f) == 0x7f)
      b ^= 1;
    w[i] = b;
  }
  for (size_t i = 0; i < (size_t)N * groups; i++) {
    // scales near 1.0: e4m3 0x34..0x3c (0.5..1.75), e8m0 125..129 (2^-2..4)
    s[i] = (gs == 16) ? (uint8_t)(0x34 + rand() % 9)
                      : (uint8_t)(125 + rand() % 5);
  }
  ref_fp_qmm_t(ref, x, (const uint32_t*)w, s, M, N, K, gs, bits);
  bool ok = fp_qmm_t_sme_bf16(out, x, (const uint32_t*)w, s, M, N, K, gs, bits);
  float maxe = 0;
  for (size_t i = 0; i < (size_t)M * N; i++) {
    // !(d <= maxe) propagates NaN: a NaN/inf output or reference never
    // slips through fmaxf's NaN-dropping rule.
    float d =
        fabsf((float)out[i] - ref[i]) - 0.02f * fabsf(ref[i]);
    if (!(d <= maxe))
      maxe = d;
  }
  printf(
      "bits=%d g=%-3d M=%-3d handled=%d maxerr=%.5f %s\n", bits, gs, M, ok,
      maxe, (ok && maxe < 0.5f) ? "PASS" : "FAIL");
  int bad = !ok || !(maxe < 0.5f);
  delete[] x;
  delete[] w;
  delete[] s;
  delete[] out;
  delete[] ref;
  return bad;
}

// Nonfinite propagation: e4m3 NaN encodings (0x7f/0xff) must reach the
// output, matching the scalar reference element-for-element. Odd rows get
// a NaN byte in every group; even rows stay finite as a positive control.
static int run_nonfinite_case(int bits, int M) {
  int N = 64, K = 512, gs = 32;
  int groups = K / gs;
  int row_bytes = K;
  auto* x = new __bf16[(size_t)M * K];
  auto* w = new uint8_t[(size_t)N * row_bytes];
  auto* s = new uint8_t[(size_t)N * groups];
  auto* out = new __bf16[(size_t)M * N];
  auto* ref = new float[(size_t)M * N];
  srand(7);
  for (size_t i = 0; i < (size_t)M * K; i++)
    x[i] = (__bf16)((rand() % 9 - 4) * 0.25f);
  for (int n = 0; n < N; n++)
    for (int k = 0; k < row_bytes; k++) {
      uint8_t b = (uint8_t)(0x30 + rand() % 64);
      if ((b & 0x7f) == 0x7f)
        b ^= 1;
      w[(size_t)n * row_bytes + k] = b;
    }
  for (int n = 0; n < N; n += 2)
    for (int g = 0; g < groups; g++)
      w[(size_t)n * row_bytes + (size_t)g * gs] = (n & 4) ? 0xff : 0x7f;
  for (size_t i = 0; i < (size_t)N * groups; i++)
    s[i] = 127;
  ref_fp_qmm_t(ref, x, (const uint32_t*)w, s, M, N, K, gs, bits);
  bool ok = fp_qmm_t_sme_bf16(out, x, (const uint32_t*)w, s, M, N, K, gs, bits);
  int bad = !ok;
  int nf_match = 0;
  for (size_t i = 0; i < (size_t)M * N; i++) {
    bool ref_nf = !std::isfinite(ref[i]);
    bool got_nf = !std::isfinite((float)out[i]);
    if (ref_nf != got_nf)
      bad++;
    else if (ref_nf)
      nf_match++;
    else if (fabsf((float)out[i] - ref[i]) > 0.02f * fabsf(ref[i]) + 0.5f)
      bad++;
  }
  printf(
      "nonfinite bits=%d M=%-3d handled=%d nan-rows-matched=%d %s\n", bits, M,
      ok, nf_match, bad ? "FAIL" : "PASS");
  delete[] x;
  delete[] w;
  delete[] s;
  delete[] out;
  delete[] ref;
  return bad;
}

// High e8m0 exponents (s >= 248): scale*256 overflows f32 to inf under a
// premature fold, while the true element scale*e4m3 stays finite for small
// weights. Exercises the GEMV scale-apply ordering fix.
static int run_hi_scale_case() {
  int M = 1, N = 32, K = 512, gs = 32;
  int groups = K / gs;
  auto* x = new __bf16[(size_t)M * K];
  auto* w = new uint8_t[(size_t)N * K];
  auto* s = new uint8_t[(size_t)N * groups];
  auto* out = new __bf16[(size_t)M * N];
  auto* ref = new float[(size_t)M * N];
  srand(11);
  for (size_t i = 0; i < (size_t)M * K; i++)
    x[i] = (__bf16)((rand() % 9 - 4) * 0.25f);
  for (size_t i = 0; i < (size_t)N * K; i++)
    w[i] = (uint8_t)(0x08 + rand() % 3);  // e4m3 ~0.06..0.08
  for (size_t i = 0; i < (size_t)N * groups; i++)
    s[i] = (uint8_t)(248 + rand() % 3);   // e8m0 2^121..2^123
  ref_fp_qmm_t(ref, x, (const uint32_t*)w, s, 1, N, K, gs, 8);
  bool ok = fp_qmm_t_sme_bf16(out, x, (const uint32_t*)w, s, 1, N, K, gs, 8);
  float maxe = 0;
  for (int i = 0; i < N; i++) {
    float d = fabsf((float)out[i] - ref[i]) - 0.02f * fabsf(ref[i]);
    if (!(d <= maxe))
      maxe = d;
  }
  printf(
      "hi-scale bits=8 g=32 M=1 handled=%d maxerr=%.5f %s\n", ok, maxe,
      (ok && maxe < 0.5f) ? "PASS" : "FAIL");
  int bad = !ok || !(maxe < 0.5f);
  delete[] x;
  delete[] w;
  delete[] s;
  delete[] out;
  delete[] ref;
  return bad;
}

// decode-shape timing: M rows x N=3072 x K=3072
static void time_case(int M, int gs, int bits, int iters) {
  int N = 3072, K = 3072;
  int groups = K / gs;
  int row_bytes = (bits == 4) ? K / 2 : K;
  auto* x = new __bf16[(size_t)M * K];
  auto* w = new uint8_t[(size_t)N * row_bytes];
  auto* s = new uint8_t[(size_t)N * groups];
  auto* o = new __bf16[(size_t)M * N];
  for (size_t i = 0; i < (size_t)M * K; i++) x[i] = (__bf16)0.01f;
  for (size_t i = 0; i < (size_t)N * row_bytes; i++)
    w[i] = (uint8_t)i * 2654435761u;
  for (size_t i = 0; i < (size_t)N * groups; i++)
    s[i] = (gs == 16) ? (uint8_t)0x38 : (uint8_t)127;
  for (int i = 0; i < 3; i++)
    fp_qmm_t_sme_bf16(o, x, (const uint32_t*)w, s, M, N, K, gs, bits);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; i++)
    fp_qmm_t_sme_bf16(o, x, (const uint32_t*)w, s, M, N, K, gs, bits);
  auto t1 = std::chrono::steady_clock::now();
  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() /
      iters;
  double gflops = 2.0 * M * N * K / (us * 1e3);
  printf(
      "bits=%d g=%-3d M=%-3d N=%d K=%d  %.1f us  %.1f GFLOP/s\n", bits, gs, M,
      N, K, us, gflops);
  delete[] x;
  delete[] w;
  delete[] s;
  delete[] o;
}

int main() {
  printf("sme=%d lutv2=%d\n", qmm_sme_available(), qmm_sme_lutv2_available());
  if (!qmm_sme_available()) return 0;
  int bad = 0;
  for (int M : {1, 4, 16, 17, 64})
    for (int gs : {16, 32})
      bad += run_case(M, gs, 4);
  for (int M : {1, 4, 16, 17, 64})
    bad += run_case(M, 32, 8);
  for (int M : {1, 2, 17})
    bad += run_nonfinite_case(8, M);
  bad += run_hi_scale_case();
  printf("correctness: %s\n", bad ? "FAIL" : "PASS");
  if (bad) return 1;
  // decode GEMV + prefill GEMM shapes
  time_case(1, 32, 4, 200);
  time_case(1, 16, 4, 200);
  time_case(1, 32, 8, 200);
  time_case(64, 32, 4, 30);
  time_case(64, 16, 4, 30);
  time_case(64, 32, 8, 30);
  return 0;
}
