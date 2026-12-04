// Standalone correctness+timing driver for sme_qmm.cpp on the m5max host.
// Compares qmm_t_sme_bf16 vs scalar reference over q4 transposed layout.
// Same as the m6 harness plus an M=16 scratch-GEMV timing line.
#include "mlx/backend/cpu/sme/sme_qmm.h"
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <initializer_list>

using mlx::core::cpu::sme::qmm_t_sme_bf16;
using mlx::core::cpu::sme::qmm_sme_available;
using mlx::core::cpu::sme::qmm_sme_lutv2_available;

// scalar reference in float
static void ref_qmm_t(float* out, const __bf16* x, const uint32_t* w,
                      const __bf16* scales, const __bf16* biases,
                      int M, int N, int K, int gs) {
  int groups = K / gs;
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      const uint8_t* wrow = (const uint8_t*)w + (size_t)n * (K / 2);
      float acc = 0.f;
      for (int k = 0; k < K; k++) {
        int g = k / gs;
        uint8_t byte = wrow[k >> 1];
        uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0x0f);
        float wv = nib * (float)scales[(size_t)n * groups + g] +
                   (float)biases[(size_t)n * groups + g];
        acc += (float)x[(size_t)m * K + k] * wv;
      }
      out[(size_t)m * N + n] = acc;
    }
}

int main() {
  printf("sme=%d lutv2=%d\n", qmm_sme_available(), qmm_sme_lutv2_available());
  if (!qmm_sme_available()) return 0;

  for (int Mv : {1, 4, 16, 17, 64}) { int M = Mv;
    for (int gs_run = 0; gs_run < 2; gs_run++) {
    int N = 256, K = 512, gs = gs_run ? 128 : 64;
    int groups = K / gs;
    auto* x = new __bf16[(size_t)M * K];
    auto* w = new uint32_t[(size_t)N * K / 8];
    auto* s = new __bf16[(size_t)N * groups];
    auto* b = new __bf16[(size_t)N * groups];
    auto* out = new __bf16[(size_t)M * N];
    auto* ref = new float[(size_t)M * N];
    srand(42);
    for (size_t i = 0; i < (size_t)M * K; i++)
      x[i] = (__bf16)((rand() % 17 - 8) * 0.125f);
    for (size_t i = 0; i < (size_t)N * K / 8; i++)
      w[i] = (uint32_t)rand() * 2654435761u + 0x9e3779b9u;
    for (size_t i = 0; i < (size_t)N * groups; i++) {
      s[i] = (__bf16)(0.002f + (rand() % 7) * 0.001f);
      b[i] = (__bf16)((rand() % 9 - 4) * 0.02f);
    }
    ref_qmm_t(ref, x, w, s, b, M, N, K, gs);
    bool ok = qmm_t_sme_bf16(out, x, w, s, b, M, N, K, gs);
    float maxe = 0;
    for (size_t i = 0; i < (size_t)M * N; i++)
      maxe = fmaxf(maxe, fabsf((float)out[i] - ref[i]));
    printf("M=%-3d g=%-3d handled=%d maxerr=%.5f %s\n", M, gs, ok, maxe,
           (ok && maxe < 0.5f) ? "PASS" : "FAIL");

    // timing: decode shape M=1 N=3072 K=3072
    if (gs_run) continue;
    if (M == 16) {
      int N1 = 3072, K1 = 3072;
      auto* x1 = new __bf16[(size_t)M * K1];
      auto* w1 = new uint32_t[(size_t)N1 * K1 / 8];
      auto* s1 = new __bf16[(size_t)N1 * (K1 / 64)];
      auto* b1 = new __bf16[(size_t)N1 * (K1 / 64)];
      auto* o1 = new __bf16[(size_t)M * N1];
      for (size_t i = 0; i < (size_t)M * K1; i++) x1[i] = (__bf16)0.01f;
      for (size_t i = 0; i < (size_t)N1 * K1 / 8; i++) w1[i] = (uint32_t)i * 2654435761u;
      for (size_t i = 0; i < (size_t)N1 * (K1/64); i++) { s1[i] = (__bf16)0.003f; b1[i] = (__bf16)0.0f; }
      for (int i = 0; i < 2; i++) qmm_t_sme_bf16(o1, x1, w1, s1, b1, M, N1, K1, 64);
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 5; i++) qmm_t_sme_bf16(o1, x1, w1, s1, b1, M, N1, K1, 64);
      double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count() / 5;
      printf("gemv M=16 %dx%d q4: %.3f ms  %.1f GFLOP/s\n", N1, K1, ms,
             2.0 * M * N1 * K1 / ms / 1e6);
      delete[] x1; delete[] w1; delete[] s1; delete[] b1; delete[] o1;
    }
    if (M == 64) {
      int N2 = 512, K2 = 512;
      auto* x2 = new __bf16[(size_t)M * K2];
      auto* w2 = new uint32_t[(size_t)N2 * K2 / 8];
      auto* s2 = new __bf16[(size_t)N2 * (K2 / 64)];
      auto* b2 = new __bf16[(size_t)N2 * (K2 / 64)];
      auto* o2 = new __bf16[(size_t)M * N2];
      for (size_t i = 0; i < (size_t)M * K2; i++) x2[i] = (__bf16)0.01f;
      for (size_t i = 0; i < (size_t)N2 * K2 / 8; i++) w2[i] = (uint32_t)i * 2654435761u;
      for (size_t i = 0; i < (size_t)N2 * (K2/64); i++) { s2[i] = (__bf16)0.003f; b2[i] = (__bf16)0.0f; }
      for (int i = 0; i < 3; i++) qmm_t_sme_bf16(o2, x2, w2, s2, b2, M, N2, K2, 64);
      auto t0 = std::chrono::steady_clock::now();
      int it = 20;
      for (int i = 0; i < it; i++) qmm_t_sme_bf16(o2, x2, w2, s2, b2, M, N2, K2, 64);
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / it;
      printf("mopa-gemm %dx512x512 q4: %.3f ms  %.1f GFLOP/s\n", M, ms,
             2.0 * M * N2 * K2 / (ms * 1e6));
      delete[] x2; delete[] w2; delete[] s2; delete[] b2; delete[] o2;
    }
    if (M == 1) {
      int N2 = 3072, K2 = 3072, g2 = K2 / 64;
      auto* x2 = new __bf16[(size_t)K2];
      auto* w2 = new uint32_t[(size_t)N2 * K2 / 8];
      auto* s2 = new __bf16[(size_t)N2 * g2];
      auto* b2 = new __bf16[(size_t)N2 * g2];
      auto* o2 = new __bf16[(size_t)N2];
      auto* r2 = new float[(size_t)N2];
      for (size_t i = 0; i < (size_t)K2; i++) x2[i] = (__bf16)0.01f;
      for (size_t i = 0; i < (size_t)N2 * K2 / 8; i++) w2[i] = (uint32_t)i * 2654435761u;
      for (size_t i = 0; i < (size_t)N2 * g2; i++) { s2[i] = (__bf16)0.003f; b2[i] = (__bf16)0.0f; }
      // warm + timed
      for (int i = 0; i < 5; i++) qmm_t_sme_bf16(o2, x2, w2, s2, b2, 1, N2, K2, 64);
      auto t0 = std::chrono::steady_clock::now();
      int it = 100;
      for (int i = 0; i < it; i++) qmm_t_sme_bf16(o2, x2, w2, s2, b2, 1, N2, K2, 64);
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / it;
      double gflop = 2.0 * N2 * K2 / (ms * 1e6);
      printf("gemv 3072x3072 q4: %.3f ms  %.1f GFLOP/s\n", ms, gflop);
      // scalar reference baseline, single rep
      auto t2 = std::chrono::steady_clock::now();
      ref_qmm_t(r2, x2, w2, s2, b2, 1, N2, K2, 64);
      auto t3 = std::chrono::steady_clock::now();
      double ms2 = std::chrono::duration<double, std::milli>(t3 - t2).count();
      volatile float sink = r2[N2 - 1] + r2[12345];
      (void)sink;
      printf("scalar ref 3072x3072 q4: %.1f ms  %.3f GFLOP/s\n", ms2,
             2.0 * N2 * K2 / (ms2 * 1e6));
      delete[] x2; delete[] w2; delete[] s2; delete[] b2; delete[] o2; delete[] r2;
    }
    delete[] x; delete[] w; delete[] s; delete[] b; delete[] out; delete[] ref;
    }
  }
  return 0;
}
