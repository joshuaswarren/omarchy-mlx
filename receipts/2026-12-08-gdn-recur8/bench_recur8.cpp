// Isolated gated_delta_update prefill micro-bench for the recur8 ABBA.
// Same operand shapes as test_gdn_maskless_correctness.cpp: B=1, scalar
// f32 g [1,T,Hv], bf16 q/k/v/beta, f32 h0 [1,Hv,128,128] - the maskless
// scalar-g contract the recur32/recur8 route requires.
//
//   bench_recur8 T Hv iters
//
// Arm selection is external: MLX_OMARCHY_GDN_RECUR32=1 plus
// MLX_OMARCHY_GDN_RECUR8=0 (recur32) or =1/unset (recur8). Prints one
// line: T, Hv, iters, total_ms, ms_per_call. Set
// MLX_OMARCHY_TRACE_DISPATCH=1 to see the kernel name per dispatch.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

int main(int argc, char** argv) {
  const int T = argc > 1 ? std::atoi(argv[1]) : 512;
  const int Hv = argc > 2 ? std::atoi(argv[2]) : 16;
  const int iters = argc > 3 ? std::atoi(argv[3]) : 10;
  const int kD = 128;
  set_default_device(Device::gpu);
  Stream stream = new_stream(Device::gpu);

  auto fill = [](size_t n, uint32_t seed) {
    std::vector<float> out(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
      x = x * 1664525u + 1013904223u;
      out[i] = 0.25f * (static_cast<int>(x >> 9) / 8388608.0f - 1.0f);
    }
    return out;
  };

  const size_t th = static_cast<size_t>(T) * Hv;
  auto q_data = fill(th * kD, 0x1a2b3c4du + T);
  auto k_data = fill(th * kD, 0x5e6f7a8bu + T);
  auto v_data = fill(th * kD, 0x9c0d1e2fu + T);
  auto g_data = fill(th, 0x31415926u + T);
  for (float& g : g_data) g = 0.92f + std::abs(g);
  auto beta_data = fill(th, 0x27182818u + T);
  auto h0_data = fill(static_cast<size_t>(Hv) * kD * kD, 0xfeed5678u + T);

  array q = astype(array(q_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array k = astype(array(k_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array v = astype(array(v_data.begin(), Shape{1, T, Hv, kD}, float32), bfloat16, stream);
  array g = array(g_data.begin(), Shape{1, T, Hv}, float32);
  array beta = astype(array(beta_data.begin(), Shape{1, T, Hv}, float32), bfloat16, stream);
  array h0 = array(h0_data.begin(), Shape{1, Hv, kD, kD}, float32);
  q.eval(); k.eval(); v.eval(); g.eval(); beta.eval(); h0.eval();
  omarchy::get_command_encoder(stream).synchronize("gdn_bench_inputs");

  // Warm-up: three full calls so pipelines and buffers are resident.
  for (int i = 0; i < 3; ++i) {
    auto out = fast::gated_delta_update(q, k, v, g, beta, h0, std::nullopt, stream);
    out[0].eval(); out[1].eval();
    omarchy::get_command_encoder(stream).synchronize("gdn_bench_warmup");
  }

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    auto out = fast::gated_delta_update(q, k, v, g, beta, h0, std::nullopt, stream);
    out[0].eval(); out[1].eval();
    omarchy::get_command_encoder(stream).synchronize("gdn_bench_iter");
  }
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("T=%d Hv=%d iters=%d total_ms=%.3f ms_per_call=%.4f\n",
      T, Hv, iters, ms, ms / iters);
  return 0;
}
