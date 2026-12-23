// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Grid-coverage parity + occupancy timing for the tiled GDN decode kernel
// (shaders/gated_delta_decode.comp). The kernel covers Dv rows with
// Dv / ROWS workgroups; if the host-side dispatch constant disagrees with
// the shader's ROWS, the upper half of the state's row dimension is never
// read or written and the committed output diverges from the serial
// reference. This test pins the full state tensor against a CPU serial
// reference on random inputs, so a stale dispatch count cannot pass, and
// prints the per-call decode time so the occupancy change is measurable.
//
// Runs on any Vulkan 1.3 device (llvmpipe included); the tiled route is
// forced with MLX_OMARCHY_GDN_DECODE_TILE=1.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <chrono>
#include <cstdlib>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

constexpr int kB = 1;
constexpr int kHk = 16;
constexpr int kHv = 32;
constexpr int kD = 128;  // Dk == Dv == 128: the dispatch-gated geometry.

// The serial gated-delta recurrence the kernel must match bit-for-bit
// (after the kernel's own fma contract): per head, per state row r,
//   kv_r   = sum_i state[i][r] * k[i] * g
//   delta  = (v[r] - kv_r) * beta
//   ns_i   = state[i][r] * g + delta * k[i]
//   out_r += ns_i * q[i]  (summed over i)
//   state[i][r] = ns_i
void serial_reference(const std::vector<float>& q,
                      const std::vector<float>& k,
                      const std::vector<float>& v,
                      const std::vector<float>& gates,
                      const std::vector<float>& beta,
                      std::vector<float>& state,
                      std::vector<float>& out) {
  for (int h = 0; h < kHv; ++h) {
    const float g = gates[h];
    const float beta_h = beta[h];
    const float* kh = &k[static_cast<size_t>(h % kHk) * kD];
    const float* qh = &q[static_cast<size_t>(h % kHk) * kD];
    for (int r = 0; r < kD; ++r) {
      float kv = 0.0f;
      for (int i = 0; i < kD; ++i) {
        kv += state[(static_cast<size_t>(h) * kD + i) * kD + r] * kh[i] * g;
      }
      const float delta = (v[r] - kv) * beta_h;
      float o = 0.0f;
      for (int i = 0; i < kD; ++i) {
        float ns = state[(static_cast<size_t>(h) * kD + i) * kD + r] * g +
                   delta * kh[i];
        state[(static_cast<size_t>(h) * kD + i) * kD + r] = ns;
        o += ns * qh[i];
      }
      out[static_cast<size_t>(h) * kD + r] = o;
    }
  }
}

}  // namespace

TEST_CASE("tiled gdn decode covers every state row") {
  setenv("MLX_OMARCHY_GDN_DECODE_TILE", "1", 1);

  random::seed(1234);

  array q = multiply(random::normal({kB, 1, kHk, kD}, float32), array(0.2f));
  array k = multiply(random::normal({kB, 1, kHk, kD}, float32), array(0.2f));
  array v = multiply(random::normal({kB, 1, kHv, kD}, float32), array(0.2f));
  array gates = multiply(random::normal({kB, 1, kHv}, float32), array(0.05f));
  array beta = multiply(random::normal({kB, 1, kHv}, float32), array(0.05f));
  array state_in =
      multiply(random::normal({kB, kHv, kD, kD}, float32), array(0.2f));
  eval(q, k, v, gates, beta, state_in);

  // Host views: mlx's array has no operator[] and item<T>() takes no indices,
  // so read the contiguous buffers and index them with the same flat math the
  // serial_reference() vectors above already use (kB is 1 and the leading dim
  // is size 1, so the leading indices contribute nothing).
  const float* q_h = q.data<float>();
  const float* k_h = k.data<float>();
  const float* v_h = v.data<float>();
  const float* g_h = gates.data<float>();
  const float* b_h = beta.data<float>();
  const float* s_h = state_in.data<float>();

  auto kernel_out = fast::gated_delta_update(
      q, k, v, squeeze(gates, {1}), squeeze(beta, {1}), state_in);
  eval(kernel_out);
  auto y_k = astype(kernel_out[0], float32);
  auto s_k = astype(kernel_out[1], float32);
  eval({y_k, s_k});
  const float* y_h = y_k.data<float>();
  const float* sk_h = s_k.data<float>();

  // CPU serial reference.
  std::vector<float> qh(kHk * kD), kh(kHk * kD);
  std::vector<float> vh(kHv * kD), gh(kHv), bh(kHv);
  std::vector<float> st(kHv * kD * kD), out(kHv * kD);
  for (int h = 0; h < kHk; ++h) {
    for (int i = 0; i < kD; ++i) {
      qh[h * kD + i] = q_h[h * kD + i];
      kh[h * kD + i] = k_h[h * kD + i];
    }
  }
  for (int h = 0; h < kHv; ++h) {
    gh[h] = g_h[h];
    bh[h] = b_h[h];
    for (int i = 0; i < kD; ++i) {
      vh[h * kD + i] = v_h[h * kD + i];
      for (int r = 0; r < kD; ++r) {
        st[(static_cast<size_t>(h) * kD + i) * kD + r] =
            s_h[(static_cast<size_t>(h) * kD + i) * kD + r];
      }
    }
  }
  serial_reference(qh, kh, vh, gh, bh, st, out);

  // Output parity.
  float max_dy = 0.0f;
  for (int h = 0; h < kHv; ++h) {
    for (int r = 0; r < kD; ++r) {
      const float got = y_h[h * kD + r];
      const float want = out[h * kD + r];
      max_dy = std::max(max_dy, std::abs(got - want));
    }
  }
  CHECK_MESSAGE(max_dy < 5e-2f, "output diverges from serial reference: ",
                max_dy);

  // The decisive pins: every state row, explicitly split at the halfway
  // point a stale dispatch count (Dv/32 host vs ROWS=16 shader) misses.
  float max_state_lo = 0.0f, max_state_hi = 0.0f;
  for (int h = 0; h < kHv; ++h) {
    for (int i = 0; i < kD; ++i) {
      for (int r = 0; r < kD; ++r) {
        const float got = sk_h[(static_cast<size_t>(h) * kD + i) * kD + r];
        const float want = st[(static_cast<size_t>(h) * kD + i) * kD + r];
        const float diff = std::abs(got - want);
        if (r < kD / 2) {
          max_state_lo = std::max(max_state_lo, diff);
        } else {
          max_state_hi = std::max(max_state_hi, diff);
        }
      }
    }
  }
  CHECK_MESSAGE(max_state_lo < 1e-3f,
                "state rows 0-63 diverge: ", max_state_lo);
  CHECK_MESSAGE(max_state_hi < 1e-3f,
                "state rows 64-127 diverge (grid undercoverage): ",
                max_state_hi);
}

TEST_CASE("tiled gdn decode timing") {
  setenv("MLX_OMARCHY_GDN_DECODE_TILE", "1", 1);

  array q = zeros({kB, 1, kHk, kD}, float32);
  array k = zeros({kB, 1, kHk, kD}, float32);
  array v = zeros({kB, 1, kHv, kD}, float32);
  array gates = zeros({kB, 1, kHv}, float32);
  array beta = zeros({kB, 1, kHv}, float32);
  array state = zeros({kB, kHv, kD, kD}, float32);

  constexpr int kIters = 200;
  // Warmup.
  for (int i = 0; i < 20; ++i) {
    eval(fast::gated_delta_update(q, k, v, squeeze(gates, {1}),
                                  squeeze(beta, {1}), state));
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) {
    eval(fast::gated_delta_update(q, k, v, squeeze(gates, {1}),
                                  squeeze(beta, {1}), state));
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double us =
      std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
  std::printf("gdn_decode_tile: %.1f us/call over %d iters\n", us, kIters);
  MESSAGE("gdn_decode_tile: ", us, " us/call");
}
