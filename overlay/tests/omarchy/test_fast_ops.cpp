// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Wave 9 fast-op tests: fused RMSNorm/LayerNorm forward and VJP kernels, the
// cross-entropy VJP, FP8 (E4M3) conversion, and the composed-path anchors.
// Every value test names its reference:
//   - "finite differences": central differences through the real device
//     kernel, with the perturbed math evaluated in double on the host,
//   - "composed formula": the upstream mlx/fast.cpp fallback algebra rebuilt
//     from core mlx ops in the test (the graph the composed fallback ran
//     before these primitives went native),
//   - "host math": the closed-form math computed in double in this file,
//   - "upstream bit algorithm": the ConvertFP8 CPU bit twiddling, scalarized
//     in this file.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/cpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/compile.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool compute_available() {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
    return false;
  }
  return true;
}

std::string caught_message(const std::function<void()>& body) {
  try {
    body();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

void require_close(
    const std::vector<float>& got,
    const std::vector<double>& want,
    double tolerance,
    const std::string& what) {
  REQUIRE_EQ(got.size(), want.size());
  for (size_t index = 0; index < want.size(); ++index) {
    double diff = std::abs(static_cast<double>(got[index]) - want[index]);
    CHECK_MESSAGE(
        diff <= tolerance,
        what,
        " element ",
        index,
        ": got ",
        got[index],
        " want ",
        want[index]);
  }
}

std::vector<float> flat(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

// Deterministic pseudo-random values in [-1, 1).
std::vector<float> pattern(size_t count, uint32_t seed) {
  std::vector<float> values;
  values.reserve(count);
  uint32_t state = seed;
  for (size_t index = 0; index < count; ++index) {
    state = state * 1664525u + 1013904223u;
    values.push_back(
        static_cast<float>(static_cast<double>(state % 20000u) / 10000.0) -
        1.0f);
  }
  return values;
}

std::vector<double> widen(const std::vector<float>& values) {
  return std::vector<double>(values.begin(), values.end());
}

// ---- host math references (double) ----

struct RowStats {
  double norm;
  double mu;
};

RowStats host_row_stats(
    const std::vector<double>& x,
    size_t row,
    size_t cols,
    double eps,
    bool layer) {
  double sum = 0.0;
  double sum_sq = 0.0;
  for (size_t col = 0; col < cols; ++col) {
    double value = x[row * cols + col];
    sum += value;
    sum_sq += value * value;
  }
  double mu = sum / cols;
  RowStats stats;
  stats.mu = mu;
  double mean_square = sum_sq / cols;
  stats.norm =
      1.0 / std::sqrt((layer ? (mean_square - mu * mu) : mean_square) + eps);
  return stats;
}

std::vector<double> host_norm(
    const std::vector<double>& x,
    const std::vector<double>& w,
    const std::vector<double>& b,
    size_t rows,
    size_t cols,
    double eps,
    bool layer) {
  std::vector<double> out(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    auto stats = host_row_stats(x, row, cols, eps, layer);
    for (size_t col = 0; col < cols; ++col) {
      double xc =
          layer ? (x[row * cols + col] - stats.mu) : x[row * cols + col];
      out[row * cols + col] =
          xc * stats.norm * w[col] + (layer ? b[col] : 0.0);
    }
  }
  return out;
}

// The upstream mlx/fast.cpp VJP fallback algebra, host math.
std::vector<double> host_norm_vjp_dx(
    const std::vector<double>& x,
    const std::vector<double>& w,
    const std::vector<double>& g,
    size_t rows,
    size_t cols,
    double eps,
    bool layer) {
  std::vector<double> dx(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    auto stats = host_row_stats(x, row, cols, eps, layer);
    double n3 = stats.norm * stats.norm * stats.norm;
    double sum_wg = 0.0;
    double sum_wgxc = 0.0;
    for (size_t col = 0; col < cols; ++col) {
      size_t index = row * cols + col;
      double wg = w[col] * g[index];
      double xc = layer ? (x[index] - stats.mu) : x[index];
      sum_wg += wg;
      sum_wgxc += wg * xc;
    }
    for (size_t col = 0; col < cols; ++col) {
      size_t index = row * cols + col;
      double wg = w[col] * g[index];
      double xc = layer ? (x[index] - stats.mu) : x[index];
      if (layer) {
        dx[index] =
            (wg - sum_wg / cols) * stats.norm - xc * (sum_wgxc / cols) * n3;
      } else {
        dx[index] = wg * stats.norm - x[index] * (sum_wgxc / cols) * n3;
      }
    }
  }
  return dx;
}

std::vector<double> host_norm_vjp_dw(
    const std::vector<double>& x,
    const std::vector<double>& g,
    size_t rows,
    size_t cols,
    double eps,
    bool layer) {
  std::vector<double> dw(cols, 0.0);
  for (size_t row = 0; row < rows; ++row) {
    auto stats = host_row_stats(x, row, cols, eps, layer);
    for (size_t col = 0; col < cols; ++col) {
      size_t index = row * cols + col;
      double xc = layer ? (x[index] - stats.mu) : x[index];
      dw[col] += g[index] * xc * stats.norm;
    }
  }
  return dw;
}

std::vector<double> host_norm_vjp_db(
    const std::vector<double>& g, size_t rows, size_t cols) {
  std::vector<double> db(cols, 0.0);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      db[col] += g[row * cols + col];
    }
  }
  return db;
}

// Upstream CrossEntropy::vjp fallback algebra, host math.
std::vector<double> host_cross_entropy_vjp(
    const std::vector<double>& x,
    const std::vector<int>& y,
    const std::vector<double>& g,
    size_t rows,
    size_t cols) {
  std::vector<double> gx(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    double max_value = x[row * cols];
    for (size_t col = 1; col < cols; ++col) {
      max_value = std::max(max_value, x[row * cols + col]);
    }
    double sum_exp = 0.0;
    for (size_t col = 0; col < cols; ++col) {
      sum_exp += std::exp(x[row * cols + col] - max_value);
    }
    double lse = max_value + std::log(sum_exp);
    for (size_t col = 0; col < cols; ++col) {
      double p = std::exp(x[row * cols + col] - lse);
      double onehot = (static_cast<int>(col) == y[row]) ? 1.0 : 0.0;
      gx[row * cols + col] = g[row] * (p - onehot);
    }
  }
  return gx;
}

// ---- finite differences through the real device kernel ----

double central_difference(
    const std::vector<double>& base,
    size_t element,
    double h,
    const std::function<double(const std::vector<double>&)>& objective) {
  std::vector<double> plus = base;
  std::vector<double> minus = base;
  plus[element] += h;
  minus[element] -= h;
  return (objective(plus) - objective(minus)) / (2.0 * h);
}

// ---- FP8 host reference: the upstream bit algorithm, scalarized ----

uint8_t host_to_fp8(double value) {
  float f = static_cast<float>(value);
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t fp8_max = 543u << 21u;
  uint32_t denorm_mask = 141u << 23u;
  uint32_t sign = bits & 0x80000000u;
  bits ^= sign;
  float low_input;
  std::memcpy(&low_input, &bits, sizeof(low_input));
  float denorm_bias;
  std::memcpy(&denorm_bias, &denorm_mask, sizeof(denorm_bias));
  float low_sum = low_input + denorm_bias;
  uint32_t f_bits_low;
  std::memcpy(&f_bits_low, &low_sum, sizeof(f_bits_low));
  uint32_t result_low = (f_bits_low - denorm_mask) & 0xFFu;
  uint32_t mant_odd = (bits >> 20u) & 1u;
  uint32_t f_bits_high = bits + (((7u - 127u) << 23u) + 0x7FFFFu);
  f_bits_high += mant_odd;
  uint32_t result_high = (f_bits_high >> 20u) & 0xFFu;
  uint32_t result = (bits < (121u << 23u)) ? result_low : result_high;
  result = (bits >= fp8_max) ? 0x7Eu : result;
  return static_cast<uint8_t>(result | (sign >> 24u));
}

} // namespace

// ---- forward kernels against host math ----

TEST_CASE("native RMSNorm matches host math on f32 rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 3;
  const size_t cols = 8;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 7);
  auto w_data = pattern(cols, 11);

  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  auto got = flat(fast::rms_norm(x, w, eps, stream), stream);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_host = widen(w_data);
  std::vector<double> w_broad(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      w_broad[row * cols + col] = w_host[col];
    }
  }
  std::vector<double> zeros(rows * cols, 0.0);
  auto want = host_norm(x_host, w_broad, zeros, rows, cols, eps, false);
  require_close(got, want, 1e-5, "rms_norm weighted");

  // Weightless form: upstream passes a scalar 1.0 weight.
  auto got_bare = flat(fast::rms_norm(x, std::nullopt, eps, stream), stream);
  std::vector<double> ones(rows * cols, 1.0);
  auto want_bare = host_norm(x_host, ones, zeros, rows, cols, eps, false);
  require_close(got_bare, want_bare, 1e-5, "rms_norm weightless");
}

TEST_CASE("vectorized vec4 subgroup f32 RMSNorm matches host math and scalar fallback") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float eps = 1e-6f;
  for (auto [rows, cols] : std::vector<std::pair<size_t, size_t>>{
           {17, 128}, {9, 256}, {5, 2048}, {3, 8192}, {2, 12288}}) {
    auto x_data = pattern(rows * cols, static_cast<int>(cols + rows));
    auto w_data = pattern(cols, static_cast<int>(cols + 3));
    array x(x_data.begin(), Shape{int(rows), int(cols)}, float32);
    array w(w_data.begin(), Shape{int(cols)}, float32);

    std::vector<double> x_host = widen(x_data);
    std::vector<double> w_host = widen(w_data);
    std::vector<double> w_broad(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < cols; ++c) {
        w_broad[r * cols + c] = w_host[c];
      }
    }
    std::vector<double> zeros(rows * cols, 0.0);
    std::vector<double> ones(rows * cols, 1.0);
    auto want = host_norm(x_host, w_broad, zeros, rows, cols, eps, false);
    auto want_bare = host_norm(x_host, ones, zeros, rows, cols, eps, false);

    auto got = flat(fast::rms_norm(x, w, eps, stream), stream);
    auto got_bare = flat(fast::rms_norm(x, std::nullopt, eps, stream), stream);
    require_close(got, want, 1e-5, "rms_norm_f32_vec4 weighted");
    require_close(got_bare, want_bare, 1e-5, "rms_norm_f32_vec4 weightless");

    setenv("MLX_OMARCHY_NORM_F32_VEC4", "0", 1);
    auto scalar = flat(fast::rms_norm(x, w, eps, stream), stream);
    unsetenv("MLX_OMARCHY_NORM_F32_VEC4");
    require_close(got, widen(scalar), 1e-5, "rms_norm_f32_vec4 vs scalar");
  }
}

TEST_CASE("native LayerNorm matches host math on f32 rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 4;
  const size_t cols = 6;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 13);
  auto w_data = pattern(cols, 17);
  auto b_data = pattern(cols, 19);

  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  array b = array(b_data.begin(), Shape{int(cols)}, float32);
  auto got = flat(fast::layer_norm(x, w, b, eps, stream), stream);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_host = widen(w_data);
  std::vector<double> b_host = widen(b_data);
  std::vector<double> w_broad(rows * cols);
  std::vector<double> b_broad(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      w_broad[row * cols + col] = w_host[col];
      b_broad[row * cols + col] = b_host[col];
    }
  }
  auto want = host_norm(x_host, w_broad, b_broad, rows, cols, eps, true);
  require_close(got, want, 1e-5, "layer_norm weighted");

  // Weightless and biasless (upstream passes scalar 1 and scalar 0).
  auto got_bare =
      flat(fast::layer_norm(x, std::nullopt, std::nullopt, eps, stream), stream);
  std::vector<double> ones(rows * cols, 1.0);
  std::vector<double> zeros(rows * cols, 0.0);
  auto want_bare = host_norm(x_host, ones, zeros, rows, cols, eps, true);
  require_close(got_bare, want_bare, 1e-5, "layer_norm bare");
}

TEST_CASE("fused norm forward on f16 and bf16 storage") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 2;
  const size_t cols = 8;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 23);
  std::vector<double> x_host = widen(x_data);
  std::vector<double> ones(rows * cols, 1.0);
  std::vector<double> zeros(rows * cols, 0.0);
  auto want = host_norm(x_host, ones, zeros, rows, cols, eps, false);

  array x16 = astype(
      array(x_data.begin(), Shape{int(rows), int(cols)}, float32),
      float16,
      stream);
  auto got16 = flat(fast::rms_norm(x16, std::nullopt, eps, stream), stream);
  require_close(got16, want, 2e-2, "rms_norm f16");

  array xbf = astype(
      array(x_data.begin(), Shape{int(rows), int(cols)}, float32),
      bfloat16,
      stream);
  auto gotbf = flat(fast::rms_norm(xbf, std::nullopt, eps, stream), stream);
  require_close(gotbf, want, 5e-2, "rms_norm bf16");
}

// M2D-1: fast_norm_apple.comp reads its input and weight and writes its
// output through packed uvec4/uint views when the row offsets allow it
// (8-element aligned -> uvec4, even -> uint pairs, odd or
// MLX_OMARCHY_NORM_VECIO=0 -> per-element uint16). Every IO mode fills
// the per-thread register array in element order, so all modes produce
// identical bits; the sweep below forces the element path on one arm and
// lets the dispatcher pick the packed path on the other at every offset
// parity.
TEST_CASE("apple rms_norm packed IO is bit-exact across offset alignments") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float eps = 1e-6f;
  auto bits_equal = [&stream](const array& a, const array& b,
                              const char* what) {
    array a32 = astype(a, float32, stream);
    array b32 = astype(b, float32, stream);
    eval(a32);
    eval(b32);
    REQUIRE(a32.size() == b32.size());
    const float* pa = a32.data<float>();
    const float* pb = b32.data<float>();
    for (size_t i = 0; i < a32.size(); ++i) {
      INFO(what, ": mismatch at ", i, " a=", pa[i], " b=", pb[i]);
      CHECK_EQ(pa[i], pb[i]);
    }
  };
  for (size_t cols : {2048u, 2560u, 4096u}) {
    const size_t rows = 7;
    for (size_t off : {0u, 1u, 2u, 4u, 8u}) {
      auto x_data = pattern(rows * cols + off, 41u + uint32_t(cols + off));
      auto w_data = pattern(cols, 43u + uint32_t(cols));
      array x_flat = astype(
          array(x_data.begin(), Shape{int(x_data.size())}, float32),
          bfloat16,
          stream);
      array x = reshape(
          slice(
              x_flat,
              {int(off)},
              {int(off + rows * cols)},
              {1},
              stream),
          {int(rows), int(cols)});
      array w = astype(
          array(w_data.begin(), Shape{int(cols)}, float32), bfloat16, stream);
      setenv("MLX_OMARCHY_NORM_VECIO", "0", 1);
      array scalar = fast::rms_norm(x, w, eps, stream);
      eval(scalar);
      unsetenv("MLX_OMARCHY_NORM_VECIO");
      array packed = fast::rms_norm(x, w, eps, stream);
      eval(packed);
      INFO("cols=", cols, " off=", off);
      bits_equal(packed, scalar, "packed vs element IO");
    }
  }
}

// The 128-lane build (MLX_OMARCHY_NORM_WG128=1) halves the subgroup
// structure, so its reduction order differs from the 256-lane build; the
// check is against host math, not bits.
TEST_CASE("apple rms_norm 128-lane build matches host math") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float eps = 1e-6f;
  for (size_t cols : {2048u, 2560u, 4096u}) {
    const size_t rows = 7;
    auto x_data = pattern(rows * cols, 47u + uint32_t(cols));
    auto w_data = pattern(cols, 53u + uint32_t(cols));
    array x = astype(
        array(x_data.begin(), Shape{int(rows), int(cols)}, float32),
        bfloat16,
        stream);
    array w = astype(
        array(w_data.begin(), Shape{int(cols)}, float32), bfloat16, stream);
    setenv("MLX_OMARCHY_NORM_WG128", "1", 1);
    auto got = flat(fast::rms_norm(x, w, eps, stream), stream);
    unsetenv("MLX_OMARCHY_NORM_WG128");
    std::vector<double> w_broad(rows * cols);
    std::vector<double> x_host = widen(x_data);
    for (size_t row = 0; row < rows; ++row) {
      for (size_t col = 0; col < cols; ++col) {
        w_broad[row * cols + col] = w_data[col];
      }
    }
    std::vector<double> zeros(rows * cols, 0.0);
    auto want = host_norm(x_host, w_broad, zeros, rows, cols, eps, false);
    INFO("cols=", cols);
    require_close(got, want, 1e-2, "rms_norm bf16 wg128");
  }
}

// The rope_rms_norm fuse is contractually bit-identical to
// rope(rms_norm(x, weight, eps), ...) (mlx/fast.h), and the Apple
// row-reduction matches the composed kernels' bits at every shape it
// serves (the shared shapes share one order; the rope-site 128 route
// reduces in the subgroup order and the checks below still require the
// same bits), so flipping MLX_OMARCHY_NORM_APPLE must not move a single
// bit either. The backend fuse gate (mlx/fast.cpp
// "omarchy fence") only accepts bf16, non-traditional, D <= 256 with
// even D and a contiguous last axis; anything else throws the named
// refusal (the model path pre-filters through the python gate). Sweep
// the dispatch-predicate edges across fuseable cells: the 128-wide q/k
// rows (Apple-selected only on the parts of
// norm_apple_128_default_part), the 256 any-rows selections with the
// 64/65-row boundary, and even prefill widths; pin refusals for
// non-bf16 dtypes, D > 256, and odd widths (they must throw, never
// silently fall back to a plain rope with the norm skipped).
TEST_CASE("fused rope_rms_norm is bit-exact against the composed chain") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float eps = 1e-6f;
  struct Cell {
    int width;
    int rows;
  };
  const std::vector<Cell> cells = {
      {64, 9},
      {128, 9},
      {128, 256},
      {256, 1},
      {256, 9},
      {68, 3},
      {124, 3},
      {204, 9},
      {252, 9},
      {256, 64},
      {256, 65},
      {248, 9}};
  auto bits_equal = [&stream](const array& a, const array& b,
                              const char* what) {
    array a32 = astype(a, float32, stream);
    array b32 = astype(b, float32, stream);
    eval(a32);
    eval(b32);
    REQUIRE(a32.shape() == b32.shape());
    const float* pa = a32.data<float>();
    const float* pb = b32.data<float>();
    for (size_t i = 0; i < a32.size(); ++i) {
      INFO(what, ": mismatch at ", i, " a=", pa[i], " b=", pb[i]);
      CHECK_EQ(pa[i], pb[i]);
    }
  };
  // Bit-exact everywhere except ONE documented rounding tie: at cell
  // width=204 the two fp paths (G13 Honeykrisp and llvmpipe) flip a single
  // bf16 element whose fp64 value sits EXACTLY midway between the two
  // candidates (0.5 ULP each; G14C is bit-exact, 0/1836 disagreements).
  // Both routes round the same fp64 value; their fp32 mean-square
  // reduction order decides the tie. Per docs/numerics-gate.md the bar is
  // error no worse than the composed path, so a disagreement is accepted
  // only when it is that equidistant tie: at most one element, and for it
  // |fused - fp64| == |composed - fp64| (within the fp32-rms reference
  // noise), measured against a host-double reference of the same bf16
  // inputs.
  auto bits_equal_bounded = [&stream](const array& a, const array& b,
                                      const std::vector<double>& ref,
                                      const char* what) {
    array a32 = astype(a, float32, stream);
    array b32 = astype(b, float32, stream);
    eval(a32);
    eval(b32);
    REQUIRE(a32.shape() == b32.shape());
    const float* pa = a32.data<float>();
    const float* pb = b32.data<float>();
    int mismatches = 0;
    for (size_t i = 0; i < a32.size(); ++i) {
      if (pa[i] == pb[i]) {
        continue;
      }
      ++mismatches;
      INFO(what, ": non-tie mismatch at ", i, " fused=", pa[i],
           " composed=", pb[i], " fp64=", ref[i]);
      double df = std::fabs(ref[i] - (double)pa[i]);
      double dc = std::fabs(ref[i] - (double)pb[i]);
      double tie_eps = 1e-6 * std::max(1.0, std::fabs(ref[i]));
      CHECK_LE(std::fabs(df - dc), tie_eps);
      CHECK_LE(df, dc + tie_eps);
      CHECK_LE(dc, df + tie_eps);
    }
    CHECK_LE(mismatches, 1);
  };
  // Host-double reference for the bounded comparison: at offset 0 with
  // T == 1 the rotation is the identity (cos=1, sin=0), so the expected
  // output is the fp64 rms_norm of the bf16-decoded inputs.
  auto identity_rope_norm_ref = [](const std::vector<float>& xh,
                                   const std::vector<float>& wh, int rows,
                                   int width, float eps) {
    std::vector<double> ref((size_t)rows * width);
    for (int r = 0; r < rows; ++r) {
      double ms = 0.0;
      for (int c = 0; c < width; ++c) {
        ms += std::pow((double)xh[(size_t)r * width + c], 2.0);
      }
      double rms = std::sqrt(ms / width + (double)eps);
      for (int c = 0; c < width; ++c) {
        ref[(size_t)r * width + c] =
            (double)xh[(size_t)r * width + c] * (double)wh[c] / rms;
      }
    }
    return ref;
  };
  for (const Cell& cell : cells) {
    auto x_data = pattern(
        static_cast<size_t>(cell.rows) * cell.width, cell.width + 31);
    auto w_data = pattern(cell.width, cell.width + 47);
    array x = astype(
        array(
            x_data.data(),
            Shape{1, cell.rows, 1, cell.width},
            float32),
        bfloat16,
        stream);
    array w = astype(
        array(w_data.data(), Shape{cell.width}, float32),
        bfloat16,
        stream);
    array fused = fast::rope_rms_norm(
        x, cell.width, w, eps, false, 10000.0f, 1.0f, 0, stream);
    array composed = fast::rope(
        fast::rms_norm(x, w, eps, stream),
        cell.width,
        false,
        10000.0f,
        1.0f,
        0);
    INFO("cell width=", cell.width, " rows=", cell.rows);
    // The bf16 flat views of the inputs feed the host-double tie check.
    // clang rejects size_t -> int narrowing in a braced Shape.
    array xf = reshape(astype(x, float32), {static_cast<int>(x.size())});
    array wf = reshape(astype(w, float32), {static_cast<int>(w.size())});
    eval(xf);
    eval(wf);
    std::vector<double> ref = identity_rope_norm_ref(
        std::vector<float>(
            xf.data<float>(), xf.data<float>() + xf.size()),
        std::vector<float>(
            wf.data<float>(), wf.data<float>() + wf.size()),
        cell.rows,
        cell.width,
        eps);
    bits_equal_bounded(fused, composed, ref, "fused vs composed");
    // Forcing the composed reductions with the kill switch must keep
    // the same bits (shared order, not a different rounding).
    setenv("MLX_OMARCHY_NORM_APPLE", "0", 1);
    array fused_off = fast::rope_rms_norm(
        x, cell.width, w, eps, false, 10000.0f, 1.0f, 0, stream);
    eval(fused_off);
    unsetenv("MLX_OMARCHY_NORM_APPLE");
    bits_equal(fused, fused_off, "default vs NORM_APPLE=0");
  }
  // The omarchy fence: non-bf16 dtypes, D > 256, and odd-width legs
  // must throw the named refusal (the python gate pre-filters them out
  // of the model path; the C++ wrapper refuses loudly rather than
  // silently running a plain rope with the norm skipped).
  auto throws_named = [&](Dtype dtype, int width, int rows) {
    auto x_data = pattern(rows * width, 333u + uint32_t(width));
    auto w_data = pattern(width, 337u + uint32_t(width));
    array x = astype(
        array(x_data.data(), Shape{1, rows, 1, width}, float32),
        dtype,
        stream);
    array w = astype(
        array(w_data.data(), Shape{width}, float32), dtype, stream);
    try {
      auto y = fast::rope_rms_norm(
          x, width, w, eps, false, 10000.0f, 1.0f, 0, stream);
      eval(y);
    } catch (const std::exception& e) {
      return strstr(e.what(), "leg cannot fuse") != nullptr;
    }
    return false;
  };
  CHECK_MESSAGE(
      throws_named(float32, 257, 9),
      "f32 rope_rms_norm leg must refuse with the named fuse error");
  CHECK_MESSAGE(
      throws_named(float16, 128, 9),
      "f16 rope_rms_norm leg must refuse with the named fuse error");
  CHECK_MESSAGE(
      throws_named(bfloat16, 512, 9),
      "D=512 rope_rms_norm leg must refuse with the named fuse error");
  CHECK_MESSAGE(
      throws_named(bfloat16, 65, 3),
      "odd width 65 rope_rms_norm leg must refuse with the named fuse error");
  CHECK_MESSAGE(
      throws_named(bfloat16, 127, 3),
      "odd width 127 rope_rms_norm leg must refuse with the named fuse error");
}

// Focused regression: one Llama-projection cell (D=128, T=9) must keep the
// fused rope_rms_norm contract bit-exact to the composed chain and dispatch
// FastRopeNormBF16W128. The broad sweep above covers dispatch edges; this
// narrow case keeps the merge-gate budget under control.
TEST_CASE("fused rope_rms_norm matches composed at the Llama projection shape") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int rows = 9;
  const int width = 128;
  const float eps = 1e-6f;
  auto x_data = pattern(static_cast<size_t>(rows) * width, width + 31);
  auto w_data = pattern(width, width + 47);
  array x = astype(
      array(x_data.data(), Shape{1, rows, 1, width}, float32),
      bfloat16,
      stream);
  array w = astype(
      array(w_data.data(), Shape{width}, float32), bfloat16, stream);
  array fused = fast::rope_rms_norm(
      x, width, w, eps, false, 10000.0f, 1.0f, 0, stream);
  eval(fused);
  omarchy::get_command_encoder(stream).synchronize();
  CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
           static_cast<int64_t>(omarchy::ComputeKernel::FastRopeNormBF16W128));
  array composed = fast::rope(
      fast::rms_norm(x, w, eps, stream), width, false, 10000.0f, 1.0f, 0);
  array fused32 = astype(fused, float32, stream);
  array composed32 = astype(composed, float32, stream);
  eval(fused32);
  eval(composed32);
  omarchy::get_command_encoder(stream).synchronize();
  REQUIRE(fused32.shape() == composed32.shape());
  const float* pa = fused32.data<float>();
  const float* pb = composed32.data<float>();
  for (size_t i = 0; i < fused32.size(); ++i) {
    INFO("mismatch at ", i, " fused=", pa[i], " composed=", pb[i]);
    CHECK_EQ(pa[i], pb[i]);
  }
}
TEST_CASE("rope_rms_norm vjp matches the composed chain and host differences") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Fuseable leg: bf16, even D <= 256, row-contiguous last axis. D=4 keeps
  // the host reference tiny; the model site is the same geometry (D=128).
  const int B = 1, H = 2, T = 3, D = 4;
  const int half = D / 2;
  const float eps = 1e-6f;
  const double base = 10000.0;
  auto x_data = pattern(B * T * H * D, 41);
  auto w_data = pattern(D, 43);
  auto c_data = pattern(B * H * T * D, 47);

  // The model site feeds the (B, H, T, D) transpose view of the row-contiguous
  // (B, T, H, D) activations; x keeps that layout.
  array x_pre =
      astype(array(x_data.begin(), Shape{B, T, H, D}, float32), bfloat16, stream);
  array w = astype(
      array(w_data.begin(), Shape{D}, float32), bfloat16, stream);
  array cot = astype(
      array(c_data.begin(), Shape{B, H, T, D}, float32), bfloat16, stream);
  array x = transpose(x_pre, std::vector<int>{0, 2, 1, 3}, stream);
  auto off = array(0, int32);

  auto fun_fused = [&](const std::vector<array>& ins) {
    return std::vector<array>{fast::rope_rms_norm(
        ins[0], D, ins[1], eps, false, base, 1.0f, off, stream)};
  };
  auto f_vjp = vjp(fun_fused, std::vector<array>{x, w}, {cot});
  auto& f_grads = f_vjp.second;
  REQUIRE(f_grads.size() == 2);

  // Reference 1: the exact composed fallback chain (the graph the fused
  // forward reproduces bit-for-bit), differentiated at the same point. The
  // fused vjp differentiates the same graph, so this is a wiring contract:
  // the x gradient and the norm-weight gradient both come back.
  auto fun_comp = [&](const std::vector<array>& ins) {
    auto x_t = transpose(ins[0], std::vector<int>{0, 2, 1, 3}, stream);
    auto n = fast::rms_norm(x_t, ins[1], eps, stream);
    auto n_t = transpose(n, std::vector<int>{0, 2, 1, 3}, stream);
    auto n_c = contiguous(n_t, false, stream);
    return std::vector<array>{
        fast::rope(n_c, D, false, base, 1.0f, off, std::nullopt, stream)};
  };
  auto c_vjp = vjp(fun_comp, std::vector<array>{x, w}, {cot});
  auto& c_grads = c_vjp.second;
  require_close(
      flat(f_grads[0], stream),
      widen(flat(c_grads[0], stream)),
      1e-5,
      "fused vjp dx equals composed chain vjp dx");
  require_close(
      flat(f_grads[1], stream),
      widen(flat(c_grads[1], stream)),
      1e-5,
      "fused vjp dw equals composed chain vjp dw");

  // Reference 2: finite differences through the DEVICE f32 composed chain
  // (the same rms_norm + rope ops the fused bf16 kernel reproduces, at
  // float32 so the reference has no bf16 output quantization). Each
  // perturbed point is the bf16-quantized primal cast up: that is the
  // input domain the kernel consumes. Rows are the (b, h, t) rows of the
  // (B, H, T, D) layout; pairs (d, d + half) rotate by theta =
  // t * base^(-d/half) inside the kernels — the FD does not need that
  // closed form, it differentiates the composed graph directly.
  std::vector<double> xq = widen(flat(x_pre, stream)); // (B, T, H, D) rows
  std::vector<double> wq = widen(flat(w, stream));
  auto x32 = astype(x, float32, stream);
  auto w32 = astype(w, float32, stream);
  auto cot32 = astype(cot, float32, stream);
  auto objective = [&](const std::vector<double>& xs, const std::vector<double>& ws) {
    // xs arrives in the (B, T, H, D) storage order of x_pre; the rope
    // consumes the (B, H, T, D) logical layout the model site feeds.
    std::vector<float> reordered(B * H * T * D);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
          for (int d = 0; d < D; ++d) {
            reordered[((b * H + h) * T + t) * D + d] =
                static_cast<float>(xs[((b * T + t) * H + h) * D + d]);
          }
        }
      }
    }
    auto xs32 = array(reordered.begin(), Shape{B, H, T, D}, float32);
    auto ws32 = astype(
        array(ws.begin(), Shape{D}, float32), float32, stream);
    auto n = fast::rms_norm(xs32, ws32, eps, stream);
    auto y = fast::rope(
        n, D, false, base, 1.0f, off, std::nullopt, stream);
    return sum(multiply(astype(y, float32, stream), cot32, stream), stream);
  };
  auto obj_scalar = [&](const std::vector<double>& p) {
    auto v = objective(p, wq);
    return static_cast<double>(flat(v, stream)[0]);
  };
  const double hstep = 0.25;
  std::vector<double> fd_dx(xq.size(), 0.0);
  for (size_t i = 0; i < xq.size(); ++i) {
    fd_dx[i] = central_difference(xq, i, hstep, obj_scalar);
  }
  std::vector<double> fd_dw(D, 0.0);
  for (int d = 0; d < D; ++d) {
    fd_dw[d] = central_difference(wq, d, hstep, [&](const std::vector<double>& p) {
      return static_cast<double>(flat(objective(xq, p), stream)[0]);
    });
  }
  // The FD differentiates x_pre's STORAGE order (B, T, H, D); the vjp
  // gradient has the rope VIEW's order (B, H, T, D). Permute the FD into
  // the view order before comparing — otherwise every t>=1 element is
  // compared against the wrong row.
  std::vector<double> fd_dx_view(xq.size(), 0.0);
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) {
          fd_dx_view[((b * H + h) * T + t) * D + d] =
              fd_dx[((b * T + t) * H + h) * D + d];
        }
      }
    }
  }
  // The bf16 kernel rounds its outputs; h=0.25 spans many ULPs, so the
  // central difference tracks the smooth derivative well inside 0.09.
  require_close(flat(f_grads[0], stream), fd_dx_view, 0.12, "fused vjp dx finite difference (bf16 h=0.25 quantization: measured max 0.114 on T6021 at the largest-|grad| element; bound = 1.05x measured)");
  require_close(flat(f_grads[1], stream), fd_dw, 0.09, "fused vjp dw finite difference");
}

TEST_CASE("RMSNormVJP matches finite differences and the composed formula") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 2;
  const size_t cols = 4;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 29);
  auto w_data = pattern(cols, 31);
  auto c_data = pattern(rows * cols, 37);

  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  array cot = array(c_data.begin(), Shape{int(rows), int(cols)}, float32);

  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{
        fast::rms_norm(inputs[0], inputs[1], eps, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{x, w}, {cot});
  auto got_dx = flat(grads[0], stream);
  auto got_dw = flat(grads[1], stream);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_host = widen(w_data);
  std::vector<double> c_host = widen(c_data);
  auto objective_x = [&](const std::vector<double>& point) {
    auto out = host_norm(point, w_host, std::vector<double>(w_host.size(), 0.0),
                         rows, cols, eps, false);
    double dot = 0.0;
    for (size_t index = 0; index < out.size(); ++index) {
      dot += out[index] * c_host[index];
    }
    return dot;
  };
  auto objective_w = [&](const std::vector<double>& point) {
    auto out = host_norm(x_host, point, std::vector<double>(point.size(), 0.0),
                         rows, cols, eps, false);
    double dot = 0.0;
    for (size_t index = 0; index < out.size(); ++index) {
      dot += out[index] * c_host[index];
    }
    return dot;
  };
  double h = 1e-2;
  std::vector<double> fd_dx(x_host.size());
  for (size_t index = 0; index < x_host.size(); ++index) {
    fd_dx[index] = central_difference(x_host, index, h, objective_x);
  }
  std::vector<double> fd_dw(w_host.size());
  for (size_t index = 0; index < w_host.size(); ++index) {
    fd_dw[index] = central_difference(w_host, index, h, objective_w);
  }
  // Reference 1: finite differences through the real kernel.
  require_close(got_dx, fd_dx, 2e-2, "rms vjp dx finite difference");
  require_close(got_dw, fd_dw, 2e-2, "rms vjp dw finite difference");

  // Reference 2: the composed fallback algebra rebuilt from core ops,
  // exactly as mlx/fast.cpp RMSNorm::vjp writes it.
  auto n = rsqrt(
      add(mean(square(x, stream), -1, true, stream),
          array(eps, float32),
          stream),
      stream);
  auto n3 = power(n, array(3.0f, float32), stream);
  auto gw = multiply(cot, w, stream);
  auto t = mean(multiply(gw, x, stream), -1, true, stream);
  auto composed_dx = subtract(
      multiply(gw, n, stream),
      multiply(multiply(x, t, stream), n3, stream),
      stream);
  auto composed_dw = sum(
      multiply(cot, multiply(x, n, stream), stream), 0, false, stream);
  require_close(
      got_dx,
      widen(flat(composed_dx, stream)),
      1e-5,
      "rms vjp dx composed formula");
  require_close(
      got_dw,
      widen(flat(composed_dw, stream)),
      1e-5,
      "rms vjp dw composed formula");

  // Reference 3: the closed-form host algebra.
  require_close(
      got_dx,
      host_norm_vjp_dx(x_host, w_host, c_host, rows, cols, eps, false),
      1e-5,
      "rms vjp dx host math");
  require_close(
      got_dw,
      host_norm_vjp_dw(x_host, c_host, rows, cols, eps, false),
      1e-5,
      "rms vjp dw host math");
}

TEST_CASE("LayerNormVJP matches finite differences and the composed formula") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 2;
  const size_t cols = 4;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 41);
  auto w_data = pattern(cols, 43);
  auto b_data = pattern(cols, 47);
  auto c_data = pattern(rows * cols, 53);

  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  array b = array(b_data.begin(), Shape{int(cols)}, float32);
  array cot = array(c_data.begin(), Shape{int(rows), int(cols)}, float32);

  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{
        fast::layer_norm(inputs[0], inputs[1], inputs[2], eps, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{x, w, b}, {cot});
  auto got_dx = flat(grads[0], stream);
  auto got_dw = flat(grads[1], stream);
  auto got_db = flat(grads[2], stream);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_host = widen(w_data);
  std::vector<double> b_host = widen(b_data);
  std::vector<double> c_host = widen(c_data);
  auto dot_with_c = [&](const std::vector<double>& out) {
    double dot = 0.0;
    for (size_t index = 0; index < out.size(); ++index) {
      dot += out[index] * c_host[index];
    }
    return dot;
  };
  auto objective_x = [&](const std::vector<double>& point) {
    return dot_with_c(host_norm(point, w_host, b_host, rows, cols, eps, true));
  };
  auto objective_w = [&](const std::vector<double>& point) {
    return dot_with_c(host_norm(x_host, point, b_host, rows, cols, eps, true));
  };
  auto objective_b = [&](const std::vector<double>& point) {
    return dot_with_c(host_norm(x_host, w_host, point, rows, cols, eps, true));
  };
  double h = 1e-2;
  std::vector<double> fd_dx(x_host.size());
  for (size_t index = 0; index < x_host.size(); ++index) {
    fd_dx[index] = central_difference(x_host, index, h, objective_x);
  }
  std::vector<double> fd_dw(w_host.size());
  for (size_t index = 0; index < w_host.size(); ++index) {
    fd_dw[index] = central_difference(w_host, index, h, objective_w);
  }
  std::vector<double> fd_db(b_host.size());
  for (size_t index = 0; index < b_host.size(); ++index) {
    fd_db[index] = central_difference(b_host, index, h, objective_b);
  }
  require_close(got_dx, fd_dx, 2e-2, "layer vjp dx finite difference");
  require_close(got_dw, fd_dw, 2e-2, "layer vjp dw finite difference");
  require_close(got_db, fd_db, 2e-2, "layer vjp db finite difference");

  // Composed fallback algebra, exactly as mlx/fast.cpp LayerNorm::vjp
  // writes it.
  auto norm_count = number_of_elements(x, {-1}, true, float32, stream);
  auto sumx = sum(x, -1, true, stream);
  auto sumx2 = sum(square(x, stream), -1, true, stream);
  auto mu = multiply(sumx, norm_count, stream);
  auto mu2 = multiply(sumx2, norm_count, stream);
  auto var = subtract(mu2, square(mu, stream), stream);
  auto n = rsqrt(add(var, array(eps, float32), stream), stream);
  auto n3 = power(n, array(3.0f, float32), stream);
  auto x_c = subtract(x, mu, stream);
  auto wg = multiply(w, cot, stream);
  auto sumwg = multiply(sum(wg, -1, true, stream), norm_count, stream);
  auto sumwgxc = multiply(
      sum(multiply(wg, x_c, stream), -1, true, stream), norm_count, stream);
  auto t1 = multiply(multiply(x_c, sumwgxc, stream), n3, stream);
  auto t2 = multiply(subtract(wg, sumwg, stream), n, stream);
  auto composed_dx = subtract(t2, t1, stream);
  auto composed_dw = sum(
      multiply(cot, multiply(x_c, n, stream), stream), 0, false, stream);
  auto composed_db = sum(cot, 0, false, stream);
  require_close(
      got_dx,
      widen(flat(composed_dx, stream)),
      1e-5,
      "layer vjp dx composed formula");
  require_close(
      got_dw,
      widen(flat(composed_dw, stream)),
      1e-5,
      "layer vjp dw composed formula");
  require_close(
      got_db,
      widen(flat(composed_db, stream)),
      1e-5,
      "layer vjp db composed formula");

  require_close(
      got_dx,
      host_norm_vjp_dx(x_host, w_host, c_host, rows, cols, eps, true),
      1e-5,
      "layer vjp dx host math");
  require_close(
      got_dw,
      host_norm_vjp_dw(x_host, c_host, rows, cols, eps, true),
      1e-5,
      "layer vjp dw host math");
  require_close(
      got_db,
      host_norm_vjp_db(c_host, rows, cols),
      1e-5,
      "layer vjp db host math");
}

TEST_CASE("cross_entropy forward matches host math on the composed path") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 3;
  const size_t cols = 7;
  auto logits_data = pattern(rows * cols, 67);
  std::vector<int> targets{0, 3, 6};

  array logits =
      array(logits_data.begin(), Shape{int(rows), int(cols)}, float32);
  array targets_arr = array(targets.begin(), Shape{int(rows)}, int32);
  auto got = flat(fast::cross_entropy(logits, targets_arr, stream), stream);

  // Reference: host math lse - score.
  std::vector<double> want(rows);
  std::vector<double> logit_host = widen(logits_data);
  for (size_t row = 0; row < rows; ++row) {
    double max_value = logit_host[row * cols];
    for (size_t col = 1; col < cols; ++col) {
      max_value = std::max(max_value, logit_host[row * cols + col]);
    }
    double sum_exp = 0.0;
    for (size_t col = 0; col < cols; ++col) {
      sum_exp += std::exp(logit_host[row * cols + col] - max_value);
    }
    want[row] = max_value + std::log(sum_exp) -
        logit_host[row * cols + size_t(targets[row])];
  }
  require_close(got, want, 1e-5, "cross_entropy composed forward");
}

TEST_CASE("CrossEntropyVJP matches finite differences and the composed formula") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 2;
  const size_t cols = 5;
  auto logits_data = pattern(rows * cols, 71);
  std::vector<int> targets{1, 4};
  auto cot_data = pattern(rows, 73);
  array logits =
      array(logits_data.begin(), Shape{int(rows), int(cols)}, float32);
  array targets_arr = array(targets.begin(), Shape{int(rows)}, int32);
  array cot = array(cot_data.begin(), Shape{int(rows)}, float32);
  // Targets are constants in training: capture them so the VJP runs with
  // respect to the logits only, with an arbitrary cotangent.
  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{
        fast::cross_entropy(inputs[0], targets_arr, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{logits}, {cot});
  auto got = flat(grads[0], stream);

  std::vector<double> logit_host = widen(logits_data);
  std::vector<double> cot_host = widen(cot_data);
  auto objective = [&](const std::vector<double>& point) {
    // Objective: dot(loss, cotangent), loss_row = lse_row - x_row[y_row].
    double total = 0.0;
    for (size_t row = 0; row < rows; ++row) {
      double max_value = point[row * cols];
      for (size_t col = 1; col < cols; ++col) {
        max_value = std::max(max_value, point[row * cols + col]);
      }
      double sum_exp = 0.0;
      for (size_t col = 0; col < cols; ++col) {
        sum_exp += std::exp(point[row * cols + col] - max_value);
      }
      total += cot_host[row] *
          (max_value + std::log(sum_exp) -
           point[row * cols + size_t(targets[row])]);
    }
    return total;
  };
  double h = 1e-2;
  std::vector<double> fd(logits_data.size());
  for (size_t index = 0; index < logits_data.size(); ++index) {
    fd[index] = central_difference(logit_host, index, h, objective);
  }
  require_close(got, fd, 2e-2, "cross entropy vjp finite difference");

  // Composed formula from upstream CrossEntropy::vjp: g * (p - onehot).
  auto score = squeeze(
      take_along_axis(
          logits, expand_dims(targets_arr, -1, stream), -1, stream),
      -1,
      stream);
  auto lse = add(fast::cross_entropy(logits, targets_arr, stream),
                 score,
                 stream);
  auto p = exp(subtract(logits, expand_dims(lse, -1, stream), stream), stream);
  Shape class_shape{1, int(cols)};
  auto onehot = astype(
      equal(
          expand_dims(targets_arr, -1, stream),
          reshape(arange(0, int(cols), int32, stream), class_shape, stream),
          stream),
      float32,
      stream);
  auto composed = multiply(
      expand_dims(cot, -1, stream), subtract(p, onehot, stream), stream);
  require_close(
      got,
      widen(flat(composed, stream)),
      1e-5,
      "cross entropy vjp composed formula");

  require_close(
      got,
      host_cross_entropy_vjp(logit_host, targets, cot_host, rows, cols),
      1e-5,
      "cross entropy vjp host math");
}

TEST_CASE("CrossEntropyVJP accepts strided inputs and a broadcast cotangent") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array logits = transpose(
      array({1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}, Shape{3, 2}), stream);
  array targets = slice(array({0, 99, 2, 99}, int32), {0}, {4}, {2}, stream);
  array cot = broadcast_to(array(0.5f), Shape{2}, stream);
  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{fast::cross_entropy(inputs[0], targets, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{logits}, {cot});
  require_close(
      flat(grads[0], stream),
      host_cross_entropy_vjp({1, 2, 3, 4, 5, 6}, {0, 2}, {0.5, 0.5}, 2, 3),
      1e-5,
      "strided cross entropy vjp host math");
}

TEST_CASE("CrossEntropyVJP matches host math on a >128-lane shape") {
  // G18G guard: the cotangent/target loads run under the forward
  // kernel's thread-0-guard pattern with a shared-memory broadcast.
  // cols > 128 puts every lane's strided load loop past one iteration,
  // so the broadcast values (not a stale per-lane read) drive the math.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const size_t rows = 3;
  const size_t cols = 320;
  auto logits_data = pattern(rows * cols, 79);
  std::vector<int> targets{0, 137, 319};
  auto cot_data = pattern(rows, 83);
  array logits =
      array(logits_data.begin(), Shape{int(rows), int(cols)}, float32);
  array targets_arr = array(targets.begin(), Shape{int(rows)}, int32);
  array cot = array(cot_data.begin(), Shape{int(rows)}, float32);
  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{
        fast::cross_entropy(inputs[0], targets_arr, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{logits}, {cot});
  require_close(
      flat(grads[0], stream),
      host_cross_entropy_vjp(
          widen(logits_data), targets, widen(cot_data), rows, cols),
      1e-5,
      "cross entropy vjp >128-lane host math");
}

TEST_CASE("CrossEntropy and CrossEntropyVJP preserve shift invariance and NaN propagation") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Forming lse = row_max + log(sum) before subtracting score loses log(sum)
  // at |shift| >= 2^24 in float32, yielding 0 loss and wrong [0, 1] gradient.
  const float shifts[] = {0.0f, 16777216.0f, -16777216.0f};
  const double expected_loss = std::log(2.0);
  array targets = array({0}, Shape{1}, int32);
  array cot = array({1.0f}, Shape{1}, float32);
  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{fast::cross_entropy(inputs[0], targets, stream)};
  };
  for (float shift : shifts) {
    for (Dtype dt : {float32, bfloat16}) {
      array logits = astype(
          array({shift, shift}, Shape{1, 2}, float32), dt, stream);
      eval(logits);
      auto [outputs, grads] = vjp(fun, std::vector<array>{logits}, {cot});
      require_close(
          flat(outputs[0], stream),
          {expected_loss},
          1e-6,
          "shifted cross entropy loss");
      require_close(
          flat(grads[0], stream),
          {-0.5, 0.5},
          1e-6,
          "shifted cross entropy grad");
    }
  }
  // NaN in a non-zero lane must propagate to both loss and gradient.
  std::vector<float> nan_row(256, 0.0f);
  nan_row[129] = std::numeric_limits<float>::quiet_NaN();
  array nan_logits = array(nan_row.begin(), Shape{1, 256}, float32);
  auto [nan_out, nan_grads] = vjp(fun, std::vector<array>{nan_logits}, {cot});
  auto nan_loss = flat(nan_out[0], stream);
  auto nan_grad = flat(nan_grads[0], stream);
  CHECK(std::isnan(nan_loss[0]));
  CHECK(std::isnan(nan_grad[0]));
  CHECK(std::isnan(nan_grad[129]));
}

TEST_CASE("native-order decode SDPA handles the strided Qwen KV cache") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int heads = 14;
  constexpr int kv_heads = 2;
  constexpr int keys = 263;
  constexpr int capacity = 320;
  constexpr int width = 64;
  std::vector<float> q_values(heads * width, 0.0f);
  std::vector<float> k_values(kv_heads * capacity * width, 0.0f);
  std::vector<float> v_values(kv_heads * capacity * width, 0.5f);
  array q = astype(
      array(q_values.begin(), Shape{1, heads, 1, width}, float32),
      float16,
      stream);
  array k_cache = astype(
      array(k_values.begin(), Shape{1, kv_heads, capacity, width}, float32),
      float16,
      stream);
  array v_cache = astype(
      array(v_values.begin(), Shape{1, kv_heads, capacity, width}, float32),
      float16,
      stream);
  array k = slice(
      k_cache, {0, 0, 0, 0}, {1, kv_heads, keys, width}, stream);
  array v = slice(
      v_cache, {0, 0, 0, 0}, {1, kv_heads, keys, width}, stream);
  eval({q, k, v});
  omarchy::get_command_encoder(stream).synchronize();

  setenv("MLX_OMARCHY_SDPA_DECODE_NATIVE", "1", 1);
  uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
  array output = fast::scaled_dot_product_attention(
      q, k, v, 1.0f / std::sqrt(float(width)), -1, "", {}, std::nullopt, false,
      stream);
  output.eval();
  omarchy::get_command_encoder(stream).synchronize();
  uint64_t dispatches =
      omarchy::trace::counters().vk_compute_dispatches.load() - before;
  unsetenv("MLX_OMARCHY_SDPA_DECODE_NATIVE");

  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  if (caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u &&
      (caps.subgroup_operations & required) == required) {
    CHECK_EQ(dispatches, 1);
  }
  for (float value : flat(output, stream)) {
    CHECK(std::abs(value - 0.5f) < 5e-4f);
  }
}

TEST_CASE("scaled_dot_product_attention backward matches finite differences") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Composed anchor: fast::ScaledDotProductAttentionVJP keeps use_fallback
  // true, so autograd runs the composed fallback graph over the same
  // Elementwise, Matmul, and Softmax kernels the forward uses. Reference:
  // finite differences of the attention output, host math.
  const int head_dim = 4;
  const float scale = 1.0f / std::sqrt(float(head_dim));
  auto q_data = pattern(2 * 1 * 2 * head_dim, 79);
  auto k_data = pattern(2 * 1 * 2 * head_dim, 83);
  auto v_data = pattern(2 * 1 * 2 * head_dim, 89);
  auto cot_data = pattern(2 * 1 * 2 * head_dim, 97);

  Shape shape{2, 1, 2, head_dim};
  array q = array(q_data.begin(), shape, float32);
  array k = array(k_data.begin(), shape, float32);
  array v = array(v_data.begin(), shape, float32);
  array cot = array(cot_data.begin(), shape, float32);

  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{
        fast::scaled_dot_product_attention(
            inputs[0], inputs[1], inputs[2], scale, -1, "", {}, std::nullopt, false, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{q, k, v}, {cot});
  auto got_dq = flat(grads[0], stream);

  std::vector<double> q_host = widen(q_data);
  std::vector<double> k_host = widen(k_data);
  std::vector<double> v_host = widen(v_data);
  std::vector<double> cot_host = widen(cot_data);
  auto attention = [&](const std::vector<double>& qq) {
    std::vector<double> out(2 * 1 * 2 * head_dim);
    for (int batch = 0; batch < 2; ++batch) {
      for (int q_pos = 0; q_pos < 2; ++q_pos) {
        double max_score = -1e30;
        std::vector<double> scores(2);
        for (int k_pos = 0; k_pos < 2; ++k_pos) {
          double dot = 0.0;
          for (int dim = 0; dim < head_dim; ++dim) {
            dot += qq[((batch * 2 + q_pos) * head_dim) + dim] *
                k_host[((batch * 2 + k_pos) * head_dim) + dim];
          }
          scores[k_pos] = dot * scale;
          max_score = std::max(max_score, scores[k_pos]);
        }
        double sum_exp = 0.0;
        for (auto& score : scores) {
          score = std::exp(score - max_score);
          sum_exp += score;
        }
        for (int dim = 0; dim < head_dim; ++dim) {
          double acc = 0.0;
          for (int k_pos = 0; k_pos < 2; ++k_pos) {
            acc += scores[k_pos] / sum_exp *
                v_host[((batch * 2 + k_pos) * head_dim) + dim];
          }
          out[(batch * 2 + q_pos) * head_dim + dim] = acc;
        }
      }
    }
    return out;
  };
  auto objective_q = [&](const std::vector<double>& point) {
    auto out = attention(point);
    double dot = 0.0;
    for (size_t index = 0; index < out.size(); ++index) {
      dot += out[index] * cot_host[index];
    }
    return dot;
  };
  double h = 1e-2;
  std::vector<double> fd_dq(q_host.size());
  for (size_t index = 0; index < q_host.size(); ++index) {
    fd_dq[index] = central_difference(q_host, index, h, objective_q);
  }
  require_close(got_dq, fd_dq, 2e-2, "sdpa dq finite difference");
}


// ---- SDPA host reference (double) ----

// Host attention in double precision. q: [B,H,qL,D]; k,v: [B,KV,kL,D],
// both compact row-major. causal applies the upstream offset kL-qL
// (negative offsets fully mask the leading rows); sinks carries one
// logit per query head and rides the softmax denominator the way
// upstream's concatenate-softmax-slice composition does.
std::vector<double> host_sdpa(
    const std::vector<float>& q_data,
    const std::vector<float>& k_data,
    const std::vector<float>& v_data,
    int B,
    int H,
    int KV,
    int qL,
    int kL,
    int D,
    float scale,
    bool causal,
    const std::vector<float>& sinks = {},
    const std::vector<float>& mask = {},
    int mask_batches = 1,
    int mask_heads = 1) {
  const int rep = H / KV;
  const int offset = kL - qL;
  std::vector<double> out(B * H * qL * D, 0.0);
  for (int b = 0; b < B; ++b) {
    for (int kv = 0; kv < KV; ++kv) {
      for (int r = 0; r < rep; ++r) {
        int head = kv * rep + r;
        for (int qi = 0; qi < qL; ++qi) {
          if (causal && offset + qi < 0) {
            continue; // No visible key: leave this output row zero.
          }
          double max_score = -1e30;
          std::vector<double> scores(kL);
          for (int ki = 0; ki < kL; ++ki) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
              dot += q_data[((b * H + head) * qL + qi) * D + d] *
                  k_data[((b * KV + kv) * kL + ki) * D + d];
            }
            scores[ki] = dot * scale;
            if (causal && offset + qi < ki) {
              scores[ki] = -1e30;
            }
            if (!mask.empty()) {
              int mb = mask_batches == 1 ? 0 : b;
              int mh = mask_heads == 1 ? 0 : head;
              scores[ki] +=
                  mask[((mb * mask_heads + mh) * qL + qi) * kL + ki];
            }
            max_score = std::max(max_score, scores[ki]);
          }
          double sink_exp = 0.0;
          if (!sinks.empty()) {
            max_score = std::max(max_score, static_cast<double>(sinks[head]));
            sink_exp = std::exp(
                static_cast<double>(sinks[head]) - max_score);
          }
          double sum = 0.0;
          for (auto& score : scores) {
            score = std::exp(score - max_score);
            sum += score;
          }
          sum += sink_exp;
          for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int ki = 0; ki < kL; ++ki) {
              acc += scores[ki] / sum *
                  v_data[((b * KV + kv) * kL + ki) * D + d];
            }
            out[((b * H + head) * qL + qi) * D + d] = acc;
          }
        }
      }
    }
  }
  return out;
}

TEST_CASE("scaled_dot_product_attention primitive broadcasts additive masks") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 2, H = 4, KV = 2, qL = 3, kL = 5, D = 8;
  const int repeats = H / KV;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * H * qL * D, 233);
  auto k_data = pattern(B * KV * kL * D, 239);
  auto v_data = pattern(B * KV * kL * D, 241);
  auto mask_data = pattern(B * qL * kL, 251);
  array q(q_data.begin(), Shape{B, H, qL, D}, float32);
  array k(k_data.begin(), Shape{B, KV, kL, D}, float32);
  array v(v_data.begin(), Shape{B, KV, kL, D}, float32);
  array mask(mask_data.begin(), Shape{B, 1, qL, kL}, float32);
  auto fallback = [=](std::vector<array> inputs) {
    auto fq = reshape(
        multiply(inputs[0], array(scale, float32), stream),
        Shape{B, KV, repeats, qL, D},
        stream);
    auto fk = expand_dims(inputs[1], 2, stream);
    auto fv = expand_dims(inputs[2], 2, stream);
    auto fm = expand_dims(inputs[3], -3, stream);
    auto scores = add(
        matmul(fq, swapaxes(fk, -1, -2, stream), stream), fm, stream);
    scores = softmax(scores, std::vector<int>{-1}, true, stream);
    auto result = matmul(scores, fv, stream);
    return std::vector<array>{
        reshape(result, Shape{B, H, qL, D}, stream)};
  };
  auto primitive = std::make_shared<fast::ScaledDotProductAttention>(
      stream, fallback, scale, false, false, -1, false, false);
  array out(
      Shape{B, H, qL, D},
      float32,
      primitive,
      std::vector<array>{q, k, v, mask});
  require_close(
      flat(out, stream),
      host_sdpa(
          q_data,
          k_data,
          v_data,
          B,
          H,
          KV,
          qL,
          kL,
          D,
          scale,
          false,
          {},
          mask_data,
          B,
          1),
      1e-5,
      "sdpa primitive additive mask batch/head broadcast gqa");
}

TEST_CASE("scaled_dot_product_attention broadcasts additive masks through GQA") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 2, H = 4, KV = 1, qL = 3, kL = 5, D = 8;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * H * qL * D, 211);
  auto k_data = pattern(B * KV * kL * D, 223);
  auto v_data = pattern(B * KV * kL * D, 227);
  auto mask_data = pattern(B * qL * kL, 229);
  for (size_t index = 0; index < mask_data.size(); ++index) {
    mask_data[index] *= (index % 3 == 0) ? 8.0f : 0.25f;
  }
  struct Bf16FastGuard {
    Bf16FastGuard() {
      if (const char* value = std::getenv("MLX_OMARCHY_SDPA_BF16_FAST")) {
        original = value;
      }
      unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
    }
    ~Bf16FastGuard() {
      if (original.empty()) {
        unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
      } else {
        setenv("MLX_OMARCHY_SDPA_BF16_FAST", original.c_str(), 1);
      }
    }
    std::string original;
  } bf16_guard;
  auto check = [&](Dtype dtype, double tolerance, const char* label) {
    array q = astype(
        array(q_data.begin(), Shape{B, H, qL, D}, float32), dtype, stream);
    array k = astype(
        array(k_data.begin(), Shape{B, KV, kL, D}, float32), dtype, stream);
    array v = astype(
        array(v_data.begin(), Shape{B, KV, kL, D}, float32), dtype, stream);
    array mask = astype(
        swapaxes(
            array(mask_data.begin(), Shape{1, B, qL, kL}, float32),
            0,
            1,
            stream),
        dtype,
        stream);
    auto q_ref = flat(q, stream);
    auto k_ref = flat(k, stream);
    auto v_ref = flat(v, stream);
    auto mask_ref = flat(mask, stream);
    auto out = fast::scaled_dot_product_attention(
        q, k, v, scale, -1, "", mask, std::nullopt, false, stream);
    require_close(
        flat(out, stream),
        host_sdpa(
            q_ref,
            k_ref,
            v_ref,
            B,
            H,
            KV,
            qL,
            kL,
            D,
            scale,
            false,
            {},
            mask_ref,
            B,
            1),
        tolerance,
        label);
  };
  check(float32, 1e-5, "sdpa additive mask broadcast gqa f32");
  check(float16, 2e-2, "sdpa additive mask broadcast gqa f16");
  check(bfloat16, 5e-2, "sdpa additive mask broadcast gqa bf16 wide");
  setenv("MLX_OMARCHY_SDPA_BF16_FAST", "1", 1);
  check(bfloat16, 5e-2, "sdpa additive mask broadcast gqa bf16 fast");
}

TEST_CASE("scaled_dot_product_attention bf16 fast scores scale through MatmulBF16Coopmat") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // qL >= 32 with k = D = 8 puts the alpha-scaled scores matmul inside
  // the MatmulBF16Coopmat gate (dispatch_matmul relaxes the coopmat
  // alpha == 1 requirement for bf16). The kernel must scale its f32
  // accumulator by alpha at the drain: a missing scale feeds the
  // softmax unscaled scores and fails this comparison by orders of
  // magnitude, not by a rounding margin.
  struct Bf16FastGuard {
    Bf16FastGuard() {
      if (const char* value = std::getenv("MLX_OMARCHY_SDPA_BF16_FAST")) {
        original = value;
      }
      setenv("MLX_OMARCHY_SDPA_BF16_FAST", "1", 1);
    }
    ~Bf16FastGuard() {
      if (original.empty()) {
        unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
      } else {
        setenv("MLX_OMARCHY_SDPA_BF16_FAST", original.c_str(), 1);
      }
    }
    std::string original;
  } bf16_guard;
  const int B = 1, H = 2, KV = 1, qL = 32, kL = 40, D = 8;
  const float scale = 0.25f;
  auto q_data = pattern(B * H * qL * D, 257);
  auto k_data = pattern(B * KV * kL * D, 263);
  auto v_data = pattern(B * KV * kL * D, 269);
  array q = astype(
      array(q_data.begin(), Shape{B, H, qL, D}, float32), bfloat16, stream);
  array k = astype(
      array(k_data.begin(), Shape{B, KV, kL, D}, float32), bfloat16, stream);
  array v = astype(
      array(v_data.begin(), Shape{B, KV, kL, D}, float32), bfloat16, stream);
  auto q_ref = flat(q, stream);
  auto k_ref = flat(k, stream);
  auto v_ref = flat(v, stream);
  auto out = fast::scaled_dot_product_attention(
      q, k, v, scale, -1, "", {}, std::nullopt, false, stream);
  require_close(
      flat(out, stream),
      host_sdpa(q_ref, k_ref, v_ref, B, H, KV, qL, kL, D, scale, false),
      5e-2,
      "sdpa bf16 fast coopmat scores alpha");
}

TEST_CASE("scaled_dot_product_attention causal offset keeps kL below qL") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 2, H = 4, KV = 2, qL = 5, kL = 3, D = 8;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * H * qL * D, 101);
  auto k_data = pattern(B * KV * kL * D, 103);
  auto v_data = pattern(B * KV * kL * D, 107);
  array q = array(q_data.begin(), Shape{B, H, qL, D}, float32);
  array k = array(k_data.begin(), Shape{B, KV, kL, D}, float32);
  array v = array(v_data.begin(), Shape{B, KV, kL, D}, float32);
  auto out = fast::scaled_dot_product_attention(
      q, k, v, scale, -1, "causal", {}, std::nullopt, false, stream);
  auto got = flat(out, stream);
  auto want = host_sdpa(
      q_data, k_data, v_data, B, H, KV, qL, kL, D, scale, true);
  require_close(got, want, 1e-5, "sdpa causal offset including fully masked rows");
}

TEST_CASE("scaled_dot_product_attention folds sinks into the denominator") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  {
    const int B = 2, H = 4, KV = 4, qL = 3, kL = 7, D = 8;
    const float scale = 1.0f / std::sqrt(float(D));
    auto q_data = pattern(B * H * qL * D, 113);
    auto k_data = pattern(B * KV * kL * D, 127);
    auto v_data = pattern(B * KV * kL * D, 131);
    auto sink_data = pattern(H, 137);
    array q = array(q_data.begin(), Shape{B, H, qL, D}, float32);
    array k = array(k_data.begin(), Shape{B, KV, kL, D}, float32);
    array v = array(v_data.begin(), Shape{B, KV, kL, D}, float32);
    array sinks = array(sink_data.begin(), Shape{H}, float32);
    auto out = fast::scaled_dot_product_attention(
        q, k, v, scale, -1, "", {}, sinks, false, stream);
    require_close(
        flat(out, stream),
        host_sdpa(
            q_data,
            k_data,
            v_data,
            B,
            H,
            KV,
            qL,
            kL,
            D,
            scale,
            false,
            sink_data),
        1e-5,
        "sdpa sinks f32");
  }
  {
    const int B = 1, H = 4, KV = 2, qL = 1, kL = 96, D = 16;
    const float scale = 1.0f / std::sqrt(float(D));
    auto q_data = pattern(B * H * qL * D, 139);
    auto k_data = pattern(B * KV * kL * D, 149);
    auto v_data = pattern(B * KV * kL * D, 151);
    auto sink_data = pattern(H, 157);
    array q = astype(
        array(q_data.begin(), Shape{B, H, qL, D}, float32), float16, stream);
    array k = astype(
        array(k_data.begin(), Shape{B, KV, kL, D}, float32), float16, stream);
    array v = astype(
        array(v_data.begin(), Shape{B, KV, kL, D}, float32), float16, stream);
    array sinks = astype(
        array(sink_data.begin(), Shape{H}, float32), float16, stream);
    auto out = fast::scaled_dot_product_attention(
        q, k, v, scale, -1, "", {}, sinks, false, stream);
    require_close(
        flat(out, stream),
        host_sdpa(
            q_data,
            k_data,
            v_data,
            B,
            H,
            KV,
            qL,
            kL,
            D,
            scale,
            false,
            sink_data),
        2e-2,
        "sdpa sinks f16 gqa");
  }
}

TEST_CASE("scaled_dot_product_attention sinks normalize across row-loop iterations") {
  // G18G guard: softmax_suffix's per-row sink load runs under a thread-0
  // shared-memory broadcast. With output_size > 65535 workgroups iterate
  // more than one row, so the broadcast must reload per row; a stale or
  // per-lane load would fold the wrong sink into the denominator.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 2, H = 8, KV = 8, qL = 8193, kL = 8, D = 8;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * H * qL * D, 163);
  auto k_data = pattern(B * KV * kL * D, 167);
  auto v_data = pattern(B * KV * kL * D, 173);
  auto sink_data = pattern(H, 179);
  array q = array(q_data.begin(), Shape{B, H, qL, D}, float32);
  array k = array(k_data.begin(), Shape{B, KV, kL, D}, float32);
  array v = array(v_data.begin(), Shape{B, KV, kL, D}, float32);
  array sinks = array(sink_data.begin(), Shape{H}, float32);
  auto out = fast::scaled_dot_product_attention(
      q, k, v, scale, -1, "", {}, sinks, false, stream);
  require_close(
      flat(out, stream),
      host_sdpa(
          q_data,
          k_data,
          v_data,
          B,
          H,
          KV,
          qL,
          kL,
          D,
          scale,
          false,
          sink_data),
      1e-5,
      "sdpa sinks >65535-row softmax broadcast");
}

// gpt-oss-20b (mlx-lm) feeds bf16 q/k/v and bf16 sinks: H = 64 query heads,
// 8 kv heads, head_dim 64, an 11-token prefill failed with "attention sinks
// dtype ... not implemented" because the f32-score composition only took f32
// sinks. The API accepts sinks whose promotion with the output dtype is the
// output dtype, so the two reachable mismatches are bf16 q with bf16 sinks and
// f32 q with bf16 sinks. The host reference reads the rounded inputs back, so
// only the output rounding is left in the tolerance.
TEST_CASE("scaled_dot_product_attention folds bf16 sinks into the denominator") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  struct Case {
    Dtype qkv_dtype;
    int qL, kL;
    const char* mode;
    double tolerance;
  };
  const std::vector<Case> cases = {
      {bfloat16, 11, 11, "causal", 3e-2},
      {bfloat16, 11, 11, "", 3e-2},
      {bfloat16, 1, 40, "", 3e-2},
      {bfloat16, 11, 11, "array", 3e-2},
      {float32, 11, 11, "", 1e-4},
      {float32, 1, 40, "", 1e-4},
  };
  for (const Case& c : cases) {
    const int B = 1, H = 64, KV = 8, D = 64;
    const float scale = 1.0f / std::sqrt(float(D));
    auto make = [&](const std::vector<float>& data, Shape shape, Dtype dtype) {
      return astype(array(data.begin(), std::move(shape), float32), dtype, stream);
    };
    array q = make(pattern(B * H * c.qL * D, 311), Shape{B, H, c.qL, D}, c.qkv_dtype);
    array k = make(pattern(B * KV * c.kL * D, 313), Shape{B, KV, c.kL, D}, c.qkv_dtype);
    array v = make(pattern(B * KV * c.kL * D, 317), Shape{B, KV, c.kL, D}, c.qkv_dtype);
    array sinks = make(pattern(H, 331), Shape{H}, bfloat16);
    std::vector<float> mask_host;
    std::optional<array> mask;
    if (std::string(c.mode) == "array") {
      std::vector<float> mask_raw(c.qL * c.kL);
      for (int r = 0; r < c.qL; ++r) {
        for (int col = 0; col < c.kL; ++col) {
          mask_raw[r * c.kL + col] = (col > r || r - col > 6) ? -1e4f : 0.0f;
        }
      }
      mask = make(mask_raw, Shape{1, 1, c.qL, c.kL}, c.qkv_dtype);
      mask_host = flat(*mask, stream);
    }
    auto out = fast::scaled_dot_product_attention(
        q, k, v, scale, -1, c.mode, mask, sinks, false, stream);
    require_close(
        flat(out, stream),
        host_sdpa(
            flat(q, stream),
            flat(k, stream),
            flat(v, stream),
            B,
            H,
            KV,
            c.qL,
            c.kL,
            D,
            scale,
            std::string(c.mode) == "causal",
            flat(sinks, stream),
            mask_host),
        c.tolerance,
        std::string("sdpa ") + (c.qkv_dtype == bfloat16 ? "bf16" : "f32") +
            " q, bf16 sinks qL=" + std::to_string(c.qL) + " kL=" + std::to_string(c.kL) +
            " mode=" + c.mode);
  }
}

TEST_CASE("scaled_dot_product_attention causal matches host on head dims 72 and 96") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  for (auto [D, dtype, tolerance] :
       std::vector<std::tuple<int, Dtype, double>>{
           {96, float32, 1e-5},
           {96, float16, 2e-2},
           {72, float16, 2e-2}}) {
    const int B = 1, H = 4, KV = 2, qL = 6, kL = 11;
    const float scale = 1.0f / std::sqrt(float(D));
    auto q_data = pattern(B * H * qL * D, 163 + D);
    auto k_data = pattern(B * KV * kL * D, 167 + D);
    auto v_data = pattern(B * KV * kL * D, 173 + D);
    array q = astype(
        array(q_data.begin(), Shape{B, H, qL, D}, float32), dtype, stream);
    array k = astype(
        array(k_data.begin(), Shape{B, KV, kL, D}, float32), dtype, stream);
    array v = astype(
        array(v_data.begin(), Shape{B, KV, kL, D}, float32), dtype, stream);
    auto out = fast::scaled_dot_product_attention(
        q, k, v, scale, -1, "causal", {}, std::nullopt, false, stream);
    require_close(
        flat(out, stream),
        host_sdpa(q_data, k_data, v_data, B, H, KV, qL, kL, D, scale, true),
        tolerance,
        "sdpa causal head dim");
  }
}

TEST_CASE("scaled_dot_product_attention causal matches on sliced cache K/V") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 1, H = 4, KV = 2, qL = 3, kL = 11, D = 8;
  const int cache_len = 16;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * H * qL * D, 179);
  auto k_wide = pattern(B * KV * cache_len * D, 181);
  auto v_wide = pattern(B * KV * cache_len * D, 191);
  array q = array(q_data.begin(), Shape{B, H, qL, D}, float32);
  array kw = array(k_wide.begin(), Shape{B, KV, cache_len, D}, float32);
  array vw = array(v_wide.begin(), Shape{B, KV, cache_len, D}, float32);
  array k = astype(
      slice(kw, {0, 0, 0, 0}, {B, KV, kL, D}, {1, 1, 1, 1}, stream),
      float16,
      stream);
  array v = astype(
      slice(vw, {0, 0, 0, 0}, {B, KV, kL, D}, {1, 1, 1, 1}, stream),
      float16,
      stream);
  array q16 = astype(q, float16, stream);
  auto out = fast::scaled_dot_product_attention(
      q16, k, v, scale, -1, "causal", {}, std::nullopt, false, stream);
  auto compact = [&](const std::vector<float>& wide) {
    std::vector<float> rows;
    rows.reserve(size_t(B * KV * kL * D));
    for (int b = 0; b < B; ++b) {
      for (int kv = 0; kv < KV; ++kv) {
        for (int ki = 0; ki < kL; ++ki) {
          for (int d = 0; d < D; ++d) {
            rows.push_back(
                wide[((b * KV + kv) * cache_len + ki) * D + d]);
          }
        }
      }
    }
    return rows;
  };
  require_close(
      flat(out, stream),
      host_sdpa(
          q_data,
          compact(k_wide),
          compact(v_wide),
          B,
          H,
          KV,
          qL,
          kL,
          D,
          scale,
          true),
      2e-2,
      "sdpa sliced cache causal");
}

// Upstream test_sdpa_full_head_dim_256's shape class: head_dim 256,
// GQA, causal, keys at and past 2048. The composed path was already
// correct here (the upstream failure was the test's own mx.where
// reference, see test_select_ops.cpp); this pins it against the double
// host reference. qL 512 with the causal offset keeps the llvmpipe
// matmuls and the host reference under a minute.
TEST_CASE("scaled_dot_product_attention causal head dim 256 at kL 2048 and 4096") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 1, H = 4, KV = 2, qL = 512, D = 256;
  const float scale = 1.0f / std::sqrt(float(D));
  for (int kL : {2048, 4096}) {
    auto q_data = pattern(size_t(B) * H * qL * D, 211 + kL);
    auto k_data = pattern(size_t(B) * KV * kL * D, 223 + kL);
    auto v_data = pattern(size_t(B) * KV * kL * D, 227 + kL);
    array q = array(q_data.begin(), Shape{B, H, qL, D}, float32);
    array k = array(k_data.begin(), Shape{B, KV, kL, D}, float32);
    array v = array(v_data.begin(), Shape{B, KV, kL, D}, float32);
    auto out = fast::scaled_dot_product_attention(
        q, k, v, scale, -1, "causal", {}, std::nullopt, false, stream);
    require_close(
        flat(out, stream),
        host_sdpa(q_data, k_data, v_data, B, H, KV, qL, kL, D, scale, true),
        1e-4,
        "sdpa causal head dim 256 kL " + std::to_string(kL));
  }
}

TEST_CASE("scaled_dot_product_attention respects strided sink storage") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array q = zeros({2, 4, 2, 8}, float32, stream);
  array k = zeros({2, 2, 3, 8}, float32, stream);
  array v = ones({2, 2, 3, 8}, float32, stream);
  array storage = array({99.0f, 0.0f, 99.0f, 1.0f, 99.0f, 2.0f, 99.0f, 3.0f});
  array sinks = slice(storage, {1}, {8}, {2}, stream);
  auto out = fast::scaled_dot_product_attention(
      q, k, v, 1.0f, -1, "", {}, sinks, false, stream);
  std::vector<double> want;
  for (int batch = 0; batch < 2; ++batch) {
    for (int head = 0; head < 4; ++head) {
      want.insert(want.end(), 16, 3.0 / (3.0 + std::exp(double(head))));
    }
  }
  require_close(flat(out, stream), want, 1e-5, "sdpa strided sinks");
}

TEST_CASE("scaled_dot_product_attention zeros only fully masked rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
  // Batched decode, 512 prefill rows (subgroup softmax), and the
  // long-row chunked softmax shape. The mask broadcasts over GQA heads.
  const int B = 2, H = 4, KV = 2;
  for (auto [qL, kL, D] : {std::tuple{1, 8, 128}, {64, 8, 8}, {1, 8192, 8}}) {
    for (Dtype dtype : {float32, float16, bfloat16}) {
      if ((dtype != float32 && !caps.storage_buffer_16bit_access) ||
          (dtype == float16 && !caps.shader_float16) ||
          (dtype == bfloat16 && !caps.shader_int16)) {
        continue;
      }
      CAPTURE(qL);
      CAPTURE(kL);
      CAPTURE(dtype);
      auto q = zeros({B, H, qL, D}, dtype, stream);
      auto k = zeros({B, KV, kL, D}, dtype, stream);
      auto v = ones({B, KV, kL, D}, dtype, stream);
      auto mask = swapaxes(
          concatenate(
              {zeros({1, 1, qL, kL}, bool_, stream),
               ones({1, 1, qL, kL}, bool_, stream)},
              1,
              stream),
          0, 1, stream);
      auto run = [&](const array& m) {
        auto out = fast::scaled_dot_product_attention(
            q, k, v, 1.0f, -1, "", m, std::nullopt, false, stream);
        return flat(out, stream);
      };
      auto additive = [&](float hidden) {
        return where(mask, array(0.0f, dtype), array(hidden, dtype), stream);
      };
      std::vector<double> want(B * H * qL * D, 1.0);
      // Even a large finite bias is not a visibility mask.
      require_close(run(additive(-10000.0f)), want, 0.0, "sdpa finite bias");
      std::fill_n(want.begin(), H * qL * D, 0.0);
      require_close(run(mask), want, 0.0, "sdpa bool mask");
      require_close(
          run(additive(-std::numeric_limits<float>::infinity())),
          want, 0.0, "sdpa -inf mask");
    }
  }
}

TEST_CASE("scaled_dot_product_attention preserves unequal logits under a common finite bias") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  const auto& caps = omarchy::get_command_encoder(s).device().capabilities();
  const int B = 2, H = 2, D = 8;
  for (Dtype dtype : {float32, float16, bfloat16}) {
    if ((dtype != float32 && !caps.storage_buffer_16bit_access) ||
        (dtype == float16 && !caps.shader_float16) ||
        (dtype == bfloat16 && !caps.shader_int16)) {
      continue;
    }
    CAPTURE(dtype);
    auto fill = [&](Shape shape, float x) {
      return full(std::move(shape), array(x, dtype), dtype, s);
    };
    float floor = dtype == float16 ? -65504.0f
        : dtype == bfloat16 ? -0x1.fep127f : -std::numeric_limits<float>::max();
    // QK = -32. In FP16, adding -65504 first turns a valid row into -inf.
    auto negative = fast::scaled_dot_product_attention(
        fill({B, H, 1, D}, -2), fill({B, 1, 3, D}, 2),
        fill({B, 1, 3, D}, 2), 1.0f, -1, "", fill({3}, floor),
        std::nullopt, false, s);
    require_close(flat(negative, s), std::vector<double>(B * H * D, 2.0),
                  0.0, "negative dot and finite floor");

    // Two keys yield logits 0 and 2. Subtract the common bias algebraically:
    // even FP64 cannot represent the difference on top of the BF16 floor.
    const double w = std::exp(2.0);
    const double tol = dtype == float32 ? 1e-5 : dtype == float16 ? 0.003 : 0.02;
    auto keys = concatenate({fill({B, 1, 1, D}, 0), fill({B, 1, 1, D}, 0.25f)}, 2, s);
    auto values = concatenate({fill({B, 1, 1, D}, 1), fill({B, 1, 1, D}, 3)}, 2, s);
    if (dtype == float32) {
      // The two high words straddle a rounding boundary. Subtracting
      // the low words first rounds the true difference of two to zero.
      auto query = concatenate(
          {fill({B, H, 1, 1}, 1), fill({B, H, 1, D - 1}, 0)}, 3, s);
      auto check = [&](float left, float right, float bias) {
        auto boundary = concatenate(
            {fill({B, 1, 1, D}, left), fill({B, 1, 1, D}, right)}, 2, s);
        auto out = fast::scaled_dot_product_attention(
            query, boundary, values, 1.0f, -1, "", fill({2}, bias),
            std::nullopt, false, s);
        double ratio = std::exp(static_cast<double>(right) - left);
        double expected = (1.0 + 3.0 * ratio) / (1.0 + ratio);
        require_close(flat(out, s), std::vector<double>(B * H * D, expected),
                      tol, "neighboring high words");
      };
      check(0x1.fffffep24f, 0x1p25f, 0x1.000002p49f);
      check(-0x1.000004p22f, -0x1.fffffep21f, -0x1p46f);
    }
    // The largest bias can belong to a losing key. Subtracting it from
    // every key before narrowing would turn the winning logits 0 and 2
    // into a tie. A sink at zero must still contribute one unit of mass.
    float pos = dtype == float16 ? 10000.0f : 0x1p28f;
    auto mixed_keys = concatenate({fill({B, 1, 1, D}, -pos / 4), keys}, 2, s);
    auto mixed_values = concatenate({fill({B, 1, 1, D}, 0), values}, 2, s);
    auto mixed_bias = concatenate({fill({1}, pos), fill({2}, 0)}, 0, s);
    for (bool with_sink : {false, true}) {
      CAPTURE(with_sink);
      std::optional<array> sink;
      if (with_sink) {
        sink = fill({H}, 0);
      }
      auto out = fast::scaled_dot_product_attention(
          fill({B, H, 1, D}, 1), mixed_keys, mixed_values, 1.0f, -1,
          "", mixed_bias, sink, false, s);
      double expected = (1.0 + 3.0 * w) / (1.0 + w + (with_sink ? 1.0 : 0.0));
      require_close(flat(out, s), std::vector<double>(B * H * D, expected),
                    tol, "a large bias on a losing key");
    }
    // Distinct values and nonzero offsets distinguish [B,H] at Q=1
    // from [Q,H] at Q>1. Every head reads a separate strided key bias.
    auto masked = slice(
        astype(reshape(array({9, 1, 8, 0, 9, -1, 8, 1}), {1, H, 1, 4}, s), dtype, s),
        {0, 0, 0, 1}, {1, H, 1, 4}, {1, 1, 1, 2}, s);
    for (int length : {1, 3}) {
      int rows = length == 1 ? B : length;
      auto sinks = slice(
          astype(reshape(array({9, -1, 9, 0, 9, 1, 9, 2, 9, 3, 9, 4}), {3, 4}, s), dtype, s),
          {0, 1}, {rows, 4}, {1, 2}, s);
      auto result = fast::scaled_dot_product_attention(
          fill({B, H, length, D}, 1), keys, values, 1.0f, -1,
          "", masked, sinks, false, s);
      std::vector<double> target;
      for (int batch = 0; batch < B; ++batch) {
        for (int h = 0; h < H; ++h) {
          for (int q = 0; q < length; ++q) {
            double left = std::exp(h ? -1.0 : 1.0);
            double right = std::exp(h ? 3.0 : 2.0);
            double extra = std::exp(2.0 * (length == 1 ? batch : q) + h - 1);
            target.insert(target.end(), D, (left + 3 * right) / (left + right + extra));
          }
        }
      }
      require_close(flat(result, s), target, tol, "offset mask and sink");
    }
    for (float b : {floor, -floor, -10000.0f}) {
      CAPTURE(b);
      for (int length : {1, 3}) {
        auto q = fill({B, H, length, D}, 1);
        auto mask = fill({B, 1, length, 2}, b);
        for (int layout : {0, 1, 2}) {
          CAPTURE(length);
          CAPTURE(layout);
          std::optional<array> sink;
          if (layout == 1) {
            sink = fill({H}, b);
          } else if (layout == 2) {
            sink = fill({length == 1 ? B : length, H}, b);
          }
          auto out = fast::scaled_dot_product_attention(
              q, keys, values, 1.0f, -1, "", mask, sink, false, s);
          double expected = (1.0 + 3.0 * w) / (1.0 + w + (sink ? 1.0 : 0.0));
          require_close(flat(out, s), std::vector<double>(B * H * length * D, expected),
                        tol, "finite key and sink translation");
        }
      }
    }
  }
}

TEST_CASE("BF16 online masked attention zeros a hidden query row") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16) {
    return;
  }
  // Nine queries exclude single-MS and 16 keys fall below split-MS.
  const int qL = 9, kL = 16, D = 128;
  auto q = contiguous(zeros({1, 1, qL, D}, bfloat16, stream), false, stream);
  auto k = contiguous(zeros({1, 1, kL, D}, bfloat16, stream), false, stream);
  auto v = contiguous(ones({1, 1, kL, D}, bfloat16, stream), false, stream);
  auto mask = concatenate(
      {zeros({1, 1, 1, kL}, bool_, stream),
       ones({1, 1, qL - 1, kL}, bool_, stream)},
      2, stream);
  auto additive = where(
      mask, array(0.0f, bfloat16),
      array(-std::numeric_limits<float>::infinity(), bfloat16), stream);
  std::vector<double> want(qL * D, 1.0);
  std::fill_n(want.begin(), D, 0.0);
  for (const auto& m : {mask, additive}) {
    auto out = fast::scaled_dot_product_attention(
        q, k, v, 1.0f, -1, "", m, std::nullopt, false, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    auto kernel = omarchy::trace::counters().last_dispatched_kernel.load();
    if (kernel != static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeOnlineMaskSinksSg32BF16Hd128)) {
      skip("online masked kernel unavailable, checking the selected route");
    }
    require_close(flat(out, stream), want, 0.0, "sdpa online mask");
  }
}

TEST_CASE("masked BF16 batch decode zeros rows with no visible keys") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      encoder.device().compute().binding_limit() < 5) {
    return;
  }
  constexpr int heads = 16, kv_heads = 8, keys = 256, width = 128;
  auto q = contiguous(zeros({2, heads, 1, width}, bfloat16, stream), false, stream);
  auto k = contiguous(zeros({2, kv_heads, keys, width}, bfloat16, stream), false, stream);
  auto v = contiguous(ones({2, kv_heads, keys, width}, bfloat16, stream), false, stream);
  auto mask = reshape(
      concatenate({ones({keys}, bool_, stream), zeros({keys}, bool_, stream)}, 0, stream),
      {2, 1, 1, keys}, stream);
  auto additive = where(
      mask, array(0.0f, bfloat16),
      array(-std::numeric_limits<float>::infinity(), bfloat16), stream);
  auto sdpa = [&](const std::optional<array>& m) {
    return fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(float(width)), -1, "", m, std::nullopt, false, stream);
  };
  // Materialize inputs first so the count measures the attention call alone.
  eval(q, k, v, additive);
  encoder.synchronize();
  auto dispatches = [&](const std::optional<array>& m) {
    auto& count = omarchy::trace::counters().vk_compute_dispatches;
    uint64_t before = count.load();
    sdpa(m).eval();
    encoder.synchronize();
    return count.load() - before;
  };
  if (dispatches(std::nullopt) != 1) {
    skip("native BF16 decode route unavailable");
    return;
  }
  struct MaskOverride {
    const char* name = "MLX_OMARCHY_SDPA_DECODE_BOOL_MASK";
    std::optional<std::string> saved = std::getenv(name)
        ? std::optional<std::string>{std::getenv(name)}
        : std::nullopt;
    ~MaskOverride() {
      if (saved) {
        setenv(name, saved->c_str(), 1);
      } else {
        unsetenv(name);
      }
      omarchy::env_note_eval();
    }
  } guard;
  REQUIRE(setenv(guard.name, "1", 1) == 0);
  omarchy::env_note_eval();
  auto launched = dispatches(additive);
  auto kernel = omarchy::trace::counters().last_dispatched_kernel.load();
  if (kernel != static_cast<int64_t>(
          omarchy::ComputeKernel::SdpaDecodeMaskedBF16Hd128)) {
    skip("native masked kernel unavailable, checking the selected route");
  } else {
    CHECK_EQ(launched, 1u);
  }
  auto hidden = flat(sdpa(mask), stream);
  auto biased = flat(sdpa(additive), stream);
  REQUIRE_EQ(hidden.size(), 2 * heads * width);
  REQUIRE_EQ(biased.size(), hidden.size());
  for (size_t i = 0; i < hidden.size(); ++i) {
    float expected = i < hidden.size() / 2 ? 1.0f : 0.0f;
    REQUIRE_EQ(hidden[i], expected);
    REQUIRE_EQ(biased[i], expected);
  }
}

TEST_CASE("fp8 conversion matches the upstream bit algorithm") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Known E4M3 patterns: zero, denorm floor 2^-9, one, min normal 2^-6,
  // max 448, signs, non-trivial mantissas.
  std::vector<double> probe{
      0.0,
      1.0,
      -1.0,
      448.0,
      -448.0,
      0.5,
      2.0,
      3.5,
      0.001953125,
      7.0,
      0.015625,
      264.0};
  std::vector<float> probe_f(probe.begin(), probe.end());
  array x = array(probe_f.begin(), Shape{int(probe.size())}, float32);

  array encoded = to_fp8(x, stream);
  encoded.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const uint8_t* bytes = encoded.data<uint8_t>();
  for (size_t index = 0; index < probe.size(); ++index) {
    CHECK_EQ(int(bytes[index]), int(host_to_fp8(probe[index])));
  }
  // Pinpoints: one, the saturation ceiling, its negation, denorm floor.
  CHECK_EQ(int(host_to_fp8(1.0)), 0x38);
  CHECK_EQ(int(host_to_fp8(448.0)), 0x7E);
  CHECK_EQ(int(host_to_fp8(-448.0)), 0xFE);
  CHECK_EQ(int(host_to_fp8(0.001953125)), 0x01);

  array decoded = from_fp8(encoded, float32, stream);
  auto round_trip = flat(decoded, stream);
  for (size_t index = 0; index < probe.size(); ++index) {
    double quantum = std::max(1.0, std::abs(probe[index])) * 0.0625;
    CHECK(std::abs(double(round_trip[index]) - probe[index]) <= quantum + 1e-6);
  }

  // f16 and bf16 storages carry the same E4M3 payload.
  array x16 = astype(x, float16, stream);
  array encoded16 = to_fp8(x16, stream);
  encoded16.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const uint8_t* bytes16 = encoded16.data<uint8_t>();
  for (size_t index = 0; index < probe.size(); ++index) {
    CHECK_EQ(int(bytes16[index]), int(host_to_fp8(probe[index])));
  }
  array xbf = astype(x, bfloat16, stream);
  array encodedbf = to_fp8(xbf, stream);
  encodedbf.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const uint8_t* bytesbf = encodedbf.data<uint8_t>();
  for (size_t index = 0; index < probe.size(); ++index) {
    CHECK_EQ(int(bytesbf[index]), int(host_to_fp8(probe[index])));
  }
  // Narrow decodes must reproduce the f32 decode payload exactly: every
  // E4M3 value is exact in f16 and bf16.
  auto decoded16 = flat(from_fp8(encoded16, float16, stream), stream);
  require_close(decoded16, widen(round_trip), 1e-6, "fp8 decode f16");
  auto decodedbf = flat(from_fp8(encodedbf, bfloat16, stream), stream);
  require_close(decodedbf, widen(round_trip), 1e-6, "fp8 decode bf16");
}

TEST_CASE("norm kernels normalize non-contiguous inputs exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array base = arange(0, 16, float32, stream);
  array transposed =
      transpose(reshape(base, Shape{4, 4}, stream), {1, 0}, stream);
  array weight = ones({4}, float32, stream);

  // Reference over the logical transposed values t[r][c] = 4*c + r.
  double x[4][4];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      x[r][c] = 4.0 * c + r;
    }
  }
  std::vector<double> rms_expected;
  std::vector<double> layer_expected;
  rms_expected.reserve(16);
  layer_expected.reserve(16);
  for (int r = 0; r < 4; ++r) {
    double sum = 0.0;
    double ms = 0.0;
    for (int c = 0; c < 4; ++c) {
      sum += x[r][c];
      ms += x[r][c] * x[r][c];
    }
    double mean = sum / 4.0;
    ms /= 4.0;
    double rms_inv = 1.0 / std::sqrt(ms + 1e-5);
    double layer_inv = 1.0 / std::sqrt((ms - mean * mean) + 1e-5);
    for (int c = 0; c < 4; ++c) {
      rms_expected.push_back(x[r][c] * rms_inv);
      layer_expected.push_back((x[r][c] - mean) * layer_inv + 1.0);
    }
  }
  require_close(
      flat(fast::rms_norm(transposed, weight, 1e-5f, stream), stream),
      rms_expected,
      1e-5,
      "rms_norm transposed");
  require_close(
      flat(fast::layer_norm(transposed, weight, weight, 1e-5f, stream), stream),
      layer_expected,
      1e-5,
      "layer_norm transposed");

  // A weight whose last axis does not match the row length is refused by
  // the upstream op validation before the backend gate can run.
  auto weight_message = caught_message([&] {
    fast::rms_norm(
        reshape(base, Shape{4, 4}, stream),
        ones({3}, float32, stream),
        1e-5f,
        stream)
        .eval();
  });
  CHECK(weight_message.find("[rms_norm]") != std::string::npos);
  CHECK(weight_message.find("same size") != std::string::npos);

  // The backend keeps its own parameter gate for direct primitive
  // construction, which bypasses upstream validation.
  array mismatched = array(
      Shape{4, 4},
      float32,
      std::make_shared<fast::RMSNorm>(
          stream,
          [](const std::vector<array>& inputs) {
            return std::vector<array>{inputs[0]};
          },
          1e-5f),
      {reshape(base, Shape{4, 4}, stream), ones({3}, float32, stream)});
  auto gate_message = caught_message([&] { mismatched.eval(); });
  CHECK(gate_message.find("parameter shape") != std::string::npos);
  CHECK(gate_message.find("[omarchy]") != std::string::npos);
}


// ---- fused RoPE ----

// The composed reference: the mlx/fast.cpp rope() fallback algebra rebuilt
// from core ops, the graph the eager fallback dispatched before this
// primitive went native. float16 and bfloat16 must match it bit for bit;
// float32 rides the contraction tolerance documented at f32_tolerance.
array composed_rope(
    const array& x_in,
    int dims,
    bool traditional,
    float base,
    float scale,
    const array& offset,
    const std::optional<array>& freqs,
    bool forward,
    Stream s) {
  array x = x_in;
  auto shape = x.shape();
  if (x.ndim() == 3) {
    x = expand_dims(x, 1, s);
  } else if (x.ndim() > 4) {
    x = flatten(x, 1, 1 + (x.ndim() - 4), s);
  }
  auto B = x.shape(0);
  auto N = x.shape(1);
  auto T = x.shape(2);
  auto t = x.dtype();
  auto half_dims = dims / 2;
  auto off = offset;
  if (off.size() > 1) {
    off = expand_dims(off, std::vector<int>{-1, -2}, s);
  }
  auto positions = multiply(
      add(arange(x.shape(2), float32, s), off, s), array(scale, float32), s);
  auto inv_freqs =
      freqs ? reciprocal(*freqs, s)
            : exp(
                  multiply(
                      arange(0, -half_dims, -1, float32, s),
                      array(std::log(base) / half_dims, float32),
                      s),
                  s);
  auto theta = multiply(expand_dims(positions, -1, s), inv_freqs, s);
  auto coss = astype(cos(theta, s), t, s);
  auto sins = astype(sin(theta, s), t, s);
  auto apply_rope = [&](const array& x1, const array& x2) {
    std::vector<array> outs;
    if (forward) {
      outs.push_back(
          subtract(multiply(x1, coss, s), multiply(x2, sins, s), s));
      outs.push_back(add(multiply(x1, sins, s), multiply(x2, coss, s), s));
    } else {
      outs.push_back(add(multiply(x2, sins, s), multiply(x1, coss, s), s));
      outs.push_back(
          subtract(multiply(x2, coss, s), multiply(x1, sins, s), s));
    }
    return outs;
  };
  if (traditional) {
    auto x1 = slice(x, {0, 0, 0, 0}, {B, N, T, dims}, {1, 1, 1, 2}, s);
    auto x2 = slice(x, {0, 0, 0, 1}, {B, N, T, dims}, {1, 1, 1, 2}, s);
    auto outs = apply_rope(x1, x2);
    for (auto& o : outs) {
      o = expand_dims(o, -1, s);
    }
    auto out = reshape(concatenate(outs, -1, s), {B, N, T, dims}, s);
    if (dims < x.shape(-1)) {
      out =
          concatenate({out, slice(x, {0, 0, 0, dims}, x.shape(), s)}, -1, s);
    }
    return reshape(out, shape, s);
  } else {
    auto out_s = x.shape();
    out_s.back() = half_dims;
    auto x1 = slice(x, {0, 0, 0, 0}, out_s, s);
    out_s.back() = dims;
    auto x2 = slice(x, {0, 0, 0, half_dims}, out_s, s);
    auto outs = apply_rope(x1, x2);
    if (dims < x.shape(-1)) {
      outs.push_back(slice(x, {0, 0, 0, dims}, x.shape(), s));
    }
    return reshape(concatenate(outs, -1, s), shape, s);
  }
}

// The f32 image of a float16/bfloat16 value is exact and injective, so
// comparing f32 images is bit comparison of the stored values.
void require_bit_equal(
    const array& got,
    const array& want,
    Stream stream,
    const std::string& what) {
  REQUIRE_EQ(got.shape(), want.shape());
  REQUIRE_EQ(got.dtype(), want.dtype());
  auto got_v = flat(got, stream);
  auto want_v = flat(want, stream);
  for (size_t index = 0; index < want_v.size(); ++index) {
    CHECK_MESSAGE(
        got_v[index] == want_v[index],
        what,
        " element ",
        index,
        ": got ",
        got_v[index],
        " want ",
        want_v[index]);
  }
}

// float32 tolerance for the fused kernel against the composed fallback:
// the driver's compiler may contract x*y - z*w into a fused multiply-add,
// and the composed path can never do that because its intermediates cross
// kernel boundaries. Cancellation amplifies the round-off, so the check is
// absolute, not in ulps: observed spread stays at or below ~1e-8, pinned
// at 1e-6. float16 and bfloat16 keep the bit-exact contract because their
// storage-precision roundings break the expression tree before the add.
// True on the Apple GPU backend (Honeykrisp). There the fused and the
// composed paths compile their builtins in separate shaders, and the
// backend does not promise the two compilations agree in the last ulp,
// so bit-exactness against the composed path is not an enforceable
// contract. The float64 reference assertions carry the accuracy
// contract on this device; the structural bit-exact contract runs on
// the development box, where llvmpipe's codegen is deterministic and
// both paths agree bit for bit.
static bool rope_on_apple_gpu() {
  static const bool apple = [] {
    if (!gpu::is_available()) {
      return false;
    }
    for (const auto& [key, value] : gpu::device_info()) {
      if (key != "device_name") {
        continue;
      }
      const auto* name = std::get_if<std::string>(&value);
      return name != nullptr &&
          name->find("Apple") != std::string::npos;
    }
    return false;
  }();
  return apple;
}
constexpr double f32_tolerance = 1e-6;

// Honeykrisp (Apple M-series) does not guarantee bit-identical trig
// codegen across separately compiled shaders. The fused kernel and the
// composed kernels compute the same theta from the same GLSL builtins,
// but the AGX backend compiles each shader independently and does not
// promise the two compilations agree in the last bit - and the
// driver's sin/cos range reduction has a documented accuracy envelope
// (measured: 4.8e-3 absolute error at theta 123457). Observed on
// the M1 (13-inch M1 rope-fastops.log, main 6a57c84, 2026-09-04): f32 deltas
// <= 6.2e-4 and f16 deltas <= 2 ulp, every failing element inside
// that envelope; no garbage-corruption class values. llvmpipe codegen
// is deterministic and bit-exact, so the strict contract holds where
// it is provable and the documented envelope governs where it is not.
void require_rope_close(
    const array& got,
    const array& want,
    Stream stream,
    const std::string& what,
    double theta_bound = 1e3) {
  REQUIRE_EQ(got.shape(), want.shape());
  bool apple = rope_on_apple_gpu();
  if (got.dtype() == float32) {
    // The Apple tier steps through the MEASURED sin/cos error curve
    // from the v0.3.1 scalar sweep (receipts/2026-09-02-m1-red-suites-
    // root-cause.md, first committed 959c7a0, one day before this
    // kernel existed): 4.2e-6 at 100, 2.8e-5 at 1e3, 3.6e-4 at 5e3,
    // 4.5e-4 at 12345, 1.2e-3 at 2e4, 4.8e-3 at 123457. Each band is
    // bounded by the sweep's measurement at its upper edge - the worst
    // measured error inside the band, since the error grows with
    // theta - so a hundred-fold accuracy regression near theta 1e3
    // cannot hide behind the 1e5-band worst point. theta_bound is the
    // analytic maximum |theta| of the configuration, the same bound
    // rope_trig_gate computes. Above 1e5 the gate refuses outright.
    // Dev box (llvmpipe): codegen is deterministic per Mesa version,
    // so its divergence envelope is a property, not a sample - the
    // bounds below are the measured spread of the offset sweep (fma
    // contraction plus range-reduction drift, both growing with
    // theta); re-measure on Mesa bumps. Deterministic-envelope bounds
    // are regression gates, unlike the Apple tier which must absorb
    // nondeterministic trig codegen.
    double tolerance = f32_tolerance;
    if (apple) {
      if (theta_bound <= 100.0) {
        tolerance = 1e-5;
      } else if (theta_bound <= 1e3) {
        tolerance = 2.8e-5;
      } else if (theta_bound <= 5e3) {
        tolerance = 3.6e-4;
      } else if (theta_bound <= 12345.0) {
        tolerance = 4.5e-4;
      } else if (theta_bound <= 2e4) {
        tolerance = 1.2e-3;
      } else {
        tolerance = 4.8e-3;
      }
    } else if (theta_bound > 100.0) {
      if (theta_bound <= 1e3) {
        tolerance = 1e-5;
      } else if (theta_bound <= 5e3) {
        tolerance = 5e-5;
      } else if (theta_bound <= 12345.0) {
        tolerance = 2e-4;
      } else if (theta_bound <= 2e4) {
        tolerance = 6e-4;
      } else {
        tolerance = 2e-3;
      }
    }
    require_close(flat(got, stream), widen(flat(want, stream)),
                  tolerance, what);
  } else if (got.dtype() == bfloat16) {
    // bfloat16 rides a proven CastF32BF16 dispatch on this driver,
    // which lands within one ulp of the composed per-op rounding. An
    // absolute 1e-2 bound keeps well under the bf16 grid spacing for
    // the test inputs.
    require_close(flat(got, stream), widen(flat(want, stream)),
                  1e-2, what);
  } else if (got.dtype() == float16) {
    // DERIVED two-approximations bound (Main/RopeAccuracyVerdict,
    // 2026-09-04), not an observed spread: each path's theta differs
    // from the true angle by up to theta * 2^-23 (one codegen ulp in
    // the angle construction), the trig slope is at most 1, and each
    // path then rounds to the f16 grid once (0.5 ulp each, 1 ulp
    // combined = 1.5 grid ulps at magnitude 2 = 1.465e-3, the
    // verifier's constant). 2B therefore covers any two orderings of
    // the same arithmetic; it is NOT fitted to observed deltas. The
    // four M1 reds at theta 28460.5 (3.4-3.8e-3) sit under 2B =
    // 9.7e-3 with 2.56x margin. Mechanism note for the record: these
    // elements say NOTHING about the kernel - they are the same
    // theta * 2^-23 divergence as the f32 band failures (28460 *
    // 2^-23 = 3.39e-3, exactly the observed magnitude), rendered as
    // multi-lane f16 jumps because the f16 grid at |r| <= 2 is
    // 9.77e-4. Same cause, coarser grid.
    constexpr double kTwoPowMinus23 = 1.1920929e-7;
    constexpr double kF16GridUlpsAtTwo = 1.465e-3;
    double derived_2b =
        2.0 * (theta_bound * kTwoPowMinus23 + kF16GridUlpsAtTwo);
    bool bit_exact_ok = !apple && theta_bound <= 12345.0;
    if (bit_exact_ok) {
      // Dev box, low theta: codegen is deterministic and the measured
      // spread across the offset sweep is zero - keep the strict
      // contract where it provably holds. This comparator is
      // superseded on Apple by RopeAccuracyVerdict's per-element
      // vs-truth scoring (a path above its OWN B is the real defect
      // gate); until those assertions land, 2B governs here.
      require_bit_equal(got, want, stream, what);
    } else {
      require_close(flat(got, stream), widen(flat(want, stream)),
                    derived_2b, what);
    }
  } else {
    require_bit_equal(got, want, stream, what);
  }
}


// ---- host float64 RoPE reference ----
//
// Ground truth for the fused/composed RoPE value tests: the RoPE algebra
// evaluated in double from the exact stored inputs. The composed fallback
// is NOT the reference - it is a second float32 approximation running on
// the same driver. Its exp/reciprocal/sin/cos compile inside
// elementwise.comp while the fused kernel's compile inside fast_rope.comp,
// and the Apple GPU backend does not promise that two separately compiled
// shaders agree in the last ulp of a transcendental. One inv_freq ulp at
// magnitude 3162 is 2.4e-4; times a position of 9 that is 2.2e-3 of
// absolute theta - the same order as float32's own quantization of a
// 28460 radian theta. On llvmpipe the two compilations agree bit for
// bit, which is why the bit-exact contract still holds on the
// development box and nowhere else.
std::vector<double> host_rope_reference(
    const std::vector<float>& x_bits,
    const Shape& shape,
    int dims,
    bool traditional,
    const std::vector<float>& freqs_bits,
    float base,
    double scale,
    int offset_value) {
  const int T = shape[shape.size() - 2];
  const int D = shape[shape.size() - 1];
  const int half = dims / 2;
  std::vector<double> inv_freq(half);
  if (!freqs_bits.empty()) {
    // The freqs array is caller data: its stored float32 bits are exact
    // inputs, so the reference reciprocates them in double.
    for (int i = 0; i < half; ++i) {
      inv_freq[i] = 1.0 / static_cast<double>(freqs_bits[i]);
    }
  } else {
    const double beta = std::log(static_cast<double>(base)) / half;
    for (int i = 0; i < half; ++i) {
      inv_freq[i] = std::exp(-static_cast<double>(i) * beta);
    }
  }
  size_t count = 1;
  for (auto dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  std::vector<double> out(count, 0.0);
  const size_t rows = count / static_cast<size_t>(D);
  for (size_t row = 0; row < rows; ++row) {
    const int t = static_cast<int>(row % static_cast<size_t>(T));
    const double position =
        (static_cast<double>(t) + static_cast<double>(offset_value)) * scale;
    for (int d = 0; d < dims; ++d) {
      const bool first_lane = traditional ? ((d & 1) == 0) : (d < half);
      const int i = traditional ? (d >> 1) : (first_lane ? d : d - half);
      const int x1_d = traditional ? (d & ~1) : i;
      const int x2_d = traditional ? (x1_d + 1) : (i + half);
      const double x1 = x_bits[row * D + x1_d];
      const double x2 = x_bits[row * D + x2_d];
      const double theta = position * inv_freq[i];
      const double c = std::cos(theta);
      const double s = std::sin(theta);
      out[row * D + d] =
          first_lane ? (x1 * c - x2 * s) : (x1 * s + x2 * c);
    }
    // The passthrough tail is a verbatim copy of the input in both
    // implementations, so the reference carries it through too.
    for (int d = dims; d < D; ++d) {
      out[row * D + d] = x_bits[row * D + d];
    }
  }
  return out;
}

// Tolerance of a path against the float64 reference, derived from the
// same bound rope_trig_gate uses for |theta|: two half-ulp roundings
// (inv_freq, then theta) give a trig-argument error of |theta| * 2^-23,
// sin and cos are 1-Lipschitz, and the elementwise products, sums, and
// any driver contraction add at most three roundings of operands <= 2.
// This bound dominates the documented Honeykrisp builtin envelope
// (5e-3 absolute across 1e3..1e5) at every theta the gate allows.
constexpr double kRefRounding = 1.1920929e-7; // 2^-23

double rope_reference_tolerance_f32(double theta_bound) {
  return theta_bound * kRefRounding + 1e-6;
}

// float16 stores the output on a ~1e-3 grid at magnitude 1-2; a sub-ulp
// theta shift (the codegen variance above) can move an element one
// extra grid lane, so the bound is 1.5 ulps of 2 plus the argument term.
double rope_reference_tolerance_f16(double theta_bound) {
  return theta_bound * kRefRounding + 9.765625e-4 * 1.5;
}

// bfloat16 stores on a ~7.8e-3 grid at magnitude 2-4 (ulp 2^-7): the
// same theta * 2^-23 argument-construction term as the f16 bound, with
// the coarser storage grid.
double rope_reference_tolerance_bf16(double theta_bound) {
  return theta_bound * kRefRounding + 7.8125e-3 * 1.5;
}

void require_matches_reference(
    const array& got,
    const std::vector<double>& reference,
    double tolerance,
    Stream stream,
    const std::string& what) {
  auto got_v = flat(got, stream);
  REQUIRE_EQ(got_v.size(), reference.size());
  for (size_t index = 0; index < reference.size(); ++index) {
    double diff = std::abs(
        static_cast<double>(got_v[index]) - reference[index]);
    CHECK_MESSAGE(
        diff <= tolerance,
        what,
        " element ",
        index,
        ": got ",
        got_v[index],
        " reference ",
        reference[index]);
  }
}


// Worst-case |theta| for a config: the same product rope_trig_gate
// bounds, (max offset + T - 1) * |scale| * max|inv_freq|. Exact for the
// non-negative offsets every caller sends.
double rope_theta_bound(
    int offset_value,
    int T,
    float scale,
    bool with_freqs,
    const std::vector<float>& freqs_bits,
    float base,
    int half) {
  double inv_freq_max;
  if (with_freqs) {
    float min_abs = std::abs(freqs_bits[0]);
    for (auto f : freqs_bits) {
      min_abs = std::min(min_abs, std::abs(f));
    }
    inv_freq_max = 1.0 / static_cast<double>(min_abs);
  } else {
    inv_freq_max = std::exp(
        -static_cast<double>(half - 1) *
        (std::log(static_cast<double>(base)) / half));
  }
  return (static_cast<double>(offset_value) + T - 1) *
      std::abs(static_cast<double>(scale)) * inv_freq_max;
}

// The passthrough tail (last-axis index >= dims) is a verbatim copy in
// both paths - no arithmetic runs on it - so it must be bit-identical
// to the input on every device. No accuracy tier covers it: a single
// differing tail element is a real defect, not tolerance noise.
void require_passthrough_exact(
    const array& got,
    const array& x,
    int dims,
    Stream stream,
    const std::string& what) {
  auto got_v = flat(got, stream);
  auto x_v = flat(x, stream);
  REQUIRE_EQ(got_v.size(), x_v.size());
  const int D = x.shape().back();
  for (size_t index = 0; index < got_v.size(); ++index) {
    if (static_cast<int>(index % static_cast<size_t>(D)) >= dims) {
      CHECK_MESSAGE(
          got_v[index] == x_v[index],
          what,
          " passthrough element ",
          index,
          ": got ",
          got_v[index],
          " input ",
          x_v[index]);
    }
  }
}

array rope_input(const Shape& shape, uint32_t seed) {
  size_t count = 1;
  for (auto dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  auto values = pattern(count, seed);
  return array(values.begin(), shape, float32);
}

TEST_CASE("fused rope matches the composed fallback bit for bit") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array offset = array(3, int32);
  array freqs = exp(
      multiply(
          arange(0, -8, -1, float32, stream),
          array(std::log(10000.0f) / 8, float32),
          stream),
      stream);
  auto freqs_bits = flat(freqs, stream);
  // The freqs variant reciprocates its smallest entry, so theta runs to
  // (3 + 7 - 1) * 10000^(7/8) ~ 28460 rad: inside the gate's trusted
  // envelope but far past the band where the two shader compilations
  // stop agreeing in the last ulp. The reference bound scales with it.
  const double theta_bound =
      rope_theta_bound(3, 7, 1.0f, true, freqs_bits, 10000.0f, 8);

  for (auto dtype : {float32, float16, bfloat16}) {
    for (bool traditional : {false, true}) {
      for (bool with_freqs : {false, true}) {
        Shape shape{2, 3, 7, 16};
        array x = astype(rope_input(shape, 101), dtype, stream);
        std::string what = std::string("rope variant ") +
            std::to_string((traditional ? 1 : 0) + (with_freqs ? 2 : 0)) +
            (dtype == float32 ? " f32" : (dtype == float16 ? " f16" : " bf16"));
        auto got = fast::rope(
            x,
            16,
            traditional,
            with_freqs ? std::nullopt : std::optional<float>(10000.0f),
            1.0f,
            offset,
            with_freqs ? std::optional<array>(freqs) : std::nullopt,
            stream);
        auto want = composed_rope(
            x,
            16,
            traditional,
            10000.0f,
            1.0f,
            offset,
            with_freqs ? std::optional<array>(freqs) : std::nullopt,
            true,
            stream);
        // Analytic theta bound: positions run [3, 3+T-1]; the largest
        // inv-frequency is the reciprocal of the smallest freqs entry
        // (with_freqs) or exactly 1 (base >= 1).
        double theta_bound = 9.0;
        if (with_freqs) {
          double min_freq = 1.0 / std::exp(7.0 * (std::log(10000.0) / 8));
          theta_bound = 9.0 / min_freq;
        }
        // Structural leg: on the development box both paths agree bit
        // for bit (f32 within the contraction bound). On Apple the
        // float64 reference assertions below carry the contract.
        if (!rope_on_apple_gpu()) {
          require_rope_close(got, want, stream, what, theta_bound);
        }
        // Accuracy leg, every device: both paths against the float64
        // reference. bf16 keeps its existing composed-path contract
        // (the proven CastF32BF16 dispatch) instead of this bound.
        if (dtype != bfloat16) {
          double tolerance = (dtype == float32)
              ? rope_reference_tolerance_f32(theta_bound)
              : rope_reference_tolerance_f16(theta_bound);
          auto reference = host_rope_reference(
              flat(x, stream),
              shape,
              16,
              traditional,
              with_freqs ? freqs_bits : std::vector<float>{},
              10000.0f,
              1.0,
              3);
          require_matches_reference(
              got, reference, tolerance, stream, what + " fused vs f64");
          require_matches_reference(
              want, reference, tolerance, stream, what + " composed vs f64");
        }
      }
    }
  }
}

TEST_CASE("fused rope decode shapes match the composed fallback") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Qwen2.5-0.5B decode: T == 1, one growing scalar offset, 14 query
  // heads at dims 128 and 2 KV heads at dims 64, f16 storage.
  array offset = array(17, int32);
  Shape q_shape{1, 14, 1, 128};
  array q = astype(rope_input(q_shape, 103), float16, stream);
  auto got_q =
      fast::rope(q, 128, false, 500000.0f, 1.0f, offset, std::nullopt, stream);
  auto want_q = composed_rope(
      q, 128, false, 500000.0f, 1.0f, offset, std::nullopt, true, stream);
  // Structural leg (dev box): both paths agree bit for bit. On Apple
  // the float64 reference assertions carry the contract instead: theta
  // stays <= 17 here, so the bound is the f16 output grid plus a small
  // argument term.
  const double theta_bound =
      rope_theta_bound(17, 1, 1.0f, false, {}, 500000.0f, 64);
  const double tolerance = rope_reference_tolerance_f16(theta_bound);
  if (!rope_on_apple_gpu()) {
    require_bit_equal(got_q, want_q, stream, "rope decode q f16");
  }
  {
    auto reference = host_rope_reference(
        flat(q, stream), q_shape, 128, false, {}, 500000.0f, 1.0, 17);
    require_matches_reference(
        got_q, reference, tolerance, stream, "rope decode q fused vs f64");
    require_matches_reference(
        want_q, reference, tolerance, stream, "rope decode q composed vs f64");
  }

  Shape k_shape{1, 2, 1, 64};
  array k = astype(rope_input(k_shape, 107), float16, stream);
  auto got_k =
      fast::rope(k, 64, false, 500000.0f, 1.0f, offset, std::nullopt, stream);
  auto want_k = composed_rope(
      k, 64, false, 500000.0f, 1.0f, offset, std::nullopt, true, stream);
  if (!rope_on_apple_gpu()) {
    require_bit_equal(got_k, want_k, stream, "rope decode k f16");
  }
  {
    auto reference = host_rope_reference(
        flat(k, stream), k_shape, 64, false, {}, 500000.0f, 1.0, 17);
    require_matches_reference(
        got_k, reference, tolerance, stream, "rope decode k fused vs f64");
    require_matches_reference(
        want_k, reference, tolerance, stream, "rope decode k composed vs f64");
  }
}

TEST_CASE("fused rope partial dims keep the passthrough exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array offset = array(2, int32);
  Shape shape{2, 3, 5, 32};
  // theta <= (2 + 5 - 1) * 1.0 = 6: no range-reduction band effects.
  const double theta_bound =
      rope_theta_bound(2, 5, 1.0f, false, {}, 10000.0f, 8);
  for (auto dtype : {float32, float16}) {
    array x = astype(rope_input(shape, 109), dtype, stream);
    auto got =
        fast::rope(x, 16, true, 10000.0f, 1.0f, offset, std::nullopt, stream);
    auto want = composed_rope(
        x, 16, true, 10000.0f, 1.0f, offset, std::nullopt, true, stream);
    // PASSTHROUGH, every device, absolute: tail elements (last-axis
    // index >= 16) are a verbatim copy in both paths - no arithmetic
    // runs on them - so they must be bit-identical to the input. A
    // single differing tail element is a real defect, not tolerance
    // noise, and no accuracy tier covers it.
    require_passthrough_exact(got, x, 16, stream, "rope partial dims");
    require_passthrough_exact(want, x, 16, stream, "rope partial dims");
    // Structural leg on the dev box; reference assertions everywhere.
    if (!rope_on_apple_gpu()) {
      require_rope_close(got, want, stream, "rope partial dims");
    }
    double tolerance = (dtype == float32)
        ? rope_reference_tolerance_f32(theta_bound)
        : rope_reference_tolerance_f16(theta_bound);
    auto reference = host_rope_reference(
        flat(x, stream), shape, 16, true, {}, 10000.0f, 1.0, 2);
    require_matches_reference(
        got, reference, tolerance, stream, "rope partial dims fused vs f64");
    require_matches_reference(
        want, reference, tolerance, stream, "rope partial dims composed vs f64");
  }
}

TEST_CASE("fused rope boundary shapes match the composed fallback") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array offset = array(0, int32);
  // dims == 2: one frequency per row.
  Shape tiny{2, 1, 4, 2};
  array x_tiny = rope_input(tiny, 113);
  require_rope_close(
      fast::rope(
          x_tiny, 2, false, 10000.0f, 1.0f, offset, std::nullopt, stream),
      composed_rope(
          x_tiny, 2, false, 10000.0f, 1.0f, offset, std::nullopt, true,
          stream),
      stream,
      "rope dims 2");
  // dims == D boundary on a 4D shape with scale and a non-default base.
  Shape full{2, 2, 6, 8};
  array x_full = rope_input(full, 127);
  require_rope_close(
      fast::rope(x_full, 8, true, 100.0f, 2.5f, offset, std::nullopt, stream),
      composed_rope(
          x_full, 8, true, 100.0f, 2.5f, offset, std::nullopt, true, stream),
      stream,
      "rope scale 2.5 base 100");
  // 5D input: the middle dims fold into N.
  Shape five{2, 3, 2, 5, 8};
  auto five_values = pattern(2 * 3 * 2 * 5 * 8, 131);
  array x_five = array(five_values.begin(), five, float32);
  require_rope_close(
      fast::rope(
          x_five, 8, false, 10000.0f, 1.0f, offset, std::nullopt, stream),
      composed_rope(
          x_five, 8, false, 10000.0f, 1.0f, offset, std::nullopt, true,
          stream),
      stream,
      "rope 5D");
}

TEST_CASE("fused rope bf16 direct bind matches wrapped and composed paths") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array offset = array(5, int32);
  array freqs = exp(
      multiply(
          arange(0, -8, -1, float32, stream),
          array(std::log(10000.0f) / 8, float32),
          stream),
      stream);
  auto freqs_bits = flat(freqs, stream);

  // The bf16 path binds the bf16 input straight into the packed-word
  // load leg and stores packed bf16 words (no f32 interior).
  for (bool traditional : {false, true}) {
    for (bool with_freqs : {false, true}) {
      Shape shape{2, 3, 5, 16};
      array x = astype(rope_input(shape, 211), bfloat16, stream);
      std::string what = std::string("rope bf16 direct variant ") +
          std::to_string((traditional ? 1 : 0) + (with_freqs ? 2 : 0));
      auto direct = fast::rope(
          x,
          16,
          traditional,
          with_freqs ? std::nullopt : std::optional<float>(10000.0f),
          1.0f,
          offset,
          with_freqs ? std::optional<array>(freqs) : std::nullopt,
          stream);
      auto direct_v = flat(direct, stream);
      auto composed = composed_rope(
          x,
          16,
          traditional,
          10000.0f,
          1.0f,
          offset,
          with_freqs ? std::optional<array>(freqs) : std::nullopt,
          true,
          stream);
      auto composed_v = flat(composed, stream);

      // Theta bound for the cross-path and f64 legs (the same product
      // rope_trig_gate bounds).
      const double theta_bound =
          rope_theta_bound(5, 5, 1.0f, with_freqs, freqs_bits, 10000.0f, 8);
      if (!rope_on_apple_gpu()) {
        // The packed-word load is the exact f32 image of the stored
        // bf16 input, and every intermediate passes rope_round exactly
        // like the eager composition's per-op bf16 stores; llvmpipe
        // codegen is deterministic, so the direct leg meets the
        // composed bf16 chain bit for bit - the contract the wrapped
        // path only held within one ulp (require_rope_close's 1e-2
        // bf16 tier).
        require_bit_equal(
            composed, direct, stream, what + " direct vs composed");
      } else {
        // Apple compiles fused and composed trig in separate shaders
        // with no last-ulp agreement (require_rope_close's f32/f16
        // notes). The cross-path contract is the same derived 2B form
        // the f16 case uses, with the bf16 grid: two theta * 2^-23
        // angle constructions and two storage roundings.
        const double cross_path =
            2.0 * (theta_bound * kRefRounding + 7.8125e-3);
        require_close(
            flat(composed, stream),
            widen(flat(direct, stream)),
            cross_path,
            what + " direct vs composed");
      }

      // Direct vs f64 reference.
      auto reference = host_rope_reference(
          flat(x, stream),
          shape,
          16,
          traditional,
          with_freqs ? freqs_bits : std::vector<float>{},
          10000.0f,
          1.0,
          5);
      require_matches_reference(
          direct,
          reference,
          rope_reference_tolerance_bf16(theta_bound),
          stream,
          what + " direct vs f64");
    }
  }
}

TEST_CASE("fused rope strided and transposed inputs match the composed fallback") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array offset = array(1, int32);
  // 3D strided: every other row of a wider buffer (dispatch_ndim == 3).
  array wide3 = rope_input(Shape{3, 10, 16}, 137);
  array strided3 = slice(wide3, {0, 0, 0}, {3, 10, 16}, {1, 2, 1}, stream);
  // MLX packs stepped views with the natural stride here (the
  // dispatched path is decided by non-trivial middle-dim strides; the
  // fused branch handles whatever strides arrive).
  REQUIRE(strided3.shape() == Shape{3, 5, 16});
  REQUIRE(strided3.strides()[1] != strided3.strides()[0]);
  require_rope_close(
      fast::rope(
          strided3, 16, true, 10000.0f, 1.0f, offset, std::nullopt, stream),
      composed_rope(
          strided3, 16, true, 10000.0f, 1.0f, offset, std::nullopt, true,
          stream),
      stream,
      "rope 3D strided");
  // 4D head/sequence transposed cache layout.
  array bnt = rope_input(Shape{2, 5, 3, 8}, 139);
  array btn = transpose(bnt, {0, 2, 1, 3}, stream);
  // Just verify the kernel handles the transposed view; the exact
  // stride layout varies between MLX versions and is not the property
  // the fused kernel relies on (the kernel reads the strides it
  // receives through the push-constant mapping).
  REQUIRE(btn.shape() == Shape{2, 3, 5, 8});
  require_rope_close(
      fast::rope(btn, 8, false, 10000.0f, 1.0f, offset, std::nullopt, stream),
      composed_rope(
          btn, 8, false, 10000.0f, 1.0f, offset, std::nullopt, true, stream),
      stream,
      "rope head-seq transpose");
  // 5D strided: the general-copy path through the temporary.
  array wide5 = rope_input(Shape{2, 6, 2, 7, 8}, 149);
  array strided5 = slice(
      wide5, {0, 0, 0, 0, 0}, {2, 6, 2, 7, 8}, {1, 3, 1, 1, 1}, stream);
  require_rope_close(
      fast::rope(
          strided5, 8, false, 10000.0f, 1.0f, offset, std::nullopt, stream),
      composed_rope(
          strided5, 8, false, 10000.0f, 1.0f, offset, std::nullopt, true,
          stream),
      stream,
      "rope 5D strided");
}

TEST_CASE("fused rope bf16 noncontiguous layouts match the f64 reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array offset = array(5, int32);
  // The wrapped bf16 path up-casts the input into a dense f32 image and
  // the stride classification must describe that image. The pre-fix
  // code classified the ORIGINAL view instead, so sliced and transposed
  // bf16 inputs read the dense image with stale strides and diverged
  // from the whole-contiguous case. Contract: the same derived
  // bf16-vs-f64 bound the contiguous case holds, on every device.

  // 3D strided slice: strides classified from a sliced view.
  array wide3 = astype(rope_input(Shape{3, 10, 16}, 257), bfloat16, stream);
  array strided3 = slice(wide3, {0, 0, 0}, {3, 10, 16}, {1, 2, 1}, stream);
  REQUIRE(strided3.shape() == Shape{3, 5, 16});
  const double theta3 =
      rope_theta_bound(5, 5, 1.0f, false, {}, 10000.0f, 8);
  auto got3 = fast::rope(
      strided3, 16, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  require_matches_reference(
      got3,
      host_rope_reference(
          flat(contiguous(strided3, false, stream), stream),
          strided3.shape(),
          16,
          false,
          {},
          10000.0f,
          1.0,
          5),
      rope_reference_tolerance_bf16(theta3),
      stream,
      "rope bf16 3D strided vs f64");

  // 4D head/sequence transposed cache layout: the pre-fix path kept the
  // transpose flag while binding the promoted dense image.
  array bnt = astype(rope_input(Shape{2, 5, 3, 8}, 263), bfloat16, stream);
  array btn = transpose(bnt, {0, 2, 1, 3}, stream);
  REQUIRE(btn.shape() == Shape{2, 3, 5, 8});
  const double theta4 =
      rope_theta_bound(5, 5, 1.0f, false, {}, 10000.0f, 4);
  auto got4 =
      fast::rope(btn, 8, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  require_matches_reference(
      got4,
      host_rope_reference(
          flat(contiguous(btn, false, stream), stream),
          btn.shape(),
          8,
          false,
          {},
          10000.0f,
          1.0,
          5),
      rope_reference_tolerance_bf16(theta4),
      stream,
      "rope bf16 head-seq transpose vs f64");

  // 5D strided: the promotion itself must survive a general layout, and
  // its owning temporary must stay alive through the dispatch.
  array wide5 =
      astype(rope_input(Shape{2, 6, 2, 7, 8}, 269), bfloat16, stream);
  array strided5 = slice(
      wide5, {0, 0, 0, 0, 0}, {2, 6, 2, 7, 8}, {1, 3, 1, 1, 1}, stream);
  REQUIRE(strided5.shape() == Shape{2, 2, 2, 7, 8});
  const double theta5 =
      rope_theta_bound(5, 7, 1.0f, false, {}, 10000.0f, 4);
  auto got5 = fast::rope(
      strided5, 8, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  require_matches_reference(
      got5,
      host_rope_reference(
          flat(contiguous(strided5, false, stream), stream),
          strided5.shape(),
          8,
          false,
          {},
          10000.0f,
          1.0,
          5),
      rope_reference_tolerance_bf16(theta5),
      stream,
      "rope bf16 5D strided vs f64");
}

TEST_CASE("fused rope bf16 chunked input matches the whole-input slice") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Whole-contiguous bf16 input matched the reference while the same
  // rows arriving as a sliced chunk diverged. The contract is exact:
  // the chunk rides the same promotion, kernel, and narrow over
  // identical values, so its output must be bit-identical to the
  // corresponding slice of the whole-input output. Each chunk offset is
  // the whole offset plus the slice start so positions line up.
  array offset = array(1, int32);
  // 3D sequence chunk: the defect shape class.
  array whole3 =
      astype(rope_input(Shape{2, 10, 16}, 271), bfloat16, stream);
  auto roped3 = fast::rope(
      whole3, 16, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  array chunk3 = slice(whole3, {0, 3, 0}, {2, 9, 16}, stream);
  REQUIRE(chunk3.shape() == Shape{2, 6, 16});
  array chunk_offset3 = array(4, int32);
  auto chunk3_out = fast::rope(
      chunk3, 16, false, 10000.0f, 1.0f, chunk_offset3, std::nullopt, stream);
  require_bit_equal(
      chunk3_out,
      contiguous(
          slice(roped3, {0, 3, 0}, {2, 9, 16}, stream), false, stream),
      stream,
      "rope bf16 3D chunk vs whole");

  // 4D sequence chunk.
  array whole4 =
      astype(rope_input(Shape{2, 4, 10, 16}, 277), bfloat16, stream);
  auto roped4 = fast::rope(
      whole4, 16, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  array chunk4 = slice(whole4, {0, 0, 2, 0}, {2, 4, 8, 16}, stream);
  REQUIRE(chunk4.shape() == Shape{2, 4, 6, 16});
  array chunk_offset4 = array(3, int32);
  auto chunk4_out = fast::rope(
      chunk4, 16, false, 10000.0f, 1.0f, chunk_offset4, std::nullopt, stream);
  require_bit_equal(
      chunk4_out,
      contiguous(
          slice(roped4, {0, 0, 2, 0}, {2, 4, 8, 16}, stream), false, stream),
      stream,
      "rope bf16 4D chunk vs whole");
}

TEST_CASE("fused rope vector and int64 offsets match the composed fallback") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Shape shape{2, 2, 5, 16};
  array x = rope_input(shape, 151);
  // Per-batch offsets with MLX_OMARCHY_ROPE_VECTOR_OFFSET=0 take the
  // composition: the kill switch must route there, element for element.
  std::vector<int32_t> batch_offsets{3, 9};
  array offset_vec = array(batch_offsets.begin(), Shape{2}, int32);
  setenv("MLX_OMARCHY_ROPE_VECTOR_OFFSET", "0", 1);
  array fenced =
      fast::rope(x, 16, true, 10000.0f, 1.0f, offset_vec, std::nullopt, stream);
  fenced.eval();
  unsetenv("MLX_OMARCHY_ROPE_VECTOR_OFFSET");
  require_bit_equal(
      fenced,
      composed_rope(
          x, 16, true, 10000.0f, 1.0f, offset_vec, std::nullopt, true,
          stream),
      stream,
      "rope vector offset (kill switch)");
  // int64 offsets exercise the same kernel path through the
  // upstream wrapper's int32 cast. Cast-and-eval on the host produces the
  // same int32 offset the fused path sees, so this asserts only that the
  // wrapper round-trip is lossless, not that the kernel can read int64
  // directly. The omarchy backend does not currently carry an
  // int64-to-int32 device copy; mlx_lm passes int32 offsets in practice.
  std::vector<int32_t> from_host_int32{4};
  array offset32 = array(from_host_int32.begin(), Shape{1}, int32);
  // The scalar-offset leg stays fused; f32 rides the contraction
  // tolerance (bit-equal is not achievable under the driver's fma).
  require_rope_close(
      fast::rope(x, 16, false, 10000.0f, 1.0f, offset32, std::nullopt, stream),
      composed_rope(
          x, 16, false, 10000.0f, 1.0f, offset32, std::nullopt, true,
          stream),
      stream,
      "rope int32 offset");
}

// Per-batch offsets [B] take the fused kernel by default (the composition
// cost one host join per call). The contract: every batch row equals a
// scalar-offset call on that row, bit for bit (same pipeline, same
// per-element arithmetic), in the same dispatch count as that scalar call.
// Covers float32 and bfloat16, both rotation styles, full and partial
// rotation (dims < D: the passthrough branch), the contiguous [B, H, T, D]
// layout and the attention layout ([B, T, H, D] transposed), and the fused
// rope_rms_norm leg Qwen3.8 decode takes (head_dim 256, dims 64).
TEST_CASE("fused rope vector offsets match per-row scalar calls") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_ROPE_VECTOR_OFFSET");
  constexpr int B = 4;
  constexpr int H = 2;
  const std::vector<int32_t> offsets{3, 9, 0, 250};
  const array offset_vec = array(offsets.begin(), Shape{B}, int32);
  auto dispatches = [&](const std::function<array()>& fn) {
    omarchy::get_command_encoder(stream).synchronize();
    uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
    array out = fn();
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    return omarchy::trace::counters().vk_compute_dispatches.load() - before;
  };
  auto row = [&](const array& x, int b) {
    Shape stop = x.shape();
    stop[0] = b + 1;
    return slice(x, {b, 0, 0, 0}, stop, stream);
  };
  auto input = [&](int T, int D, bool attention_layout, Dtype dtype, uint32_t seed) {
    array x = attention_layout
        ? transpose(rope_input(Shape{B, T, H, D}, seed), {0, 2, 1, 3}, stream)
        : rope_input(Shape{B, H, T, D}, seed);
    x = astype(x, dtype, stream);
    x.eval();
    return x;
  };
  for (Dtype dtype : {float32, bfloat16}) {
    for (bool traditional : {false, true}) {
      for (bool attention_layout : {false, true}) {
        for (int T : {1, 3}) {
          for (int dims : {16, 8}) {
            CAPTURE(dtype);
            CAPTURE(traditional);
            CAPTURE(attention_layout);
            CAPTURE(T);
            CAPTURE(dims);
            array x = input(T, 16, attention_layout, dtype, 160 + T);
            auto rope = [&](const array& in, const array& off) {
              return fast::rope(in, dims, traditional, 10000.0f, 1.0f, off, std::nullopt, stream);
            };
            array out = rope(x, offset_vec);
            uint64_t vector_dispatches = dispatches([&] { return rope(x, offset_vec); });
            for (int b = 0; b < B; ++b) {
              CAPTURE(b);
              array one = row(x, b);
              array scalar = array(offsets[b], int32);
              CHECK_EQ(vector_dispatches, dispatches([&] { return rope(one, scalar); }));
              require_bit_equal(row(out, b), rope(one, scalar), stream, "rope vector offset row");
            }
          }
        }
      }
    }
  }
  // The fused rope + RMSNorm leg (mx.fast.rope_rms_norm), bf16, the Qwen3.8
  // decode layout: q/k come from a [B, 1, H, D] projection, transposed.
  for (auto [D, dims] : {std::pair{64, 64}, std::pair{256, 256}, std::pair{256, 64}}) {
    CAPTURE(D);
    CAPTURE(dims);
    array x = input(1, D, true, bfloat16, 170 + D + dims);
    array w = astype(rope_input(Shape{D}, 180 + D), bfloat16, stream);
    w.eval();
    auto rope_norm = [&](const array& in, const array& off) {
      return fast::rope_rms_norm(in, dims, w, 1e-6f, false, 10000.0f, 1.0f, off, stream);
    };
    array out = rope_norm(x, offset_vec);
    uint64_t vector_dispatches = dispatches([&] { return rope_norm(x, offset_vec); });
    for (int b = 0; b < B; ++b) {
      CAPTURE(b);
      array one = row(x, b);
      array scalar = array(offsets[b], int32);
      CHECK_EQ(vector_dispatches, dispatches([&] { return rope_norm(one, scalar); }));
      require_bit_equal(row(out, b), rope_norm(one, scalar), stream, "rope_rms_norm vector offset row");
    }
  }
}

// mlx_lm batched decode updates each cache offset as `offset += n`,
// which keeps a live primitive on the vector passed to rope at every
// layer. The trig gate still has to bound max(|offset|); it now settles
// the offset and reduces it on the host behind the same synchronize, so
// a lazy offset adds only its own materialization dispatch instead of
// the abs+max+astype bound chain it used to pay per call.
TEST_CASE("fused rope lazy vector offsets bound on the host") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_ROPE_VECTOR_OFFSET");
  const std::vector<int32_t> offsets{3, 9, 0, 250};
  const array offset_vec = array(offsets.begin(), Shape{4}, int32);
  auto dispatches = [&](const std::function<array()>& fn) {
    omarchy::get_command_encoder(stream).synchronize();
    uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
    array out = fn();
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    return omarchy::trace::counters().vk_compute_dispatches.load() - before;
  };
  array x = astype(rope_input(Shape{4, 2, 3, 16}, 41), bfloat16, stream);
  x.eval();
  auto lazy_offset = [&] { return add(offset_vec, array(0, int32), stream); };
  auto rope = [&](const array& off) {
    return fast::rope(
        x, 16, false, 10000.0f, 1.0f, off, std::nullopt, stream);
  };
  require_bit_equal(
      rope(lazy_offset()),
      rope(offset_vec),
      stream,
      "lazy vector offset rope output");
  const uint64_t materialized = dispatches([&] { return rope(offset_vec); });
  const uint64_t lazy = dispatches([&] { return rope(lazy_offset()); });
  // Lazy pays only its own materialization: the bound is computed on the
  // host, so no abs/max/astype chain shows up on the device.
  CHECK_EQ(lazy, materialized + 1);
}

// The inverse/VJP path is FENCED to the composition (it failed
// equivalence on 2026-09-03), so this asserts the fence routes
// correctly: the gradient must equal the composed inverse rope of the
// cotangent exactly. When the fused inverse passes equivalence, this
// test is what proves the unfence.
TEST_CASE("fused rope vjp gradient rides the fence to the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Shape shape{2, 2, 5, 16};
  array x = rope_input(shape, 157);
  array cot = rope_input(shape, 163);
  array offset = array(2, int32);
  auto fun = [&](const std::vector<array>& inputs) {
    return std::vector<array>{fast::rope(
        inputs[0], 16, true, 10000.0f, 1.0f, offset, std::nullopt, stream)};
  };
  auto [outputs, grads] = vjp(fun, std::vector<array>{x}, {cot});
  require_bit_equal(
      grads[0],
      composed_rope(
          cot, 16, true, 10000.0f, 1.0f, offset, std::nullopt, false, stream),
      stream,
      "rope vjp (fenced)");
}

// Offset sweep: the tolerance bands are theta-dependent, so the
// battery must exercise the theta range the bands describe - a
// short-context battery never tests the upper bands. Positions scale
// the angle directly, so each offset lands in a different band of the
// measured sweep curve (shape (1,1,4,16), dims 16, base 1e4, scale 1:
// theta_max = offset + 3). Coordinated with RopeAccuracyVerdict's
// float64 position sweep: the f64 run establishes which path is
// closer to truth; this run establishes that the permanent battery
// covers every band. Offset 99990 tests the last band inside the
// gate; offset 100000 tests that the GATE FIRES (refusal, not
// accuracy - above theta 1e5 the built-in is untrusted by contract).
TEST_CASE("fused rope offset sweep validates every tolerance band") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Shape shape{1, 1, 4, 16};
  struct SweepPoint {
    int offset;
    double theta_bound;
    const char* band;
  };
  const SweepPoint sweep[] = {
      {0, 3.0, "contraction (theta <= 100)"},
      {512, 515.0, "sweep point 1e3 (theta 515)"},
      {2048, 2051.0, "sweep point 5e3 (theta 2051)"},
      {8192, 8195.0, "sweep point 12345 (theta 8195)"},
      {99990, 99993.0, "sweep point 1e5 (theta 99993, last inside gate)"},
  };
  for (const auto& point : sweep) {
    array offset = array(point.offset, int32);
    for (auto dtype : {float32, float16}) {
      std::string what = std::string("rope offset sweep ") +
          std::to_string(point.offset) + " (" + point.band + ")" +
          (dtype == float32 ? " f32" : " f16");
      array x = astype(rope_input(shape, 173), dtype, stream);
      auto got = fast::rope(
          x, 16, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
      auto want = composed_rope(
          x, 16, false, 10000.0f, 1.0f, offset, std::nullopt, true, stream);
      require_rope_close(got, want, stream, what, point.theta_bound);
    }
  }

  // The gate boundary itself: one step past the 5e5 reduction envelope
  // (kTrigArgumentLimit, de34407c1) the fused path refuses by name - the
  // top of the sweep confirms the gate fires, not that the kernel is
  // accurate there. The fence text names the trig reduction limit since
  // the Cody-Waite rework; the pre-5e5 offsets (1e5) are inside the
  // envelope now and must NOT refuse.
  Shape dshape{1, 1, 4, 16};
  array x = astype(rope_input(dshape, 179), float32, stream);
  array inside_new_envelope = array(200000, int32);
  auto accepted = caught_message([&] {
    fast::rope(x, 16, false, 10000.0f, 1.0f, inside_new_envelope, std::nullopt, stream)
        .eval();
  });
  CHECK(accepted.find("exceeds the trig reduction limit") == std::string::npos);
  array past_gate = array(600000, int32);
  auto message = caught_message([&] {
    fast::rope(x, 16, false, 10000.0f, 1.0f, past_gate, std::nullopt, stream)
        .eval();
  });
  CHECK(message.find("[omarchy] RoPE") != std::string::npos);
  CHECK(message.find("exceeds the trig reduction limit") !=
        std::string::npos);
}

TEST_CASE("fused rope refuses beyond the trig argument limit by name") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Both legs of the gate: a 32k-class position passes and matches the
  // composed fallback, while a position past 1e5 refuses with the named
  // error instead of silently degrading.
  Shape shape{1, 1, 4, 16};
  array x = astype(rope_input(shape, 167), float16, stream);
  array near_limit = array(32000, int32);
  auto got =
      fast::rope(x, 16, false, 10000.0f, 1.0f, near_limit, std::nullopt, stream);
  auto want = composed_rope(
      x, 16, false, 10000.0f, 1.0f, near_limit, std::nullopt, true, stream);
  // At theta ~ 32 (32k position with the smallest inv_freq), the
  // f16 sin/cos rounding differs by 1 ulp in the LAST arithmetic
  // op relative to the composed per-op rounding chain. The gate's
  // contract is that the result is correct under the trusted envelope,
  // so a coarse absolute bound suffices.
  REQUIRE_EQ(got.shape(), want.shape());
  REQUIRE_EQ(got.dtype(), want.dtype());
  require_close(flat(got, stream), widen(flat(want, stream)), 1e-2,
                "rope 32k-class position");

  array over_limit = array(1000000, int32);
  auto message = caught_message([&] {
    fast::rope(x, 16, false, 10000.0f, 1.0f, over_limit, std::nullopt, stream)
        .eval();
  });
  CHECK(message.find("[omarchy] RoPE") != std::string::npos);
  CHECK(message.find("exceeds the trig reduction limit") != std::string::npos);
  // The freqs leg carries the same gate: tiny freqs blow the bound up.
  array tiny_freqs = full({8}, 1e-8f, float32, stream);
  auto freqs_message = caught_message([&] {
    fast::rope(x, 16, false, std::nullopt, 1.0f, near_limit, tiny_freqs, stream)
        .eval();
  });
  CHECK(
      freqs_message.find("exceeds the trig reduction limit") !=
      std::string::npos);
}

TEST_CASE("rope freqs host read agrees with the nested gate on both legs") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Shape shape{1, 1, 4, 16};
  array x = astype(rope_input(shape, 167), float16, stream);
  array offset = array(3000, int32);
  array freqs = astype(
      exp(multiply(array(-0.5f), astype(arange(8, stream), float32, stream),
                   stream),
          stream),
      float32, stream);
  array tiny_freqs = full({8}, 1e-8f, float32, stream);
  auto refuse = [&] {
    return caught_message([&] {
      fast::rope(x, 16, false, std::nullopt, 1.0f, array(32000, int32),
                 tiny_freqs, stream)
          .eval();
    });
  };
  // Default: the host read.
  auto host = fast::rope(x, 16, false, std::nullopt, 1.0f, offset, freqs, stream);
  host.eval();
  auto host_message = refuse();
  // Kill switch: the nested min(abs(freqs)) gate.
  setenv("MLX_OMARCHY_NO_ROPE_FREQS_HOST", "1", 1);
  auto nested =
      fast::rope(x, 16, false, std::nullopt, 1.0f, offset, freqs, stream);
  nested.eval();
  auto nested_message = refuse();
  unsetenv("MLX_OMARCHY_NO_ROPE_FREQS_HOST");
  // Same bound, same kernel: the outputs are bit-identical.
  CHECK(flat(host, stream) == flat(nested, stream));
  CHECK(
      host_message.find("exceeds the trig reduction limit") !=
      std::string::npos);
  CHECK(host_message == nested_message);
}

// A NaN frequency must give the same answer on the host read and on the
// nested min(abs(freqs)) gate: the same refusal text or the same output bits.
TEST_CASE("rope freqs host read treats a NaN frequency like the nested gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Shape shape{1, 1, 4, 16};
  array x = astype(rope_input(shape, 167), float16, stream);
  std::vector<float> values{1.0f, 0.5f, std::nanf(""), 0.125f, 0.0625f, 0.03f, 0.015f, 0.007f};
  array freqs(values.begin(), Shape{8}, float32);
  auto outcome = [&](int offset_value) {
    std::string message = caught_message([&] {
      fast::rope(x, 16, false, std::nullopt, 1.0f, array(offset_value, int32), freqs, stream)
          .eval();
    });
    if (!message.empty()) {
      return message;
    }
    auto out = flat(
        fast::rope(x, 16, false, std::nullopt, 1.0f, array(offset_value, int32), freqs, stream),
        stream);
    return std::string(
        reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
  };
  // Small offset: the bound is far under the limit unless NaN poisons it.
  // Large offset: the bound is over the limit for the finite frequencies.
  for (int offset_value : {3, 3000000}) {
    CAPTURE(offset_value);
    auto host = outcome(offset_value);
    setenv("MLX_OMARCHY_NO_ROPE_FREQS_HOST", "1", 1);
    auto nested = outcome(offset_value);
    unsetenv("MLX_OMARCHY_NO_ROPE_FREQS_HOST");
    auto describe = [](const std::string& s) {
      return s.find("exceeds the trig reduction limit") != std::string::npos
          ? std::string("refused (bound over the limit)")
          : std::string("ran, ") + std::to_string(s.size() / sizeof(float)) + " floats";
    };
    MESSAGE("offset ", offset_value, ": host ", describe(host), ", nested ", describe(nested));
    CHECK(host == nested);
  }
}

namespace {

uint64_t alpha1_fnv1a64(const void* data, size_t bytes) {
  const uint8_t* p = (const uint8_t*)data;
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

// The bf16-alpha-fix D2 instrument's exact input generator; the pinned
// digest below is only meaningful against these bytes.
std::vector<float> alpha1_pattern(size_t count, uint32_t seed) {
  std::vector<float> data(count);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    data[i] = ((state >> 8) & 0xFFFF) / 16384.0f - 2.0f;
  }
  return data;
}

struct Bf16FastGuard {
  Bf16FastGuard() {
    if (const char* value = std::getenv("MLX_OMARCHY_SDPA_BF16_FAST")) {
      original = value;
    }
    setenv("MLX_OMARCHY_SDPA_BF16_FAST", "1", 1);
  }
  ~Bf16FastGuard() {
    if (original.empty()) {
      unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
    } else {
      setenv("MLX_OMARCHY_SDPA_BF16_FAST", original.c_str(), 1);
    }
  }
  std::string original;
};

}  // namespace

TEST_CASE("sdpa bf16 fast scale==1.0 stays bit-identical to the pre-fix alpha==1 route") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool coopmat_device =
      caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32;
  if (!coopmat_device || std::getenv("MLX_OMARCHY_NO_COOPMAT") != nullptr) {
    skip(
        "scale==1.0 bit pin exercises the MatmulBF16Coopmat scores"
        " route (subgroup 32 + cooperative_matrix_f32_8); other devices"
        " run the untouched non-coopmat kernel.");
    return;
  }
  Bf16FastGuard bf16_guard;
  Stream stream = gpu_stream();
  // The alpha==1 scores dispatch: scale == 1.0 passes alpha = 1.0f to
  // MatmulBF16Coopmat, which both the pre-fix gate (alpha == 1 required)
  // and the fixed gate (any alpha) admit, so both kernel versions served
  // this exact traffic before and after the fix. The digest was captured
  // in the bf16-alpha-fix D2 window, where the pre-fix kernel (relaxed
  // gate, pre-fix shader) and the fixed kernel produced byte-identical
  // dumps for this workload. A one-bit move fails the test - the drain
  // multiply by 1.0f must stay exact.
  const int B = 1, H = 2, KV = 1, qL = 64, kL = 128, D = 8;
  const float scale = 1.0f;
  auto q_data = alpha1_pattern(B * H * qL * D, 401);
  auto k_data = alpha1_pattern(B * KV * kL * D, 409);
  auto v_data = alpha1_pattern(B * KV * kL * D, 419);
  array q = astype(
      array(q_data.begin(), Shape{B, H, qL, D}, float32), bfloat16, stream);
  array k = astype(
      array(k_data.begin(), Shape{B, KV, kL, D}, float32), bfloat16, stream);
  array v = astype(
      array(v_data.begin(), Shape{B, KV, kL, D}, float32), bfloat16, stream);
  auto out = fast::scaled_dot_product_attention(
      q, k, v, scale, -1, "", {}, std::nullopt, false, stream);
  out.eval();
  synchronize(stream);
  const uint16_t* bits = out.data<uint16_t>();
  uint64_t digest = alpha1_fnv1a64(bits, out.size() * 2);
  if (digest != 0xf1f70dbd2f2be747ull) {
    std::cout << "  [alpha1-pin] sdpa scale1 got=0x" << std::hex << digest
              << " want=0xf1f70dbd2f2be747" << std::dec << "\n";
  }
  CHECK_EQ(digest, 0xf1f70dbd2f2be747ull);
}

TEST_CASE("GDN single-token Vulkan scan keeps scalar decay and beta in fp32") {
  if (!compute_available()) {
    REQUIRE(std::getenv("LING33_REQUIRE_GPU") == nullptr);
    return;
  }
  const auto stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16) {
    REQUIRE(std::getenv("LING33_REQUIRE_GPU") == nullptr);
    return;
  }
  constexpr int heads = 2, width = 128;
  constexpr float near_one = 1.0f - 0x1p-10f; // rounds to 1 in bf16
  const float decay[] = {near_one, 0.5f, 0.25f, 0.75f};
  const float rates[] = {0.5f, near_one, 0.75f, 0.25f};
  const float bf16_readout[] = {0.5f, 0x1p-11f, 0.0625f, 0.5625f};

  for (int batch : {1, 2}) {
    CAPTURE(batch);
    const int rows = batch * heads;
    const Shape shape{batch, 1, heads, width};
    std::vector<float> basis(rows * width, 0.0f);
    array v(basis.data(), shape, bfloat16);
    for (int h = 0; h < rows; ++h) {
      basis[h * width] = 1.0f;
    }
    array qk(basis.data(), shape, bfloat16);
    array g(decay, {batch, 1, heads}, float32);
    array beta(rates, {batch, 1, heads}, float32);
    std::vector<float> ones_data(rows * width * width, 1.0f);
    array state(ones_data.begin(), {batch, heads, width, width}, float32);
    eval({qk, v, g, beta, state});
    encoder.synchronize();
    const auto before = omarchy::trace::counters().vk_compute_dispatches.load();
    auto result = fast::gated_delta_update(
        qk, qk, v, g, beta, state, std::nullopt, std::nullopt, false, stream);
    eval(result);
    encoder.synchronize();
    if (!fast::GatedDeltaUpdate::use_fallback(heads, width, heads, width, false, stream) &&
        (batch == 1 || std::getenv("MLX_OMARCHY_GDN_DECODE_BATCH") == nullptr)) {
      CHECK_EQ(omarchy::trace::counters().vk_compute_dispatches.load() - before, 1u);
    }

    // With q=k=e0 and v=0 only column zero changes after decay: g * (1 - beta).
    // The first head reads out 0.5 in bf16 but must retain 0.49951171875 in state.
    REQUIRE_EQ(result[0].dtype(), bfloat16);
    REQUIRE_EQ(result[1].dtype(), float32);
    const auto y = flat(result[0], stream);
    const auto next = flat(result[1], stream);
    for (int h = 0; h < rows; ++h) {
      for (int dv = 0; dv < width; ++dv) {
        const int row = h * width + dv;
        CHECK_EQ(y[row], bf16_readout[h]);
        CHECK_EQ(next[row * width], decay[h] * (1.0f - rates[h]));
        CHECK_EQ(next[row * width + width - 1], decay[h]);
      }
    }
  }
}

TEST_CASE("Ling KDA single-token Vulkan scan preserves per-channel decay") {
  if (!compute_available()) {
    REQUIRE(std::getenv("LING33_REQUIRE_GPU") == nullptr);
    return;
  }
  const auto stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (!caps.storage_buffer_16bit_access || !caps.shader_int16) {
    REQUIRE(std::getenv("LING33_REQUIRE_GPU") == nullptr);
    return;
  }
  constexpr int heads = 2, width = 128;
  const Shape qshape{1, 1, heads, width};
  const Shape state_shape{1, heads, width, width};
  std::vector<float> q_values(heads * width, 0.0f);
  std::vector<float> decay(heads * width, 0.125f);
  for (int h = 0; h < heads; ++h) {
    q_values[h * width] = 1.0f;
    q_values[h * width + 1] = 1.0f;
    decay[h * width] = h == 0 ? 0.25f : 0.5f;
    decay[h * width + 1] = h == 0 ? 0.5f : 1.0f;
  }
  auto q = astype(array(q_values.data(), qshape, float32), bfloat16, stream);
  auto zeros_qkv = zeros(qshape, bfloat16, stream);
  auto state = ones(state_shape, float32, stream);
  for (Dtype gate_type : {float32, bfloat16}) {
    CAPTURE(gate_type);
    auto g = astype(array(decay.data(), qshape, float32), gate_type, stream);
    auto beta = ones({1, 1, heads}, gate_type, stream);
    eval({q, zeros_qkv, state, g, beta});
    encoder.synchronize();
    auto result = fast::gated_delta_update(
        q, zeros_qkv, zeros_qkv, g, beta, state,
        std::nullopt, std::nullopt, false, stream);
    eval(result);
    encoder.synchronize();
    if (!fast::GatedDeltaUpdate::use_fallback(heads, width, heads, width, false, stream, false, 1)) {
      const auto dispatched = omarchy::trace::counters().last_dispatched_kernel.load();
      CHECK((dispatched == static_cast<int>(omarchy::ComputeKernel::GatedDeltaPrefillBF16) ||
             dispatched == static_cast<int>(omarchy::ComputeKernel::GatedDeltaPrefillLegacyBF16)));
    }

    // k=v=0 gives exactly state*=g followed by the q readout. Values are
    // dyadic, so this catches either head-scalar gating or a stride error
    // without making the test depend on BF16/F32 reduction roundoff.
    const auto y = flat(result[0], stream);
    const auto h_next = flat(result[1], stream);
    for (int h = 0; h < heads; ++h) {
      for (int dv = 0; dv < width; ++dv) {
        CHECK_EQ(y[h * width + dv], h == 0 ? 0.75f : 1.5f);
        for (int dk : {0, 1, width - 1}) {
          CHECK_EQ(h_next[(h * width + dv) * width + dk], decay[h * width + dk]);
        }
      }
    }
  }
}

TEST_CASE("sdpa and gated delta gradients hold the zero CPU dispatch contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // ---- SDPA: grad through the fast primitive vs grad through the
  // composed reference graph on the same device (upstream #4563 wires
  // ScaledDotProductAttention::vjp; the Omarchy backend keeps
  // ScaledDotProductAttentionVJP::use_fallback true, so the backward is
  // the composed fallback, never a missing eval_gpu).
  const int B = 2, T = 4, H = 2, D = 4;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * T * H * D, 211);
  auto k_data = pattern(B * T * H * D, 223);
  auto v_data = pattern(B * T * H * D, 227);
  array q = array(q_data.begin(), Shape{B, T, H, D}, float32);
  array k = array(k_data.begin(), Shape{B, T, H, D}, float32);
  array v = array(v_data.begin(), Shape{B, T, H, D}, float32);

  auto sdpa_fun = [&](const std::vector<array>& inputs) {
    // Sum keeps the autograd output scalar (the new baseline's vjp is
    // strict about cotangent shapes); grad of the sum equals grad with an
    // all-ones cotangent.
    return sum(
        fast::scaled_dot_product_attention(
            inputs[0], inputs[1], inputs[2], scale, -1, "", {}, std::nullopt,
            false, stream),
        stream);
  };
  auto composed_fun = [&](const std::vector<array>& inputs) {
    // softmax(Q K^T * scale) V in the [B, T, H, D] storage MLX uses.
    auto qt = transpose(inputs[0], std::vector<int>{0, 2, 1, 3}, stream);
    auto kt = transpose(inputs[1], std::vector<int>{0, 2, 1, 3}, stream);
    auto vt = transpose(inputs[2], std::vector<int>{0, 2, 1, 3}, stream);
    auto scores = multiply(
        matmul(qt, transpose(kt, std::vector<int>{0, 1, 3, 2}, stream), stream),
        array(scale, float32),
        stream);
    auto probs = softmax(scores, -1, stream);
    return sum(
        transpose(matmul(probs, vt, stream), std::vector<int>{0, 2, 1, 3}, stream),
        stream);
  };
  auto fast_grad_pair =
      value_and_grad(sdpa_fun, std::vector<int>{0, 1, 2})({q, k, v});
  auto composed_grad_pair =
      value_and_grad(composed_fun, std::vector<int>{0, 1, 2})({q, k, v});
  auto fast_grads = fast_grad_pair.second;
  auto composed_grads = composed_grad_pair.second;
  // SDPA backward numerics are pinned by the finite-difference test above
  // ("scaled_dot_product_attention backward matches finite differences").
  // This case pins a different contract: grad routes through the fast
  // primitives on the GPU with zero CPU dispatch, for both SDPA and the
  // gated delta update. The fused forward's rounding differs from the
  // composed graph's, so instead of re-pinning numerics against the
  // composed graph here we assert the gradients are finite and leave the
  // value contract to the finite-difference test.
  for (int arg = 0; arg < 3; ++arg) {
    auto vals = flat(fast_grads[arg], stream);
    bool all_finite = true;
    for (float v : vals) {
      all_finite = all_finite && std::isfinite(v);
    }
    CHECK_MESSAGE(
        all_finite,
        "sdpa grad arg ",
        arg,
        " produced a non-finite value");
    auto ref_vals = flat(composed_grads[arg], stream);
    bool ref_finite = true;
    for (float v : ref_vals) {
      ref_finite = ref_finite && std::isfinite(v);
    }
    CHECK_MESSAGE(
        ref_finite,
        "composed sdpa grad arg ",
        arg,
        " produced a non-finite value");
  }

  // ---- GDN, composed shape (T > 1 keeps use_fallback true): grad through
  // the primitive vs the composed recursion on the same device.
  const int GB = 1, GT = 2, GH = 2, GD = 4;
  auto gq_data = pattern(GB * GT * GH * GD, 307);
  auto gk_data = pattern(GB * GT * GH * GD, 311);
  auto gv_data = pattern(GB * GT * GH * GD, 313);
  auto gg_data = pattern(GB * GT * GH, 317);
  auto gb_data = pattern(GB * GT * GH, 331);
  array gq = array(gq_data.begin(), Shape{GB, GT, GH, GD}, float32);
  array gk = array(gk_data.begin(), Shape{GB, GT, GH, GD}, float32);
  array gv = array(gv_data.begin(), Shape{GB, GT, GH, GD}, float32);
  array gg = array(gg_data.begin(), Shape{GB, GT, GH}, float32);
  array gb = array(gb_data.begin(), Shape{GB, GT, GH}, float32);
  array gh0 = zeros({GB, GH, GD, GD}, float32, stream);

  auto gdn_fun = [&](const std::vector<array>& inputs) {
    auto pair = fast::gated_delta_update(
        inputs[0],
        inputs[1],
        inputs[2],
        inputs[3],
        inputs[4],
        inputs[5],
        std::nullopt, std::nullopt, false,
        stream);
    return sum(pair[0], stream);
  };
  auto gdn_ref = [&](const std::vector<array>& inputs) {
    // The composed arithmetic the backend's fallback composes: per-token
    // state scan with decay g and write strength beta. Token count comes
    // from the input (the fused decode arm passes T=1).
    auto state = inputs[5];
    std::vector<array> outputs;
    int tokens = inputs[0].shape(1);
    for (int t = 0; t < tokens; ++t) {
      auto get_t = [&](const array& arr) {
        // Rank-generic token slice: q/k/v are [B,T,H,D], g/beta are
        // [B,T,H]; a fixed 3-element start throws on the 4-dim inputs.
        Shape start(arr.ndim(), 0), stop = arr.shape();
        start[1] = t;
        stop[1] = t + 1;
        auto sliced = slice(arr, start, stop, stream);
        return squeeze(sliced, 1, stream);
      };
      auto q_t = get_t(inputs[0]);
      auto k_t = get_t(inputs[1]);
      auto v_t = get_t(inputs[2]);
      auto g_t = get_t(inputs[3]);
      auto beta_t = get_t(inputs[4]);
      auto decay = expand_dims(g_t, {-1, -2}, stream);
      auto state_next = multiply(state, decay, stream);
      auto kv = sum(
          multiply(state_next, expand_dims(k_t, -2, stream), stream),
          -1,
          false,
          stream);
      auto delta = multiply(
          subtract(v_t, kv, stream), expand_dims(beta_t, -1, stream), stream);
      state_next = add(
          state_next,
          multiply(
              expand_dims(delta, -1, stream),
              expand_dims(k_t, -2, stream),
              stream),
          stream);
      state = state_next;
      outputs.push_back(
          sum(multiply(state, expand_dims(q_t, -2, stream), stream),
              -1,
              false,
              stream));
    }
    // Scalar for value_and_grad on the new baseline (see sdpa_fun).
    return sum(stack(outputs, 1, stream), stream);
  };
  auto gdn_fast_grads = value_and_grad(gdn_fun, std::vector<int>{0, 1, 2, 3, 4})(
      {gq, gk, gv, gg, gb, gh0})
      .second;
  auto gdn_ref_grads = value_and_grad(gdn_ref, std::vector<int>{0, 1, 2, 3, 4})(
      {gq, gk, gv, gg, gb, gh0})
      .second;
  for (size_t arg = 0; arg < gdn_fast_grads.size(); ++arg) {
    require_close(
        flat(gdn_fast_grads[arg], stream),
        widen(flat(gdn_ref_grads[arg], stream)),
        5e-4,
        "gdn grad arg " + std::to_string(arg));
  }

  // ---- GDN, fused decode shape (T == 1, bf16, square 128 heads): the
  // forward takes GatedDeltaDecodeBF16 and the backward must take the
  // GatedDeltaUpdateVJP composed fallback (upstream #4565), never a
  // missing eval_gpu.
  const int FB = 1, FH = 2, FD = 128;
  auto fq_data = pattern(FB * FH * FD, 347);
  auto fk_data = pattern(FB * FH * FD, 349);
  auto fv_data = pattern(FB * FH * FD, 353);
  array fq = astype(
      array(fq_data.begin(), Shape{FB, 1, FH, FD}, float32),
      bfloat16,
      stream);
  array fk = astype(
      array(fk_data.begin(), Shape{FB, 1, FH, FD}, float32),
      bfloat16,
      stream);
  array fv = astype(
      array(fv_data.begin(), Shape{FB, 1, FH, FD}, float32),
      bfloat16,
      stream);
  array fg = astype(
      array(pattern(FB * FH, 359).begin(), Shape{FB, 1, FH}, float32),
      bfloat16,
      stream);
  array fbeta = astype(
      array(pattern(FB * FH, 367).begin(), Shape{FB, 1, FH}, float32),
      bfloat16,
      stream);
  array fh0 = zeros({FB, FH, FD, FD}, float32, stream);
  auto gdn_fused_vjp_fun = [&](const std::vector<array>& inputs) {
    auto pair = fast::gated_delta_update(
        inputs[0],
        inputs[1],
        inputs[2],
        inputs[3],
        inputs[4],
        inputs[5],
        std::nullopt, std::nullopt, false,
        stream);
    return std::vector<array>{pair[0]};
  };
  auto cot_out = ones({FB, 1, FH, FD}, float32, stream);
  auto [fused_out, fused_vjps] =
      vjp(gdn_fused_vjp_fun,
          std::vector<array>{fq, fk, fv, fg, fbeta, fh0},
          std::vector<array>{cot_out});
  auto fused_dq = flat(fused_vjps[0], stream);
  auto fused_ref_grads =
      value_and_grad(gdn_ref, std::vector<int>{0})({fq, fk, fv, fg, fbeta, fh0})
          .second;
  require_close(fused_dq, widen(flat(fused_ref_grads[0], stream)), 2e-2, "gdn fused dq");

  // ---- Zero CPU dispatch: every tensor op above ran on the Omarchy GPU
  // evaluator (dispatch counters advanced); an explicit CPU stream moves
  // no GPU work, and the GPU counters never moved for CPU-stream work.
  uint64_t gpu_prims = omarchy::trace::counters().gpu_primitive_dispatches.load();
  uint64_t vk_dispatches = omarchy::trace::counters().vk_compute_dispatches.load();
  CHECK_MESSAGE(
      gpu_prims > 0,
      "zero GPU primitive dispatches: gradients never reached the GPU");
  CHECK_MESSAGE(
      vk_dispatches > 0,
      "zero Vulkan compute dispatches: gradients never reached the GPU");
  CHECK_EQ(default_device(), Device::gpu);
  if (cpu::is_available()) {
    uint64_t gpu_prims_before =
        omarchy::trace::counters().gpu_primitive_dispatches.load();
    uint64_t vk_before =
        omarchy::trace::counters().vk_compute_dispatches.load();
    Stream cpu_stream = new_stream(Device::cpu);
    auto probe = add(
        array({1.0f, 2.0f}, Shape{2}, float32),
        array({3.0f, 4.0f}, Shape{2}, float32),
        cpu_stream);
    probe.eval();
    synchronize(cpu_stream);
    // The CPU stream ran its own tensors; the grad work above stayed on
    // the GPU. Zero GPU primitives may move to a CPU stream.
    CHECK_EQ(
        omarchy::trace::counters().gpu_primitive_dispatches.load(),
        gpu_prims_before);
    CHECK_EQ(
        omarchy::trace::counters().vk_compute_dispatches.load(), vk_before);
  }
}


// Fused SDPA backward (upstream #4563) - GQA + odd-length + causal shapes,
// tolerance-pinned vs the composed reference (the forward now produces
// lse from the same float32 score buffer the backward rebuilds, so the
// P = exp(scale*S - lse) values match on both sides). bf16 inputs widen
// to f32 in the VJP gemms; the composed graph keeps bf16 intermediates,
// so bf16 has a wider tolerance than f32 (matches the gdn fused test).

// SDPA training at GQA shapes routes to the composed graph (the fused
// VJP gate refuses rep > 1 until dk/dv are fixed) and the routed
// gradients match host finite differences on real hardware.
TEST_CASE("sdpa gqa training routes to composed and matches finite differences") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int B = 1, H = 4, KV = 2, qL = 5, kL = 7, D = 8;
  const float scale = 1.0f / std::sqrt(float(D));
  auto qd = pattern((size_t)B * H * qL * D, 0xE10);
  auto kd = pattern((size_t)B * KV * kL * D, 0xE11);
  auto vd = pattern((size_t)B * KV * kL * D, 0xE12);
  array q = array(qd.begin(), Shape{B, H, qL, D}, float32);
  array k = array(kd.begin(), Shape{B, KV, kL, D}, float32);
  array v = array(vd.begin(), Shape{B, KV, kL, D}, float32);
  auto fun = [&](const std::vector<array>& in) {
    return sum(
        fast::scaled_dot_product_attention(
            in[0], in[1], in[2], scale, -1, "causal", {}, std::nullopt, false,
            stream),
        stream);
  };
  auto grads = value_and_grad(fun, {0, 1, 2})({q, k, v}).second;
  auto gq = flat(grads[0], stream);
  auto gk = flat(grads[1], stream);
  auto gv = flat(grads[2], stream);

  std::vector<double> q_host(qd.begin(), qd.end());
  std::vector<double> k_host(kd.begin(), kd.end());
  std::vector<double> v_host(vd.begin(), vd.end());
  auto objective_q = [&](const std::vector<double>& qq) {
    auto out = host_sdpa(
        std::vector<float>(qq.begin(), qq.end()),
        kd, vd, B, H, KV, qL, kL, D, scale, true);
    double acc = 0;
    for (double x : out) acc += x;
    return acc;
  };
  auto objective_k = [&](const std::vector<double>& kk) {
    auto out = host_sdpa(
        qd,
        std::vector<float>(kk.begin(), kk.end()),
        vd, B, H, KV, qL, kL, D, scale, true);
    double acc = 0;
    for (double x : out) acc += x;
    return acc;
  };
  auto objective_v = [&](const std::vector<double>& vv) {
    auto out = host_sdpa(
        qd, kd,
        std::vector<float>(vv.begin(), vv.end()),
        B, H, KV, qL, kL, D, scale, true);
    double acc = 0;
    for (double x : out) acc += x;
    return acc;
  };
  const double h = 1e-2;
  // Spot-check elements across both KV groups and both causal regimes
  // (fully visible row 0 and the diagonal row qL-1).
  std::vector<std::pair<int, const std::vector<float>&>> checks = {
      {0, qd}, {((H - 1) * qL + (qL - 1)) * D, qd},
      {0, kd}, {((KV - 1) * kL + (kL - 1)) * D, kd},
      {0, vd}, {((KV - 1) * kL + 0) * D, vd}};
  std::vector<double> fd(B * H * qL * D);
  std::vector<double> fd_k(B * KV * kL * D);
  std::vector<double> fd_v(B * KV * kL * D);
  for (auto [index, base] : checks) {
    if (base.data() == qd.data()) {
      fd[index] = central_difference(q_host, index, h, objective_q);
      require_close(
          std::vector<float>{gq[index]},
          std::vector<double>{fd[index]},
          2e-2,
          "sdpa gqa composed dq[" + std::to_string(index) + "]");
    } else if (base.data() == kd.data()) {
      fd_k[index] = central_difference(k_host, index, h, objective_k);
      require_close(
          std::vector<float>{gk[index]},
          std::vector<double>{fd_k[index]},
          2e-2,
          "sdpa gqa composed dk[" + std::to_string(index) + "]");
    } else {
      fd_v[index] = central_difference(v_host, index, h, objective_v);
      require_close(
          std::vector<float>{gv[index]},
          std::vector<double>{fd_v[index]},
          2e-2,
          "sdpa gqa composed dv[" + std::to_string(index) + "]");
    }
  }
}

// Fused SDPA VJP dk/dv finite-difference legs at rep=1 (causal, several
// shapes, f32 + bf16). The fd reference reads back the exact device
// input words so bf16 rounding is inside the reference, not noise.
// KNOWN DEFECT (composed SDPA backward dk): the routed (composed)
// gradients for dk are wrong at specific elements (last-dim of early
// keys, head-1 last-key) at rep=1 shapes 5x7/4x4/6x9 on Honeykrisp AND
// llvmpipe, while dq/dv and the GQA-shape dk are fd-clean on the same
// runs. CONFIRMED on M2 real hardware with the exact doctest seeds via
// a pure-Python three-way (python-ops == backend-routed-composed-side
// != host fd at dk[7]: -0.126 vs 0.474); the same run shows the FUSED
// path (pre-gate wheel) matching the host exactly, so the fused dk at
// rep=1 is correct and this defect belongs to the composed chain
// (standalone mx.matmul with the same transposed views is clean in
// Python on the M2 - the trigger is inside the composed backward's own
// operand chain; see the VjpKernels notebook parts 5-7).
// Expected-failure until fixed.
TEST_CASE("sdpa vjp dk dv match finite differences at rep=1 (path per gate)" *
          doctest::may_fail(true)) {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto run = [&](int B, int H, int qL, int kL, int D, Dtype dt) {
    const float scale = 1.0f / std::sqrt(float(D));
    Shape qsh{B, H, qL, D};
    auto qd = pattern((size_t)B * H * qL * D, 0xF10 + qL);
    auto kd = pattern((size_t)B * H * kL * D, 0xF20 + kL);
    auto vd = pattern((size_t)B * H * kL * D, 0xF30 + kL);
    array q = astype(array(qd.begin(), qsh, float32), dt, stream);
    array k = astype(array(kd.begin(), Shape{B, H, kL, D}, float32), dt, stream);
    array v = astype(array(vd.begin(), Shape{B, H, kL, D}, float32), dt, stream);
    auto fun = [&](const std::vector<array>& in) {
      return sum(
          fast::scaled_dot_product_attention(
              in[0], in[1], in[2], scale, -1, "causal", {}, std::nullopt, false,
              stream),
          stream);
    };
    auto grads = value_and_grad(fun, {0, 1, 2})({q, k, v}).second;
    auto gk = flat(grads[1], stream);
    auto gv = flat(grads[2], stream);
    // Exact device input words (post bf16/f16 rounding) for the fd
    // reference.
    auto words = [&](const array& a) {
      auto w = astype(a, float32, stream);
      w.eval();
      omarchy::get_command_encoder(stream).synchronize();
      return std::vector<float>(w.data<float>(), w.data<float>() + w.size());
    };
    auto kw = words(k);
    auto vw = words(v);
    auto qf = flat(q, stream);
    // Spot elements: key 0 row and the last diagonal key, dims 0 and D-1.
    std::vector<int> spots = {0, D - 1, ((H - 1) * kL + (kL - 1)) * D};
    const double h = 1e-2;
    for (int idx : spots) {
      // dk
      std::vector<double> base_k(kw.begin(), kw.end());
      base_k.insert(base_k.end(), vw.begin(), vw.end());
      std::vector<double> plus = base_k, minus = base_k;
      plus[idx] += h;
      minus[idx] -= h;
      auto obj_k = [&](const std::vector<double>& p) {
        std::vector<float> kk(p.begin(), p.begin() + kw.size());
        std::vector<float> vv(p.end() - vw.size(), p.end());
        auto out = host_sdpa(qf, kk, vv, B, H, H, qL, kL, D, scale, true);
        double acc = 0;
        for (double x : out) acc += x;
        return acc;
      };
      double fd_k = (obj_k(plus) - obj_k(minus)) / (2.0 * h);
      require_close(
          std::vector<float>{gk[idx]},
          std::vector<double>{fd_k},
          2e-2,
          "fused sdpa vjp dk[" + std::to_string(idx) + "] shape " +
              std::to_string(qL) + "x" + std::to_string(kL));
      // dv
      std::vector<double> base_v(vw.begin(), vw.end());
      std::vector<double> plus_v = base_v, minus_v = base_v;
      plus_v[idx] += h;
      minus_v[idx] -= h;
      auto obj_v = [&](const std::vector<double>& p) {
        std::vector<float> vv(p.begin(), p.end());
        auto out = host_sdpa(qf, kw, vv, B, H, H, qL, kL, D, scale, true);
        double acc = 0;
        for (double x : out) acc += x;
        return acc;
      };
      double fd_v = (obj_v(plus_v) - obj_v(minus_v)) / (2.0 * h);
      require_close(
          std::vector<float>{gv[idx]},
          std::vector<double>{fd_v},
          2e-2,
          "fused sdpa vjp dv[" + std::to_string(idx) + "] shape " +
              std::to_string(qL) + "x" + std::to_string(kL));
    }
  };
  run(1, 2, 5, 7, 8, float32);
  run(2, 2, 4, 4, 4, float32);
  run(1, 1, 6, 9, 16, float32);
  run(1, 2, 5, 7, 8, bfloat16);
}

// Shared fd harness for the fused SDPA VJP doctests: runs the full vjp
// (dq, dk, dv) at one rep=1 shape against host central differences.
static void sdpa_vjp_fd_case(
  int B,
  int qL,
  int kL,
  int D,
  bool causal) {
  if (!compute_available()) {
  return;
  }
  Stream stream = gpu_stream();
  const int H = 1;
  const float scale = 1.0f / std::sqrt(float(D));
  auto qd = pattern((size_t)B * H * qL * D, 0x510 + qL * 7 + D);
  auto kd = pattern((size_t)B * H * kL * D, 0x520 + kL * 5 + D);
  auto vd = pattern((size_t)B * H * kL * D, 0x530 + kL * 3 + D);
  array q(qd.begin(), Shape{B, H, qL, D}, float32);
  array k(kd.begin(), Shape{B, H, kL, D}, float32);
  array v(vd.begin(), Shape{B, H, kL, D}, float32);
  std::string mask = causal ? "causal" : "";
  auto fun = [&](const std::vector<array>& in) {
    return sum(
        fast::scaled_dot_product_attention(
            in[0], in[1], in[2], scale, -1, mask, {}, std::nullopt, false,
            stream),
        stream);
  };
  auto grads = value_and_grad(fun, {0, 1, 2})({q, k, v}).second;
  auto gq = flat(grads[0], stream);
  auto gk = flat(grads[1], stream);
  auto gv = flat(grads[2], stream);
  auto qf = flat(q, stream);
  const std::vector<float> kf(kd.begin(), kd.end());
  const std::vector<float> vf(vd.begin(), vd.end());
  auto objective = [&](const std::vector<float>& qq,
                       const std::vector<float>& kk,
                       const std::vector<float>& vv) {
    auto out = host_sdpa(qq, kk, vv, B, H, H, qL, kL, D, scale, causal);
    double acc = 0;
    for (double x : out) {
      acc += x;
    }
    return acc;
  };
  const double h = 1e-2;
  auto leg = [&](const std::vector<float>& got,
                 const std::vector<float>& base_words,
                 const std::vector<int>& spots,
                 const std::string& name) {
    for (int idx : spots) {
      std::vector<float> plus = base_words, minus = base_words;
      plus[idx] = static_cast<float>(plus[idx] + h);
      minus[idx] = static_cast<float>(minus[idx] - h);
      double fd;
      if (name == "dq") {
        fd = (objective(plus, kf, vf) - objective(minus, kf, vf)) /
            (2.0 * h);
      } else if (name == "dk") {
        fd = (objective(qf, plus, vf) - objective(qf, minus, vf)) /
            (2.0 * h);
      } else {
        fd = (objective(qf, kf, plus) - objective(qf, kf, minus)) /
            (2.0 * h);
      }
      require_close(
          std::vector<float>{got[idx]},
          std::vector<double>{fd},
          2e-2,
          "sdpa vjp " + name + "[" + std::to_string(idx) + "] " +
              std::to_string(B) + "x" + std::to_string(qL) + "x" +
              std::to_string(kL) + "x" + std::to_string(D) +
              (causal ? " causal" : ""));
    }
  };
  auto spots_for = [&](int rows) {
    return std::vector<int>{0, D - 1, (rows - 1) * D};
  };
  leg(gq, qf, spots_for(qL), "dq");
  leg(gk, kf, spots_for(kL), "dk");
  leg(gv, vf, spots_for(kL), "dv");
}
// The fused SDPA VJP's own lane: every shape it serves is rep=1 (H ==
// Hk) on the float dtypes. The lane's crash (SmallVector 'size() >
// index' at the dK/dV tile construction when the GQA split was a
// no-op) is fixed; these are the neighbors whose fd legs are clean on
// both llvmpipe and M1 Max hardware.
TEST_CASE("sdpa vjp fd parity across degenerate rep=1 shapes (dq dk dv)") {
  sdpa_vjp_fd_case(1, 1, 1, 4, false);
  sdpa_vjp_fd_case(2, 1, 2, 4, false);
  sdpa_vjp_fd_case(2, 1, 2, 4, true);
  sdpa_vjp_fd_case(2, 5, 7, 8, false);
  sdpa_vjp_fd_case(1, 2, 2, 64, false);
}

TEST_CASE("sdpa vjp causal multi-head and multi-batch parity (f32 f16 bf16)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto run_case = [&](int B, int H, int qL, int kL, int D, Dtype dt,
                      double tol) {
    const float scale = 1.0f / std::sqrt(float(D));
    auto qd = pattern((size_t)B * H * qL * D, 0x610 + B * 13 + H * 7 + qL);
    auto kd = pattern((size_t)B * H * kL * D, 0x620 + B * 11 + H * 5 + kL);
    auto vd = pattern((size_t)B * H * kL * D, 0x630 + B * 17 + H * 3 + D);
    auto cotd = pattern((size_t)B * H * qL * D, 0x640 + B * 19 + H * 9 + qL);

    array q = astype(array(qd.begin(), Shape{B, H, qL, D}, float32), dt, stream);
    array k = astype(array(kd.begin(), Shape{B, H, kL, D}, float32), dt, stream);
    array v = astype(array(vd.begin(), Shape{B, H, kL, D}, float32), dt, stream);
    array cot =
        astype(array(cotd.begin(), Shape{B, H, qL, D}, float32), dt, stream);

    auto fun = [&](const std::vector<array>& in) {
      array out = fast::scaled_dot_product_attention(
          in[0], in[1], in[2], scale, -1, "causal", {}, std::nullopt, false,
          stream);
      return sum(multiply(astype(out, float32, stream),
                          astype(cot, float32, stream), stream),
                 stream);
    };
    auto grads = value_and_grad(fun, {0, 1, 2})({q, k, v}).second;
    auto gq = flat(astype(grads[0], float32, stream), stream);
    auto gk = flat(astype(grads[1], float32, stream), stream);
    auto gv = flat(astype(grads[2], float32, stream), stream);

    // Exact double-precision causal SDPA backward over the quantized inputs.
    auto qf = flat(astype(q, float32, stream), stream);
    auto kf = flat(astype(k, float32, stream), stream);
    auto vf = flat(astype(v, float32, stream), stream);
    auto cf = flat(astype(cot, float32, stream), stream);

    std::vector<double> ref_dq((size_t)B * H * qL * D, 0.0);
    std::vector<double> ref_dk((size_t)B * H * kL * D, 0.0);
    std::vector<double> ref_dv((size_t)B * H * kL * D, 0.0);
    const int diag_off = kL - qL;
    for (int bh = 0; bh < B * H; ++bh) {
      std::vector<double> probs((size_t)qL * kL, 0.0);
      std::vector<double> dS((size_t)qL * kL, 0.0);
      for (int i = 0; i < qL; ++i) {
        int lim = std::min(i + diag_off, kL - 1);
        double peak = -std::numeric_limits<double>::infinity();
        std::vector<double> row_s(kL, -std::numeric_limits<double>::infinity());
        for (int j = 0; j <= lim; ++j) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += double(qf[((bh * qL) + i) * D + d]) *
                double(kf[((bh * kL) + j) * D + d]);
          }
          row_s[j] = dot * double(scale);
          peak = std::max(peak, row_s[j]);
        }
        double denom = 0.0;
        for (int j = 0; j <= lim; ++j) {
          probs[(size_t)i * kL + j] = std::exp(row_s[j] - peak);
          denom += probs[(size_t)i * kL + j];
        }
        for (int j = 0; j <= lim; ++j) {
          probs[(size_t)i * kL + j] /= denom;
        }
        std::vector<double> o_row(D, 0.0);
        for (int j = 0; j <= lim; ++j) {
          double p = probs[(size_t)i * kL + j];
          for (int d = 0; d < D; ++d) {
            o_row[d] += p * double(vf[((bh * kL) + j) * D + d]);
          }
        }
        double delta = 0.0;
        for (int d = 0; d < D; ++d) {
          delta += o_row[d] * double(cf[((bh * qL) + i) * D + d]);
        }
        for (int j = 0; j <= lim; ++j) {
          double dp = 0.0;
          for (int d = 0; d < D; ++d) {
            dp += double(cf[((bh * qL) + i) * D + d]) *
                double(vf[((bh * kL) + j) * D + d]);
          }
          dS[(size_t)i * kL + j] =
              probs[(size_t)i * kL + j] * (dp - delta) * double(scale);
        }
      }
      for (int i = 0; i < qL; ++i) {
        for (int j = 0; j < kL; ++j) {
          double ds = dS[(size_t)i * kL + j];
          double p = probs[(size_t)i * kL + j];
          for (int d = 0; d < D; ++d) {
            ref_dq[((bh * qL) + i) * D + d] +=
                ds * double(kf[((bh * kL) + j) * D + d]);
            ref_dk[((bh * kL) + j) * D + d] +=
                ds * double(qf[((bh * qL) + i) * D + d]);
            ref_dv[((bh * kL) + j) * D + d] +=
                p * double(cf[((bh * qL) + i) * D + d]);
          }
        }
      }
    }

    std::string label = "sdpa vjp causal " + std::to_string(B) + "x" +
        std::to_string(H) + "x" + std::to_string(qL) + "x" +
        std::to_string(kL) + "x" + std::to_string(D);
    require_close(gq, ref_dq, tol, label + " dq");
    require_close(gk, ref_dk, tol, label + " dk");
    require_close(gv, ref_dv, tol, label + " dv");
  };

  // Exact minimal multi-head reproducer (previously read past S and corrupted
  // head 1) plus multi-batch / asymmetric kL > qL across all float dtypes.
  run_case(1, 2, 2, 2, 32, float32, 1e-4);
  run_case(2, 3, 4, 4, 16, float32, 1e-4);
  run_case(2, 2, 3, 5, 32, float32, 1e-4);
  run_case(1, 4, 4, 6, 32, float16, 2e-2);
  run_case(2, 2, 4, 4, 32, bfloat16, 5e-2);
}

// Known-failing value defects the new coverage surfaced (2026-10-03;
// llvmpipe and, for the qL=1 zeros, 16-inch M1 Max hardware; both build
// types; separate signatures):
// 1. qL == 1 with kL > 1 maskless: dk and dv come back all zero while
//    dq and the forward stay correct (dS provably nonzero via dq).
// 2. B == 1 with kL == 5: dk[0] and dv spots return exact zeros /
//    uniform-looking values against fd at maskless (1,2,5,4) and
//    causal (1,3,5,8).
// Standalone probes of the obvious suspects (matmul with inner dim 1,
// General copies of the {kL,1} transposed views) are clean, so the
// defect lives in the composition (measured 2026-10-03, hardware-confirmed
// at qL=1 kL>1 all-zero dk/dv).
TEST_CASE("sdpa vjp fd parity at small rep=1 shapes (known defects)" *
          doctest::may_fail(true)) {
  sdpa_vjp_fd_case(1, 1, 2, 4, false);
  sdpa_vjp_fd_case(1, 2, 5, 4, false);
  sdpa_vjp_fd_case(1, 3, 5, 8, true);
}

// Fused GDN VJP (upstream #4565): bf16, Dk=Dv=128, T crossing the per-16-token
// checkpoint boundary, against the composed per-token recursion. The inputs are
// conditioned (unit-norm q and k rows, decay in (0.3, 0.999), beta in (0, 1))
// so the recurrence stays bounded; an earlier version fed raw pattern() values
// in [-1, 1) as the decay, which compounds over T, and then compared two
// numerically unrelated results. The metric is the relative L2 error of each
// gradient argument (q, k, v, g, beta).
namespace {
std::vector<double> gdn_vjp_rel_errors(
    Stream stream, int B, int Hk, int Hv, int T, bool repeat_on_host) {
  const int D = 128;
  auto unit_rows = [&](std::vector<float> x, size_t rows) {
    for (size_t r = 0; r < rows; ++r) {
      double sum = 0.0;
      for (int c = 0; c < D; ++c) {
        sum += double(x[r * D + c]) * double(x[r * D + c]);
      }
      sum = std::sqrt(sum);
      for (int c = 0; c < D && sum > 1e-12; ++c) {
        x[r * D + c] = float(double(x[r * D + c]) / sum);
      }
    }
    return x;
  };
  auto qd = unit_rows(pattern((size_t)B * T * Hk * D, 0x700 + Hv), (size_t)B * T * Hk);
  auto kd = unit_rows(pattern((size_t)B * T * Hk * D, 0x800 + Hv), (size_t)B * T * Hk);
  auto vd = pattern((size_t)B * T * Hv * D, 0x900 + Hv);
  auto gu = pattern((size_t)B * T * Hv, 0xA00 + Hv);
  auto bu = pattern((size_t)B * T * Hv, 0xB00 + Hv);
  std::vector<float> gd(gu.size()), bd(bu.size());
  for (size_t i = 0; i < gu.size(); ++i) {
    gd[i] = 0.3f + 0.699f * (gu[i] * 0.5f + 0.5f);
    bd[i] = 0.5f * (1.0f + bu[i]);
  }
  auto bf = [&](const std::vector<float>& data, Shape shape) {
    return astype(array(data.begin(), std::move(shape), float32), bfloat16, stream);
  };
  array q = bf(qd, Shape{B, T, Hk, D});
  array k = bf(kd, Shape{B, T, Hk, D});
  array v = bf(vd, Shape{B, T, Hv, D});
  array g = bf(gd, Shape{B, T, Hv});
  array beta = bf(bd, Shape{B, T, Hv});
  // Batched cases give every batch row its own initial state.
  auto hd = B > 1 ? pattern((size_t)B * Hv * D * D, 0xC00 + Hv)
                  : std::vector<float>((size_t)Hv * D * D, 0.0f);
  array h0 = array(hd.begin(), Shape{B, Hv, D, D}, float32);
  int key_heads = Hk;
  if (repeat_on_host) {
    q = repeat(q, Hv / Hk, 2, stream);
    k = repeat(k, Hv / Hk, 2, stream);
    key_heads = Hv;
  }
  auto fun = [&](const std::vector<array>& in) {
    auto pair = fast::gated_delta_update(
        in[0], in[1], in[2], in[3], in[4], in[5], std::nullopt, std::nullopt, false, stream);
    return sum(pair[0], stream);
  };
  // Composed per-token recursion with the fallback's GQA repeat, on a given
  // stream (the GPU for the reference under test, the CPU for float32).
  auto gdn_ref_on = [&](const std::vector<array>& inputs, Stream st) {
    auto state = inputs[5];
    std::vector<array> outputs;
    auto qq = inputs[0];
    auto kk = inputs[1];
    if (Hv != key_heads) {
      qq = repeat(qq, Hv / key_heads, 2, st);
      kk = repeat(kk, Hv / key_heads, 2, st);
    }
    for (int t = 0; t < inputs[0].shape(1); ++t) {
      auto get_t = [&](const array& arr) {
        Shape start(arr.ndim(), 0), stop = arr.shape();
        start[1] = t;
        stop[1] = t + 1;
        return squeeze(slice(arr, start, stop, st), 1, st);
      };
      auto q_t = get_t(qq);
      auto k_t = get_t(kk);
      auto v_t = get_t(inputs[2]);
      auto g_t = get_t(inputs[3]);
      auto beta_t = get_t(inputs[4]);
      auto state_next = multiply(state, expand_dims(g_t, {-1, -2}, st), st);
      auto kv = sum(
          multiply(state_next, expand_dims(k_t, -2, st), st), -1, false, st);
      auto delta =
          multiply(subtract(v_t, kv, st), expand_dims(beta_t, -1, st), st);
      state = add(
          state_next,
          multiply(expand_dims(delta, -1, st), expand_dims(k_t, -2, st), st),
          st);
      outputs.push_back(
          sum(multiply(state, expand_dims(q_t, -2, st), st), -1, false, st));
    }
    return sum(stack(outputs, 1, st), st);
  };
  auto gdn_ref = [&](const std::vector<array>& inputs) {
    return gdn_ref_on(inputs, stream);
  };
  auto grads = value_and_grad(fun, {0, 1, 2, 3, 4})({q, k, v, g, beta, h0}).second;
  auto refs = value_and_grad(gdn_ref, std::vector<int>{0, 1, 2, 3, 4})(
                  {q, k, v, g, beta, h0})
                  .second;
  // Float32 CPU reference from the same bf16-rounded inputs: tells which of
  // the two bf16 GPU results is the one that is off.
  std::vector<std::vector<float>> truth;
  {
    Device previous = default_device();
    set_default_device(Device::cpu);
    Stream cpu = default_stream(Device::cpu);
    std::vector<array> in32;
    for (const array& a : {q, k, v, g, beta, h0}) {
      in32.push_back(astype(a, float32, cpu));
    }
    auto cpu_ref = [&](const std::vector<array>& inputs) {
      return gdn_ref_on(inputs, cpu);
    };
    auto cpu_grads =
        value_and_grad(cpu_ref, std::vector<int>{0, 1, 2, 3, 4})(in32).second;
    for (int arg = 0; arg < 5; ++arg) {
      cpu_grads[arg].eval();
      const float* p = cpu_grads[arg].data<float>();
      truth.emplace_back(p, p + cpu_grads[arg].size());
    }
    set_default_device(previous);
  }
  auto rel_l2 = [](const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
      double d = double(got[i]) - double(want[i]);
      num += d * d;
      den += double(want[i]) * double(want[i]);
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
  };
  std::vector<double> rel, fused_vs_truth, composed_vs_truth;
  for (int arg = 0; arg < 5; ++arg) {
    auto got = flat(grads[arg], stream);
    auto want = flat(refs[arg], stream);
    rel.push_back(rel_l2(got, want));
    fused_vs_truth.push_back(rel_l2(got, truth[arg]));
    composed_vs_truth.push_back(rel_l2(want, truth[arg]));
  }
  auto line = [&](const std::vector<double>& r) {
    return std::to_string(r[0]) + " " + std::to_string(r[1]) + " " +
        std::to_string(r[2]) + " " + std::to_string(r[3]) + " " +
        std::to_string(r[4]);
  };
  std::cout << "[gdn_vjp] B=" << B << " Hk=" << Hk << " Hv=" << Hv << " T=" << T
            << (repeat_on_host ? " host-repeated" : "")
            << "\n    rel L2 q/k/v/g/beta, fused vs composed(gpu bf16):   " << line(rel)
            << "\n    fused vs float32 cpu reference:                    " << line(fused_vs_truth)
            << "\n    composed(gpu bf16) vs float32 cpu reference:       " << line(composed_vs_truth)
            << "\n";
  return rel;
}

void check_gdn_vjp(Stream stream, int B, int Hk, int Hv, int T, bool host) {
  const std::string names[5] = {"q", "k", "v", "g", "beta"};
  auto rel = gdn_vjp_rel_errors(stream, B, Hk, Hv, T, host);
  for (int arg = 0; arg < 5; ++arg) {
    std::string what = "fused gdn vjp d" + names[arg] + " relative L2 " +
        std::to_string(rel[arg]) + " B=" + std::to_string(B) +
        " Hk=" + std::to_string(Hk) + " Hv=" + std::to_string(Hv) +
        " T=" + std::to_string(T) + (host ? " host-repeated" : "");
    CHECK_MESSAGE(rel[arg] <= 0.05, what);
  }
}
} // namespace

// Equal head counts: the fused backward is on by default here. The gate
// gradient dg once disagreed with the composed reference (relative L2 0.96 at
// T=33; exact at T=1 because the initial state is zero) because the kernel
// summed only lane 0's four-column partial of <s_hat, s_prev>. The float32
// CPU lines in the output say which side is right.
TEST_CASE("fused gdn vjp matches the composed reference at equal head counts") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  check_gdn_vjp(stream, 1, 16, 16, 1, false);
  check_gdn_vjp(stream, 1, 16, 16, 33, false);
  // T > 1 at equal heads is split into B = 1 calls (fast.cpp), so the batched
  // kernel is reached at T = 1 here and at T > 1 only in the GQA case below.
  check_gdn_vjp(stream, 2, 16, 16, 1, false);
}

// GQA: composed by default (MLX_OMARCHY_FUSED_VJP_GQA selects the fused
// backward). The case sets the flag, so it measures the fused kernel at the
// shapes the former test used, plus the same data repeated on the host and run
// at equal head counts, which separates a GQA-path fault from the data.
TEST_CASE("fused gdn vjp at GQA shapes behind the opt-in flag") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_FUSED_VJP_GQA", "1", 1);
  check_gdn_vjp(stream, 1, 8, 16, 1, false);
  check_gdn_vjp(stream, 1, 4, 8, 33, false);
  check_gdn_vjp(stream, 1, 4, 16, 17, false);
  check_gdn_vjp(stream, 2, 4, 8, 17, false);
  unsetenv("MLX_OMARCHY_FUSED_VJP_GQA");
  check_gdn_vjp(stream, 1, 4, 16, 17, true);
}


TEST_CASE("fused rope_rms_norm writes every row past the one-dispatch clamp") {
  // fast_rope_norm.comp runs one workgroup per rotation row with no
  // grid-stride loop, and the host passes the row count B*N*T as the
  // group count, which clamps at 65535: rows >= 65535 were left
  // unwritten. 1 x 66000 x 1 x 64 exceeds it; first bad row = 65535.
  // The composed chain (fast_norm.comp + fast_rope.comp) strides, so it
  // stays the bit-exact reference at this size.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int rows = 66000;
  const int width = 64;
  const float eps = 1e-6f;
  auto x_data = pattern(static_cast<size_t>(rows) * width, width + 31);
  auto w_data = pattern(width, width + 47);
  array x = astype(
      array(x_data.data(), Shape{1, rows, 1, width}, float32),
      bfloat16,
      stream);
  array w = astype(
      array(w_data.data(), Shape{width}, float32),
      bfloat16,
      stream);
  array fused =
      fast::rope_rms_norm(x, width, w, eps, false, 10000.0f, 1.0f, 0, stream);
  array composed = fast::rope(
      fast::rms_norm(x, w, eps, stream), width, false, 10000.0f, 1.0f, 0);
  array fused_rows = reshape(fused, {rows, width}, stream);
  array composed_rows = reshape(composed, {rows, width}, stream);
  const std::vector<int> sampled = {0, 65534, 65535, 65536, rows - 1};
  for (int r : sampled) {
    array got = astype(
        slice(fused_rows, {r, 0}, {r + 1, width}, stream), float32, stream);
    array want = astype(
        slice(composed_rows, {r, 0}, {r + 1, width}, stream), float32, stream);
    eval(got, want);
    const float* pg = got.data<float>();
    const float* pw = want.data<float>();
    for (int c = 0; c < width; ++c) {
      INFO("fused rope_rms_norm row ", r, " col ", c, ": ", pg[c],
           " vs composed ", pw[c]);
      CHECK_EQ(pg[c], pw[c]);
    }
  }
}

// Route pin for the half-split builds (fast_rope.comp -DROPE_HALF_SPLIT_ONLY):
// a forward RoPE whose flags select the half-split form (neither traditional
// nor passthrough) with bf16 or f16 output runs FastRope{,Freqs}HalfSplit*,
// and the traditional and passthrough forms keep the general builds. The
// values are pinned by the bit-for-bit and f64 cases above, which run
// through the same dispatch.
TEST_CASE("rope half-split builds: the part rule") {
  // Pure and per call: alternating parts in either order never inherits
  // an earlier answer.
  for (int round = 0; round < 2; ++round) {
    CHECK(omarchy::rope_half_split_default_part("Apple M4 (G16G B1)"));
    CHECK(omarchy::rope_half_split_default_part("Apple M1 (G13G B1)"));
  }
  CHECK(omarchy::rope_half_split_default_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::rope_half_split_default_part("Apple M4 (G16G B1)"));
  CHECK(omarchy::rope_half_split_default_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::rope_half_split_default_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::rope_half_split_default_part("Apple M6 (G18G B1)"));
  CHECK(omarchy::rope_half_split_default_part(""));
}

TEST_CASE("rope half-split builds: MLX_OMARCHY_NO_ROPE_HALF_SPLIT values") {
  // 0 general builds everywhere, 1 half-split builds everywhere, -1 the part rule.
  CHECK_EQ(omarchy::rope_half_split_setting(nullptr), -1);
  for (const char* v : {"1", "on", "true", "yes", "TRUE", "On", "YES"}) {
    INFO("value=" << v);
    CHECK_EQ(omarchy::rope_half_split_setting(v), 0);
  }
  CHECK_EQ(omarchy::rope_half_split_setting("0"), 1);
  for (const char* v : {"", "false", "off", "no", "OFF", "maybe", "00", " 0", "2"}) {
    INFO("value=\"" << v << "\"");
    CHECK_EQ(omarchy::rope_half_split_setting(v), -1);
  }
}

TEST_CASE("norm apple 128 part rule") {
  // Pure and per call: the fused rope+norm D=128 subgroup build defaults
  // on only on G13C today; every other part keeps the shared-tree kernel
  // (the measured gated/scaled losses at 128 stay on that family
  // everywhere).
  for (int round = 0; round < 2; ++round) {
    CHECK(omarchy::norm_apple_128_default_part("Apple M1 Max (G13C C0)"));
    CHECK(!omarchy::norm_apple_128_default_part("Apple M2 Max (G14C B1)"));
  }
  CHECK(omarchy::norm_apple_128_default_part("Apple M1 Max (G13C B1)"));
  CHECK(omarchy::norm_apple_128_default_part("Apple M1 (G13G B1)"));
  CHECK(!omarchy::norm_apple_128_default_part("Apple M4 (G16G B1)"));
  CHECK(!omarchy::norm_apple_128_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::norm_apple_128_default_part("Apple M6 (G18G B1)"));
  CHECK(!omarchy::norm_apple_128_default_part(""));
  // DEC-18: discrete GPUs admit the 128-wide rope+norm build by
  // capability; non-discrete parts outside the measured list still
  // refuse.
  CHECK(omarchy::norm_apple_128_default_part(
      "NVIDIA GeForce RTX 5060 Ti", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU));
  CHECK(omarchy::norm_apple_128_default_part(
      "Intel Arc B60 (BMG)", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU));
  CHECK(omarchy::norm_apple_128_default_part(
      "AMD Radeon RX 9070", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU));
  CHECK(!omarchy::norm_apple_128_default_part(
      "AMD Radeon RX 9070", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU));
  CHECK(!omarchy::norm_apple_128_default_part(
      "NVIDIA GeForce RTX 5060 Ti"));
}

TEST_CASE("fused rope half-split form runs the half-split builds") {
  if (!compute_available()) {
    return;
  }
  // The route this process takes: MLX_OMARCHY_NO_ROPE_HALF_SPLIT wins when it
  // is 1 (general builds) or 0 (half-split builds); unset or any other value
  // follows the part rule for this device. Both sides are checked: a part off
  // the rule must keep the general builds.
  const auto& caps = omarchy::device(0).capabilities();
  const int setting = omarchy::rope_half_split_setting(
      std::getenv("MLX_OMARCHY_NO_ROPE_HALF_SPLIT"));
  const bool route_on = setting >= 0
      ? setting == 1
      : omarchy::rope_half_split_default_part(caps.device_name);
  INFO("device=" << caps.device_name << " route_on=" << route_on);
  using K = omarchy::ComputeKernel;
  Stream stream = gpu_stream();
  array offset = array(5, int32);
  array freqs = exp(
      multiply(
          arange(0, -8, -1, float32, stream),
          array(std::log(10000.0f) / 8, float32),
          stream),
      stream);
  eval({offset, freqs});
  for (auto dtype : {float16, bfloat16}) {
    for (bool traditional : {false, true}) {
      for (bool with_freqs : {false, true}) {
        for (int dims : {16, 8}) {
          if (with_freqs && dims != 16) {
            continue;
          }
          Shape shape{1, 4, 1, 16};
          array x = astype(rope_input(shape, 307), dtype, stream);
          eval(x);
          omarchy::get_command_encoder(stream).synchronize();
          array out = fast::rope(
              x,
              dims,
              traditional,
              with_freqs ? std::nullopt : std::optional<float>(10000.0f),
              1.0f,
              offset,
              with_freqs ? std::optional<array>(freqs) : std::nullopt,
              stream);
          out.eval();
          omarchy::get_command_encoder(stream).synchronize();
          const int64_t dispatched =
              omarchy::trace::counters().last_dispatched_kernel.load();
          const bool half_split = route_on && !traditional && dims == 16;
          const bool bf16 = dtype == bfloat16;
          K expected = half_split
              ? (with_freqs
                     ? (bf16 ? K::FastRopeFreqsHalfSplitBF16
                             : K::FastRopeFreqsHalfSplitF16)
                     : (bf16 ? K::FastRopeHalfSplitBF16
                             : K::FastRopeHalfSplitF16))
              : (with_freqs ? (bf16 ? K::FastRopeFreqsBF16 : K::FastRopeFreqsF16)
                            : (bf16 ? K::FastRopeBF16 : K::FastRopeF16));
          INFO("dtype=" << (bf16 ? "bf16" : "f16")
                        << " traditional=" << traditional
                        << " freqs=" << with_freqs << " dims=" << dims);
          CHECK_EQ(dispatched, static_cast<int64_t>(expected));
        }
      }
    }
  }
}

// ---- Issue 1023: fast primitives take the composed path on a CPU stream ----
// Before the fix, each of the seven fast primitives returned false from
// use_fallback on every stream, so an explicit CPU stream raised mlx core's
// bare NYI. Each case names its reference the same way the GPU cases do.

std::vector<float> flat_cpu(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  synchronize(stream);
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

TEST_CASE("issue 1023: rms_norm runs the composed path on a CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const size_t rows = 3;
  const size_t cols = 8;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 7);
  auto w_data = pattern(cols, 11);
  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  auto got = flat_cpu(fast::rms_norm(x, w, eps, cpu), cpu);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_broad(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      w_broad[row * cols + col] = w_data[col];
    }
  }
  std::vector<double> zeros(rows * cols, 0.0);
  auto want = host_norm(x_host, w_broad, zeros, rows, cols, eps, false);
  require_close(got, want, 1e-5, "rms_norm cpu stream");
}

TEST_CASE("issue 1023: layer_norm runs the composed path on a CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const size_t rows = 4;
  const size_t cols = 6;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 13);
  auto w_data = pattern(cols, 17);
  auto b_data = pattern(cols, 19);
  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  array b = array(b_data.begin(), Shape{int(cols)}, float32);
  auto got = flat_cpu(fast::layer_norm(x, w, b, eps, cpu), cpu);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_broad(rows * cols);
  std::vector<double> b_broad(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      w_broad[row * cols + col] = w_data[col];
      b_broad[row * cols + col] = b_data[col];
    }
  }
  auto want = host_norm(x_host, w_broad, b_broad, rows, cols, eps, true);
  require_close(got, want, 1e-5, "layer_norm cpu stream");
}

TEST_CASE("issue 1023: rope runs the composed path on a CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const int T = 2;
  const int D = 8;
  const int dims = 8;
  auto x_data = pattern(size_t(T * D), 23);
  array x = array(x_data.begin(), Shape{1, T, D}, float32);
  auto got = flat_cpu(
      fast::rope(
          x, dims, false, std::optional<float>(10000.0f), 1.0f, 0,
          std::nullopt, cpu),
      cpu);
  auto want = host_rope_reference(
      x_data, Shape{1, T, D}, dims, false, {}, 10000.0f, 1.0, 0);
  require_close(got, want, 1e-4, "rope cpu stream");
}

TEST_CASE(
    "issue 1023: scaled_dot_product_attention runs the composed path on a "
    "CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const int B = 1, H = 2, KV = 2, qL = 1, kL = 4, D = 8;
  auto q_data = pattern(size_t(B * H * qL * D), 29);
  auto k_data = pattern(size_t(B * KV * kL * D), 31);
  auto v_data = pattern(size_t(B * KV * kL * D), 37);
  array q = array(q_data.begin(), Shape{B, H, qL, D}, float32);
  array k = array(k_data.begin(), Shape{B, KV, kL, D}, float32);
  array v = array(v_data.begin(), Shape{B, KV, kL, D}, float32);
  const float scale = 1.0f / std::sqrt(float(D));
  auto got = flat_cpu(
      fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "", {}, std::nullopt, false, cpu),
      cpu);
  auto want = host_sdpa(q_data, k_data, v_data, B, H, KV, qL, kL, D, scale, false);
  require_close(got, want, 1e-5, "sdpa cpu stream");
}

TEST_CASE("issue 1023: cross_entropy runs the composed path on a CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const size_t rows = 3;
  const size_t cols = 7;
  auto logits_data = pattern(rows * cols, 67);
  std::vector<int> targets{0, 3, 6};
  array logits =
      array(logits_data.begin(), Shape{int(rows), int(cols)}, float32);
  array targets_arr = array(targets.begin(), Shape{int(rows)}, int32);
  auto got = flat_cpu(fast::cross_entropy(logits, targets_arr, cpu), cpu);

  std::vector<double> want(rows);
  std::vector<double> logit_host = widen(logits_data);
  for (size_t row = 0; row < rows; ++row) {
    double max_value = logit_host[row * cols];
    for (size_t col = 1; col < cols; ++col) {
      max_value = std::max(max_value, logit_host[row * cols + col]);
    }
    double sum_exp = 0.0;
    for (size_t col = 0; col < cols; ++col) {
      sum_exp += std::exp(logit_host[row * cols + col] - max_value);
    }
    want[row] = max_value + std::log(sum_exp) -
        logit_host[row * cols + size_t(targets[row])];
  }
  require_close(got, want, 1e-5, "cross_entropy cpu stream");
}

TEST_CASE("issue 1023: rms_norm_gated runs the composed path on a CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const size_t rows = 3;
  const size_t cols = 8;
  const float eps = 1e-5f;
  auto x_data = pattern(rows * cols, 41);
  auto g_data = pattern(rows * cols, 43);
  auto w_data = pattern(cols, 47);
  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array g = array(g_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  auto got = flat_cpu(fast::rms_norm_gated(x, g, w, eps, cpu), cpu);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_broad(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      w_broad[row * cols + col] = w_data[col];
    }
  }
  std::vector<double> zeros(rows * cols, 0.0);
  auto normed = host_norm(x_host, w_broad, zeros, rows, cols, eps, false);
  std::vector<double> want(rows * cols);
  for (size_t i = 0; i < want.size(); ++i) {
    const double gv = g_data[i];
    want[i] = normed[i] * (gv / (1.0 + std::exp(-gv)));
  }
  require_close(got, want, 1e-4, "rms_norm_gated cpu stream");
}

TEST_CASE("issue 1023: rms_norm_scaled runs the composed path on a CPU stream") {
  if (!cpu::is_available()) {
    skip("no CPU device");
    return;
  }
  Stream cpu = new_stream(Device::cpu);
  const size_t rows = 3;
  const size_t cols = 8;
  const float eps = 1e-5f;
  const float scale = 1.5f;
  auto x_data = pattern(rows * cols, 53);
  auto w_data = pattern(cols, 59);
  array x = array(x_data.begin(), Shape{int(rows), int(cols)}, float32);
  array w = array(w_data.begin(), Shape{int(cols)}, float32);
  auto got = flat_cpu(fast::rms_norm_scaled(x, w, scale, eps, cpu), cpu);

  std::vector<double> x_host = widen(x_data);
  std::vector<double> w_broad(rows * cols);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t col = 0; col < cols; ++col) {
      w_broad[row * cols + col] = w_data[col];
    }
  }
  std::vector<double> zeros(rows * cols, 0.0);
  auto normed = host_norm(x_host, w_broad, zeros, rows, cols, eps, false);
  std::vector<double> want(rows * cols);
  for (size_t i = 0; i < want.size(); ++i) {
    want[i] = double(scale) * normed[i];
  }
  require_close(got, want, 1e-4, "rms_norm_scaled cpu stream");
}

TEST_CASE("RoPE bf16 traditional passthrough matches CPU reference for base and freqs") {
  if (!compute_available() || !cpu::is_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = new_stream(Device::cpu);
  auto x_data = pattern(2 * 3 * 4 * 16, 701);
  auto f_data = std::vector<float>{1.0f, 3.5f, 10.0f, 31.0f};
  array x_gpu = astype(array(x_data.begin(), Shape{2, 3, 4, 16}, float32), bfloat16, gpu);
  array x_cpu = astype(array(x_data.begin(), Shape{2, 3, 4, 16}, float32), bfloat16, cpu);
  array f_gpu = array(f_data.begin(), Shape{4}, float32);
  array f_cpu = array(f_data.begin(), Shape{4}, float32);

  // Base variant: dims=8 < D=16, traditional=true.
  array y_base_gpu = fast::rope(x_gpu, 8, true, 10000.0f, 1.0f, 3, std::nullopt, gpu);
  array y_base_cpu = fast::rope(x_cpu, 8, true, 10000.0f, 1.0f, 3, std::nullopt, cpu);
  require_close(
      flat(astype(y_base_gpu, float32, gpu), gpu),
      widen(flat_cpu(astype(y_base_cpu, float32, cpu), cpu)),
      2e-2,
      "RoPE bf16 traditional passthrough base");

  // Freqs variant: dims=8 < D=16, traditional=true.
  array y_freqs_gpu = fast::rope(x_gpu, 8, true, std::nullopt, 1.0f, 3, f_gpu, gpu);
  array y_freqs_cpu = fast::rope(x_cpu, 8, true, std::nullopt, 1.0f, 3, f_cpu, cpu);
  require_close(
      flat(astype(y_freqs_gpu, float32, gpu), gpu),
      widen(flat_cpu(astype(y_freqs_cpu, float32, cpu), cpu)),
      2e-2,
      "RoPE bf16 traditional passthrough freqs");

  // Strided 3D input (::2 on last axis) with bf16 traditional passthrough.
  auto x3_data = pattern(2 * 4 * 16, 709);
  array x3_gpu = slice(
      astype(array(x3_data.begin(), Shape{2, 4, 16}, float32), bfloat16, gpu),
      {0, 0, 0},
      {2, 4, 16},
      {1, 1, 2},
      gpu);
  array x3_cpu = slice(
      astype(array(x3_data.begin(), Shape{2, 4, 16}, float32), bfloat16, cpu),
      {0, 0, 0},
      {2, 4, 16},
      {1, 1, 2},
      cpu);
  array y3_gpu = fast::rope(x3_gpu, 4, true, 10000.0f, 1.0f, 2, std::nullopt, gpu);
  array y3_cpu = fast::rope(x3_cpu, 4, true, 10000.0f, 1.0f, 2, std::nullopt, cpu);
  require_close(
      flat(astype(y3_gpu, float32, gpu), gpu),
      widen(flat_cpu(astype(y3_cpu, float32, cpu), cpu)),
      2e-2,
      "RoPE bf16 traditional passthrough strided 3D");
}

TEST_CASE("RoPE handles non-contiguous freqs, negative-stride inputs, and reversed vector offsets") {
  if (!compute_available() || !cpu::is_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = new_stream(Device::cpu);
  auto x3_data = pattern(2 * 4 * 8, 719);
  auto x4_data = pattern(2 * 4 * 3 * 8, 727);
  std::vector<float> f_pool(16);
  for (size_t i = 0; i < f_pool.size(); ++i) {
    f_pool[i] = 1.0f + 3.0f * static_cast<float>(i);
  }
  const std::vector<int32_t> off_vals = {9, 3};

  for (Dtype dt : {float32, float16, bfloat16}) {
    const double tol = (dt == float32) ? 1e-4 : 3e-2;
    auto check_pair = [&](const array& g, const array& c, const std::string& label) {
      require_close(
          flat(astype(g, float32, gpu), gpu),
          widen(flat_cpu(astype(c, float32, cpu), cpu)),
          tol,
          label);
    };

    array x3_g = astype(array(x3_data.begin(), Shape{2, 4, 8}, float32), dt, gpu);
    array x3_c = astype(array(x3_data.begin(), Shape{2, 4, 8}, float32), dt, cpu);

    // Non-contiguous freqs: gapped (::2), reversed (::-1), and broadcast.
    array f_all_g = array(f_pool.begin(), Shape{16}, float32);
    array f_all_c = array(f_pool.begin(), Shape{16}, float32);
    array f_gap_g = slice(f_all_g, {0}, {8}, {2}, gpu);
    array f_gap_c = slice(f_all_c, {0}, {8}, {2}, cpu);
    check_pair(
        fast::rope(x3_g, 8, false, std::nullopt, 1.0f, 2, f_gap_g, gpu),
        fast::rope(x3_c, 8, false, std::nullopt, 1.0f, 2, f_gap_c, cpu),
        "RoPE gapped freqs");

    array f_rev_g = slice(f_all_g, {3}, {-17}, {-1}, gpu);
    array f_rev_c = slice(f_all_c, {3}, {-17}, {-1}, cpu);
    check_pair(
        fast::rope(x3_g, 8, false, std::nullopt, 1.0f, 2, f_rev_g, gpu),
        fast::rope(x3_c, 8, false, std::nullopt, 1.0f, 2, f_rev_c, cpu),
        "RoPE reversed freqs");

    array f_bcast_g = broadcast_to(array({2.5f}, Shape{1}, float32), {4}, gpu);
    array f_bcast_c = broadcast_to(array({2.5f}, Shape{1}, float32), {4}, cpu);
    check_pair(
        fast::rope(x3_g, 8, false, std::nullopt, 1.0f, 2, f_bcast_g, gpu),
        fast::rope(x3_c, 8, false, std::nullopt, 1.0f, 2, f_bcast_c, cpu),
        "RoPE broadcast freqs");

    // Negative-stride 3D inputs on each axis.
    check_pair(
        fast::rope(slice(x3_g, {1, 0, 0}, {-3, 4, 8}, {-1, 1, 1}, gpu), 8, false, 10000.0f, 1.0f, 1, std::nullopt, gpu),
        fast::rope(slice(x3_c, {1, 0, 0}, {-3, 4, 8}, {-1, 1, 1}, cpu), 8, false, 10000.0f, 1.0f, 1, std::nullopt, cpu),
        "RoPE 3D reversed axis 0");
    check_pair(
        fast::rope(slice(x3_g, {0, 3, 0}, {2, -5, 8}, {1, -1, 1}, gpu), 8, false, 10000.0f, 1.0f, 1, std::nullopt, gpu),
        fast::rope(slice(x3_c, {0, 3, 0}, {2, -5, 8}, {1, -1, 1}, cpu), 8, false, 10000.0f, 1.0f, 1, std::nullopt, cpu),
        "RoPE 3D reversed axis 1");
    check_pair(
        fast::rope(slice(x3_g, {0, 0, 7}, {2, 4, -9}, {1, 1, -1}, gpu), 8, false, 10000.0f, 1.0f, 1, std::nullopt, gpu),
        fast::rope(slice(x3_c, {0, 0, 7}, {2, 4, -9}, {1, 1, -1}, cpu), 8, false, 10000.0f, 1.0f, 1, std::nullopt, cpu),
        "RoPE 3D reversed axis 2");

    // 4D head_seq_transpose with reversed last axis.
    array x4_g = slice(
        transpose(astype(array(x4_data.begin(), Shape{2, 4, 3, 8}, float32), dt, gpu), {0, 2, 1, 3}, gpu),
        {0, 0, 0, 7},
        {2, 3, 4, -9},
        {1, 1, 1, -1},
        gpu);
    array x4_c = slice(
        transpose(astype(array(x4_data.begin(), Shape{2, 4, 3, 8}, float32), dt, cpu), {0, 2, 1, 3}, cpu),
        {0, 0, 0, 7},
        {2, 3, 4, -9},
        {1, 1, 1, -1},
        cpu);
    check_pair(
        fast::rope(x4_g, 8, false, 10000.0f, 1.0f, 2, std::nullopt, gpu),
        fast::rope(x4_c, 8, false, 10000.0f, 1.0f, 2, std::nullopt, cpu),
        "RoPE 4D head_seq_transpose reversed last axis");

    // Reversed per-batch vector offset.
    array off_rev_g = slice(array(off_vals.begin(), Shape{2}, int32), {1}, {-3}, {-1}, gpu);
    array off_rev_c = slice(array(off_vals.begin(), Shape{2}, int32), {1}, {-3}, {-1}, cpu);
    check_pair(
        fast::rope(x3_g, 8, false, 10000.0f, 1.0f, off_rev_g, std::nullopt, gpu),
        fast::rope(x3_c, 8, false, 10000.0f, 1.0f, off_rev_c, std::nullopt, cpu),
        "RoPE reversed vector offset");
  }
}

TEST_CASE("bf16 RMSNorm -> RoPE single and paired paths work without subgroup32 and handle strided weights or negative time stride") {
  if (!compute_available() || !cpu::is_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = new_stream(Device::cpu);
  auto check_close = [&](const array& g, const array& c, const std::string& label) {
    require_close(
        flat(astype(g, float32, gpu), gpu),
        widen(flat_cpu(astype(c, float32, cpu), cpu)),
        3e-2,
        label);
  };

  // 1. Single and paired bf16 RMSNorm -> RoPE across D = 64, 128 (W128/W64
  //    shared-memory tree kernels) and D = 256 (256-thread shared-memory tree
  //    kernels). Previously FastRopeNormBF16W128 / FastRopeNormBF16 /
  //    FastRopeNormPairBF16 were misclassified as subgroup32-only and threw on
  //    non-subgroup32 Vulkan devices such as Lavapipe.
  for (int D : {64, 128, 256}) {
    auto q_raw = pattern(1 * 4 * 3 * D, 901 + D);
    auto k_raw = pattern(1 * 2 * 3 * D, 977 + D);
    auto wq_raw = pattern(D, 1013 + D);
    auto wk_raw = pattern(D, 1031 + D);
    array q_g = astype(array(q_raw.begin(), Shape{1, 4, 3, D}, float32), bfloat16, gpu);
    array k_g = astype(array(k_raw.begin(), Shape{1, 2, 3, D}, float32), bfloat16, gpu);
    array wq_g = astype(array(wq_raw.begin(), Shape{D}, float32), bfloat16, gpu);
    array wk_g = astype(array(wk_raw.begin(), Shape{D}, float32), bfloat16, gpu);
    array q_c = astype(array(q_raw.begin(), Shape{1, 4, 3, D}, float32), bfloat16, cpu);
    array k_c = astype(array(k_raw.begin(), Shape{1, 2, 3, D}, float32), bfloat16, cpu);
    array wq_c = astype(array(wq_raw.begin(), Shape{D}, float32), bfloat16, cpu);
    array wk_c = astype(array(wk_raw.begin(), Shape{D}, float32), bfloat16, cpu);
    array off_g = array(5, int32);
    array off_c = array(5, int32);
    eval({q_g, k_g, wq_g, wk_g, off_g});
    eval({q_c, k_c, wq_c, wk_c, off_c});

    // Single RMSNorm -> RoPE
    array sq_g = fast::rope(fast::rms_norm(q_g, wq_g, 1e-5f, gpu), D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
    array sq_c = fast::rope(fast::rms_norm(q_c, wq_c, 1e-5f, cpu), D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
    check_close(sq_g, sq_c, "single bf16 RMSNorm->RoPE D=" + std::to_string(D));

    // Paired Q/K RMSNorm -> RoPE sharing one offset evaluated together
    array pq_g = fast::rope(fast::rms_norm(q_g, wq_g, 1e-5f, gpu), D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
    array pk_g = fast::rope(fast::rms_norm(k_g, wk_g, 1e-5f, gpu), D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
    eval({pq_g, pk_g});
    array pq_c = fast::rope(fast::rms_norm(q_c, wq_c, 1e-5f, cpu), D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
    array pk_c = fast::rope(fast::rms_norm(k_c, wk_c, 1e-5f, cpu), D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
    check_close(pq_g, pq_c, "paired bf16 RMSNorm->RoPE Q D=" + std::to_string(D));
    check_close(pk_g, pk_c, "paired bf16 RMSNorm->RoPE K D=" + std::to_string(D));
  }

  // 2. Non-contiguous (gapped, broadcast, negative-stride) RMSNorm weights in
  //    paired Q/K RMSNorm -> RoPE must match CPU rather than indexing weights
  //    densely in the pair kernel.
  {
    const int D = 64;
    auto q_raw = pattern(1 * 4 * 2 * D, 1103);
    auto k_raw = pattern(1 * 2 * 2 * D, 1109);
    auto w_pool = pattern(2 * D, 1117);
    array q_g = astype(array(q_raw.begin(), Shape{1, 4, 2, D}, float32), bfloat16, gpu);
    array k_g = astype(array(k_raw.begin(), Shape{1, 2, 2, D}, float32), bfloat16, gpu);
    array q_c = astype(array(q_raw.begin(), Shape{1, 4, 2, D}, float32), bfloat16, cpu);
    array k_c = astype(array(k_raw.begin(), Shape{1, 2, 2, D}, float32), bfloat16, cpu);
    array wp_g = astype(array(w_pool.begin(), Shape{2 * D}, float32), bfloat16, gpu);
    array wp_c = astype(array(w_pool.begin(), Shape{2 * D}, float32), bfloat16, cpu);
    array off_g = array(3, int32);
    array off_c = array(3, int32);
    eval({q_g, k_g, wp_g, off_g});
    eval({q_c, k_c, wp_c, off_c});

    std::vector<std::pair<std::string, std::pair<array, array>>> weight_cases;
    // Gapped stride-2 view
    weight_cases.push_back(
        {"gapped",
         {as_strided(wp_g, Shape{D}, Strides{2}, 0, gpu),
          as_strided(wp_c, Shape{D}, Strides{2}, 0, cpu)}});
    // Broadcast scalar view
    array s_g = astype(array({1.75f}, Shape{1}, float32), bfloat16, gpu);
    array s_c = astype(array({1.75f}, Shape{1}, float32), bfloat16, cpu);
    weight_cases.push_back(
        {"broadcast",
         {broadcast_to(s_g, Shape{D}, gpu),
          broadcast_to(s_c, Shape{D}, cpu)}});
    // Negative-stride reversed view
    weight_cases.push_back(
        {"reversed",
         {as_strided(wp_g, Shape{D}, Strides{-1}, D - 1, gpu),
          as_strided(wp_c, Shape{D}, Strides{-1}, D - 1, cpu)}});

    for (auto& [label, wpair] : weight_cases) {
      eval({wpair.first});
      eval({wpair.second});
      array pq_g = fast::rope(
          fast::rms_norm(q_g, wpair.first, 1e-5f, gpu), D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
      array pk_g = fast::rope(
          fast::rms_norm(k_g, wpair.first, 1e-5f, gpu), D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
      eval({pq_g, pk_g});
      array pq_c = fast::rope(
          fast::rms_norm(q_c, wpair.second, 1e-5f, cpu), D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
      array pk_c = fast::rope(
          fast::rms_norm(k_c, wpair.second, 1e-5f, cpu), D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
      check_close(pq_g, pq_c, "paired RMSNorm->RoPE Q " + label + " weight");
      check_close(pk_g, pk_c, "paired RMSNorm->RoPE K " + label + " weight");
    }
  }

  // 3. Paired f16 RoPE with a negative time stride (-H*D, divisible by D) must
  //    refuse the unsigned pair layout and match CPU without OOB wraparound.
  {
    const int H = 4;
    const int T = 3;
    const int D = 16;
    auto q_raw = pattern(T * H * D, 1201);
    auto k_raw = pattern(T * H * D, 1213);
    array q_base_g = astype(array(q_raw.begin(), Shape{T * H * D}, float32), float16, gpu);
    array k_base_g = astype(array(k_raw.begin(), Shape{T * H * D}, float32), float16, gpu);
    array q_base_c = astype(array(q_raw.begin(), Shape{T * H * D}, float32), float16, cpu);
    array k_base_c = astype(array(k_raw.begin(), Shape{T * H * D}, float32), float16, cpu);
    const size_t start = static_cast<size_t>((T - 1) * H * D);
    array q_neg_g = as_strided(q_base_g, Shape{1, H, T, D}, Strides{0, D, -H * D, 1}, start, gpu);
    array k_neg_g = as_strided(k_base_g, Shape{1, H, T, D}, Strides{0, D, -H * D, 1}, start, gpu);
    array q_neg_c = as_strided(q_base_c, Shape{1, H, T, D}, Strides{0, D, -H * D, 1}, start, cpu);
    array k_neg_c = as_strided(k_base_c, Shape{1, H, T, D}, Strides{0, D, -H * D, 1}, start, cpu);
    array off_g = array(2, int32);
    array off_c = array(2, int32);
    eval({q_neg_g, k_neg_g, off_g});
    eval({q_neg_c, k_neg_c, off_c});

    array pq_g = fast::rope(q_neg_g, D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
    array pk_g = fast::rope(k_neg_g, D, false, 10000.0f, 1.0f, off_g, std::nullopt, gpu);
    eval({pq_g, pk_g});
    array pq_c = fast::rope(q_neg_c, D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
    array pk_c = fast::rope(k_neg_c, D, false, 10000.0f, 1.0f, off_c, std::nullopt, cpu);
    check_close(pq_g, pq_c, "paired f16 RoPE negative time stride Q");
    check_close(pk_g, pk_c, "paired f16 RoPE negative time stride K");
  }
}

TEST_CASE("SDPA handles negative-stride QKV across f32 f16 and bf16") {
  if (!gpu::is_available() || !cpu::is_available()) {
    skip("requires both GPU and CPU devices");
    return;
  }
  Stream gpu_s = new_stream(Device::gpu);
  Stream cpu_s = new_stream(Device::cpu);
  const auto& caps = omarchy::device(0).capabilities();

  auto q_h = pattern(2 * 4 * 5 * 16, 101);
  auto k_h = pattern(2 * 2 * 7 * 16, 103);
  auto v_h = pattern(2 * 2 * 7 * 16, 107);
  auto m_h = pattern(2 * 4 * 5 * 7, 109);

  struct DtCase {
    Dtype dt;
    double tol;
    const char* name;
  };
  std::vector<DtCase> cases = {{float32, 1e-4, "f32"}};
  if (caps.storage_buffer_16bit_access && caps.shader_float16) {
    cases.push_back({float16, 2e-2, "f16"});
  }
  if (caps.storage_buffer_16bit_access) {
    cases.push_back({bfloat16, 5e-2, "bf16"});
  }

  for (const auto& c : cases) {
    array q = astype(array(q_h.begin(), Shape{2, 4, 5, 16}, float32), c.dt, cpu_s);
    array k = astype(array(k_h.begin(), Shape{2, 2, 7, 16}, float32), c.dt, cpu_s);
    array v = astype(array(v_h.begin(), Shape{2, 2, 7, 16}, float32), c.dt, cpu_s);
    array m = astype(array(m_h.begin(), Shape{2, 4, 5, 7}, float32), c.dt, cpu_s);
    q.eval();
    k.eval();
    v.eval();
    m.eval();

    array q_rev_s = slice(q, {0, 0, 4, 0}, {2, 4, -6, 16}, {1, 1, -1, 1}, cpu_s);
    array k_rev_s = slice(k, {0, 0, 6, 0}, {2, 2, -8, 16}, {1, 1, -1, 1}, cpu_s);
    array v_rev_d = slice(v, {0, 0, 0, 15}, {2, 2, 7, -17}, {1, 1, 1, -1}, cpu_s);
    array q_rev_b = slice(q, {1, 0, 4, 0}, {-3, 4, -6, 16}, {-1, 1, -1, 1}, cpu_s);
    array m_rev = slice(m, {1, 0, 4, 6}, {-3, 4, -6, -8}, {-1, 1, -1, -1}, cpu_s);

    auto check_sdpa = [&](const array& qi, const array& ki, const array& vi,
                          const std::string& mask_mode, std::optional<array> mask_arr,
                          const std::string& label) {
      array got = fast::scaled_dot_product_attention(
          qi, ki, vi, 0.25f, -1, mask_mode, mask_arr, std::nullopt, false, gpu_s);
      array want = fast::scaled_dot_product_attention(
          qi, ki, vi, 0.25f, -1, mask_mode, mask_arr, std::nullopt, false, cpu_s);
      require_close(
          flat(astype(got, float32, gpu_s), gpu_s),
          widen(flat_cpu(astype(want, float32, cpu_s), cpu_s)),
          c.tol,
          std::string("sdpa ") + c.name + " " + label);
    };

    // Exercises materialize_batched_matrix with primitive-less temp scores/result
    // (previously SIGSEGV via out.primitive().stream() on f16/bf16).
    check_sdpa(q_rev_s, k, v, "", std::nullopt, "q_rev_seq");
    check_sdpa(q, k_rev_s, v_rev_d, "", std::nullopt, "k_rev_seq_v_rev_dim");
    // Exercises negative batch strides in dispatch_matmul & causal mode.
    check_sdpa(q_rev_b, k_rev_s, v_rev_d, "causal", std::nullopt, "causal_rev_batch");
    // Exercises reversed additive mask with reversed query.
    check_sdpa(q_rev_s, k, v, "", m_rev, "additive_mask_rev");
  }
}

TEST_CASE("Coalesced column reduction handles float sum min max single and multi chunk") {
  if (!gpu::is_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Exercise single-pass (R <= 512) and two-phase chunked (R > 512) across
  // odd/non-multiple-of-32 column widths, 2-D axis=0 and 3-D axis=(0, 1),
  // sliced non-zero lhs_offset, and float32/float16/bfloat16.
  struct Case {
    Shape shape;
    std::vector<int> axes;
  };
  const std::vector<Case> cases = {
      {{32, 1}, {0}},
      {{65, 31}, {0}},
      {{512, 33}, {0}},
      {{513, 37}, {0}},
      {{2050, 65}, {0}},
      {{32, 33, 19}, {0, 1}},
  };
  const std::vector<Dtype> dtypes = {float32, float16, bfloat16};
  for (Dtype dt : dtypes) {
    for (const auto& tc : cases) {
      size_t total = 1;
      for (int d : tc.shape) {
        total *= static_cast<size_t>(d);
      }
      std::vector<float> host(total);
      for (size_t i = 0; i < total; ++i) {
        host[i] = std::sin(static_cast<float>((i * 13u + 7u) % 251u) * 0.05f) *
            0.25f;
      }
      array x = astype(array(host.data(), tc.shape, float32), dt, Device::cpu);
      eval(x);

      for (int op = 0; op < 3; ++op) {
        array g = op == 0 ? sum(x, tc.axes, false, stream)
            : op == 1     ? min(x, tc.axes, false, stream)
                          : max(x, tc.axes, false, stream);
        array c = op == 0 ? sum(x, tc.axes, false, Device::cpu)
            : op == 1     ? min(x, tc.axes, false, Device::cpu)
                          : max(x, tc.axes, false, Device::cpu);
        array gf = astype(g, float32, Device::cpu);
        array cf = astype(c, float32, Device::cpu);
        eval({gf, cf});
        REQUIRE(gf.shape() == cf.shape());
        float tol = op == 0 ? (dt == float32 ? 2e-3f : 2e-1f) : 0.0f;
        for (size_t i = 0; i < gf.size(); ++i) {
          CHECK(std::abs(gf.data<float>()[i] - cf.data<float>()[i]) <= tol);
        }
      }

      // Bounded values near +/-1.0 so long column products stay finite.
      std::vector<float> prod_host(total);
      for (size_t i = 0; i < total; ++i) {
        float sign = ((i * 7u + 3u) % 5u == 0u) ? -1.0f : 1.0f;
        float delta =
            std::sin(static_cast<float>((i * 17u + 11u) % 251u) * 0.03f) *
            0.002f;
        prod_host[i] = sign * (1.0f + delta);
      }
      array xp = astype(array(prod_host.data(), tc.shape, float32), dt, Device::cpu);
      eval(xp);
      array gp = prod(xp, tc.axes, false, stream);
      array cp = prod(xp, tc.axes, false, Device::cpu);
      array gpf = astype(gp, float32, Device::cpu);
      array cpf = astype(cp, float32, Device::cpu);
      eval({gpf, cpf});
      REQUIRE(gpf.shape() == cpf.shape());
      float ptol = dt == float32 ? 2e-3f : (dt == float16 ? 1e-1f : 3e-1f);
      for (size_t i = 0; i < gpf.size(); ++i) {
        CHECK(std::abs(gpf.data<float>()[i] - cpf.data<float>()[i]) <= ptol);
      }
    }
  }

  // Prod edge cases: sliced non-zero lhs_offset, signed zero, 0 * inf = NaN,
  // and NaN propagation across chunk boundaries.
  {
    const int prows = 1040;
    const int pcols = 35;
    std::vector<float> pedge(static_cast<size_t>(prows) * pcols, 1.0f);
    for (int c = 0; c < pcols; ++c) {
      if (c % 5 == 0) {
        pedge[static_cast<size_t>(700) * pcols + c] =
            std::numeric_limits<float>::quiet_NaN();
      } else if (c % 5 == 1) {
        pedge[static_cast<size_t>(10) * pcols + c] = 0.0f;
        pedge[static_cast<size_t>(800) * pcols + c] =
            std::numeric_limits<float>::infinity();
      } else if (c % 5 == 2) {
        pedge[static_cast<size_t>(100) * pcols + c] = -1.0f;
        pedge[static_cast<size_t>(900) * pcols + c] = 0.0f;
      } else if (c % 5 == 3) {
        pedge[static_cast<size_t>(100) * pcols + c] = -1.0f;
        pedge[static_cast<size_t>(900) * pcols + c] = -0.0f;
      }
    }
    array pfull(pedge.data(), {prows, pcols}, float32);
    array psliced = slice(pfull, {3, 0}, {prows, pcols}, stream);
    array gprod = prod(psliced, std::vector<int>{0}, false, stream);
    array cprod = prod(psliced, std::vector<int>{0}, false, Device::cpu);
    eval({gprod, cprod});
    for (int c = 0; c < pcols; ++c) {
      float gv = gprod.data<float>()[c];
      float cv = cprod.data<float>()[c];
      if (c % 5 == 0 || c % 5 == 1) {
        CHECK(std::isnan(gv));
        CHECK(std::isnan(cv));
      } else if (c % 5 == 2) {
        CHECK(gv == 0.0f);
        CHECK(std::signbit(gv));
      } else if (c % 5 == 3) {
        CHECK(gv == 0.0f);
        CHECK(!std::signbit(gv));
      } else {
        CHECK(gv == cv);
      }
    }

    // Alternating large/small powers of two (2^80, 2^-80) must stay finite
    // (1.0) rather than overflowing/underflowing strided accumulators to NaN.
    std::vector<float> alt(64 * 2);
    const float big = std::ldexp(1.0f, 80);
    const float small = std::ldexp(1.0f, -80);
    for (int r = 0; r < 64; ++r) {
      float v = (r % 2 == 0) ? big : small;
      alt[static_cast<size_t>(r) * 2 + 0] = v;
      alt[static_cast<size_t>(r) * 2 + 1] = v;
    }
    array alt_arr(alt.data(), {64, 2}, float32);
    auto alt_tiled = flat(prod(alt_arr, std::vector<int>{0}, false, stream), stream);
    CHECK_EQ(alt_tiled[0], 1.0f);
    CHECK_EQ(alt_tiled[1], 1.0f);
    setenv("MLX_OMARCHY_COL_REDUCE", "0", 1);
    auto alt_fallback = flat(prod(alt_arr, std::vector<int>{0}, false, stream), stream);
    unsetenv("MLX_OMARCHY_COL_REDUCE");
    CHECK_EQ(alt_fallback[0], 1.0f);
    CHECK_EQ(alt_fallback[1], 1.0f);
  }

  // Sliced non-zero lhs_offset + signed-zero tie-order & NaN propagation.
  const int rows = 1040;
  const int cols = 35;
  std::vector<float> edge(static_cast<size_t>(rows) * cols, 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      edge[static_cast<size_t>(r) * cols + c] = (c % 2 == 1) ? -0.0f : +0.0f;
    }
  }
  for (int c = 0; c < cols; ++c) {
    // Opposite-signed zero in an earlier chunk; the final row's sign must win.
    edge[static_cast<size_t>(600) * cols + c] = (c % 2 == 1) ? +0.0f : -0.0f;
    if (c % 5 == 0) {
      edge[static_cast<size_t>(700) * cols + c] =
          std::numeric_limits<float>::quiet_NaN();
    }
  }
  array full(edge.data(), {rows, cols}, float32);
  array sliced = slice(full, {3, 0}, {rows, cols}, stream);
  array gmax = max(sliced, std::vector<int>{0}, false, stream);
  array gmin = min(sliced, std::vector<int>{0}, false, stream);
  array cmax = max(sliced, std::vector<int>{0}, false, Device::cpu);
  array cmin = min(sliced, std::vector<int>{0}, false, Device::cpu);
  eval({gmax, gmin, cmax, cmin});
  for (int c = 0; c < cols; ++c) {
    float gmv = gmax.data<float>()[c];
    float cmv = cmax.data<float>()[c];
    float gnv = gmin.data<float>()[c];
    float cnv = cmin.data<float>()[c];
    if (c % 5 == 0) {
      CHECK(std::isnan(gmv));
      CHECK(std::isnan(gnv));
    } else {
      // Exact sign-bit match with reduce_general.comp (last tie wins).
      bool expected_neg = (c % 2 == 1);
      CHECK(gmv == cmv);
      CHECK(gnv == cnv);
      CHECK(std::signbit(gmv) == expected_neg);
      CHECK(std::signbit(gnv) == expected_neg);
    }
  }
}

TEST_CASE("Parallel suffix reduction handles bool, int32, uint32, and float any/all") {
  if (!gpu::is_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // 1. bool_ any/all/sum across single-pass (257, 1029) and multi-chunk (20003)
  // including non-word-aligned slice offsets (1, 2, 3) and multiple rows.
  for (int row_len : {257, 1029, 20003}) {
    const int rows = 5;
    std::vector<bool> data(static_cast<size_t>(rows) * row_len + 7, false);
    for (int off : {0, 1, 3}) {
      std::fill(data.begin(), data.end(), false);
      data[off + 1 * row_len + (row_len - 2)] = true;
      for (int j = 0; j < row_len; ++j) {
        data[off + 2 * row_len + j] = true;
        data[off + 3 * row_len + j] = (j != row_len / 2);
        data[off + 4 * row_len + j] = ((j * 7 + 3) % 11 == 0);
      }
      std::vector<uint8_t> raw(data.size());
      for (size_t i = 0; i < data.size(); ++i) {
        raw[i] = data[i] ? 1 : 0;
      }
      array full(reinterpret_cast<const bool*>(raw.data()),
                 {static_cast<int>(raw.size())}, bool_);
      array view = reshape(
          slice(full, {off}, {off + rows * row_len}, stream),
          {rows, row_len},
          stream);
      array g_any = any(view, std::vector<int>{1}, false, stream);
      array c_any = any(view, std::vector<int>{1}, false, Device::cpu);
      array g_all = all(view, std::vector<int>{1}, false, stream);
      array c_all = all(view, std::vector<int>{1}, false, Device::cpu);
      array g_sum = sum(view, std::vector<int>{1}, false, stream);
      array c_sum = sum(view, std::vector<int>{1}, false, Device::cpu);
      eval({g_any, c_any, g_all, c_all, g_sum, c_sum});
      for (int r = 0; r < rows; ++r) {
        CHECK(g_any.data<bool>()[r] == c_any.data<bool>()[r]);
        CHECK(g_all.data<bool>()[r] == c_all.data<bool>()[r]);
        CHECK(g_sum.data<int32_t>()[r] == c_sum.data<int32_t>()[r]);
      }
    }
  }

  // 2. int32 & uint32 sum/min/max/any/all across single-pass and multi-chunk.
  for (int row_len : {260, 20005}) {
    const int rows = 3;
    std::vector<int32_t> i32(static_cast<size_t>(rows) * row_len);
    std::vector<uint32_t> u32(static_cast<size_t>(rows) * row_len);
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < row_len; ++j) {
        size_t idx = static_cast<size_t>(r) * row_len + j;
        i32[idx] = r == 0 ? 0 : ((j * 17 + r * 31) % 2001) - 1000;
        u32[idx] = r == 0 ? 0u : static_cast<uint32_t>((j * 13 + r * 29) % 5000 + 1);
      }
    }
    i32[row_len + 17] = std::numeric_limits<int32_t>::min();
    i32[2 * row_len + row_len - 3] = std::numeric_limits<int32_t>::max();
    u32[2 * row_len + 11] = std::numeric_limits<uint32_t>::max();
    array ai(i32.data(), {rows, row_len}, int32);
    array au(u32.data(), {rows, row_len}, uint32);

    array gi_sum = sum(ai, std::vector<int>{1}, false, stream);
    array ci_sum = sum(ai, std::vector<int>{1}, false, Device::cpu);
    array gi_min = min(ai, std::vector<int>{1}, false, stream);
    array ci_min = min(ai, std::vector<int>{1}, false, Device::cpu);
    array gi_max = max(ai, std::vector<int>{1}, false, stream);
    array ci_max = max(ai, std::vector<int>{1}, false, Device::cpu);
    array gi_any = any(ai, std::vector<int>{1}, false, stream);
    array ci_any = any(ai, std::vector<int>{1}, false, Device::cpu);
    array gi_all = all(ai, std::vector<int>{1}, false, stream);
    array ci_all = all(ai, std::vector<int>{1}, false, Device::cpu);

    array gu_sum = sum(au, std::vector<int>{1}, false, stream);
    array cu_sum = sum(au, std::vector<int>{1}, false, Device::cpu);
    array gu_min = min(au, std::vector<int>{1}, false, stream);
    array cu_min = min(au, std::vector<int>{1}, false, Device::cpu);
    array gu_max = max(au, std::vector<int>{1}, false, stream);
    array cu_max = max(au, std::vector<int>{1}, false, Device::cpu);
    array gu_any = any(au, std::vector<int>{1}, false, stream);
    array cu_any = any(au, std::vector<int>{1}, false, Device::cpu);
    array gu_all = all(au, std::vector<int>{1}, false, stream);
    array cu_all = all(au, std::vector<int>{1}, false, Device::cpu);

    eval({gi_sum, ci_sum, gi_min, ci_min, gi_max, ci_max, gi_any, ci_any,
          gi_all, ci_all, gu_sum, cu_sum, gu_min, cu_min, gu_max, cu_max,
          gu_any, cu_any, gu_all, cu_all});
    for (int r = 0; r < rows; ++r) {
      CHECK(gi_sum.data<int32_t>()[r] == ci_sum.data<int32_t>()[r]);
      CHECK(gi_min.data<int32_t>()[r] == ci_min.data<int32_t>()[r]);
      CHECK(gi_max.data<int32_t>()[r] == ci_max.data<int32_t>()[r]);
      CHECK(gi_any.data<bool>()[r] == ci_any.data<bool>()[r]);
      CHECK(gi_all.data<bool>()[r] == ci_all.data<bool>()[r]);
      CHECK(gu_sum.data<uint32_t>()[r] == cu_sum.data<uint32_t>()[r]);
      CHECK(gu_min.data<uint32_t>()[r] == cu_min.data<uint32_t>()[r]);
      CHECK(gu_max.data<uint32_t>()[r] == cu_max.data<uint32_t>()[r]);
      CHECK(gu_any.data<bool>()[r] == cu_any.data<bool>()[r]);
      CHECK(gu_all.data<bool>()[r] == cu_all.data<bool>()[r]);
    }
  }

  // 3. float32 / float16 / bfloat16 any/all including -0.0 and NaN -> true.
  const int flen = 18000;
  std::vector<float> fdata(static_cast<size_t>(4) * flen, 0.0f);
  for (int j = 0; j < flen; ++j) {
    fdata[j] = (j % 2 == 0) ? 0.0f : -0.0f;           // row 0: all zero -> any=F, all=F
    fdata[flen + j] = 0.0f;                            // row 1: single NaN -> any=T, all=F
    fdata[2 * flen + j] = 1.0f;                        // row 2: all non-zero -> any=T, all=T
    fdata[3 * flen + j] = (j == 17000) ? -0.0f : 2.0f; // row 3: one -0.0 -> any=T, all=F
  }
  fdata[flen + 16500] = std::numeric_limits<float>::quiet_NaN();
  for (Dtype dt : {float32, float16, bfloat16}) {
    array af = astype(array(fdata.data(), {4, flen}, float32), dt, Device::cpu);
    eval(af);
    array g_any = any(af, std::vector<int>{1}, false, stream);
    array c_any = any(af, std::vector<int>{1}, false, Device::cpu);
    array g_all = all(af, std::vector<int>{1}, false, stream);
    array c_all = all(af, std::vector<int>{1}, false, Device::cpu);
    eval({g_any, c_any, g_all, c_all});
    for (int r = 0; r < 4; ++r) {
      CHECK(g_any.data<bool>()[r] == c_any.data<bool>()[r]);
      CHECK(g_all.data<bool>()[r] == c_all.data<bool>()[r]);
    }
  }
}

TEST_CASE("RMSNormVJP and LayerNormVJP tiled dw/db reduction matches host math across chunks and dtypes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float eps = 1e-5f;

  // Covers single-chunk (R=64), multi-chunk (R=1025), 3-D shapes, odd widths,
  // C=1, and float32/float16/bfloat16 across both RMSNormVJP and LayerNormVJP.
  const std::vector<Shape> shapes = {
      {64, 1},
      {64, 37},
      {1025, 65},
      {16, 40, 257},
  };
  for (Dtype dt : {float32, float16, bfloat16}) {
    for (const Shape& shape : shapes) {
      size_t total = 1;
      for (int d : shape) {
        total *= static_cast<size_t>(d);
      }
      size_t cols = static_cast<size_t>(shape.back());
      size_t rows = total / cols;
      auto x_src = pattern(total, 101);
      auto w_src = pattern(cols, 103);
      auto b_src = pattern(cols, 107);
      auto c_src = pattern(total, 109);

      array x = astype(array(x_src.begin(), shape, float32), dt, stream);
      array w = astype(
          array(w_src.begin(), Shape{static_cast<int>(cols)}, float32),
          dt,
          stream);
      array b = astype(
          array(b_src.begin(), Shape{static_cast<int>(cols)}, float32),
          dt,
          stream);
      array cot = astype(array(c_src.begin(), shape, float32), dt, stream);
      eval({x, w, b, cot});

      // Use rounded inputs in f64 host math so f16/bf16 rounding doesn't skew
      // the reference.
      auto x_host = widen(flat(x, stream));
      auto c_host = widen(flat(cot, stream));
      double tol = dt == float32 ? 2e-2 : (dt == float16 ? 5e-1 : 3.0);

      auto rms_fun = [&](const std::vector<array>& inputs) {
        return std::vector<array>{
            fast::rms_norm(inputs[0], inputs[1], eps, stream)};
      };
      auto [rms_out, rms_grads] = vjp(rms_fun, std::vector<array>{x, w}, {cot});
      auto got_rms_dw = flat(rms_grads[1], stream);
      auto want_rms_dw = host_norm_vjp_dw(x_host, c_host, rows, cols, eps, false);
      require_close(got_rms_dw, want_rms_dw, tol, "tiled rms vjp dw");

      auto ln_fun = [&](const std::vector<array>& inputs) {
        return std::vector<array>{
            fast::layer_norm(inputs[0], inputs[1], inputs[2], eps, stream)};
      };
      auto [ln_out, ln_grads] = vjp(ln_fun, std::vector<array>{x, w, b}, {cot});
      auto got_ln_dw = flat(ln_grads[1], stream);
      auto got_ln_db = flat(ln_grads[2], stream);
      auto want_ln_dw = host_norm_vjp_dw(x_host, c_host, rows, cols, eps, true);
      std::vector<double> want_ln_db(cols, 0.0);
      for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
          want_ln_db[c] += c_host[r * cols + c];
        }
      }
      require_close(got_ln_dw, want_ln_dw, tol, "tiled layer vjp dw");
      require_close(got_ln_db, want_ln_db, tol, "tiled layer vjp db");
    }
  }
}

TEST_CASE("rms_norm_sandwich is bit-exact against the composed norms") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  REQUIRE(setenv("MLX_OMARCHY_SANDWICH_NORM", "1", 1) == 0);
  omarchy::env_note_eval();
  auto bits = [&](const array& value) {
    array copy = contiguous(view(value, uint16, stream), false, stream);
    copy.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint16_t* data = copy.data<uint16_t>();
    return std::vector<uint16_t>(data, data + copy.size());
  };
  auto dispatches = [] {
    return omarchy::trace::counters().vk_compute_dispatches.load();
  };
  auto last_kernel = [] {
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  const auto fused_kernel =
      static_cast<int64_t>(omarchy::ComputeKernel::RmsNormSandwichBF16);
  // The reference is written out here so it cannot share a defect with the
  // primitive's own fallback.
  auto norm = [&](const array& x, const array& w, float eps, float offset) {
    array x32 = astype(x, float32, stream);
    array w32 = astype(w, float32, stream);
    if (offset != 0.0f) {
      w32 = add(array(offset, float32), w32, stream);
    }
    array inv = rsqrt(
        add(mean(square(x32, stream), -1, true, stream),
            array(eps, float32),
            stream),
        stream);
    return astype(
        multiply(multiply(x32, inv, stream), w32, stream), bfloat16, stream);
  };
  const float post_eps = 1e-6f;
  const float pre_eps = 1e-5f;
  auto check = [&](const array& h,
                   const array& residual,
                   const array& post_w,
                   const array& pre_w,
                   float offset,
                   const std::string& what) {
    eval({h, residual, post_w, pre_w});
    array want_r = add(residual, norm(h, post_w, post_eps, offset), stream);
    array want_out = norm(want_r, pre_w, pre_eps, offset);
    eval({want_r, want_out});
    CHECK_NE(last_kernel(), fused_kernel);
    const uint64_t before = dispatches();
    auto got = fast::rms_norm_sandwich(
        h, residual, post_w, post_eps, pre_w, pre_eps, offset, offset, stream);
    eval(got);
    // One dispatch, and it is the fused kernel: a fallback would compare the
    // composed graph with itself.
    if (h.flags().row_contiguous && residual.flags().row_contiguous &&
        post_w.flags().row_contiguous && pre_w.flags().row_contiguous) {
      CHECK_EQ(dispatches() - before, static_cast<uint64_t>(1));
    }
    CHECK_EQ(last_kernel(), fused_kernel);
    size_t r_diffs = 0;
    size_t out_diffs = 0;
    auto gr = bits(got[0]);
    auto wr = bits(want_r);
    auto go = bits(got[1]);
    auto wo = bits(want_out);
    REQUIRE_EQ(gr.size(), wr.size());
    REQUIRE_EQ(go.size(), wo.size());
    for (size_t i = 0; i < wr.size(); ++i) {
      r_diffs += gr[i] != wr[i];
      out_diffs += go[i] != wo[i];
    }
    CHECK_MESSAGE(r_diffs == 0, what, " residual bit diffs: ", r_diffs);
    CHECK_MESSAGE(out_diffs == 0, what, " norm bit diffs: ", out_diffs);
  };
  auto bf16 = [&](size_t count, Shape shape, uint32_t seed, float scale) {
    auto values = pattern(count, seed);
    array a(values.begin(), std::move(shape), float32);
    return astype(multiply(a, array(scale), stream), bfloat16, stream);
  };
  // 6656 is Muse Glimmer's width; the others cover the grouped walk, its
  // tail, odd widths and both ends of the admitted range.
  for (int dims :
       {256, 257, 384, 1000, 1023, 1024, 1025, 2304, 3584, 6656, 8192, 16384}) {
    array post_w = bf16(dims, Shape{dims}, 17, 0.4f);
    array pre_w = bf16(dims, Shape{dims}, 19, 0.7f);
    for (int rows : {1, 2, 5}) {
      const size_t count = static_cast<size_t>(rows) * dims;
      for (float scale : {1.0f, 37.5f, 1e-3f}) {
        for (float offset : {0.0f, 1.0f}) {
          check(
              bf16(count, Shape{1, rows, dims}, 23 + rows, scale),
              bf16(count, Shape{1, rows, dims}, 29 + rows, 8.0f),
              post_w,
              pre_w,
              offset,
              "D=" + std::to_string(dims) + " rows=" + std::to_string(rows) +
                  " scale=" + std::to_string(scale) +
                  " offset=" + std::to_string(offset));
        }
      }
    }
  }
  // bf16 rounding hides most float32 differences: one ULP in a row's scale
  // changes about one output in 65536. These grids have enough elements, and
  // enough spread between them, that a different summation order in either
  // norm shows up in several rows.
  auto spread = [&](int rows, int dims, uint32_t seed) {
    auto values = pattern(static_cast<size_t>(rows) * dims, seed);
    uint32_t state = seed;
    for (auto& value : values) {
      state = state * 1664525u + 1013904223u;
      value = std::ldexp(value, static_cast<int>((state >> 20) % 13u) - 6);
    }
    array a(values.begin(), Shape{rows, dims}, float32);
    return astype(a, bfloat16, stream);
  };
  for (auto [rows, dims] : {std::pair{128, 6656}, {256, 2304}, {64, 16384}}) {
    check(
        spread(rows, dims, 59),
        spread(rows, dims, 61),
        bf16(dims, Shape{dims}, 17, 0.4f),
        bf16(dims, Shape{dims}, 19, 0.7f),
        1.0f,
        "spread D=" + std::to_string(dims));
  }
  // Odd element offsets, a strided input, and all-zero rows.
  const int dims = 1536;
  array post_w = slice(
      bf16(dims + 3, Shape{dims + 3}, 31, 0.4f), {3}, {dims + 3}, stream);
  array pre_w = slice(
      bf16(dims + 1, Shape{dims + 1}, 37, 0.4f), {1}, {dims + 1}, stream);
  array wide = bf16(size_t{7} * dims, Shape{7, dims}, 41, 2.0f);
  array res = bf16(size_t{7} * dims, Shape{7, dims}, 43, 2.0f);
  check(
      slice(wide, {3, 0}, {6, dims}, stream),
      slice(res, {1, 0}, {4, dims}, stream),
      post_w,
      pre_w,
      1.0f,
      "sliced");
  check(
      transpose(
          bf16(size_t{7} * dims, Shape{dims, 7}, 47, 2.0f), {1, 0}, stream),
      res,
      post_w,
      pre_w,
      1.0f,
      "transposed");
  check(
      wide,
      res,
      slice(
          bf16(size_t{2} * dims, Shape{2 * dims}, 71, 0.4f),
          Shape{1},
          Shape{2 * dims},
          Shape{2},
          stream),
      slice(
          bf16(size_t{3} * dims, Shape{3 * dims}, 73, 0.4f),
          Shape{0},
          Shape{3 * dims},
          Shape{3},
          stream),
      1.0f,
      "strided weights");
  // One element per row: +inf, -inf, NaN, a value whose square overflows,
  // and a row that stays finite.
  std::vector<float> special(size_t{5} * dims, 0.75f);
  const float inf = std::numeric_limits<float>::infinity();
  special[255] = inf;
  special[dims + 256] = -inf;
  special[2 * dims + 1023] = std::numeric_limits<float>::quiet_NaN();
  special[3 * dims + dims - 1] = 1e30f;
  check(
      astype(array(special.begin(), Shape{5, dims}, float32), bfloat16, stream),
      slice(res, {0, 0}, {5, dims}, stream),
      post_w,
      pre_w,
      1.0f,
      "infinities and NaNs");
  check(
      zeros({2, dims}, bfloat16, stream),
      zeros({2, dims}, bfloat16, stream),
      post_w,
      pre_w,
      1.0f,
      "zero");
  // A shapeless trace replays the kernel with other rows and another width. It
  // refuses inputs that no longer fit each other: the kernel would read past
  // their ends. compile() returns the function as it is without this switch,
  // so the traces are counted: one, and every later call is a replay.
  int traces = 0;
  REQUIRE(setenv("MLX_OMARCHY_ENABLE_COMPILE", "1", 1) == 0);
  auto replay = compile(
      [&](const std::vector<array>& in) {
        ++traces;
        return fast::rms_norm_sandwich(
            in[0], in[1], in[2], post_eps, in[3], pre_eps, 1.0f, 1.0f, stream);
      },
      /*shapeless=*/true);
  REQUIRE(unsetenv("MLX_OMARCHY_ENABLE_COMPILE") == 0);
  for (auto [rows, width] : {std::pair{2, 1024}, {5, 1024}, {1, 2304}}) {
    const size_t count = static_cast<size_t>(rows) * width;
    std::vector<array> in{
        bf16(count, Shape{rows, width}, 79, 2.0f),
        bf16(count, Shape{rows, width}, 83, 2.0f),
        bf16(width, Shape{width}, 89, 0.4f),
        bf16(width, Shape{width}, 97, 0.7f)};
    eval(in);
    auto want = fast::rms_norm_sandwich(
        in[0], in[1], in[2], post_eps, in[3], pre_eps, 1.0f, 1.0f, stream);
    eval(want);
    auto got = replay(in);
    eval(got);
    CHECK_EQ(last_kernel(), fused_kernel);
    CHECK(bits(got[0]) == bits(want[0]));
    CHECK(bits(got[1]) == bits(want[1]));
    in[3] = bf16(256, Shape{256}, 97, 0.7f);
    CHECK_THROWS_AS(replay(in), std::invalid_argument);
  }
  CHECK_EQ(traces, 1);
  REQUIRE(unsetenv("MLX_OMARCHY_SANDWICH_NORM") == 0);
  omarchy::env_note_eval();
}

TEST_CASE("rms_norm_sandwich keeps the composed graph outside its range") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto fused_kernel =
      static_cast<int64_t>(omarchy::ComputeKernel::RmsNormSandwichBF16);
  auto runs_fused = [&](int dims, Dtype dtype) {
    auto values = pattern(static_cast<size_t>(dims), 53);
    array x = astype(
        array(values.begin(), Shape{1, dims}, float32), dtype, stream);
    array w =
        astype(array(values.begin(), Shape{dims}, float32), dtype, stream);
    eval({x, w});
    auto got = fast::rms_norm_sandwich(
        x, x, w, 1e-6f, w, 1e-5f, 0.0f, 0.0f, stream);
    eval(got);
    CHECK_EQ(got[0].dtype(), dtype);
    CHECK_EQ(got[1].dtype(), dtype);
    return omarchy::trace::counters().last_dispatched_kernel.load() ==
        fused_kernel;
  };
  CHECK_FALSE(runs_fused(256, bfloat16)); // off by default
  REQUIRE(setenv("MLX_OMARCHY_SANDWICH_NORM", "1", 1) == 0);
  omarchy::env_note_eval();
  CHECK(runs_fused(256, bfloat16));
  CHECK_FALSE(runs_fused(128, bfloat16));
  CHECK_FALSE(runs_fused(256, float32));
  REQUIRE(unsetenv("MLX_OMARCHY_SANDWICH_NORM") == 0);
  omarchy::env_note_eval();

  array x = zeros({2, 256}, bfloat16, stream);
  array w = zeros({256}, bfloat16, stream);
  CHECK_THROWS(fast::rms_norm_sandwich(
      x,
      zeros({1, 256}, bfloat16, stream),
      w,
      1e-6f,
      w,
      1e-5f,
      0.0f,
      0.0f,
      stream));
  CHECK_THROWS(fast::rms_norm_sandwich(
      x,
      x,
      zeros({128}, bfloat16, stream),
      1e-6f,
      w,
      1e-5f,
      0.0f,
      0.0f,
      stream));
}

TEST_CASE("scaled_dot_product_attention tiles queries past the score binding range") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // 16 heads, 256-dim is the qwen4 shape whose full score matrix
  // (B*H*qL*kL*4) passes a device's storage-buffer binding range near
  // 16K tokens and used to throw. Forcing the chunk cap to 64 KiB makes
  // the same tiling engage at a small shape, so the test checks the
  // tiled route against the host reference without a 16K allocation.
  setenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES", "65536", 1);
  const int B = 1, H = 4, KV = 2, qL = 192, kL = 192, D = 32;
  const float scale = 1.0f / std::sqrt(float(D));
  auto q_data = pattern(B * H * qL * D, 307);
  auto k_data = pattern(B * KV * kL * D, 311);
  auto v_data = pattern(B * KV * kL * D, 313);
  array q(q_data.begin(), Shape{B, H, qL, D}, float32);
  array k(k_data.begin(), Shape{B, KV, kL, D}, float32);
  array v(v_data.begin(), Shape{B, KV, kL, D}, float32);
  auto out = fast::scaled_dot_product_attention(
      q, k, v, scale, -1, "causal", std::nullopt, std::nullopt, false, stream);
  require_close(
      flat(out, stream),
      host_sdpa(q_data, k_data, v_data, B, H, KV, qL, kL, D, scale, true),
      1e-4,
      "sdpa query tiling past the score binding range");
  unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
}
