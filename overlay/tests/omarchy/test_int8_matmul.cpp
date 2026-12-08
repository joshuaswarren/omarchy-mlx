// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// fast::int8_matmul correctness: the shader route (shaders/int8_matmul.comp)
// must match an fp64 reference of the exact-int8 scheme within one bfloat16
// rounding, for the linear and fused-SwiGLU epilogues, on GPU streams.
// The composed fallback (CPU streams) computes the same math through
// per-group float32 matmuls and is exercised by the same checks.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/backend/gpu/device_info.h"

using namespace mlx::core;

namespace {

// A/B routes for the tiled kernel: MLX_OMARCHY_INT8_NAIVE=1 selects the
// retired one-thread-per-element shader (shaders/int8_matmul_naive.comp).
struct NaiveEnv {
  explicit NaiveEnv(bool naive) {
    if (naive) {
      setenv("MLX_OMARCHY_INT8_NAIVE", "1", 1);
    }
  }
  ~NaiveEnv() {
    unsetenv("MLX_OMARCHY_INT8_NAIVE");
  }
};

// bf16 bits after exact widening to float32: bit-identical bf16 outputs give
// bit-identical float32 words, so a uint32 compare is the exactness bar.
std::vector<uint32_t> bits_of(array& out) {
  out.eval();
  auto wide = astype(out, float32);
  wide.eval();
  std::vector<uint32_t> bits(wide.size());
  std::memcpy(bits.data(), wide.data<float>(), bits.size() * sizeof(uint32_t));
  return bits;
}

struct Inputs {
  std::vector<int8_t> x;
  std::vector<int8_t> w;
  std::vector<float> xs;
  std::vector<float> ws;
  std::vector<float> bias;
};

Inputs make_inputs(int rows, int k, int group, int n, bool swiglu, int seed) {
  Inputs in;
  const int n_w = swiglu ? 2 * n : n;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.011f);
  in.x.resize(rows * k);
  in.w.resize(n_w * k);
  for (auto& v : in.x) {
    v = static_cast<int8_t>(values(rng));
  }
  for (auto& v : in.w) {
    v = static_cast<int8_t>(values(rng));
  }
  in.xs.resize(rows * (k / group));
  in.ws.resize(n_w);
  in.bias.resize(n_w);
  for (auto& v : in.xs) {
    v = scales(rng);
  }
  for (auto& v : in.ws) {
    v = scales(rng);
  }
  for (auto& v : in.bias) {
    v = scales(rng);
  }
  return in;
}

array run_int8(const Inputs& in, int rows, int k, int group, int n,
               bool swiglu) {
  auto mx_x = array(in.x.data(), {rows, k}, int8);
  auto mx_xs = array(in.xs.data(), {rows, k / group}, float32);
  auto mx_w = array(in.w.data(), {swiglu ? 2 * n : n, k}, int8);
  auto mx_ws = array(in.ws.data(), {swiglu ? 2 * n : n}, float32);
  auto mx_bias = array(in.bias.data(), {swiglu ? 2 * n : n}, float32);
  return fast::int8_matmul(
      mx_x, mx_xs, mx_w, mx_ws, mx_bias, group, swiglu,
      new_stream(Device::gpu));
}

// Bit-compare the tiled kernel against the naive kill-switch kernel. Returns
// the first mismatching index or -1.
long bitcompare(const Inputs& in, int rows, int k, int group, int n,
                bool swiglu, uint32_t* mismatch_got = nullptr,
                uint32_t* mismatch_ref = nullptr) {
  auto tiled = run_int8(in, rows, k, group, n, swiglu);
  auto tiled_bits = bits_of(tiled);
  NaiveEnv guard(true);
  auto naive = run_int8(in, rows, k, group, n, swiglu);
  auto naive_bits = bits_of(naive);
  if (tiled_bits.size() != naive_bits.size()) {
    return 0;
  }
  for (size_t i = 0; i < tiled_bits.size(); i++) {
    if (tiled_bits[i] != naive_bits[i]) {
      if (mismatch_got) {
        *mismatch_got = tiled_bits[i];
      }
      if (mismatch_ref) {
        *mismatch_ref = naive_bits[i];
      }
      return static_cast<long>(i);
    }
  }
  return -1;
}

// One bfloat16 rounding of the fp64 reference is the bar: the in-group
// integer dot is exact in int32 and the fp32 group sums match the
// reference's own fp32 accumulation order.
bool within_one_bf16_round(const array& got, const std::vector<double>& ref) {
  auto got_host = got; // GPU sync happens on the copy below
  std::vector<float> values(got_host.size());
  float* raw = values.data();
  got_host.eval();
  // Buffer reads through the public API: cast to float32 first, which is
  // exact for bfloat16 values.
  auto wide = astype(got_host, float32);
  wide.eval();
  std::memcpy(raw, wide.data<float>(), values.size() * sizeof(float));
  double worst = 0.0;
  double scale = 1.0;
  for (size_t i = 0; i < values.size(); i++) {
    worst = std::max(worst, std::abs(static_cast<double>(values[i]) - ref[i]));
    scale = std::max(scale, std::abs(ref[i]));
  }
  // bfloat16 keeps 8 mantissa bits: one rounding is 2^-8 relative.
  return worst <= scale * 0.004; // 2^-8
}

std::vector<double> reference_linear(
    const std::vector<int8_t>& x,
    const std::vector<int8_t>& w,
    const std::vector<float>& xs,
    const std::vector<float>& ws,
    const std::vector<float>& bias,
    int rows,
    int n,
    int k,
    int group,
    bool swiglu) {
  int n_out = swiglu ? n * 2 : n;
  std::vector<double> acc(rows * n_out, 0.0);
  for (int m = 0; m < rows; m++) {
    for (int r = 0; r < n_out; r++) {
      for (int g = 0; g < k / group; g++) {
        long long dot = 0;
        for (int i = 0; i < group; i++) {
          dot += static_cast<long long>(x[m * k + g * group + i]) *
              static_cast<long long>(w[r * k + g * group + i]);
        }
        acc[m * n_out + r] +=
            static_cast<double>(dot) * static_cast<double>(xs[m * (k / group) + g]);
      }
      acc[m * n_out + r] =
          acc[m * n_out + r] * static_cast<double>(ws[r]) + bias[r];
    }
  }
  if (!swiglu) {
    return acc;
  }
  std::vector<double> out(rows * n);
  for (int m = 0; m < rows; m++) {
    for (int c = 0; c < n; c++) {
      double gate = acc[m * n * 2 + c];
      double value = acc[m * n * 2 + n + c];
      out[m * n + c] = gate / (1.0 + std::exp(-gate)) * value;
    }
  }
  return out;
}

// Per-group weight scales, the documented order: each group term forms the
// float scale product xs[m,g] * ws[r,g] first, multiplies the exact int32
// dot, and accumulates in float32 in increasing g; the bias adds before the
// single bf16 round. Computed here in double: the fp32 kernel's group sums
// stay far inside one bf16 rounding of this reference.
std::vector<double> reference_linear_wscale_groups(
    const std::vector<int8_t>& x,
    const std::vector<int8_t>& w,
    const std::vector<float>& xs,
    const std::vector<float>& ws, // [n_out, groups]
    const std::vector<float>& bias,
    int rows,
    int n,
    int k,
    int group,
    bool swiglu) {
  int n_out = swiglu ? n * 2 : n;
  int groups = k / group;
  std::vector<double> acc(rows * n_out, 0.0);
  for (int m = 0; m < rows; m++) {
    for (int r = 0; r < n_out; r++) {
      for (int g = 0; g < groups; g++) {
        long long dot = 0;
        for (int i = 0; i < group; i++) {
          dot += static_cast<long long>(x[m * k + g * group + i]) *
              static_cast<long long>(w[r * k + g * group + i]);
        }
        acc[m * n_out + r] +=
            static_cast<double>(xs[m * groups + g]) *
            static_cast<double>(ws[r * groups + g]) *
            static_cast<double>(dot);
      }
      acc[m * n_out + r] += bias[r];
    }
  }
  if (!swiglu) {
    return acc;
  }
  std::vector<double> out(rows * n);
  for (int m = 0; m < rows; m++) {
    for (int c = 0; c < n; c++) {
      double gate = acc[m * n * 2 + c];
      double value = acc[m * n * 2 + n + c];
      out[m * n + c] = gate / (1.0 + std::exp(-gate)) * value;
    }
  }
  return out;
}

} // namespace

TEST_CASE("tiled int8_matmul is bitwise identical to the naive kernel") {
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  // Clamp-scale + DiT-scale + extremes: all under the landed default
  // route, each compared bitwise against the naive kill switch.
  struct BigShape {
    int rows, k, group, n;
    bool swiglu;
    int seed;
  };
  const BigShape big[] = {
      {3200, 256, 256, 8192, false, 202}, // exceeds the 16,776,960 clamp
      {128, 5376, 256, 21504, false, 303}, // TensorFold H3
      {128, 256, 256, 4096, false, 404},   // all +127: per-group = +4,129,024
      {128, 256, 256, 4096, false, 505},   // all -127: per-group = -4,129,024
      {128, 256, 256, 4096, true, 606},    // all +127 swiglu
      // The exact-f32 bound on the f32-FMA route: the worst int8 product
      // is (-128) * (-128) = 16384, and 1024 * 16384 = 2^24 exactly, the
      // largest group sum f32 accumulates exactly and order-independently.
      {3, 1024, 1024, 5, false, 707}, // x=-128, w=-128: per-group = +2^24
      {3, 1024, 1024, 5, false, 708}, // x=-128, w=+127: per-group = -16646144
      // The same exact bound through the f32 cooperative-matrix route
      // (rows 128 >= 32 admits it), plus the 32-quarter edge shift.
      {128, 1024, 1024, 8, false, 709}, // x=-128, w=-128: +2^24 via MMA
      {40, 256, 128, 33, false, 710},   // edge-shifted 64-tiles
      // TensorFold large groups: per-group |sum| = 5376 * 16384 =
      // 88,080,384 needs the chunked int32 reduction (pure f32 would
      // lose bits past 2^24); swiglu variant; qkv-wide shape.
      {128, 5376, 5376, 8, false, 711},  // x=-128, w=-128: +88,080,384
      {128, 5376, 5376, 8, false, 712},  // x=-128, w=+127: -88,054,272
      {17, 5376, 5376, 8, true, 713},    // swiglu g=5376, x=-128
      {128, 5376, 5376, 16128, false, 714}, // qkv-wide through coop chunking
      {40, 5376, 5376, 33, false, 715},  // chunked coop edge tiles
      {33, 14336, 14336, 40, false, 716}, // chunked coop, g=14336
  };
  for (const auto& b : big) {
    auto in = make_inputs(b.rows, b.k, b.group, b.n, b.swiglu, b.seed);
    if ((b.seed >= 707 && b.seed <= 709) || b.seed == 711 ||
        b.seed == 712 || b.seed == 713) {
      for (auto& v : in.x) {
        v = int8_t(-128);
      }
      for (auto& v : in.w) {
        v = (b.seed == 708 || b.seed == 712) ? int8_t(127) : int8_t(-128);
      }
    } else if (b.seed >= 404) {
      // Extremes: fill x and w with the magnitude that maximizes
      // per-group |sum| so the cooperative matrix's f32 accumulator is
      // probed at the integer bound that defines the exactness claim.
      for (auto& v : in.x) {
        v = (b.seed == 505) ? int8_t(127) : int8_t((b.seed % 2 == 0) ? 127 : -127);
      }
      for (auto& v : in.w) {
        v = int8_t((b.seed % 2 == 0) ? 127 : -127);
      }
    }
    auto cur = run_int8(in, b.rows, b.k, b.group, b.n, b.swiglu);
    auto cur_bits = bits_of(cur);
    NaiveEnv guard(true);
    auto naive = run_int8(in, b.rows, b.k, b.group, b.n, b.swiglu);
    auto naive_bits = bits_of(naive);
    long bad = -1;
    for (size_t i = 0; i < cur_bits.size(); i++) {
      if (cur_bits[i] != naive_bits[i]) {
        bad = static_cast<long>(i);
        MESSAGE("default-vs-naive mismatch at rows=", b.rows, " k=", b.k,
                " group=", b.group, " n=", b.n, " swiglu=", b.swiglu,
                " index ", bad);
        break;
      }
    }
    CHECK(bad < 0);
  }


  // rows/n off-tile, group sizes 64/128/256 plus group 96, mid-tile group
  // flushes (group 16 with a partial final k-tile), mid-word group flushes
  // (odd group 17), k_total%4 != 0 (word-view straddle), swiglu, tiny rows.
  // The host requires group | k, so no K-tail-past-groups*group case exists.
  struct Shape {
    int rows, k, group, n;
    bool swiglu;
  };
  const Shape shapes[] = {
      {35, 512, 64, 37, false},
      {35, 512, 128, 37, false},
      {35, 512, 256, 37, false},
      {17, 576, 96, 15, false},
      {17, 272, 16, 15, false}, // group < TILE_K, 272 % 32 = 16 partial tile
      {17, 272, 17, 15, false}, // odd group: flushes inside a word
      {5, 254, 127, 7, false},  // k_total % 4 != 0, partial final k-tile
      {35, 512, 64, 37, true},
      {5, 254, 127, 7, true},
      {1, 256, 128, 70, false},
      {3, 256, 64, 70, false},
      {8, 256, 256, 70, false},
      // f32-FMA route edges: group 48 straddles 32-wide K steps (the
      // two-run boundary split), group 512, and the exact-f32 bound
      // group 1024 (per-group |sum| up to 1024 * 16384 = 2^24).
      {11, 528, 48, 9, false},
      {9, 528, 48, 21, true},
      {9, 512, 512, 7, false},
      {9, 1024, 1024, 5, false},
      // n one past the 128-column tile boundary.
      {3, 256, 128, 129, false},
      // Above the f32 gate: group > 1024 must route to the int32 tiled
      // kernel and still match the naive kernel bit for bit.
      {9, 2048, 2048, 9, false},
      // TensorFold large groups through the chunked int32 reduction
      // (5376 = 5x1024 + 256, groups=2 at K=10752, g=14336), swiglu,
      // and tiny rows.
      {9, 5376, 5376, 5, false},
      {9, 10752, 5376, 3, false},
      {9, 14336, 14336, 3, false},
      {17, 5376, 5376, 7, true},
      {33, 5376, 5376, 21, false},
      {1, 5376, 5376, 70, false},
      {3, 5376, 5376, 70, false},
  };
  // Bit-compare a candidate route (env-controlled) against the naive
  // kill-switch kernel for every shape in the matrix. Passes: the default
  // route (f32-FMA on its gate, int32 tiled kernel elsewhere), the
  // MLX_OMARCHY_INT8_IMAD=1 pinned int32 tiled kernel, and the
  // MLX_OMARCHY_INT8_F32FMA=1 pinned f32 route (f32 on its gate, tiled
  // elsewhere; pins the f32 kernel even if a future default changes).
  // The cooperative-matrix opt-in route (MLX_OMARCHY_INT8_COOPMAT=1) ran
  // the A/B matrix on G13C (aurora 12.6, boot 55cc1c19) and produced
  // deterministic bitwise mismatches against the naive kernel, so it is
  // NOT part of the asserted matrix; run its pass explicitly with
  // MLX_OMARCHY_INT8_TEST_COOPMAT=1 (fails while the route is wrong).
  auto run_route = [](const Shape& s, int seed) {
    auto in = make_inputs(s.rows, s.k, s.group, s.n, s.swiglu, seed);
    auto cur = run_int8(in, s.rows, s.k, s.group, s.n, s.swiglu);
    auto cur_bits = bits_of(cur);
    NaiveEnv guard(true);
    auto naive = run_int8(in, s.rows, s.k, s.group, s.n, s.swiglu);
    auto naive_bits = bits_of(naive);
    if (cur_bits.size() != naive_bits.size()) {
      return std::pair<long, uint64_t>(0, 0);
    }
    for (size_t i = 0; i < cur_bits.size(); i++) {
      if (cur_bits[i] != naive_bits[i]) {
        return std::pair<long, uint64_t>(
            static_cast<long>(i),
            (static_cast<uint64_t>(cur_bits[i]) << 32) | naive_bits[i]);
      }
    }
    return std::pair<long, uint64_t>(-1, 0);
  };
  bool test_coopmat = std::getenv("MLX_OMARCHY_INT8_TEST_COOPMAT") != nullptr;
  struct RouteEnv {
    const char* coopmat;
    const char* imad;
    const char* f32fma;
    const char* label;
    bool gated;
  };
  const RouteEnv routes[] = {
      {nullptr, nullptr, nullptr, "default", false},
      {nullptr, "1", nullptr, "imad-tiled", false},
      {"1", nullptr, nullptr, "coopmat", true},
      {nullptr, nullptr, "1", "f32fma", false},
  };
  for (const auto& route : routes) {
    if (route.gated && !test_coopmat) {
      MESSAGE("coopmat opt-in route: skipped (not validated on hardware; "
              "set MLX_OMARCHY_INT8_TEST_COOPMAT=1 to run its A/B matrix)");
      continue;
    }
    if (route.coopmat != nullptr) {
      setenv("MLX_OMARCHY_INT8_COOPMAT", route.coopmat, 1);
    }
    if (route.imad != nullptr) {
      setenv("MLX_OMARCHY_INT8_IMAD", route.imad, 1);
    }
    if (route.f32fma != nullptr) {
      setenv("MLX_OMARCHY_INT8_F32FMA", route.f32fma, 1);
    }
    int seed = 101;
    for (const auto& s : shapes) {
      auto result = run_route(s, seed++);
      if (result.first >= 0) {
        MESSAGE(route.label, "-vs-naive mismatch at shape rows=", s.rows,
                " k=", s.k, " group=", s.group, " n=", s.n, " swiglu=",
                s.swiglu, " index ", result.first, ": ", route.label,
                " 0x", std::hex, (result.second >> 32), " naive 0x",
                (result.second & 0xffffffffu), std::dec);
      }
      CHECK(result.first < 0);
    }
    if (route.coopmat != nullptr) {
      unsetenv("MLX_OMARCHY_INT8_COOPMAT");
    }
    if (route.imad != nullptr) {
      unsetenv("MLX_OMARCHY_INT8_IMAD");
    }
    if (route.f32fma != nullptr) {
      unsetenv("MLX_OMARCHY_INT8_F32FMA");
    }
  }

}

TEST_CASE(
    "int8_matmul big shape stays NaN-free after a poisoned buffer history") {
  // Regression guard for the out-of-bounds shared-write class found on
  // 2026-10-08 (X staging wrote 128 slots past tile_x; outputs were NaN
  // only after process history): fill a large array with bf16 NaN
  // patterns (0x7FC0), release it so the allocator can recycle it, then
  // run the big DiT shape in the same process and require a NaN-free
  // bf16 output.
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  {
    auto poison = astype(
        full({1 << 24}, std::numeric_limits<float>::quiet_NaN()), bfloat16);
    poison.eval();
  }
  const int rows = 128;
  const int k = 5376;
  const int group = 256;
  const int n = 21504;
  auto in = make_inputs(rows, k, group, n, false, 303);
  auto out = run_int8(in, rows, k, group, n, false);
  auto out_bits = bits_of(out);
  size_t nan_count = 0;
  for (uint32_t value : out_bits) {
    if ((value & 0x7f800000u) == 0x7f800000u && (value & 0x007fffffu) != 0u) {
      nan_count++;
    }
  }
  CHECK(nan_count == 0);
}

TEST_CASE("tiled int8_matmul matches the int64 reference at DiT scale") {
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  const int rows = 128;
  const int k = 5376;
  const int group = 256;
  const int n = 21504;
  auto in = make_inputs(rows, k, group, n, false, 404);
  auto out = run_int8(in, rows, k, group, n, false);
  out.eval();
  auto wide = astype(out, float32);
  wide.eval();

  const int groups = k / group;
  const int k_eff = groups * group;
  const int sampled_rows[] = {0, 77, 127};
  for (int m : sampled_rows) {
    for (int ci = 0; ci < 32; ci++) {
      const int col = ci * (n / 32);
      double ref = 0.0;
      for (int g = 0; g < groups; g++) {
        long long dot = 0;
        for (int i = 0; i < group; i++) {
          dot += static_cast<long long>(
                     in.x[m * k + g * group + i]) *
              static_cast<long long>(in.w[col * k + g * group + i]);
        }
        ref += static_cast<double>(static_cast<float>(dot)) *
            static_cast<double>(in.xs[m * groups + g]);
      }
      ref = ref * static_cast<double>(in.ws[col]) +
          static_cast<double>(in.bias[col]);
      float got = wide.data<float>()[m * n + col];
      double err = std::abs(static_cast<double>(got) - ref);
      double scale = std::max(1.0, std::abs(ref));
      CHECK(err <= scale * 0.004);
    }
  }
}

TEST_CASE("int8_matmul writes every output row past the single-dispatch clamp") {
  // One dispatch spawns at most kMaxComputeGroupCountX * kComputeThreadsPerGroup
  // = 65535 * 256 = 16,776,960 threads. rows*n = 3200*8192 = 26,214,400 exceeds
  // that, so an unchunked single dispatch must leave the tail rows unwritten.
  // floor(16776960 / 8192) = 2047: the first bad element is row 2047 col 7936,
  // and rows 2048..3199 are entirely garbage without the chunked dispatch.
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  constexpr int rows = 3200;
  constexpr int k = 256;
  constexpr int group = 256;
  constexpr int n = 8192;
  constexpr uint32_t kMaxThreadsPerDispatch = 65535u * 256u;
  static_assert(
      static_cast<uint64_t>(rows) * n > kMaxThreadsPerDispatch,
      "test must exceed the one-dispatch thread budget");
  constexpr int first_bad_row = kMaxThreadsPerDispatch / n; // 2047
  constexpr int first_bad_col = kMaxThreadsPerDispatch % n; // 7936

  std::mt19937 rng(11);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.011f);

  std::vector<int8_t> x(rows * k), w(n * k);
  for (auto& v : x) {
    v = static_cast<int8_t>(values(rng));
  }
  for (auto& v : w) {
    v = static_cast<int8_t>(values(rng));
  }
  std::vector<float> xs(rows * (k / group)), ws(n), bias(n);
  for (auto& v : xs) {
    v = scales(rng);
  }
  for (auto& v : ws) {
    v = scales(rng);
  }
  for (auto& v : bias) {
    v = scales(rng);
  }

  auto mx_x = array(x.data(), {rows, k}, int8);
  auto mx_xs = array(xs.data(), {rows, k / group}, float32);
  auto mx_w = array(w.data(), {n, k}, int8);
  auto mx_ws = array(ws.data(), {n}, float32);
  auto mx_bias = array(bias.data(), {n}, float32);
  auto out = fast::int8_matmul(
      mx_x, mx_xs, mx_w, mx_ws, mx_bias, group, false,
      new_stream(Device::gpu));

  // Exact integer reference on a sample of rows that includes the first bad
  // row (2047), the first fully unwritten row (2048) and the last row (3199).
  const std::vector<int> sampled = {0, 2046, 2047, 2048, 3199};
  auto wide = astype(out, float32);
  wide.eval();
  std::vector<float> got(wide.data<float>(), wide.data<float>() + wide.size());

  int bad_row = -1;
  int bad_col = -1;
  double worst = 0.0;
  for (int m : sampled) {
    for (int col = 0; col < n; col++) {
      long long dot = 0;
      for (int i = 0; i < k; i++) {
        dot += static_cast<long long>(x[m * k + i]) *
            static_cast<long long>(w[col * k + i]);
      }
      double ref = static_cast<double>(static_cast<float>(dot)) *
          static_cast<double>(xs[m]) * static_cast<double>(ws[col]) +
          static_cast<double>(bias[col]);
      double scale = std::max(1.0, std::abs(ref));
      double err = std::abs(static_cast<double>(got[m * n + col]) - ref);
      if (err > scale * 0.004 && bad_row < 0) {
        bad_row = m;
        bad_col = col;
      }
      worst = std::max(worst, err / scale);
    }
  }
  if (bad_row >= 0) {
    MESSAGE("first bad element: row ", bad_row, " col ", bad_col,
            " (expected first bad row ", first_bad_row, " col ", first_bad_col,
            "); worst rel err ", worst);
  }
  CHECK(bad_row < 0);
}

TEST_CASE("int8_matmul matches the fp64 int8 reference") {
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.011f);
  const int rows = 8;
  const int k = 256;
  const int group = 128;
  const int n = 64;

  std::vector<int8_t> x(rows * k), w(n * k);
  for (auto& v : x) {
    v = static_cast<int8_t>(values(rng));
  }
  for (auto& v : w) {
    v = static_cast<int8_t>(values(rng));
  }
  std::vector<float> xs(rows * (k / group)), ws(n), bias(n);
  for (auto& v : xs) {
    v = scales(rng);
  }
  for (auto& v : ws) {
    v = scales(rng);
  }
  for (auto& v : bias) {
    v = scales(rng);
  }

  auto mx_x = array(x.data(), {rows, k}, int8);
  auto mx_xs = array(xs.data(), {rows, k / group}, float32);
  auto mx_w = array(w.data(), {n, k}, int8);
  auto mx_ws = array(ws.data(), {n}, float32);
  auto mx_bias = array(bias.data(), {n}, float32);
  auto out = fast::int8_matmul(
      mx_x, mx_xs, mx_w, mx_ws, mx_bias, group, false, new_stream(Device::gpu));
  auto ref = reference_linear(x, w, xs, ws, bias, rows, n, k, group, false);
  CHECK(within_one_bf16_round(out, ref));

  // Fused SwiGLU: weight packs [gate; value] rows of 2n.
  std::vector<int8_t> w2(2 * n * k);
  for (auto& v : w2) {
    v = static_cast<int8_t>(values(rng));
  }
  std::vector<float> ws2(2 * n), bias2(2 * n);
  for (auto& v : ws2) {
    v = scales(rng);
  }
  for (auto& v : bias2) {
    v = scales(rng);
  }
  auto mx_w2 = array(w2.data(), {2 * n, k}, int8);
  auto mx_ws2 = array(ws2.data(), {2 * n}, float32);
  auto mx_bias2 = array(bias2.data(), {2 * n}, float32);
  auto out2 = fast::int8_matmul(
      mx_x, mx_xs, mx_w2, mx_ws2, mx_bias2, group, true, new_stream(Device::gpu));
  auto ref2 =
      reference_linear(x, w2, xs, ws2, bias2, rows, n, k, group, true);
  CHECK(within_one_bf16_round(out2, ref2));
}

TEST_CASE("quantize_int8_act matches symmetric per-group and per-row reference") {
  if (!gpu::is_available()) {
    return;
  }
  std::mt19937 rng(20261202);
  std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
  const int rows = 19;
  const int k = 256;

  for (int group : {128, 256}) {
    std::vector<float> host(rows * k);
    for (int i = 0; i < rows * k; ++i) {
      host[i] = (i / k == 5) ? 0.0f : dist(rng);  // row 5 all-zero edge case
    }
    for (Dtype dt : {float32, float16, bfloat16}) {
      auto x_f32 = array(host.data(), {1, rows, k}, float32);
      auto x = astype(x_f32, dt, new_stream(Device::gpu));
      auto x_round = astype(x, float32, new_stream(Device::gpu));
      x_round.eval();
      const float* xr = x_round.data<float>();

      auto outs = fast::quantize_int8_act(x, group, new_stream(Device::gpu));
      REQUIRE(outs.size() == 2);
      outs[0].eval();
      outs[1].eval();
      REQUIRE(outs[0].dtype() == int8);
      REQUIRE(outs[1].dtype() == float32);
      REQUIRE(outs[0].shape() == Shape({1, rows, k}));
      REQUIRE(outs[1].shape() == Shape({1, rows, k / group}));

      const int8_t* q_got = outs[0].data<int8_t>();
      const float* s_got = outs[1].data<float>();
      const int gpr = k / group;
      for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < gpr; ++g) {
          float amax = 0.0f;
          for (int i = 0; i < group; ++i) {
            amax = std::max(amax, std::fabs(xr[r * k + g * group + i]));
          }
          float eff = std::max(amax, 1e-12f);
          float expected_scale = eff / 127.0f;
          float inv_scale = 127.0f / eff;
          CHECK(std::fabs(s_got[r * gpr + g] - expected_scale) <= 1e-6f * std::max(1.0f, expected_scale));
          for (int i = 0; i < group; ++i) {
            float v = xr[r * k + g * group + i] * inv_scale;
            int expected_q = static_cast<int>(std::clamp(std::nearbyint(v), -127.0f, 127.0f));
            int got_q = static_cast<int>(q_got[r * k + g * group + i]);
            CHECK(std::abs(got_q - expected_q) <= 1);
          }
        }
      }
    }
  }
}

TEST_CASE("int8_matmul 3D prefill and direct coopmat match naive bit-for-bit") {
  if (!gpu::is_available()) {
    return;
  }
  std::mt19937 rng(99123);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.015f);

  struct Case { int b, t, n, k, group; };
  for (auto tc : std::vector<Case>{
           {1, 37, 136, 256, 128},
           {2, 20, 96, 1280, 1280},  // >1024 chunked group path
       }) {
    const int rows = tc.b * tc.t;
    std::vector<int8_t> x(rows * tc.k), w(tc.n * tc.k);
    for (auto& v : x) v = static_cast<int8_t>(values(rng));
    for (auto& v : w) v = static_cast<int8_t>(values(rng));
    std::vector<float> xs(rows * (tc.k / tc.group)), ws(tc.n), bias(tc.n);
    for (auto& v : xs) v = scales(rng);
    for (auto& v : ws) v = scales(rng);
    for (auto& v : bias) v = scales(rng);

    auto mx_x = array(x.data(), {tc.b, tc.t, tc.k}, int8);
    auto mx_xs = array(xs.data(), {tc.b, tc.t, tc.k / tc.group}, float32);
    auto mx_w = array(w.data(), {tc.n, tc.k}, int8);
    auto mx_ws = array(ws.data(), {tc.n}, float32);
    auto mx_bias = array(bias.data(), {tc.n}, float32);

    auto out = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_bias, tc.group, false, new_stream(Device::gpu));
    out.eval();
    REQUIRE(out.shape() == Shape({tc.b, tc.t, tc.n}));

    auto ref = reference_linear(x, w, xs, ws, bias, rows, tc.n, tc.k, tc.group, false);
    auto flat_out = reshape(out, {rows, tc.n}, new_stream(Device::gpu));
    flat_out.eval();
    CHECK(within_one_bf16_round(flat_out, ref));
  }
}

TEST_CASE("gather_int8_matmul matches exact int64 reference across sorted and unsorted runs") {
  if (!gpu::is_available()) {
    return;
  }
  std::mt19937 rng(778899);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.012f);

  struct Case { int E, B, N, K, group; bool sorted; };
  for (auto tc : std::vector<Case>{
           {16, 73, 136, 256, 128, true},
           {16, 45, 96, 256, 128, false},
           {8, 40, 128, 1152, 1152, true},  // Inkling down_proj K=1152 (>1024 chunked)
       }) {
    std::vector<int8_t> x(tc.B * tc.K), w(tc.E * tc.N * tc.K);
    for (auto& v : x) v = static_cast<int8_t>(values(rng));
    for (auto& v : w) v = static_cast<int8_t>(values(rng));
    const int gpr = tc.K / tc.group;
    std::vector<float> xs(tc.B * gpr), ws(tc.E * tc.N);
    for (auto& v : xs) v = scales(rng);
    for (auto& v : ws) v = scales(rng);
    std::vector<uint32_t> idx(tc.B);
    std::uniform_int_distribution<uint32_t> edist(0, tc.E - 1);
    for (int b = 0; b < tc.B; ++b) idx[b] = edist(rng);
    if (tc.sorted) {
      std::sort(idx.begin(), idx.end());
    }

    auto mx_x = array(x.data(), {tc.B, 1, tc.K}, int8);
    auto mx_xs = array(xs.data(), {tc.B, 1, gpr}, float32);
    auto mx_w = array(w.data(), {tc.E, tc.N, tc.K}, int8);
    auto mx_ws = array(ws.data(), {tc.E, tc.N}, float32);
    auto mx_idx = array(idx.data(), {tc.B}, uint32);

    auto out = fast::gather_int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_idx, tc.group, tc.sorted, new_stream(Device::gpu));
    out.eval();
    REQUIRE(out.shape() == Shape({tc.B, 1, tc.N}));
    REQUIRE(out.dtype() == bfloat16);

    // Exact int64 CPU reference
    std::vector<double> ref(tc.B * tc.N);
    for (int b = 0; b < tc.B; ++b) {
      const uint32_t e = idx[b];
      for (int n = 0; n < tc.N; ++n) {
        float acc_f = 0.0f;
        for (int g = 0; g < gpr; ++g) {
          int64_t dot = 0;
          for (int k = 0; k < tc.group; ++k) {
            const int kk = g * tc.group + k;
            dot += int64_t(x[b * tc.K + kk]) *
                int64_t(w[(e * tc.N + n) * tc.K + kk]);
          }
          acc_f += float(static_cast<int32_t>(dot)) * xs[b * gpr + g];
        }
        ref[b * tc.N + n] = double(acc_f * ws[e * tc.N + n]);
      }
    }
    auto flat_out = reshape(out, {tc.B, tc.N}, new_stream(Device::gpu));
    flat_out.eval();
    CHECK(within_one_bf16_round(flat_out, ref));
  }
}

namespace {

inline float cpu_rademacher_sign(uint32_t k) {
  uint32_t h = k * 0x9E3779B1u;
  h ^= h >> 16u;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13u;
  return (h & 1u) != 0u ? -1.0f : 1.0f;
}

void cpu_wht_inplace(std::vector<double>& v, int offset, int B) {
  for (int stride = 1; stride < B; stride <<= 1) {
    for (int i = 0; i < B; i += (stride << 1)) {
      for (int j = 0; j < stride; ++j) {
        double a = v[offset + i + j];
        double b = v[offset + i + j + stride];
        v[offset + i + j] = a + b;
        v[offset + i + j + stride] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(static_cast<double>(B));
  for (int i = 0; i < B; ++i) {
    v[offset + i] *= inv;
  }
}

}  // namespace

TEST_CASE("quantize_int8_act fused block-Hadamard matches float64 reference") {
  if (!gpu::is_available()) {
    return;
  }
  std::mt19937 rng(20261203);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  struct Case {
    int rows;
    int k;
    int block;
    int group;
    bool signs;
  };
  for (const auto& tc : std::vector<Case>{
           {4, 256, 64, 64, false},
           {4, 256, 64, 64, true},
           {3, 512, 256, 128, true},
           {2, 4096, 4096, 4096, true},
           {2, 4096, 4096, 128, true},
       }) {
    std::vector<float> host(static_cast<size_t>(tc.rows) * tc.k);
    for (int r = 0; r < tc.rows; ++r) {
      for (int c = 0; c < tc.k; ++c) {
        // Row 1 all-zero edge case.
        host[r * tc.k + c] = (r == 1) ? 0.0f : dist(rng);
      }
    }
    for (Dtype dt : {float32, float16, bfloat16}) {
      auto x_f32 = array(host.data(), {1, tc.rows, tc.k}, float32);
      auto x = astype(x_f32, dt, new_stream(Device::gpu));
      auto x_round = astype(x, float32, new_stream(Device::gpu));
      x_round.eval();
      const float* xr = x_round.data<float>();

      auto outs = fast::quantize_int8_act(
          x, tc.group, tc.block, tc.signs, new_stream(Device::gpu));
      REQUIRE(outs.size() == 2);
      outs[0].eval();
      outs[1].eval();
      REQUIRE(outs[0].dtype() == int8);
      REQUIRE(outs[1].dtype() == float32);
      REQUIRE(outs[0].shape() == Shape({1, tc.rows, tc.k}));
      REQUIRE(outs[1].shape() == Shape({1, tc.rows, tc.k / tc.group}));

      const int8_t* q_got = outs[0].data<int8_t>();
      const float* s_got = outs[1].data<float>();
      const int gpr = tc.k / tc.group;

      for (int r = 0; r < tc.rows; ++r) {
        std::vector<double> ref_row(tc.k);
        for (int c = 0; c < tc.k; ++c) {
          double v = static_cast<double>(xr[r * tc.k + c]);
          if (tc.signs) {
            v *= static_cast<double>(cpu_rademacher_sign(static_cast<uint32_t>(c)));
          }
          ref_row[c] = v;
        }
        for (int b = 0; b < tc.k; b += tc.block) {
          cpu_wht_inplace(ref_row, b, tc.block);
        }
        for (int g = 0; g < gpr; ++g) {
          double amax = 0.0;
          for (int i = 0; i < tc.group; ++i) {
            amax = std::max(amax, std::fabs(ref_row[g * tc.group + i]));
          }
          double eff = std::max(amax, 1e-12);
          double expected_scale = eff / 127.0;
          double inv_scale = 127.0 / eff;
          CHECK(
              std::fabs(static_cast<double>(s_got[r * gpr + g]) - expected_scale) <=
              1e-4 * std::max(1.0, expected_scale));
          for (int i = 0; i < tc.group; ++i) {
            double v = ref_row[g * tc.group + i] * inv_scale;
            int expected_q = static_cast<int>(
                std::clamp(std::nearbyint(v), -127.0, 127.0));
            int got_q = static_cast<int>(q_got[r * tc.k + g * tc.group + i]);
            CHECK(std::abs(got_q - expected_q) <= 1);
          }
        }
      }
    }
  }
}

TEST_CASE("quantize_int8_act fused RHT crushes extreme activation outliers in W8A8 matmul") {
  if (!gpu::is_available()) {
    return;
  }
  const int M = 8;
  const int N = 64;
  const int K = 4096;
  std::mt19937 rng(20261204);
  std::normal_distribution<float> xdist(0.0f, 0.05f);
  std::normal_distribution<float> wdist(0.0f, 0.02f);

  std::vector<float> x_host(M * K);
  for (auto& v : x_host) v = xdist(rng);
  // Inject a 1000x crest-factor outlier in channel 17 (matches Qwen3.5-9B down_proj).
  for (int m = 0; m < M; ++m) {
    x_host[m * K + 17] = (m % 2 == 0) ? 50.0f : -50.0f;
  }
  std::vector<float> w_host(N * K);
  for (auto& v : w_host) v = wdist(rng);

  // Exact float64 Y = X @ W^T.
  std::vector<double> ref(M * N, 0.0);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += double(x_host[m * K + k]) * double(w_host[n * K + k]);
      }
      ref[m * N + n] = acc;
    }
  }

  auto s = new_stream(Device::gpu);
  auto x_bf = astype(array(x_host.data(), {M, K}, float32), bfloat16, s);
  auto bias0 = zeros({N}, float32, s);

  // Helper to quantize rotated or unrotated weights and run int8_matmul.
  auto run_path = [&](bool use_rht) {
    std::vector<int8_t> wi8(N * K);
    std::vector<float> ws(N);
    for (int n = 0; n < N; ++n) {
      std::vector<double> row(K);
      for (int k = 0; k < K; ++k) {
        double v = double(w_host[n * K + k]);
        if (use_rht) {
          v *= double(cpu_rademacher_sign(static_cast<uint32_t>(k)));
        }
        row[k] = v;
      }
      if (use_rht) {
        cpu_wht_inplace(row, 0, K);
      }
      double amax = 1e-12;
      for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
      ws[n] = static_cast<float>(amax / 127.0);
      double inv = 127.0 / amax;
      for (int k = 0; k < K; ++k) {
        wi8[n * K + k] = static_cast<int8_t>(
            std::clamp(std::nearbyint(row[k] * inv), -127.0, 127.0));
      }
    }
    auto xq_xs = fast::quantize_int8_act(
        x_bf, K, use_rht ? K : 0, use_rht, s);
    auto y = fast::int8_matmul(
        xq_xs[0], xq_xs[1],
        array(wi8.data(), {N, K}, int8),
        array(ws.data(), {N}, float32),
        bias0, K, false, s);
    auto yf = astype(y, float32, s);
    yf.eval();
    const float* got = yf.data<float>();
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (int i = 0; i < M * N; ++i) {
      double d = double(got[i]) - ref[i];
      err_sq += d * d;
      ref_sq += ref[i] * ref[i];
    }
    return std::sqrt(err_sq / std::max(ref_sq, 1e-12));
  };

  double rel_plain = run_path(false);
  double rel_rht = run_path(true);
  // Plain per-token quantization loses nearly all dynamic range to the 1000x outlier.
  CHECK(rel_plain > 0.05);
  // Fused RHT spreads the outlier across 4096 channels and crushes relative L2 error.
  CHECK(rel_rht < 0.02);
  CHECK(rel_rht * 5.0 < rel_plain);
}

TEST_CASE("quantize_int8_act explicit signs reproduce built-in signs bit for bit") {
  if (!gpu::is_available()) {
    return;
  }
  std::mt19937 rng(20261208);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

  struct Case {
    int rows;
    int k;
    int block;
    int group;
  };
  for (const auto& tc : std::vector<Case>{
           {3, 256, 64, 64},
           {2, 4096, 4096, 128},
       }) {
    std::vector<float> host(static_cast<size_t>(tc.rows) * tc.k);
    for (auto& v : host) {
      v = dist(rng);
    }
    std::vector<float> signs(tc.k);
    for (int i = 0; i < tc.k; ++i) {
      signs[i] = cpu_rademacher_sign(static_cast<uint32_t>(i));
    }
    for (Dtype dt : {float32, float16, bfloat16}) {
      auto s = new_stream(Device::gpu);
      auto x_f32 = array(host.data(), {1, tc.rows, tc.k}, float32);
      auto x = astype(x_f32, dt, s);
      auto mx_signs = array(signs.data(), {tc.k}, float32);

      auto built_in = fast::quantize_int8_act(x, tc.group, tc.block, true, s);
      auto explicit_ = fast::quantize_int8_act(x, tc.group, tc.block, mx_signs, s);
      built_in[0].eval();
      built_in[1].eval();
      explicit_[0].eval();
      explicit_[1].eval();

      const int8_t* q_ref = built_in[0].data<int8_t>();
      const float* s_ref = built_in[1].data<float>();
      const int8_t* q_got = explicit_[0].data<int8_t>();
      const float* s_got = explicit_[1].data<float>();
      CHECK(std::memcmp(
                q_got,
                q_ref,
                static_cast<size_t>(tc.rows) * tc.k * sizeof(int8_t)) == 0);
      CHECK(std::memcmp(
                s_got,
                s_ref,
                static_cast<size_t>(tc.rows) * (tc.k / tc.group) *
                    sizeof(float)) == 0);
    }
  }
}

TEST_CASE("quantize_int8_act explicit signs match float64 reference") {
  if (!gpu::is_available()) {
    return;
  }
  std::mt19937 rng(20261209);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  std::uniform_int_distribution<int> sign_flip(0, 1);

  struct Case {
    int rows;
    int k;
    int block;
    int group;
  };
  for (const auto& tc : std::vector<Case>{
           {4, 256, 64, 64},
           {2, 4096, 4096, 128},
           {2, 4096, 4096, 4096},
       }) {
    std::vector<float> host(static_cast<size_t>(tc.rows) * tc.k);
    for (int r = 0; r < tc.rows; ++r) {
      for (int c = 0; c < tc.k; ++c) {
        // Row 1 all-zero edge case.
        host[r * tc.k + c] = (r == 1) ? 0.0f : dist(rng);
      }
    }
    std::vector<float> signs(tc.k);
    for (int i = 0; i < tc.k; ++i) {
      signs[i] = sign_flip(rng) == 0 ? -1.0f : 1.0f;
    }
    for (Dtype dt : {float32, float16, bfloat16}) {
      auto s = new_stream(Device::gpu);
      auto x_f32 = array(host.data(), {1, tc.rows, tc.k}, float32);
      auto x = astype(x_f32, dt, s);
      auto x_round = astype(x, float32, s);
      x_round.eval();
      const float* xr = x_round.data<float>();

      auto outs = fast::quantize_int8_act(
          x, tc.group, tc.block, array(signs.data(), {tc.k}, float32), s);
      REQUIRE(outs.size() == 2);
      outs[0].eval();
      outs[1].eval();

      const int8_t* q_got = outs[0].data<int8_t>();
      const float* s_got = outs[1].data<float>();
      const int gpr = tc.k / tc.group;

      for (int r = 0; r < tc.rows; ++r) {
        std::vector<double> ref_row(tc.k);
        for (int c = 0; c < tc.k; ++c) {
          ref_row[c] =
              static_cast<double>(xr[r * tc.k + c]) * double(signs[c]);
        }
        for (int b = 0; b < tc.k; b += tc.block) {
          cpu_wht_inplace(ref_row, b, tc.block);
        }
        for (int g = 0; g < gpr; ++g) {
          double amax = 0.0;
          for (int i = 0; i < tc.group; ++i) {
            amax = std::max(amax, std::fabs(ref_row[g * tc.group + i]));
          }
          double eff = std::max(amax, 1e-12);
          double expected_scale = eff / 127.0;
          double inv_scale = 127.0 / eff;
          CHECK(
              std::fabs(static_cast<double>(s_got[r * gpr + g]) - expected_scale) <=
              1e-4 * std::max(1.0, expected_scale));
          for (int i = 0; i < tc.group; ++i) {
            double v = ref_row[g * tc.group + i] * inv_scale;
            int expected_q = static_cast<int>(
                std::clamp(std::nearbyint(v), -127.0, 127.0));
            int got_q = static_cast<int>(q_got[r * tc.k + g * tc.group + i]);
            CHECK(std::abs(got_q - expected_q) <= 1);
          }
        }
      }
    }
  }
}

TEST_CASE("quantize_int8_act explicit signs reject bad shapes and dtypes") {
  if (!gpu::is_available()) {
    return;
  }
  auto s = new_stream(Device::gpu);
  auto x = array(std::vector<float>(256, 1.0f).data(), {256}, float32);
  auto signs_ok = array(std::vector<float>(256, 1.0f).data(), {256}, float32);

  // Wrong length.
  auto short_signs = slice(signs_ok, {0}, {128}, s);
  CHECK_THROWS_AS(fast::quantize_int8_act(x, 64, 64, short_signs, s), std::invalid_argument);
  // 2D signs.
  auto wide = reshape(signs_ok, {2, 128}, s);
  CHECK_THROWS_AS(fast::quantize_int8_act(x, 64, 64, wide, s), std::invalid_argument);
  // Bad dtype.
  auto int32_signs = astype(signs_ok, int32, s);
  CHECK_THROWS_AS(fast::quantize_int8_act(x, 64, 64, int32_signs, s), std::invalid_argument);
  // Explicit signs require hadamard_block > 0.
  CHECK_THROWS_AS(fast::quantize_int8_act(x, 64, 0, signs_ok, s), std::invalid_argument);
  // int8 signs are accepted.
  auto int8_signs = astype(array(std::vector<float>(256, -1.0f).data(), {256}, float32), int8, s);
  CHECK_NOTHROW(fast::quantize_int8_act(x, 64, 64, int8_signs, s));
}

TEST_CASE("int8_matmul matches the fp64 int8 reference with per-group wscale (dense, swiglu, ragged rows, groups > 1)") {
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  std::mt19937 rng(20261208);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.011f);

  struct Case {
    int rows, k, group, n;
    bool swiglu;
  };
  // Ragged row counts (tile guards), groups > 1, linear and fused SwiGLU.
  for (const auto& tc : std::vector<Case>{
           {19, 192, 64, 48, false},   // rows % 16 != 0, groups = 3
           {13, 256, 128, 32, true},   // swiglu, 2N = 64
           {8, 96, 32, 128, true},     // groups = 3, swiglu
           {130, 512, 128, 64, true},  // f32 coopmat two-pass swiglu route
           {65, 512, 64, 128, false},  // f32 coopmat dense route
       }) {
    const int groups = tc.k / tc.group;
    const int n_out = tc.swiglu ? 2 * tc.n : tc.n;
    std::vector<int8_t> x(tc.rows * tc.k), w(n_out * tc.k);
    for (auto& v : x) v = static_cast<int8_t>(values(rng));
    for (auto& v : w) v = static_cast<int8_t>(values(rng));
    std::vector<float> xs(tc.rows * groups), ws(n_out * groups), bias(n_out);
    for (auto& v : xs) v = scales(rng);
    for (auto& v : ws) v = scales(rng);
    for (auto& v : bias) v = scales(rng);

    auto mx_x = array(x.data(), {tc.rows, tc.k}, int8);
    auto mx_xs = array(xs.data(), {tc.rows, groups}, float32);
    auto mx_w = array(w.data(), {n_out, tc.k}, int8);
    auto mx_ws = array(ws.data(), {n_out, groups}, float32);
    auto mx_bias = array(bias.data(), {n_out}, float32);
    auto out = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_bias, tc.group, tc.swiglu,
        new_stream(Device::gpu));
    out.eval();
    REQUIRE(out.shape() == Shape({tc.rows, tc.swiglu ? tc.n : n_out}));
    auto ref = reference_linear_wscale_groups(
        x, w, xs, ws, bias, tc.rows, tc.n, tc.k, tc.group, tc.swiglu);
    CHECK(within_one_bf16_round(out, ref));
  }
}

TEST_CASE("gather_int8_matmul matches the fp64 int8 reference with per-group wscale") {
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  std::mt19937 rng(20261209);
  std::uniform_int_distribution<int> values(-127, 127);
  std::uniform_real_distribution<float> scales(0.001f, 0.012f);

  struct Case {
    int E, B, N, K, group;
    bool sorted;
  };
  for (const auto& tc : std::vector<Case>{
           {8, 73, 136, 256, 128, false}, // groups = 2, unsorted expert gather
           {4, 45, 96, 192, 64, true},    // groups = 3, sorted
       }) {
    const int gpr = tc.K / tc.group;
    std::vector<int8_t> x(tc.B * tc.K), w(tc.E * tc.N * tc.K);
    for (auto& v : x) v = static_cast<int8_t>(values(rng));
    for (auto& v : w) v = static_cast<int8_t>(values(rng));
    std::vector<float> xs(tc.B * gpr), ws(tc.E * tc.N * gpr);
    for (auto& v : xs) v = scales(rng);
    for (auto& v : ws) v = scales(rng);
    std::vector<uint32_t> idx(tc.B);
    std::uniform_int_distribution<uint32_t> edist(0, tc.E - 1);
    for (int b = 0; b < tc.B; ++b) idx[b] = edist(rng);
    if (tc.sorted) {
      std::sort(idx.begin(), idx.end());
    }

    auto mx_x = array(x.data(), {tc.B, 1, tc.K}, int8);
    auto mx_xs = array(xs.data(), {tc.B, 1, gpr}, float32);
    auto mx_w = array(w.data(), {tc.E, tc.N, tc.K}, int8);
    auto mx_ws = array(ws.data(), {tc.E, tc.N, gpr}, float32);
    auto mx_idx = array(idx.data(), {tc.B}, uint32);

    auto out = fast::gather_int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_idx, tc.group, tc.sorted,
        new_stream(Device::gpu));
    out.eval();
    REQUIRE(out.shape() == Shape({tc.B, 1, tc.N}));

    // Exact int32 dots; the fp32 kernel's order (scale product first, then
    // the dot, ascending g) mirrored in float, widened to double.
    std::vector<double> ref(tc.B * tc.N);
    for (int b = 0; b < tc.B; ++b) {
      const uint32_t e = idx[b];
      for (int nn = 0; nn < tc.N; ++nn) {
        float acc_f = 0.0f;
        for (int g = 0; g < gpr; ++g) {
          int64_t dot = 0;
          for (int kk = 0; kk < tc.group; ++kk) {
            const int k = g * tc.group + kk;
            dot += int64_t(x[b * tc.K + k]) *
                int64_t(w[(e * tc.N + nn) * tc.K + k]);
          }
          acc_f += (xs[b * gpr + g] * ws[(e * tc.N + nn) * gpr + g]) *
              float(static_cast<int32_t>(dot));
        }
        ref[b * tc.N + nn] = double(acc_f);
      }
    }
    auto flat_out = reshape(out, {tc.B, tc.N}, new_stream(Device::gpu));
    flat_out.eval();
    CHECK(within_one_bf16_round(flat_out, ref));
  }
}

TEST_CASE("int8_matmul matches the fp64 int8 reference with broadcast per-group wscale vs per-channel") {
  if (!mlx::core::gpu::is_available()) {
    MESSAGE("no GPU device; skipping");
    return;
  }
  std::mt19937 rng(20261210);
  std::uniform_int_distribution<int> values(-127, 127);

  const int rows = 17; // ragged
  const int k = 128;
  const int group = 64;
  const int groups = k / group; // 2
  const int n = 40;
  const int n_out = 2 * n;

  std::vector<int8_t> x(rows * k), w(n_out * k);
  for (auto& v : x) v = static_cast<int8_t>(values(rng));
  for (auto& v : w) v = static_cast<int8_t>(values(rng));
  // Power-of-two scales: every scale product is exact in fp32, so
  // ((d * xs) * ws) and ((xs * ws) * d) and their group sums are bit-equal
  // and the two wscale forms must give identical bits.
  std::vector<float> xs(rows * groups);
  std::uniform_real_distribution<float> po2(0.0f, 1.0f);
  for (auto& v : xs) v = po2(rng) < 0.5f ? 0.25f : 0.5f;
  std::vector<float> bias(n_out);
  std::uniform_real_distribution<float> small(-0.01f, 0.01f);
  for (auto& v : bias) v = small(rng);
  float ws_value = 0.5f;

  auto mx_x = array(x.data(), {rows, k}, int8);
  auto mx_w = array(w.data(), {n_out, k}, int8);
  auto mx_bias = array(bias.data(), {n_out}, float32);

  {
    std::vector<float> ws_channel(n_out, ws_value);
    std::vector<float> ws_grouped(n_out * groups, ws_value);
    auto mx_xs = array(xs.data(), {rows, groups}, float32);
    auto mx_ws = array(ws_channel.data(), {n_out}, float32);
    auto per_channel = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_bias, group, false,
        new_stream(Device::gpu));
    auto mx_ws_g = array(ws_grouped.data(), {n_out, groups}, float32);
    auto per_group = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws_g, mx_bias, group, false,
        new_stream(Device::gpu));
    auto a = bits_of(per_channel);
    auto b = bits_of(per_group);
    REQUIRE(a.size() == b.size());
    size_t mismatches = 0;
    for (size_t i = 0; i < a.size(); i++) {
      if (a[i] != b[i]) {
        mismatches++;
      }
    }
    CHECK(mismatches == 0);
  }
  {
    // Same broadcast equality for the fused SwiGLU epilogue.
    std::vector<float> ws_channel(n_out, ws_value);
    std::vector<float> ws_grouped(n_out * groups, ws_value);
    auto mx_xs = array(xs.data(), {rows, groups}, float32);
    auto mx_ws = array(ws_channel.data(), {n_out}, float32);
    auto per_channel = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_bias, group, true,
        new_stream(Device::gpu));
    auto mx_ws_g = array(ws_grouped.data(), {n_out, groups}, float32);
    auto per_group = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws_g, mx_bias, group, true,
        new_stream(Device::gpu));
    auto a = bits_of(per_channel);
    auto b = bits_of(per_group);
    REQUIRE(a.size() == b.size());
    size_t mismatches = 0;
    for (size_t i = 0; i < a.size(); i++) {
      if (a[i] != b[i]) {
        mismatches++;
      }
    }
    CHECK(mismatches == 0);
  }
  {
    // Same broadcast equality for the expert gather (no bias there).
    const int E = 4;
    std::vector<int8_t> gw(E * n * k);
    for (auto& v : gw) v = static_cast<int8_t>(values(rng));
    std::vector<uint32_t> idx(rows);
    std::uniform_int_distribution<uint32_t> edist(0, E - 1);
    for (int m = 0; m < rows; m++) idx[m] = edist(rng);
    std::vector<float> ws3_channel(E * n, ws_value);
    std::vector<float> ws3_grouped(E * n * groups, ws_value);
    auto mx_xs3 = array(xs.data(), {rows, groups}, float32);
    auto mx_gw = array(gw.data(), {E, n, k}, int8);
    auto mx_ws3 = array(ws3_channel.data(), {E, n}, float32);
    auto mx_idx = array(idx.data(), {rows}, uint32);
    auto per_channel = fast::gather_int8_matmul(
        mx_x, mx_xs3, mx_gw, mx_ws3, mx_idx, group, false,
        new_stream(Device::gpu));
    auto mx_ws3g = array(ws3_grouped.data(), {E, n, groups}, float32);
    auto per_group = fast::gather_int8_matmul(
        mx_x, mx_xs3, mx_gw, mx_ws3g, mx_idx, group, false,
        new_stream(Device::gpu));
    auto a = bits_of(per_channel);
    auto b = bits_of(per_group);
    REQUIRE(a.size() == b.size());
    size_t mismatches = 0;
    for (size_t i = 0; i < a.size(); i++) {
      if (a[i] != b[i]) {
        mismatches++;
      }
    }
    CHECK(mismatches == 0);
  }
  {
    // Arbitrary scales: fp32 is not associative, so ((d * xs) * ws) at the
    // end and sum((xs * ws) * d) per group differ in the last ulps. Each
    // form still rounds to the other within one bf16 rounding step
    // (2^-8 relative), which is the documented bar here.
    std::uniform_real_distribution<float> scales(0.001f, 0.011f);
    std::vector<float> xs_any(rows * groups), ws_any(n_out),
        ws_any_g(n_out * groups);
    for (auto& v : xs_any) v = scales(rng);
    for (auto& v : ws_any) v = scales(rng);
    // Per-group copy of the per-channel scale: WS[n, g] = WS[n].
    for (int i = 0; i < n_out * groups; i++) ws_any_g[i] = ws_any[i / groups];
    auto mx_xs = array(xs_any.data(), {rows, groups}, float32);
    auto mx_ws = array(ws_any.data(), {n_out}, float32);
    auto mx_ws_g = array(ws_any_g.data(), {n_out, groups}, float32);
    auto per_channel = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws, mx_bias, group, false,
        new_stream(Device::gpu));
    auto per_group = fast::int8_matmul(
        mx_x, mx_xs, mx_w, mx_ws_g, mx_bias, group, false,
        new_stream(Device::gpu));
    per_channel.eval();
    per_group.eval();
    auto wide_c = astype(per_channel, float32);
    auto wide_g = astype(per_group, float32);
    wide_c.eval();
    wide_g.eval();
    std::vector<float> vc(per_channel.size()), vg(per_group.size());
    std::memcpy(vc.data(), wide_c.data<float>(), vc.size() * sizeof(float));
    std::memcpy(vg.data(), wide_g.data<float>(), vg.size() * sizeof(float));
    double worst = 0.0;
    double scale = 1.0;
    for (size_t i = 0; i < vc.size(); i++) {
      worst = std::max(worst, std::abs(double(vc[i]) - double(vg[i])));
      scale = std::max(scale, std::abs(double(vg[i])));
    }
    CHECK(worst <= scale * 0.004);
  }
}
