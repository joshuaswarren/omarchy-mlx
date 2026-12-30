// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// 1-D conv k-tap GEMM decomposition: rank-1 groups=1 unit-stride
// unit-dilation fp32 convolutions route through k shifted matmuls instead
// of the direct per-output-element conv kernel (22-121 ms -> 1.7-9.3 ms on
// the Kokoro vocoder shapes, receipts/2026-10-01-opcost-microbench).
//
// The numeric contract: same results as a CPU reference within float32
// accumulation tolerance, including edge rows where fewer taps contribute.
// The k=2 pad=1 case is load-bearing: the first committed version of the
// fast path sliced x at OUTPUT coordinate lo instead of INPUT coordinate
// lo + off, which numpy's slice-end clamping hid on k=1 pad=0 and which
// only the k=2 pad=1 shape exposed (reshape 504 into (64, 8)).

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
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

std::vector<float> flat(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  synchronize(stream);
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

} // namespace

TEST_CASE("conv1d gemm decomposition matches cpu reference") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  struct Case {
    int L, ci, co, k, pad;
  };
  std::vector<Case> cases{
      {64, 8, 16, 2, 1},    // THE regression case: slice-start off-by-off
      {64, 8, 16, 7, 3},    // typical vocoder block
      {37, 5, 9, 3, 1},     // odd extents
      {5, 4, 4, 7, 3},      // L < k: several taps fully clipped
      {129, 128, 128, 11, 5},
      {16, 4, 4, 1, 1},     // k=1 goes through the unit_window path
  };
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const auto& c : cases) {
    std::vector<float> xd(c.L * c.ci);
    std::vector<float> wd(c.co * c.k * c.ci);
    for (auto& v : xd) v = dist(rng);
    for (auto& v : wd) v = 0.1f * dist(rng);

    array x(xd.begin(), Shape{1, c.L, c.ci}, float32);
    array w(wd.begin(), Shape{c.co, c.k, c.ci}, float32);

    array got = conv1d(
        x, w, /*stride=*/1, /*padding=*/c.pad, /*dilation=*/1, /*groups=*/1,
        Stream(gpu));
    array want = conv1d(
        x, w, /*stride=*/1, /*padding=*/c.pad, /*dilation=*/1, /*groups=*/1,
        Stream(cpu));
    auto got_v = flat(got, Stream(gpu));
    auto want_v = flat(want, Stream(cpu));
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
      max_err = std::max(
          max_err,
          static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(
        max_err < 1e-3,
        "conv1d gemm decomposition max_err ",
        max_err,
        " for L=",
        c.L,
        " ci=",
        c.ci,
        " co=",
        c.co,
        " k=",
        c.k,
        " pad=",
        c.pad);
  }
}

TEST_CASE("conv1d gemm decomposition falls back to direct kernel over cap") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  // A tiny cap forces the direct conv.comp kernel for every shape; the
  // numeric contract must hold through the fallback too (allocation
  // failure / long inputs must degrade, never corrupt).
  setenv("MLX_OMARCHY_CONV_GEMM_MAX_SCRATCH_BYTES", "1", 1);
  std::mt19937 rng(23);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  int L = 48, ci = 8, co = 8, k = 5, pad = 2;
  std::vector<float> xd(L * ci);
  std::vector<float> wd(co * k * ci);
  for (auto& v : xd) v = dist(rng);
  for (auto& v : wd) v = 0.1f * dist(rng);
  array x(xd.begin(), Shape{1, L, ci}, float32);
  array w(wd.begin(), Shape{co, k, ci}, float32);
  array got = conv1d(
      x, w, 1, pad, /*dilation=*/1, /*groups=*/1, Stream(gpu));
  array want = conv1d(
      x, w, 1, pad, /*dilation=*/1, /*groups=*/1, Stream(cpu));
  auto got_v = flat(got, Stream(gpu));
  auto want_v = flat(want, Stream(cpu));
  unsetenv("MLX_OMARCHY_CONV_GEMM_MAX_SCRATCH_BYTES");
  double max_err = 0.0;
  for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
    max_err = std::max(
        max_err, static_cast<double>(std::abs(got_v[i] - want_v[i])));
  }
  CHECK(max_err < 1e-3);
}

TEST_CASE("conv1d gemm decomposition agrees with direct gpu path") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  // batch >= 2 bypasses the decomposition (batch==1 guard) and rides the
  // general conv.comp kernel: an independent in-backend reference.
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  int L = 96, ci = 16, co = 16, k = 7, pad = 3;
  std::vector<float> xd(2 * L * ci);
  std::vector<float> wd(co * k * ci);
  for (auto& v : xd) v = dist(rng);
  for (auto& v : wd) v = 0.1f * dist(rng);
  array x(xd.begin(), Shape{2, L, ci}, float32);
  array w(wd.begin(), Shape{co, k, ci}, float32);
  // Same batch-0 rows through both paths.
  auto x1 = slice(x, {0, 0, 0}, {1, L, ci}, Stream(gpu));
  array fast =
      conv1d(x1, w, 1, pad, /*dilation=*/1, /*groups=*/1, Stream(gpu));
  array ref = slice(
      conv1d(x, w, 1, pad, /*dilation=*/1, /*groups=*/1, Stream(gpu)),
      {0, 0, 0},
      {1, L, co},
      Stream(gpu));
  auto got = flat(fast, Stream(gpu));
  auto want = flat(ref, Stream(gpu));
  double max_err = 0.0;
  for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
    max_err = std::max(
        max_err, static_cast<double>(std::abs(got[i] - want[i])));
  }
  CHECK(max_err < 1e-3);
}
TEST_CASE("conv1d gemm decomposition matches cpu reference with dilation") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  struct Case {
    int L, ci, co, k, pad, dil;
  };
  std::vector<Case> cases{
      {64, 8, 16, 5, 4, 2},    // typical dilated block
      {37, 5, 9, 3, 2, 3},     // odd extents
      {48, 8, 8, 7, 6, 2},     // longer kernel
      {16, 4, 4, 5, 8, 4},     // dilated window wider than the input
  };
  std::mt19937 rng(31);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const auto& c : cases) {
    std::vector<float> xd(c.L * c.ci);
    std::vector<float> wd(c.co * c.k * c.ci);
    for (auto& v : xd) v = dist(rng);
    for (auto& v : wd) v = 0.1f * dist(rng);
    array x(xd.begin(), Shape{1, c.L, c.ci}, float32);
    array w(wd.begin(), Shape{c.co, c.k, c.ci}, float32);
    array got = conv1d(
        x, w, /*stride=*/1, /*padding=*/c.pad, /*dilation=*/c.dil,
        /*groups=*/1, Stream(gpu));
    array want = conv1d(
        x, w, /*stride=*/1, /*padding=*/c.pad, /*dilation=*/c.dil,
        /*groups=*/1, Stream(cpu));
    auto got_v = flat(got, Stream(gpu));
    auto want_v = flat(want, Stream(cpu));
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
      max_err = std::max(
          max_err,
          static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(
        max_err < 1e-3,
        "dilated conv1d max_err ",
        max_err,
        " for L=",
        c.L,
        " ci=",
        c.ci,
        " co=",
        c.co,
        " k=",
        c.k,
        " pad=",
        c.pad,
        " dil=",
        c.dil);
  }
}

TEST_CASE("conv_transpose1d gemm decomposition matches cpu reference") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  // conv_transpose1d lowers to flip + input_dilation=stride; the per-tap
  // route scatters T_j into plane rows t*stride + j + pad - (k-1).
  struct Case {
    int L, ci, co, k, stride, pad;
  };
  std::vector<Case> cases{
      {32, 8, 16, 4, 2, 0},     // k = 2*stride, no padding
      {40, 16, 8, 8, 4, 3},     // k = 2*stride with padding
      {24, 8, 8, 5, 3, 1},      // k not a multiple of stride
      {10, 4, 8, 6, 4, 2},      // few input rows, wide stride
      {64, 32, 32, 6, 2, 1},    // medium interior
  };
  std::mt19937 rng(47);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const auto& c : cases) {
    std::vector<float> xd(c.L * c.ci);
    std::vector<float> wd(c.co * c.k * c.ci);
    for (auto& v : xd) v = dist(rng);
    for (auto& v : wd) v = 0.1f * dist(rng);
    array x(xd.begin(), Shape{1, c.L, c.ci}, float32);
    array w(wd.begin(), Shape{c.co, c.k, c.ci}, float32);
    array got = conv_transpose1d(
        x, w, /*stride=*/c.stride, /*padding=*/c.pad, /*dilation=*/1,
        /*output_padding=*/0, /*groups=*/1, Stream(gpu));
    array want = conv_transpose1d(
        x, w, /*stride=*/c.stride, /*padding=*/c.pad, /*dilation=*/1,
        /*output_padding=*/0, /*groups=*/1, Stream(cpu));
    auto got_v = flat(got, Stream(gpu));
    auto want_v = flat(want, Stream(cpu));
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
      max_err = std::max(
          max_err,
          static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(
        max_err < 1e-3,
        "conv_transpose1d max_err ",
        max_err,
        " for L=",
        c.L,
        " ci=",
        c.ci,
        " co=",
        c.co,
        " k=",
        c.k,
        " stride=",
        c.stride,
        " pad=",
        c.pad);
  }
}

TEST_CASE("conv_transpose1d single-gemm ola keeps strided inputs correct") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  // The OLA route reads x and w as dense row-major, so genuinely
  // non-row-contiguous views (channel windows whose rows overlap in the
  // parent buffer) must fall back to the direct/im2col routes and still
  // match the CPU reference. Before the row-contiguity gate (PR 1947
  // review) the route read the view flat and returned wrong values. The
  // scenario matrix makes each single-half gate mutation observable even
  // under llvmpipe (wFQ review, comment 7541153702): "x-window +
  // dense-w" kills a forced-true x-side gate, "dense-x + w-window" kills
  // a forced-true w-side gate, and "x-window + w-window" checks the
  // fallback with both operands strided.
  std::mt19937 rng(1947);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int ci_buf = 8, ci = 4, co = 12, k = 4, stride = 2, pad = 1;
  const int L = 16;
  std::vector<float> xd(L * ci_buf);
  std::vector<float> wd(co * k * ci_buf);
  for (auto& v : xd) v = dist(rng);
  for (auto& v : wd) v = 0.1f * dist(rng);
  array x_buf(xd.begin(), Shape{1, L, ci_buf}, float32);
  array w_buf(wd.begin(), Shape{co, k, ci_buf}, float32);
  // Channel windows: each row of the view overlaps its neighbours in the
  // parent buffer, so the views are NOT row-contiguous (own last-axis
  // extent ci < parent ci_buf).
  array x_win = slice(x_buf, {0, 0, 2}, {1, L, 2 + ci}, Stream(gpu));
  array w_win = slice(w_buf, {0, 0, 2}, {co, k, 2 + ci}, Stream(gpu));
  // Dense equivalents carrying identical values.
  std::vector<float> xd_w(L * ci);
  std::vector<float> wd_w(co * k * ci);
  for (int l = 0; l < L; ++l) {
    for (int c = 0; c < ci; ++c) {
      xd_w[l * ci + c] = xd[l * ci_buf + 2 + c];
    }
  }
  for (int o = 0; o < co; ++o) {
    for (int j = 0; j < k; ++j) {
      for (int c = 0; c < ci; ++c) {
        wd_w[(o * k + j) * ci + c] = wd[(o * k + j) * ci_buf + 2 + c];
      }
    }
  }
  array x_dense(xd_w.begin(), Shape{1, L, ci}, float32);
  array w_dense(wd_w.begin(), Shape{co, k, ci}, float32);
  array want = conv_transpose1d(
      x_dense, w_dense, stride, pad, /*dilation=*/1, /*output_padding=*/0,
      /*groups=*/1, Stream(cpu));
  auto want_v = flat(want, Stream(cpu));
  struct Scenario {
    const char* name;
    const array& x;
    const array& w;
  };
  std::vector<Scenario> scenarios{
      {"x-window + dense-w", x_win, w_dense},
      {"dense-x + w-window", x_dense, w_win},
      {"x-window + w-window", x_win, w_win},
  };
  for (const auto& sc : scenarios) {
    array got = conv_transpose1d(
        sc.x, sc.w, stride, pad, /*dilation=*/1, /*output_padding=*/0,
        /*groups=*/1, Stream(gpu));
    auto got_v = flat(got, Stream(gpu));
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size(); ++i) {
      max_err = std::max(
          max_err, static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(
        max_err < 1e-3,
        sc.name,
        ": strided-view conv_transpose1d max_err ",
        max_err);
  }
}

TEST_CASE("conv_transpose1d single-gemm ola covers f16 bf16 batch and edge cases") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  struct Case {
    int B, L, ci, co, k, stride, pad, out_pad;
  };
  std::vector<Case> cases{
      {2, 24, 32, 16, 16, 8, 4, 0},   // TTS upsampler, batch > 1
      {3, 18, 17, 13, 7, 3, 2, 0},    // odd dims, batch = 3
      {2, 11, 9, 7, 4, 8, 0, 0},      // stride > k (zero holes)
      {2, 13, 16, 12, 3, 3, 4, 0},    // pad > k
      {2, 13, 16, 12, 6, 4, 1, 3},    // non-zero output_padding
      {2, 15, 1, 11, 5, 3, 2, 0},     // ci == 1
      {2, 15, 11, 1, 5, 3, 2, 0},     // co == 1
      {2, 1, 8, 4, 4, 2, 1, 0},       // L == 1
  };
  struct DtypeSpec {
    Dtype dtype;
    double tol;
    const char* label;
  };
  std::vector<DtypeSpec> dtypes{
      {float32, 1e-3, "f32"},
      {float16, 2e-2, "f16"},
      {bfloat16, 6e-2, "bf16"},
  };
  std::mt19937 rng(20261208);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const auto& ds : dtypes) {
    for (const auto& c : cases) {
      std::vector<float> xd(c.B * c.L * c.ci);
      std::vector<float> wd(c.co * c.k * c.ci);
      const float scale = 1.0f / std::sqrt(static_cast<float>(c.ci));
      for (auto& v : xd) v = scale * dist(rng);
      for (auto& v : wd) v = scale * dist(rng);
      array x = astype(array(xd.begin(), Shape{c.B, c.L, c.ci}, float32), ds.dtype, cpu);
      array w = astype(array(wd.begin(), Shape{c.co, c.k, c.ci}, float32), ds.dtype, cpu);
      x.eval();
      w.eval();
      array got = conv_transpose1d(
          x, w, c.stride, c.pad, /*dilation=*/1, c.out_pad, /*groups=*/1, gpu);
      array want = conv_transpose1d(
          x, w, c.stride, c.pad, /*dilation=*/1, c.out_pad, /*groups=*/1, cpu);
      auto got_v = flat(got, gpu);
      auto want_v = flat(want, cpu);
      CHECK_EQ(got_v.size(), want_v.size());
      double max_err = 0.0;
      for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
        max_err = std::max(
            max_err,
            static_cast<double>(std::abs(got_v[i] - want_v[i])));
      }
      CHECK_MESSAGE(
          max_err < ds.tol,
          "conv_transpose1d ", ds.label, " max_err ", max_err,
          " for B=", c.B, " L=", c.L, " ci=", c.ci, " co=", c.co,
          " k=", c.k, " stride=", c.stride, " pad=", c.pad,
          " out_pad=", c.out_pad);
    }

    // Contiguous sliced inputs with non-zero byte offsets.
    std::vector<float> xb(4 * 16 * 16);
    std::vector<float> wb(12 * 6 * 16);
    for (auto& v : xb) v = 0.2f * dist(rng);
    for (auto& v : wb) v = 0.2f * dist(rng);
    array x_full = astype(array(xb.begin(), Shape{4, 16, 16}, float32), ds.dtype, cpu);
    array w_full = astype(array(wb.begin(), Shape{12, 6, 16}, float32), ds.dtype, cpu);
    x_full.eval();
    w_full.eval();
    array x_sl = slice(x_full, {1, 0, 0}, {3, 16, 16}, cpu);
    array w_sl = slice(w_full, {2, 0, 0}, {10, 6, 16}, cpu);
    array got = conv_transpose1d(x_sl, w_sl, 3, 2, 1, 0, 1, gpu);
    array want = conv_transpose1d(x_sl, w_sl, 3, 2, 1, 0, 1, cpu);
    auto got_v = flat(got, gpu);
    auto want_v = flat(want, cpu);
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
      max_err = std::max(
          max_err,
          static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(max_err < ds.tol, "sliced conv_transpose1d ", ds.label, " max_err ", max_err);
  }

  // Regression gate (wB4 review on PR #1947): intermediate GEMM taps must stay
  // in float32 through overlap-add so fp16 taps > 65504 cancel cleanly instead
  // of overflowing to +Inf / -Inf -> NaN, and bf16 taps retain precision until
  // the final store.
  {
    array x_f16 = astype(
        array({300.0f, 300.0f}, Shape{1, 2, 1}, float32), float16, cpu);
    array w_f16 = astype(
        array({300.0f, 0.0f, -300.0f}, Shape{1, 3, 1}, float32), float16, cpu);
    x_f16.eval();
    w_f16.eval();
    array got = conv_transpose1d(x_f16, w_f16, 2, 1, 1, 0, 1, gpu);
    array want = conv_transpose1d(x_f16, w_f16, 2, 1, 1, 0, 1, cpu);
    auto got_v = flat(got, gpu);
    auto want_v = flat(want, cpu);
    CHECK_EQ(got_v.size(), 3u);
    CHECK_EQ(want_v.size(), 3u);
    CHECK(std::isfinite(got_v[1]));
    CHECK_EQ(got_v[1], 0.0f);
    CHECK_EQ(want_v[1], 0.0f);
  }
  {
    array x_bf16 = astype(
        array({1024.0f, 1.0f, 1024.0f, 1.0f}, Shape{1, 2, 2}, float32),
        bfloat16,
        cpu);
    array w_bf16 = astype(
        array({1.0f, 0.5f, 0.0f, 0.0f, -1.0f, 0.5f}, Shape{1, 3, 2}, float32),
        bfloat16,
        cpu);
    x_bf16.eval();
    w_bf16.eval();
    array got = conv_transpose1d(x_bf16, w_bf16, 2, 1, 1, 0, 1, gpu);
    array want = conv_transpose1d(x_bf16, w_bf16, 2, 1, 1, 0, 1, cpu);
    auto got_v = flat(got, gpu);
    auto want_v = flat(want, cpu);
    CHECK_EQ(got_v.size(), 3u);
    CHECK_EQ(want_v.size(), 3u);
    CHECK_EQ(got_v[1], 1.0f);
    CHECK_EQ(want_v[1], 1.0f);
  }
}

TEST_CASE("conv_transpose1d single-gemm ola covers dilated and grouped convolutions") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  struct Case {
    int B, L, ci, co, k, stride, pad, dil, out_pad, groups;
  };
  std::vector<Case> cases{
      // Dilated ungrouped: coprime (s, kd) and shared-factor (s, kd)
      {2, 20, 16, 12, 5, 2, 2, 2, 0, 1},
      {2, 17, 12, 8, 4, 3, 1, 2, 1, 1},
      {1, 13, 9, 7, 3, 4, 2, 3, 2, 1},
      {2, 1, 8, 6, 3, 2, 0, 2, 0, 1},    // L == 1 with dilation
      // Grouped (1 < groups < ci), stride > 1 and stride == 1
      {2, 24, 16, 24, 8, 4, 2, 1, 0, 4},
      {3, 15, 12, 18, 5, 3, 1, 1, 2, 3},
      {2, 19, 16, 16, 4, 1, 1, 1, 0, 4}, // stride == 1 grouped
      // Depthwise transposed (groups == ci == co)
      {2, 20, 16, 16, 7, 4, 3, 1, 0, 16},
      {2, 16, 8, 8, 5, 2, 2, 2, 0, 8},   // depthwise + dilated
      // Combined grouped + dilated + output_padding + batch > 1
      {2, 18, 24, 18, 4, 3, 2, 2, 1, 6},
      {2, 14, 12, 16, 5, 4, 3, 3, 2, 4},
  };
  struct DtypeSpec {
    Dtype dtype;
    double tol;
    const char* label;
  };
  std::vector<DtypeSpec> dtypes{
      {float32, 1e-3, "f32"},
      {float16, 2e-2, "f16"},
      {bfloat16, 6e-2, "bf16"},
  };
  std::mt19937 rng(20261210);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const auto& ds : dtypes) {
    for (const auto& c : cases) {
      const int ci_g = c.ci / c.groups;
      std::vector<float> xd(c.B * c.L * c.ci);
      std::vector<float> wd(c.co * c.k * ci_g);
      const float scale = 1.0f / std::sqrt(static_cast<float>(ci_g));
      for (auto& v : xd) v = scale * dist(rng);
      for (auto& v : wd) v = scale * dist(rng);
      array x = astype(
          array(xd.begin(), Shape{c.B, c.L, c.ci}, float32), ds.dtype, cpu);
      array w = astype(
          array(wd.begin(), Shape{c.co, c.k, ci_g}, float32), ds.dtype, cpu);
      x.eval();
      w.eval();
      array got = conv_transpose1d(
          x, w, c.stride, c.pad, c.dil, c.out_pad, c.groups, gpu);
      array want = conv_transpose1d(
          x, w, c.stride, c.pad, c.dil, c.out_pad, c.groups, cpu);
      auto got_v = flat(got, gpu);
      auto want_v = flat(want, cpu);
      CHECK_EQ(got_v.size(), want_v.size());
      double max_err = 0.0;
      for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
        max_err = std::max(
            max_err,
            static_cast<double>(std::abs(got_v[i] - want_v[i])));
      }
      CHECK_MESSAGE(
          max_err < ds.tol,
          "conv_transpose1d ", ds.label, " max_err ", max_err,
          " for B=", c.B, " L=", c.L, " ci=", c.ci, " co=", c.co,
          " k=", c.k, " s=", c.stride, " pad=", c.pad,
          " dil=", c.dil, " opad=", c.out_pad, " G=", c.groups);
    }

    // Sliced contiguous inputs with non-zero offsets on grouped + dilated.
    std::vector<float> xb(4 * 16 * 12);
    std::vector<float> wb(24 * 4 * 3);
    for (auto& v : xb) v = 0.2f * dist(rng);
    for (auto& v : wb) v = 0.2f * dist(rng);
    array x_full =
        astype(array(xb.begin(), Shape{4, 16, 12}, float32), ds.dtype, cpu);
    array w_full =
        astype(array(wb.begin(), Shape{24, 4, 3}, float32), ds.dtype, cpu);
    x_full.eval();
    w_full.eval();
    array x_sl = slice(x_full, {1, 0, 0}, {3, 16, 12}, cpu);
    array w_sl = slice(w_full, {4, 0, 0}, {20, 4, 3}, cpu);
    array got = conv_transpose1d(x_sl, w_sl, 3, 2, 2, 1, 4, gpu);
    array want = conv_transpose1d(x_sl, w_sl, 3, 2, 2, 1, 4, cpu);
    auto got_v = flat(got, gpu);
    auto want_v = flat(want, cpu);
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
      max_err = std::max(
          max_err,
          static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(
        max_err < ds.tol,
        "sliced grouped+dilated conv_transpose1d ", ds.label, " max_err ",
        max_err);
  }
}

TEST_CASE("conv_transpose2d single-gemm ola matches cpu across dtypes shapes dilations and kill switch") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);
  struct Case {
    int B, H, W, ci, co, kh, kw, sh, sw, ph, pw, dh, dw, oph, opw;
  };
  std::vector<Case> cases{
      {1, 8, 8, 16, 12, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0},    // VAE/UNet 2x upsample
      {2, 7, 9, 13, 11, 3, 5, 2, 3, 1, 2, 1, 1, 0, 0},    // asymmetric odd dims/strides
      {2, 6, 5, 8, 6, 4, 3, 2, 1, 1, 1, 1, 1, 0, 0},      // stride > 1 on H only
      {2, 5, 6, 8, 6, 3, 4, 1, 2, 1, 1, 1, 1, 0, 0},      // stride > 1 on W only
      {2, 4, 5, 6, 5, 2, 2, 4, 3, 0, 0, 1, 1, 0, 0},      // stride > kernel (zero holes)
      {2, 6, 6, 8, 8, 4, 4, 2, 2, 1, 1, 1, 1, 1, 1},      // non-zero output_padding
      {2, 5, 5, 7, 9, 3, 3, 2, 2, 1, 2, 2, 3, 0, 0},      // dilated kernel
      {2, 4, 4, 1, 5, 3, 3, 2, 2, 1, 1, 1, 1, 0, 0},      // ci == 1
      {2, 4, 4, 5, 1, 3, 3, 2, 2, 1, 1, 1, 1, 0, 0},      // co == 1
      {1, 1, 1, 8, 4, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0},      // 1x1 input
      {2, 5, 5, 4, 6, 1, 1, 2, 2, 0, 0, 1, 1, 0, 0},      // 1x1 kernel stride 2
  };
  struct DtypeSpec {
    Dtype dtype;
    double tol;
    const char* label;
  };
  std::vector<DtypeSpec> dtypes{
      {float32, 1e-3, "f32"},
      {float16, 2e-2, "f16"},
      {bfloat16, 6e-2, "bf16"},
  };
  std::mt19937 rng(20261210);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (const auto& ds : dtypes) {
    for (const auto& c : cases) {
      std::vector<float> xd(c.B * c.H * c.W * c.ci);
      std::vector<float> wd(c.co * c.kh * c.kw * c.ci);
      const float scale = 1.0f / std::sqrt(static_cast<float>(c.ci));
      for (auto& v : xd) v = scale * dist(rng);
      for (auto& v : wd) v = scale * dist(rng);
      array x = astype(
          array(xd.begin(), Shape{c.B, c.H, c.W, c.ci}, float32),
          ds.dtype,
          cpu);
      array w = astype(
          array(wd.begin(), Shape{c.co, c.kh, c.kw, c.ci}, float32),
          ds.dtype,
          cpu);
      x.eval();
      w.eval();
      array got = conv_transpose2d(
          x, w, {c.sh, c.sw}, {c.ph, c.pw}, {c.dh, c.dw}, {c.oph, c.opw}, 1, gpu);
      array want = conv_transpose2d(
          x, w, {c.sh, c.sw}, {c.ph, c.pw}, {c.dh, c.dw}, {c.oph, c.opw}, 1, cpu);
      auto got_v = flat(got, gpu);
      auto want_v = flat(want, cpu);
      CHECK_EQ(got_v.size(), want_v.size());
      double max_err = 0.0;
      for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
        max_err = std::max(
            max_err,
            static_cast<double>(std::abs(got_v[i] - want_v[i])));
      }
      CHECK_MESSAGE(
          max_err < ds.tol,
          "conv_transpose2d ", ds.label, " max_err ", max_err,
          " for B=", c.B, " H=", c.H, " W=", c.W, " kh=", c.kh, " kw=", c.kw,
          " sh=", c.sh, " sw=", c.sw, " dh=", c.dh, " dw=", c.dw);
    }

    // Contiguous sliced inputs with non-zero byte offsets.
    std::vector<float> xb(4 * 6 * 6 * 8);
    std::vector<float> wb(12 * 4 * 4 * 8);
    for (auto& v : xb) v = 0.2f * dist(rng);
    for (auto& v : wb) v = 0.2f * dist(rng);
    array x_full = astype(array(xb.begin(), Shape{4, 6, 6, 8}, float32), ds.dtype, cpu);
    array w_full = astype(array(wb.begin(), Shape{12, 4, 4, 8}, float32), ds.dtype, cpu);
    x_full.eval();
    w_full.eval();
    array x_sl = slice(x_full, {1, 0, 0, 0}, {3, 6, 6, 8}, cpu);
    array w_sl = slice(w_full, {2, 0, 0, 0}, {10, 4, 4, 8}, cpu);
    array got = conv_transpose2d(x_sl, w_sl, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, gpu);
    array want = conv_transpose2d(x_sl, w_sl, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, cpu);
    auto got_v = flat(got, gpu);
    auto want_v = flat(want, cpu);
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size() && i < got_v.size(); ++i) {
      max_err = std::max(
          max_err,
          static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(max_err < ds.tol, "sliced conv_transpose2d ", ds.label, " max_err ", max_err);
  }

  // Strided-view admission: eval_gpu materializes every non-
  // row-contiguous operand via materialize_batched_matrix (one
  // CopyGeneral dispatch per strided operand) BEFORE the OLA gate runs,
  // so last-axis channel slices — innermost stride 1 — are legitimately
  // OLA-admitted, and even a stride-2 channel view lands dense. The
  // live dispatch count differs from the kill-switch arm, and exceeds
  // the dense fp16 control by exactly one dispatch per strided operand:
  // that delta is the upstream copy, which the dense-input benchmark
  // receipt never pays. The layout gate itself can only fire post-copy
  // on shapes materialization cannot normalize, so the inadmissible
  // fallback contract is pinned by groups=2 instead: its live count
  // must equal the kill-switch arm.
  {
    const int H = 6, W = 5, ci_buf = 8, ci = 4, co = 8, kh = 3, kw = 3;
    std::vector<float> xd(H * W * ci_buf);
    std::vector<float> wd(co * kh * kw * ci_buf);
    for (auto& v : xd) v = dist(rng);
    for (auto& v : wd) v = 0.1f * dist(rng);
    array x_buf = astype(
        array(xd.begin(), Shape{1, H, W, ci_buf}, float32), float16, cpu);
    array w_buf = astype(
        array(wd.begin(), Shape{co, kh, kw, ci_buf}, float32), float16, cpu);
    array x_win = slice(x_buf, {0, 0, 0, 2}, {1, H, W, 2 + ci}, gpu);
    array w_win = slice(w_buf, {0, 0, 0, 2}, {co, kh, kw, 2 + ci}, gpu);
    // Channels {0,2,4,6}: a strided view whose innermost axis is NOT
    // contiguous; materialization still lands it dense for the gate.
    array x_str2 =
        slice(x_buf, {0, 0, 0, 0}, {1, H, W, ci_buf}, {1, 1, 1, 2}, gpu);
    array w_str2 =
        slice(w_buf, {0, 0, 0, 0}, {co, kh, kw, ci_buf}, {1, 1, 1, 2}, gpu);
    array x_dense = contiguous(x_win, false, cpu);
    array w_dense = contiguous(w_win, false, cpu);
    array x_str2_dense = contiguous(x_str2, false, cpu);
    array w_str2_dense = contiguous(w_str2, false, cpu);
    // Materialize buffers and views before dispatch counting so lazy
    // casts/copies cannot bill into one arm's window.
    x_buf.eval();
    w_buf.eval();
    x_win.eval();
    w_win.eval();
    x_str2.eval();
    w_str2.eval();
    x_dense.eval();
    w_dense.eval();
    x_str2_dense.eval();
    w_str2_dense.eval();
    array want = conv_transpose2d(x_dense, w_dense, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, cpu);
    auto want_v = flat(want, cpu);
    array want2 = conv_transpose2d(x_str2_dense, w_str2_dense, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, cpu);
    auto want2_v = flat(want2, cpu);
    auto dispatches_of = [&](const array& x, const array& w) {
      const uint64_t d0 =
          omarchy::trace::counters().vk_compute_dispatches.load();
      array got = conv_transpose2d(x, w, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, gpu);
      auto got_v = flat(got, gpu);
      const uint64_t d1 =
          omarchy::trace::counters().vk_compute_dispatches.load();
      return std::make_pair(got_v, d1 - d0);
    };
    // Dense fp16 control of the same shape: OLA engages, so its live
    // dispatch count differs from the kill-switch arm.
    auto dense_live = dispatches_of(x_dense, w_dense);
    setenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA", "1", 1);
    auto dense_fb = dispatches_of(x_dense, w_dense);
    unsetenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA");
    CHECK_MESSAGE(
        dense_live.second != dense_fb.second,
        "dense fp16 conv_transpose2d control must engage the OLA route "
        "(live dispatches ", dense_live.second, " vs kill-switch ", dense_fb.second, ")");
    struct Scenario {
      const char* name;
      const array& x;
      const array& w;
      int n_strided;
      const std::vector<float>& want;
    };
    std::vector<Scenario> scenarios{
        {"x-window + dense-w", x_win, w_dense, 1, want_v},
        {"dense-x + w-window", x_dense, w_win, 1, want_v},
        {"x-window + w-window", x_win, w_win, 2, want_v},
        {"x-stride2 + w-stride2-dense", x_str2, w_str2_dense, 1, want2_v},
    };
    for (const auto& sc : scenarios) {
      auto got = dispatches_of(sc.x, sc.w);
      auto& got_v = got.first;
      CHECK_EQ(got_v.size(), sc.want.size());
      double max_err = 0.0;
      for (size_t i = 0; i < sc.want.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::abs(got_v[i] - sc.want[i])));
      }
      CHECK_MESSAGE(max_err < 1e-3, sc.name, ": strided conv_transpose2d max_err ", max_err);
      setenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA", "1", 1);
      auto fb = dispatches_of(sc.x, sc.w);
      unsetenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA");
      CHECK_MESSAGE(
          got.second != fb.second,
          sc.name, ": strided fp16 conv_transpose2d materializes dense and "
          "engages the OLA route (live dispatches ", got.second,
          " vs kill-switch ", fb.second, ")");
      CHECK_MESSAGE(
          got.second == dense_live.second + sc.n_strided,
          sc.name, ": strided fp16 conv_transpose2d must cost exactly one "
          "materialize dispatch per strided operand over the dense control "
          "(live ", got.second, " vs dense ", dense_live.second,
          " + ", sc.n_strided, ")");
    }
    // Genuinely inadmissible: groups=2 fails the OLA gate's groups==1
    // term no matter the layout, so the live dispatch count must equal
    // the kill-switch arm.
    {
      const int ci_g = ci / 2;
      std::vector<float> x4d(H * W * ci);
      for (auto& v : x4d) v = dist(rng);
      std::vector<float> wgd(co * kh * kw * ci_g);
      for (auto& v : wgd) v = 0.1f * dist(rng);
      array w_g = astype(
          array(wgd.begin(), Shape{co, kh, kw, ci_g}, float32), float16, cpu);
      array x4 = astype(
          array(x4d.begin(), Shape{1, H, W, ci}, float32), float16, cpu);
      x4.eval();
      w_g.eval();
      auto group_of = [&](const char* env) -> std::pair<std::vector<float>, uint64_t> {
        if (env != nullptr) {
          setenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA", "1", 1);
        } else {
          unsetenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA");
        }
        const uint64_t d0 =
            omarchy::trace::counters().vk_compute_dispatches.load();
        array got = conv_transpose2d(x4, w_g, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 2, gpu);
        auto got_v = flat(got, gpu);
        const uint64_t d1 =
            omarchy::trace::counters().vk_compute_dispatches.load();
        unsetenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA");
        return {got_v, d1 - d0};
      };
      auto live = group_of(nullptr);
      auto fb = group_of("1");
      CHECK_MESSAGE(
          live.second == fb.second,
          "groups=2 fp16 conv_transpose2d must keep the fallback route "
          "(live dispatches ", live.second, " vs kill-switch ", fb.second, ")");
      array want_g = conv_transpose2d(x4, w_g, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 2, cpu);
      auto want_gv = flat(want_g, cpu);
      CHECK_EQ(live.first.size(), want_gv.size());
      double max_err = 0.0;
      for (size_t i = 0; i < want_gv.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::abs(live.first[i] - want_gv[i])));
      }
      CHECK_MESSAGE(max_err < 1e-3, "groups=2 conv_transpose2d max_err ", max_err);
    }
  }

  // Kill switch agrees with OLA route (f16 — the only dtype the route
  // takes; see the overflow-regression case below).
  {
    std::vector<float> xd(2 * 6 * 6 * 8);
    std::vector<float> wd(12 * 4 * 4 * 8);
    for (auto& v : xd) v = 0.2f * dist(rng);
    for (auto& v : wd) v = 0.2f * dist(rng);
    array x = astype(
        array(xd.begin(), Shape{2, 6, 6, 8}, float32), float16, cpu);
    array w = astype(
        array(wd.begin(), Shape{12, 4, 4, 8}, float32), float16, cpu);
    x.eval();
    w.eval();
    const uint64_t d_before =
        omarchy::trace::counters().vk_compute_dispatches.load();
    array ola_out = conv_transpose2d(x, w, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, gpu);
    auto ola_v = flat(ola_out, gpu);
    const uint64_t d_after_ola =
        omarchy::trace::counters().vk_compute_dispatches.load();
    setenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA", "1", 1);
    array fb_out = conv_transpose2d(x, w, {2, 2}, {1, 1}, {1, 1}, {0, 0}, 1, gpu);
    auto fb_v = flat(fb_out, gpu);
    unsetenv("MLX_OMARCHY_NO_CONV_TRANSPOSE2D_OLA");
    const uint64_t d_after_fb =
        omarchy::trace::counters().vk_compute_dispatches.load();
    CHECK_EQ(ola_v.size(), fb_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < ola_v.size(); ++i) {
      max_err = std::max(max_err, static_cast<double>(std::abs(ola_v[i] - fb_v[i])));
    }
    CHECK_MESSAGE(max_err < 1e-3, "conv_transpose2d OLA vs fallback max_err ", max_err);
    CHECK_MESSAGE(
        d_after_ola - d_before != d_after_fb - d_after_ola,
        "conv_transpose2d OLA route did not engage for f16 (dispatches ",
        d_after_ola - d_before, " vs ", d_after_fb - d_after_ola, ")");
  }
}

TEST_CASE("dilated overlap-add matches scalar scatter with clipped and empty cells") {
  if (!compute_available()) {
    return;
  }
  const auto gpu = new_stream(Device::gpu);
  constexpr int h = 3, w = 5, kh = 5, kw = 7, dh = 2, dw = 4, ph = 1, pw = 3;
  std::vector<float> input(h * w), weights(kh * kw);
  for (int i = 0; i < h * w; ++i) {
    input[i] = static_cast<float>(i % 7 - 2);
  }
  for (int i = 0; i < kh * kw; ++i) {
    weights[i] = static_cast<float>(i % 9 - 4);
  }
  const array x(input.begin(), {1, h, w, 1}, float16);
  const array kernel(weights.begin(), {1, kh, kw, 1}, float16);
  for (auto [sh, sw] : {std::pair{4, 8}, std::pair{3, 6}}) {
    const int oh = (h - 1) * sh - 2 * ph + (kh - 1) * dh + 1;
    const int ow = (w - 1) * sw - 2 * pw + (kw - 1) * dw + 1;
    std::vector<float> expected(oh * ow);
    for (int ih = 0; ih < h; ++ih) {
      for (int iw = 0; iw < w; ++iw) {
        for (int j = 0; j < kh; ++j) {
          const int row = ih * sh + j * dh - ph;
          for (int i = 0; i < kw; ++i) {
            const int col = iw * sw + i * dw - pw;
            if (row >= 0 && row < oh && col >= 0 && col < ow) {
              expected[row * ow + col] += input[ih * w + iw] * weights[j * kw + i];
            }
          }
        }
      }
    }
    const auto out = conv_transpose2d(
        x, kernel, {sh, sw}, {ph, pw}, {dh, dw}, {0, 0}, 1, gpu);
    REQUIRE(out.shape() == Shape{1, oh, ow, 1});
    CHECK(flat(out, gpu) == expected);
  }
}

// Review-regression pin: on f32/bf16 inputs a single (tap, channel) dot can
// reach +/-3.4e38 and overflow the f32 Y scratch even when the direct
// kernel's flat tap-by-channel accumulation stays finite after
// cancellation — products {-1e38, -1e38} then {2e38, 2e38} sum to a finite
// 2e38 in flat order but leave +Inf in Y. Only f16 (|product| <= 65504^2)
// runs the OLA decomposition; f32/bf16 keep the old route.
TEST_CASE("conv_transpose2d ola keeps overflow-capable dtypes on the old route") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = new_stream(Device::gpu);
  Stream cpu = new_stream(Device::cpu);

  // Two taps land on out[ph=2]: H_in=2, Kh=3, stride 2 maps (th=0,kh=0)
  // and (th=1,kh=2) onto it.
  //   tap A products: 1e19 * -1e19 = -1e38 over 2 channels -> dot -2e38
  //   tap B products: 1e19 *  2e19 =  2e38 over 2 channels -> dot +4e38
  // Flat order: -1e38 -1e38 +2e38 +2e38 = 2e38 (finite).
  // Per-tap scratch: tap B's dot alone is +4e38 = +Inf in f32.
  const std::vector<float> xd{1e19f, 1e19f, 1e19f, 1e19f};
  const std::vector<float> wd{-1e19f, -1e19f, 0.0f, 0.0f, 2e19f, 2e19f};
  for (const Dtype dt : {float32, bfloat16}) {
    array x = astype(array(xd.begin(), Shape{1, 2, 1, 2}, float32), dt, cpu);
    array w = astype(array(wd.begin(), Shape{1, 3, 1, 2}, float32), dt, cpu);
    x.eval();
    w.eval();
    array got = conv_transpose2d(x, w, {2, 1}, {0, 0}, {1, 1}, {0, 0}, 1, gpu);
    auto got_v = flat(got, gpu);
    REQUIRE_EQ(got_v.size(), 5u);
    CHECK_MESSAGE(
        std::isfinite(got_v[2]),
        "conv_transpose2d left +Inf in the overlap-add scratch");
    CHECK_MESSAGE(
        std::abs(got_v[2] - 2e38f) / 2e38f < 5e-2,
        "conv_transpose2d finite result ", got_v[2], " far from 2e38");
  }
}
