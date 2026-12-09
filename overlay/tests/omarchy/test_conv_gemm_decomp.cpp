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
  // The OLA route reads x and w as dense row-major, so a strided view of a
  // larger buffer must either pass the row_contiguous gate or fall back to
  // the direct route; either way the result must match the CPU reference.
  // Before the row-contiguity gate (issue in PR 1947 review) the route read
  // the whole backing buffer flat and returned wrong values.
  std::mt19937 rng(1947);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int L_buf = 48, ci = 8, co = 12, k = 4, stride = 2, pad = 1;
  const int L = 16;
  std::vector<float> xd(L_buf * ci);
  std::vector<float> wd(co * k * ci);
  for (auto& v : xd) v = dist(rng);
  for (auto& v : wd) v = 0.1f * dist(rng);
  array x_buf(xd.begin(), Shape{1, L_buf, ci}, float32);
  array w(wd.begin(), Shape{co, k, ci}, float32);
  // Offsets keep the view non-row-contiguous for its own shape but readable
  // via checked_item_offset.
  for (int off : {4, 12}) {
    array x_view = slice(x_buf, {0, off, 0}, {1, off + L, ci}, Stream(gpu));
    array got = conv_transpose1d(
        x_view, w, stride, pad, /*dilation=*/1, /*output_padding=*/0,
        /*groups=*/1, Stream(gpu));
    array x_dense = slice(x_buf, {0, off, 0}, {1, off + L, ci}, Stream(cpu));
    array want = conv_transpose1d(
        x_dense, w, stride, pad, /*dilation=*/1, /*output_padding=*/0,
        /*groups=*/1, Stream(cpu));
    auto got_v = flat(got, Stream(gpu));
    auto want_v = flat(want, Stream(cpu));
    CHECK_EQ(got_v.size(), want_v.size());
    double max_err = 0.0;
    for (size_t i = 0; i < want_v.size(); ++i) {
      max_err = std::max(max_err, static_cast<double>(std::abs(got_v[i] - want_v[i])));
    }
    CHECK_MESSAGE(max_err < 1e-3, "strided-view conv_transpose1d max_err ", max_err, " at offset ", off);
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
