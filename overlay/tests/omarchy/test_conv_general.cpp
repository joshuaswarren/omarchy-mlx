// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// General Convolution gate for groups, transposed convolutions, input
// dilation, and 1-D convolutions. Value tests against an explicit
// nested-loop reference in double precision that encodes the upstream
// .work/mlx/mlx/backend/cpu/conv.cpp slow_conv semantics rather than
// mirroring this backend's kernel assumptions. Every remaining
// unsupported combination refuses by a name that identifies the
// specific combination.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/conv_im2col_plan.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

// setenv override that restores on scope exit: the conv op is lazy, so
// the cap is read during check_close's eval — after the setting site —
// and a REQUIRE abort between them would otherwise leak the override
// into later cases.
struct ScopedEnv {
  const char* name;
  ScopedEnv(const char* key, const char* value) : name(key) {
    setenv(key, value, 1);
  }
  ~ScopedEnv() {
    unsetenv(name);
  }
};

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

void sync_stream(const Stream& stream) {
  mlx::core::synchronize(stream);
}

void check_close(
    array value,
    const std::vector<double>& expected,
    const Stream& stream,
    double epsilon) {
  value.eval();
  sync_stream(stream);
  REQUIRE_EQ(value.size(), expected.size());
  const float* values = value.data<float>();
  for (size_t index = 0; index < expected.size(); ++index) {
    const double margin = epsilon * std::max(1.0, std::fabs(expected[index]));
    CHECK(std::fabs(values[index] - expected[index]) <= margin);
  }
}


// General host reference. Encodes the upstream slow_conv_2D rules:
// out[n, oh, ow, o] sums in[n, ih, iw, c] * wt[o, kh, kw, cpg] for
// cpg channels of group g = o / (O/groups), with
//   ih = oh * sh - plo_h + flip ? (kh - 1 - ky) : ky) * kdh
// and the matching column rule. Taps outside the input-dilated
// extent or not aligned to the input-dilation grid contribute zero.
// Input/weight are NHWC and O(kH kW Cpg) row-major; one float per
// channel of the ungrouped total is in the input last axis. Double
// accumulation matches the kernel's float32 accumulator precision
// while exposing any rounding error in the half-precision paths.
struct Conv2DSpec {
  int stride_h = 1;
  int stride_w = 1;
  int pad_lo_h = 0;
  int pad_lo_w = 0;
  int pad_hi_h = 0;
  int pad_hi_w = 0;
  int kernel_dilation_h = 1;
  int kernel_dilation_w = 1;
  int input_dilation_h = 1;
  int input_dilation_w = 1;
  int groups = 1;
  bool flip = false;
};

std::vector<double> host_conv2d_general(
    const std::vector<float>& input,
    const std::vector<float>& weight,
    const Shape& in_shape,
    const Shape& wt_shape,
    const Conv2DSpec& spec) {
  const int n = in_shape[0];
  const int ih_n = in_shape[1];
  const int iw_n = in_shape[2];
  const int o = wt_shape[0];
  const int kh = wt_shape[1];
  const int kw = wt_shape[2];
  const int cpg = wt_shape[3];
  const int groups = spec.groups;
  const int c_total = groups * cpg;
  // Dilated input extent per upstream conv_out_axis_size:
  //   ih_ext = 1 + idil * (in - 1)
  //   oh = (ih_ext + pad_lo + pad_hi - (1 + kdil*(kh-1))) / stride + 1
  const long long ih_ext =
      1LL + (long long)spec.input_dilation_h * (ih_n - 1);
  const long long iw_ext =
      1LL + (long long)spec.input_dilation_w * (iw_n - 1);
  const long long kd_h =
      1LL + (long long)spec.kernel_dilation_h * (kh - 1);
  const long long kd_w =
      1LL + (long long)spec.kernel_dilation_w * (kw - 1);
  const long long oh = (ih_ext + spec.pad_lo_h + spec.pad_hi_h - kd_h) /
          spec.stride_h +
      1;
  const long long ow = (iw_ext + spec.pad_lo_w + spec.pad_hi_w - kd_w) /
          spec.stride_w +
      1;
  const int o_per_group = o / groups;
  std::vector<double> output(n * oh * ow * o, 0.0);
  for (int batch = 0; batch < n; ++batch) {
    for (long long out_row = 0; out_row < oh; ++out_row) {
      for (long long out_col = 0; out_col < ow; ++out_col) {
        for (int out_channel = 0; out_channel < o; ++out_channel) {
          const int group = out_channel / o_per_group;
          double acc = 0.0;
          for (int ky = 0; ky < kh; ++ky) {
            const int ky_eff = spec.flip ? (kh - 1 - ky) : ky;
            const long long ih =
                out_row * spec.stride_h - spec.pad_lo_h +
                (long long)ky_eff * spec.kernel_dilation_h;
            if (ih < 0 || ih >= ih_ext) {
              continue;
            }
            if (ih % spec.input_dilation_h != 0) {
              continue;
            }
            const long long row = ih / spec.input_dilation_h;
            for (int kx = 0; kx < kw; ++kx) {
              const int kx_eff = spec.flip ? (kw - 1 - kx) : kx;
              const long long iw =
                  out_col * spec.stride_w - spec.pad_lo_w +
                  (long long)kx_eff * spec.kernel_dilation_w;
              if (iw < 0 || iw >= iw_ext) {
                continue;
              }
              if (iw % spec.input_dilation_w != 0) {
                continue;
              }
              const long long col = iw / spec.input_dilation_w;
              const size_t in_base = ((size_t)batch * ih_n + (size_t)row) *
                      iw_n * c_total +
                  (size_t)col * c_total;
              const size_t wt_base = ((size_t)out_channel * kh + (size_t)ky) *
                      kw * cpg +
                  (size_t)kx * cpg;
              for (int channel = 0; channel < cpg; ++channel) {
                acc +=
                    (double)input[in_base + group * cpg + channel] *
                    (double)weight[wt_base + channel];
              }
            }
          }
          output[((size_t)((batch * oh + out_row) * ow + out_col) * o) +
              out_channel] = acc;
        }
      }
    }
  }
  return output;
}

// Wrap a 1D shape pair (input [N, W, C], weight [O, kW, Cpg]) as a
// 2D shape with extent-one height. The kernel packs 1D exactly this
// way and the reference must agree.
std::vector<double> host_conv1d_general(
    const std::vector<float>& input,
    const std::vector<float>& weight,
    const Shape& in_shape,
    const Shape& wt_shape,
    int stride,
    int pad_lo,
    int pad_hi,
    int kernel_dilation,
    int input_dilation,
    int groups,
    bool flip) {
  Conv2DSpec spec;
  spec.stride_h = 1;
  spec.stride_w = stride;
  spec.pad_lo_h = 0;
  spec.pad_lo_w = pad_lo;
  spec.pad_hi_h = 0;
  spec.pad_hi_w = pad_hi;
  spec.kernel_dilation_h = 1;
  spec.kernel_dilation_w = kernel_dilation;
  spec.input_dilation_h = 1;
  spec.input_dilation_w = input_dilation;
  spec.groups = groups;
  spec.flip = flip;
  Shape in2d{in_shape[0], 1, in_shape[1], in_shape[2]};
  Shape wt2d{wt_shape[0], 1, wt_shape[1], wt_shape[2]};
  return host_conv2d_general(input, weight, in2d, wt2d, spec);
}

// Compute the padding_lo/hi that conv_transpose_general in upstream
// ops.cpp would derive from the public parameters, then build the
// matching Conv2DSpec. Copied line-for-line from
// .work/mlx/mlx/ops.cpp conv_transpose_general.
std::pair<Conv2DSpec, Shape> transpose2d_to_conv_spec(
    const Shape& in_shape,
    const Shape& wt_shape,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int kernel_dilation_h,
    int kernel_dilation_w,
    int output_padding_h,
    int output_padding_w,
    int groups) {
  Conv2DSpec spec;
  spec.groups = groups;
  spec.stride_h = 1;
  spec.stride_w = 1;
  spec.kernel_dilation_h = kernel_dilation_h;
  spec.kernel_dilation_w = kernel_dilation_w;
  spec.input_dilation_h = stride_h;
  spec.input_dilation_w = stride_w;
  spec.flip = true;
  const long long wt_h_ext =
      1LL + (long long)kernel_dilation_h * (wt_shape[1] - 1);
  const long long wt_w_ext =
      1LL + (long long)kernel_dilation_w * (wt_shape[2] - 1);
  spec.pad_lo_h = (int)(wt_h_ext - pad_h - 1);
  spec.pad_lo_w = (int)(wt_w_ext - pad_w - 1);
  const long long conv_h_out =
      (long long)(in_shape[1] - 1) * stride_h - 2LL * pad_h +
      (long long)kernel_dilation_h * (wt_shape[1] - 1) + 1LL;
  const long long conv_w_out =
      (long long)(in_shape[2] - 1) * stride_w - 2LL * pad_w +
      (long long)kernel_dilation_w * (wt_shape[2] - 1) + 1LL;
  // The real conv_general output size is conv_out + output_padding:
  // expanding id + plo + phi - kd + 1 algebraically reduces to
  // (in-1)*stride - 2*pad + kdil*(k-1) + 1 + opad, which is also the
  // PyTorch transposed-conv rule. The conv_out intermediate alone
  // misses the opad term.
  const long long out_h_expected = conv_h_out + output_padding_h;
  const long long out_w_expected = conv_w_out + output_padding_w;
  spec.pad_hi_h = (int)(conv_h_out - (1LL + (long long)stride_h * (in_shape[1] - 1)) + pad_h + output_padding_h);
  spec.pad_hi_w = (int)(conv_w_out - (1LL + (long long)stride_w * (in_shape[2] - 1)) + pad_w + output_padding_w);
  Shape expected_out_shape{
      in_shape[0],
      (int)out_h_expected,
      (int)out_w_expected,
      wt_shape[0]};
  return {spec, expected_out_shape};
}

std::pair<Conv2DSpec, Shape> transpose1d_to_conv_spec(
    const Shape& in_shape,
    const Shape& wt_shape,
    int stride,
    int pad,
    int kernel_dilation,
    int output_padding,
    int groups) {
  auto wrapped = transpose2d_to_conv_spec(
      Shape{in_shape[0], 1, in_shape[1], in_shape[2]},
      Shape{wt_shape[0], 1, wt_shape[1], wt_shape[2]},
      /*stride_h=*/1,
      stride,
      /*pad_h=*/0,
      pad,
      /*kernel_dilation_h=*/1,
      kernel_dilation,
      /*output_padding_h=*/0,
      output_padding,
      groups);
  Shape expected_1d{in_shape[0], wrapped.second[2], wt_shape[0]};
  return {wrapped.first, expected_1d};
}


void check_ones_chunked_conv2d(
    int input_extent,
    int kernel_extent,
    int channels,
    const Stream& stream) {
  Shape in_shape{1, input_extent, input_extent, channels};
  Shape wt_shape{1, kernel_extent, kernel_extent, channels};
  std::vector<float> input(
      static_cast<size_t>(input_extent) * input_extent * channels, 1.0f);
  std::vector<float> weight(
      static_cast<size_t>(kernel_extent) * kernel_extent * channels, 1.0f);
  Conv2DSpec spec;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 1;
  spec.pad_hi_w = 1;
  auto expected =
      host_conv2d_general(input, weight, in_shape, wt_shape, spec);
  auto actual = conv2d(
      array(input.begin(), in_shape, float32),
      array(weight.begin(), wt_shape, float32),
      {1, 1},
      {1, 1},
      {1, 1},
      1,
      stream);
  check_close(actual, expected, stream, 1e-6);
}

} // namespace

// The im2col route processes output rows in blocks when the patch matrix
// would exceed the scratch cap. A cap of 300 bytes gives 2-row blocks on
// 27 f32 products per row; 35 rows leave a one-row last block. Strides,
// padding, and kernel dilation make every block start at a different
// spatial position, so a wrong block origin shows up as shifted rows.
TEST_CASE("[conv-im2col] row blocks match the host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(47);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 9, 13, 3};
  Shape wt_shape{5, 3, 3, 3};
  std::vector<float> in(1 * 9 * 13 * 3);
  std::vector<float> wt(5 * 3 * 3 * 3);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  Conv2DSpec spec;
  spec.stride_h = 2;
  spec.stride_w = 2;
  spec.pad_lo_h = 2;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 2;
  spec.pad_hi_w = 1;
  spec.kernel_dilation_h = 2;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  REQUIRE_EQ(expected.size() % 5, 0u);
  REQUIRE_EQ(expected.size() / 5, 35u);
  ScopedEnv cap_override("MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES", "300");
  auto actual = conv2d(
      array(in.begin(), in_shape, float32),
      array(wt.begin(), wt_shape, float32),
      {spec.stride_h, spec.stride_w},
      {spec.pad_lo_h, spec.pad_lo_w},
      {spec.kernel_dilation_h, spec.kernel_dilation_w},
      1,
      stream);
  check_close(actual, expected, stream, 1e-5);
}

// The padded GEMM route (kernel_products not a multiple of 8) holds
// three scratch blocks live: the compact gather matrix, its padded copy
// and the padded weights. The row block must be priced on all of them —
// the compact-only sizing that shipped let the live set exceed the cap
// by the padded share (wB4 finding on PR #1939). The plan uses the
// report's own numbers: BF16 [1,512,512,1] with [16,3,3,1] stride-2
// weights gives K=9, k_eff=16, O=16 and a 1 MiB cap.
TEST_CASE("[conv-im2col] padded route stays inside the scratch cap") {
  const auto plan = omarchy::conv_im2col_row_plan(
      65536, 9, 16, 16, 2, true, 1048576);
  CHECK(plan.padded);
  const int64_t live =
      static_cast<int64_t>(plan.block_rows) * (9 + 16) * 2 + 16 * 16 * 2;
  CHECK(live <= 1048576);
  // Compact-only sizing picked 58254 rows here: 1,048,572 B gather plus
  // 1,864,128 B padded plus 512 B weights = 2,913,212 B over a 1 MiB cap.
  CHECK_LT(plan.block_rows, 58254u);
  CHECK_GT(plan.block_rows, 0u);
}

TEST_CASE("[conv-im2col] padded route falls back when one row cannot fit") {
  // 512 B of padded weights plus one 50 B padded+compact row needs 562 B;
  // a 400 B cap must not still emit the padded route.
  const auto plan = omarchy::conv_im2col_row_plan(
      64, 9, 16, 16, 2, true, 400);
  CHECK_FALSE(plan.padded);
  CHECK_GT(plan.block_rows, 0u);
  // A 19 B cap with the compact route leaves room for exactly one 18 B
  // row: one row per block.
  const auto snug = omarchy::conv_im2col_row_plan(
      64, 9, 16, 16, 2, false, 19);
  CHECK_EQ(snug.block_rows, 1u);
  // A 17 B cap cannot hold even one 18 B compact row: block_rows 0 keeps
  // the conv on the direct kernel path instead of breaching the cap.
  const auto over = omarchy::conv_im2col_row_plan(
      64, 9, 16, 16, 2, false, 17);
  CHECK_EQ(over.block_rows, 0u);
  CHECK_FALSE(over.padded);
  // Same floor under a padded request: the padded weights alone do not
  // fit either, and the compact fallback is still over budget.
  const auto over_padded = omarchy::conv_im2col_row_plan(
      64, 9, 16, 16, 2, true, 17);
  CHECK_EQ(over_padded.block_rows, 0u);
  CHECK_FALSE(over_padded.padded);
}

TEST_CASE("[conv-im2col] zero-extent filter takes the direct route") {
  // kernel_products == 0 (a zero-extent weight dimension) has no gather
  // work — and without the guard the row-block division is undefined.
  const auto plan = omarchy::conv_im2col_row_plan(
      64, 0, 0, 16, 2, true, 1048576);
  CHECK_EQ(plan.block_rows, 0u);
  CHECK_FALSE(plan.padded);
  const auto compact = omarchy::conv_im2col_row_plan(
      64, 0, 0, 16, 2, false, 1048576);
  CHECK_EQ(compact.block_rows, 0u);
}

// Non-aligned K (3x3x1 = 9 products) on BF16 takes the padded im2col
// GEMM. A 1 KiB cap forces many row blocks through the strided padded
// copy, so a wrong block bound or a stale padding column shows up as
// shifted or wrong rows.
TEST_CASE("[conv-im2col] BF16 non-aligned K under a tight cap matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.storage_buffer_16bit_access ||
      !capabilities.shader_int16) {
    skip("Vulkan device lacks required BF16 storage and shader features.");
    return;
  }
  std::mt19937 rng(83);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 16, 16, 1};
  Shape wt_shape{8, 3, 3, 1};
  std::vector<float> in(1 * 16 * 16);
  std::vector<float> wt(8 * 3 * 3);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  Conv2DSpec spec;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 1;
  spec.pad_hi_w = 1;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  // The override must live past check_close: the cap is read when the
  // lazy conv evaluates, not when conv2d returns.
  ScopedEnv cap_override("MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES", "1024");
  auto actual = astype(
      conv2d(
          astype(array(in.begin(), in_shape, float32), bfloat16, stream),
          astype(array(wt.begin(), wt_shape, float32), bfloat16, stream),
          {1, 1},
          {1, 1},
          {1, 1},
          1,
          stream),
      float32,
      stream);
  // Same absolute epsilon the suite's other bf16 conv case uses.
  check_close(actual, expected, stream, 1e-1);
}

// Grouped convolutions keep the direct kernel. With more than 4096 kernel
// products per output (3 x 3 x 512 = 4608) that kernel splits each output
// into 2 chunks and reduces float32 partials in a second dispatch (flags
// 2, 4, 8); groups == 1 no longer reaches this path, so this is its only
// value test.
TEST_CASE("[conv-gaps] grouped 2-D Convolution over 4096 kernel products matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(59);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 4, 5, 1024};
  Shape wt_shape{6, 3, 3, 512};
  std::vector<float> in(static_cast<size_t>(4) * 5 * 1024);
  std::vector<float> wt(static_cast<size_t>(6) * 3 * 3 * 512);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  Conv2DSpec spec;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 1;
  spec.pad_hi_w = 1;
  spec.groups = 2;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  auto actual = conv2d(
      array(in.begin(), in_shape, float32),
      array(wt.begin(), wt_shape, float32),
      {1, 1},
      {1, 1},
      {1, 1},
      2,
      stream);
  check_close(actual, expected, stream, 1e-4);
}

TEST_CASE("[conv-gaps] grouped 2-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(31);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // groups=1, uniform padding, odd kernel: a baseline through the
  // grouped code path that does not exercise group indexing.
  {
    Shape in_shape{2, 5, 6, 3};
    Shape wt_shape{4, 3, 3, 3};
    std::vector<float> in(2 * 5 * 6 * 3);
    std::vector<float> wt(4 * 3 * 3 * 3);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    Conv2DSpec spec;
    spec.pad_lo_h = 1;
    spec.pad_lo_w = 1;
    spec.pad_hi_h = 1;
    spec.pad_hi_w = 1;
    spec.groups = 1;
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {1, 1},
        {1, 1},
        {spec.kernel_dilation_h, spec.kernel_dilation_w},
        1,
        stream);
    check_close(actual, expected, stream, 1e-5);
  }

  // groups=2 with C=4 (Cpg=2) and O=6 (O/groups=3): the per-group
  // channel loop and group offset must read the right slice.
  {
    Shape in_shape{1, 4, 4, 4};
    Shape wt_shape{6, 2, 3, 2};
    std::vector<float> in(1 * 4 * 4 * 4);
    std::vector<float> wt(6 * 2 * 3 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    Conv2DSpec spec;
    spec.stride_h = 1;
    spec.stride_w = 2;
    spec.pad_lo_h = 1;
    spec.pad_lo_w = 1;
    spec.pad_hi_h = 1;
    spec.pad_hi_w = 1;
    spec.groups = 2;
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {spec.stride_h, spec.stride_w},
        {1, 1},
        {spec.kernel_dilation_h, spec.kernel_dilation_w},
        2,
        stream);
    check_close(actual, expected, stream, 1e-5);
  }

  // Depthwise: groups == C, Cpg == 1, stride 2. MobileNet-style
  // depthwise separable block; the per-group loop becomes a channel
  // gather over the input that must not bleed into the next group.
  {
    Shape in_shape{1, 6, 8, 3};
    Shape wt_shape{3, 3, 3, 1};
    std::vector<float> in(1 * 6 * 8 * 3);
    std::vector<float> wt(3 * 3 * 3 * 1);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    Conv2DSpec spec;
    spec.stride_h = 2;
    spec.stride_w = 1;
    spec.pad_lo_h = 1;
    spec.pad_lo_w = 1;
    spec.pad_hi_h = 1;
    spec.pad_hi_w = 1;
    spec.groups = 3;
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {spec.stride_h, spec.stride_w},
        {1, 1},
        {spec.kernel_dilation_h, spec.kernel_dilation_w},
        3,
        stream);
    check_close(actual, expected, stream, 1e-5);
  }
}

TEST_CASE(
    "[conv-gaps] large-filter single-channel Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(1310);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  Shape in_shape{1, 181, 181, 1};
  Shape wt_shape{1, 182, 182, 1};
  std::vector<float> in(181 * 181);
  std::vector<float> wt(182 * 182);
  for (auto& value : in) {
    value = dist(rng);
  }
  for (auto& value : wt) {
    value = dist(rng);
  }
  Conv2DSpec spec;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 1;
  spec.pad_hi_w = 1;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  auto actual = conv2d(
      array(in.begin(), in_shape, float32),
      array(wt.begin(), wt_shape, float32),
      {1, 1},
      {1, 1},
      {1, 1},
      1,
      stream);
  check_close(actual, expected, stream, 1e-3);
}


TEST_CASE("[conv-gaps] convolution chunks channel products") {
  if (!compute_available()) {
    return;
  }
  check_ones_chunked_conv2d(55, 56, 4, gpu_stream());
}

TEST_CASE("[conv-gaps] convolution chunks more than 65536 products") {
  if (!compute_available()) {
    return;
  }
  check_ones_chunked_conv2d(128, 129, 4, gpu_stream());
}

TEST_CASE("[conv-gaps] 1-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(53);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // conv1d groups=1, odd kernel, uniform padding, batched input.
  {
    Shape in_shape{2, 7, 2};
    Shape wt_shape{3, 3, 2};
    std::vector<float> in(2 * 7 * 2);
    std::vector<float> wt(3 * 3 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    int stride = 2;
    int pad = 1;
    int kdil = 1;
    int idil = 1;
    auto expected = host_conv1d_general(
        in, wt, in_shape, wt_shape, stride, pad, pad, kdil, idil, 1, false);
    auto actual = conv1d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        stride,
        pad,
        kdil,
        1,
        stream);
    check_close(actual, expected, stream, 1e-5);
  }

  // Depthwise 1D with kernel dilation: the dilated tap must still
  // respect the input extent.
  {
    Shape in_shape{1, 9, 4};
    Shape wt_shape{4, 3, 1};
    std::vector<float> in(1 * 9 * 4);
    std::vector<float> wt(4 * 3 * 1);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    int stride = 1;
    int pad = 0;
    int kdil = 2;
    int idil = 1;
    auto expected = host_conv1d_general(
        in, wt, in_shape, wt_shape, stride, pad, pad, kdil, idil, 4, false);
    auto actual = conv1d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        stride,
        pad,
        kdil,
        4,
        stream);
    check_close(actual, expected, stream, 1e-5);
  }
}

// Transposed (flip) convolution runs the general kernel with the
// kernel stride fixed at one and the conv stride expressed as input
// dilation, exactly as upstream conv_transpose_general builds the
// primitive. The flip reverses the input walk while the weight keeps
// its stored order; every value below is checked against the
// double-precision host reference, which is the probe that actually
// distinguishes a wrong channel slice from its negation.
TEST_CASE("[conv-gaps] transposed 2-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Stride 2, kernel 2x2: the smallest transposed conv that doubles
  // spatial extent. Output shape must equal 1 + stride*(in-1).
  {
    Shape in_shape{1, 3, 3, 2};
    Shape wt_shape{2, 2, 2, 2};
    std::vector<float> in(1 * 3 * 3 * 2);
    std::vector<float> wt(2 * 2 * 2 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto [spec, expected_shape] = transpose2d_to_conv_spec(
        in_shape, wt_shape, 2, 2, 0, 0, 1, 1, 0, 0, 1);
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv_transpose2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2, 2},
        {0, 0},
        {1, 1},
        {0, 0},
        1,
        stream);
    REQUIRE_EQ(actual.shape(), expected_shape);
    check_close(actual, expected, stream, 1e-5);
  }

  // Stride 2, kernel 3x3 with padding 1 and output_padding 1: the
  // standard GAN/generative model transposed block. Pads are
  // asymmetric and the kernel is larger than the stride.
  {
    Shape in_shape{1, 4, 4, 2};
    Shape wt_shape{2, 3, 3, 2};
    std::vector<float> in(1 * 4 * 4 * 2);
    std::vector<float> wt(2 * 3 * 3 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto [spec, expected_shape] = transpose2d_to_conv_spec(
        in_shape, wt_shape, 2, 2, 1, 1, 1, 1, 1, 1, 1);
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv_transpose2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2, 2},
        {1, 1},
        {1, 1},
        {1, 1},
        1,
        stream);
    REQUIRE_EQ(actual.shape(), expected_shape);
    check_close(actual, expected, stream, 1e-5);
  }

  // Combined transposed + kernel dilation: dilation 2 doubles the
  // effective kernel extent in the transposed path. Off-by-one in
  // output shape here is the classic transposed-conv bug.
  {
    Shape in_shape{1, 2, 2, 2};
    Shape wt_shape{2, 2, 2, 2};
    std::vector<float> in(1 * 2 * 2 * 2);
    std::vector<float> wt(2 * 2 * 2 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto [spec, expected_shape] = transpose2d_to_conv_spec(
        in_shape, wt_shape, 1, 1, 0, 0, 2, 2, 1, 1, 1);
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv_transpose2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {1, 1},
        {0, 0},
        {2, 2},
        {1, 1},
        1,
        stream);
    REQUIRE_EQ(actual.shape(), expected_shape);
    check_close(actual, expected, stream, 1e-5);
  }

  // Grouped transposed: groups=2 exercises the group channel slice
  // under flip plus input dilation - the combination the retired
  // one-hot probe distrusted.
  {
    Shape in_shape{1, 3, 3, 4};
    Shape wt_shape{4, 2, 2, 2};
    std::vector<float> in(1 * 3 * 3 * 4);
    std::vector<float> wt(4 * 2 * 2 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto [spec, expected_shape] = transpose2d_to_conv_spec(
        in_shape, wt_shape, 2, 2, 0, 0, 1, 1, 0, 0, 2);
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv_transpose2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2, 2},
        {0, 0},
        {1, 1},
        {0, 0},
        2,
        stream);
    REQUIRE_EQ(actual.shape(), expected_shape);
    check_close(actual, expected, stream, 1e-5);
  }
}

TEST_CASE("[conv-gaps] transposed 1-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(149);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 5, 3};
  Shape wt_shape{3, 3, 3};
  std::vector<float> in(1 * 5 * 3);
  std::vector<float> wt(3 * 3 * 3);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  int stride = 2;
  int pad = 1;
  int kdil = 1;
  int opad = 1;
  auto [spec, expected_shape] = transpose1d_to_conv_spec(
      in_shape, wt_shape, stride, pad, kdil, opad, 1);
  auto expected = host_conv1d_general(
      in,
      wt,
      in_shape,
      wt_shape,
      /*stride=*/1,
      spec.pad_lo_w,
      spec.pad_hi_w,
      kdil,
      stride,
      1,
      /*flip=*/true);
  auto actual = conv_transpose1d(
      array(in.begin(), in_shape, float32),
      array(wt.begin(), wt_shape, float32),
      stride,
      pad,
      kdil,
      opad,
      1,
      stream);
  REQUIRE_EQ(actual.shape(), expected_shape);
  check_close(actual, expected, stream, 1e-5);
}

TEST_CASE("[conv-gaps] input-dilated 2-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(167);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 5, 5, 2};
  Shape wt_shape{2, 2, 2, 2};
  std::vector<float> in(1 * 5 * 5 * 2);
  std::vector<float> wt(2 * 2 * 2 * 2);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  // Direct input dilation (not via conv_transpose): a holey grid
  // upsampled then convolved. The kernel must skip non-aligned taps
  // rather than read the dilated index by integer division alone.
  int idil_h = 2;
  int idil_w = 3;
  int stride_h = 2;
  int stride_w = 1;
  int pad_lo_h = 1;
  int pad_lo_w = 0;
  int pad_hi_h = 0;
  int pad_hi_w = 1;
  int kdil_h = 1;
  int kdil_w = 1;
  Conv2DSpec spec;
  spec.input_dilation_h = idil_h;
  spec.input_dilation_w = idil_w;
  spec.stride_h = stride_h;
  spec.stride_w = stride_w;
  spec.pad_lo_h = pad_lo_h;
  spec.pad_lo_w = pad_lo_w;
  spec.pad_hi_h = pad_hi_h;
  spec.pad_hi_w = pad_hi_w;
  spec.kernel_dilation_h = kdil_h;
  spec.kernel_dilation_w = kdil_w;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  auto actual = conv_general(
      array(in.begin(), in_shape, float32),
      array(wt.begin(), wt_shape, float32),
      {stride_h, stride_w},
      {pad_lo_h, pad_lo_w},
      {pad_hi_h, pad_hi_w},
      {kdil_h, kdil_w},
      {idil_h, idil_w},
      /*groups=*/1,
      /*flip=*/false,
      stream);
  check_close(actual, expected, stream, 1e-5);
}

TEST_CASE(
    "[conv-gaps] flipped strided input-dilated Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(181);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 4, 4, 2};
  Shape wt_shape{3, 2, 3, 2};
  std::vector<float> in(1 * 4 * 4 * 2);
  std::vector<float> wt(3 * 2 * 3 * 2);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  Conv2DSpec spec;
  spec.stride_h = 2;
  spec.stride_w = 3;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 2;
  spec.pad_hi_h = 2;
  spec.pad_hi_w = 1;
  spec.kernel_dilation_h = 3;
  spec.kernel_dilation_w = 1;
  spec.input_dilation_h = 2;
  spec.input_dilation_w = 5;
  spec.flip = true;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  auto actual = conv_general(
      array(in.begin(), in_shape, float32),
      array(wt.begin(), wt_shape, float32),
      {spec.stride_h, spec.stride_w},
      {spec.pad_lo_h, spec.pad_lo_w},
      {spec.pad_hi_h, spec.pad_hi_w},
      {spec.kernel_dilation_h, spec.kernel_dilation_w},
      {spec.input_dilation_h, spec.input_dilation_w},
      /*groups=*/1,
      spec.flip,
      stream);
  check_close(actual, expected, stream, 1e-5);
}

TEST_CASE(
    "[conv-gaps] FP16 grouped 2-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_float16 ||
      !capabilities.storage_buffer_16bit_access) {
    skip("Vulkan device lacks required FP16 shader and storage features.");
    return;
  }
  std::mt19937 rng(211);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 4, 4, 4};
  Shape wt_shape{4, 2, 2, 2};
  std::vector<float> in(1 * 4 * 4 * 4);
  std::vector<float> wt(4 * 2 * 2 * 2);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  Conv2DSpec spec;
  spec.stride_w = 2;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 1;
  spec.pad_hi_w = 1;
  spec.groups = 2;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  auto actual = astype(
      conv2d(
          astype(array(in.begin(), in_shape, float32), float16, stream),
          astype(array(wt.begin(), wt_shape, float32), float16, stream),
          {1, 2},
          {1, 1},
          {1, 1},
          2,
          stream),
      float32,
      stream);
  check_close(actual, expected, stream, 1e-2);
}

TEST_CASE("[conv-gaps] BF16 grouped 2-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.storage_buffer_16bit_access ||
      !capabilities.shader_int16) {
    skip("Vulkan device lacks required BF16 storage and shader features.");
    return;
  }
  std::mt19937 rng(229);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Shape in_shape{1, 4, 4, 4};
  Shape wt_shape{4, 2, 2, 2};
  std::vector<float> in(1 * 4 * 4 * 4);
  std::vector<float> wt(4 * 2 * 2 * 2);
  for (auto& v : in) {
    v = dist(rng);
  }
  for (auto& v : wt) {
    v = dist(rng);
  }
  Conv2DSpec spec;
  spec.pad_lo_h = 1;
  spec.pad_lo_w = 1;
  spec.pad_hi_h = 1;
  spec.pad_hi_w = 1;
  spec.groups = 2;
  auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
  auto actual = astype(
      conv2d(
          astype(array(in.begin(), in_shape, float32), bfloat16, stream),
          astype(array(wt.begin(), wt_shape, float32), bfloat16, stream),
          {1, 1},
          {1, 1},
          {1, 1},
          2,
          stream),
      float32,
      stream);
  // 3x3 kernel, 2 channels per group, ~9 products summed: bf16 mantissa
  // is 8 bits and rounding accumulates; an absolute epsilon of 0.05
  // matches the tolerance other bf16 paths in this suite use.
  check_close(actual, expected, stream, 1e-1);
}

// General 3-D host reference: the upstream slow_conv rules extended
// with a depth axis over channels-last [N, D, H, W, C] input and
// [O, kD, kH, kW, Cpg] weight.
std::vector<double> host_conv3d_general(
    const std::vector<float>& input,
    const std::vector<float>& weight,
    const Shape& in_shape,
    const Shape& wt_shape,
    const std::tuple<int, int, int>& stride,
    const std::tuple<int, int, int>& pad_lo,
    const std::tuple<int, int, int>& pad_hi,
    const std::tuple<int, int, int>& kernel_dilation,
    const std::tuple<int, int, int>& input_dilation,
    int groups,
    bool flip) {
  const int n = in_shape[0];
  const int id_n = in_shape[1];
  const int ih_n = in_shape[2];
  const int iw_n = in_shape[3];
  const int o = wt_shape[0];
  const int kd_n = wt_shape[1];
  const int kh_n = wt_shape[2];
  const int kw_n = wt_shape[3];
  const int cpg = wt_shape[4];
  const int c_total = groups * cpg;
  const auto extent = [](int size, int dil) {
    return 1LL + (long long)dil * (size - 1);
  };
  const long long id_ext = extent(id_n, std::get<0>(input_dilation));
  const long long ih_ext = extent(ih_n, std::get<1>(input_dilation));
  const long long iw_ext = extent(iw_n, std::get<2>(input_dilation));
  const long long kd_ext = extent(kd_n, std::get<0>(kernel_dilation));
  const long long kh_ext = extent(kh_n, std::get<1>(kernel_dilation));
  const long long kw_ext = extent(kw_n, std::get<2>(kernel_dilation));
  const long long od = (id_ext + std::get<0>(pad_lo) + std::get<0>(pad_hi) -
                        kd_ext) / std::get<0>(stride) + 1;
  const long long oh = (ih_ext + std::get<1>(pad_lo) + std::get<1>(pad_hi) -
                        kh_ext) / std::get<1>(stride) + 1;
  const long long ow = (iw_ext + std::get<2>(pad_lo) + std::get<2>(pad_hi) -
                        kw_ext) / std::get<2>(stride) + 1;
  const int o_per_group = o / groups;
  std::vector<double> output(n * od * oh * ow * o, 0.0);
  for (int batch = 0; batch < n; ++batch) {
    for (long long out_d = 0; out_d < od; ++out_d) {
      for (long long out_row = 0; out_row < oh; ++out_row) {
        for (long long out_col = 0; out_col < ow; ++out_col) {
          for (int out_channel = 0; out_channel < o; ++out_channel) {
            const int group = out_channel / o_per_group;
            double acc = 0.0;
            for (int kz = 0; kz < kd_n; ++kz) {
              const int kz_eff = flip ? (kd_n - 1 - kz) : kz;
              const long long id = out_d * std::get<0>(stride) -
                  std::get<0>(pad_lo) + kz_eff * std::get<0>(kernel_dilation);
              if (id < 0 || id >= id_ext || id % std::get<0>(input_dilation) != 0) {
                continue;
              }
              const long long tap_d = id / std::get<0>(input_dilation);
              for (int ky = 0; ky < kh_n; ++ky) {
                const int ky_eff = flip ? (kh_n - 1 - ky) : ky;
                const long long ih = out_row * std::get<1>(stride) -
                    std::get<1>(pad_lo) +
                    ky_eff * std::get<1>(kernel_dilation);
                if (ih < 0 || ih >= ih_ext ||
                    ih % std::get<1>(input_dilation) != 0) {
                  continue;
                }
                const long long tap_h = ih / std::get<1>(input_dilation);
                for (int kx = 0; kx < kw_n; ++kx) {
                  const int kx_eff = flip ? (kw_n - 1 - kx) : kx;
                  const long long iw = out_col * std::get<2>(stride) -
                      std::get<2>(pad_lo) +
                      kx_eff * std::get<2>(kernel_dilation);
                  if (iw < 0 || iw >= iw_ext ||
                      iw % std::get<2>(input_dilation) != 0) {
                    continue;
                  }
                  const long long tap_w = iw / std::get<2>(input_dilation);
                  const size_t in_base =
                      ((((size_t)batch * id_n + (size_t)tap_d) * ih_n +
                        (size_t)tap_h) * iw_n + (size_t)tap_w) * c_total;
                  const size_t wt_base =
                      ((((size_t)out_channel * kd_n + (size_t)kz) * kh_n +
                        (size_t)ky) * kw_n + (size_t)kx) * cpg;
                  for (int channel = 0; channel < cpg; ++channel) {
                    acc += (double)input[in_base + group * cpg + channel] *
                        (double)weight[wt_base + channel];
                  }
                }
              }
            }
            output[(((((size_t)batch * od + out_d) * oh + out_row) * ow +
                     out_col) * o) + out_channel] = acc;
          }
        }
      }
    }
  }
  return output;
}

// Copy of conv_transpose_general's padding derivation for 3 axes
// (.work/mlx/mlx/ops.cpp), returning the primitive-level parameters.
struct Conv3DSpec {
  std::tuple<int, int, int> stride;
  std::tuple<int, int, int> pad_lo;
  std::tuple<int, int, int> pad_hi;
  std::tuple<int, int, int> kernel_dilation;
  bool flip = true;
};

std::pair<Conv3DSpec, Shape> transpose3d_to_conv_spec(
    const Shape& in_shape,
    const Shape& wt_shape,
    std::tuple<int, int, int> stride,
    std::tuple<int, int, int> pad,
    std::tuple<int, int, int> dilation,
    std::tuple<int, int, int> output_padding,
    int groups) {
  Conv3DSpec spec;
  spec.stride = {1, 1, 1};
  spec.kernel_dilation = dilation;
  spec.flip = true;
  Shape out_shape{in_shape[0], 0, 0, 0, wt_shape[0]};
  const int stride_a[3] = {std::get<0>(stride),
                           std::get<1>(stride),
                           std::get<2>(stride)};
  const int pad_a[3] = {
      std::get<0>(pad), std::get<1>(pad), std::get<2>(pad)};
  const int dil_a[3] = {std::get<0>(dilation),
                        std::get<1>(dilation),
                        std::get<2>(dilation)};
  const int opad_a[3] = {std::get<0>(output_padding),
                         std::get<1>(output_padding),
                         std::get<2>(output_padding)};
  int pad_lo_a[3] = {0, 0, 0};
  int pad_hi_a[3] = {0, 0, 0};
  for (int axis = 0; axis < 3; ++axis) {
    const long long wt_size =
        1LL + (long long)dil_a[axis] * (wt_shape[1 + axis] - 1);
    const long long padding_lo = wt_size - pad_a[axis] - 1;
    const long long conv_output_shape =
        (long long)(in_shape[1 + axis] - 1) * stride_a[axis] -
        2LL * pad_a[axis] + (long long)dil_a[axis] * (wt_shape[1 + axis] - 1) +
        1;
    const long long out_size =
        1LL + (long long)stride_a[axis] * (in_shape[1 + axis] - 1);
    pad_lo_a[axis] = (int)padding_lo;
    pad_hi_a[axis] =
        (int)(conv_output_shape - out_size + pad_a[axis] + opad_a[axis]);
    out_shape[1 + axis] = (int)(conv_output_shape + opad_a[axis]);
  }
  spec.pad_lo = {pad_lo_a[0], pad_lo_a[1], pad_lo_a[2]};
  spec.pad_hi = {pad_hi_a[0], pad_hi_a[1], pad_hi_a[2]};
  (void)groups;
  return {spec, out_shape};
}

TEST_CASE("[conv-gaps] 3-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(283);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // Forward conv3d with stride 1 and symmetric padding: the plain
  // volume filter the retired refusal used to pin.
  {
    Shape in_shape{1, 4, 4, 4, 2};
    Shape wt_shape{2, 3, 3, 3, 2};
    std::vector<float> in(1 * 4 * 4 * 4 * 2);
    std::vector<float> wt(2 * 3 * 3 * 3 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto expected = host_conv3d_general(
        in,
        wt,
        in_shape,
        wt_shape,
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        1,
        /*flip=*/false);
    auto actual = conv3d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        std::tuple<int, int, int>(1, 1, 1),
        std::tuple<int, int, int>(1, 1, 1),
        std::tuple<int, int, int>(1, 1, 1),
        1,
        stream);
    check_close(actual, expected, stream, 1e-5);
  }

  // Strided forward conv3d with kernel dilation.
  {
    Shape in_shape{2, 5, 6, 7, 3};
    Shape wt_shape{4, 2, 2, 2, 3};
    std::vector<float> in(2 * 5 * 6 * 7 * 3);
    std::vector<float> wt(4 * 2 * 2 * 2 * 3);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto expected = host_conv3d_general(
        in,
        wt,
        in_shape,
        wt_shape,
        {2, 2, 2},
        {0, 1, 0},
        {0, 1, 0},
        {2, 1, 2},
        {1, 1, 1},
        1,
        /*flip=*/false);
    auto actual = conv3d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        std::tuple<int, int, int>(2, 2, 2),
        std::tuple<int, int, int>(0, 1, 0),
        std::tuple<int, int, int>(2, 1, 2),
        1,
        stream);
    check_close(actual, expected, stream, 1e-5);

    expected = host_conv3d_general(
        in, wt, in_shape, wt_shape,
        {2, 2, 2}, {0, 1, 0}, {0, 1, 0}, {2, 1, 2}, {2, 3, 2},
        1, false);
    actual = conv_general(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2, 2, 2}, {0, 1, 0}, {0, 1, 0}, {2, 1, 2}, {2, 3, 2},
        1, false, stream);
    check_close(actual, expected, stream, 1e-5);
  }

  // Deep-K split-K route (#12929): k_spatial = kH*kW*C = 9216 clears the
  // 8192 gate, so this groups == 1, kT = 3, unflipped conv takes the
  // kT-batched GEMM plus plane-reduce path rather than the single
  // K = kT*k_spatial im2col GEMM. Weights are scaled down so the fp32
  // accumulation-order difference stays inside a 1e-3 relative margin.
  {
    Shape in_shape{1, 3, 4, 4, 1024};
    Shape wt_shape{8, 3, 3, 3, 1024};
    std::vector<float> in(1 * 3 * 4 * 4 * 1024);
    std::vector<float> wt(8 * 3 * 3 * 3 * 1024);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng) * 0.02f;
    }
    auto expected = host_conv3d_general(
        in,
        wt,
        in_shape,
        wt_shape,
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        1,
        /*flip=*/false);
    auto actual = conv3d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        std::tuple<int, int, int>(1, 1, 1),
        std::tuple<int, int, int>(1, 1, 1),
        std::tuple<int, int, int>(1, 1, 1),
        1,
        stream);
    check_close(actual, expected, stream, 1e-3);
  }
}

TEST_CASE(
    "[conv-gaps] transposed 3-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(293);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // The upstream output_padding shape: stride 2, 1x1x1 kernel,
  // output_padding 1. Values are the upstream ops_tests expectation
  // exactly.
  {
    Shape in_shape{1, 1, 2, 2, 2};
    std::vector<float> in{1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> wt{1, 1};
    Shape wt_shape{1, 1, 1, 1, 2};
    auto actual = conv_transpose3d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        std::tuple<int, int, int>(2, 2, 2),
        std::tuple<int, int, int>(0, 0, 0),
        std::tuple<int, int, int>(1, 1, 1),
        std::tuple<int, int, int>(1, 1, 1),
        1,
        stream);
    std::vector<double> expected{
        3,    0,    7,    0,    0,    0,    0,    0,    11,   0,    15,
        0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,
        0,    0,    0,    0,    0,    0,    0,    0,    0,    0};
    check_close(actual, expected, stream, 1e-6);
  }

  // Random volume with a 2x2x2 kernel, stride 2: the transposed taps
  // walk a dilated input grid in every axis against the double host
  // reference.
  {
    Shape in_shape{1, 2, 2, 2, 2};
    Shape wt_shape{2, 2, 2, 2, 2};
    std::vector<float> in(1 * 2 * 2 * 2 * 2);
    std::vector<float> wt(2 * 2 * 2 * 2 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto [spec, expected_shape] = transpose3d_to_conv_spec(
        in_shape,
        wt_shape,
        {2, 2, 2},
        {0, 0, 0},
        {1, 1, 1},
        {0, 0, 0},
        1);
    auto expected = host_conv3d_general(
        in,
        wt,
        in_shape,
        wt_shape,
        spec.stride,
        spec.pad_lo,
        spec.pad_hi,
        spec.kernel_dilation,
        {2, 2, 2},
        1,
        spec.flip);
    auto actual = conv_transpose3d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2, 2, 2},
        {0, 0, 0},
        {1, 1, 1},
        {0, 0, 0},
        1,
        stream);
    REQUIRE_EQ(actual.shape(), expected_shape);
    check_close(actual, expected, stream, 1e-5);
  }
}

TEST_CASE(
    "grouped im2col batched GEMM matches host reference across ranks, tiling, "
    "and dtypes") {
  if (!gpu::is_available()) {
    skip("GPU unavailable");
    return;
  }
  auto stream = default_stream(Device::gpu);
  std::mt19937 rng(7021);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // 1-D grouped conv with stride, padding, and kernel dilation.
  {
    Shape in_shape{2, 19, 12};
    Shape wt_shape{16, 3, 3};
    std::vector<float> in(2 * 19 * 12);
    std::vector<float> wt(16 * 3 * 3);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto expected = host_conv1d_general(
        in, wt, in_shape, wt_shape, 2, 2, 1, 2, 1, 4, false);
    auto actual = conv_general(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2},
        {2},
        {1},
        {2},
        {1},
        4,
        false,
        stream);
    check_close(actual, expected, stream, 1e-4);
  }

  // 2-D grouped conv with multi-block row tiling (tail block smaller than
  // block_rows) and direct-kernel fallback under cap=1, across f32/f16/bf16.
  {
    Shape in_shape{2, 9, 7, 12};
    Shape wt_shape{16, 3, 3, 3};
    std::vector<float> in(2 * 9 * 7 * 12);
    std::vector<float> wt(16 * 3 * 3 * 3);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    Conv2DSpec spec;
    spec.stride_h = 1;
    spec.stride_w = 2;
    spec.pad_lo_h = 1;
    spec.pad_lo_w = 1;
    spec.pad_hi_h = 1;
    spec.pad_hi_w = 1;
    spec.groups = 4;
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    // 4 groups * (27 + 4) * 4 bytes = 496 bytes per row -> cap=2500 forces
    // block_rows=5 over 2*9*4 = 72 rows with a 2-row tail block.
    {
      ScopedEnv cap_override(
          "MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES", "2500");
      auto actual_tiled = conv_general(
          array(in.begin(), in_shape, float32),
          array(wt.begin(), wt_shape, float32),
          {1, 2},
          {1, 1},
          {1, 1},
          {1, 1},
          {1, 1},
          4,
          false,
          stream);
      actual_tiled.eval();
      check_close(actual_tiled, expected, stream, 1e-4);
    }
    {
      ScopedEnv cap_override("MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES", "1");
      auto actual_fallback = conv_general(
          array(in.begin(), in_shape, float32),
          array(wt.begin(), wt_shape, float32),
          {1, 2},
          {1, 1},
          {1, 1},
          {1, 1},
          {1, 1},
          4,
          false,
          stream);
      actual_fallback.eval();
      check_close(actual_fallback, expected, stream, 1e-4);
    }
    for (auto dt : {float16, bfloat16}) {
      auto x_dt = astype(array(in.begin(), in_shape, float32), dt, stream);
      auto w_dt = astype(array(wt.begin(), wt_shape, float32), dt, stream);
      x_dt.eval();
      w_dt.eval();
      auto actual = conv_general(
          x_dt,
          w_dt,
          {1, 2},
          {1, 1},
          {1, 1},
          {1, 1},
          {1, 1},
          4,
          false,
          stream);
      auto actual_f32 = astype(actual, float32, stream);
      actual_f32.eval();
      check_close(
          actual_f32, expected, stream, dt == float16 ? 2e-2 : 8e-2);
    }
  }

  // Transposed 2-D grouped conv (flip=true + input_dilation > 1).
  {
    Shape in_shape{2, 4, 5, 8};
    Shape wt_shape{12, 3, 3, 2};
    std::vector<float> in(2 * 4 * 5 * 8);
    std::vector<float> wt(12 * 3 * 3 * 2);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng);
    }
    auto [spec, expected_shape] = transpose2d_to_conv_spec(
        in_shape, wt_shape, 2, 2, 1, 1, 1, 1, 0, 0, 4);
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto actual = conv_transpose2d(
        array(in.begin(), in_shape, float32),
        array(wt.begin(), wt_shape, float32),
        {2, 2},
        {1, 1},
        {1, 1},
        {0, 0},
        4,
        stream);
    REQUIRE_EQ(actual.shape(), expected_shape);
    check_close(actual, expected, stream, 1e-4);
  }

  // 2-D grouped conv with kernel dilation, asymmetric padding, and a
  // non-zero weight slice offset (still row-contiguous).
  {
    Shape in_shape{2, 11, 9, 12};
    Shape wt_full_shape{24, 3, 3, 3};
    std::vector<float> in(2 * 11 * 9 * 12);
    std::vector<float> wt_full(24 * 3 * 3 * 3);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt_full) {
      v = dist(rng);
    }
    const size_t slice_start = 4 * 3 * 3 * 3;
    const size_t slice_count = 16 * 3 * 3 * 3;
    std::vector<float> wt(
        wt_full.begin() + slice_start,
        wt_full.begin() + slice_start + slice_count);
    Shape wt_shape{16, 3, 3, 3};
    Conv2DSpec spec;
    spec.stride_h = 2;
    spec.stride_w = 1;
    spec.pad_lo_h = 1;
    spec.pad_lo_w = 2;
    spec.pad_hi_h = 2;
    spec.pad_hi_w = 0;
    spec.kernel_dilation_h = 2;
    spec.kernel_dilation_w = 1;
    spec.groups = 4;
    auto expected = host_conv2d_general(in, wt, in_shape, wt_shape, spec);
    auto wt_full_arr = array(wt_full.begin(), wt_full_shape, float32);
    auto wt_slice = slice(wt_full_arr, {4, 0, 0, 0}, {20, 3, 3, 3}, stream);
    wt_slice.eval();
    auto actual = conv_general(
        array(in.begin(), in_shape, float32),
        wt_slice,
        {2, 1},
        {1, 2},
        {2, 0},
        {2, 1},
        {1, 1},
        4,
        false,
        stream);
    check_close(actual, expected, stream, 1e-4);
  }
}

TEST_CASE(
    "[conv-gaps] general depthwise 1-D Convolution routes through ConvDw2d") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(409);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  struct Dw1dCase {
    const char* name;
    int batch;
    int length;
    int channels;
    int kernel;
    int stride;
    int pad_lo;
    int pad_hi;
    int dilation;
  };
  const std::vector<Dw1dCase> cases = {
      {"causal_b1_k4", 1, 29, 32, 4, 1, 3, 0, 1},
      {"causal_b3_k7", 3, 25, 24, 7, 1, 6, 0, 1},
      {"right_pad_b2_k5", 2, 19, 16, 5, 1, 0, 4, 1},
      {"asym_pad_b2_k6", 2, 23, 20, 6, 1, 3, 1, 1},
      {"strided_s2_pad1", 2, 31, 32, 5, 2, 1, 2, 1},
      {"strided_s4_nopad", 1, 37, 16, 3, 4, 0, 0, 1},
      {"dilated_d3_causal", 2, 41, 16, 5, 1, 12, 0, 3},
      {"dilated_d9_sym", 1, 45, 24, 3, 1, 9, 9, 9},
      {"strided_dilated_asym", 2, 43, 16, 4, 2, 5, 2, 3},
      {"batched_sym_pad_k9", 3, 27, 32, 9, 1, 4, 4, 1},
  };

  const int64_t dw2d_f32 =
      static_cast<int64_t>(omarchy::ComputeKernel::ConvDw2dF32);
  const int64_t dw2d_f16 =
      static_cast<int64_t>(omarchy::ComputeKernel::ConvDw2dF16);
  const int64_t dw2d_bf16 =
      static_cast<int64_t>(omarchy::ComputeKernel::ConvDw2dBF16);

  for (const auto& c : cases) {
    INFO("case=" << c.name);
    Shape in_shape{c.batch, c.length, c.channels};
    Shape wt_shape{c.channels, c.kernel, 1};
    std::vector<float> in_data(
        static_cast<size_t>(c.batch) * c.length * c.channels);
    std::vector<float> wt_data(static_cast<size_t>(c.channels) * c.kernel);
    for (auto& v : in_data) {
      v = dist(rng);
    }
    for (auto& v : wt_data) {
      v = dist(rng);
    }

    auto expected_f32 = host_conv1d_general(
        in_data,
        wt_data,
        in_shape,
        wt_shape,
        c.stride,
        c.pad_lo,
        c.pad_hi,
        c.dilation,
        /*input_dilation=*/1,
        /*groups=*/c.channels,
        /*flip=*/false);

    array in_f32(in_data.begin(), in_shape, float32);
    array wt_f32(wt_data.begin(), wt_shape, float32);
    auto actual_f32 = conv_general(
        in_f32,
        wt_f32,
        /*stride=*/{c.stride},
        /*padding_lo=*/{c.pad_lo},
        /*padding_hi=*/{c.pad_hi},
        /*kernel_dilation=*/{c.dilation},
        /*input_dilation=*/{1},
        /*groups=*/c.channels,
        /*flip=*/false,
        stream);
    actual_f32.eval();
    sync_stream(stream);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(), dw2d_f32);
    check_close(actual_f32, expected_f32, stream, 1e-5);

    for (const auto [dtype, expected_kernel, eps] :
         std::vector<std::tuple<Dtype, int64_t, double>>{
             {float16, dw2d_f16, 2e-3}, {bfloat16, dw2d_bf16, 2e-2}}) {
      array in_lo = astype(in_f32, dtype, stream);
      array wt_lo = astype(wt_f32, dtype, stream);
      in_lo.eval();
      wt_lo.eval();
      sync_stream(stream);
      auto actual_lo = conv_general(
          in_lo,
          wt_lo,
          /*stride=*/{c.stride},
          /*padding_lo=*/{c.pad_lo},
          /*padding_hi=*/{c.pad_hi},
          /*kernel_dilation=*/{c.dilation},
          /*input_dilation=*/{1},
          /*groups=*/c.channels,
          /*flip=*/false,
          stream);
      actual_lo.eval();
      sync_stream(stream);
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          expected_kernel);
      auto ref_cpu = conv_general(
          in_lo,
          wt_lo,
          /*stride=*/{c.stride},
          /*padding_lo=*/{c.pad_lo},
          /*padding_hi=*/{c.pad_hi},
          /*kernel_dilation=*/{c.dilation},
          /*input_dilation=*/{1},
          /*groups=*/c.channels,
          /*flip=*/false,
          Device::cpu);
      ref_cpu.eval();
      auto actual_f = astype(actual_lo, float32, stream);
      auto ref_f = astype(ref_cpu, float32, Device::cpu);
      actual_f.eval();
      ref_f.eval();
      sync_stream(stream);
      REQUIRE_EQ(actual_f.size(), ref_f.size());
      const float* a_ptr = actual_f.data<float>();
      const float* r_ptr = ref_f.data<float>();
      for (size_t i = 0; i < actual_f.size(); ++i) {
        const double margin =
            eps * std::max(1.0, static_cast<double>(std::fabs(r_ptr[i])));
        CHECK(std::fabs(a_ptr[i] - r_ptr[i]) <= margin);
      }
    }
  }

  // Non-zero offset contiguous slice and non-contiguous transposed view both
  // dispatch ConvDw2dF32 and match the host reference.
  {
    Shape full_shape{3, 24, 16};
    Shape wt_shape{16, 5, 1};
    std::vector<float> full_in(3 * 24 * 16);
    std::vector<float> wt_data(16 * 5);
    for (auto& v : full_in) {
      v = dist(rng);
    }
    for (auto& v : wt_data) {
      v = dist(rng);
    }
    array full_arr(full_in.begin(), full_shape, float32);
    array wt_arr(wt_data.begin(), wt_shape, float32);

    // Offset contiguous batch slice: full_arr[1:3, :, :].
    array batch_slice = slice(full_arr, {1, 0, 0}, {3, 24, 16}, stream);
    batch_slice.eval();
    sync_stream(stream);
    std::vector<float> slice_host(
        full_in.begin() + 24 * 16, full_in.end());
    auto expected_slice = host_conv1d_general(
        slice_host,
        wt_data,
        {2, 24, 16},
        wt_shape,
        /*stride=*/2,
        /*pad_lo=*/4,
        /*pad_hi=*/0,
        /*kernel_dilation=*/2,
        /*input_dilation=*/1,
        /*groups=*/16,
        /*flip=*/false);
    auto actual_slice = conv_general(
        batch_slice,
        wt_arr,
        {2},
        {4},
        {0},
        {2},
        {1},
        16,
        false,
        stream);
    actual_slice.eval();
    sync_stream(stream);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(), dw2d_f32);
    check_close(actual_slice, expected_slice, stream, 1e-5);

    // Non-contiguous spatial slice (strided along batch/time).
    array strided_view = slice(full_arr, {0, 2, 0}, {2, 20, 16}, stream);
    auto ref_strided = conv_general(
        strided_view,
        wt_arr,
        {1},
        {4},
        {0},
        {1},
        {1},
        16,
        false,
        Device::cpu);
    auto actual_strided = conv_general(
        strided_view,
        wt_arr,
        {1},
        {4},
        {0},
        {1},
        {1},
        16,
        false,
        stream);
    actual_strided.eval();
    ref_strided.eval();
    sync_stream(stream);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(), dw2d_f32);
    REQUIRE_EQ(actual_strided.size(), ref_strided.size());
    const float* a_ptr = actual_strided.data<float>();
    const float* r_ptr = ref_strided.data<float>();
    for (size_t i = 0; i < actual_strided.size(); ++i) {
      CHECK(std::fabs(a_ptr[i] - r_ptr[i]) <= 1e-5);
    }
  }

  // Unpadded unit-stride depthwise 1-D keeps the specialized ConvDw1dF32 path;
  // flipped cases keep the transposed-conv GEMM + overlap-add route, and
  // input-dilated cases keep falling through to ConvF32.
  {
    Shape in_shape{1, 16, 8};
    Shape wt_shape{8, 4, 1};
    std::vector<float> in_data(1 * 16 * 8, 0.25f);
    std::vector<float> wt_data(8 * 4, 0.5f);
    array in_arr(in_data.begin(), in_shape, float32);
    array wt_arr(wt_data.begin(), wt_shape, float32);

    auto fast_unpadded = conv_general(
        in_arr, wt_arr, {1}, {0}, {0}, {1}, {1}, 8, false, stream);
    fast_unpadded.eval();
    sync_stream(stream);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ConvDw1dF32));

    auto flipped = conv_general(
        in_arr, wt_arr, {1}, {3}, {0}, {1}, {1}, 8, true, stream);
    flipped.eval();
    sync_stream(stream);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ConvTranspose1dOlaF32));
    auto expected_flipped = host_conv1d_general(
        in_data, wt_data, in_shape, wt_shape, 1, 3, 0, 1, 1, 8, true);
    check_close(flipped, expected_flipped, stream, 1e-5);

    auto input_dilated = conv_general(
        in_arr, wt_arr, {1}, {2}, {2}, {1}, {2}, 8, false, stream);
    input_dilated.eval();
    sync_stream(stream);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ConvF32));
    auto expected_idil = host_conv1d_general(
        in_data, wt_data, in_shape, wt_shape, 1, 2, 2, 1, 2, 8, false);
    check_close(input_dilated, expected_idil, stream, 1e-5);
  }
}

// Deep-K 3-D Convolution in half precision (#2457): the split-K route
// stores each temporal tap's partial GEMM result in the output dtype and
// reduces the kT planes with elementwise adds, so bf16/fp16 outputs take
// kT-1 extra roundings versus the single K = kT*k_spatial GEMM. Measured
// on lavapipe (2026-12-15): route vs single-GEMM both land within ~1
// output ulp of the f64 host reference (bf16 max_abs 0.0099 vs 0.0092 at
// |out| ~ 2.7; fp16 0.0018 vs 0.0016), so the epsilons below sit ~2-5x
// over the observed deltas while still catching a broken route.
TEST_CASE("[conv-gaps] BF16 deep-K 3-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.storage_buffer_16bit_access ||
      !capabilities.shader_int16) {
    skip("Vulkan device lacks required BF16 storage and shader features.");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(977);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int kT : {3, 2}) {
    Shape in_shape{1, 3, 4, 4, 1024};
    Shape wt_shape{8, kT, 3, 3, 1024};
    std::vector<float> in(1 * 3 * 4 * 4 * 1024);
    std::vector<float> wt(8 * kT * 3 * 3 * 1024);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng) * 0.02f;
    }
    auto expected = host_conv3d_general(
        in, wt, in_shape, wt_shape,
        {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
        {1, 1, 1}, {1, 1, 1}, 1, false);
    auto actual = astype(
        conv3d(
            astype(array(in.begin(), in_shape, float32), bfloat16, stream),
            astype(array(wt.begin(), wt_shape, float32), bfloat16, stream),
            std::tuple<int, int, int>(1, 1, 1),
            std::tuple<int, int, int>(1, 1, 1),
            std::tuple<int, int, int>(1, 1, 1),
            1,
            stream),
        float32,
        stream);
    check_close(actual, expected, stream, 2e-2);
  }
}

TEST_CASE("[conv-gaps] FP16 deep-K 3-D Convolution matches host reference") {
  if (!compute_available()) {
    return;
  }
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_float16) {
    skip("Vulkan device lacks required FP16 shader features.");
    return;
  }
  Stream stream = gpu_stream();
  std::mt19937 rng(977);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int kT : {3, 2}) {
    Shape in_shape{1, 3, 4, 4, 1024};
    Shape wt_shape{8, kT, 3, 3, 1024};
    std::vector<float> in(1 * 3 * 4 * 4 * 1024);
    std::vector<float> wt(8 * kT * 3 * 3 * 1024);
    for (auto& v : in) {
      v = dist(rng);
    }
    for (auto& v : wt) {
      v = dist(rng) * 0.02f;
    }
    auto expected = host_conv3d_general(
        in, wt, in_shape, wt_shape,
        {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
        {1, 1, 1}, {1, 1, 1}, 1, false);
    auto actual = astype(
        conv3d(
            astype(array(in.begin(), in_shape, float32), float16, stream),
            astype(array(wt.begin(), wt_shape, float32), float16, stream),
            std::tuple<int, int, int>(1, 1, 1),
            std::tuple<int, int, int>(1, 1, 1),
            std::tuple<int, int, int>(1, 1, 1),
            1,
            stream),
        float32,
        stream);
    check_close(actual, expected, stream, 5e-3);
  }
}
