// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Workgroup-per-row suffix reduction (shaders/reduce_row.comp, routed by
// Reduce::eval_gpu unless MLX_OMARCHY_ROW_REDUCE=0). The gate is numeric:
//   - Sum error against a float64 reference of the stored input values stays
//     inside a float32 accumulation bound, for float32, float16 and bfloat16
//     storage, at the decode widths 8192, 2816 and 5120 and at batched rows;
//   - Max and Min keep the serial route (bit-equal, signed-zero ties included);
//   - repeating one input gives identical bytes; on the single-pass route
//     (row <= 16384) a row gives the same bytes alone, inside a larger batch,
//     and behind any slice offset, and on the two-phase chunked route
//     (row > 16384) a row gives the same bytes across 16-byte-aligned starts
//     (8 elements for fp16/bf16, 4 elements for fp32) and identical bytes on
//     repeated runs at any fixed misaligned offset (misaligned starts peel
//     leading elements to align 128-bit vector loads, which may change last
//     bits within the float32 accumulation bound);
//   - NaN poisons the sum wherever it sits in the row; infinities follow
//     IEEE;
//   - rows shorter than 256 keep the serial route.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool compute_available() {
  if (!gpu::is_available()) {
    std::cout << "Skipping: no qualifying Vulkan device (set "
                 "MLX_OMARCHY_ALLOW_NON_APPLE=1 on a development machine).\n";
    return false;
  }
  return true;
}

bool float16_available() {
  const auto& capabilities = omarchy::device(0).capabilities();
  return capabilities.shader_float16 &&
      capabilities.storage_buffer_16bit_access;
}

void set_route(bool row) {
  setenv("MLX_OMARCHY_ROW_REDUCE", row ? "1" : "0", 1);
}

// Reduce `x` over `axes` with the chosen route and return the float32 values
// of the output (the output keeps the input dtype on the device).
std::vector<float> run(
    const array& x,
    const std::vector<int>& axes,
    int op,
    bool row,
    const Stream& stream) {
  set_route(row);
  array r = op == 0 ? sum(x, axes, false, stream)
      : op == 1     ? max(x, axes, false, stream)
                    : min(x, axes, false, stream);
  array f = astype(r, float32, stream);
  f.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* p = f.data<float>();
  return std::vector<float>(p, p + f.size());
}

std::vector<float> make_values(size_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  std::uniform_int_distribution<int> scale(-3, 3);
  std::vector<float> v(count);
  for (auto& x : v) {
    x = std::ldexp(unit(rng), scale(rng));
  }
  return v;
}

bool same_bytes(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
      std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Case {
  std::vector<int> shape;
  int naxes;
};

double storage_step(Dtype dtype) {
  return dtype == bfloat16 ? 0x1p-8 : dtype == float16 ? 0x1p-11 : 0.0;
}

} // namespace

TEST_CASE("row reduce: sum error against a float64 reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const std::vector<Case> cases = {
      {{1, 1, 8192}, 1},
      {{1, 1, 2816}, 1},
      {{1, 1, 5120}, 1},
      {{1, 1, 256}, 1},
      {{1, 1, 4097}, 1},
      {{3, 5, 4096}, 1},
      {{2, 7, 2816}, 1},
      {{4, 32, 128}, 2},
      {{1, 1, 70001}, 1},
  };
  std::vector<Dtype> dtypes = {float32, bfloat16};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  for (Dtype dtype : dtypes) {
    for (const auto& c : cases) {
      size_t count = 1;
      for (int d : c.shape) {
        count *= d;
      }
      size_t row = 1;
      for (int i = 0; i < c.naxes; ++i) {
        row *= c.shape[c.shape.size() - 1 - i];
      }
      std::vector<int> axes;
      for (int i = 0; i < c.naxes; ++i) {
        axes.push_back(static_cast<int>(c.shape.size()) - c.naxes + i);
      }
      Shape shape(c.shape.begin(), c.shape.end());
      array x = astype(array(make_values(count, 7u + count).data(), shape, float32), dtype, stream);
      array xf = astype(x, float32, stream);
      xf.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const float* in = xf.data<float>();
      std::vector<float> got = run(x, axes, 0, true, stream);
      std::vector<float> old = run(x, axes, 0, false, stream);
      REQUIRE_EQ(got.size(), count / row);
      double worst_row = 0.0, worst_old = 0.0;
      for (size_t r = 0; r < got.size(); ++r) {
        long double ref = 0.0L, mag = 0.0L;
        for (size_t i = 0; i < row; ++i) {
          ref += static_cast<long double>(in[r * row + i]);
          mag += std::fabs(static_cast<long double>(in[r * row + i]));
        }
        double bound = 32.0 * 0x1p-24 * static_cast<double>(mag) +
            storage_step(dtype) * std::fabs(static_cast<double>(ref));
        double e_row = std::fabs(static_cast<double>(got[r]) - static_cast<double>(ref));
        INFO("dtype " << static_cast<int>(dtype.val()) << " row " << row
                      << " r " << r << " ref " << static_cast<double>(ref)
                      << " got " << got[r] << " old " << old[r]);
        CHECK(e_row <= bound);
        double unit = 0x1p-24 * static_cast<double>(mag);
        if (unit > 0.0) {
          worst_row = std::max(worst_row, e_row / unit);
          worst_old = std::max(
              worst_old,
              std::fabs(static_cast<double>(old[r]) - static_cast<double>(ref)) / unit);
        }
      }
      // Error in units of 2^-24 times the sum of magnitudes, worst row. For
      // float16 and bfloat16 outputs the storage rounding dominates both columns.
      std::cout << "ROWREDUCE-ERR dtype=" << static_cast<int>(dtype.val())
                << " row=" << row << " rows=" << got.size()
                << " row_route=" << worst_row << " serial_route=" << worst_old << "\n";
    }
  }
}

TEST_CASE("row reduce: max and min keep the serial route, ties between signed zeros included") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  for (Dtype dtype : {float32, bfloat16}) {
    for (int width : {256, 300, 2816, 8192}) {
      std::vector<float> data = make_values(static_cast<size_t>(6) * width, 11u + width);
      // Every other row is all zeros, negative at every fifth position: all ties. At width 300 the last element (+0) and element 255
      // (-0), the last the tree combines, differ, so a tree route and the serial walk return different zeros.
      for (size_t i = 0; i < static_cast<size_t>(width) * 6; ++i) {
        if ((i / width) % 2 == 1) {
          data[i] = ((i % width) % 5 == 0) ? -0.0f : 0.0f;
        }
      }
      array x = astype(array(data.data(), Shape{2, 3, width}, float32), dtype, stream);
      for (int op : {1, 2}) {
        CHECK(same_bytes(run(x, {2}, op, true, stream), run(x, {2}, op, false, stream)));
      }
    }
  }
}

TEST_CASE("row reduce: bytes repeat and do not depend on the dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int width = 8192;
  std::vector<float> data = make_values(static_cast<size_t>(5) * 6 * width, 99u);
  array big = array(data.data(), Shape{5, 6, width}, float32);
  std::vector<float> first = run(big, {2}, 0, true, stream);
  for (int i = 0; i < 20; ++i) {
    CHECK(same_bytes(first, run(big, {2}, 0, true, stream)));
  }
  // The row at index 17 alone, as a (1, 1, width) input.
  array one = array(data.data() + static_cast<size_t>(17) * width, Shape{1, 1, width}, float32);
  std::vector<float> alone = run(one, {2}, 0, true, stream);
  CHECK_EQ(std::memcmp(&alone[0], &first[17], sizeof(float)), 0);
  // The same row behind a slice offset of the batch.
  array sliced = slice(big, {2, 0, 0}, {5, 6, width}, stream);
  std::vector<float> from_slice = run(sliced, {2}, 0, true, stream);
  for (size_t r = 0; r < from_slice.size(); ++r) {
    CHECK_EQ(std::memcmp(&from_slice[r], &first[12 + r], sizeof(float)), 0);
  }
  // More rows than one dispatch width of workgroups does not change a row.
  const int rows = 70000;
  std::vector<float> many = make_values(static_cast<size_t>(rows) * 256, 5u);
  array wide = array(many.data(), Shape{rows, 256}, float32);
  std::vector<float> w = run(wide, {1}, 0, true, stream);
  array head = array(many.data() + static_cast<size_t>(rows - 1) * 256, Shape{1, 256}, float32);
  std::vector<float> h = run(head, {1}, 0, true, stream);
  CHECK_EQ(std::memcmp(&w[rows - 1], &h[0], sizeof(float)), 0);
}

TEST_CASE("row reduce: NaN poisons the sum, infinities follow IEEE") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int width = 2816;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  for (int position : {0, 255, 256, 1000, width - 1}) {
    std::vector<float> data = make_values(width, 3u);
    data[position] = nan;
    array x = array(data.data(), Shape{1, 1, width}, float32);
    std::vector<float> got = run(x, {2}, 0, true, stream);
    CHECK(std::isnan(got[0]));
  }
  std::vector<float> data = make_values(width, 4u);
  data[17] = inf;
  array has_inf = array(data.data(), Shape{1, 1, width}, float32);
  CHECK_EQ(run(has_inf, {2}, 0, true, stream)[0], inf);
  data[900] = -inf;
  array both = array(data.data(), Shape{1, 1, width}, float32);
  CHECK(std::isnan(run(both, {2}, 0, true, stream)[0]));
}

TEST_CASE("row reduce: rows shorter than 256 keep the serial route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<float> data = make_values(static_cast<size_t>(4) * 255, 21u);
  array x = array(data.data(), Shape{4, 255}, float32);
  CHECK(same_bytes(run(x, {1}, 0, true, stream), run(x, {1}, 0, false, stream)));
}

// The route is the default. With the variable unset, or set to anything but "0", a float Sum
// takes the workgroup-per-row kernel (the same bytes as MLX_OMARCHY_ROW_REDUCE=1); "0" restores
// the serial kernels (the old bytes). Rows shorter than 256 and Max keep the serial route in every state.
TEST_CASE("row reduce: on by default, MLX_OMARCHY_ROW_REDUCE=0 restores the serial route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto run_env = [&](const array& x, int op, const char* value) {
    if (value == nullptr) {
      unsetenv("MLX_OMARCHY_ROW_REDUCE");
    } else {
      setenv("MLX_OMARCHY_ROW_REDUCE", value, 1);
    }
    array r = op == 0 ? sum(x, {2}, false, stream) : max(x, {2}, false, stream);
    array f = astype(r, float32, stream);
    f.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const float* p = f.data<float>();
    std::vector<float> out(p, p + f.size());
    unsetenv("MLX_OMARCHY_ROW_REDUCE");
    return out;
  };
  for (Dtype dtype : {float32, bfloat16}) {
    // 5 rows of 8192: the tree and the serial walk associate differently, so the bytes differ somewhere.
    std::vector<float> data = make_values(static_cast<size_t>(5) * 8192, 31u);
    array x = astype(array(data.data(), Shape{1, 5, 8192}, float32), dtype, stream);
    std::vector<float> dflt = run_env(x, 0, nullptr);
    std::vector<float> one = run_env(x, 0, "1");
    std::vector<float> zero = run_env(x, 0, "0");
    std::vector<float> other = run_env(x, 0, "yes");
    CHECK(same_bytes(dflt, one));
    CHECK(same_bytes(dflt, other));
    // A bfloat16 output rounds both associations to the same value most of the time, so only the float32 sum must differ.
    if (dtype == float32) {
      CHECK_FALSE(same_bytes(dflt, zero));
    }
    // Max never takes the row route.
    CHECK(same_bytes(run_env(x, 1, nullptr), run_env(x, 1, "0")));
  }
  // Rows shorter than 256: the serial route in every state.
  std::vector<float> small = make_values(static_cast<size_t>(4) * 255, 33u);
  array y = array(small.data(), Shape{1, 4, 255}, float32);
  CHECK(same_bytes(run_env(y, 0, nullptr), run_env(y, 0, "0")));
}

TEST_CASE("row reduce: two-phase multi-workgroup chunked sum accuracy, slices, and NaN/Inf") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<Dtype> dtypes = {float32, bfloat16};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  const std::vector<Case> cases = {
      {{16385}, 1},       // just over 1-chunk threshold, odd length
      {{32768}, 1},       // exact 2 chunks, 1D scalar output
      {{70001}, 1},       // odd length, 5 chunks, 1D scalar output
      {{4, 32768}, 1},    // batched 2D multi-chunk
      {{2, 3, 20003}, 1}, // batched 3D odd multi-chunk
      {{262144}, 1},      // 16 chunks, 1D scalar output
  };
  for (Dtype dtype : dtypes) {
    for (const auto& c : cases) {
      size_t count = 1;
      for (int d : c.shape) {
        count *= d;
      }
      size_t row = 1;
      for (int i = 0; i < c.naxes; ++i) {
        row *= c.shape[c.shape.size() - 1 - i];
      }
      std::vector<int> axes;
      for (int i = 0; i < c.naxes; ++i) {
        axes.push_back(static_cast<int>(c.shape.size()) - c.naxes + i);
      }
      Shape shape(c.shape.begin(), c.shape.end());
      array x = astype(
          array(make_values(count, 101u + count).data(), shape, float32),
          dtype,
          stream);
      array xf = astype(x, float32, stream);
      xf.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const float* in = xf.data<float>();
      std::vector<float> got = run(x, axes, 0, true, stream);
      REQUIRE_EQ(got.size(), count / row);
      for (size_t r = 0; r < got.size(); ++r) {
        long double ref = 0.0L, mag = 0.0L;
        for (size_t i = 0; i < row; ++i) {
          ref += static_cast<long double>(in[r * row + i]);
          mag += std::fabs(static_cast<long double>(in[r * row + i]));
        }
        double bound = 32.0 * 0x1p-24 * static_cast<double>(mag) +
            storage_step(dtype) * std::fabs(static_cast<double>(ref));
        double err = std::fabs(static_cast<double>(got[r]) - static_cast<double>(ref));
        INFO("multiwg dtype=" << static_cast<int>(dtype.val()) << " row=" << row
                              << " r=" << r << " ref=" << static_cast<double>(ref)
                              << " got=" << got[r]);
        CHECK(err <= bound);
      }
    }
  }

  // Unaligned slice offsets (leading & trailing scalar peel) in bf16 and f32:
  // verifies both accuracy against float64 reference and exact repeat
  // determinism at fixed misaligned starts (including off = 1, 3, 4, 7, 13
  // across the 16-byte vector boundary).
  for (Dtype dtype : {float32, bfloat16}) {
    const int total = 40000;
    std::vector<float> raw = make_values(total, 777u);
    array base = astype(array(raw.data(), Shape{total}, float32), dtype, stream);
    array base_f = astype(base, float32, stream);
    base_f.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const float* in = base_f.data<float>();
    for (int off : {1, 3, 4, 7, 13}) {
      int end = total - off;
      array sl = slice(base, {off}, {end}, stream);
      std::vector<float> got = run(sl, {0}, 0, true, stream);
      std::vector<float> got_repeat = run(sl, {0}, 0, true, stream);
      REQUIRE_EQ(got.size(), 1u);
      CHECK(same_bytes(got, got_repeat));
      long double ref = 0.0L, mag = 0.0L;
      for (int i = off; i < end; ++i) {
        ref += static_cast<long double>(in[i]);
        mag += std::fabs(static_cast<long double>(in[i]));
      }
      double bound = 32.0 * 0x1p-24 * static_cast<double>(mag) +
          storage_step(dtype) * std::fabs(static_cast<double>(ref));
      CHECK(std::fabs(static_cast<double>(got[0]) - static_cast<double>(ref)) <= bound);
    }
  }

  // Determinism: 8-aligned long row gives identical bytes alone vs batched vs sliced.
  {
    const int width = 32768;
    std::vector<float> data = make_values(static_cast<size_t>(4) * width, 555u);
    array big = array(data.data(), Shape{4, width}, float32);
    std::vector<float> batched = run(big, {1}, 0, true, stream);
    array row2 = array(data.data() + static_cast<size_t>(2) * width, Shape{1, width}, float32);
    std::vector<float> alone = run(row2, {1}, 0, true, stream);
    CHECK_EQ(std::memcmp(&alone[0], &batched[2], sizeof(float)), 0);
    array sliced = slice(big, {1, 0}, {4, width}, stream);
    std::vector<float> from_slice = run(sliced, {1}, 0, true, stream);
    for (size_t r = 0; r < 3; ++r) {
      CHECK_EQ(std::memcmp(&from_slice[r], &batched[1 + r], sizeof(float)), 0);
    }
  }

  // NaN / +Inf / -Inf across chunk boundaries.
  {
    const int width = 40000;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (int pos : {0, 7, 16383, 16384, 32768, width - 1}) {
      std::vector<float> data = make_values(width, 91u);
      data[pos] = nan;
      array x = astype(array(data.data(), Shape{width}, float32), bfloat16, stream);
      CHECK(std::isnan(run(x, {0}, 0, true, stream)[0]));
    }
    std::vector<float> data = make_values(width, 92u);
    data[20000] = inf;
    array x_inf = astype(array(data.data(), Shape{width}, float32), bfloat16, stream);
    CHECK_EQ(run(x_inf, {0}, 0, true, stream)[0], inf);
    data[39999] = -inf;
    array x_both = astype(array(data.data(), Shape{width}, float32), bfloat16, stream);
    CHECK(std::isnan(run(x_both, {0}, 0, true, stream)[0]));
  }
}

// #1469 split rows longer than 16384 into ReduceRowChunk + ReduceRowCombine
// so a long row spreads over many workgroups instead of one (a 1 GiB bf16
// scalar sum ran on one core at ~1.9 GB/s). The accuracy cases above pass on
// the single-workgroup kernel too, so they cannot see the split route stop
// engaging. Pin the route itself: 16384 elements keep one ReduceRow dispatch,
// 16385 and longer take exactly the two-phase pair, for every float dtype.
TEST_CASE("row reduce: rows over 16384 take the two-phase chunk route, shorter rows one dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_ROW_REDUCE");
  std::vector<Dtype> dtypes = {float32, bfloat16};
  if (float16_available()) {
    dtypes.push_back(float16);
  }
  auto kernel_for = [](Dtype dtype, omarchy::ComputeKernel f32,
                       omarchy::ComputeKernel f16, omarchy::ComputeKernel bf16) {
    return static_cast<int64_t>(
        dtype == float32 ? f32 : dtype == float16 ? f16 : bf16);
  };
  struct Shape2 {
    int rows;
    int width;
    bool chunked;
  };
  const Shape2 shapes[] = {
      {1, 16384, false}, {3, 16384, false}, {1, 16385, true},
      {3, 16385, true},  {2, 70001, true},
  };
  for (Dtype dtype : dtypes) {
    for (const auto& s : shapes) {
      CAPTURE(static_cast<int>(dtype.val()));
      CAPTURE(s.rows);
      CAPTURE(s.width);
      std::vector<float> data =
          make_values(static_cast<size_t>(s.rows) * s.width, 1469u + s.width);
      array x = astype(array(data.data(), Shape{s.rows, s.width}, float32), dtype, stream);
      x.eval();
      auto& encoder = omarchy::get_command_encoder(stream);
      encoder.synchronize();
      auto& counters = omarchy::trace::counters();
      const uint64_t before = counters.vk_compute_dispatches.load();
      array r = sum(x, {1}, false, stream);
      r.eval();
      encoder.synchronize();
      const uint64_t launched = counters.vk_compute_dispatches.load() - before;
      const int64_t kid = counters.last_dispatched_kernel.load();
      if (s.chunked) {
        CHECK_EQ(launched, 2u);
        CHECK_EQ(kid, kernel_for(dtype, omarchy::ComputeKernel::ReduceRowCombineF32,
                                 omarchy::ComputeKernel::ReduceRowCombineF16,
                                 omarchy::ComputeKernel::ReduceRowCombineBF16));
      } else {
        CHECK_EQ(launched, 1u);
        CHECK_EQ(kid, kernel_for(dtype, omarchy::ComputeKernel::ReduceRowF32,
                                 omarchy::ComputeKernel::ReduceRowF16,
                                 omarchy::ComputeKernel::ReduceRowBF16));
      }
    }
  }

  // Extreme row reduce (max/min): rows over 16384 take two-phase chunk route
  // and match serial bit for bit across aligned and unaligned slices.
  {
    unsetenv("MLX_OMARCHY_EXTREME_ROW_REDUCE");
    auto extreme_kernel_for = [](Dtype dtype) {
      return static_cast<int64_t>(
          dtype == float32 ? omarchy::ComputeKernel::ReduceRowExtremeF32
              : dtype == float16 ? omarchy::ComputeKernel::ReduceRowExtremeF16
                                 : omarchy::ComputeKernel::ReduceRowExtremeBF16);
    };
    struct ExtremeShape {
      int rows;
      int width;
      bool chunked;
    };
    const ExtremeShape extreme_shapes[] = {
        {1, 16384, false}, {3, 16384, false}, {1, 16385, true},
        {3, 16385, true},  {1, 151936, true}, {2, 70001, true},
    };
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    for (Dtype dtype : dtypes) {
      for (const auto& s : extreme_shapes) {
        CAPTURE(static_cast<int>(dtype.val()));
        CAPTURE(s.rows);
        CAPTURE(s.width);
        // Include a 3-element leading pad sliced off to test unaligned 128-bit
        // vector load peeling on both single-phase and chunked paths.
        const int pad = 3;
        std::vector<float> data = make_values(
            static_cast<size_t>(s.rows) * s.width + pad, 2026u + s.width);
        // Cross-chunk adversarial ties: +0 in chunk 0, -0 in last chunk.
        for (int r = 0; r < s.rows; ++r) {
          float* row = data.data() + pad + static_cast<size_t>(r) * s.width;
          for (int c = 0; c < s.width; ++c) {
            row[c] = -1.0f - static_cast<float>(c % 7) * 0.125f;
          }
          row[13] = 0.0f;
          row[s.width - 11] = -0.0f;
        }
        array flat_buf = astype(
            array(data.data(), Shape{static_cast<int>(data.size())}, float32),
            dtype,
            stream);
        array x = reshape(
            slice(flat_buf, {pad}, {static_cast<int>(data.size())}, stream),
            {s.rows, s.width},
            stream);
        x.eval();
        auto& encoder = omarchy::get_command_encoder(stream);
        encoder.synchronize();

        for (bool use_max : {true, false}) {
          setenv("MLX_OMARCHY_EXTREME_ROW_REDUCE", "1", 1);
          auto& counters = omarchy::trace::counters();
          const uint64_t before = counters.vk_compute_dispatches.load();
          array fast = use_max ? max(x, {1}, false, stream)
                               : min(x, {1}, false, stream);
          fast.eval();
          encoder.synchronize();
          const uint64_t launched =
              counters.vk_compute_dispatches.load() - before;
          const int64_t kid = counters.last_dispatched_kernel.load();
          CHECK_EQ(launched, s.chunked ? 2u : 1u);
          CHECK_EQ(kid, extreme_kernel_for(dtype));

          setenv("MLX_OMARCHY_EXTREME_ROW_REDUCE", "0", 1);
          array serial = use_max ? max(x, {1}, false, stream)
                                 : min(x, {1}, false, stream);
          serial.eval();
          encoder.synchronize();
          REQUIRE_EQ(fast.nbytes(), serial.nbytes());
          CHECK_EQ(
              std::memcmp(
                  fast.data<void>(), serial.data<void>(), fast.nbytes()),
              0);
        }
      }

      // All -inf / +inf rows and cross-chunk earliest-NaN poisoning on >16384.
      std::vector<float> edge(2 * 20003, -kInf);
      for (int c = 0; c < 20003; ++c) {
        edge[20003 + c] = kInf;
      }
      edge[19000] = kNaN;  // NaN in chunk 1 of row 0
      array ex = astype(
          array(edge.data(), Shape{2, 20003}, float32), dtype, stream);
      ex.eval();
      auto& encoder = omarchy::get_command_encoder(stream);
      encoder.synchronize();
      for (bool use_max : {true, false}) {
        setenv("MLX_OMARCHY_EXTREME_ROW_REDUCE", "1", 1);
        array fast = use_max ? max(ex, {1}, false, stream)
                             : min(ex, {1}, false, stream);
        fast.eval();
        encoder.synchronize();
        setenv("MLX_OMARCHY_EXTREME_ROW_REDUCE", "0", 1);
        array serial = use_max ? max(ex, {1}, false, stream)
                               : min(ex, {1}, false, stream);
        serial.eval();
        encoder.synchronize();
        CHECK_EQ(
            std::memcmp(fast.data<void>(), serial.data<void>(), fast.nbytes()),
            0);
      }
    }
    unsetenv("MLX_OMARCHY_EXTREME_ROW_REDUCE");
  }
}
