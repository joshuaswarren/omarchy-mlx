// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Wave 4 reduction and scan coverage: integer dtypes for Sum/Prod/Min/Max,
// Any/All, arbitrary-axis reduction, the full cumsum/cumprod/cummax/cummin
// flag matrix, and Hadamard. Every value test runs against a host reference
// or exact constants; the empty-reduction identities follow the upstream
// Limits<> seeds in mlx/backend/cpu/reduce.cpp.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/stream.h"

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

void sync(const Stream& stream) {
  omarchy::get_command_encoder(stream).synchronize();
}

void check_values(
    array value,
    const std::vector<float>& expected,
    const Stream& stream,
    double epsilon = 1e-5) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.size(), expected.size());
  const float* values = value.data<float>();
  for (size_t index = 0; index < expected.size(); ++index) {
    if (std::isinf(expected[index]) || std::isnan(expected[index]) ||
        std::isinf(values[index]) || std::isnan(values[index])) {
      // doctest::Approx cannot compare infinities; exact equality is the
      // right check for inf and NaN identities.
      CHECK_EQ(values[index], expected[index]);
    } else {
      CHECK(values[index] == doctest::Approx(expected[index]).epsilon(epsilon));
    }
  }
}

void check_int32_values(
    array value,
    const std::vector<int32_t>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), int32);
  REQUIRE_EQ(value.size(), expected.size());
  const int32_t* values = value.data<int32_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_uint32_values(
    array value,
    const std::vector<uint32_t>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), uint32);
  REQUIRE_EQ(value.size(), expected.size());
  const uint32_t* values = value.data<uint32_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_int8_values(
    array value,
    const std::vector<int8_t>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), int8);
  REQUIRE_EQ(value.size(), expected.size());
  const int8_t* values = value.data<int8_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_uint8_values(
    array value,
    const std::vector<uint8_t>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), uint8);
  REQUIRE_EQ(value.size(), expected.size());
  const uint8_t* values = value.data<uint8_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_int64_values(
    array value,
    const std::vector<int64_t>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), int64);
  REQUIRE_EQ(value.size(), expected.size());
  const int64_t* values = value.data<int64_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_uint64_values(
    array value,
    const std::vector<uint64_t>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), uint64);
  REQUIRE_EQ(value.size(), expected.size());
  const uint64_t* values = value.data<uint64_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_bool_values(
    array value,
    const std::vector<bool>& expected,
    const Stream& stream) {
  value.eval();
  sync(stream);
  REQUIRE_EQ(value.dtype(), bool_);
  REQUIRE_EQ(value.size(), expected.size());
  const bool* values = value.data<bool>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

std::string evaluation_error(array value) {
  try {
    value.eval();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

// Host reference for one scan family: op 0 sum, 1 prod, 2 min, 3 max.
std::vector<float> host_scan(
    const std::vector<float>& in,
    size_t lines,
    size_t length,
    int op,
    bool reverse,
    bool inclusive) {
  std::vector<float> out(in.size());
  for (size_t line = 0; line < lines; ++line) {
    float acc = op == 0 ? 0.0f
        : op == 1     ? 1.0f
        : op == 2     ? std::numeric_limits<float>::infinity()
                      : -std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < length; ++t) {
      size_t j = reverse ? length - 1 - t : t;
      float v = in[line * length + j];
      float next = op == 0   ? acc + v
          : op == 1          ? acc * v
          : op == 2          ? std::min(acc, v)
                             : std::max(acc, v);
      if (inclusive) {
        acc = next;
        out[line * length + j] = acc;
      } else {
        out[line * length + j] = acc;
        acc = next;
      }
    }
  }
  return out;
}

// Independent Hadamard reference: the transform is the Kronecker product
// H_m (x) W_2^k applied to each row, times the scale, where W_2 is the
// unnormalized [[1,1],[1,-1]].
std::vector<float> kron(
    const std::vector<float>& a,
    int am,
    int an,
    const std::vector<float>& b,
    int bm,
    int bn) {
  std::vector<float> out(static_cast<size_t>(am * bm * an * bn));
  for (int i = 0; i < am; ++i) {
    for (int j = 0; j < an; ++j) {
      for (int k = 0; k < bm; ++k) {
        for (int l = 0; l < bn; ++l) {
          out[static_cast<size_t>((i * bm + k) * (an * bn) + j * bn + l)] =
              a[static_cast<size_t>(i * an + j)] *
              b[static_cast<size_t>(k * bn + l)];
        }
      }
    }
  }
  return out;
}

std::vector<float> sylvester_power(int k) {
  std::vector<float> w{1.0f, 1.0f, 1.0f, -1.0f};
  std::vector<float> result{1.0f};
  int size = 1;
  for (int step = 0; step < k; ++step) {
    result = kron(result, size, size, w, 2, 2);
    size *= 2;
  }
  return result;
}

// The h12 matrix, parsed from the same string mlx/backend/common/hadamard.h
// embeds, so no hand transcription can drift. '+' is +1.
std::vector<float> hadamard_12() {
  static const char* rows[12] = {
      "+-++++++++++", "--+-+-+-+-+-", "+++-++----++", "+---+--+-++-",
      "+++++-++----", "+-+---+--+-+", "++--+++-++--", "+--++---+--+",
      "++----+++-++", "+--+-++---+-", "++++----+++-", "+-+--+-++---"};
  std::vector<float> matrix;
  for (int j = 0; j < 12; ++j) {
    for (int k = 0; k < 12; ++k) {
      matrix.push_back(rows[j][k] == '+' ? 1.0f : -1.0f);
    }
  }
  REQUIRE_EQ(matrix.size(), 144u);
  return matrix;
}

std::vector<float> hadamard_reference(
    const std::vector<float>& x,
    int rows,
    int n,
    int m,
    float scale) {
  std::vector<float> w = sylvester_power(n == 1 ? 0 : [&] {
    int k = 0;
    for (int v = n; v > 1; v /= 2) {
      ++k;
    }
    return k;
  }());
  std::vector<float> h;
  if (m == 1) {
    h = {1.0f};
  } else {
    h = hadamard_12();
  }
  std::vector<float> full = kron(h, m, m, w, n, n);
  std::vector<float> out(static_cast<size_t>(rows) * m * n);
  for (int row = 0; row < rows; ++row) {
    for (int i = 0; i < m * n; ++i) {
      float sum = 0.0f;
      for (int j = 0; j < m * n; ++j) {
        sum += full[static_cast<size_t>(i * (m * n) + j)] *
            x[static_cast<size_t>(row) * m * n + j];
      }
      out[static_cast<size_t>(row) * m * n + i] = sum * scale;
    }
  }
  return out;
}

} // namespace

TEST_CASE("int32 Sum, Prod, Min, Max wrap exactly like the CPU contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Suffix reduction through the fast path stays exact for integers.
  array suffix(
      {1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2}, int32);
  check_int32_values(
      sum(suffix, std::vector<int>{1, 2}, false, stream), {10, 26}, stream);
  check_int32_values(
      prod(suffix, std::vector<int>{1, 2}, false, stream), {24, 1680}, stream);
  check_int32_values(
      min(suffix, std::vector<int>{1, 2}, false, stream), {1, 5}, stream);
  check_int32_values(
      max(suffix, std::vector<int>{1, 2}, false, stream), {4, 8}, stream);

  // Overflow-adjacent sums: upstream accumulates int32 with wraparound.
  array edge({2147483647, 1}, {2}, int32);
  check_int32_values(
      sum(edge, std::vector<int>{0}, false, stream), {-2147483648}, stream);
  array triple({2147483647, 1, -2147483647 - 1}, {3}, int32);
  check_int32_values(
      sum(triple, std::vector<int>{0}, false, stream), {0}, stream);

  // Overflow-adjacent products: 2^16 * 2^16 wraps to 0.
  array square({65536, 65536}, {2}, int32);
  check_int32_values(
      prod(square, std::vector<int>{0}, false, stream), {0}, stream);
  array mixed({3, -5, 7}, {3}, int32);
  check_int32_values(
      prod(mixed, std::vector<int>{0}, false, stream), {-105}, stream);

  // Extremes participate in min and max.
  array extremes({0, -2147483647 - 1, 2147483647, 5}, {4}, int32);
  check_int32_values(
      min(extremes, std::vector<int>{0}, false, stream), {-2147483648},
      stream);
  check_int32_values(
      max(extremes, std::vector<int>{0}, false, stream), {2147483647},
      stream);
}

TEST_CASE("uint32 Sum, Prod, Min, Max order and wrap unsigned") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array values(
      {0u, 1u, 4294967295u, 2147483648u, 7u, 42u}, {2, 3}, uint32);

  check_uint32_values(
      sum(values, std::vector<int>{1}, false, stream),
      {0u, 2147483697u},
      stream);
  check_uint32_values(
      prod(values, std::vector<int>{1}, false, stream),
      {0u, 2147483648u * 7u * 42u % 4294967296u}, stream);
  check_uint32_values(
      min(values, std::vector<int>{1}, false, stream), {0u, 7u}, stream);
  check_uint32_values(
      max(values, std::vector<int>{1}, false, stream),
      {4294967295u, 2147483648u}, stream);

  array wrap({4294967295u, 1u}, {2}, uint32);
  check_uint32_values(
      sum(wrap, std::vector<int>{0}, false, stream), {0u}, stream);
  check_uint32_values(
      prod(wrap, std::vector<int>{0}, false, stream), {4294967295u}, stream);
}

TEST_CASE("integer reductions over leading and middle axes match host loops") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // (2, 3, 4) int32 with values 1..24.
  std::vector<int32_t> raw(24);
  for (size_t i = 0; i < raw.size(); ++i) {
    raw[i] = static_cast<int32_t>(i) + 1;
  }
  array grid(raw.begin(), Shape{2, 3, 4}, int32);

  // Axis 0 (leading): out[j][k] = sum_i (12*i + 4*j + k + 1).
  std::vector<int32_t> axis0;
  for (int j = 0; j < 3; ++j) {
    for (int k = 0; k < 4; ++k) {
      axis0.push_back(12 + 2 * (4 * j + k + 1));
    }
  }
  check_int32_values(
      sum(grid, std::vector<int>{0}, false, stream), axis0, stream);
  check_int32_values(
      sum(grid, std::vector<int>{0}, true, stream), axis0, stream);
  CHECK_EQ(
      sum(grid, std::vector<int>{0}, true, stream).shape(),
      Shape{1, 3, 4});

  // Axis 1 (middle): out[i][k] = sum_j (12*i + 4*j + k + 1).
  std::vector<int32_t> axis1;
  for (int i = 0; i < 2; ++i) {
    for (int k = 0; k < 4; ++k) {
      axis1.push_back(12 + 3 * (12 * i + k + 1));
    }
  }
  check_int32_values(
      sum(grid, std::vector<int>{1}, false, stream), axis1, stream);

  // Axis 2 stays exact through the general kernel for integers.
  std::vector<int32_t> axis2;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      int base = 12 * i + 4 * j;
      axis2.push_back(4 * base + 10);
    }
  }
  check_int32_values(
      sum(grid, std::vector<int>{2}, false, stream), axis2, stream);

  // uint32 over a leading axis.
  std::vector<uint32_t> uraw(24);
  for (size_t i = 0; i < uraw.size(); ++i) {
    uraw[i] = static_cast<uint32_t>(i) + 1;
  }
  array ugrid(uraw.begin(), Shape{2, 3, 4}, uint32);
  std::vector<uint32_t> uaxis0;
  for (int j = 0; j < 3; ++j) {
    for (int k = 0; k < 4; ++k) {
      uaxis0.push_back(static_cast<uint32_t>(12 + 2 * (4 * j + k + 1)));
    }
  }
  check_uint32_values(
      sum(ugrid, std::vector<int>{0}, false, stream), uaxis0, stream);
}

TEST_CASE("rank-4 float reductions hit every axis position and keepdims") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // (2, 3, 4, 5) with values 1..120.
  std::vector<float> raw(120);
  for (size_t i = 0; i < raw.size(); ++i) {
    raw[i] = static_cast<float>(i) + 1.0f;
  }
  array grid(raw.begin(), Shape{2, 3, 4, 5}, float32);
  auto at = [](int i, int j, int k, int l) {
    return static_cast<float>(((i * 3 + j) * 4 + k) * 5 + l + 1);
  };

  for (int axis = 0; axis < 4; ++axis) {
    std::vector<float> expected;
    int di[4] = {2, 3, 4, 5};
    di[axis] = 1;
    for (int i = 0; i < di[0]; ++i) {
      for (int j = 0; j < di[1]; ++j) {
        for (int k = 0; k < di[2]; ++k) {
          for (int l = 0; l < di[3]; ++l) {
            float total = 0.0f;
            int extent = axis == 0 ? 2 : axis == 1 ? 3 : axis == 2 ? 4 : 5;
            for (int t = 0; t < extent; ++t) {
              int r[4] = {i, j, k, l};
              r[axis] = t;
              total += at(r[0], r[1], r[2], r[3]);
            }
            expected.push_back(total);
          }
        }
      }
    }
    array reduced = sum(grid, std::vector<int>{axis}, false, stream);
    check_values(reduced, expected, stream);
    array kept = sum(grid, std::vector<int>{axis}, true, stream);
    Shape kept_shape = grid.shape();
    kept_shape[axis] = 1;
    CHECK_EQ(kept.shape(), kept_shape);
    check_values(kept, expected, stream);
  }

  // A non-suffix pair of axes in one pass.
  std::vector<float> pair_expected;
  for (int j = 0; j < 3; ++j) {
    for (int l = 0; l < 5; ++l) {
      float total = 0.0f;
      for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 4; ++k) {
          total += at(i, j, k, l);
        }
      }
      pair_expected.push_back(total);
    }
  }
  check_values(
      sum(grid, std::vector<int>{0, 2}, false, stream), pair_expected, stream);

  // Float Prod and Min over a leading axis route through the general
  // kernel too.
  std::vector<float> prod_expected;
  for (int j = 0; j < 3; ++j) {
    for (int l = 0; l < 5; ++l) {
      float total = 1.0f;
      for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 4; ++k) {
          total *= at(i, j, k, l);
        }
      }
      prod_expected.push_back(total);
    }
  }
  check_values(
      prod(grid, std::vector<int>{0, 2}, false, stream), prod_expected,
      stream);
}

TEST_CASE("float reductions over strided views match host references") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array base(
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
       12.0f},
      {3, 4},
      float32);
  array flipped = transpose(base, stream);

  // Sum over axis 1 of the transpose (shape 4x3): one value per i, each
  // walking the physically strided column of the base.
  std::vector<float> column_sums;
  for (int i = 0; i < 4; ++i) {
    float total = 0.0f;
    for (int j = 0; j < 3; ++j) {
      total += static_cast<float>(j * 4 + i + 1);
    }
    column_sums.push_back(total);
  }
  check_values(
      sum(flipped, std::vector<int>{1}, false, stream), column_sums, stream);

  // A sliced view: rows 1..2, columns 1..3.
  array window = slice(base, {1, 1}, {3, 4}, {1, 1}, stream);
  std::vector<float> window_expected;
  for (int j = 1; j < 4; ++j) {
    float total = 0.0f;
    for (int i = 1; i < 3; ++i) {
      total += static_cast<float>(i * 4 + j + 1);
    }
    window_expected.push_back(total);
  }
  check_values(
      sum(window, std::vector<int>{0}, false, stream), window_expected,
      stream);
}

TEST_CASE("empty reductions return the upstream identity values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  array floats = zeros({2, 0, 3}, float32, stream);
  // Upstream throws in the op layer at construction time for min/max over
  // a size-0 axis (op_without_identity). Sum is 0 and prod is 1.
  auto construction_error = [](auto&& build) -> std::string {
    try {
      build();
    } catch (const std::exception& error) {
      return error.what();
    }
    return {};
  };
  CHECK(construction_error(
            [&] { return min(floats, std::vector<int>{1}, false, stream); })
            .find("Cannot min reduce") != std::string::npos);
  CHECK(construction_error(
            [&] { return max(floats, std::vector<int>{1}, false, stream); })
            .find("Cannot max reduce") != std::string::npos);

  // Integer identities: sum 0, prod 1.
  array ints = zeros({2, 0, 3}, int32, stream);
  check_int32_values(
      sum(ints, std::vector<int>{1}, false, stream),
      {0, 0, 0, 0, 0, 0}, stream);
  check_int32_values(
      prod(ints, std::vector<int>{1}, false, stream),
      {1, 1, 1, 1, 1, 1}, stream);
  CHECK(construction_error(
            [&] { return min(ints, std::vector<int>{1}, false, stream); })
            .find("Cannot min reduce") != std::string::npos);
  CHECK(construction_error(
            [&] { return max(ints, std::vector<int>{1}, false, stream); })
            .find("Cannot max reduce") != std::string::npos);
  array uints = zeros({2, 0, 3}, uint32, stream);
  CHECK(construction_error(
            [&] { return min(uints, std::vector<int>{1}, false, stream); })
            .find("Cannot min reduce") != std::string::npos);
  CHECK(construction_error(
            [&] { return max(uints, std::vector<int>{1}, false, stream); })
            .find("Cannot max reduce") != std::string::npos);
  // Upstream #4546 class: unsigned sum/prod identities over empty axes must
  // not abort for a missing init kernel. The general reduce path covers
  // every width; pin uint32 and uint64 explicitly.
  check_uint32_values(
      sum(uints, std::vector<int>{1}, false, stream),
      {0, 0, 0, 0, 0, 0}, stream);
  check_uint32_values(
      prod(uints, std::vector<int>{1}, false, stream),
      {1, 1, 1, 1, 1, 1}, stream);
  array uints64 = zeros({2, 0, 3}, uint64, stream);
  check_uint64_values(
      sum(uints64, std::vector<int>{1}, false, stream),
      {0, 0, 0, 0, 0, 0}, stream);
  check_uint64_values(
      prod(uints64, std::vector<int>{1}, false, stream),
      {1, 1, 1, 1, 1, 1}, stream);

  // Any is false and all is true over an empty axis.
  array flags = zeros({2, 0, 3}, bool_, stream);
  check_bool_values(
      any(flags, std::vector<int>{1}, false, stream),
      {false, false, false, false, false, false}, stream);
  check_bool_values(
      all(flags, std::vector<int>{1}, false, stream),
      {true, true, true, true, true, true}, stream);

  // keepdims keeps the reduced axis at size 1.
  CHECK_EQ(sum(floats, std::vector<int>{1}, true, stream).shape(),
           Shape{2, 1, 3});
  check_values(
      sum(floats, std::vector<int>{1}, true, stream),
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, stream);
}

TEST_CASE("any and all reduce bool, integer, and float truthiness") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  std::vector<bool> flag_values = {true, false, true, false};
  array flags(flag_values.begin(), Shape{4}, bool_);
  check_bool_values(
      any(flags, std::vector<int>{0}, false, stream), {true}, stream);
  check_bool_values(
      all(flags, std::vector<int>{0}, false, stream), {false}, stream);
  std::vector<bool> none_values = {false, false};
  array none(none_values.begin(), Shape{2}, bool_);
  check_bool_values(
      any(none, std::vector<int>{0}, false, stream), {false}, stream);
  std::vector<bool> every_values = {true, true, true};
  array every(every_values.begin(), Shape{3}, bool_);
  check_bool_values(
      all(every, std::vector<int>{0}, false, stream), {true}, stream);

  // Non-word-multiple sizes exercise the partial-word bool write.
  std::vector<bool> five_values = {false, true, false, false, true};
  array five(five_values.begin(), Shape{5}, bool_);
  check_bool_values(
      any(five, std::vector<int>{0}, false, stream), {true}, stream);
  check_bool_values(
      all(five, std::vector<int>{0}, false, stream), {false}, stream);

  // Integer truthiness includes negative values.
  array ints({0, -3, 0}, {3}, int32);
  check_bool_values(
      any(ints, std::vector<int>{0}, false, stream), {true}, stream);
  check_bool_values(
      all(ints, std::vector<int>{0}, false, stream), {false}, stream);
  array uints({0u, 7u}, {2}, uint32);
  check_bool_values(
      any(uints, std::vector<int>{0}, false, stream), {true}, stream);

  // Float truthiness: -0.0 is zero, NaN is truthy.
  array zeros({0.0f, -0.0f}, {2}, float32);
  check_bool_values(
      any(zeros, std::vector<int>{0}, false, stream), {false}, stream);
  array nan_mixed({0.0f, std::nanf("")}, {2}, float32);
  check_bool_values(
      any(nan_mixed, std::vector<int>{0}, false, stream), {true}, stream);

  // Over a middle axis with keepdims.
  std::vector<bool> grid_values = {true, false, false, true};
  array grid(grid_values.begin(), Shape{2, 2}, bool_);
  check_bool_values(
      any(grid, std::vector<int>{1}, true, stream), {true, true}, stream);
}

TEST_CASE("bool Min, Max, and Prod follow the upstream logical mapping") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Upstream maps bool max to any and bool min to all, each
  // returning bool (mlx/backend/metal/reduce.cpp remap_reduce_types).
  // Host reference: elementwise or / and over the reduced axis.
  // Bool prod keeps the upstream int32 output (mlx/ops.cpp) and runs
  // the existing bool-numeric path; its values are 0/1 all-products.
  std::vector<bool> values = {true, true, false, true, true, true};
  array x(values.begin(), Shape{2, 3}, bool_);
  check_bool_values(
      max(x, std::vector<int>{0}, false, stream), {true, true, true},
      stream);
  check_bool_values(
      max(x, std::vector<int>{1}, false, stream), {true, true}, stream);
  check_bool_values(
      min(x, std::vector<int>{0}, false, stream), {true, true, false},
      stream);
  check_bool_values(
      min(x, std::vector<int>{1}, false, stream), {false, true}, stream);
  check_int32_values(
      prod(x, std::vector<int>{0}, false, stream), {1, 1, 0}, stream);
  check_int32_values(
      prod(x, std::vector<int>{1}, false, stream), {0, 1}, stream);

  // All-axes reduces over a non-word-multiple length: a kernel that
  // reads a falsy byte past the packed word boundary flips any/all.
  std::vector<bool> five_values = {false, true, false, true, true};
  array five(five_values.begin(), Shape{5}, bool_);
  check_bool_values(max(five, false, stream), {true}, stream);
  check_bool_values(min(five, false, stream), {false}, stream);
  check_int32_values(prod(five, false, stream), {0}, stream);

  // The min/max output dtype is bool, not the int32 of a bool sum.
  array reduced = min(x, std::vector<int>{0}, false, stream);
  reduced.eval();
  sync(stream);
  CHECK_EQ(reduced.dtype(), bool_);
}

TEST_CASE("bool Any and All stay exact across word and chunk boundaries") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();

  // Sizes straddle every packed-bool word boundary: 4/5 is the first
  // second-word read, 8/9 and 32/33 the next two, 64/65 and 256/257
  // later words, 4096/4097 the chunk split into the scratch and
  // combine phases. All-true All and single-true Any past word 0 are
  // the discriminating polarities: a kernel that reads a falsy byte
  // past word 0 flips All and drops Any exactly here, while sizes
  // 1-4 still pass.
  const std::vector<size_t> sizes = {
      4, 5, 8, 9, 32, 33, 64, 65, 256, 257, 4096, 4097};
  auto host_all = [](const std::vector<bool>& values) {
    bool result = true;
    for (bool value : values) {
      result = result && value;
    }
    return result;
  };
  auto host_any = [](const std::vector<bool>& values) {
    bool result = false;
    for (bool value : values) {
      result = result || value;
    }
    return result;
  };
  for (size_t n : sizes) {
    int dim = static_cast<int>(n);
    std::vector<bool> ones(n, true);
    std::vector<bool> zeros(n, false);
    // One false inside the first word must always be honoured.
    std::vector<bool> false_in_word0(n, true);
    false_in_word0[1] = false;
    // One false in the first byte of the second and third words: the
    // exact reads that miscompiles drop.
    std::vector<bool> false_outside(n, true);
    if (n >= 5) {
      false_outside[4] = false;
    }
    if (n >= 9) {
      false_outside[8] = false;
    }
    // Single true in the first byte of the second word: Any must find
    // it; a falsy read past word 0 turns this false.
    std::vector<bool> true_outside(n, false);
    if (n >= 5) {
      true_outside[4] = true;
    }

    array on(ones.begin(), Shape{dim}, bool_);
    check_bool_values(all(on, std::vector<int>{0}, false, stream), {true}, stream);
    check_bool_values(any(on, std::vector<int>{0}, false, stream), {true}, stream);
    array off(zeros.begin(), Shape{dim}, bool_);
    check_bool_values(all(off, std::vector<int>{0}, false, stream), {false}, stream);
    check_bool_values(any(off, std::vector<int>{0}, false, stream), {false}, stream);

    array in_word0(false_in_word0.begin(), Shape{dim}, bool_);
    check_bool_values(
        all(in_word0, std::vector<int>{0}, false, stream),
        {host_all(false_in_word0)}, stream);
    check_bool_values(
        any(in_word0, std::vector<int>{0}, false, stream),
        {host_any(false_in_word0)}, stream);
    array outside(false_outside.begin(), Shape{dim}, bool_);
    check_bool_values(
        all(outside, std::vector<int>{0}, false, stream),
        {host_all(false_outside)}, stream);
    check_bool_values(
        any(outside, std::vector<int>{0}, false, stream),
        {host_any(false_outside)}, stream);
    array lone(true_outside.begin(), Shape{dim}, bool_);
    check_bool_values(
        any(lone, std::vector<int>{0}, false, stream),
        {host_any(true_outside)}, stream);
    check_bool_values(
        all(lone, std::vector<int>{0}, false, stream),
        {host_all(true_outside)}, stream);

    // The same sizes through the axis reduce: two rows of a (2, n)
    // array reduce along axis 1. For odd n the second row starts
    // mid-word, so the kernel decodes a nonzero kept offset plus a
    // packed input index.
    std::vector<bool> row0(n, true);
    std::vector<bool> row1 = false_outside;
    std::vector<bool> grid_values = row0;
    grid_values.insert(grid_values.end(), row1.begin(), row1.end());
    array grid(grid_values.begin(), Shape{2, dim}, bool_);
    std::vector<bool> grid_all = {host_all(row0), host_all(row1)};
    std::vector<bool> grid_any = {host_any(row0), host_any(row1)};
    check_bool_values(all(grid, std::vector<int>{1}, false, stream), grid_all, stream);
    check_bool_values(any(grid, std::vector<int>{1}, false, stream), grid_any, stream);

    // Typed control: the int32 AnyAll variants carry one element per
    // word, no packing, so a regression here is bool-specific.
    std::vector<int32_t> int_values(n, 7);
    int_values[0] = 0;
    array ints(int_values.begin(), Shape{dim}, int32);
    check_bool_values(
        all(ints, std::vector<int>{0}, false, stream), {false}, stream);
    check_bool_values(
        any(ints, std::vector<int>{0}, false, stream), {true}, stream);
  }
}

TEST_CASE("float scans match host references across all flag combinations") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<float> row{3.0f, -1.0f, 2.0f, 0.5f, -2.0f, 4.0f};
  array x(row.begin(), Shape{6}, float32);
  const char* op_names[4] = {"sum", "prod", "min", "max"};

  for (int op = 0; op < 4; ++op) {
    for (int reverse = 0; reverse < 2; ++reverse) {
      for (int inclusive = 0; inclusive < 2; ++inclusive) {
        auto expected =
            host_scan(row, 1, 6, op, reverse != 0, inclusive != 0);
        array scanned = op == 0
            ? cumsum(x, 0, reverse != 0, inclusive != 0, stream)
            : op == 1
            ? cumprod(x, 0, reverse != 0, inclusive != 0, stream)
            : op == 2
            ? cummin(x, 0, reverse != 0, inclusive != 0, stream)
            : cummax(x, 0, reverse != 0, inclusive != 0, stream);
        INFO(
            "op=", op_names[op], " reverse=", reverse,
            " inclusive=", inclusive);
        check_values(scanned, expected, stream, 1e-6);
      }
    }
  }

  // Multi-row arrays scan independently along a middle axis.
  std::vector<float> grid_raw;
  for (int i = 0; i < 24; ++i) {
    grid_raw.push_back(
        static_cast<float>((static_cast<int>(i) * 7) % 11 - 5));
  }
  array grid(grid_raw.begin(), Shape{2, 3, 4}, float32);
  // Host reference in output memory order, exclusive variants writing the
  // accumulator before it absorbs the current element.
  std::vector<float> expected_sum(24);
  std::vector<float> expected_max(24);
  std::vector<float> expected_min(24);
  for (int i = 0; i < 2; ++i) {
    for (int k = 0; k < 4; ++k) {
      float sum_acc = 0.0f;
      // cumsum forward inclusive.
      for (int j = 0; j < 3; ++j) {
        sum_acc += grid_raw[(i * 3 + j) * 4 + k];
        expected_sum[static_cast<size_t>((i * 3 + j) * 4 + k)] = sum_acc;
      }
      // cummax reverse exclusive: running value covers later elements.
      float max_running = -std::numeric_limits<float>::infinity();
      for (int j = 2; j >= 0; --j) {
        size_t flat = static_cast<size_t>((i * 3 + j) * 4 + k);
        expected_max[flat] = max_running;
        max_running =
            std::max(max_running, grid_raw[(i * 3 + j) * 4 + k]);
      }
      // cummin forward exclusive: running value covers earlier elements.
      float min_running = std::numeric_limits<float>::infinity();
      for (int j = 0; j < 3; ++j) {
        size_t flat = static_cast<size_t>((i * 3 + j) * 4 + k);
        expected_min[flat] = min_running;
        min_running =
            std::min(min_running, grid_raw[(i * 3 + j) * 4 + k]);
      }
    }
  }
  check_values(cumsum(grid, 1, false, true, stream), expected_sum, stream, 1e-6);
  check_values(cummax(grid, 1, true, false, stream), expected_max, stream, 1e-6);
  check_values(cummin(grid, 1, false, false, stream), expected_min, stream, 1e-6);
}

TEST_CASE("long suffix scans take the workgroup-per-row path") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Row length 4100 sits above the 1024-lane gate: tile = 17 per lane with
  // the last lanes empty, so both the tile split and the tail guard run.
  const size_t rows = 3;
  const size_t n = 4100;
  std::vector<float> raw(rows * n);
  for (size_t i = 0; i < raw.size(); ++i) {
    raw[i] = static_cast<float>(
                 (static_cast<int>(i * 2654435761u % 2003) - 1000) % 97) *
            0.25f +
        3.0f;
  }
  array x(raw.begin(), Shape{static_cast<int>(rows), static_cast<int>(n)},
          float32);
  auto expected_inc = host_scan(raw, rows, n, 0, false, true);
  auto expected_exc = host_scan(raw, rows, n, 0, false, false);
  check_values(
      cumsum(x, 1, false, true, stream), expected_inc, stream, 1e-4);
  check_values(
      cumsum(x, 1, false, false, stream), expected_exc, stream, 1e-4);

  // Reverse scans above the lane gate take the same rows kernel on its
  // suffix-walk arm; below the gate they keep the general serial path.
  auto expected_rev_inc = host_scan(raw, rows, n, 0, true, true);
  auto expected_rev_exc = host_scan(raw, rows, n, 0, true, false);
  check_values(
      cumsum(x, 1, true, true, stream), expected_rev_inc, stream, 1e-4);
  check_values(
      cumsum(x, 1, true, false, stream), expected_rev_exc, stream, 1e-4);

  // A single-row vocabulary-width scan: the case a one-thread serial walk
  // made quadratic in wall time (issue #1381 item 2).
  const size_t vn = 151936;
  std::vector<float> vocab(vn);
  for (size_t i = 0; i < vn; ++i) {
    vocab[i] = static_cast<float>(i % 977) * 1e-4f;
  }
  array v(vocab.begin(), Shape{static_cast<int>(vn)}, float32);
  auto vocab_expected = host_scan(vocab, 1, vn, 0, false, true);
  check_values(
      cumsum(v, 0, false, true, stream), vocab_expected, stream, 1e-3);
  auto vocab_rev_expected = host_scan(vocab, 1, vn, 0, true, true);
  check_values(
      cumsum(v, 0, true, true, stream), vocab_rev_expected, stream, 1e-3);

  // Tile-carry cancellation: the cross-tile carry must come from the
  // neighbor lane's inclusive sum, not from subtracting the own tile sum
  // - fl(a + b) - a erases b, and opposite-signed tile sums flip the
  // carry's sign. 1024 elements => 4-element tiles; lane 254 owns
  // [1016, 1020) and lane 255 owns [1020, 1024).
  {
    const size_t cn = 1024;
    std::vector<float> rev(cn, 0.0f);
    rev[1016] = 1e8f;
    rev[1020] = 1.0f;
    array xr(rev.begin(), Shape{static_cast<int>(cn)}, float32);
    auto rev_expected = host_scan(rev, 1, cn, 0, true, true);
    check_values(
        cumsum(xr, 0, true, true, stream), rev_expected, stream, std::numeric_limits<double>::min());

    // Forward: lane 254 sums to -1e8 and lane 253 to 1e8, so lane 255's
    // true carry is 0; fl((1e8 - 1e8 + 20) - 20) through the inclusive
    // sum and subtraction gives -20 instead. Placed in the last tiles so
    // downstream lanes (whose tile sums absorb the cancellation in an
    // order the serial reference cannot reproduce) do not matter.
    std::vector<float> fwd(cn, 0.0f);
    fwd[1012] = 1e8f;
    fwd[1016] = -1e8f;
    for (size_t i = 1020; i < 1024; ++i) {
      fwd[i] = 5.0f;
    }
    array xf(fwd.begin(), Shape{static_cast<int>(cn)}, float32);
    auto fwd_expected = host_scan(fwd, 1, cn, 0, false, true);
    check_values(
        cumsum(xf, 0, false, true, stream), fwd_expected, stream, std::numeric_limits<double>::min());
  }
}

TEST_CASE("int32 scans wrap and stay exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array x({2147483647, 1, -5}, {3}, int32);
  check_int32_values(
      cumsum(x, 0, false, true, stream),
      {2147483647, -2147483648, 2147483643}, stream);
  check_int32_values(
      cumsum(x, 0, false, false, stream), {0, 2147483647, -2147483648},
      stream);
  array values({1, 2, 3}, {3}, int32);
  check_int32_values(
      cumsum(values, 0, true, false, stream), {5, 3, 0}, stream);
  check_int32_values(
      cumprod(values, 0, true, true, stream), {6, 6, 3}, stream);
}

TEST_CASE("scans walk strided views correctly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array base(
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
       12.0f},
      {3, 4},
      float32);
  array flipped = transpose(base, stream);

  // cumsum along axis 0 of the transpose walks the physically strided
  // columns of the base.
  std::vector<float> expected;
  float running[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 3; ++j) {
      running[j] += static_cast<float>(j * 4 + i + 1);
      expected.push_back(running[j]);
    }
  }
  check_values(cumsum(flipped, 0, false, true, stream), expected, stream);

  // A sliced window scans its own values.
  array window = slice(base, {1, 1}, {3, 4}, {1, 1}, stream);
  std::vector<float> window_expected;
  for (int i = 1; i < 3; ++i) {
    float running = 0.0f;
    for (int j = 1; j < 4; ++j) {
      running += static_cast<float>(i * 4 + j + 1);
      window_expected.push_back(running);
    }
  }
  check_values(cumsum(window, 1, false, true, stream), window_expected,
               stream);
}

TEST_CASE("hadamard matches an independent Kronecker reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Sylvester sizes 2, 4, 8 with an explicit scale.
  for (int n : {2, 4, 8}) {
    std::vector<float> raw(static_cast<size_t>(n));
    for (size_t i = 0; i < raw.size(); ++i) {
      raw[i] = static_cast<float>(i) - static_cast<float>(n) / 2.0f;
    }
    array x(raw.begin(), Shape{n}, float32);
    auto expected = hadamard_reference(raw, 1, n, 1, 2.0f);
    check_values(hadamard_transform(x, 2.0f, stream), expected, stream, 1e-5);
  }

  // A 2-D batch transforms every row.
  std::vector<float> batch_raw(16);
  for (size_t i = 0; i < batch_raw.size(); ++i) {
    batch_raw[i] = static_cast<float>(i % 7) - 3.0f;
  }
  array batch(batch_raw.begin(), Shape{2, 8}, float32);
  auto batch_expected = hadamard_reference(batch_raw, 2, 8, 1, 2.0f);
  check_values(
      hadamard_transform(batch, 2.0f, stream), batch_expected, stream, 1e-5);

  // The default scale is 1/sqrt(N).
  std::vector<float> raw8{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  array x8(raw8.begin(), Shape{8}, float32);
  auto scaled_expected = hadamard_reference(
      raw8, 1, 8, 1, 1.0f / std::sqrt(8.0f));
  check_values(hadamard_transform(x8, std::nullopt, stream), scaled_expected,
               stream, 1e-5);

  // Power of two large enough to cross multiple workgroup dispatches.
  int n = 1024;
  std::vector<float> wide_raw(static_cast<size_t>(n));
  for (size_t i = 0; i < wide_raw.size(); ++i) {
    wide_raw[i] = static_cast<float>(i % 17) - 8.0f;
  }
  array wide(wide_raw.begin(), Shape{n}, float32);
  auto wide_expected = hadamard_reference(wide_raw, 1, n, 1, 1.0f);
  check_values(
      hadamard_transform(wide, 1.0f, stream), wide_expected, stream, 1e-4);
}

TEST_CASE("size-one Hadamard honors a custom scale") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<float> raw{3.0f};
  array x(raw.begin(), Shape{1}, float32);
  check_values(hadamard_transform(x, 2.0f, stream), {6.0f}, stream);
}

TEST_CASE("large Hadamard rows complete every butterfly stage") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  for (int n : {16384, 32768, 65536}) {
    std::vector<float> input(static_cast<size_t>(n), 1.0f);
    array x(input.begin(), Shape{1, n}, float32);
    auto y = hadamard_transform(x, std::nullopt, stream);
    y.eval();
    sync(stream);
    REQUIRE_EQ(y.size(), static_cast<size_t>(n));
    const float* values = y.data<float>();
    CHECK(values[0] == doctest::Approx(std::sqrt(static_cast<float>(n)))
                           .epsilon(1e-5));
    float max_tail = 0.0f;
    for (int i = 1; i < n; ++i) {
      max_tail = std::max(max_tail, std::fabs(values[i]));
    }
    CHECK_EQ(max_tail, 0.0f);
  }
}

TEST_CASE("hadamard order-12 rows match the reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // N = 12: pure H_12 (n = 1).
  std::vector<float> raw12(12);
  for (size_t i = 0; i < raw12.size(); ++i) {
    raw12[i] = static_cast<float>(i) - 5.5f;
  }
  array x12(raw12.begin(), Shape{12}, float32);
  auto expected12 = hadamard_reference(raw12, 1, 1, 12, 1.0f);
  check_values(hadamard_transform(x12, 1.0f, stream), expected12, stream,
               1e-4);

  // N = 48 = 12 * 4: the mixed component transform.
  std::vector<float> raw48(48);
  for (size_t i = 0; i < raw48.size(); ++i) {
    raw48[i] = static_cast<float>(i % 9) - 4.0f;
  }
  array x48(raw48.begin(), Shape{48}, float32);
  auto expected48 = hadamard_reference(raw48, 1, 4, 12, 1.0f);
  check_values(hadamard_transform(x48, 1.0f, stream), expected48, stream,
               1e-4);
}

TEST_CASE("FP16 hadamard matches the reference within half precision") {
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
  std::vector<float> raw{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  array half = astype(array(raw.begin(), Shape{8}, float32), float16, stream);
  auto expected = hadamard_reference(raw, 1, 8, 1, 1.0f);
  check_values(
      astype(hadamard_transform(half, 1.0f, stream), float32, stream),
      expected,
      stream,
      1e-2);
}

TEST_CASE("rank-5 general reductions preserve every operation") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  Shape shape{2, 2, 2, 2, 2};
  std::vector<int32_t> values(32);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int32_t>(i) + 1;
  }
  array x(values.begin(), shape, int32);
  std::vector<int32_t> sums;
  std::vector<int32_t> mins;
  std::vector<int32_t> maxs;
  for (int i1 = 0; i1 < 2; ++i1) {
    for (int i3 = 0; i3 < 2; ++i3) {
      int32_t total = 0;
      int32_t smallest = std::numeric_limits<int32_t>::max();
      int32_t largest = std::numeric_limits<int32_t>::min();
      for (int i0 = 0; i0 < 2; ++i0) {
        for (int i2 = 0; i2 < 2; ++i2) {
          for (int i4 = 0; i4 < 2; ++i4) {
            int index = (((i0 * 2 + i1) * 2 + i2) * 2 + i3) * 2 + i4;
            total += values[index];
            smallest = std::min(smallest, values[index]);
            largest = std::max(largest, values[index]);
          }
        }
      }
      sums.push_back(total);
      mins.push_back(smallest);
      maxs.push_back(largest);
    }
  }
  std::vector<int> axes{0, 2, 4};
  check_int32_values(sum(x, axes, false, stream), sums, stream);
  check_int32_values(min(x, axes, false, stream), mins, stream);
  check_int32_values(max(x, axes, false, stream), maxs, stream);
  array kept = sum(x, axes, true, stream);
  CHECK_EQ(kept.shape(), Shape{1, 2, 1, 2, 1});
  check_int32_values(kept, sums, stream);

  std::vector<int32_t> factors(32, 1);
  for (int i0 = 0; i0 < 2; ++i0) {
    for (int i1 = 0; i1 < 2; ++i1) {
      for (int i2 = 0; i2 < 2; ++i2) {
        for (int i3 = 0; i3 < 2; ++i3) {
          for (int i4 = 0; i4 < 2; ++i4) {
            if (i0 == 1) {
              int index = (((i0 * 2 + i1) * 2 + i2) * 2 + i3) * 2 + i4;
              factors[index] = 2;
            }
          }
        }
      }
    }
  }
  array factor_grid(factors.begin(), shape, int32);
  check_int32_values(prod(factor_grid, axes, false, stream),
                     {16, 16, 16, 16}, stream);
  const auto& capabilities = omarchy::device(0).capabilities();
  if (capabilities.shader_float16 &&
      capabilities.storage_buffer_16bit_access) {
    std::vector<float> half_values(4097, 1.0f);
    half_values[4000] = 2.0f;
    array half = astype(
        array(half_values.begin(), Shape{1, 1, 1, 1, 4097}, float32),
        float16,
        stream);
    check_values(
        astype(
            prod(half, std::vector<int>{0, 1, 2, 3, 4}, false, stream),
            float32,
            stream),
        {2.0f},
        stream,
        1e-3);
  }

  std::vector<bool> flags(32, true);
  for (int i0 = 0; i0 < 2; ++i0) {
    for (int i2 = 0; i2 < 2; ++i2) {
      for (int i4 = 0; i4 < 2; ++i4) {
        int index = (((i0 * 2) * 2 + i2) * 2) * 2 + i4;
        flags[index] = false;
      }
    }
  }
  array flag_grid(flags.begin(), shape, bool_);
  check_bool_values(any(flag_grid, axes, false, stream),
                    {false, true, true, true}, stream);
  check_bool_values(all(flag_grid, axes, false, stream),
                    {false, true, true, true}, stream);
}

TEST_CASE("rank-5 strided and broadcast reductions preserve logical order") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  std::vector<float> values(48);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i) + 1.0f;
  }
  array base(values.begin(), Shape{2, 3, 2, 2, 2}, float32);
  array view = transpose(base, {4, 1, 3, 0, 2});
  std::vector<float> expected;
  for (int i1 = 0; i1 < 3; ++i1) {
    for (int i3 = 0; i3 < 2; ++i3) {
      float total = 0.0f;
      for (int i0 = 0; i0 < 2; ++i0) {
        for (int i2 = 0; i2 < 2; ++i2) {
          for (int i4 = 0; i4 < 2; ++i4) {
            int index = (((i3 * 3 + i1) * 2 + i4) * 2 + i2) * 2 + i0;
            total += values[index];
          }
        }
      }
      expected.push_back(total);
    }
  }
  check_values(sum(view, std::vector<int>{0, 2, 4}, false, stream),
               expected, stream);

  array scalar(3, int32);
  array expanded = broadcast_to(scalar, {2, 3, 2, 2, 2});
  check_int32_values(sum(expanded, std::vector<int>{0, 2, 4}, false, stream),
                     {24, 24, 24, 24, 24, 24}, stream);
}

TEST_CASE("rank-6 empty reductions retain upstream identities") {
  if (!compute_available()) {
    return;
  }
  auto stream = gpu_stream();
  Shape shape{2, 1, 0, 3, 1, 2};
  std::vector<int> axes{2, 4};
  array ints = zeros(shape, int32, stream);
  check_int32_values(sum(ints, axes, false, stream),
                     std::vector<int32_t>(12, 0), stream);
  check_int32_values(prod(ints, axes, false, stream),
                     std::vector<int32_t>(12, 1), stream);
  array flags = zeros(shape, bool_, stream);
  check_bool_values(any(flags, axes, false, stream),
                    std::vector<bool>(12, false), stream);
  check_bool_values(all(flags, axes, false, stream),
                    std::vector<bool>(12, true), stream);
}
TEST_CASE("bool sum and product preserve numeric promotion across layouts") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  std::vector<uint8_t> raw{0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
  array storage(raw.begin(), Shape{16}, bool_);
  array x = reshape(slice(storage, {1}, {16}, stream), {3, 5}, stream);
  check_int32_values(sum(x, 1, false, stream), {3, 0, 5}, stream);
  check_int32_values(prod(x, 1, false, stream), {0, 0, 1}, stream);
  auto transposed = transpose(x, stream);
  check_int32_values(sum(transposed, 1, false, stream), {2, 1, 2, 1, 2}, stream);
  check_int32_values(prod(transposed, 1, false, stream), {0, 0, 0, 0, 0}, stream);
  auto broadcast = broadcast_to(array(true), {2, 3, 2, 2, 2}, stream);
  check_int32_values(sum(broadcast, std::vector<int>{0, 2, 4}, false, stream),
                     std::vector<int32_t>(6, 8), stream);
  check_int32_values(prod(broadcast, std::vector<int>{0, 2, 4}, false, stream),
                     std::vector<int32_t>(6, 1), stream);
  auto empty = zeros({2, 0, 3}, bool_, stream);
  check_int32_values(sum(empty, 1, false, stream), std::vector<int32_t>(6, 0), stream);
  check_int32_values(prod(empty, 1, false, stream), std::vector<int32_t>(6, 1), stream);
  std::vector<uint8_t> large(5000, 1);
  large[4501] = 0;
  array split(large.begin(), Shape{5000}, bool_);
  check_int32_values(sum(split, 0, false, stream), {4999}, stream);
  check_int32_values(prod(split, 0, false, stream), {0}, stream);
}

TEST_CASE("out-of-scope dtypes and shapes keep their named errors") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // int64 Sum/Prod reduce in their own width behind shaderInt64.
  array wide({1, 2, 3}, {3}, int64);
  check_int64_values(
      prod(wide, std::vector<int>{0}, false, stream), {6}, stream);
  check_int32_values(
      sum(array({1, 2, 3}, {3}, int32), 0, false, stream), {6}, stream);

  // LogAddExp scans accumulate through the float log-sum-exp.
  array x({1.0f, 2.0f}, {2}, float32);
  check_values(
      logcumsumexp(x, 0, false, true, stream),
      {1.0f, 2.0f + std::log1p(std::exp(-1.0f))},
      stream,
      1e-5);
  check_int32_values(
      sum(array({4, 5, 6}, {3}, int32), 0, false, stream), {15}, stream);

  // Hadamard only supports n = m*2^k for m in (1, 12, 20, 28).
  std::vector<float> bad_values(7, 1.0f);
  array bad(bad_values.begin(), Shape{7}, float32);
  CHECK(evaluation_error(hadamard_transform(bad, std::nullopt, stream))
            .find("Hadamard size") != std::string::npos);
  check_int32_values(
      sum(array({7, 8, 9}, {3}, int32), 0, false, stream), {24}, stream);

}

TEST_CASE("logcumsumexp promotes integer and bool inputs to float (#4625)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Running log-add-exp over the scan direction; the promotion lands before
  // the Scan, so the accumulation is float log-space on the GPU route.
  auto running_logaddexp = [](const std::vector<float>& values) {
    std::vector<float> out;
    float acc = values.front();
    for (size_t i = 0; i < values.size(); ++i) {
      if (i > 0) {
        acc = std::max(acc, values[i]) +
            std::log1p(std::exp(-std::abs(values[i] - acc)));
      }
      out.push_back(acc);
    }
    return out;
  };

  // uint8: a non-promoted scan returns the input dtype with cumulative
  // maxima; the promoted scan returns float log-space values. Reverse
  // inclusive walks the suffix: out[i] = logaddexp(a[i..n-1]).
  std::vector<uint8_t> raw = {3, 5, 2, 7};
  array u(raw.begin(), Shape{4}, uint8);
  std::vector<float> expected = running_logaddexp({3.0f, 5.0f, 2.0f, 7.0f});
  CHECK(std::abs(expected[1] - 5.0f) > 1e-3);
  array lu = logcumsumexp(u, 0, false, true, stream);
  REQUIRE_EQ(lu.dtype(), float32);
  check_values(lu, expected, stream, 1e-5);
  // Suffix scan for {3, 5, 2, 7}: out[3]=7, out[2]=lax(2,7), out[1]=lax(5, out[2]),
  // out[0]=lax(3, out[1]).
  std::vector<float> reverse_expected = {7.0f, 0.0f, 0.0f, 0.0f};
  float acc = raw.back();
  reverse_expected[3] = acc;
  for (int i = 2; i >= 0; --i) {
    acc = std::max(acc, static_cast<float>(raw[i])) +
        std::log1p(std::exp(-std::abs(static_cast<float>(raw[i]) - acc)));
    reverse_expected[i] = acc;
  }
  check_values(
      logcumsumexp(u, 0, true, true, stream), reverse_expected, stream, 1e-5);

  // bool: same promotion through the 0/1 floats.
  std::vector<bool> raw_b = {true, false, true, true};
  array b(raw_b.begin(), Shape{4}, bool_);
  array lb = logcumsumexp(b, 0, false, true, stream);
  REQUIRE_EQ(lb.dtype(), float32);
  check_values(
      lb, running_logaddexp({1.0f, 0.0f, 1.0f, 1.0f}), stream, 1e-5);
}


TEST_CASE("int32 multi-axis sum visits every reduced element") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  // Shape (65,65,1,65): the kept axis 2 contributes one output cell per
  // combination of reduced axes. The reduction span is 65*65*65 = 274625
  // which exceeds the per-invocation serial-loop trip cap that the old
  // single-pass shader hit silently; the tiled two-phase reduction must
  // visit every element regardless of the trip-cap boundary.
  const int N0 = 65, N1 = 65, N2 = 1, N3 = 65;
  std::vector<int32_t> ones(N0 * N1 * N2 * N3, 1);
  array x(ones.begin(), Shape{N0, N1, N2, N3}, int32);

  // Three-axis sum over (0,1,3) keeps axis 2 (size 1 -> one output cell).
  array g013 = sum(x, std::vector<int>{0, 1, 3});
  g013.eval();
  sync(stream);
  REQUIRE_EQ(g013.size(), 1);
  CHECK_EQ(g013.data<int32_t>()[0], int32_t(N0 * N1 * N2 * N3));

  // Two-axis (0,1) keeps (2,3) - 65 cells, each summing 65*65 = 4225 ones.
  array g01 = sum(x, std::vector<int>{0, 1});
  g01.eval();
  sync(stream);
  REQUIRE_EQ(g01.size(), 65);
  const int32_t* g01p = g01.data<int32_t>();
  for (int i = 0; i < 65; ++i) {
    CHECK_EQ(g01p[i], 4225);
  }

  // Single-axis over axis 0 keeps (1,2,3), giving 65*1*65 = 4225 cells,
  // each summing the 65 reduced elements in axis 0. Per cell = 65.
  array g0 = sum(x, std::vector<int>{0});
  g0.eval();
  sync(stream);
  CHECK_EQ(g0.size(), N1 * N2 * N3);
  const int32_t* g0p = g0.data<int32_t>();
  for (int i = 0; i < g0.size(); ++i) {
    CHECK_EQ(g0p[i], 65);
  }
}

TEST_CASE("int multi-axis sum agrees with int64 reference across ranks") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  std::mt19937 gen(42);
  std::normal_distribution<float> dist(0.0f, 128.0f);
  for (int axis_subset_bits : {0b0111, 0b1011, 0b1101, 0b1110, 0b1111}) {
    Shape shape{8, 7, 5, 4};
    std::vector<int32_t> data(8 * 7 * 5 * 4);
    for (auto& v : data) v = int32_t(std::lround(dist(gen)));
    array x(data.begin(), shape, int32);
    std::vector<int> axes;
    for (int bit = 0; bit < 4; ++bit) {
      if (axis_subset_bits & (1 << bit)) axes.push_back(bit);
    }
    std::vector<int> kept;
    for (int d = 0; d < 4; ++d) {
      if (!(axis_subset_bits & (1 << d))) kept.push_back(d);
    }
    Shape kept_shape;
    for (int d : kept) kept_shape.push_back(shape[d]);
    if (kept_shape.empty()) kept_shape.push_back(1);
    size_t ksize = 1;
    for (int v : kept_shape) ksize *= v;
    std::vector<int64_t> want(ksize, 0);
    for (int i0 = 0; i0 < shape[0]; ++i0)
      for (int i1 = 0; i1 < shape[1]; ++i1)
        for (int i2 = 0; i2 < shape[2]; ++i2)
          for (int i3 = 0; i3 < shape[3]; ++i3) {
            std::vector<int> kc;
            for (int d : kept)
              kc.push_back(d == 0 ? i0 : d == 1 ? i1 : d == 2 ? i2 : i3);
            size_t kf = 0;
            for (int i = (int)kept.size() - 1; i >= 0; --i) {
              kf = kf * kept_shape[i] + kc[i];
            }
            want[kf] +=
                data[((i0 * shape[1] + i1) * shape[2] + i2) * shape[3] + i3];
          }
    auto got = sum(x, axes);
    got.eval();
    sync(stream);
    REQUIRE_EQ(got.size(), ksize);
    const int32_t* gp = got.data<int32_t>();
    for (size_t k = 0; k < ksize; ++k) {
      int64_t w = want[k];
      int32_t expected = int32_t(w);
      CHECK_EQ(gp[k], expected);
    }
  }
}

TEST_CASE("uint32 multi-axis sum covers the trip-cap boundary") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  std::vector<uint32_t> ones(32768, 1);
  array x(ones.begin(), Shape{32768, 1, 1, 1}, uint32);
  auto g = sum(x, std::vector<int>{0, 1, 2, 3});
  g.eval();
  sync(stream);
  REQUIRE_EQ(g.size(), 1);
  CHECK_EQ(g.data<uint32_t>()[0], 32768u);

  std::vector<uint32_t> big(65536, 1);
  array y(big.begin(), Shape{65536, 1, 1, 1}, uint32);
  auto gy = sum(y, std::vector<int>{0, 1, 2, 3});
  gy.eval();
  sync(stream);
  CHECK_EQ(gy.data<uint32_t>()[0], 65536u);
}

TEST_CASE("float non-suffix reductions propagate NaN through Min and Max") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  // Shape (2,3) with NaN at (0,1). Column-wise reduce along axis 0:
  //   col 0 = [1, 4]            -> max = 4    (no NaN)
  //   col 1 = [NaN, 5]          -> max = NaN  (NaN poisons)
  //   col 2 = [3, 6]            -> max = 6    (no NaN)
  // Row-wise reduce along axis 1: row 0 contains NaN -> NaN; row 1
  //   [4, 5, 6] -> max = 6.
  std::vector<float> data = {1.0f, NAN, 3.0f, 4.0f, 5.0f, 6.0f};
  array x(data.begin(), Shape{2, 3}, float32);

  auto m0 = max(x, 0);
  m0.eval();
  sync(stream);
  REQUIRE_EQ(m0.size(), 3);
  CHECK_EQ(m0.data<float>()[0], 4.0f);
  CHECK(std::isnan(m0.data<float>()[1]));
  CHECK_EQ(m0.data<float>()[2], 6.0f);

  auto mn0 = min(x, 0);
  mn0.eval();
  sync(stream);
  CHECK_EQ(mn0.data<float>()[0], 1.0f);
  CHECK(std::isnan(mn0.data<float>()[1]));
  CHECK_EQ(mn0.data<float>()[2], 3.0f);

  auto m1 = max(x, 1);
  m1.eval();
  sync(stream);
  REQUIRE_EQ(m1.size(), 2);
  CHECK(std::isnan(m1.data<float>()[0]));
  CHECK_EQ(m1.data<float>()[1], 6.0f);

  auto mn1 = min(x, 1);
  mn1.eval();
  sync(stream);
  CHECK(std::isnan(mn1.data<float>()[0]));
  CHECK_EQ(mn1.data<float>()[1], 4.0f);

}

TEST_CASE("cummax and cummin hold NaN once it appears") {
  if (!compute_available()) return;
  auto stream = gpu_stream();

  // Forward cummax: [1, 3, NaN, 5, 4] -> [1, 3, NaN, NaN, NaN] (sticky).
  std::vector<float> a = {1.0f, 3.0f, NAN, 5.0f, 4.0f};
  array xa(a.begin(), Shape{5}, float32);
  auto cm = cummax(xa);
  cm.eval();
  sync(stream);
  const float* p = cm.data<float>();
  CHECK_EQ(p[0], 1.0f);
  CHECK_EQ(p[1], 3.0f);
  CHECK(std::isnan(p[2]));
  CHECK(std::isnan(p[3]));
  CHECK(std::isnan(p[4]));

  // Reverse cummax: walks the line from the right. With NaN at position
  // 2, positions 2..0 hold NaN and positions 3 and 4 stay clean.
  auto cmr = cummax(xa, true);
  cmr.eval();
  sync(stream);
  const float* pr = cmr.data<float>();
  CHECK(std::isnan(pr[0]));
  CHECK(std::isnan(pr[1]));
  CHECK(std::isnan(pr[2]));
  CHECK_EQ(pr[3], 5.0f);
  CHECK_EQ(pr[4], 4.0f);

  // Cummin: [5, 4, NaN, 2, 3] -> [5, 4, NaN, NaN, NaN] (sticky).
  std::vector<float> b = {5.0f, 4.0f, NAN, 2.0f, 3.0f};
  array xb(b.begin(), Shape{5}, float32);
  auto mi = cummin(xb);
  mi.eval();
  sync(stream);
  const float* q = mi.data<float>();
  CHECK_EQ(q[0], 5.0f);
  CHECK_EQ(q[1], 4.0f);
  CHECK(std::isnan(q[2]));
  CHECK(std::isnan(q[3]));
  CHECK(std::isnan(q[4]));

  // NaN at the FIRST position: poison enters immediately.
  std::vector<float> first = {NAN, 1.0f, 2.0f};
  array xf(first.begin(), Shape{3}, float32);
  auto cmf = cummax(xf);
  cmf.eval();
  sync(stream);
  const float* pf = cmf.data<float>();
  CHECK(std::isnan(pf[0]));
  CHECK(std::isnan(pf[1]));
  CHECK(std::isnan(pf[2]));

  // NaN at the LAST position: the prior running max is unaffected.
  std::vector<float> last = {2.0f, 5.0f, 1.0f, NAN};
  array xl(last.begin(), Shape{4}, float32);
  auto cml = cummax(xl);
  cml.eval();
  sync(stream);
  const float* pl = cml.data<float>();
  CHECK_EQ(pl[0], 2.0f);
  CHECK_EQ(pl[1], 5.0f);
  CHECK_EQ(pl[2], 5.0f);
  CHECK(std::isnan(pl[3]));
}

TEST_CASE("Prod, Any, and All cover the full reduction span") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  // Prod over (65536,1,1,1) with a non-trivial 2 at position 40000
  // catches silent truncation: any visit-skip leaves the product at 1.
  std::vector<int32_t> data(65536, 1);
  data[40000] = 2;
  array x(data.begin(), Shape{65536, 1, 1, 1}, int32);
  auto g = prod(x, std::vector<int>{0, 1, 2, 3});
  g.eval();
  sync(stream);
  CHECK_EQ(g.data<int32_t>()[0], 2);

  // Any/All over (50000,1,1,1) with a single zero at position 30000.
  std::vector<uint8_t> bool_data(50000, 1);
  bool_data[30000] = 0;
  array xb(bool_data.begin(), Shape{50000, 1, 1, 1}, bool_);
  auto ga = any(xb, std::vector<int>{0, 1, 2, 3});
  ga.eval();
  sync(stream);
  REQUIRE_EQ(ga.dtype(), bool_);
  CHECK_EQ(ga.data<bool>()[0], true);
  auto gl = all(xb, std::vector<int>{0, 1, 2, 3});
  gl.eval();
  sync(stream);
  CHECK_EQ(gl.data<bool>()[0], false);
}

TEST_CASE("suffix reductions cover rows larger than the driver trip cap") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  // Rows that exceed the suffix kernel's per-invocation serial-loop
  // trip cap (roughly 2^16 on lavapipe) used to silently truncate; the
  // chunked two-phase dispatch now visits every element.
  std::vector<float> f32_ones(200000, 1.0f);
  array xf(f32_ones.begin(), Shape{200000}, float32);
  auto sf = sum(xf);
  eval(sf);
  sync(stream);
  REQUIRE_EQ(sf.size(), 1);
  CHECK_EQ(sf.data<float>()[0], 200000.0f);

  std::vector<int32_t> i32_ones(200000, 1);
  array xi(i32_ones.begin(), Shape{200000}, int32);
  auto si = sum(xi);
  eval(si);
  sync(stream);
  REQUIRE_EQ(si.size(), 1);
  CHECK_EQ(si.data<int32_t>()[0], 200000);

  // Sum of (64,64,64,1) full reduce over 262144 elements - well past the
  // old 65535 cap.
  size_t big = 64 * 64 * 64;
  std::vector<float> big_ones(big, 1.0f);
  array xb(big_ones.begin(), Shape{64, 64, 64, 1}, float32);
  auto sb = sum(xb);
  eval(sb);
  sync(stream);
  REQUIRE_EQ(sb.size(), 1);
  CHECK_EQ(sb.data<float>()[0], float(big));

  // Suffix Max NaN propagation across the chunked path: a NaN at index
 // 50000 in a 100000-long row poisons the entire row.
  std::vector<float> with_nan(100000, 5.0f);
  with_nan[50000] = NAN;
  array xm(with_nan.begin(), Shape{100000}, float32);
  auto mm = max(xm);
  eval(mm);
  sync(stream);
  CHECK(std::isnan(mm.data<float>()[0]));
}

TEST_CASE("narrow integers sum in 32 bits and keep Min/Max width") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The upstream contract accumulates narrow sums in int32: 120 + 120
  // wraps an int8 accumulator but stays exact through the int32 lane.
  std::vector<int8_t> narrow_bits = {120, 120};
  array narrow(narrow_bits.begin(), Shape{2}, int8);
  check_int32_values(sum(narrow, 0, false, stream), {240}, stream);
  std::vector<int8_t> prod_bits = {3, 5};
  array prod_vals(prod_bits.begin(), Shape{2}, int8);
  check_int32_values(prod(prod_vals, 0, false, stream), {15}, stream);
  // Min/Max keep the input width, negative values included.
  std::vector<int8_t> signed_bits = {-128, 3, 127};
  array signed_vals(signed_bits.begin(), Shape{3}, int8);
  check_int8_values(min(signed_vals, 0, false, stream), {-128}, stream);
  check_int8_values(max(signed_vals, 0, false, stream), {127}, stream);
  std::vector<uint8_t> unsigned_bits = {200, 3, 250};
  array unsigned_vals(unsigned_bits.begin(), Shape{3}, uint8);
  check_uint8_values(min(unsigned_vals, 0, false, stream), {3}, stream);
  check_uint8_values(max(unsigned_vals, 0, false, stream), {250}, stream);
  std::vector<uint8_t> sum_bits = {250, 10};
  array sum_vals(sum_bits.begin(), Shape{2}, uint8);
  check_uint32_values(sum(sum_vals, 0, false, stream), {260}, stream);
}

TEST_CASE("64-bit and complex64 reductions match host references") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<int64_t> big_bits = {4, 2, 1};
  array big(big_bits.begin(), Shape{3}, int64);
  check_int64_values(sum(big, 0, false, stream), {7}, stream);
  check_int64_values(
      max(array({-4, 9, 2}, {3}, int64), 0, false, stream), {9}, stream);
  std::vector<uint64_t> ubits = {1ull << 40u, 3};
  array uvals(ubits.begin(), Shape{2}, uint64);
  auto usum = sum(uvals, 0, false, stream);
  usum.eval();
  sync(stream);
  CHECK_EQ(usum.data<uint64_t>()[0], (1ull << 40u) + 3u);

  // complex64 Sum/Prod/Min/Max: lexicographic compare, numpy NaN rule.
  std::vector<float> ca_bits = {1.0f, 1.0f, 2.0f, -1.0f, 0.5f, 2.0f};
  array ca_flat(ca_bits.begin(), Shape{6}, float32);
  array ca = view(ca_flat, complex64, stream);
  ca.eval();
  sync(stream);
  array csum = sum(ca, 0, false, stream);
  csum.eval();
  sync(stream);
  auto packed = csum.data<float>();
  CHECK_EQ(packed[0], doctest::Approx(3.5f));
  CHECK_EQ(packed[1], doctest::Approx(2.0f));
  array cmax = max(ca, 0, false, stream);
  cmax.eval();
  sync(stream);
  auto maxp = cmax.data<float>();
  CHECK_EQ(maxp[0], doctest::Approx(2.0f));
  CHECK_EQ(maxp[1], doctest::Approx(-1.0f));
}

TEST_CASE("integer argreduces pick exact native comparisons") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array i16_vals({-300, 5, -301}, {3}, int16);
  check_uint32_values(argmin(i16_vals, 0, false, stream), {2}, stream);
  check_uint32_values(argmax(i16_vals, 0, false, stream), {1}, stream);
  array i64_vals({5, -9, 9}, {3}, int64);
  check_uint32_values(argmin(i64_vals, 0, false, stream), {1}, stream);
  check_uint32_values(argmax(i64_vals, 0, false, stream), {2}, stream);
  array u64_vals({7, 1, 3}, {3}, uint64);
  check_uint32_values(argmin(u64_vals, 0, false, stream), {1}, stream);
}

TEST_CASE("float argreduces propagate NaN like the reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // mlx reduction semantics: NaN propagates and the FIRST NaN index wins,
  // for argmin and argmax alike (upstream "test arg reduce NaN").
  array mixed({3.0f, nan, 1.0f, 5.0f, nan, -1.0f}, {2, 3}, float32);
  check_uint32_values(argmin(mixed, 1, false, stream), {1, 1}, stream);
  check_uint32_values(argmax(mixed, 1, false, stream), {1, 1}, stream);
  std::vector<float> wide(1024, 0.0f);
  wide[17] = nan;
  wide[529] = nan;
  array wide_arr(wide.begin(), Shape{1024}, float32);
  check_uint32_values(argmin(wide_arr, 0, false, stream), {17}, stream);
  check_uint32_values(argmax(wide_arr, 0, false, stream), {17}, stream);
}

TEST_CASE("scans cover int64, complex64, and bool cumsum widths") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<int64_t> wide_bits = {1, 2, 3, -4};
  array wide(wide_bits.begin(), Shape{4}, int64);
  check_int64_values(cumsum(wide, 0, false, true, stream), {1, 3, 6, 2},
                     stream);
  check_int64_values(cumprod(wide, 0, false, true, stream), {1, 2, 6, -24},
                     stream);

  std::vector<float> ca_bits = {1.0f, 0.0f, 2.0f, 1.0f};
  array ca_flat(ca_bits.begin(), Shape{4}, float32);
  array ca = view(ca_flat, complex64, stream);
  array cc = cumsum(ca, 0, false, true, stream);
  cc.eval();
  sync(stream);
  const float* got = cc.data<float>();
  CHECK_EQ(got[0], doctest::Approx(1.0f));
  CHECK_EQ(got[1], doctest::Approx(0.0f));
  CHECK_EQ(got[2], doctest::Approx(3.0f));
  CHECK_EQ(got[3], doctest::Approx(1.0f));

  std::vector<int32_t> bbits = {1, 1, 0, 1};
  array braw(bbits.begin(), Shape{4}, int32);
  array bvals = astype(braw, bool_, stream);
  check_int32_values(
      cumsum(bvals, 0, false, true, stream), {1, 2, 2, 3}, stream);
  check_bool_values(
      cummax(bvals, 0, false, true, stream), {true, true, true, true},
      stream);
  check_bool_values(
      cummin(bvals, 0, false, false, stream), {true, true, true, false},
      stream);
  check_bool_values(
      cummax(bvals, 0, false, false, stream), {false, true, true, true},
      stream);
  check_bool_values(
      cumprod(bvals, 0, false, false, stream), {true, true, true, false},
      stream);
  check_int32_values(
      cumsum(bvals, 0, false, false, stream), {0, 1, 2, 2}, stream);
}

TEST_CASE("narrow signed integer exclusive cummin and cummax emit type-width sentinels") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Stream cpu_stream = new_stream(Device::cpu);

  auto check_i32_eq = [&](const array& got, const array& ref, const char* label) {
    array g = astype(contiguous(got, false, stream), int32, stream);
    array r = astype(contiguous(ref, false, cpu_stream), int32, cpu_stream);
    g.eval();
    r.eval();
    sync(stream);
    REQUIRE_EQ(g.size(), r.size());
    const int32_t* gp = g.data<int32_t>();
    const int32_t* rp = r.data<int32_t>();
    for (size_t i = 0; i < g.size(); ++i) {
      INFO(label, " idx=", i, " got=", gp[i], " want=", rp[i]);
      CHECK_EQ(gp[i], rp[i]);
    }
  };

  // int8 and int16 previously shared int32 sentinels (0x7fffffff / 0x80000000),
  // which truncated to -1 and 0 on store instead of 127/-128 and 32767/-32768.
  std::vector<int8_t> i8_vals = {-128, -5, 0, 42, 127, -1, 17, -64, 10, 20, -30, 40};
  array x8(i8_vals.begin(), Shape{3, 4}, int8);
  std::vector<int16_t> i16_vals = {-32768, -100, 0, 1234, 32767, -1, 500, -900, 10, 20, -30, 40};
  array x16(i16_vals.begin(), Shape{3, 4}, int16);

  for (const array& x : {x8, x16}) {
    for (int axis : {0, 1}) {
      for (bool rev : {false, true}) {
        for (bool inc : {false, true}) {
          check_i32_eq(
              cummin(x, axis, rev, inc, stream),
              cummin(x, axis, rev, inc, cpu_stream),
              "narrow cummin");
          check_i32_eq(
              cummax(x, axis, rev, inc, stream),
              cummax(x, axis, rev, inc, cpu_stream),
              "narrow cummax");
        }
      }
    }
  }
}


TEST_CASE("external-axis reductions stage metadata per workgroup") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Rank-6 (2,2,3,2,3,4) holding a permutation of 1..288 so every arg
  // result is unique. Reducing the non-adjacent axes {0,2,4} leaves kept
  // dims {1,3,5}: six collapsed axes, past the four inline slots, so
  // matrix_k = 6 and the kernel stages 12 external metadata words.
  std::vector<float> raw(2 * 2 * 3 * 2 * 3 * 4);
  for (size_t i = 0; i < raw.size(); ++i) {
    raw[i] = static_cast<float>((i * 53u) % raw.size()) + 1.0f;
  }
  array grid(raw.begin(), Shape{2, 2, 3, 2, 3, 4}, float32);
  auto at = [&raw](int i0, int i1, int i2, int i3, int i4, int i5) {
    return raw.at(((((i0 * 2 + i1) * 3 + i2) * 2 + i3) * 3 + i4) * 4 + i5);
  };

  std::vector<float> expected_sum;
  std::vector<float> expected_min;
  std::vector<float> expected_max;
  for (int i1 = 0; i1 < 2; ++i1) {
    for (int i3 = 0; i3 < 2; ++i3) {
      for (int i5 = 0; i5 < 4; ++i5) {
        float total = 0.0f;
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        for (int i0 = 0; i0 < 2; ++i0) {
          for (int i2 = 0; i2 < 3; ++i2) {
            for (int i4 = 0; i4 < 3; ++i4) {
              float v = at(i0, i1, i2, i3, i4, i5);
              total += v;
              lo = std::min(lo, v);
              hi = std::max(hi, v);
            }
          }
        }
        expected_sum.push_back(total);
        expected_min.push_back(lo);
        expected_max.push_back(hi);
      }
    }
  }
  check_values(
      sum(grid, std::vector<int>{0, 2, 4}, false, stream), expected_sum,
      stream);
  check_values(
      min(grid, std::vector<int>{0, 2, 4}, false, stream), expected_min,
      stream);
  check_values(
      max(grid, std::vector<int>{0, 2, 4}, false, stream), expected_max,
      stream);
  array kept = sum(grid, std::vector<int>{0, 2, 4}, true, stream);
  CHECK_EQ(kept.shape(), Shape({1, 2, 1, 2, 1, 4}));
  check_values(kept, expected_sum, stream);

  // Prod on rank-5 (2,2,3,2,2) over axes {0,2}: five collapsed axes,
  // still the external metadata path. Products stay below 48^6.
  std::vector<float> praw(48);
  for (size_t i = 0; i < praw.size(); ++i) {
    praw[i] = static_cast<float>(i) + 1.0f;
  }
  array pgrid(praw.begin(), Shape{2, 2, 3, 2, 2}, float32);
  std::vector<float> expected_prod;
  for (int i1 = 0; i1 < 2; ++i1) {
    for (int i3 = 0; i3 < 2; ++i3) {
      for (int i4 = 0; i4 < 2; ++i4) {
        float total = 1.0f;
        for (int i0 = 0; i0 < 2; ++i0) {
          for (int i2 = 0; i2 < 3; ++i2) {
            total *= praw[((((i0 * 2 + i1) * 3 + i2) * 2 + i3) * 2 + i4)];
          }
        }
        expected_prod.push_back(total);
      }
    }
  }
  check_values(
      prod(pgrid, std::vector<int>{0, 2}, false, stream), expected_prod,
      stream);

  // Single-axis arg reductions on the rank-6 grid: the values are a
  // permutation, so the arg indices are unique.
  std::vector<uint32_t> expected_argmin;
  std::vector<uint32_t> expected_argmax;
  for (int i0 = 0; i0 < 2; ++i0) {
    for (int i1 = 0; i1 < 2; ++i1) {
      for (int i3 = 0; i3 < 2; ++i3) {
        for (int i4 = 0; i4 < 3; ++i4) {
          for (int i5 = 0; i5 < 4; ++i5) {
            int lo_i = 0;
            int hi_i = 0;
            for (int i2 = 1; i2 < 3; ++i2) {
              if (at(i0, i1, i2, i3, i4, i5) <
                  at(i0, i1, lo_i, i3, i4, i5)) {
                lo_i = i2;
              }
              if (at(i0, i1, i2, i3, i4, i5) >
                  at(i0, i1, hi_i, i3, i4, i5)) {
                hi_i = i2;
              }
            }
            expected_argmin.push_back(lo_i);
            expected_argmax.push_back(hi_i);
          }
        }
      }
    }
  }
  check_uint32_values(
      argmin(grid, 2, false, stream), expected_argmin, stream);
  check_uint32_values(
      argmax(grid, 2, false, stream), expected_argmax, stream);
}

TEST_CASE("reductions over flip views materialize negative strides") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array base({1.0f, 2.0f, 3.0f, 4.0f}, {4}, float32);
  array flipped = flip(base, 0, stream);
  check_values(sum(flipped, 0, false, stream), {10.0f}, stream);
  check_values(max(flipped, 0, false, stream), {4.0f}, stream);
  check_values(min(flipped, 0, false, stream), {1.0f}, stream);
}

TEST_CASE("long-axis workgroup scans cover int32, uint32, and bool cumsum") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int n = 1025;

  // int32 Sum/Min/Max across wrapping values and sentinels.
  std::vector<int32_t> i32_in(n);
  for (int i = 0; i < n; ++i) {
    i32_in[i] = (i % 7) - 3;
  }
  i32_in[0] = std::numeric_limits<int32_t>::min();
  i32_in[513] = std::numeric_limits<int32_t>::max();
  array ai32(i32_in.data(), {n}, int32);
  for (bool reverse : {false, true}) {
    for (bool inclusive : {true, false}) {
      std::vector<int32_t> exp_sum(n), exp_min(n), exp_max(n);
      uint32_t acc_s = 0;
      int32_t acc_min = std::numeric_limits<int32_t>::max();
      int32_t acc_max = std::numeric_limits<int32_t>::min();
      for (int step = 0; step < n; ++step) {
        int idx = reverse ? (n - 1 - step) : step;
        int32_t v = i32_in[idx];
        if (inclusive) {
          acc_s += static_cast<uint32_t>(v);
          acc_min = std::min(acc_min, v);
          acc_max = std::max(acc_max, v);
          exp_sum[idx] = static_cast<int32_t>(acc_s);
          exp_min[idx] = acc_min;
          exp_max[idx] = acc_max;
        } else {
          exp_sum[idx] = static_cast<int32_t>(acc_s);
          exp_min[idx] = acc_min;
          exp_max[idx] = acc_max;
          acc_s += static_cast<uint32_t>(v);
          acc_min = std::min(acc_min, v);
          acc_max = std::max(acc_max, v);
        }
      }
      check_int32_values(
          cumsum(ai32, 0, reverse, inclusive, stream), exp_sum, stream);
      check_int32_values(
          cummin(ai32, 0, reverse, inclusive, stream), exp_min, stream);
      check_int32_values(
          cummax(ai32, 0, reverse, inclusive, stream), exp_max, stream);
    }
  }

  // uint32 Sum/Min/Max across wrapping values and sentinels.
  std::vector<uint32_t> u32_in(n);
  for (int i = 0; i < n; ++i) {
    u32_in[i] = static_cast<uint32_t>((i * 13) % 29);
  }
  u32_in[0] = 0u;
  u32_in[513] = 0xffffffffu;
  array au32(u32_in.data(), {n}, uint32);
  for (bool reverse : {false, true}) {
    for (bool inclusive : {true, false}) {
      std::vector<uint32_t> exp_sum(n), exp_min(n), exp_max(n);
      uint32_t acc_s = 0u;
      uint32_t acc_min = 0xffffffffu;
      uint32_t acc_max = 0u;
      for (int step = 0; step < n; ++step) {
        int idx = reverse ? (n - 1 - step) : step;
        uint32_t v = u32_in[idx];
        if (inclusive) {
          acc_s += v;
          acc_min = std::min(acc_min, v);
          acc_max = std::max(acc_max, v);
          exp_sum[idx] = acc_s;
          exp_min[idx] = acc_min;
          exp_max[idx] = acc_max;
        } else {
          exp_sum[idx] = acc_s;
          exp_min[idx] = acc_min;
          exp_max[idx] = acc_max;
          acc_s += v;
          acc_min = std::min(acc_min, v);
          acc_max = std::max(acc_max, v);
        }
      }
      check_uint32_values(
          cumsum(au32, 0, reverse, inclusive, stream), exp_sum, stream);
      check_uint32_values(
          cummin(au32, 0, reverse, inclusive, stream), exp_min, stream);
      check_uint32_values(
          cummax(au32, 0, reverse, inclusive, stream), exp_max, stream);
    }
  }

  // bool->int32 cumsum: non-zero byte-offset slice + non-last axis.
  std::vector<bool> bool_buf(n + 5, false);
  for (int i = 0; i < n + 5; ++i) {
    bool_buf[i] = ((i * 5 + 1) % 3) != 0;
  }
  array abool_full(bool_buf.begin(), {n + 5}, bool_);
  array abool_slice = slice(abool_full, {3}, {3 + n}, stream);
  std::vector<int32_t> exp_bool(n);
  int32_t acc_b = 0;
  for (int i = 0; i < n; ++i) {
    acc_b += bool_buf[3 + i] ? 1 : 0;
    exp_bool[i] = acc_b;
  }
  check_int32_values(
      cumsum(abool_slice, 0, false, true, stream), exp_bool, stream);

  constexpr int cols = 3;
  std::vector<bool> bool_2d(n * cols, false);
  std::vector<int32_t> exp_bool_2d(n * cols, 0);
  for (int c = 0; c < cols; ++c) {
    int32_t acc = 0;
    for (int r = 0; r < n; ++r) {
      bool v = ((r + c * 2) % 4) != 0;
      bool_2d[r * cols + c] = v;
      acc += v ? 1 : 0;
      exp_bool_2d[r * cols + c] = acc;
    }
  }
  array abool_2d(bool_2d.begin(), {n, cols}, bool_);
  check_int32_values(
      cumsum(abool_2d, 0, false, true, stream), exp_bool_2d, stream);
}

TEST_CASE("long integer scans preserve interleaved columns and batch offsets") {
  if (!compute_available()) {
    return;
  }
  const auto stream = gpu_stream();
  constexpr int n = 1025;
  constexpr int cols = 3;
  constexpr int batches = 2;
  constexpr uint32_t seed = 0x93acde21u;
  std::vector<uint32_t> source((batches + 1) * n * cols);
  uint32_t value = seed;
  for (auto& item : source) {
    value = value * 1664525u + 1013904223u;
    item = value;
  }
  const array padded(source.begin(), {batches + 1, n, cols}, uint32);
  const auto input = slice(padded, {1, 0, 0}, {batches + 1, n, cols}, stream);
  std::vector<uint32_t> expected(batches * n * cols);
  for (bool reverse : {false, true}) {
    for (bool inclusive : {false, true}) {
      for (int batch = 0; batch < batches; ++batch) {
        for (int col = 0; col < cols; ++col) {
          uint32_t sum = 0;
          for (int i = 0; i < n; ++i) {
            const int t = reverse ? n - 1 - i : i;
            const int dst = (batch * n + t) * cols + col;
            const auto item = source[n * cols + dst];
            expected[dst] = inclusive ? sum + item : sum;
            sum += item;
          }
        }
      }
      check_uint32_values(
          cumsum(input, 1, reverse, inclusive, stream), expected, stream);
    }
  }
}

TEST_CASE("long-axis workgroup scans cover float cummin, cummax, and non-last axes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int n = 1025;
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();

  std::vector<float> vals(n);
  for (int i = 0; i < n; ++i) {
    vals[i] = static_cast<float>((i % 31) - 15) * 0.25f;
  }
  vals[17] = kInf;
  vals[300] = -kInf;
  vals[612] = kNaN;
  array af32(vals.data(), {n}, float32);

  for (Dtype dt : {float32, float16, bfloat16}) {
    array x = astype(af32, dt, stream);
    for (bool reverse : {false, true}) {
      for (bool inclusive : {true, false}) {
        array gmax = astype(cummax(x, 0, reverse, inclusive, stream), float32, stream);
        array gmin = astype(cummin(x, 0, reverse, inclusive, stream), float32, stream);
        array cmax = cummax(af32, 0, reverse, inclusive, Device::cpu);
        array cmin = cummin(af32, 0, reverse, inclusive, Device::cpu);
        eval({gmax, gmin, cmax, cmin});
        const float* gmax_p = gmax.data<float>();
        const float* cmax_p = cmax.data<float>();
        const float* gmin_p = gmin.data<float>();
        const float* cmin_p = cmin.data<float>();
        for (int i = 0; i < n; ++i) {
          CHECK(std::isnan(gmax_p[i]) == std::isnan(cmax_p[i]));
          if (!std::isnan(cmax_p[i])) {
            CHECK(gmax_p[i] == cmax_p[i]);
          }
          CHECK(std::isnan(gmin_p[i]) == std::isnan(cmin_p[i]));
          if (!std::isnan(cmin_p[i])) {
            CHECK(gmin_p[i] == cmin_p[i]);
          }
        }
      }
    }
  }

  // Non-last axis (axis=0 on (1025, 3)) and strided/flipped last-axis views.
  constexpr int cols = 3;
  std::vector<float> col_vals(n * cols);
  std::vector<float> exp_col_sum(n * cols);
  for (int c = 0; c < cols; ++c) {
    float acc = 0.0f;
    for (int r = 0; r < n; ++r) {
      float v = static_cast<float>(((r + c) % 9) - 4) * 0.125f;
      col_vals[r * cols + c] = v;
      acc += v;
      exp_col_sum[r * cols + c] = acc;
    }
  }
  array acol(col_vals.data(), {n, cols}, float32);
  check_values(cumsum(acol, 0, false, true, stream), exp_col_sum, stream, 1e-4f);

  array flipped = flip(acol, 0, stream);
  array g_flip = cumsum(flipped, 0, false, true, stream);
  array c_flip = cumsum(flipped, 0, false, true, Device::cpu);
  eval({g_flip, c_flip});
  std::vector<float> exp_flip(
      c_flip.data<float>(), c_flip.data<float>() + c_flip.size());
  check_values(g_flip, exp_flip, stream, 1e-4f);

  // Axis-0 float cummax/cummin (parallel fast path) and adversarial FLT_MAX
  // axis-0 float cumsum (stays on serial scan_general, must remain finite).
  array g_col_max = cummax(acol, 0, false, true, stream);
  array c_col_max = cummax(acol, 0, false, true, Device::cpu);
  array g_col_min = cummin(acol, 0, false, true, stream);
  array c_col_min = cummin(acol, 0, false, true, Device::cpu);
  eval({g_col_max, c_col_max, g_col_min, c_col_min});
  for (size_t i = 0; i < g_col_max.size(); ++i) {
    CHECK(g_col_max.data<float>()[i] == c_col_max.data<float>()[i]);
    CHECK(g_col_min.data<float>()[i] == c_col_min.data<float>()[i]);
  }

  constexpr float fmax = std::numeric_limits<float>::max();
  std::vector<float> adv(1024 * 2, 0.0f);
  adv[0 * 2] = fmax;
  adv[4 * 2] = -fmax;
  adv[5 * 2] = -fmax;
  adv[6 * 2] = fmax;
  adv[7 * 2] = fmax;
  array a_adv(adv.data(), {1024, 2}, float32);
  array g_adv = cumsum(a_adv, 0, false, true, stream);
  array c_adv = cumsum(a_adv, 0, false, true, Device::cpu);
  eval({g_adv, c_adv});
  CHECK(std::isfinite(g_adv.data<float>()[8 * 2]));
  CHECK(g_adv.data<float>()[8 * 2] == c_adv.data<float>()[8 * 2]);
}

TEST_CASE("long-axis workgroup scans cover integer cumprod and float logcumsumexp") {
  if (!compute_available()) {
    return;
  }
  Stream stream = default_stream(Device::gpu);
  constexpr int n = 1300;

  // int32 and uint32 cumprod (forward/reverse, inclusive/exclusive, wrapping
  // modular arithmetic and non-last axis).
  std::vector<int32_t> i32_vals(n);
  std::vector<uint32_t> u32_vals(n);
  for (int i = 0; i < n; ++i) {
    int32_t v = ((i * 7 + 3) % 5) - 2;
    if (v == 0 && (i % 97) != 41) {
      v = 3;
    }
    i32_vals[i] = v;
    u32_vals[i] = static_cast<uint32_t>((i * 11 + 1) % 7 + 1);
  }
  array ai32(i32_vals.data(), {n}, int32);
  array au32(u32_vals.data(), {n}, uint32);
  for (bool reverse : {false, true}) {
    for (bool inclusive : {true, false}) {
      array gi = cumprod(ai32, 0, reverse, inclusive, stream);
      array ci = cumprod(ai32, 0, reverse, inclusive, Device::cpu);
      array gu = cumprod(au32, 0, reverse, inclusive, stream);
      array cu = cumprod(au32, 0, reverse, inclusive, Device::cpu);
      eval({gi, ci, gu, cu});
      for (int i = 0; i < n; ++i) {
        CHECK(gi.data<int32_t>()[i] == ci.data<int32_t>()[i]);
        CHECK(gu.data<uint32_t>()[i] == cu.data<uint32_t>()[i]);
      }
    }
  }
  // Non-last axis (axis 0 on [n, 3]) integer cumprod.
  constexpr int cols = 3;
  std::vector<int32_t> i32_2d(n * cols);
  for (int i = 0; i < n * cols; ++i) {
    i32_2d[i] = ((i % 7) - 3) | 1;
  }
  array ai32_2d(i32_2d.data(), {n, cols}, int32);
  array gi2d = cumprod(ai32_2d, 0, false, true, stream);
  array ci2d = cumprod(ai32_2d, 0, false, true, Device::cpu);
  eval({gi2d, ci2d});
  for (size_t i = 0; i < gi2d.size(); ++i) {
    CHECK(gi2d.data<int32_t>()[i] == ci2d.data<int32_t>()[i]);
  }

  // float32, float16, bfloat16 logcumsumexp: forward/reverse, inclusive/
  // exclusive, non-last axis, flipped non-contiguous view, and special values
  // (-inf, +inf, NaN, FLT_MAX).
  std::vector<float> f32_vals(n);
  for (int i = 0; i < n; ++i) {
    f32_vals[i] = -6.0f + static_cast<float>((i * 13) % 29) * 0.45f;
  }
  array af32(f32_vals.data(), {n}, float32);
  for (bool reverse : {false, true}) {
    for (bool inclusive : {true, false}) {
      array g = logcumsumexp(af32, 0, reverse, inclusive, stream);
      array c = logcumsumexp(af32, 0, reverse, inclusive, Device::cpu);
      eval({g, c});
      for (int i = 0; i < n; ++i) {
        float gv = g.data<float>()[i];
        float cv = c.data<float>()[i];
        if (std::isinf(cv)) {
          CHECK(gv == cv);
        } else {
          CHECK(std::abs(gv - cv) <= 1e-4f);
        }
      }
    }
  }

  // float16 and bfloat16 logcumsumexp parity against float32-accumulated CPU
  // reference (matching scan_general.comp's float32 accumulator contract).
  for (Dtype dt : {float16, bfloat16}) {
    array adt = astype(af32, dt, stream);
    array adt_cpu = astype(af32, dt, Device::cpu);
    array g = astype(logcumsumexp(adt, 0, false, true, stream), float32, stream);
    array c = astype(
        astype(
            logcumsumexp(
                astype(adt_cpu, float32, Device::cpu), 0, false, true, Device::cpu),
            dt,
            Device::cpu),
        float32,
        Device::cpu);
    eval({g, c});
    float tol = dt == float16 ? 2e-2f : 1e-1f;
    for (int i = 0; i < n; ++i) {
      CHECK(std::abs(g.data<float>()[i] - c.data<float>()[i]) <= tol);
    }
  }

  // Non-last axis + flipped strided view for float32 logcumsumexp.
  std::vector<float> f32_2d(n * cols);
  for (int i = 0; i < n * cols; ++i) {
    f32_2d[i] = -4.0f + static_cast<float>((i * 7) % 19) * 0.35f;
  }
  array af32_2d(f32_2d.data(), {n, cols}, float32);
  array gf2d = logcumsumexp(af32_2d, 0, true, false, stream);
  array cf2d = logcumsumexp(af32_2d, 0, true, false, Device::cpu);
  array flipped = flip(af32_2d, 0, stream);
  array gflip = logcumsumexp(flipped, 0, false, true, stream);
  array cflip = logcumsumexp(flipped, 0, false, true, Device::cpu);
  eval({gf2d, cf2d, gflip, cflip});
  for (size_t i = 0; i < gf2d.size(); ++i) {
    float gv = gf2d.data<float>()[i];
    float cv = cf2d.data<float>()[i];
    if (std::isinf(cv)) {
      CHECK(gv == cv);
    } else {
      CHECK(std::abs(gv - cv) <= 1e-4f);
    }
    CHECK(std::abs(gflip.data<float>()[i] - cflip.data<float>()[i]) <= 1e-4f);
  }

  // Edge values: leading -inf, finite values, FLT_MAX (stays finite), +inf,
  // and NaN poisoning all subsequent elements.
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  constexpr float pos_inf = std::numeric_limits<float>::infinity();
  constexpr float qnan = std::numeric_limits<float>::quiet_NaN();
  constexpr float fmax = std::numeric_limits<float>::max();
  std::vector<float> edge(1024, neg_inf);
  edge[10] = -2.0f;
  edge[300] = 3.0f;
  edge[512] = fmax;
  edge[700] = pos_inf;
  edge[900] = qnan;
  array aedge(edge.data(), {1024}, float32);
  array gedge = logcumsumexp(aedge, 0, false, true, stream);
  array cedge = logcumsumexp(aedge, 0, false, true, Device::cpu);
  eval({gedge, cedge});
  for (int i = 0; i < 1024; ++i) {
    float gv = gedge.data<float>()[i];
    float cv = cedge.data<float>()[i];
    if (std::isnan(cv)) {
      CHECK(std::isnan(gv));
    } else if (std::isinf(cv)) {
      CHECK(gv == cv);
    } else {
      CHECK(std::abs(gv - cv) <= 1e-4f);
    }
  }
}

TEST_CASE("workgroup-parallel and chunked float Prod and int64/uint64 row reductions") {
  if (!gpu::is_available()) {
    skip("GPU not available");
    return;
  }
  Stream gpu = default_stream(Device::gpu);
  Stream cpu = default_stream(Device::cpu);
  auto& encoder = omarchy::get_command_encoder(gpu);
  const auto& caps = encoder.device().capabilities();

  unsetenv("MLX_OMARCHY_ROW_REDUCE");
  unsetenv("MLX_OMARCHY_ROW_REDUCE_PROD");
  unsetenv("MLX_OMARCHY_ROW_REDUCE_I64");

  // 1) Float Prod: single-pass (1027) and multi-chunk (40003) across f32/f16/bf16,
  // including non-zero sliced offset and IEEE edge cases (-0.0, NaN, inf*0).
  std::vector<Dtype> float_dtypes = {float32};
  if (caps.storage_buffer_16bit_access && caps.shader_float16) {
    float_dtypes.push_back(float16);
  }
  if (caps.storage_buffer_16bit_access && caps.shader_int16) {
    float_dtypes.push_back(bfloat16);
  }
  for (Dtype dt : float_dtypes) {
    for (int cols : {1027, 40003}) {
      const int rows = 3;
      std::vector<float> host(static_cast<size_t>(rows) * cols, 1.0f);
      // Plant a handful of non-1 factors per row so the product stays finite
      // and non-trivial across all 3 dtypes without overflowing f16.
      for (int r = 0; r < rows; ++r) {
        host[r * cols + 0] = (r % 2 == 0) ? 1.5f : -1.25f;
        host[r * cols + 3] = 0.5f;
        host[r * cols + 257] = -2.0f;
        host[r * cols + cols / 2] = 1.25f;
        host[r * cols + cols - 1] = 0.75f;
      }
      array x_f32(host.data(), Shape{rows, cols}, float32);
      array x = astype(x_f32, dt, gpu);
      eval({x});

      // Test both full view and row-sliced non-zero offset view.
      for (int row_start : {0, 1}) {
        array xv = row_start == 0
            ? x
            : slice(x, {row_start, 0}, {rows, cols}, gpu);
        array g_fast = prod(xv, std::vector<int>{1}, false, gpu);
        eval({g_fast});
        encoder.synchronize();
        const int64_t k_fast =
            omarchy::trace::counters().last_dispatched_kernel.load();
        const auto expected_k = cols > 16384
            ? (dt == float32 ? omarchy::ComputeKernel::ReduceRowProdMergeF32
               : dt == float16
                   ? omarchy::ComputeKernel::ReduceRowProdMergeF16
                   : omarchy::ComputeKernel::ReduceRowProdMergeBF16)
            : (dt == float32 ? omarchy::ComputeKernel::ReduceRowProdSingleF32
               : dt == float16
                   ? omarchy::ComputeKernel::ReduceRowProdSingleF16
                   : omarchy::ComputeKernel::ReduceRowProdSingleBF16);
        CHECK_EQ(k_fast, static_cast<int64_t>(expected_k));

        setenv("MLX_OMARCHY_ROW_REDUCE_PROD", "0", 1);
        array g_base = prod(xv, std::vector<int>{1}, false, gpu);
        eval({g_base});
        encoder.synchronize();
        const int64_t k_base =
            omarchy::trace::counters().last_dispatched_kernel.load();
        unsetenv("MLX_OMARCHY_ROW_REDUCE_PROD");
        CHECK_NE(k_base, static_cast<int64_t>(expected_k));

        array c_ref = prod(xv, std::vector<int>{1}, false, cpu);
        array gf = astype(g_fast, float32, cpu);
        array gb = astype(g_base, float32, cpu);
        array cf = astype(c_ref, float32, cpu);
        eval({gf, gb, cf});
        const float tol = dt == float32 ? 1e-5f : 1e-2f;
        for (int i = 0; i < static_cast<int>(gf.size()); ++i) {
          CHECK(std::abs(gf.data<float>()[i] - cf.data<float>()[i]) <= tol);
          CHECK(std::abs(gf.data<float>()[i] - gb.data<float>()[i]) <= tol);
        }
      }
    }
  }

  // Float32 Prod IEEE edge cases across chunks: -0.0 sign, inf*0 -> NaN, NaN.
  {
    constexpr int cols = 20003;
    std::vector<float> edge(3 * cols, 1.0f);
    edge[0 * cols + 17000] = -0.0f; // row 0: +1 * -0.0 = -0.0
    edge[1 * cols + 10] = std::numeric_limits<float>::infinity();
    edge[1 * cols + 19000] = 0.0f; // row 1: inf * 0 = NaN
    edge[2 * cols + 18000] = std::numeric_limits<float>::quiet_NaN();
    array xe(edge.data(), Shape{3, cols}, float32);
    array ge = prod(xe, std::vector<int>{1}, false, gpu);
    eval({ge});
    CHECK(ge.data<float>()[0] == 0.0f);
    CHECK(std::signbit(ge.data<float>()[0]));
    CHECK(std::isnan(ge.data<float>()[1]));
    CHECK(std::isnan(ge.data<float>()[2]));
  }

  // 2) int64 and uint64 row reductions (Sum/Prod/Min/Max), single-pass & chunked.
  if (caps.shader_int64) {
    for (int cols : {1027, 40003}) {
      const int rows = 3;
      std::vector<int64_t> i64_host(static_cast<size_t>(rows) * cols, 1);
      std::vector<uint64_t> u64_host(static_cast<size_t>(rows) * cols, 1ULL);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          int64_t v = ((c % 7) - 3) + r;
          i64_host[r * cols + c] = (c % 500 == 0) ? (v == 0 ? 3 : v) : 1;
          u64_host[r * cols + c] = (c % 500 == 0) ? static_cast<uint64_t>(c + r + 2) : 1ULL;
        }
        i64_host[r * cols + 13] = (r == 0)
            ? std::numeric_limits<int64_t>::min()
            : std::numeric_limits<int64_t>::max();
        u64_host[r * cols + 13] = (r == 0)
            ? 0ULL
            : std::numeric_limits<uint64_t>::max();
      }
      array xi(i64_host.data(), Shape{rows, cols}, int64);
      array xu(u64_host.data(), Shape{rows, cols}, uint64);
      eval({xi, xu});

      for (int row_start : {0, 1}) {
        array xvi = row_start == 0 ? xi : slice(xi, {row_start, 0}, {rows, cols}, gpu);
        array xvu = row_start == 0 ? xu : slice(xu, {row_start, 0}, {rows, cols}, gpu);

        const auto expect_i64 = cols > 16384
            ? omarchy::ComputeKernel::ReduceRowI64Merge
            : omarchy::ComputeKernel::ReduceRowI64Chunk;
        const auto expect_u64 = cols > 16384
            ? omarchy::ComputeKernel::ReduceRowU64Merge
            : omarchy::ComputeKernel::ReduceRowU64Chunk;

        auto verify_all_ops = [&](const array& xv, omarchy::ComputeKernel expect_k) {
          std::vector<std::pair<array, array>> pairs = {
              {sum(xv, std::vector<int>{1}, false, gpu),
               sum(xv, std::vector<int>{1}, false, cpu)},
              {prod(xv, std::vector<int>{1}, false, gpu),
               prod(xv, std::vector<int>{1}, false, cpu)},
              {min(xv, std::vector<int>{1}, false, gpu),
               min(xv, std::vector<int>{1}, false, cpu)},
              {max(xv, std::vector<int>{1}, false, gpu),
               max(xv, std::vector<int>{1}, false, cpu)},
          };
          for (size_t op_i = 0; op_i < pairs.size(); ++op_i) {
            eval({pairs[op_i].first});
            encoder.synchronize();
            CHECK_EQ(
                omarchy::trace::counters().last_dispatched_kernel.load(),
                static_cast<int64_t>(expect_k));
            eval({pairs[op_i].second});
            CHECK(array_equal(pairs[op_i].first, pairs[op_i].second, false, cpu)
                      .item<bool>());
          }
          // Verify kill switch falls back off ReduceRow{I64,U64}*.
          setenv("MLX_OMARCHY_ROW_REDUCE_I64", "0", 1);
          array g_off = sum(xv, std::vector<int>{1}, false, gpu);
          eval({g_off});
          encoder.synchronize();
          const int64_t k_off =
              omarchy::trace::counters().last_dispatched_kernel.load();
          unsetenv("MLX_OMARCHY_ROW_REDUCE_I64");
          CHECK_NE(k_off, static_cast<int64_t>(expect_k));
          CHECK(array_equal(g_off, pairs[0].second, false, cpu).item<bool>());
        };

        verify_all_ops(xvi, expect_i64);
        verify_all_ops(xvu, expect_u64);
      }
    }
  }
}

TEST_CASE("single-pass reduce skips scratch budget and row prod cancels adjacent pairs") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();

  // 1. Alternating large/small adjacent pairs in row Prod (single-pass and
  //    two-phase chunked) must cancel within each vector load instead of
  //    overflowing strided SIMD lanes into inf * 0 = NaN.
  {
    auto check_alt_prod = [&](Dtype dt, int n, float hi, float lo,
                              omarchy::ComputeKernel expect_k) {
      std::vector<float> vals(static_cast<size_t>(2) * n);
      for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < n; ++i) {
          vals[static_cast<size_t>(row) * n + i] = ((i + row) % 2 == 0) ? hi : lo;
        }
      }
      array a = astype(array(vals.data(), {2, n}, float32), dt, stream);
      eval(a);
      array g = prod(a, {1}, false, stream);
      eval(g);
      encoder.synchronize();
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(expect_k));
      array gf = astype(g, float32, stream);
      eval(gf);
      const float* gp = gf.data<float>();
      CHECK_EQ(gp[0], 1.0f);
      CHECK_EQ(gp[1], 1.0f);
    };

    const float hi80 = std::ldexp(1.0f, 80);
    const float lo80 = std::ldexp(1.0f, -80);
    // Single-pass (N = 2048, 4096) and chunked two-phase (N = 131072).
    check_alt_prod(
        float32, 2048, hi80, lo80, omarchy::ComputeKernel::ReduceRowProdSingleF32);
    check_alt_prod(
        float32, 131072, hi80, lo80, omarchy::ComputeKernel::ReduceRowProdMergeF32);
    if (caps.storage_buffer_16bit_access && caps.shader_int16) {
      check_alt_prod(
          bfloat16, 4096, hi80, lo80, omarchy::ComputeKernel::ReduceRowProdSingleBF16);
      check_alt_prod(
          bfloat16, 131072, hi80, lo80, omarchy::ComputeKernel::ReduceRowProdMergeBF16);
    }
    if (caps.storage_buffer_16bit_access && caps.shader_float16) {
      const float hi14 = std::ldexp(1.0f, 14);
      const float lo14 = std::ldexp(1.0f, -14);
      check_alt_prod(
          float16, 16384, hi14, lo14, omarchy::ComputeKernel::ReduceRowProdSingleF16);
      check_alt_prod(
          float16, 131072, hi14, lo14, omarchy::ComputeKernel::ReduceRowProdMergeF16);
    }
    // Unaligned slices (offset = 1, 2, 3) must also cancel head/tail pairs.
    {
      constexpr int n = 2048;
      std::vector<float> vals(n + 4);
      for (int i = 0; i < n + 4; ++i) {
        vals[i] = (i % 2 == 0) ? hi80 : lo80;
      }
      array base(vals.data(), {n + 4}, float32);
      eval(base);
      for (int off : {1, 2, 3}) {
        array view = reshape(slice(base, {off}, {off + n}, stream), {1, n}, stream);
        array g = prod(view, {1}, false, stream);
        eval(g);
        CHECK_EQ(g.data<float>()[0], 1.0f);
      }
    }
  }

  // 2. Single-pass reduce_general with output_size > 2^25 (33,554,433 > 33,554,432)
  //    previously threw "reduction split exceeds scratch budget" and allocated
  //    an unused >128 MiB scratch buffer despite chunks == 1 writing straight to out.
  {
    constexpr int rows = (1 << 25) + 1;
    // Broadcast a tiny [1, 2] bool buffer so memory stays ~32 MiB (output only).
    bool seed[2] = {false, true};
    array base(seed, {1, 2}, bool_);
    array big = broadcast_to(base, {rows, 2}, stream);
    array g_any = any(big, {1}, false, stream);
    eval(g_any);
    const bool* ap = g_any.data<bool>();
    for (int idx : {0, 1, (1 << 25) - 1, 1 << 25}) {
      CHECK(ap[idx]);
    }
  }

  // 3. Single-pass reduce_suffix with nonzero values produces exact results
  //    without allocating output-sized scratch.
  {
    constexpr int rows = 16384;
    std::vector<float> vals(static_cast<size_t>(rows) * 4u);
    for (int r = 0; r < rows; ++r) {
      float base = float((r % 31) - 15);
      vals[static_cast<size_t>(r) * 4u + 0] = base;
      vals[static_cast<size_t>(r) * 4u + 1] = 1.0f;
      vals[static_cast<size_t>(r) * 4u + 2] = 2.0f;
      vals[static_cast<size_t>(r) * 4u + 3] = 3.0f;
    }
    array a(vals.data(), {rows, 4}, float32);
    eval(a);
    array g = sum(a, {1}, false, stream);
    eval(g);
    encoder.synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ReduceF32));
    const float* gp = g.data<float>();
    for (int r : {0, 1, 1234, rows - 1}) {
      CHECK_EQ(gp[r], float((r % 31) - 15) + 6.0f);
    }
  }
}

TEST_CASE("coalesced tiled int32 uint32 bool column reduction matches cpu and kill switch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Stream cpu = new_stream(Device::cpu);

  // Single-pass (R < 512) and two-phase chunked (R >= 512) 2-D [R, C]
  // including non-multiple-of-32 and non-multiple-of-4 column counts, plus
  // 3-D batched [B, R, C] middle-axis reductions.
  struct Case2D {
    int R, C;
  };
  std::vector<Case2D> cases2d{{32, 37}, {64, 128}, {1031, 67}, {2053, 35}};
  for (const auto& c : cases2d) {
    std::vector<int32_t> idata(c.R * c.C);
    std::vector<uint32_t> udata(c.R * c.C);
    std::vector<bool> bdata(c.R * c.C);
    for (int i = 0; i < c.R * c.C; ++i) {
      int32_t v = static_cast<int32_t>(((i * 1103515245u + 12345u) >> 16) % 21u) - 10;
      idata[i] = v;
      udata[i] = static_cast<uint32_t>((i * 2654435761u) % 23u);
      bdata[i] = ((i * 7 + i / c.C) % 13) == 0;
    }
    // Pin extreme edges and all-true / all-false columns for bool Any/All.
    idata[0] = std::numeric_limits<int32_t>::min();
    idata[1] = std::numeric_limits<int32_t>::max();
    udata[0] = std::numeric_limits<uint32_t>::max();
    udata[1] = 0u;
    for (int r = 0; r < c.R; ++r) {
      bdata[r * c.C + 0] = false;              // col 0: all false
      bdata[r * c.C + 1] = true;               // col 1: all true
      bdata[r * c.C + 2] = (r == c.R - 1);     // col 2: last row only true
      bdata[r * c.C + 3] = (r != c.R / 2);     // col 3: single false in middle
      idata[r * c.C + 2] = (r == c.R - 1) ? 7 : 0;
      idata[r * c.C + 3] = (r != c.R / 2) ? -3 : 0;
    }

    array ai(idata.data(), {c.R, c.C}, int32);
    array au(udata.data(), {c.R, c.C}, uint32);
    std::vector<uint8_t> bbytes(c.R * c.C);
    for (int i = 0; i < c.R * c.C; ++i) bbytes[i] = bdata[i] ? 1 : 0;
    array ab(reinterpret_cast<const bool*>(bbytes.data()), {c.R, c.C}, bool_);

    auto check_i32 = [&](array g, array ref) {
      eval({g, ref});
      REQUIRE_EQ(g.size(), ref.size());
      for (size_t i = 0; i < g.size(); ++i) {
        CHECK_EQ(g.data<int32_t>()[i], ref.data<int32_t>()[i]);
      }
    };
    auto check_u32 = [&](array g, array ref) {
      eval({g, ref});
      REQUIRE_EQ(g.size(), ref.size());
      for (size_t i = 0; i < g.size(); ++i) {
        CHECK_EQ(g.data<uint32_t>()[i], ref.data<uint32_t>()[i]);
      }
    };
    auto check_bool = [&](array g, array ref) {
      eval({g, ref});
      REQUIRE_EQ(g.size(), ref.size());
      for (size_t i = 0; i < g.size(); ++i) {
        CHECK_EQ(g.data<bool>()[i], ref.data<bool>()[i]);
      }
    };

    check_i32(sum(ai, 0, false, stream), sum(ai, 0, false, cpu));
    check_i32(min(ai, 0, false, stream), min(ai, 0, false, cpu));
    check_i32(max(ai, 0, false, stream), max(ai, 0, false, cpu));
    check_i32(prod(ai, 0, false, stream), prod(ai, 0, false, cpu));
    check_bool(any(ai, 0, false, stream), any(ai, 0, false, cpu));
    check_bool(all(ai, 0, false, stream), all(ai, 0, false, cpu));

    check_u32(sum(au, 0, false, stream), sum(au, 0, false, cpu));
    check_u32(min(au, 0, false, stream), min(au, 0, false, cpu));
    check_u32(max(au, 0, false, stream), max(au, 0, false, cpu));
    check_u32(prod(au, 0, false, stream), prod(au, 0, false, cpu));
    check_bool(any(au, 0, false, stream), any(au, 0, false, cpu));
    check_bool(all(au, 0, false, stream), all(au, 0, false, cpu));

    check_i32(sum(ab, 0, false, stream), sum(ab, 0, false, cpu));
    check_bool(any(ab, 0, false, stream), any(ab, 0, false, cpu));
    check_bool(all(ab, 0, false, stream), all(ab, 0, false, cpu));
    check_bool(min(ab, 0, false, stream), min(ab, 0, false, cpu));
    check_bool(max(ab, 0, false, stream), max(ab, 0, false, cpu));
  }

  // Batched 3-D [B, R, C] middle-axis reductions (both C % 4 == 0 and C % 4 != 0)
  // plus strided column-window slice (row_stride > C) and non-zero offset slice.
  {
    const int B = 3, R = 600, C = 40;
    std::vector<int32_t> idata(B * R * C);
    std::vector<uint8_t> bbytes(B * R * C);
    for (int i = 0; i < B * R * C; ++i) {
      idata[i] = static_cast<int32_t>((i * 17) % 19) - 9;
      bbytes[i] = ((i * 5 + 3) % 11 == 0) ? 1 : 0;
    }
    array ai(idata.data(), {B, R, C}, int32);
    array ab(reinterpret_cast<const bool*>(bbytes.data()), {B, R, C}, bool_);

    array gi = sum(ai, 1, false, stream);
    array ci = sum(ai, 1, false, cpu);
    array gb_any = any(ab, 1, false, stream);
    array cb_any = any(ab, 1, false, cpu);
    array gb_all = all(ab, 1, false, stream);
    array cb_all = all(ab, 1, false, cpu);
    // Strided window slice with non-zero offset and row_stride = C > 24.
    array ai_sl = slice(ai, {1, 5, 4}, {3, 550, 28}, stream);
    array gi_sl = max(ai_sl, 1, false, stream);
    array ci_sl = max(ai_sl, 1, false, cpu);
    // Batched bool with C % 4 != 0 must safely fall back to reduce_general.
    array ab_odd = slice(ab, {0, 0, 0}, {B, R, 37}, stream);
    array gb_odd = any(ab_odd, 1, false, stream);
    array cb_odd = any(ab_odd, 1, false, cpu);
    eval({gi, ci, gb_any, cb_any, gb_all, cb_all, gi_sl, ci_sl, gb_odd, cb_odd});
    for (size_t i = 0; i < gi.size(); ++i) {
      CHECK_EQ(gi.data<int32_t>()[i], ci.data<int32_t>()[i]);
      CHECK_EQ(gb_any.data<bool>()[i], cb_any.data<bool>()[i]);
      CHECK_EQ(gb_all.data<bool>()[i], cb_all.data<bool>()[i]);
    }
    for (size_t i = 0; i < gi_sl.size(); ++i) {
      CHECK_EQ(gi_sl.data<int32_t>()[i], ci_sl.data<int32_t>()[i]);
    }
    for (size_t i = 0; i < gb_odd.size(); ++i) {
      CHECK_EQ(gb_odd.data<bool>()[i], cb_odd.data<bool>()[i]);
    }

    // Kill switch parity check.
    setenv("MLX_OMARCHY_NO_REDUCE_COL_INT", "1", 1);
    array gi_fb = sum(ai, 1, false, stream);
    array gb_fb = any(ab, 1, false, stream);
    eval({gi_fb, gb_fb});
    unsetenv("MLX_OMARCHY_NO_REDUCE_COL_INT");
    for (size_t i = 0; i < gi.size(); ++i) {
      CHECK_EQ(gi_fb.data<int32_t>()[i], gi.data<int32_t>()[i]);
      CHECK_EQ(gb_fb.data<bool>()[i], gb_any.data<bool>()[i]);
    }
  }
}
TEST_CASE("long-axis int64/uint64, narrow-int, and bool scans match CPU bit-identically") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int n = 2051;
  const int cols = 3;

  // 1. int64 & uint64 Sum/Prod/Min/Max across all 4 (reverse, inclusive) modes
  //    and non-last axis (axis 0), including signed/unsigned extremes and wrap.
  if (omarchy::get_command_encoder(stream).device().capabilities().shader_int64) {
    std::vector<int64_t> i64_vals(n * cols);
    std::vector<uint64_t> u64_vals(n * cols);
    uint64_t state = 0x123456789abcdef0ULL;
    for (int i = 0; i < n * cols; ++i) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      i64_vals[i] = static_cast<int64_t>(state);
      u64_vals[i] = state;
    }
    i64_vals[0] = std::numeric_limits<int64_t>::max();
    i64_vals[1] = std::numeric_limits<int64_t>::min();
    i64_vals[2] = -1;
    i64_vals[3] = 0;
    u64_vals[0] = std::numeric_limits<uint64_t>::max();
    u64_vals[1] = 0;
    u64_vals[2] = 1;

    array ai64(i64_vals.data(), {cols, n}, int64);
    array au64(u64_vals.data(), {cols, n}, uint64);
    array ai64_ax0(i64_vals.data(), {n, cols}, int64);
    for (bool rev : {false, true}) {
      for (bool inc : {false, true}) {
        for (int op = 0; op < 4; ++op) {
          auto run_op = [op, rev, inc](const array& a, int ax, StreamOrDevice s) {
            if (op == 0) return cumsum(a, ax, rev, inc, s);
            if (op == 1) return cumprod(a, ax, rev, inc, s);
            if (op == 2) return cummin(a, ax, rev, inc, s);
            return cummax(a, ax, rev, inc, s);
          };
          array gi = run_op(ai64, 1, stream);
          array ci = run_op(ai64, 1, Device::cpu);
          array gu = run_op(au64, 1, stream);
          array cu = run_op(au64, 1, Device::cpu);
          eval({gi, ci, gu, cu});
          CHECK_EQ(std::memcmp(gi.data<void>(), ci.data<void>(), gi.nbytes()), 0);
          CHECK_EQ(std::memcmp(gu.data<void>(), cu.data<void>(), gu.nbytes()), 0);
        }
      }
    }
    array gi0 = cumsum(ai64_ax0, 0, true, false, stream);
    array ci0 = cumsum(ai64_ax0, 0, true, false, Device::cpu);
    array gp0 = cumprod(ai64_ax0, 0, false, true, stream);
    array cp0 = cumprod(ai64_ax0, 0, false, true, Device::cpu);
    eval({gi0, ci0, gp0, cp0});
    CHECK_EQ(std::memcmp(gi0.data<void>(), ci0.data<void>(), gi0.nbytes()), 0);
    CHECK_EQ(std::memcmp(gp0.data<void>(), cp0.data<void>(), gp0.nbytes()), 0);
  }

  // 2. Narrow integers (int8/uint8/int16/uint16): Sum/Prod/Min/Max across
  //    last axis, non-last axis, and unaligned slice offsets (modular wrap).
  auto check_narrow_dtype = [&](Dtype dt) {
    const int total = n * cols;
    std::vector<int32_t> raw(total);
    uint32_t s = 0x9e3779b9u ^ static_cast<uint32_t>(dt.size());
    for (int i = 0; i < total; ++i) {
      s = s * 1664525u + 1013904223u;
      raw[i] = static_cast<int32_t>(s);
    }
    array base_i32(raw.data(), {cols, n}, int32);
    array a_last = astype(base_i32, dt, Device::cpu);
    array a_ax0 = reshape(a_last, {n, cols}, Device::cpu);
    eval({a_last, a_ax0});
    for (bool rev : {false, true}) {
      for (bool inc : {false, true}) {
        for (int op = 0; op < 4; ++op) {
          auto run_op = [op, rev, inc](const array& a, int ax, StreamOrDevice st) {
            if (op == 0) return cumsum(a, ax, rev, inc, st);
            if (op == 1) return cumprod(a, ax, rev, inc, st);
            if (op == 2) return cummin(a, ax, rev, inc, st);
            return cummax(a, ax, rev, inc, st);
          };
          array gl = run_op(a_last, 1, stream);
          array cl = run_op(a_last, 1, Device::cpu);
          array g0 = run_op(a_ax0, 0, stream);
          array c0 = run_op(a_ax0, 0, Device::cpu);
          eval({gl, cl, g0, c0});
          CHECK_EQ(std::memcmp(gl.data<void>(), cl.data<void>(), gl.nbytes()), 0);
          CHECK_EQ(std::memcmp(g0.data<void>(), c0.data<void>(), g0.nbytes()), 0);
        }
      }
    }
    // Unaligned slice offset on narrow integer
    array sl = slice(a_last, {0, 3}, {1, 1028}, stream);
    array gsl = cumsum(sl, 1, false, true, stream);
    array csl = cumsum(sl, 1, false, true, Device::cpu);
    eval({gsl, csl});
    CHECK_EQ(std::memcmp(gsl.data<void>(), csl.data<void>(), gsl.nbytes()), 0);
  };
  for (Dtype dt : {int8, uint8, int16, uint16}) {
    check_narrow_dtype(dt);
  }

  // 3. bool cumprod/cummin/cummax across all (reverse, inclusive) modes & axes.
  std::vector<uint8_t> b_vals(n * cols, 1u);
  b_vals[10] = 0u;
  b_vals[n + 1500] = 0u;
  b_vals[2 * n] = 0u;
  std::vector<bool> b_vec(n * cols);
  for (int i = 0; i < n * cols; ++i) {
    b_vec[i] = b_vals[i] != 0u;
  }
  array ab_last(b_vec.begin(), {cols, n}, bool_);
  array ab_ax0 = transpose(ab_last, Device::cpu);
  eval({ab_last, ab_ax0});
  for (bool rev : {false, true}) {
    for (bool inc : {false, true}) {
      for (int op = 1; op < 4; ++op) {
        auto run_op = [op, rev, inc](const array& a, int ax, StreamOrDevice st) {
          if (op == 1) return cumprod(a, ax, rev, inc, st);
          if (op == 2) return cummin(a, ax, rev, inc, st);
          return cummax(a, ax, rev, inc, st);
        };
        array gl = run_op(ab_last, 1, stream);
        array cl = run_op(ab_last, 1, Device::cpu);
        array g0 = run_op(ab_ax0, 0, stream);
        array c0 = run_op(ab_ax0, 0, Device::cpu);
        eval({gl, cl, g0, c0});
        CHECK_EQ(std::memcmp(gl.data<void>(), cl.data<void>(), gl.nbytes()), 0);
        CHECK_EQ(std::memcmp(g0.data<void>(), c0.data<void>(), g0.nbytes()), 0);
      }
    }
  }
}

TEST_CASE("coalesced 2-D tiled batched middle-axis and strided float column reductions") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();

  auto expected_kernel = [](Dtype dt, bool multi_chunk) {
    if (multi_chunk) {
      return dt == float32 ? omarchy::ComputeKernel::ReduceColCombineF32
          : dt == float16  ? omarchy::ComputeKernel::ReduceColCombineF16
                           : omarchy::ComputeKernel::ReduceColCombineBF16;
    }
    return dt == float32 ? omarchy::ComputeKernel::ReduceColChunkF32
        : dt == float16  ? omarchy::ComputeKernel::ReduceColChunkF16
                         : omarchy::ComputeKernel::ReduceColChunkBF16;
  };

  // Host double-precision [B, R, C] reference over the exact quantized input
  // values (avoids Device::cpu so the test runs in MLX_BUILD_CPU=OFF builds).
  auto check_case = [&](const array& inp, const std::vector<int>& axes, int B,
                        int R, int C, bool multi_chunk, double rel_tol) {
    array inp_f32 = contiguous(astype(inp, float32, stream), false, stream);
    eval(inp_f32);
    const float* hp = inp_f32.data<float>();
    const auto expect_k = expected_kernel(inp.dtype(), multi_chunk);

    for (int op = 0; op < 4; ++op) {
      array g = op == 0 ? sum(inp, axes, false, stream)
          : op == 1     ? prod(inp, axes, false, stream)
          : op == 2     ? min(inp, axes, false, stream)
                        : max(inp, axes, false, stream);
      eval(g);
      encoder.synchronize();
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(expect_k));

      array gf = astype(g, float32, stream);
      eval(gf);
      const float* gp = gf.data<float>();
      for (int b = 0; b < B; ++b) {
        for (int c = 0; c < C; ++c) {
          double ref = op == 0 ? 0.0 : (op == 1 ? 1.0 : 0.0);
          for (int r = 0; r < R; ++r) {
            double v = double(hp[(static_cast<size_t>(b) * R + r) * C + c]);
            if (op == 0) {
              ref += v;
            } else if (op == 1) {
              ref *= v;
            } else if (op == 2) {
              ref = r == 0 ? v : std::min(ref, v);
            } else {
              ref = r == 0 ? v : std::max(ref, v);
            }
          }
          double got = double(gp[static_cast<size_t>(b) * C + c]);
          double scale = std::max(1.0, std::abs(ref));
          CHECK_LE(std::abs(got - ref), rel_tol * scale);
        }
      }
    }
  };

  auto make_vals = [](size_t n, float lo, float hi, uint32_t seed) {
    std::vector<float> vals(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      float u = float(s >> 8) * (1.0f / float(1u << 24));
      vals[i] = lo + (hi - lo) * u;
    }
    return vals;
  };

  std::vector<Dtype> float_dtypes = {float32};
  if (caps.storage_buffer_16bit_access && caps.shader_float16) {
    float_dtypes.push_back(float16);
  }
  if (caps.storage_buffer_16bit_access && caps.shader_int16) {
    float_dtypes.push_back(bfloat16);
  }

  for (Dtype dt : float_dtypes) {
    double tol = dt == float32 ? 1e-4 : (dt == float16 ? 2e-2 : 5e-2);
    // Single-pass batched [B, R, C] = (5, 64, 37)
    {
      auto v = make_vals(5u * 64u * 37u, 0.96f, 1.04f, 0x101u);
      array a = astype(array(v.data(), {5, 64, 37}, float32), dt, stream);
      eval(a);
      check_case(a, {1}, 5, 64, 37, false, tol);
    }
    // Multi-chunk batched [B, R, C] = (4, 1024, 35)
    {
      auto v = make_vals(4u * 1024u * 35u, 0.998f, 1.002f, 0x202u);
      array a = astype(array(v.data(), {4, 1024, 35}, float32), dt, stream);
      eval(a);
      check_case(a, {1}, 4, 1024, 35, true, tol);
    }
    // 4-D NHWC spatial pooling (3, 16, 16, 36) over axes={1, 2}
    {
      auto v = make_vals(3u * 16u * 16u * 36u, 0.99f, 1.01f, 0x303u);
      array a = astype(array(v.data(), {3, 16, 16, 36}, float32), dt, stream);
      eval(a);
      check_case(a, {1, 2}, 3, 256, 36, false, tol);
    }
  }

  // 2. Strided views (x[:, ::2, :] and non-zero offset slice) + broadcast
  //    stride-0 along reduced axis AND along batch axis.
  {
    auto v = make_vals(6u * 1200u * 40u, 0.998f, 1.002f, 0x404u);
    array base(v.data(), {6, 1200, 40}, float32);
    eval(base);
    array stride2 = slice(base, {0, 0, 0}, {6, 1200, 40}, {1, 2, 1}, stream);
    array off_stride3 =
        slice(base, {1, 5, 0}, {6, 1200, 40}, {1, 3, 1}, stream);
    array bcast_r_src = slice(base, {0, 0, 0}, {6, 1, 40}, stream);
    array bcast_r = broadcast_to(bcast_r_src, {6, 600, 40}, stream);
    array bcast_b_src = slice(base, {0, 0, 0}, {1, 600, 40}, stream);
    array bcast_b = broadcast_to(bcast_b_src, {5, 600, 40}, stream);
    check_case(stride2, {1}, 6, 600, 40, true, 1e-4);
    check_case(off_stride3, {1}, 5, 399, 40, false, 1e-4);
    check_case(bcast_r, {1}, 6, 600, 40, true, 1e-4);
    check_case(bcast_b, {1}, 5, 600, 40, true, 1e-4);
  }

  // 3. Batch grid-stride past 65535 workgroups along Z in BOTH single-pass
  //    (R=32) and multi-chunk combine (R=520 via broadcast): (65540, R, 2).
  {
    constexpr int B = 65540;
    constexpr int C = 2;
    std::vector<float> vals(static_cast<size_t>(B) * 32u * C);
    std::vector<float> row0(static_cast<size_t>(B) * C);
    for (int b = 0; b < B; ++b) {
      float bv = float(b % 17) - 8.0f;
      row0[static_cast<size_t>(b) * C + 0] = bv;
      row0[static_cast<size_t>(b) * C + 1] = -bv + 0.5f;
      for (int r = 0; r < 32; ++r) {
        vals[(static_cast<size_t>(b) * 32u + r) * C + 0] = bv + float(r);
        vals[(static_cast<size_t>(b) * 32u + r) * C + 1] =
            -bv + float(r) * 0.5f;
      }
    }
    array big(vals.data(), {B, 32, C}, float32);
    eval(big);
    array g_sum = sum(big, {1}, false, stream);
    eval(g_sum);
    encoder.synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ReduceColChunkF32));
    array g_max = max(big, {1}, false, stream);
    eval(g_max);
    const float* gs = g_sum.data<float>();
    const float* gm = g_max.data<float>();
    for (int b : {0, 1, 65534, 65535, 65539}) {
      float bv = float(b % 17) - 8.0f;
      CHECK_EQ(gs[b * C + 0], 32.0f * bv + 496.0f);
      CHECK_EQ(gs[b * C + 1], -32.0f * bv + 248.0f);
      CHECK_EQ(gm[b * C + 0], bv + 31.0f);
      CHECK_EQ(gm[b * C + 1], -bv + 15.5f);
    }

    // Multi-chunk Z-grid-stride (R=520 > 512 -> chunks=2 -> ReduceColCombineF32)
    array bcast_base(row0.data(), {B, 1, C}, float32);
    array big_mc = broadcast_to(bcast_base, {B, 520, C}, stream);
    array g_mc = sum(big_mc, {1}, false, stream);
    eval(g_mc);
    encoder.synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ReduceColCombineF32));
    const float* gmc = g_mc.data<float>();
    for (int b : {0, 1, 65534, 65535, 65539}) {
      float bv = float(b % 17) - 8.0f;
      CHECK_EQ(gmc[b * C + 0], 520.0f * bv);
      CHECK_EQ(gmc[b * C + 1], 520.0f * (-bv + 0.5f));
    }
  }

  // 4. Alternating 2^80 / 2^-80 batched Prod stays exact 1.0 (no inf * 0 = NaN),
  //    plus Min/Max NaN propagation and last -0.0 tie-breaking.
  {
    std::vector<float> alt(4u * 1024u * 36u);
    for (int b = 0; b < 4; ++b) {
      for (int r = 0; r < 1024; ++r) {
        float val = (r % 2 == 0) ? std::ldexp(1.0f, 80) : std::ldexp(1.0f, -80);
        for (int c = 0; c < 36; ++c) {
          alt[(static_cast<size_t>(b) * 1024u + r) * 36u + c] = val;
        }
      }
    }
    array alt_arr(alt.data(), {4, 1024, 36}, float32);
    array g_alt = prod(alt_arr, {1}, false, stream);
    eval(g_alt);
    encoder.synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ReduceColCombineF32));
    const float* ap = g_alt.data<float>();
    for (size_t i = 0; i < g_alt.size(); ++i) {
      CHECK_EQ(ap[i], 1.0f);
    }

    std::vector<float> edge(3u * 600u * 36u, 0.0f);
    edge[(0u * 600u + 599u) * 36u + 0u] = -0.0f;
    edge[(1u * 600u + 100u) * 36u + 5u] = std::numeric_limits<float>::quiet_NaN();
    edge[(2u * 600u + 550u) * 36u + 33u] = std::numeric_limits<float>::quiet_NaN();
    array edge_arr(edge.data(), {3, 600, 36}, float32);
    array g_min = min(edge_arr, {1}, false, stream);
    array g_max = max(edge_arr, {1}, false, stream);
    eval({g_min, g_max});
    const float* minp = g_min.data<float>();
    const float* maxp = g_max.data<float>();
    CHECK(std::signbit(minp[0]));
    CHECK(std::signbit(maxp[0]));
    CHECK(std::isnan(minp[1u * 36u + 5u]));
    CHECK(std::isnan(minp[2u * 36u + 33u]));
    CHECK(std::isnan(maxp[1u * 36u + 5u]));
    CHECK(std::isnan(maxp[2u * 36u + 33u]));
  }
}

TEST_CASE("two-level chunked float cumsum matches CPU and single-workgroup ScanRows") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  Stream gpu = gpu_stream();
  Stream cpu = default_stream(Device::cpu);

  std::vector<Dtype> dtypes = {float32};
  if (caps.storage_buffer_16bit_access && caps.shader_float16) {
    dtypes.push_back(float16);
  }
  if (caps.storage_buffer_16bit_access && caps.shader_int16) {
    dtypes.push_back(bfloat16);
  }

  auto check_close = [&](const array& got,
                         const array& ref,
                         float rtol,
                         float atol,
                         const std::string& label) {
    array gf = astype(got, float32, gpu);
    array cf = astype(ref, float32, cpu);
    eval({gf, cf});
    omarchy::get_command_encoder(gpu).synchronize();
    REQUIRE_EQ(gf.size(), cf.size());
    const float* gp = gf.data<float>();
    const float* cp = cf.data<float>();
    for (size_t i = 0; i < gf.size(); ++i) {
      if (std::isnan(cp[i])) {
        CHECK_MESSAGE(std::isnan(gp[i]), label << " idx=" << i << " expected NaN");
      } else if (std::isinf(cp[i])) {
        CHECK_MESSAGE(gp[i] == cp[i], label << " idx=" << i << " expected inf");
      } else {
        float tol = atol + rtol * std::fabs(cp[i]);
        CHECK_MESSAGE(
            std::fabs(gp[i] - cp[i]) <= tol,
            label << " idx=" << i << " got=" << gp[i] << " want=" << cp[i]);
      }
    }
  };

  // Shapes: non-power-of-two multi-row (3, 10003) and vocab-scale (151936,).
  for (Dtype dt : dtypes) {
    const float rtol = dt == float32 ? 1e-4f : (dt == float16 ? 5e-3f : 2e-2f);
    const float atol = dt == float32 ? 1e-4f : (dt == float16 ? 5e-3f : 2e-2f);

    // Multi-row non-power-of-two + all 4 (reverse, inclusive) combinations.
    {
      const int R = 3;
      const int N = 10003;
      std::vector<float> vals(static_cast<size_t>(R * N));
      for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = (static_cast<float>((i * 37u) % 29u) - 14.0f) * 0.01f;
      }
      array x = astype(array(vals.data(), {R, N}, float32), dt, cpu);
      eval({x});

      for (bool rev : {false, true}) {
        for (bool inc : {true, false}) {
          setenv("MLX_OMARCHY_SCAN_CHUNKED", "1", 1);
          array g_chunk = cumsum(x, -1, rev, inc, gpu);
          g_chunk.eval();
          omarchy::get_command_encoder(gpu).synchronize();
          const int64_t last_k =
              omarchy::trace::counters().last_dispatched_kernel.load();
          const int64_t expected_k = static_cast<int64_t>(
              dt == float32
                  ? omarchy::ComputeKernel::ScanRowsBlockEmitF32
                  : dt == float16
                      ? omarchy::ComputeKernel::ScanRowsBlockEmitF16
                      : omarchy::ComputeKernel::ScanRowsBlockEmitBF16);
          CHECK_EQ(last_k, expected_k);

          setenv("MLX_OMARCHY_SCAN_CHUNKED", "0", 1);
          array g_single = cumsum(x, -1, rev, inc, gpu);
          array c_ref = cumsum(x, -1, rev, inc, cpu);
          unsetenv("MLX_OMARCHY_SCAN_CHUNKED");

          check_close(g_chunk, c_ref, rtol, atol, "chunked vs cpu");
          check_close(g_chunk, g_single, rtol, atol, "chunked vs single-wg");
        }
      }
    }

    // Sliced input with non-zero buffer offset.
    {
      std::vector<float> vals(12000);
      for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = (static_cast<float>(i % 17u) - 8.0f) * 0.02f;
      }
      array base = astype(array(vals.data(), {12000}, float32), dt, cpu);
      array sliced = slice(base, {137}, {10137}, cpu);
      eval({sliced});
      REQUIRE(sliced.offset() > 0);
      array got = cumsum(sliced, 0, true, true, gpu);
      array ref = cumsum(sliced, 0, true, true, cpu);
      check_close(got, ref, rtol, atol, "sliced non-zero offset reverse");
    }
  }

  // Exact #1381 vocab-scale (151936,) forward & reverse float32 scan.
  {
    const int V = 151936;
    std::vector<float> vals(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
      vals[i] = static_cast<float>((i * 13u) % 101u) * 1e-4f;
    }
    array x(vals.data(), {V}, float32);
    eval({x});
    for (bool rev : {false, true}) {
      array got = cumsum(x, 0, rev, true, gpu);
      array ref = cumsum(x, 0, rev, true, cpu);
      check_close(got, ref, 1e-4f, 1e-3f, rev ? "vocab reverse" : "vocab forward");
    }
  }

  // NaN and +/-inf propagation across block boundaries (> 1024).
  {
    constexpr float pos_inf = std::numeric_limits<float>::infinity();
    constexpr float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> edge(9000, 0.25f);
    edge[2500] = pos_inf;
    edge[6000] = qnan;
    array x(edge.data(), {9000}, float32);
    eval({x});
    array got = cumsum(x, 0, false, true, gpu);
    array ref = cumsum(x, 0, false, true, cpu);
    check_close(got, ref, 1e-5f, 1e-5f, "block boundary inf/nan");
  }

  // Many-row medium-width shapes (rows > 8 and width < 262144) stay on the
  // single-workgroup ScanRows path to avoid multi-dispatch overhead on
  // high-core-count GPUs.
  {
    std::vector<float> vals(static_cast<size_t>(16 * 8192), 0.125f);
    array x(vals.data(), {16, 8192}, float32);
    eval({x});
    array got = cumsum(x, 1, false, true, gpu);
    eval({got});
    omarchy::get_command_encoder(gpu).synchronize("scan_chunk_gate_check");
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::ScanRowsF32));
  }
}

TEST_CASE("scan_suffix and scan_general handle >65535 rows with 256 rows/WG") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = new_stream(Device::cpu);
  auto check_f32 = [&](array got, array ref, float tol, const char* tag) {
    eval({got, ref});
    omarchy::get_command_encoder(gpu).synchronize(tag);
    REQUIRE_EQ(got.size(), ref.size());
    const float* gp = got.data<float>();
    const float* rp = ref.data<float>();
    for (size_t i = 0; i < got.size(); ++i) {
      REQUIRE_MESSAGE(
          std::abs(gp[i] - rp[i]) <= tol * (1.0f + std::abs(rp[i])),
          tag << " mismatch at " << i << " got=" << gp[i] << " ref=" << rp[i]);
    }
  };

  // Suffix float32 cumsum with >65535 rows (70000 x 4): exercises 256-row
  // workgroup packing + grid-stride without hitting kMaxComputeGroupCountX.
  {
    const int rows = 70000;
    const int cols = 4;
    std::vector<float> vals(static_cast<size_t>(rows * cols));
    for (size_t i = 0; i < vals.size(); ++i) {
      vals[i] = static_cast<float>((i % 19u) - 9.0f) * 0.25f;
    }
    array x(vals.data(), {rows, cols}, float32);
    eval({x});
    for (bool inclusive : {true, false}) {
      array got = cumsum(x, 1, false, inclusive, gpu);
      array ref = cumsum(x, 1, false, inclusive, cpu);
      check_f32(
          got, ref, 1e-5f, inclusive ? "suffix >65535 incl" : "suffix >65535 excl");
    }
  }

  // General non-last axis scan with >65535 lines (4 x 70000, axis=0) and
  // reverse + cumprod + byte-packed int8 cumsum (atomic byte lane stores
  // across 256 concurrent lanes per workgroup).
  {
    const int cols = 70000;
    std::vector<float> vals(static_cast<size_t>(4 * cols));
    for (size_t i = 0; i < vals.size(); ++i) {
      vals[i] = 0.5f + static_cast<float>(i % 7u) * 0.125f;
    }
    array x(vals.data(), {4, cols}, float32);
    eval({x});
    array got_sum = cumsum(x, 0, true, true, gpu);
    array ref_sum = cumsum(x, 0, true, true, cpu);
    check_f32(got_sum, ref_sum, 1e-5f, "general axis0 >65535 rev sum");

    array got_prod = cumprod(x, 0, false, true, gpu);
    array ref_prod = cumprod(x, 0, false, true, cpu);
    check_f32(got_prod, ref_prod, 1e-5f, "general axis0 >65535 prod");

    std::vector<int8_t> bvals(static_cast<size_t>(70000 * 3));
    for (size_t i = 0; i < bvals.size(); ++i) {
      bvals[i] = static_cast<int8_t>((i % 7u) - 3);
    }
    array bx(bvals.data(), {70000, 3}, int8);
    eval({bx});
    array bgot = cumsum(bx, 1, false, true, gpu);
    array bref = cumsum(bx, 1, false, true, cpu);
    eval({bgot, bref});
    omarchy::get_command_encoder(gpu).synchronize("scan_i8_70k");
    const int8_t* gp = bgot.data<int8_t>();
    const int8_t* rp = bref.data<int8_t>();
    for (size_t i = 0; i < bvals.size(); ++i) {
      REQUIRE_EQ(static_cast<int>(gp[i]), static_cast<int>(rp[i]));
    }
  }

  // Grid-stride second iteration (> 65535 * 256 = 16,776,960 lines): verify
  // both scan_suffix and scan_general write lines past the capped dispatch
  // span instead of leaving trailing rows zeroed.
  {
    const int n_lines = 65535 * 256 + 64;
    array sx = full({n_lines, 1}, 2.5f, float32, gpu);
    array sgot = cumsum(sx, 1, false, true, gpu);
    eval({sgot});
    omarchy::get_command_encoder(gpu).synchronize("scan_suffix_stride_wrap");
    const float* sp = sgot.data<float>();
    for (int i = n_lines - 80; i < n_lines; ++i) {
      REQUIRE_EQ(sp[i], 2.5f);
    }

    array gx = full({1, n_lines}, int8_t{3}, int8, gpu);
    array ggot = cumsum(gx, 0, false, true, gpu);
    eval({ggot});
    omarchy::get_command_encoder(gpu).synchronize("scan_general_stride_wrap");
    const int8_t* gp = ggot.data<int8_t>();
    for (int i = n_lines - 80; i < n_lines; ++i) {
      REQUIRE_EQ(static_cast<int>(gp[i]), 3);
    }
  }
}

// A reduction that is deterministic must give one row the same bits whether it
// ran alone or beside other rows: an order that depends on the batch count is
// what speculative verify and prefill-versus-decode parity cannot survive.
// Every comparison here is on the output bits, so -0.0 and +0.0 differ.
TEST_CASE("a reduced row keeps the batch-1 bits inside a batch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  auto bits = [&](array a) {
    eval(a);
    sync(stream);
    const auto* p = static_cast<const uint8_t*>(a.data<void>());
    return std::vector<uint8_t>(p, p + a.nbytes());
  };
  // Deterministic, cheaply-made row values that keep fp16 sums finite.
  auto value = [](size_t i, size_t j) {
    uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^
                 static_cast<uint32_t>(j * 2246822519u);
    return (static_cast<float>(h & 0xffff) / 65536.0f - 0.5f) / 64.0f;
  };

  const size_t ns[] = {1, 5, 255, 256, 1023, 4095, 8193};
  const size_t batches[] = {1, 4, 32};
  for (const Dtype dtype : {float32, float16, bfloat16}) {
    for (size_t n : ns) {
      for (size_t rows : batches) {
        std::vector<float> raw(rows * n);
        for (size_t i = 0; i < rows; ++i) {
          for (size_t j = 0; j < n; ++j) {
            raw[i * n + j] = value(i, j);
          }
        }
        array x(raw.begin(), Shape{static_cast<int>(rows), static_cast<int>(n)},
                dtype);
        // Each reduction op walks its own kernel family: the row path, the
        // chunked pair, or the general kernel.
        auto op = [&](int which, const array& in) {
          switch (which) {
            case 0:
              return sum(in, std::vector<int>{1}, false, stream);
            case 1:
              return prod(in, std::vector<int>{1}, false, stream);
            case 2:
              return min(in, std::vector<int>{1}, false, stream);
            default:
              return max(in, std::vector<int>{1}, false, stream);
          }
        };
        for (int which = 0; which < 4; ++which) {
          array batched = op(which, x);
          std::vector<uint8_t> single;
          for (size_t i = 0; i < rows; ++i) {
            array one = slice(
                x, {static_cast<int>(i), 0},
                {static_cast<int>(i) + 1, static_cast<int>(n)}, stream);
            auto row_bits = bits(op(which, one));
            single.insert(single.end(), row_bits.begin(), row_bits.end());
          }
          auto batched_bits = bits(batched);
          INFO("dtype=", static_cast<int>(dtype.val()), " n=", n, " rows=", rows, " op=", which);
          CHECK(batched_bits == single);
        }
      }
    }
  }

  // Identical rows in every slot: batch-dependent chunking or grid mapping
  // would still show up as rows that differ inside one call.
  const size_t n = 8191;
  const size_t rows = 64;
  std::vector<float> raw(rows * n);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < n; ++j) {
      raw[i * n + j] = value(0, j);
    }
  }
  array x(raw.begin(), Shape{static_cast<int>(rows), static_cast<int>(n)},
          float32);
  array batched = sum(x, std::vector<int>{1}, false, stream);
  auto batched_bits = bits(batched);
  array one = slice(x, {0, 0}, {1, static_cast<int>(n)}, stream);
  auto row_bits = bits(sum(one, std::vector<int>{1}, false, stream));
  const size_t item = batched_bits.size() / rows;
  for (size_t i = 0; i < rows; ++i) {
    INFO("identical row ", i);
    CHECK(std::vector<uint8_t>(
              batched_bits.begin() + i * item,
              batched_bits.begin() + (i + 1) * item) == row_bits);
  }

  // A leading-axis reduce: a column alone must keep its batched bits too.
  for (size_t n_inner : {size_t(3), size_t(1024)}) {
    const size_t cols = 16;
    std::vector<float> col_raw(n_inner * cols);
    for (size_t i = 0; i < n_inner; ++i) {
      for (size_t j = 0; j < cols; ++j) {
        col_raw[i * cols + j] = value(i, j);
      }
    }
    array xc(col_raw.begin(),
             Shape{static_cast<int>(n_inner), static_cast<int>(cols)},
             float32);
    array bsum = sum(xc, std::vector<int>{0}, false, stream);
    std::vector<uint8_t> single;
    for (size_t j = 0; j < cols; ++j) {
      array col = slice(
          xc, {0, static_cast<int>(j)},
          {static_cast<int>(n_inner), static_cast<int>(j) + 1}, stream);
      auto cb = bits(sum(col, std::vector<int>{0}, false, stream));
      single.insert(single.end(), cb.begin(), cb.end());
    }
    INFO("column reduce n=", n_inner);
    CHECK(bits(bsum) == single);
  }
}
