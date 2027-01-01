// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Wave 5 indexing and scatter: GatherAxis (take_along_axis), Scatter and
// ScatterAxis (put_along_axis / scatter_add_axis), MaskedScatter, and the
// ArgPartition paths. Every implemented mode checks exact host-computed
// values; deliberately unsupported paths pin their named errors.
//
// The wave-5 gates on these paths cited a device defect ("multi-slot
// dispatches only land the first slot write"). Root-caused 2026-09-02:
// the defect was our own address math (the host update-dim table read
// the index-prefix dims of updates, and the axis shaders decomposed t
// with a remainder taken against the wrong extent). The value tests
// below on 3-D axis-1 tensors fail if EITHER half of the shader slot
// decomposition (slot divisor or remainder) is reverted, and the
// multi-slot and update-block scatter tests fail if the host table
// reverts, so the pair cannot silently drift apart again.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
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

void sync_gpu(const Stream& stream) {
  omarchy::get_command_encoder(stream).synchronize();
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

void check_floats(
    array value,
    const std::vector<float>& expected,
    const Stream& stream,
    double epsilon = 1e-5) {
  // Retained views share gapped buffers: read logical C order only.
  auto dense = contiguous(value);
  dense.eval();
  sync_gpu(stream);
  REQUIRE_EQ(dense.size(), expected.size());
  const float* values = dense.data<float>();
  for (size_t index = 0; index < expected.size(); ++index) {
    INFO("index ", index, " got ", values[index], " want ", expected[index]);
    CHECK(values[index] == doctest::Approx(expected[index]).epsilon(epsilon));
  }
}

void check_ints(
    array value,
    const std::vector<int>& expected,
    const Stream& stream) {
  auto dense = contiguous(value);
  dense.eval();
  sync_gpu(stream);
  REQUIRE_EQ(dense.size(), expected.size());
  const int32_t* values = dense.data<int32_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    INFO("index ", index, " got ", values[index], " want ", expected[index]);
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_i64(
    array value,
    const std::vector<int64_t>& expected,
    const Stream& stream) {
  auto dense = contiguous(value);
  dense.eval();
  sync_gpu(stream);
  REQUIRE_EQ(dense.size(), expected.size());
  const int64_t* values = dense.data<int64_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    INFO("index ", index, " got ", values[index], " want ", expected[index]);
    CHECK_EQ(values[index], expected[index]);
  }
}

void check_complex(
    array value,
    const std::vector<complex64_t>& expected,
    const Stream& stream) {
  auto dense = contiguous(value);
  dense.eval();
  sync_gpu(stream);
  REQUIRE_EQ(dense.size(), expected.size());
  const complex64_t* values = dense.data<complex64_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    INFO("index ", index);
    CHECK_EQ(values[index].real(), expected[index].real());
    CHECK_EQ(values[index].imag(), expected[index].imag());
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

// Deterministic pseudo-random floats in [0, 1) for reproducible tests.
float lcg(uint64_t& state) {
  state = state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<float>((state >> 40) & 0xFFFFFF) /
      static_cast<float>(0x1000000);
}

} // namespace

// ---------------------------------------------------------------------------
// GatherAxis / take_along_axis
// ---------------------------------------------------------------------------

TEST_CASE("take_along_axis gathers along axis 1 with int32 indices") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array(
      {10.0f, 11.0f, 12.0f, 13.0f,
       20.0f, 21.0f, 22.0f, 23.0f,
       30.0f, 31.0f, 32.0f, 33.0f},
      {3, 4},
      float32);
  array indices = array({3, 0, 1, 1, 2, 0}, {3, 2}, int32);
  array out = take_along_axis(src, indices, 1, stream);
  CHECK_EQ(out.dtype(), float32);
  CHECK_EQ(out.shape(), Shape({3, 2}));
  check_floats(out, {13, 10, 21, 21, 32, 30}, stream);
}

TEST_CASE("16-bit gathers copy every payload without quieting NaNs") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int side = 256;
  constexpr int count = side * side;
  std::vector<uint16_t> bits(count);
  std::vector<int32_t> rows(count), cols(count), order(count);
  for (int i = 0; i < count; ++i) {
    bits[i] = static_cast<uint16_t>(i);
    rows[i] = i / side;
    cols[i] = side - 1 - i % side;
    order[i] = rows[i] * side + cols[i];
  }
  array raw(bits.begin(), Shape{side, side}, uint16);
  array row(rows.begin(), Shape{count}, int32);
  array col(cols.begin(), Shape{count}, int32);
  array flat(order.begin(), Shape{count}, int32);
  for (auto dtype : {float16, bfloat16}) {
    array src = view(raw, dtype, stream);
    auto check = [&](const char* route, array result) {
      INFO(route, " ", dtype);
      result.eval();
      sync_gpu(stream);
      REQUIRE_EQ(result.size(), bits.size());
      const auto* actual = result.data<uint16_t>();
      for (int i = 0; i < count; ++i) {
        if (actual[i] != bits[order[i]]) {
          INFO("element ", i);
          REQUIRE_EQ(actual[i], bits[order[i]]);
        }
      }
    };
    // A flat table keeps take off the aligned whole-row vector copy path.
    check("take", take(src, flat, stream));
    check("gather", gather(src, {row, col}, {0, 1}, {1, 1}, stream));
    check("axis", take_along_axis(src, reshape(col, {side, side}, stream), 1, stream));
  }
}

TEST_CASE("take_along_axis preserves int64 table payloads") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array(
      {int64_t(9007199254740993LL), int64_t(-9007199254740995LL),
       int64_t(4611686018427387907LL), int64_t(-4611686018427387901LL),
       int64_t(17), int64_t(-19)},
      {2, 3},
      int64);
  array indices = array({2, 0, 1, 2}, {2, 2}, int32);
  check_i64(
      take_along_axis(src, indices, 1, stream),
      {int64_t(4611686018427387907LL), int64_t(9007199254740993LL),
       int64_t(17), int64_t(-19)},
      stream);
}

TEST_CASE("take preserves int64 table payloads") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array(
      {int64_t(9007199254740993LL), int64_t(-9007199254740995LL),
       int64_t(4611686018427387907LL)},
      {3},
      int64);
  array indices = array({2, 0, 1}, {3}, int32);
  check_i64(
      take(src, indices, 0, stream),
      {int64_t(4611686018427387907LL), int64_t(9007199254740993LL),
       int64_t(-9007199254740995LL)},
      stream);
}

TEST_CASE("take_along_axis wraps negative indices") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({1.0f, 2.0f, 3.0f}, {1, 3}, float32);
  array indices = array({-1, -2, -3}, {1, 3}, int32);
  array out = take_along_axis(src, indices, 1, stream);
  check_floats(out, {3, 2, 1}, stream);
}

TEST_CASE("take_along_axis gathers along axis 0 with trailing dims") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The axis-0 case has pre dims of zero and post dims of three, the
  // mirror of the axis-1 3-D case below; together they pin both walks
  // of the non-axis stride tables.
  array src = array({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, float32);
  array indices = array({1, 0, 1}, {1, 3}, uint32);
  array out = take_along_axis(src, indices, 0, stream);
  CHECK_EQ(out.dtype(), float32);
  check_floats(out, {4, 2, 6}, stream);
}

TEST_CASE("take_along_axis gathers int64 indices along axis 0") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // int64 indices arrive as two little-endian index words per slot;
  // the axis-0 walk must stride the word buffer, not the slot buffer.
  array src = array({5.0f, 6.0f, 7.0f, 8.0f}, {2, 2}, float32);
  array indices = array({int64_t(0), int64_t(1)}, {1, 2}, int64);
  array out = take_along_axis(src, indices, 0, stream);
  check_floats(out, {5, 8}, stream);
}

TEST_CASE("take_along_axis out-of-range indices read zero (documented)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Upstream leaves out-of-range gather reads undefined; this backend
  // documents a zero read, the same rule the axis-0 row gather uses.
  array src = array({7.0f, 8.0f, 9.0f}, {1, 3}, float32);
  array indices = array({1, 3, 1}, {1, 3}, int32);
  array out = take_along_axis(src, indices, 1, stream);
  check_floats(out, {8, 0, 8}, stream);
}

TEST_CASE("take_along_axis handles float16 and bfloat16 sources") {
  if (!compute_available()) {
    return;
  }
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_float16 ||
      !capabilities.storage_buffer_16bit_access) {
    skip("Vulkan device lacks required FP16/BF16 storage features.");
    return;
  }
  Stream stream = gpu_stream();
  array src = array({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, float32);
  array indices = array({1, 0, 0, 1}, {2, 2}, int32);
  array f16 =
      take_along_axis(astype(src, float16, stream), indices, 1, stream);
  CHECK_EQ(f16.dtype(), float16);
  check_floats(astype(f16, float32, stream), {2, 1, 3, 4}, stream);
  array bf16 =
      take_along_axis(astype(src, bfloat16, stream), indices, 1, stream);
  CHECK_EQ(bf16.dtype(), bfloat16);
  check_floats(astype(bf16, float32, stream), {2, 1, 3, 4}, stream, 1e-2);
}

TEST_CASE("take_along_axis broadcasts the source on non-axis dims") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // src [4, 1] broadcasts against indices [4, 3]: every row reads the
  // same single column value through the explicit-stride path.
  array src = array({1.0f, 2.0f, 3.0f, 4.0f}, {4, 1}, float32);
  array indices = array({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {4, 3}, int32);
  array out = take_along_axis(src, indices, 1, stream);
  CHECK_EQ(out.shape(), Shape({4, 3}));
  check_floats(out, {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4}, stream);
}

TEST_CASE("take_along_axis gathers 3-D axis 1 with trailing dims") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // This is the shape class the wave-5 gate refused: a nonzero axis
  // with trailing dims. It fails if either half of the shader slot
  // decomposition reverts (see the file comment).
  array src = array(
      {100.0f, 101.0f, 102.0f, 103.0f, 110.0f, 111.0f, 112.0f, 113.0f,
       120.0f, 121.0f, 122.0f, 123.0f, 200.0f, 201.0f, 202.0f, 203.0f,
       210.0f, 211.0f, 212.0f, 213.0f, 220.0f, 221.0f, 222.0f, 223.0f},
      {2, 3, 4},
      float32);
  array indices = array(
      {0, 1, 2, 1, 2, 2, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1}, {2, 2, 4}, int32);
  array out = take_along_axis(src, indices, 1, stream);
  // out[i][ax][p] = src[i][indices[i][ax][p]][p].
  check_floats(
      out,
      {100, 111, 122, 113, 120, 121, 112, 103,
       210, 211, 202, 203, 200, 201, 212, 213},
      stream);
}

TEST_CASE("take_along_axis transports complex values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array(
      {complex64_t{1, 2}, complex64_t{3, 4}, complex64_t{5, 6},
       complex64_t{7, 8}},
      {2, 2},
      complex64);
  array indices = array({1, 0, 0, 1}, {2, 2}, int32);
  check_complex(
      take_along_axis(src, indices, 1, stream),
      {{3, 4}, {1, 2}, {5, 6}, {7, 8}},
      stream);
}

TEST_CASE("gather uses metadata for four index arrays and complex values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  std::vector<complex64_t> values;
  for (int i = 0; i < 24; ++i) {
    values.emplace_back(float(i), float(-i));
  }
  array table(values.data(), Shape{2, 3, 2, 2}, complex64);
  array i0 = array({1, 0}, {2}, int32);
  array i1 = array({2, 1}, {2}, int32);
  array i2 = array({0, 1}, {2}, int32);
  array i3 = array({1, 0}, {2}, int32);
  array out = gather(
      table,
      {i0, i1, i2, i3},
      {0, 1, 2, 3},
      {1, 1, 1, 1},
      stream);
  CHECK_EQ(out.shape(), Shape({2, 1, 1, 1, 1}));
  check_complex(out, {{21, -21}, {6, -6}}, stream);
}

TEST_CASE("take_along_axis rejects rank beyond the four-slot table") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The non-axis stride tables cap at four entries; a 6-D gather has
  // five non-axis dims and keeps the named rejection.
  std::vector<float> raw(64, 1.0f);
  array src = array(raw.data(), Shape({2, 2, 2, 2, 2, 2}), float32);
  std::vector<int32_t> idx(32, 0);
  array indices = array(idx.data(), Shape({2, 2, 2, 2, 2, 1}), int32);
  std::string error =
      evaluation_error(take_along_axis(src, indices, 5, stream));
  CHECK(error.find("[omarchy] Take") != std::string::npos);
}

// ---------------------------------------------------------------------------
// Scatter: None / Sum / Prod / Max / Min over one index array
// ---------------------------------------------------------------------------

TEST_CASE("scatter without indices applies update blocks and reducers") {
  if (!compute_available()) return;
  auto stream = gpu_stream();
  std::vector<array> indices;
  std::vector<int> axes;
  check_ints(scatter_max(array(1), indices, array(2), axes, stream), {2}, stream);
  array src({1, 5, -2, 8, 0});
  array updates({3, 4, -7, -1, 6});
  check_ints(scatter(src, indices, updates, axes, stream), {3, 4, -7, -1, 6}, stream);
  check_ints(scatter_add(src, indices, updates, axes, stream), {4, 9, -9, 7, 6}, stream);
  check_ints(scatter_prod(src, indices, updates, axes, stream), {3, 20, 14, -8, 0}, stream);
  check_ints(scatter_max(src, indices, updates, axes, stream), {3, 5, -2, 8, 6}, stream);
  check_ints(scatter_min(src, indices, updates, axes, stream), {1, 4, -7, -1, 0}, stream);
  array matrix({1, 2, 3, 4, 5, 6}, {2, 3});
  array block({10, 20, 30, 40}, {2, 2});
  check_ints(scatter(matrix, indices, block, axes, stream), {10, 20, 3, 30, 40, 6}, stream);
  auto empty = zeros({0}, int32, stream);
  check_ints(scatter_add(src, indices, empty, axes, stream), {1, 5, -2, 8, 0}, stream);
  array real_src({2.0f, 3.0f});
  array real_updates({5.0f, 4.0f});
  check_floats(scatter_add(real_src, indices, real_updates, axes, stream), {7, 7}, stream);
  check_floats(scatter_prod(real_src, indices, real_updates, axes, stream), {10, 12}, stream);
  std::vector<uint8_t> bit_values{0, 1, 1, 0, 1};
  std::vector<uint8_t> update_values{1, 0, 1, 1, 0};
  array bits(bit_values.begin(), Shape{5}, bool_);
  array bit_updates(update_values.begin(), Shape{5}, bool_);
  check_ints(astype(scatter(bits, indices, bit_updates, axes, stream), int32, stream),
             {1, 0, 1, 1, 0}, stream);
  check_ints(astype(scatter_add(bits, indices, bit_updates, axes, stream), int32, stream),
             {1, 1, 1, 1, 1}, stream);
  check_ints(astype(scatter_prod(bits, indices, bit_updates, axes, stream), int32, stream),
             {0, 0, 1, 0, 0}, stream);
}

TEST_CASE("scatter none writes every slot of an eight-slot permutation") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Eight slots, distinct in-range indices, updates as [8, 1] blocks.
  // The wave-5 misroute landed slot t at index[t] + t; every slot must
  // land at index[t] instead.
  array src = zeros({16}, float32, stream);
  array indices = array({3, 7, 0, 5, 1, 6, 2, 4}, {8}, int32);
  array updates = array(
      {100.0f, 101.0f, 102.0f, 103.0f, 104.0f, 105.0f, 106.0f, 107.0f},
      {8, 1},
      float32);
  array out = scatter(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(
      out,
      {102, 104, 106, 100, 107, 103, 105, 101, 0, 0, 0, 0, 0, 0, 0, 0},
      stream);
}

TEST_CASE("scatter none resolves duplicate indices last-write-wins") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The two-phase rank replay must carry phase 0 ranks into phase 1
  // (the encoder inserts a memory barrier between dispatches) and the
  // highest slot wins, matching the sequential CPU loop.
  array src = zeros({4}, float32, stream);
  array indices = array({2, 2, 2}, {3}, int32);
  array updates = array({10.0f, 20.0f, 30.0f}, {3, 1}, float32);
  array out = scatter(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(out, {0, 0, 30, 0}, stream);
}

TEST_CASE("scatter none writes integer data") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({1, 2, 3, 4}, {4}, int32);
  array indices = array({0, 2}, {2}, uint32);
  array updates = array({9, 8}, {2, 1}, int32);
  array out = scatter(src, std::vector<array>{indices}, updates, {0}, stream);
  check_ints(out, {9, 2, 8, 4}, stream);
}

TEST_CASE("scatter none writes update blocks across every element") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Two slots, each carrying a [1, 2] update block onto a [3, 2]
  // output: the kernel dispatches over update elements, so both
  // elements of both blocks land. A slot-only dispatch would drop the
  // second element of each block.
  array src = array({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {3, 2}, float32);
  array indices = array({2, 0}, {2}, int32);
  array updates = array({-1.0f, -2.0f, -3.0f, -4.0f}, {2, 1, 2}, float32);
  array out = scatter(src, std::vector<array>{indices}, updates, {0}, stream);
  // Row 1 keeps its source values {3, 4}: neither slot targets it.
  check_floats(out, {-3, -4, 3, 4, -1, -2}, stream);
}

TEST_CASE("scatter none writes 16-bit float copies") {
  if (!compute_available()) {
    return;
  }
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_float16 ||
      !capabilities.storage_buffer_16bit_access) {
    skip("Vulkan device lacks required FP16/BF16 storage features.");
    return;
  }
  Stream stream = gpu_stream();
  array src = array({10.0f, 20.0f, 30.0f, 40.0f}, {4}, float32);
  array indices = array({1, 3}, {2}, int32);
  array updates = array({-1.0f, -3.0f}, {2, 1}, float32);
  array f16 = scatter(
      astype(src, float16, stream),
      std::vector<array>{indices},
      astype(updates, float16, stream),
      {0},
      stream);
  CHECK_EQ(f16.dtype(), float16);
  check_floats(astype(f16, float32, stream), {10, -1, 30, -3}, stream);
  array bf16 = scatter(
      astype(src, bfloat16, stream),
      std::vector<array>{indices},
      astype(updates, bfloat16, stream),
      {0},
      stream);
  check_floats(astype(bf16, float32, stream), {10, -1, 30, -3}, stream, 1e-2);
}

TEST_CASE("scatter max keeps the largest update across duplicates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({5.0f, 1.0f, 5.0f}, {3}, float32);
  array indices = array({1, 1, 2}, {3}, int32);
  array updates = array({7.0f, 3.0f, 2.0f}, {3, 1}, float32);
  array out =
      scatter_max(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(out, {5, 7, 5}, stream);
}

TEST_CASE("scatter max keys negative values correctly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // All-negative keys exercise the biased monotone key map.
  array src = array({5.0f, -1.0f, 5.0f}, {3}, float32);
  array indices = array({1, 1}, {2}, int32);
  array updates = array({-7.0f, -3.0f}, {2, 1}, float32);
  array out =
      scatter_max(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(out, {5, -1, 5}, stream);
}

TEST_CASE("scatter min keeps the smallest update across duplicates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({5.0f, 9.0f, 5.0f}, {3}, float32);
  array indices = array({1, 1, 2}, {3}, int32);
  array updates = array({2.0f, 8.0f, 7.0f}, {3, 1}, float32);
  array out =
      scatter_min(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(out, {5, 2, 5}, stream);
}

TEST_CASE("scatter max handles integer data with duplicates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({-5, 1, -5}, {3}, int32);
  array indices = array({0, 0, 2}, {3}, int32);
  array updates = array({3, -9, 7}, {3, 1}, int32);
  array out =
      scatter_max(src, std::vector<array>{indices}, updates, {0}, stream);
  check_ints(out, {3, 1, 7}, stream);
}

TEST_CASE("scatter skips out-of-range indices (documented)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Upstream leaves out-of-range scatter writes undefined; this
  // backend documents the skip, matching ScatterAxis. Negative indices
  // are out of range here; gather wraps them, scatter does not.
  array src = array({1.0f, 2.0f, 3.0f}, {3}, float32);
  array indices = array({-1, -3}, {2}, int32);
  array updates = array({-1.0f, -3.0f}, {2, 1}, float32);
  array out =
      scatter_max(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(out, {1, 2, 3}, stream);
}

TEST_CASE("scatter max drops out-of-range slots in mixed updates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Slot 1 targets index 3 of a 3-wide axis: out of range, skipped.
  array src = array({1.0f, 2.0f, 3.0f}, {3}, float32);
  array indices = array({1, 3, 1}, {3}, int32);
  array updates = array({5.0f, -2.0f, 6.0f}, {3, 1}, float32);
  array out =
      scatter_max(src, std::vector<array>{indices}, updates, {0}, stream);
  check_floats(out, {1, 6, 3}, stream);
}

TEST_CASE("scatter prod multiplies integer updates exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Wrap-around integer multiply is associative and commutative, so
  // the CAS-mul replay is deterministic under any interleaving.
  array src = array({1, 2, 3, 4}, {4}, int32);
  array indices = array({1, 1, 3}, {3}, int32);
  array updates = array({5, 6, 7}, {3, 1}, int32);
  array out =
      scatter_prod(src, std::vector<array>{indices}, updates, {0}, stream);
  check_ints(out, {1, 60, 3, 28}, stream);
}

TEST_CASE("scatter float Sum and Prod compute without atomic float; multi-index stays rejected") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({1.0f, 2.0f, 3.0f}, {3}, float32);
  array indices = array({0, 1}, {2}, int32);
  array updates = array({5.0f, 6.0f}, {2, 1}, float32);

  // Float Sum and Prod compute even without VK_EXT_shader_atomic_float:
  // the FCAS compare-exchange replay landed in 959c7a0. A device that
  // lacks the extension (the M1 Honeykrisp) gets the integer-exact
  // values instead of a refusal; this guard engages only there. The
  // atomic-float value coverage lives in omarchy_scatter_determinism_tests.
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_atomic_float_add) {
    array added =
        scatter_add(src, std::vector<array>{indices}, updates, {0}, stream);
    check_floats(added, {6.0f, 8.0f, 3.0f}, stream);
    array product =
        scatter_prod(src, std::vector<array>{indices}, updates, {0}, stream);
    check_floats(product, {5.0f, 12.0f, 3.0f}, stream);
  }

  // Three index arrays run the triple-index kernel: one slot per
  // batch axis, last-write-wins on duplicates like the CPU order.
  array src3d = array(
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {2, 2, 2}, float32);
  array i0 = array({0}, {1}, int32);
  array i1 = array({0}, {1}, int32);
  array i2 = array({0}, {1}, int32);
  array one3 = array({9.0f}, {1, 1, 1, 1}, float32);
  array triple = scatter(
      src3d, std::vector<array>{i0, i1, i2}, one3, {0, 1, 2}, stream);
  check_floats(triple, {9.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
               stream);

  // The bool scatter pin and the float16 Sum pin retired: ScatterBool
  // and the FADD float16 kernel are implemented, and their value
  // coverage lives in omarchy_scatter_determinism_tests.
}

TEST_CASE("triple-index float scatter reductions and complex scatter add") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = ones({2, 2, 2}, float32, stream);
  array i0 = array({1, 1}, {2}, int32);
  array i1 = array({0, 0}, {2}, int32);
  array i2 = array({1, 1}, {2}, int32);
  array updates = array({2.0f, 3.0f}, {2, 1, 1, 1}, float32);
  check_floats(
      scatter_add(src, {i0, i1, i2}, updates, {0, 1, 2}, stream),
      {1, 1, 1, 1, 1, 6, 1, 1},
      stream);
  check_floats(
      scatter_prod(src, {i0, i1, i2}, updates, {0, 1, 2}, stream),
      {1, 1, 1, 1, 1, 6, 1, 1},
      stream);

  array complex_src = array(
      {complex64_t{1, 1}, complex64_t{2, 2}, complex64_t{3, 3}},
      {3},
      complex64);
  array complex_indices = array({-2, -2}, {2}, int32);
  array complex_updates = array(
      {complex64_t{4, 5}, complex64_t{6, 7}},
      {2, 1},
      complex64);
  check_complex(
      scatter_add(
          complex_src,
          {complex_indices},
          complex_updates,
          {0},
          stream),
      {{1, 1}, {12, 14}, {3, 3}},
      stream);
}

TEST_CASE("general scatter packs four broadcast index arrays") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = zeros({2, 3, 4, 5}, float32, stream);
  Shape index_shape{2, 2, 3};
  std::vector<int> zeros_index(12, 0);
  std::vector<int> axis_one{0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1};
  std::vector<int> axis_two{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  std::vector<int> axis_three(12, 4);
  std::vector<array> indices{
      array(zeros_index.data(), index_shape, int32),
      array(axis_one.data(), index_shape, int32),
      array(axis_two.data(), index_shape, int32),
      array(axis_three.data(), index_shape, int32)};
  array updates = ones({2, 2, 3, 1, 1, 1, 1}, float32, stream);
  std::vector<float> expected(120, 0.0f);
  for (int axis_one = 0; axis_one < 2; ++axis_one) {
    for (int axis_two = 0; axis_two < 3; ++axis_two) {
      expected[axis_one * 20 + axis_two * 5 + 4] = 1.0f;
    }
  }
  check_floats(
      scatter(src, indices, updates, {0, 1, 2, 3}, stream), expected, stream);
}

TEST_CASE("general scatter wraps signed negative indices and skips out of range") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = zeros({2, 2, 2, 2}, float32, stream);
  array updates = array({5.0f, 6.0f, 7.0f}, {3, 1, 1, 1, 1}, float32);
  std::vector<float> expected(16, 0.0f);
  expected.front() = 7.0f;
  expected.back() = 5.0f;

  std::vector<array> indices_i32{
      array({-1, -3, 0}, {3}, int32),
      array({-1, 0, 0}, {3}, int32),
      array({-1, 0, 0}, {3}, int32),
      array({-1, 0, 0}, {3}, int32)};
  check_floats(
      scatter(src, indices_i32, updates, {0, 1, 2, 3}, stream),
      expected,
      stream);

  std::vector<array> indices_i64{
      array({int64_t(-1), int64_t(-3), int64_t(0)}, {3}, int64),
      array({int64_t(-1), int64_t(0), int64_t(0)}, {3}, int64),
      array({int64_t(-1), int64_t(0), int64_t(0)}, {3}, int64),
      array({int64_t(-1), int64_t(0), int64_t(0)}, {3}, int64)};
  check_floats(
      scatter(src, indices_i64, updates, {0, 1, 2, 3}, stream),
      expected,
      stream);
}

// ---------------------------------------------------------------------------
// Scatter with two index arrays (multi-index): one index array per axis,
// None / Sum / Max / Min, against hand-computed host references.
// ---------------------------------------------------------------------------

TEST_CASE("multi-index scatter none addresses two axes with update blocks") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // 3x4 output; slots target (2,1) and (0,2); each carries a [1,2]
  // update block that walks the output's trailing-dim strides.
  array src = zeros({3, 4}, float32, stream);
  array rows = array({2, 0}, {2}, int32);
  array cols = array({1, 2}, {2}, int32);
  array updates = array({10.0f, 11.0f, 20.0f, 21.0f}, {2, 1, 2}, float32);
  array out = scatter(src, std::vector<array>{rows, cols}, updates, {0, 1}, stream);
  check_floats(
      out,
      {0, 0, 20, 21, 0, 0, 0, 0, 0, 10, 11, 0},
      stream);
}

TEST_CASE("multi-index scatter none resolves duplicates last write wins") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Slots 0 and 1 both target (1,2); the highest slot must win, and
  // slot 2 lands at (0,3).
  array src = zeros({2, 4}, float32, stream);
  array rows = array({1, 1, 0}, {3}, int32);
  array cols = array({2, 2, 3}, {3}, int32);
  array updates = array({10.0f, 20.0f, 30.0f}, {3, 1, 1}, float32);
  array out = scatter(src, std::vector<array>{rows, cols}, updates, {0, 1}, stream);
  check_floats(out, {0, 0, 0, 30, 0, 0, 20, 0}, stream);
}

TEST_CASE("multi-index scatter max and min keep extreme updates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Duplicate target (1,1) twice, plus one clean slot at (0,1): pins
  // the src-combine step of the key finalize for both extremes.
  array src = array({3.0f, 1.0f, 5.0f, 7.0f}, {2, 2}, float32);
  array rows = array({0, 1, 1}, {3}, int32);
  array cols = array({1, 1, 1}, {3}, int32);
  array max_upd = array({5.0f, 9.0f, 2.0f}, {3, 1, 1}, float32);
  array max_out =
      scatter_max(src, std::vector<array>{rows, cols}, max_upd, {0, 1}, stream);
  // Duplicate target (1,1): max{7,9,2} = 9; clean slot keeps src * update max.
  check_floats(max_out, {3, 5, 5, 9}, stream);
  array min_out =
      scatter_min(src, std::vector<array>{rows, cols}, max_upd, {0, 1}, stream);
  // Same slots under min: min{7,9,2} = 2; (0,1) keeps src 1.
  check_floats(min_out, {3, 1, 5, 2}, stream);
}

TEST_CASE("multi-index scatter add accumulates integer duplicates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = zeros({2, 3}, int32, stream);
  array rows = array({0, 1, 1}, {3}, int32);
  array cols = array({1, 1, 0}, {3}, int32);
  array updates = array({10, 20, 30}, {3, 1, 1}, int32);
  array out =
      scatter_add(src, std::vector<array>{rows, cols}, updates, {0, 1}, stream);
  check_ints(out, {0, 10, 0, 30, 20, 0}, stream);
}

TEST_CASE("multi-index scatter skips slots with any out-of-range axis") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Slot 1 names column 9 of a 4-wide axis: the whole slot is skipped,
  // no partial write from its in-range row index.
  array src = array({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {2, 4}, float32);
  array rows = array({0, 1, 1}, {3}, int32);
  array cols = array({1, 9, 3}, {3}, int32);
  array updates = array({-1.0f, -2.0f, -3.0f}, {3, 1, 1}, float32);
  array out = scatter(src, std::vector<array>{rows, cols}, updates, {0, 1}, stream);
  check_floats(out, {1, -1, 3, 4, 5, 6, 7, -3}, stream);
}

TEST_CASE("multi-index scatter writes int32 data through uint32 words") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array({1, 2, 3, 4, 5, 6}, {2, 3}, int32);
  array rows = array({1, 0}, {2}, int32);
  array cols = array({2, 0}, {2}, int32);
  array updates = array({-7, -8}, {2, 1, 1}, int32);
  array out = scatter(src, std::vector<array>{rows, cols}, updates, {0, 1}, stream);
  check_ints(out, {-8, 2, 3, 4, 5, -7}, stream);
}

TEST_CASE("multi-index scatter decodes int64 index pairs per axis") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // int64 indices read as two little-endian words per slot, for both
  // arrays independently.
  array src = zeros({3, 3}, float32, stream);
  array rows = array({0, 2, 1}, {3}, int64);
  array cols = array({1, 0, 2}, {3}, int64);
  array updates = array({10.0f, 20.0f, 30.0f}, {3, 1, 1}, float32);
  array out = scatter(src, std::vector<array>{rows, cols}, updates, {0, 1}, stream);
  check_floats(out, {0, 10, 0, 0, 0, 30, 20, 0, 0}, stream);
}


// ---------------------------------------------------------------------------
// ScatterAxis: put_along_axis and scatter_add_axis
// ---------------------------------------------------------------------------

TEST_CASE("put_along_axis writes 2-D axis 1 slots") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = zeros({2, 3}, float32, stream);
  array indices = array({0, 1, 2, 2, 0, 1}, {2, 3}, int32);
  array values = array({10.0f, 11.0f, 12.0f, 20.0f, 21.0f, 22.0f}, {2, 3},
                       float32);
  array out = put_along_axis(src, indices, values, 1, stream);
  check_floats(out, {10, 11, 12, 21, 22, 20}, stream);
}

TEST_CASE("put_along_axis writes 3-D axis 1 with duplicates and skips") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Nonzero axis with pre dims, multiple index rows, and trailing
  // dims: this is the shape class the wave-5 gate refused and it fails
  // if either half of the shader slot decomposition reverts (see the
  // file comment). Negative indices are out of range and skip.
  array src = zeros({2, 3, 4}, float32, stream);
  array indices = array(
      {0, -1, 2, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1}, {2, 2, 4}, int32);
  array values = array(
      {10.0f, 11.0f, 12.0f, 13.0f, 20.0f, 21.0f, 22.0f, 23.0f,
       30.0f, 31.0f, 32.0f, 33.0f, 40.0f, 41.0f, 42.0f, 43.0f},
      {2, 2, 4},
      float32);
  array out = put_along_axis(src, indices, values, 1, stream);
  // Duplicates resolve to the highest flat slot (the rank replay);
  // [0][2][1] keeps 21 (slot 5) over the skipped -1 slot, and row 1's
  // collisions land on the later writer.
  check_floats(
      out,
      {10, 0, 22, 23, 0, 0, 0, 13, 20, 21, 12, 0,
       40, 41, 32, 33, 30, 31, 42, 43, 0, 0, 0, 0},
      stream);
}

TEST_CASE("scatter_add_axis accumulates integer duplicates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // atomicAdd across duplicate indices: row 0 index 1 receives both 2
  // and 3; the result is deterministic because integer addition is
  // associative.
  array src = zeros({2, 3}, int32, stream);
  array indices = array({0, 1, 1, 2, 0, 1}, {2, 3}, int32);
  array values = array({1, 2, 3, 4, 5, 6}, {2, 3}, int32);
  array out = scatter_add_axis(src, indices, values, 1, stream);
  check_ints(out, {1, 5, 0, 5, 6, 4}, stream);
}

TEST_CASE("scatter_add_axis float Sum computes on the atomic and CAS paths") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The axis Sum computes with shaderBufferFloat32AtomicAdd and, since
  // 959c7a0, also through the FCAS compare-exchange replay on devices
  // without the extension (the M1 Honeykrisp). Both paths reach the
  // integer-exact duplicate-index total.
  array src = array({0.0f, 0.0f}, {2}, float32);
  array indices = array({0, 0}, {2}, int32);
  array values = array({1.0f, 2.0f}, {2}, float32);
  array out = scatter_add_axis(src, indices, values, 0, stream);
  check_floats(out, {3.0f, 0.0f}, stream);
}

TEST_CASE("put_along_axis on a negative-stride source matches contiguous copy") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Bug class: a row-reversed view of the source array has a negative
  // stride along axis 0; the int32 path in ScatterAxis::eval_gpu
  // passed src.strides(0) (int64_t = -8) into checked_u32(size_t, ...)
  // unchecked, which cast a negative int64 to 0xFFFFFFFFFFFFFFF8 and
  // tripped the "with more than UINT32_MAX elements" refusal on an
  // 8x8 input. bf16 happened to pass because the check fires before
  // the dtype branch. After the fix the view route matches the
  // contiguous copy on every supported dtype.
  array base = array(
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
       9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f},
      {8, 2},
      float32);
  array indices = array({0, 1, 2, 3}, {4, 1}, int32);
  array values = array({100.0f, 200.0f, 300.0f, 400.0f,
                         500.0f, 600.0f, 700.0f, 800.0f},
                       {4, 2},
                       float32);
  array view = slice(base, Shape{7, 0}, Shape{-9, 2}, Shape{-1, 1});
  array copy = contiguous(view, false, stream);
  array out_view = put_along_axis(view, indices, values, 0, stream);
  array out_copy = put_along_axis(copy, indices, values, 0, stream);
  out_view.eval();
  out_copy.eval();
  synchronize(stream);
  check_floats(out_view,
               std::vector<float>(out_copy.data<float>(),
                                  out_copy.data<float>() + out_copy.size()),
               stream);
  array base_i = array(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
      {8, 2},
      int32);
  array values_i = array({100, 200, 300, 400, 500, 600, 700, 800},
                         {4, 2},
                         int32);
  array view_i = slice(base_i, Shape{7, 0}, Shape{-9, 2}, Shape{-1, 1});
  array copy_i = contiguous(view_i, false, stream);
  array out_view_i = put_along_axis(view_i, indices, values_i, 0, stream);
  array out_copy_i = put_along_axis(copy_i, indices, values_i, 0, stream);
  out_view_i.eval();
  out_copy_i.eval();
  synchronize(stream);
  check_ints(out_view_i,
             std::vector<int32_t>(out_copy_i.data<int32_t>(),
                                  out_copy_i.data<int32_t>() +
                                      out_copy_i.size()),
             stream);
}

TEST_CASE("put_along_axis and scatter_add_axis handle non-contiguous src and non-axis negative strides") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Stream cpu_stream = new_stream(Device::cpu);

  // Build strided-gap, transposed, broadcast, and row-reversed sources:
  // ScatterAxis copies src into a fresh dense out, so destination strides
  // must come from out rather than src (otherwise gapped src writes OOB
  // and transposed/broadcast src corrupt rows).
  array base_f = reshape(arange(0, 60, 1, float32, stream), {6, 10}, stream);
  array idx_gap = array(
      {0, 4, 2, 1, 3, 2, 4, 0, 1, 3, 0, 2, 3, 1, 4, 2, 0, 4},
      {6, 3},
      int32);
  array upd_gap = reshape(arange(100, 118, 1, float32, stream), {6, 3}, stream);

  auto verify_same = [&](const array& got, const array& ref, const char* label) {
    array got_f = astype(contiguous(got, false, stream), float32, stream);
    array ref_f = astype(contiguous(ref, false, cpu_stream), float32, cpu_stream);
    got_f.eval();
    ref_f.eval();
    sync_gpu(stream);
    REQUIRE_EQ(got_f.size(), ref_f.size());
    const float* g = got_f.data<float>();
    const float* r = ref_f.data<float>();
    for (size_t i = 0; i < got_f.size(); ++i) {
      INFO(label, " idx=", i, " got=", g[i], " want=", r[i]);
      CHECK(g[i] == doctest::Approx(r[i]).epsilon(1e-4));
    }
  };

  // 1) Strided-gap src (base[:, ::2]) across dtypes and both None + Sum modes
  for (Dtype dt : {float32, float16, bfloat16, int32, bool_}) {
    array b = dt == bool_
        ? equal(remainder(arange(0, 60, 1, int32, stream), array(3, int32), stream),
                array(0, int32),
                stream)
        : astype(arange(0, 60, 1, int32, stream), dt, stream);
    b = reshape(b, {6, 10}, stream);
    array u = dt == bool_
        ? equal(remainder(arange(0, 18, 1, int32, stream), array(2, int32), stream),
                array(1, int32),
                stream)
        : astype(arange(1, 19, 1, int32, stream), dt, stream);
    u = reshape(u, {6, 3}, stream);
    array src_gap = slice(b, Shape{0, 0}, Shape{6, 10}, Shape{1, 2});
    verify_same(
        put_along_axis(src_gap, idx_gap, u, 1, stream),
        put_along_axis(src_gap, idx_gap, u, 1, cpu_stream),
        "put_along_axis strided-gap");
    verify_same(
        scatter_add_axis(src_gap, idx_gap, u, 1, stream),
        scatter_add_axis(src_gap, idx_gap, u, 1, cpu_stream),
        "scatter_add_axis strided-gap");
  }

  // 2) Transposed src (col-major strides on row-major out)
  array src_t = transpose(base_f, {1, 0}, stream); // shape (10, 6)
  array idx_t = reshape(
      remainder(arange(0, 30, 1, int32, stream), array(6, int32), stream),
      {10, 3},
      stream);
  array upd_t = reshape(arange(200, 230, 1, float32, stream), {10, 3}, stream);
  verify_same(
      put_along_axis(src_t, idx_t, upd_t, 1, stream),
      put_along_axis(src_t, idx_t, upd_t, 1, cpu_stream),
      "put_along_axis transposed");
  verify_same(
      scatter_add_axis(src_t, idx_t, upd_t, 1, stream),
      scatter_add_axis(src_t, idx_t, upd_t, 1, cpu_stream),
      "scatter_add_axis transposed");

  // 3) Broadcast src (zero stride on axis 0)
  array row = reshape(arange(1, 6, 1, float32, stream), {1, 5}, stream);
  array src_bcast = broadcast_to(row, {6, 5}, stream);
  verify_same(
      put_along_axis(src_bcast, idx_gap, upd_gap, 1, stream),
      put_along_axis(src_bcast, idx_gap, upd_gap, 1, cpu_stream),
      "put_along_axis broadcast");
  verify_same(
      scatter_add_axis(src_bcast, idx_gap, upd_gap, 1, stream),
      scatter_add_axis(src_bcast, idx_gap, upd_gap, 1, cpu_stream),
      "scatter_add_axis broadcast");

  // 4) Non-axis negative strides on both src and updates (scatter along axis 1)
  array src_rev_row = slice(base_f, Shape{5, 0}, Shape{-7, 5}, Shape{-1, 1});
  array upd_rev_row = slice(upd_gap, Shape{5, 0}, Shape{-7, 3}, Shape{-1, 1});
  verify_same(
      put_along_axis(src_rev_row, idx_gap, upd_rev_row, 1, stream),
      put_along_axis(src_rev_row, idx_gap, upd_rev_row, 1, cpu_stream),
      "put_along_axis non-axis neg stride");
  verify_same(
      scatter_add_axis(src_rev_row, idx_gap, upd_rev_row, 1, stream),
      scatter_add_axis(src_rev_row, idx_gap, upd_rev_row, 1, cpu_stream),
      "scatter_add_axis non-axis neg stride");
}

TEST_CASE("take_along_axis handles negative-stride sources on axis and non-axis dims") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Stream cpu_stream = new_stream(Device::cpu);

  array idx = array(
      {0, 4, 2, -1, 1, 3, 2, 0, -2, 4, 1, 2},
      {4, 3},
      int32);
  for (Dtype dt : {float32, float16, bfloat16, int32, bool_}) {
    array base = dt == bool_
        ? equal(remainder(arange(0, 20, 1, int32, stream), array(2, int32), stream),
                array(0, int32),
                stream)
        : astype(arange(0, 20, 1, int32, stream), dt, stream);
    base = reshape(base, {4, 5}, stream);
    // Negative stride on non-axis dim (axis 0 reversed, gather axis 1)
    array rev_row = slice(base, Shape{3, 0}, Shape{-5, 5}, Shape{-1, 1});
    // Negative stride on gather axis (axis 1 reversed, gather axis 1)
    array rev_col = slice(base, Shape{0, 4}, Shape{4, -6}, Shape{1, -1});
    for (const auto& src : {rev_row, rev_col}) {
      array got = astype(
          contiguous(take_along_axis(src, idx, 1, stream), false, stream),
          float32,
          stream);
      array ref = astype(
          contiguous(take_along_axis(src, idx, 1, cpu_stream), false, cpu_stream),
          float32,
          cpu_stream);
      got.eval();
      ref.eval();
      sync_gpu(stream);
      REQUIRE_EQ(got.size(), ref.size());
      const float* g = got.data<float>();
      const float* r = ref.data<float>();
      for (size_t i = 0; i < got.size(); ++i) {
        CHECK(g[i] == doctest::Approx(r[i]).epsilon(1e-4));
      }
    }
  }
}

TEST_CASE("scatter_add_axis accumulates both complex components") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src = array(
      {complex64_t{1, 1}, complex64_t{2, 2}}, {2}, complex64);
  array indices =
      array({int64_t(-2), int64_t(-2)}, {2}, int64);
  array updates = array(
      {complex64_t{3, 4}, complex64_t{5, 6}}, {2}, complex64);
  check_complex(
      scatter_add_axis(src, indices, updates, 0, stream),
      {{9, 11}, {2, 2}},
      stream);
}

// ---------------------------------------------------------------------------
// MaskedScatter
// ---------------------------------------------------------------------------

TEST_CASE("masked_scatter fills true positions from the source in order") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array dst = array({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3}, float32);
  array mask = array({0, 1, 1, 0, 1, 0}, {2, 3}, bool_);
  array value = array({-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f}, {6},
                      float32);
  array out = masked_scatter(dst, mask, value, stream);
  // Row 0: positions 1, 2 get -1, -2; row 1: position 1 gets -4, the
  // first element of row 1's own source segment.
  check_floats(out, {1, -1, -2, 4, -3, 6}, stream);
}

TEST_CASE("masked_scatter materializes a broadcast source slice") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array dst = zeros({2, 3}, float32, stream);
  array mask = array({1, 0}, {2}, bool_);
  array src = array({2.0f, 3.0f, 4.0f}, {3}, float32);
  check_floats(
      masked_scatter(dst, mask, src, stream),
      {2, 3, 4, 0, 0, 0},
      stream);
}

TEST_CASE("masked_scatter ignores surplus source elements") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array dst = array({0.0f, 0.0f, 0.0f}, {3}, float32);
  array mask = array({1, 0, 1}, {3}, bool_);
  array src = array({9.0f, 8.0f, 7.0f, 6.0f}, {4}, float32);
  array out = masked_scatter(dst, mask, src, stream);
  check_floats(out, {9, 0, 8}, stream);
}

TEST_CASE("masked_scatter broadcasts a scalar value") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array dst = array({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, float32);
  array mask = array({0, 1, 1, 0}, {2, 2}, bool_);
  array value = array(-7.0f);
  array out = masked_scatter(dst, mask, value, stream);
  // Row 0: position 1 gets -7; row 1: position 0 gets -7.
  check_floats(out, {1, -7, -7, 4}, stream);
}

TEST_CASE("masked_scatter skips writes when the source runs out") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Three true positions but only two source elements: the third write
  // is skipped, matching the upstream Metal kernel behavior.
  array dst = array({1.0f, 2.0f, 3.0f}, {3}, float32);
  array mask = array({1, 1, 1}, {3}, bool_);
  array src = array({-1.0f, -2.0f}, {2}, float32);
  array out = masked_scatter(dst, mask, src, stream);
  check_floats(out, {-1, -2, 3}, stream);
}


// TRAILING-WRITE DEFECT (2026-10-07, open): in earlier runs the trailing
// true positions of the LAST word came back as their dst values. Leading
// hypothesis: the exclusive int32 scan (ScanGeneralI32 over the cast
// uint32 mask) undercounts the tail on this shape family, OR the
// last-word atomicAnd/atomicOr pair races the dst copy (copy_gpu and the
// scatter kernel are separate dispatches; a missing barrier would let
// the scatter's AND land before the copy's write, which then ORs nothing
// and overwrites the byte). BYTE-DUMP PLAN (next GPU session):
// 1. Run the bool case with MLX_OMARCHY_MS_BOOL_DEBUG=1 (offsets dump
//    already wired in eval_gpu) and record offsets[0..5] for the 6-elem
//    case: expect [0,1,1,2,2,3].
// 2. If offsets are correct: insert a full-barrier + re-read of out
//    between the dst copy and the scatter dispatch (copy_gpu_inplace
//    General + explicit encoder barrier) to test the ordering race.
// 3. If offsets are wrong: dump counts (the cast uint32 mask) and the
//    raw scan output separately to split cast vs scan.

TEST_CASE("bool cumsum after a bool atomic-pair copy inside one batch") {
  // Micro-repro for the MaskedScatter bool defect: the scatter records a
  // packed-bool atomic-pair copy (dst -> out) and THEN an exclusive int32
  // scan of the same kind of packed mask. If the scan's read of its input
  // (or its write) is lost after the preceding atomic-pair dispatch, this
  // reproduces the all-zero offsets without MaskedScatter in the graph.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);

  std::vector<uint8_t> mb = {1, 0, 1, 0, 1, 1};
  array mask_flat = array(mb.begin(), Shape{6}, bool_);

  // The atomic-pair copy: bool -> bool dense copy (records the same
  // CopyGeneralBool atomic kernel the MaskedScatter bool branch records
  // before its scan).
  array copied = astype(mask_flat, bool_, stream);
  copied.eval();
  encoder.add_temporary(copied);

  // The scan, recorded on the same encoder right after the atomics.
  // Exclusive prefix sum of [1,0,1,0,1,1] is [0,1,1,2,2,3].
  array offsets = cumsum(copied, 0, false, false, stream);
  encoder.add_temporary(offsets);
  offsets.eval();
  sync_gpu(stream);
  const int* ov = offsets.data<int>();
  const int want[6] = {0, 1, 1, 2, 2, 3};
  for (int i = 0; i < 6; ++i) {
    CHECK_MESSAGE(ov[i] == want[i], "micro offsets[", i, "]: got ", ov[i],
                  " want ", want[i]);
  }

  // Control: the same scan without the preceding atomic copy.
  array offsets_direct = cumsum(mask_flat, 0, false, false, stream);
  encoder.add_temporary(offsets_direct);
  offsets_direct.eval();
  sync_gpu(stream);
  const int* dv = offsets_direct.data<int>();
  for (int i = 0; i < 6; ++i) {
    CHECK_MESSAGE(dv[i] == want[i], "direct offsets[", i, "]: got ", dv[i],
                  " want ", want[i]);
  }
}

TEST_CASE("masked_scatter supports bool arrays (upstream #4635)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // The NumPy/CPU reference, computed here so the expectations cannot
  // drift from the semantics: out = dst; rank = 0; for each position i
  // in flat order: if mask[i]: if rank < src.size(): out[i] = src[rank];
  // rank += 1.
  auto check_bools = [](array value,
                        const std::vector<bool>& expected,
                        const Stream& s) {
    value.eval();
    sync_gpu(s);
    const bool* values = value.data<bool>();
    for (size_t i = 0; i < expected.size(); ++i) {
      CHECK_MESSAGE(values[i] == expected[i], "bool element ", i, ": got ",
                    values[i], " want ", expected[i]);
    }
  };
  auto reference = [](std::vector<bool> dst,
                      const std::vector<bool>& mask,
                      const std::vector<bool>& src) {
    std::vector<bool> out = dst;
    size_t rank = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
      if (mask[i]) {
        if (rank < src.size()) {
          out[i] = src[rank];
        }
        rank += 1;
      }
    }
    return out;
  };
  auto make = [](const std::vector<uint8_t>& bits) {
    return array(bits.begin(), Shape{static_cast<int>(bits.size())}, bool_);
  };
  auto to_bits = [](const std::vector<bool>& v) {
    return std::vector<uint8_t>(v.begin(), v.end());
  };

  // 1-D basic: dst [F,T,F,T], mask [F,T,F,T], src [T,F].
  {
    std::vector<bool> dst = {false, true, false, true};
    std::vector<bool> mask = {false, true, false, true};
    std::vector<bool> src = {true, false};
    array out = masked_scatter(
        make(to_bits(dst)), make(to_bits(mask)), make(to_bits(src)), stream);
    check_bools(out, reference(dst, mask, src), stream);
  }

  // Upstream #4635 shape: single-element target and mask (scalar-style).
  {
    std::vector<bool> d0 = {false};
    std::vector<bool> m0t = {true};
    std::vector<bool> m0f = {false};
    std::vector<bool> s0 = {true};
    check_bools(
        masked_scatter(make(to_bits(d0)), make(to_bits(m0t)),
                       make(to_bits(s0)), stream),
        reference(d0, m0t, s0), stream);
    check_bools(
        masked_scatter(make(to_bits(d0)), make(to_bits(m0f)),
                       make(to_bits(s0)), stream),
        reference(d0, m0f, s0), stream);
  }

  // N-dim flattened (2,3): mask trues at 0,2,4,5; src [F,T,F].
  {
    std::vector<bool> ndst = {false, false, false,
                              false, false, false};
    std::vector<bool> nmask = {true,  false, true,
                               false, true,  true};
    std::vector<bool> nsrc = {false, true, false};
    array nout = masked_scatter(
        make(to_bits(ndst)), make(to_bits(nmask)), make(to_bits(nsrc)),
        stream);
    check_bools(nout, reference(ndst, nmask, nsrc), stream);
  }

  // Broadcast scalar source: every true position gets the scalar.
  {
    std::vector<bool> bdst = {false, false, false,
                              false, false, false};
    std::vector<bool> bmask = {true,  false, true,
                               false, true,  true};
    std::vector<bool> bsrc = {true};
    check_bools(
        masked_scatter(make(to_bits(bdst)), make(to_bits(bmask)),
                       make(to_bits(bsrc)), stream),
        reference(bdst, bmask, bsrc), stream);
  }

  // Empty mask: out equals dst.
  {
    std::vector<bool> edst = {false, false, false, false};
    std::vector<bool> emask = {false, false, false, false};
    std::vector<bool> bsrc = {true};
    check_bools(
        masked_scatter(make(to_bits(edst)), make(to_bits(emask)),
                       make(to_bits(bsrc)), stream),
        reference(edst, emask, bsrc), stream);
  }

  // All-true mask: out equals the flat source [T,F,F,T].
  {
    std::vector<bool> adst = {false, false, false, false};
    std::vector<bool> amask = {true, true, true, true};
    std::vector<bool> asrc = {true, false, false, true};
    check_bools(
        masked_scatter(make(to_bits(adst)), make(to_bits(amask)),
                       make(to_bits(asrc)), stream),
        reference(adst, amask, asrc), stream);
  }

  // All-false mask: out equals dst.
  {
    std::vector<bool> afdst = {false, false, false, false};
    std::vector<bool> afmask = {false, false, false, false};
    std::vector<bool> bsrc = {true};
    check_bools(
        masked_scatter(make(to_bits(afdst)), make(to_bits(afmask)),
                       make(to_bits(bsrc)), stream),
        reference(afdst, afmask, bsrc), stream);
  }

  // Source runs out: remaining true positions keep dst.
  {
    std::vector<bool> sdst = {false, false, false};
    std::vector<bool> smask = {true, true, true};
    std::vector<bool> ssrc = {true, true};
    check_bools(
        masked_scatter(make(to_bits(sdst)), make(to_bits(smask)),
                       make(to_bits(ssrc)), stream),
        reference(sdst, smask, ssrc), stream);
  }
}

// Bool-output MaskedScatter beyond single-word masks. The bool route
// (MaskedScatterBool) binds its own buffers rather than going through
// binding(), packs four bool bytes per word, and writes each lane's byte
// with an atomicAnd/atomicOr pair. These cases read the evaluated raw
// storage bytes, so a stale, lost, or non-normalized byte fails even when
// it would still read back as a truthy bool.

namespace {

// The flat-order masked_scatter reference: out = dst; the k-th true mask
// position takes src[k] while the source lasts.
std::vector<uint8_t> masked_scatter_bytes_reference(
    std::vector<uint8_t> out,
    const std::vector<uint8_t>& mask,
    const std::vector<uint8_t>& src) {
  size_t rank = 0;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (mask[i] != 0) {
      if (rank < src.size()) {
        out[i] = src[rank];
      }
      ++rank;
    }
  }
  return out;
}

std::vector<uint8_t> random_bits(size_t count, float density, uint64_t seed) {
  std::vector<uint8_t> bits(count);
  for (auto& bit : bits) {
    bit = lcg(seed) < density ? 1 : 0;
  }
  return bits;
}

array bool_array(const std::vector<uint8_t>& bits, Shape shape) {
  return array(bits.begin(), std::move(shape), bool_);
}

// Every raw storage byte of the evaluated array equals |expected|: each
// byte must be exactly 0 or 1, not merely truthy.
void check_bool_bytes(
    array value,
    const std::vector<uint8_t>& expected,
    const Stream& stream) {
  value.eval();
  sync_gpu(stream);
  REQUIRE_EQ(value.size(), expected.size());
  // Row-major storage, whatever the contiguity flags claim.
  int64_t stride = 1;
  for (int axis = static_cast<int>(value.ndim()) - 1; axis >= 0; --axis) {
    if (value.shape(axis) != 1) {
      REQUIRE_EQ(value.strides(axis), stride);
    }
    stride *= value.shape(axis);
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(value.data<bool>());
  size_t bad = 0;
  size_t first_bad = expected.size();
  for (size_t i = 0; i < expected.size(); ++i) {
    if (bytes[i] != expected[i]) {
      if (bad == 0) {
        first_bad = i;
      }
      ++bad;
    }
  }
  INFO("first bad byte ", first_bad, " of ", expected.size(), ": got ",
       first_bad < expected.size() ? int(bytes[first_bad]) : -1, " want ",
       first_bad < expected.size() ? int(expected[first_bad]) : -1);
  CHECK(bad == 0);
}

size_t count_true(const std::vector<uint8_t>& bits) {
  return static_cast<size_t>(std::count(bits.begin(), bits.end(), 1));
}

} // namespace

TEST_CASE("masked_scatter bool writes exact bytes across packed words and rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  struct Case {
    Shape shape;
    float density;
    int src_delta; // source length = true count + delta
    uint64_t seed;
  };
  // Sizes off the four-byte word grid, multi-word masks whose true
  // positions span several words, 2-D and 3-D rows, a sparse and a dense
  // mask, a surplus source, and a source that runs out mid-word.
  const std::vector<Case> cases = {
      {{5}, 0.5f, 0, 11},
      {{13}, 0.5f, 2, 12},
      {{3, 7}, 0.4f, 0, 13},
      {{2, 3, 7}, 0.6f, 1, 14},
      {{257}, 0.25f, 0, 15},
      {{1031}, 0.9f, -5, 16},
      {{4, 1023}, 0.5f, 0, 17},
  };
  for (const auto& c : cases) {
    size_t n = 1;
    for (int dim : c.shape) {
      n *= static_cast<size_t>(dim);
    }
    CAPTURE(n);
    CAPTURE(c.seed);
    auto dst = random_bits(n, 0.5f, c.seed * 3);
    auto mask = random_bits(n, c.density, c.seed * 5);
    const size_t trues = count_true(mask);
    REQUIRE(static_cast<int64_t>(trues) + c.src_delta > 0);
    auto src = random_bits(
        static_cast<size_t>(static_cast<int64_t>(trues) + c.src_delta), 0.5f,
        c.seed * 7);
    array out = masked_scatter(
        bool_array(dst, c.shape), bool_array(mask, c.shape),
        bool_array(src, {static_cast<int>(src.size())}), stream);
    check_bool_bytes(out, masked_scatter_bytes_reference(dst, mask, src),
                     stream);
  }

  // A leading-row mask broadcasts over the trailing axis: each true row
  // takes the next whole row of the source in order.
  {
    const Shape shape{5, 6};
    std::vector<uint8_t> row_mask = {1, 0, 1, 1, 0};
    auto dst = random_bits(30, 0.5f, 21);
    auto value = random_bits(3 * 6, 0.5f, 22);
    std::vector<uint8_t> flat_mask;
    for (uint8_t bit : row_mask) {
      flat_mask.insert(flat_mask.end(), 6, bit);
    }
    array out = masked_scatter(
        bool_array(dst, shape), bool_array(row_mask, {5}),
        bool_array(value, {3, 6}), stream);
    check_bool_bytes(
        out, masked_scatter_bytes_reference(dst, flat_mask, value), stream);
  }
}

TEST_CASE("masked_scatter bool under vmap scatters each row from its own source") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // vmap flattens the batch into the primitive's leading axis, so the
  // bool kernel sees one row per batch entry: each row ranks only its own
  // trues and reads only its own source row. Source rows are narrower
  // than mask rows, so some rows also run out of source.
  const int batch = 3;
  const int n = 11;
  const int src_n = 5;
  auto dst_bits = random_bits(batch * n, 0.5f, 61);
  auto mask_bits = random_bits(batch * n, 0.6f, 62);
  auto src_bits = random_bits(batch * src_n, 0.5f, 63);
  auto scatter = vmap([&stream](const std::vector<array>& xs) {
    return std::vector<array>{masked_scatter(xs[0], xs[1], xs[2], stream)};
  });
  array out = scatter({bool_array(dst_bits, {batch, n}),
                       bool_array(mask_bits, {batch, n}),
                       bool_array(src_bits, {batch, src_n})})[0];
  std::vector<uint8_t> expected;
  for (int b = 0; b < batch; ++b) {
    auto row = [b](const std::vector<uint8_t>& bits, int width) {
      return std::vector<uint8_t>(bits.begin() + b * width,
                                  bits.begin() + (b + 1) * width);
    };
    auto scattered = masked_scatter_bytes_reference(
        row(dst_bits, n), row(mask_bits, n), row(src_bits, src_n));
    expected.insert(expected.end(), scattered.begin(), scattered.end());
  }
  check_bool_bytes(out, expected, stream);
}

TEST_CASE("masked_scatter bool honors offset views and leaves their parents intact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Each operand can be a row-contiguous slice that starts mid-word in a
  // larger bool allocation. The parents carry their own patterns so a
  // read from the wrong base or a write into the parent shows up.
  const int n = 21;
  const int parent_n = 64;
  const int dst_at = 3;
  const int mask_at = 5;
  const int src_at = 2;
  auto dst_parent_bits = random_bits(parent_n, 0.5f, 31);
  auto mask_parent_bits = random_bits(parent_n, 0.5f, 32);
  auto src_parent_bits = random_bits(parent_n, 0.5f, 33);

  auto window = [](const std::vector<uint8_t>& bits, int at, int count) {
    return std::vector<uint8_t>(bits.begin() + at, bits.begin() + at + count);
  };
  auto view_of = [&](array& parent, int at, int count) {
    array view = slice(parent, {at}, {at + count}, {1}, stream);
    view.eval();
    sync_gpu(stream);
    CHECK(view.offset() == at);
    CHECK(view.buffer().ptr() == parent.buffer().ptr());
    return view;
  };

  const auto dst_bits = window(dst_parent_bits, dst_at, n);
  const auto mask_bits = window(mask_parent_bits, mask_at, n);
  const size_t trues = count_true(mask_bits);
  REQUIRE(trues > 0);
  const auto src_bits = window(src_parent_bits, src_at, static_cast<int>(trues));
  const auto expected =
      masked_scatter_bytes_reference(dst_bits, mask_bits, src_bits);

  // Arms: only dst a view, only the mask, only the source, then all three.
  for (int arm = 0; arm < 4; ++arm) {
    CAPTURE(arm);
    array dst_parent = bool_array(dst_parent_bits, {parent_n});
    array mask_parent = bool_array(mask_parent_bits, {parent_n});
    array src_parent = bool_array(src_parent_bits, {parent_n});
    for (auto* parent : {&dst_parent, &mask_parent, &src_parent}) {
      parent->eval();
    }
    sync_gpu(stream);

    array dst = (arm == 0 || arm == 3)
        ? view_of(dst_parent, dst_at, n)
        : bool_array(dst_bits, {n});
    array mask = (arm == 1 || arm == 3)
        ? view_of(mask_parent, mask_at, n)
        : bool_array(mask_bits, {n});
    array src = (arm == 2 || arm == 3)
        ? view_of(src_parent, src_at, static_cast<int>(trues))
        : bool_array(src_bits, {static_cast<int>(trues)});

    check_bool_bytes(masked_scatter(dst, mask, src, stream), expected, stream);
    check_bool_bytes(dst_parent, dst_parent_bits, stream);
    check_bool_bytes(mask_parent, mask_parent_bits, stream);
    check_bool_bytes(src_parent, src_parent_bits, stream);
  }
}

TEST_CASE("masked_scatter bool output is exact on a recycled allocation") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // A size whose rounded allocation (five pages) no earlier case in this
  // file frees, and whose byte count is off the word grid.
  const int n = 5 * 4096 - 5;
  auto dst_bits = random_bits(n, 0.5f, 41);
  auto mask_bits = random_bits(n, 0.5f, 42);
  auto src_bits = random_bits(count_true(mask_bits), 0.5f, 43);
  array dst = bool_array(dst_bits, {n});
  array mask = bool_array(mask_bits, {n});
  array src = bool_array(src_bits, {static_cast<int>(src_bits.size())});
  for (auto* operand : {&dst, &mask, &src}) {
    operand->eval();
  }
  sync_gpu(stream);

  // Empty the reuse cache, then fill an allocation of the same size class
  // with 0xA5, release it, and drain it into the cache, so it is the only
  // cached buffer the output can reuse. No stale 0xA5 byte may survive the
  // dst copy and the scatter writes.
  clear_cache();
  const void* poisoned = nullptr;
  {
    array poison = full({5 * 4096}, 0xA5, uint8, stream);
    poison.eval();
    sync_gpu(stream);
    poisoned = poison.buffer().ptr();
  }
  array drain = add(array(1), array(1), stream);
  drain.eval();
  sync_gpu(stream);

  array out = masked_scatter(dst, mask, src, stream);
  out.eval();
  sync_gpu(stream);
  CHECK_MESSAGE(out.buffer().ptr() == poisoned,
                "the output did not land on the poisoned allocation");
  check_bool_bytes(
      out, masked_scatter_bytes_reference(dst_bits, mask_bits, src_bits),
      stream);
}

TEST_CASE("masked_scatter with an empty source returns the destination") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // A nonempty mask with true bytes and a zero-element source: every true
  // position keeps dst, and the scatter kernel is never dispatched with the
  // empty (unbindable) source. A one-element source of the same dtype is
  // the control that does dispatch it.
  auto run = [&stream](array dst, array mask, array src, uint64_t& dispatches) {
    for (auto* operand : {&dst, &mask, &src}) {
      operand->eval();
    }
    sync_gpu(stream);
    const uint64_t before =
        omarchy::trace::counters().vk_compute_dispatches.load();
    array out = masked_scatter(dst, mask, src, stream);
    out.eval();
    sync_gpu(stream);
    dispatches = omarchy::trace::counters().vk_compute_dispatches.load() -
        before;
    return out;
  };
  uint64_t empty_dispatches = 0;
  uint64_t control_dispatches = 0;

  std::vector<uint8_t> dst_bits = {1, 0, 1, 1, 0, 1};
  std::vector<uint8_t> mask_bits = {1, 1, 0, 1, 0, 1};
  check_bool_bytes(
      run(bool_array(dst_bits, {6}), bool_array(mask_bits, {6}),
          zeros({0}, bool_, stream), empty_dispatches),
      dst_bits, stream);
  run(bool_array(dst_bits, {6}), bool_array(mask_bits, {6}),
      zeros({1}, bool_, stream), control_dispatches);
  CHECK(empty_dispatches + 1 == control_dispatches);

  auto float_dst = [] { return array({1.0f, 2.0f, 3.0f}, {3}, float32); };
  auto float_mask = [] { return array({1, 0, 1}, {3}, bool_); };
  check_floats(
      run(float_dst(), float_mask(), zeros({0}, float32, stream),
          empty_dispatches),
      {1, 2, 3}, stream);
  run(float_dst(), float_mask(), zeros({1}, float32, stream),
      control_dispatches);
  CHECK(empty_dispatches + 1 == control_dispatches);
}

TEST_CASE("masked_scatter bool refuses masks past its dispatch and rank limits") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Each refusal names its limit and records no GPU work (no compute
  // dispatch, buffer copy or fill): one invocation per mask byte in one
  // dispatch, and mask.size() * row_length at most 2^34 (a single row of
  // 131072 bytes).
  auto refusal = [&stream](int n) {
    array dst = zeros({n}, bool_, stream);
    array mask = zeros({n}, bool_, stream);
    array src = ones({1}, bool_, stream);
    for (auto* operand : {&dst, &mask, &src}) {
      operand->eval();
    }
    sync_gpu(stream);
    auto& counters = omarchy::trace::counters();
    auto recorded = [&counters] {
      return counters.vk_compute_dispatches.load() +
          counters.vk_buffer_copies.load() + counters.vk_buffer_fills.load();
    };
    const uint64_t before = recorded();
    std::string error =
        evaluation_error(masked_scatter(dst, mask, src, stream));
    sync_gpu(stream);
    CHECK(recorded() == before);
    return error;
  };
  CHECK(refusal(static_cast<int>(omarchy::kLogicalChunkElements) + 1)
            .find("MaskedScatter bool element count") != std::string::npos);
  CHECK(refusal(131073).find("MaskedScatter bool row length") !=
        std::string::npos);
}

TEST_CASE("masked_scatter bool result stays exact through a concatenate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // The scatter result feeds a concatenate along an inner axis, once with
  // no eval in between (the scatter, its dst copy and both concatenate
  // copies share one submission, and the second copy writes past the
  // first half's extent) and once evaluated first as the ordered control.
  const Shape half_shape{1, 8, 64, 16};
  const int rows = 8;
  const int half_row = 64 * 16;
  const int n = rows * half_row;
  auto dst_bits = random_bits(n, 0.5f, 51);
  auto mask_bits = random_bits(n, 0.5f, 52);
  auto src_bits = random_bits(count_true(mask_bits), 0.5f, 53);
  const auto scattered_bits =
      masked_scatter_bytes_reference(dst_bits, mask_bits, src_bits);
  std::vector<uint8_t> expected;
  for (int r = 0; r < rows; ++r) {
    expected.insert(expected.end(), scattered_bits.begin() + r * half_row,
                    scattered_bits.begin() + (r + 1) * half_row);
    expected.insert(expected.end(), half_row, 0);
  }

  auto scattered = [&]() {
    return reshape(
        masked_scatter(bool_array(dst_bits, {n}), bool_array(mask_bits, {n}),
                       bool_array(src_bits,
                                  {static_cast<int>(src_bits.size())}),
                       stream),
        half_shape, stream);
  };

  array lazy =
      concatenate({scattered(), zeros(half_shape, bool_, stream)}, 2, stream);
  check_bool_bytes(lazy, expected, stream);

  // Ordered control: the scatter evaluates first.
  array first = scattered();
  first.eval();
  sync_gpu(stream);
  array ordered =
      concatenate({first, zeros(half_shape, bool_, stream)}, 2, stream);
  check_bool_bytes(ordered, expected, stream);
}

TEST_CASE("masked_scatter carries the scan across chunks and rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Two rows of 600 elements (three 256-wide chunks each) with every
  // other position true: 300 writes per row must chain through the
  // shared-memory carry across chunk boundaries without dropping or
  // reordering a single assignment.
  const int rows = 2;
  const int cols = 600;
  std::vector<float> dst_data(rows * cols, 0.0f);
  array dst = array(dst_data.data(), Shape({rows, cols}), float32);
  std::vector<unsigned char> bytes(rows * cols, 0);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; c += 2) {
      bytes[r * cols + c] = 1;
    }
  }
  array mask = array(bytes.data(), Shape({rows, cols}), bool_);
  // With a 2-D mask the op layer supplies a 1-D value and expands a
  // leading batch dim, so the primitive sees ONE row: the j-th true
  // position in flat mask order consumes value[j].
  std::vector<float> value_data(rows * cols, 0.0f);
  for (int k = 0; k < rows * cols; ++k) {
    value_data[k] = -static_cast<float>(k);
  }
  array value = array(value_data.data(), Shape({rows * cols}), float32);
  array out = masked_scatter(dst, mask, value, stream);
  std::vector<float> expected(rows * cols, 0.0f);
  for (int k = 0; k < rows * cols / 2; ++k) {
    expected[2 * k] = -static_cast<float>(k);
  }
  check_floats(out, expected, stream);
}

TEST_CASE("masked_scatter supports int32 and float16 data") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array dst = array({1, 2, 3, 4}, {4}, int32);
  array mask = array({1, 0, 0, 1}, {4}, bool_);
  array src = array({-1, -4}, {2}, int32);
  array out = masked_scatter(dst, mask, src, stream);
  check_ints(out, {-1, 2, 3, -4}, stream);

  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.shader_float16 ||
      !capabilities.storage_buffer_16bit_access) {
    skip("Vulkan device lacks required FP16 storage features.");
    return;
  }
  array f16dst = astype(array({1.0f, 2.0f}, {2}, float32), float16, stream);
  array f16mask = array({0, 1}, {2}, bool_);
  array f16src = astype(array({5.0f}, {1}, float32), float16, stream);
  array f16out = masked_scatter(f16dst, f16mask, f16src, stream);
  check_floats(astype(f16out, float32, stream), {1, 5}, stream);
}

TEST_CASE("masked_scatter broadcast mask fills whole leading rows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // A [2] mask over a [2, 2] array masks leading rows (upstream expands
  // it to [2, 1] and broadcasts), and a scalar value fills every masked
  // position.
  array dst = array({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, float32);
  array mask = array({1, 0}, {2}, bool_);
  array value = array(-7.0f);
  check_floats(masked_scatter(dst, mask, value, stream), {-7, -7, 3, 4}, stream);
}

// ---------------------------------------------------------------------------
// Wide-row ArgPartition
// ---------------------------------------------------------------------------


TEST_CASE("argpartition small rows partition exactly on the bitonic path") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // kth = 0: the smallest value lands at position 0.
  {
    std::vector<float> row = {3.0f, -1.0f, 2.0f, -1.0f, 0.0f};
    array a = array(row.data(), Shape({1, 5}), float32);
    array out = argpartition(a, 0, -1, stream);
    out.eval();
    sync_gpu(stream);
    const uint32_t* indices = out.data<uint32_t>();
    CHECK_EQ(row[indices[0]], -1.0f);
  }

  // kth = N-1: the largest value lands at position N-1.
  {
    std::vector<float> row = {3.0f, -1.0f, 2.0f, 9.0f, 0.0f};
    array a = array(row.data(), Shape({1, 5}), float32);
    array out = argpartition(a, 4, -1, stream);
    out.eval();
    sync_gpu(stream);
    const uint32_t* indices = out.data<uint32_t>();
    CHECK_EQ(row[indices[4]], 9.0f);
  }

  // All-equal rows: every position holds the tied value.
  {
    std::vector<float> row(300, 1.5f);
    array a = array(row.data(), Shape({1, 300}), float32);
    array out = argpartition(a, 150, -1, stream);
    out.eval();
    sync_gpu(stream);
    const uint32_t* indices = out.data<uint32_t>();
    for (int i = 0; i < 300; ++i) {
      CHECK_EQ(row[indices[i]], 1.5f);
    }
  }
}

TEST_CASE("argpartition partitions over a non-suffix axis") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array a = array({4.0f, 1.0f, 2.0f, 3.0f}, {2, 2}, float32);
  // kth = 1 along axis 0: the full-sort redirect makes the per-column
  // index output equal argsort: column 0 sorts {4, 2} to {1, 0} and
  // column 1 sorts {1, 3} to {0, 1}.
  array out = argpartition(a, 1, 0, stream);
  out.eval();
  sync_gpu(stream);
  const uint32_t* v = out.data<uint32_t>();
  CHECK_EQ(v[0], 1u);
  CHECK_EQ(v[1], 0u);
  CHECK_EQ(v[2], 0u);
  CHECK_EQ(v[3], 1u);
}

TEST_CASE("argpartition wide rows partition exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Any row length now sorts: the wide-row sort path carries
  // ArgPartition's full-sort redirect past the old 1024 cap, so this
  // value test replaced the refusal pin in the same change.
  std::vector<float> row(2000);
  for (int i = 0; i < 2000; ++i) {
    row[i] = float((i * 48271) % 2009) - 1000.0f;
  }
  array a = array(row.data(), Shape({1, 2000}), float32);
  // kth = 0: position 0 names the minimum's index.
  {
    array out = argpartition(a, 0, -1, stream);
    out.eval();
    sync_gpu(stream);
    const uint32_t* indices = out.data<uint32_t>();
    float smallest = *std::min_element(row.begin(), row.end());
    CHECK_EQ(row[indices[0]], smallest);
  }
  // kth = N-1: position N-1 names the maximum's index.
  {
    array out = argpartition(a, 1999, -1, stream);
    out.eval();
    sync_gpu(stream);
    const uint32_t* indices = out.data<uint32_t>();
    float largest = *std::max_element(row.begin(), row.end());
    CHECK_EQ(row[indices[1999]], largest);
  }
  // kth = 1000: the partition property must hold exactly, like the
  // CPU reference: nothing right of kth is smaller than value[kth],
  // nothing left of kth is larger.
  {
    array out = argpartition(a, 1000, -1, stream);
    out.eval();
    sync_gpu(stream);
    const uint32_t* indices = out.data<uint32_t>();
    float pivot = row[indices[1000]];
    for (int i = 0; i < 1000; ++i) {
      CHECK(row[indices[i]] <= pivot);
    }
    for (int i = 1001; i < 2000; ++i) {
      CHECK(row[indices[i]] >= pivot);
    }
  }
}

// ---------------------------------------------------------------------------
// Attn128: small-k wide-row value Partition (the mx.topk route)
// ---------------------------------------------------------------------------
//
// partition(a, kth, -1) on long float rows with a small tail k routes to a
// one-dispatch radix selection instead of the pad-chunk-merge sort. The
// tail k values must be bit-identical to the sort path's for finite rows;
// ties (NaN, the two zeros) resolve by the order-preserving sign-flip key
// map the kernel documents, which the references below replicate exactly.

namespace {

uint32_t host_key(uint32_t bits) {
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return 0xfffffffeu;
  }
  return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}
uint32_t host_unkey(uint32_t key) {
  return (key & 0x80000000u) != 0u ? (key ^ 0x80000000u) : ~key;
}
uint32_t float_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return bits;
}
float bits_float(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, 4);
  return value;
}
// Round-to-nearest-even f32 -> bf16 (matches the shader's RNE bf16_store).
uint16_t f32_to_bf16_rne(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if (std::isnan(value)) {
    uint32_t nan_payload = (bits >> 16) | 0x40u;
    return static_cast<uint16_t>(nan_payload);
  }
  // cast.comp's RNE: add 0x7fff plus the kept lsb, then drop 16 bits.
  return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
// Exact f16 widening; bf16 is a 16-bit left shift.
float f16_bits_to_float(uint16_t half) {
  uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  uint32_t exp = (half >> 10) & 0x1fu;
  uint32_t man = half & 0x3ffu;
  uint32_t bits;
  if (exp == 0u && man == 0u) {
    bits = sign;
  } else if (exp == 0u) {
    int e = -1;
    uint32_t m = man;
    do {
      ++e;
      m <<= 1;
    } while ((m & 0x400u) == 0u);
    bits = sign | ((127u - 15u - static_cast<uint32_t>(e)) << 23) |
        ((m & 0x3ffu) << 13);
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (man << 13);
  } else {
    bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
  }
  return bits_float(bits);
}

uint64_t smallk_dispatches(
    const std::function<array()>& step,
    const Stream& stream) {
  array out = step();
  out.eval();
  sync_gpu(stream);
  uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
  out = step();
  out.eval();
  sync_gpu(stream);
  return omarchy::trace::counters().vk_compute_dispatches.load() - before;
}

// The documented tie rule, on the host: ascending key order.
std::vector<uint32_t> host_tail_bits(
    const std::vector<uint32_t>& widened_bits,
    int k) {
  std::vector<uint32_t> keys(widened_bits.size());
  for (size_t i = 0; i < widened_bits.size(); ++i) {
    keys[i] = host_key(widened_bits[i]);
  }
  std::vector<size_t> order(widened_bits.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(
      order.begin(), order.end(), [&](size_t a, size_t b) {
        return keys[a] < keys[b];
      });
  std::vector<uint32_t> tail;
  tail.reserve(k);
  for (int i = 0; i < k; ++i) {
    tail.push_back(widened_bits[order[order.size() - static_cast<size_t>(k) + i]]);
  }
  // tail is in ascending key order; the route stores exactly these bits.
  return tail;
}

void require_tail_bits(
    const array& out,
    int kth,
    const std::vector<uint32_t>& expected_tail_bits,
    const Stream& stream,
    const char* what) {
  array dense = contiguous(out);
  dense.eval();
  sync_gpu(stream);
  const uint32_t* words = dense.data<uint32_t>();
  for (int i = 0; i < kth; ++i) {
    // Leading region: the threshold fill, always <= the first tail value.
    CHECK_MESSAGE(
        host_key(words[i]) <= host_key(words[kth]),
        what,
        " leading slot ",
        i,
        " exceeds the threshold");
  }
  for (size_t i = 0; i < expected_tail_bits.size(); ++i) {
    CHECK_MESSAGE(
        words[kth + i] == expected_tail_bits[i],
        what,
        " tail slot ",
        i,
        ": got ",
        words[kth + i],
        " want ",
        expected_tail_bits[i]);
  }
}

std::vector<float> smallk_pattern(size_t count, uint32_t seed) {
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

} // namespace

TEST_CASE("wide-row small-k partition selects the exact tail in one dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int n = 4096;
  auto row = smallk_pattern(n, 101);
  for (int k : {1, 50, 256}) {
    CAPTURE(k);
    array a = array(row.begin(), Shape{1, n}, float32);
    int kth = n - k;
    uint64_t dispatches = smallk_dispatches(
        [&] { return partition(a, kth, -1, stream); }, stream);
    CHECK_EQ(dispatches, 1);
    auto widened = std::vector<uint32_t>(n);
    for (int i = 0; i < n; ++i) {
      widened[i] = float_bits(row[i]);
    }
    require_tail_bits(
        partition(a, kth, -1, stream), kth, host_tail_bits(widened, k), stream,
        "f32 tail");
  }
}

// argpartition(x, kth) with a small kth on long rows: the head select
// (shaders/argpartition_head.comp) against a stable sort on the host. Not
// against argsort on the device: with LP_NATIVE_VECTOR_WIDTH=1024 llvmpipe
// reports 32 lanes and runs 16, and the radix argsort then returns a wrong
// order (Mesa 22.3.6) or corrupts the heap (Mesa 25.2.8).
TEST_CASE("argpartition head select matches the stable argsort head bit for bit") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto set_head = [](const char* value) {
    setenv("MLX_OMARCHY_ARGPARTITION_HEAD", value, 1);
    omarchy::env_note_eval();
  };
  auto last_kernel = [] {
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  const auto head_kernel =
      static_cast<int64_t>(omarchy::ComputeKernel::ArgPartitionHeadF32);
  // Zeros of either sign are equal and every NaN sorts last.
  auto order_key = [](float value) {
    const uint32_t bits = float_bits(value);
    return host_key(bits == 0x80000000u ? 0u : bits);
  };

  struct Case {
    std::string what;
    std::function<float(int, int, float)> value; // (column, n, noise in [0, 1))
  };
  const std::vector<Case> cases = {
      {"random", [](int, int, float u) { return u * 2.0f - 1.0f; }},
      {"all equal", [](int, int, float) { return 1.5f; }},
      {"five values", [](int, int, float u) { return std::floor(u * 5.0f); }},
      {"signed zeros", [](int, int, float u) { return u < 0.5f ? 0.0f : -0.0f; }},
      // Qwen4 QSA: negated relu sums, blocks past the query at +inf.
      {"qsa",
       [inf](int i, int n, float u) {
         return i >= n - n / 3 ? inf : -std::max(0.0f, u - 0.6f);
       }},
      {"fewer visible than k",
       [inf](int i, int, float u) { return i < 100 ? -u : inf; }},
      {"nan and inf",
       [inf, nan](int, int, float u) {
         return u < 0.2f ? nan : u < 0.4f ? inf : u < 0.6f ? -inf : u;
       }},
      {"mostly nan", [nan](int i, int, float) { return i % 997 ? nan : 1.0f; }},
      {"subnormal",
       [](int, int, float u) { return (u - 0.5f) * 1e-39f; }},
  };
  uint64_t state = 2026;
  set_head("1");
  for (auto [rows, n] : std::vector<std::pair<int, int>>{
           {1, 8193}, {3, 20001}, {1, 65536}, {1, 1 << 20}}) {
    for (const auto& c : cases) {
      // The longest row (512 tiles) runs one tie-heavy case.
      if (n == 1 << 20 && c.what != "qsa") {
        continue;
      }
      // One leading element, so the row starts at a nonzero offset.
      std::vector<float> data(1 + rows * n);
      for (int i = 0; i < rows * n; ++i) {
        data[1 + i] = c.value(i % n, n, lcg(state));
      }
      array flat = array(data.begin(), Shape{1 + rows * n}, float32);
      array x = reshape(
          slice(flat, {1}, {1 + rows * n}, stream), {rows, n}, stream);
      x.eval();
      sync_gpu(stream);
      std::vector<std::vector<uint32_t>> want(rows);
      for (int r = 0; r < rows; ++r) {
        const float* row = data.data() + 1 + r * n;
        want[r].resize(n);
        std::iota(want[r].begin(), want[r].end(), 0u);
        std::stable_sort(
            want[r].begin(), want[r].end(), [&](uint32_t a, uint32_t b) {
              return order_key(row[a]) < order_key(row[b]);
            });
      }
      for (int k : n == 8193 ? std::vector<int>{1, 255, 511, 512}
                             : std::vector<int>{512}) {
        CAPTURE(c.what);
        CAPTURE(rows);
        CAPTURE(n);
        CAPTURE(k);
        auto& dispatched = omarchy::trace::counters().vk_compute_dispatches;
        const uint64_t before = dispatched.load();
        array got = argpartition(x, k - 1, -1, stream);
        got.eval();
        sync_gpu(stream);
        CHECK_EQ(dispatched.load() - before, 4u);
        CHECK_EQ(last_kernel(), head_kernel);
        const uint32_t* have = got.data<uint32_t>();
        for (int r = 0; r < rows; ++r) {
          std::vector<uint32_t> all(have + r * n, have + (r + 1) * n);
          bool head = std::equal(all.begin(), all.begin() + k, want[r].begin());
          std::sort(all.begin(), all.end());
          bool permutation = true;
          bool row_order = true;
          for (int i = 0; i < n; ++i) {
            permutation = permutation && all[i] == static_cast<uint32_t>(i);
            row_order = row_order && (i >= k || have[r * n + i] == all[i]);
          }
          // A device that flushes subnormals sees equal zeros.
          CHECK((head || (c.what == "subnormal" && row_order)));
          CHECK(permutation);
        }
      }
    }
  }

  // Off by default, and outside its limits the sort still answers: the bitonic
  // one here, because llvmpipe cannot run the radix sort (above).
  setenv("MLX_OMARCHY_RADIX_ARGSORT", "0", 1);
  auto runs_head = [&](int n, int kth, Dtype dtype) {
    auto row = smallk_pattern(n, 31);
    array x = astype(array(row.begin(), Shape{1, n}, float32), dtype, stream);
    x.eval();
    argpartition(x, kth, -1, stream).eval();
    sync_gpu(stream);
    return last_kernel() == head_kernel;
  };
  set_head("1");
  CHECK(runs_head(8193, 511, float32));
  CHECK_FALSE(runs_head(8193, 512, float32));
  CHECK_FALSE(runs_head(8192, 511, float32));
  CHECK_FALSE(runs_head(8193, 511, int32));
  unsetenv("MLX_OMARCHY_ARGPARTITION_HEAD");
  omarchy::env_note_eval();
  CHECK_FALSE(runs_head(8193, 511, float32));
  unsetenv("MLX_OMARCHY_RADIX_ARGSORT");
  omarchy::env_note_eval();
}

TEST_CASE("wide-row small-k partition covers rows, ties, and 16-bit dtypes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int n = 2048;
  const int k = 5;
  const int kth = n - k;

  // Three rows, f32, with heavy duplicates and the k boundary inside a tie
  // run, plus infinities.
  std::vector<float> rows;
  for (int r = 0; r < 3; ++r) {
    auto row = smallk_pattern(n, 202 + r);
    for (int i = 0; i < k + 3; ++i) {
      row[i] = 7.5f; // duplicate values straddling the boundary
    }
    row[10] = std::numeric_limits<float>::infinity();
    rows.insert(rows.end(), row.begin(), row.end());
  }
  array a = array(rows.begin(), Shape{3, n}, float32);
  uint64_t dispatches = smallk_dispatches(
      [&] { return partition(a, kth, -1, stream); }, stream);
  CHECK_EQ(dispatches, 1);
  std::vector<uint32_t> expected;
  for (int r = 0; r < 3; ++r) {
    std::vector<uint32_t> widened;
    widened.reserve(n);
    for (int i = 0; i < n; ++i) {
      widened.push_back(float_bits(rows[r * n + i]));
    }
    auto tail = host_tail_bits(widened, k);
    expected.insert(expected.end(), tail.begin(), tail.end());
  }
  {
    array dense = contiguous(partition(a, kth, -1, stream));
    dense.eval();
    sync_gpu(stream);
    const uint32_t* words = dense.data<uint32_t>();
    for (int r = 0; r < 3; ++r) {
      for (int i = 0; i < kth; ++i) {
        CHECK(host_key(words[r * n + i]) <= host_key(words[r * n + kth]));
      }
      for (int i = 0; i < k; ++i) {
        CHECK_EQ(words[r * n + kth + i], expected[r * k + i]);
      }
    }
  }

  // 16-bit rows (bf16 and f16). Input comes through astype - never
  // array(uint16_t*, shape, bfloat16), whose init() VALUE-converts each
  // uint16 (0xBF00 became 48896); that ctor was the whole 2026-09-30
  // "bf16 defect". The reference reads back the device-held input words,
  // widens them exactly, stable-sorts by the documented key and takes the
  // INPUT words at the top-k indices, so no host narrowing can disagree.
  // 16-bit rows take the one-dispatch selection on every part (verified
  // on G14C and G13C; the dispatches == 1 asserts below are the route
  // proof per chip).
  constexpr bool kSixteenBitSelects = true;
  std::vector<float> rows16;
  for (int r = 0; r < 2; ++r) {
    auto row = smallk_pattern(n, 303 + r);
    rows16.insert(rows16.end(), row.begin(), row.end());
  }
  array rows16_f32 = array(rows16.begin(), Shape{2, n}, float32);
  for (Dtype dtype : {bfloat16, float16}) {
    CAPTURE(dtype == bfloat16 ? "bf16" : "f16");
    array x = contiguous(astype(rows16_f32, dtype, stream), false, stream);
    x.eval();
    sync_gpu(stream);
    const uint16_t* in_words = x.data<uint16_t>();
    auto widen = [&](uint16_t w) {
      return dtype == bfloat16 ? static_cast<uint32_t>(w) << 16
                               : float_bits(f16_bits_to_float(w));
    };
    uint64_t dispatches = smallk_dispatches(
        [&] { return partition(x, kth, -1, stream); }, stream);
    if (kSixteenBitSelects) {
      CHECK_EQ(dispatches, 1);
    } else {
      CHECK(dispatches > 1);
    }
    array dense = contiguous(partition(x, kth, -1, stream));
    dense.eval();
    sync_gpu(stream);
    const uint16_t* words = dense.data<uint16_t>();
    for (int r = 0; r < 2; ++r) {
      std::vector<uint32_t> keys(n);
      for (int i = 0; i < n; ++i) {
        keys[i] = host_key(widen(in_words[r * n + i]));
      }
      std::vector<int> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return keys[a] < keys[b];
      });
      for (int i = 0; i < k; ++i) {
        CHECK_MESSAGE(
            words[r * n + kth + i] == in_words[r * n + order[n - k + i]],
            "tail r=", r, " i=", i, " got=", words[r * n + kth + i],
            " want=", in_words[r * n + order[n - k + i]]);
      }
      uint32_t first = host_key(widen(words[r * n + kth]));
      for (int i = 0; i < kth; ++i) {
        CHECK(host_key(widen(words[r * n + i])) <= first);
      }
    }
  }
}

TEST_CASE("wide-row small-k partition places NaNs and zero signs by the key map") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int n = 2048;
  const int k = 6;
  const int kth = n - k;
  auto row = smallk_pattern(n, 404);
  row[0] = std::numeric_limits<float>::quiet_NaN();
  row[1] = -0.0f;
  row[2] = 0.0f;
  row[3] = std::numeric_limits<float>::infinity();
  array a = array(row.begin(), Shape{1, n}, float32);
  uint64_t dispatches = smallk_dispatches(
      [&] { return partition(a, kth, -1, stream); }, stream);
  CHECK_EQ(dispatches, 1);
  std::vector<uint32_t> widened(n);
  for (int i = 0; i < n; ++i) {
    widened[i] = float_bits(row[i]);
  }
  // NaN keys of either sign rank above +inf, the two zeros separate
  // (-0.0 below +0.0); the whole row is a bit-preserving permutation.
  array out = contiguous(partition(a, kth, -1, stream));
  out.eval();
  sync_gpu(stream);
  require_tail_bits(
      out, kth, host_tail_bits(widened, k), stream, "NaN tail");
  std::vector<uint32_t> got_sorted(
      out.data<uint32_t>(), out.data<uint32_t>() + n);
  std::vector<uint32_t> want_sorted = widened;
  std::sort(got_sorted.begin(), got_sorted.end());
  std::sort(want_sorted.begin(), want_sorted.end());
  CHECK_EQ(got_sorted, want_sorted);

  // Negative-sign NaNs (e.g. 0xffc00001) and max-payload positive NaNs
  // (0x7fffffff) must also rank above +inf (not below -inf) in both
  // partition and argpartition, with exact bit preservation.
  {
    std::vector<uint32_t> nan_bits(n, 0u);
    nan_bits[17] = 0xffc00001u;
    nan_bits[33] = 0x7fffffffu;
    nan_bits[99] = 0x7f800000u;  // +inf
    nan_bits[123] = 0xff800000u; // -inf
    nan_bits[200] = 0x80000000u; // -0.0
    std::vector<float> nan_row(n);
    for (int i = 0; i < n; ++i) {
      nan_row[i] = bits_float(nan_bits[i]);
    }
    array na = array(nan_row.begin(), Shape{1, n}, float32);
    const int nk = 3;
    const int nkth = n - nk;
    CHECK_EQ(
        smallk_dispatches(
            [&] { return partition(na, nkth, -1, stream); }, stream),
        1u);
    array np_out = contiguous(partition(na, nkth, -1, stream));
    np_out.eval();
    sync_gpu(stream);
    require_tail_bits(
        np_out, nkth, host_tail_bits(nan_bits, nk), stream, "neg-NaN tail");
    std::vector<uint32_t> np_sorted(
        np_out.data<uint32_t>(), np_out.data<uint32_t>() + n);
    std::vector<uint32_t> nan_want = nan_bits;
    std::sort(np_sorted.begin(), np_sorted.end());
    std::sort(nan_want.begin(), nan_want.end());
    CHECK_EQ(np_sorted, nan_want);

    CHECK_EQ(
        smallk_dispatches(
            [&] { return argpartition(na, nkth, -1, stream); }, stream),
        1u);
    array nap = contiguous(argpartition(na, nkth, -1, stream));
    nap.eval();
    sync_gpu(stream);
    const uint32_t* nidx = nap.data<uint32_t>();
    CHECK_EQ(nidx[n - 3], 99u);  // +inf
    CHECK_EQ(nidx[n - 2], 17u);  // negative NaN (row order preserved)
    CHECK_EQ(nidx[n - 1], 33u);  // positive max-payload NaN
  }

  // Float32 / float16 / bfloat16 small-k partition must return a true
  // permutation of the input (not overwrite [0, kth) with the threshold).
  for (Dtype dt : {float32, float16, bfloat16}) {
    std::vector<float> seq(n);
    for (int i = 0; i < n; ++i) {
      seq[i] = static_cast<float>((i * 73) % n) - 500.0f;
    }
    array in = astype(array(seq.begin(), Shape{1, n}, float32), dt, stream);
    in.eval();
    sync_gpu(stream);
    array part = contiguous(partition(in, n - 2, -1, stream));
    array part_sorted = contiguous(sort(part, -1, stream));
    array ref_sorted = contiguous(sort(in, -1, stream));
    part.eval();
    part_sorted.eval();
    ref_sorted.eval();
    sync_gpu(stream);
    if (dt == float32) {
      const uint32_t* p = part_sorted.data<uint32_t>();
      const uint32_t* r = ref_sorted.data<uint32_t>();
      for (int i = 0; i < n; ++i) {
        CHECK_EQ(p[i], r[i]);
      }
    } else {
      const uint16_t* p = part_sorted.data<uint16_t>();
      const uint16_t* r = ref_sorted.data<uint16_t>();
      for (int i = 0; i < n; ++i) {
        CHECK_EQ(p[i], r[i]);
      }
    }
  }
}

TEST_CASE("wide-row shapes outside the small-k selection keep the full sort") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int n = 2048;
  auto row = smallk_pattern(n, 505);

  // kth = 0 asks for the whole row (k = n > 256): the sort path answers and
  // sorts the entire row in one SortRadix dispatch (or multi-dispatch bitonic
  // merge when radix is disabled).
  {
    array a = array(row.begin(), Shape{1, n}, float32);
    uint64_t dispatches = smallk_dispatches(
        [&] { return partition(a, 0, -1, stream); }, stream);
    CHECK(dispatches >= 1);
    array dense = contiguous(partition(a, 0, -1, stream));
    dense.eval();
    sync_gpu(stream);
    const uint32_t* words = dense.data<uint32_t>();
    auto sorted = row;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < n; ++i) {
      CHECK_EQ(words[i], float_bits(sorted[i]));
    }
  }

  // More than 256 rows now takes the 1-dispatch PartitionSmallK route by
  // default (and falls back to the full sort when
  // MLX_OMARCHY_NO_PARTITION_SMALLK_EXT=1).
  {
    std::vector<float> grid;
    for (int r = 0; r < 257; ++r) {
      auto row_r = smallk_pattern(n, 606 + r);
      grid.insert(grid.end(), row_r.begin(), row_r.end());
    }
    array a = array(grid.begin(), Shape{257, n}, float32);
    uint64_t dispatches = smallk_dispatches(
        [&] { return partition(a, n - 4, -1, stream); }, stream);
    CHECK_EQ(dispatches, 1u);
    array dense = contiguous(partition(a, n - 4, -1, stream));
    dense.eval();
    sync_gpu(stream);
    const uint32_t* words = dense.data<uint32_t>();
    for (int r = 0; r < 257; ++r) {
      auto row_r = smallk_pattern(n, 606 + r);
      auto sorted = row_r;
      std::sort(sorted.begin(), sorted.end());
      uint32_t thresh_key = host_key(float_bits(sorted[n - 4]));
      for (int i = 0; i < n - 4; ++i) {
        CHECK(host_key(words[r * n + i]) <= thresh_key);
      }
      for (int i = 0; i < 4; ++i) {
        CHECK_EQ(
            words[r * n + n - 4 + i], float_bits(sorted[n - 4 + i]));
      }
    }

    // Kill switch restores the full-sort fallback for rows > 256.
    setenv("MLX_OMARCHY_NO_PARTITION_SMALLK_EXT", "1", 1);
    array fb = contiguous(partition(a, n - 4, -1, stream));
    fb.eval();
    sync_gpu(stream);
    unsetenv("MLX_OMARCHY_NO_PARTITION_SMALLK_EXT");
    const uint32_t* fb_words = fb.data<uint32_t>();
    for (int r : {0, 256}) {
      auto row_r = smallk_pattern(n, 606 + r);
      std::sort(row_r.begin(), row_r.end());
      for (int i = 0; i < n; ++i) {
        CHECK_EQ(fb_words[r * n + i], float_bits(row_r[i]));
      }
    }
  }

  // Integer rows (int32/uint32, including INT32_MIN/INT32_MAX/UINT32_MAX
  // sentinel edges and non-power-of-two k) take the 1-dispatch PartitionSmallK
  // and PartitionSmallKArg routes and emit true permutations.
  {
    std::vector<int32_t> irow(n);
    for (int i = 0; i < n; ++i) {
      irow[i] = static_cast<int32_t>((i * 2654435761u) % 1000u) - 500;
    }
    irow[7] = std::numeric_limits<int32_t>::max();
    irow[19] = std::numeric_limits<int32_t>::min();
    irow[513] = std::numeric_limits<int32_t>::max();
    array a = array(irow.begin(), Shape{1, n}, int32);
    for (int k : {3, 8, 17}) {
      uint64_t p_dispatches = smallk_dispatches(
          [&] { return partition(a, n - k, -1, stream); }, stream);
      CHECK_EQ(p_dispatches, 1u);
      array dense = contiguous(partition(a, n - k, -1, stream));
      dense.eval();
      sync_gpu(stream);
      const int32_t* words = dense.data<int32_t>();
      auto sorted = irow;
      std::sort(sorted.begin(), sorted.end());
      // Exact ascending top-k tail and true permutation of the whole row.
      for (int i = 0; i < k; ++i) {
        CHECK_EQ(words[n - k + i], sorted[n - k + i]);
      }
      for (int i = 0; i < n - k; ++i) {
        CHECK(words[i] <= sorted[n - k]);
      }
      std::vector<int32_t> got_sorted(words, words + n);
      std::sort(got_sorted.begin(), got_sorted.end());
      CHECK_EQ(got_sorted, sorted);

      uint64_t ap_dispatches = smallk_dispatches(
          [&] { return argpartition(a, n - k, -1, stream); }, stream);
      CHECK_EQ(ap_dispatches, 1u);
      array ap = contiguous(argpartition(a, n - k, -1, stream));
      ap.eval();
      sync_gpu(stream);
      const uint32_t* idx = ap.data<uint32_t>();
      std::vector<uint8_t> seen(n, 0);
      for (int i = 0; i < n; ++i) {
        REQUIRE(idx[i] < static_cast<uint32_t>(n));
        CHECK_EQ(seen[idx[i]], 0);
        seen[idx[i]] = 1;
      }
      for (int i = 0; i < n - k; ++i) {
        CHECK(irow[idx[i]] <= sorted[n - k]);
      }
      for (int i = 0; i < k; ++i) {
        CHECK_EQ(irow[idx[n - k + i]], sorted[n - k + i]);
      }
    }

    // uint32 with UINT32_MAX ties and non-power-of-two k = 3 (kills sentinel
    // index tie-break bugs where sentinel (0xffffffff, 0) beat real indices).
    std::vector<uint32_t> urow(n);
    for (int i = 0; i < n; ++i) {
      urow[i] = (static_cast<uint32_t>(i) * 2654435761u) ^ 0x5a5a5a5au;
    }
    urow[11] = std::numeric_limits<uint32_t>::max();
    urow[777] = std::numeric_limits<uint32_t>::max();
    urow[1500] = 0u;
    array au = array(urow.begin(), Shape{1, n}, uint32);
    for (int k : {3, 5, 16}) {
      uint64_t p_dispatches = smallk_dispatches(
          [&] { return partition(au, n - k, -1, stream); }, stream);
      CHECK_EQ(p_dispatches, 1u);
      array pu = contiguous(partition(au, n - k, -1, stream));
      pu.eval();
      sync_gpu(stream);
      const uint32_t* pwords = pu.data<uint32_t>();
      auto usorted = urow;
      std::sort(usorted.begin(), usorted.end());
      for (int i = 0; i < k; ++i) {
        CHECK_EQ(pwords[n - k + i], usorted[n - k + i]);
      }
      for (int i = 0; i < n - k; ++i) {
        CHECK(pwords[i] <= usorted[n - k]);
      }
      std::vector<uint32_t> got_u(pwords, pwords + n);
      std::sort(got_u.begin(), got_u.end());
      CHECK_EQ(got_u, usorted);

      uint64_t ap_dispatches = smallk_dispatches(
          [&] { return argpartition(au, n - k, -1, stream); }, stream);
      CHECK_EQ(ap_dispatches, 1u);
      array apu = contiguous(argpartition(au, n - k, -1, stream));
      apu.eval();
      sync_gpu(stream);
      const uint32_t* uidx = apu.data<uint32_t>();
      std::vector<uint8_t> seen(n, 0);
      for (int i = 0; i < n; ++i) {
        REQUIRE(uidx[i] < static_cast<uint32_t>(n));
        CHECK_EQ(seen[uidx[i]], 0);
        seen[uidx[i]] = 1;
      }
      for (int i = 0; i < n - k; ++i) {
        CHECK(urow[uidx[i]] <= usorted[n - k]);
      }
      for (int i = 0; i < k; ++i) {
        CHECK_EQ(urow[uidx[n - k + i]], usorted[n - k + i]);
      }
    }

    // Batched rows > 256 for ArgPartition too (e.g. prefill MoE router).
    std::vector<uint32_t> ugrid(300 * n);
    for (int r = 0; r < 300; ++r) {
      for (int i = 0; i < n; ++i) {
        ugrid[r * n + i] =
            static_cast<uint32_t>((r + 1) * 1315423911u + i * 2654435761u);
      }
    }
    array ag = array(ugrid.begin(), Shape{300, n}, uint32);
    uint64_t ap_batch_dispatches = smallk_dispatches(
        [&] { return argpartition(ag, n - 6, -1, stream); }, stream);
    CHECK_EQ(ap_batch_dispatches, 1u);
    array apg = contiguous(argpartition(ag, n - 6, -1, stream));
    apg.eval();
    sync_gpu(stream);
    const uint32_t* gidx = apg.data<uint32_t>();
    for (int r : {0, 128, 256, 299}) {
      std::vector<uint32_t> rrow(ugrid.begin() + r * n, ugrid.begin() + (r + 1) * n);
      auto rsorted = rrow;
      std::sort(rsorted.begin(), rsorted.end());
      for (int i = 0; i < 6; ++i) {
        uint32_t chosen = gidx[r * n + n - 6 + i];
        REQUIRE(chosen < static_cast<uint32_t>(n));
        CHECK_EQ(rrow[chosen], rsorted[n - 6 + i]);
      }
    }

    // Kill switch restores the full-sort fallback for integer rows.
    setenv("MLX_OMARCHY_NO_PARTITION_SMALLK_EXT", "1", 1);
    array ifb = contiguous(partition(a, n - 8, -1, stream));
    ifb.eval();
    sync_gpu(stream);
    unsetenv("MLX_OMARCHY_NO_PARTITION_SMALLK_EXT");
    const int32_t* ifb_words = ifb.data<int32_t>();
    auto sorted = irow;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < n; ++i) {
      CHECK_EQ(ifb_words[i], sorted[i]);
    }
  }
}

TEST_CASE("MaskedScatter handles odd-offset mask, 0-D mask, and bool row_contiguous flags") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  Stream cpu_s = new_stream(Device::cpu);
  const auto& caps = omarchy::device(0).capabilities();

  // 1. Odd byte-offset sliced bool masks (offsets 1, 2, 3) and reversed mask
  // across float32, int32, uint32, float16, bfloat16.
  array mask_full = array({0, 1, 0, 1, 1, 0, 1}, {7}, bool_);
  mask_full.eval();
  std::vector<Dtype> dtypes = {float32, int32, uint32};
  if (caps.storage_buffer_16bit_access && caps.shader_float16) {
    dtypes.push_back(float16);
  }
  if (caps.storage_buffer_16bit_access) {
    dtypes.push_back(bfloat16);
  }
  for (Dtype dt : dtypes) {
    array dst = astype(array({1.0f, 2.0f, 3.0f, 4.0f}, {4}, float32), dt, cpu_s);
    array src = astype(array({10.0f, 20.0f, 30.0f, 40.0f}, {4}, float32), dt, cpu_s);
    dst.eval();
    src.eval();
    for (int off : {1, 2, 3}) {
      array m_off = slice(mask_full, {off}, {off + 4}, {1}, cpu_s);
      array got = astype(masked_scatter(dst, m_off, src, stream), float32, stream);
      array ref = astype(masked_scatter(dst, m_off, src, cpu_s), float32, cpu_s);
      got.eval();
      ref.eval();
      REQUIRE_EQ(got.size(), ref.size());
      for (size_t i = 0; i < got.size(); ++i) {
        CHECK_EQ(got.data<float>()[i], ref.data<float>()[i]);
      }
    }
    array m_rev = slice(mask_full, {4}, {0}, {-1}, cpu_s);
    array got_rev = astype(masked_scatter(dst, m_rev, src, stream), float32, stream);
    array ref_rev = astype(masked_scatter(dst, m_rev, src, cpu_s), float32, cpu_s);
    got_rev.eval();
    ref_rev.eval();
    for (size_t i = 0; i < got_rev.size(); ++i) {
      CHECK_EQ(got_rev.data<float>()[i], ref_rev.data<float>()[i]);
    }
  }

  // 2. 0-D scalar mask on non-bool MaskedScatter (both public op and direct
  // primitive with 0-D inputs exercising the mask.ndim() == 0 guard).
  {
    array dst0 = array(1.5f, float32);
    array src0 = array({9.25f}, {1}, float32);
    array mt = array(true, bool_);
    array mf = array(false, bool_);
    array out_t = masked_scatter(dst0, mt, src0, stream);
    array out_f = masked_scatter(dst0, mf, src0, stream);
    out_t.eval();
    out_f.eval();
    CHECK_EQ(out_t.item<float>(), 9.25f);
    CHECK_EQ(out_f.item<float>(), 1.5f);

    array src0_scalar = array(7.5f, float32);
    array direct_t(
        Shape{},
        float32,
        std::make_shared<MaskedScatter>(stream),
        {dst0, mt, src0_scalar});
    array direct_f(
        Shape{},
        float32,
        std::make_shared<MaskedScatter>(stream),
        {dst0, mf, src0_scalar});
    direct_t.eval();
    direct_f.eval();
    CHECK_EQ(direct_t.item<float>(), 7.5f);
    CHECK_EQ(direct_f.item<float>(), 1.5f);
  }

  // 3. 2-D bool MaskedScatter output must have row_contiguous == true and
  // col_contiguous == false (previously inverted).
  {
    array dst2 = array({0, 0, 0, 0, 0, 0}, {2, 3}, bool_);
    array mask2 = array({1, 0, 1, 0, 1, 0}, {2, 3}, bool_);
    array src2 = array({1, 1, 0, 1, 0, 0}, {6}, bool_);
    array out2 = masked_scatter(dst2, mask2, src2, stream);
    array ref2 = masked_scatter(dst2, mask2, src2, cpu_s);
    out2.eval();
    ref2.eval();
    CHECK(out2.flags().contiguous);
    CHECK(out2.flags().row_contiguous);
    CHECK_FALSE(out2.flags().col_contiguous);
    for (size_t i = 0; i < out2.size(); ++i) {
      CHECK_EQ(out2.data<bool>()[i], ref2.data<bool>()[i]);
    }

    array src2_2d = array({1, 1, 0, 1, 0, 0}, {2, 3}, bool_);
    array direct2(
        Shape{2, 3},
        bool_,
        std::make_shared<MaskedScatter>(stream),
        {dst2, mask2, src2_2d});
    direct2.eval();
    CHECK(direct2.flags().contiguous);
    CHECK(direct2.flags().row_contiguous);
    CHECK_FALSE(direct2.flags().col_contiguous);
    std::vector<uint8_t> want_direct2 = {1, 0, 1, 0, 1, 0};
    for (size_t i = 0; i < direct2.size(); ++i) {
      CHECK_EQ(static_cast<uint8_t>(direct2.data<bool>()[i]), want_direct2[i]);
    }
  }
}

TEST_CASE("Power on bool and SliceUpdate reductions handle negative strides") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = new_stream(Device::cpu);

  // 1. Power on bool_ with negative-stride lhs / rhs (routed through
  //    dispatch_compare_bool_to).
  {
    std::vector<bool> a_vals = {
        true, false, true, false, false, true, false, true,
        true, true, false, false};
    std::vector<bool> b_vals = {
        false, true, true, false, true, false, true, true,
        false, true, true, false};
    array a_base(a_vals.begin(), Shape{3, 4}, bool_);
    array b_base(b_vals.begin(), Shape{3, 4}, bool_);
    eval({a_base, b_base});

    array a_rev_g = as_strided(a_base, Shape{3, 4}, Strides{-4, 1}, 8, gpu);
    array b_rev_g = as_strided(b_base, Shape{3, 4}, Strides{4, -1}, 3, gpu);
    array a_rev_c = as_strided(a_base, Shape{3, 4}, Strides{-4, 1}, 8, cpu);
    array b_rev_c = as_strided(b_base, Shape{3, 4}, Strides{4, -1}, 3, cpu);
    eval({a_rev_g, b_rev_g});
    eval({a_rev_c, b_rev_c});

    for (auto [lhs_g, rhs_g, lhs_c, rhs_c] : {
             std::tuple{a_rev_g, b_base, a_rev_c, b_base},
             std::tuple{a_base, b_rev_g, a_base, b_rev_c},
             std::tuple{a_rev_g, b_rev_g, a_rev_c, b_rev_c},
         }) {
      array og = power(lhs_g, rhs_g, gpu);
      array oc = power(lhs_c, rhs_c, cpu);
      eval({og});
      eval({oc});
      REQUIRE_EQ(og.size(), oc.size());
      for (size_t i = 0; i < og.size(); ++i) {
        CHECK_EQ(og.data<bool>()[i], oc.data<bool>()[i]);
      }
    }
  }

  // 2. SliceUpdate reductions (add, prod, max, min) with reversed slices,
  //    stepped reversed slices, negative-stride updates, and scalar/broadcast
  //    updates across float32, float16, bfloat16, int32, and uint32.
  std::vector<float> base_f(6 * 4);
  std::vector<float> upd_f(6 * 4);
  for (size_t i = 0; i < base_f.size(); ++i) {
    base_f[i] = static_cast<float>((static_cast<int>(i) % 7) + 1);
    upd_f[i] = static_cast<float>(((static_cast<int>(i) * 3) % 5) + 1);
  }
  for (Dtype dt : {float32, float16, bfloat16, int32, uint32}) {
    array base_g = astype(array(base_f.begin(), Shape{6, 4}, float32), dt, gpu);
    array base_c = astype(array(base_f.begin(), Shape{6, 4}, float32), dt, cpu);
    array upd_g = astype(array(upd_f.begin(), Shape{6, 4}, float32), dt, gpu);
    array upd_c = astype(array(upd_f.begin(), Shape{6, 4}, float32), dt, cpu);
    eval({base_g, upd_g});
    eval({base_c, upd_c});

    array upd_neg_g = as_strided(upd_g, Shape{6, 4}, Strides{-4, -1}, 23, gpu);
    array upd_neg_c = as_strided(upd_c, Shape{6, 4}, Strides{-4, -1}, 23, cpu);
    array upd_half_g = as_strided(upd_g, Shape{3, 2}, Strides{-4, 2}, 20, gpu);
    array upd_half_c = as_strided(upd_c, Shape{3, 2}, Strides{-4, 2}, 20, cpu);
    array upd_scalar_g = astype(array({2.0f}, Shape{1}, float32), dt, gpu);
    array upd_scalar_c = astype(array({2.0f}, Shape{1}, float32), dt, cpu);
    eval({upd_neg_g, upd_half_g, upd_scalar_g});
    eval({upd_neg_c, upd_half_c, upd_scalar_c});

    auto check_eq = [&](const array& g, const array& c, const std::string& label) {
      array gf = astype(reshape(g, {static_cast<int>(g.size())}, gpu), float32, gpu);
      array cf = astype(reshape(c, {static_cast<int>(c.size())}, cpu), float32, cpu);
      eval({gf});
      eval({cf});
      REQUIRE_EQ(gf.size(), cf.size());
      const float* gp = gf.data<float>();
      const float* cp = cf.data<float>();
      for (size_t i = 0; i < gf.size(); ++i) {
        CHECK_MESSAGE(
            std::fabs(gp[i] - cp[i]) <= 1e-2f,
            label << " idx=" << i << " got=" << gp[i] << " want=" << cp[i]);
      }
    };

    // Reversed axis-0 slice [5:-7:-1, 0:4:1] with contiguous, negative-stride,
    // and scalar updates.
    check_eq(
        slice_update_add(base_g, upd_g, {5, 0}, {-7, 4}, {-1, 1}, gpu),
        slice_update_add(base_c, upd_c, {5, 0}, {-7, 4}, {-1, 1}, cpu),
        "slice_update_add rev0");
    check_eq(
        slice_update_prod(base_g, upd_neg_g, {5, 0}, {-7, 4}, {-1, 1}, gpu),
        slice_update_prod(base_c, upd_neg_c, {5, 0}, {-7, 4}, {-1, 1}, cpu),
        "slice_update_prod rev0+neg_upd");
    check_eq(
        slice_update_max(base_g, upd_half_g, {5, 3}, {-7, -5}, {-2, -2}, gpu),
        slice_update_max(base_c, upd_half_c, {5, 3}, {-7, -5}, {-2, -2}, cpu),
        "slice_update_max rev2x2+neg_upd");
    check_eq(
        slice_update_min(
            base_g,
            broadcast_to(upd_scalar_g, Shape{6, 4}, gpu),
            {5, 3},
            {-7, -5},
            {-1, -1},
            gpu),
        slice_update_min(
            base_c,
            broadcast_to(upd_scalar_c, Shape{6, 4}, cpu),
            {5, 3},
            {-7, -5},
            {-1, -1},
            cpu),
        "slice_update_min rev_both+scalar");
    // Forward slice with negative-stride update.
    check_eq(
        slice_update_add(base_g, upd_neg_g, {0, 0}, {6, 4}, {1, 1}, gpu),
        slice_update_add(base_c, upd_neg_c, {0, 0}, {6, 4}, {1, 1}, cpu),
        "slice_update_add fwd+neg_upd");
  }
}
