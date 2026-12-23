// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Offset handling in the buffer-level copy path. An array's own buffer
// offset (slice views) and the explicit i_offset / o_offset items must both
// reach the vkCmdCopyBuffer / vkCmdFillBuffer offsets. Every expected-value
// check fails if either the source or the destination offset is ignored.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <unordered_set>
#include <vector>

#include "mlx/types/complex.h"

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/device.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

// Compare an evaluated int32 array against expected values by reading the
// host-visible buffer (Omarchy buffers are mapped and coherent).
bool values_equal(const array& a, const std::vector<int32_t>& expected) {
  if (static_cast<size_t>(a.size()) != expected.size()) {
    return false;
  }
  return std::memcmp(
             a.data<int32_t>(),
             expected.data(),
             expected.size() * sizeof(int32_t)) == 0;
}

// Compare an evaluated uint32 array against expected words.
bool words_equal(const array& a, const std::vector<uint32_t>& expected) {
  if (static_cast<size_t>(a.size()) != expected.size()) {
    return false;
  }
  return std::memcmp(
             a.data<uint32_t>(),
             expected.data(),
             expected.size() * sizeof(uint32_t)) == 0;
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

} // namespace

TEST_CASE("bf16 strided copies preserve every storage bit pattern") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  std::vector<uint16_t> bits(65538);
  bits.front() = 0xbeefu;
  bits.back() = 0xcafeu;
  for (uint32_t i = 0; i < 65536; ++i) {
    bits[i + 1] = static_cast<uint16_t>(i);
  }
  array raw(bits.begin(), Shape{65538}, uint16);
  array source = view(raw, bfloat16, s);
  array matrix = reshape(slice(source, {1}, {65537}, {1}, s), {256, 256}, s);
  array transposed = transpose(matrix, {1, 0}, s);
  for (bool reverse : {false, true}) {
    array input = reverse ? flip(transposed, 1, s) : transposed;
    array copied = full(input.shape(), input, s);
    copied.eval();
    omarchy::get_command_encoder(s).synchronize();
    const auto* actual = copied.data<uint16_t>();
    for (uint32_t row = 0; row < 256; ++row) {
      for (uint32_t col = 0; col < 256; ++col) {
        uint32_t original_row = reverse ? 255u - col : col;
        CHECK_EQ(actual[row * 256u + col], bits[1u + original_row * 256u + row]);
      }
    }
  }
}

TEST_CASE("vector copy honors the source slice offset") {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
    return;
  }
  Stream s = gpu_stream();

  array x({100, 101, 102, 103, 104, 105, 106, 107}, int32);
  array v = slice(x, {2}, {6}, {1}, s);
  v.eval();
  CHECK(v.offset() == 2 * static_cast<int64_t>(sizeof(int32_t)));

  // Full::eval_gpu routes a contiguous value array to a Vector copy.
  array y = full(v.shape(), v, s);
  y.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(values_equal(y, {102, 103, 104, 105}));

  // Ownership: the copy owns its bytes. Zero the source view through the
  // device fill path afterwards; y must keep its values while the parent
  // is zeroed exactly inside the view.
  array zero = array(0, int32);
  copy_gpu_inplace(
      zero, v, v.shape(), v.strides(), v.strides(), 0, 0, CopyType::Scalar, s);
  omarchy::get_command_encoder(s).synchronize();

  CHECK(values_equal(y, {102, 103, 104, 105}));
  CHECK(v.buffer().ptr() == x.buffer().ptr());
  const auto* xp = x.data<int32_t>();
  CHECK(xp[0] == 100);
  CHECK(xp[1] == 101);
  CHECK(xp[2] == 0);
  CHECK(xp[3] == 0);
  CHECK(xp[4] == 0);
  CHECK(xp[5] == 0);
  CHECK(xp[6] == 106);
  CHECK(xp[7] == 107);
}

TEST_CASE("vector copy honors explicit item offsets on both sides") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // Destinations are 3-item views over 4-item parents: an explicit
  // o_offset needs buffer slack beyond the logical view.
  array in({10, 11, 12, 13, 14, 15, 16, 17}, int32);
  array parent({9, 9, 9, 9}, int32);
  array out = slice(parent, {0}, {3}, {1}, s);
  out.eval();
  copy_gpu_inplace(
      in,
      out,
      in.shape(),
      in.strides(),
      out.strides(),
      /*i_offset=*/2,
      /*o_offset=*/1,
      CopyType::Vector,
      s);
  omarchy::get_command_encoder(s).synchronize();
  // 3 items are copied from in[2..] to parent items [1..).
  CHECK(values_equal(parent, {9, 12, 13, 14}));

  // The same explicit items combined with a slice view's buffer offset.
  array v = slice(in, {1}, {7}, {1}, s);
  v.eval();
  array parent2({9, 9, 9, 9}, int32);
  array out2 = slice(parent2, {0}, {3}, {1}, s);
  out2.eval();
  copy_gpu_inplace(
      v,
      out2,
      v.shape(),
      v.strides(),
      out2.strides(),
      /*i_offset=*/2,
      /*o_offset=*/1,
      CopyType::Vector,
      s);
  omarchy::get_command_encoder(s).synchronize();
  // The source starts at v's byte offset plus i_offset items.
  CHECK(values_equal(parent2, {9, 13, 14, 15}));
}

TEST_CASE("back-to-back scalar fills stay ordered in one submission") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(s);
  array out = zeros({4}, int32, s);
  out.eval();
  encoder.synchronize();

  uint64_t submissions = omarchy::trace::counters().vk_submissions.load();
  array seven(7, int32);
  array eleven(11, int32);
  copy_gpu_inplace(
      seven, out, out.shape(), out.strides(), out.strides(), 0, 0,
      CopyType::Scalar, s);
  copy_gpu_inplace(
      eleven, out, out.shape(), out.strides(), out.strides(), 0, 0,
      CopyType::Scalar, s);
  array doubled = add(out, out, s);
  array squared = multiply(out, out, s);
  eval({doubled, squared});
  encoder.synchronize();

  CHECK(omarchy::trace::counters().vk_submissions.load() == submissions + 1);
  CHECK(values_equal(doubled, {22, 22, 22, 22}));
  CHECK(values_equal(squared, {121, 121, 121, 121}));
}
TEST_CASE("zero fill honors a slice view offset") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array parent({1, 2, 3, 4, 5, 6, 7, 8}, int32);
  array view = slice(parent, {2}, {6}, {1}, s);
  view.eval();
  array zero = array(0, int32);
  copy_gpu_inplace(
      zero,
      view,
      view.shape(),
      view.strides(),
      view.strides(),
      0,
      0,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();

  const auto* pp = parent.data<int32_t>();
  CHECK(pp[0] == 1);
  CHECK(pp[1] == 2);
  CHECK(pp[2] == 0);
  CHECK(pp[3] == 0);
  CHECK(pp[4] == 0);
  CHECK(pp[5] == 0);
  CHECK(pp[6] == 7);
  CHECK(pp[7] == 8);
}

TEST_CASE("zero fill honors an explicit destination item offset") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array parent({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, int32);
  // An 8-item window at buffer offset 0; the fill starts at item 2 of the
  // window and covers its full length.
  array head = slice(parent, {0}, {8}, {1}, s);
  head.eval();
  array zero = array(0, int32);
  copy_gpu_inplace(
      zero,
      head,
      head.shape(),
      head.strides(),
      head.strides(),
      0,
      /*o_offset=*/2,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();

  const auto* pp = parent.data<int32_t>();
  const std::vector<int32_t> expected = {1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 11, 12};
  for (size_t i = 0; i < expected.size(); ++i) {
    CHECK(pp[i] == expected[i]);
  }
}

TEST_CASE("zero fill handles a 2-byte-aligned destination") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // vkCmdFillBuffer needs 4-byte alignment; a uint16 view at byte offset 2
  // forces the misaligned lead onto the host path.
  array parent({10, 11, 12, 13, 14, 15, 16, 17, 18, 19}, uint16);
  array view = slice(parent, {1}, {7}, {1}, s);
  view.eval();
  array zero = array(0, uint16);
  copy_gpu_inplace(
      zero,
      view,
      view.shape(),
      view.strides(),
      view.strides(),
      0,
      0,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();

  const auto* pp = parent.data<uint16_t>();
  CHECK(pp[0] == 10);
  CHECK(pp[1] == 0);
  CHECK(pp[2] == 0);
  CHECK(pp[3] == 0);
  CHECK(pp[4] == 0);
  CHECK(pp[5] == 0);
  CHECK(pp[6] == 0);
  CHECK(pp[7] == 17);
  CHECK(pp[8] == 18);
  CHECK(pp[9] == 19);

  // The fresh-output public route (Full::eval_gpu Scalar path) stays exact.
  array z = zeros({5}, uint16, s);
  z.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* zp = z.data<uint16_t>();
  for (int i = 0; i < 5; ++i) {
    CHECK(zp[i] == 0);
  }
}

TEST_CASE("zero fill covers sub-word outputs") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // Fewer than four bytes never form a device word; the fill is host-only
  // and the bytes must still be zeroed exactly.
  array zero = array(0, uint8);

  SUBCASE("one byte") {
    array parent({5, 6, 7, 8}, uint8);
    array view = slice(parent, {1}, {2}, {1}, s);
    view.eval();
    copy_gpu_inplace(
        zero,
        view,
        view.shape(),
        view.strides(),
        view.strides(),
        0,
        0,
        CopyType::Scalar,
        s);
    omarchy::get_command_encoder(s).synchronize();
    const auto* pp = parent.data<uint8_t>();
    CHECK(pp[0] == 5);
    CHECK(pp[1] == 0);
    CHECK(pp[2] == 7);
    CHECK(pp[3] == 8);
  }

  SUBCASE("two bytes") {
    array parent({5, 6, 7, 8}, uint8);
    array view = slice(parent, {1}, {3}, {1}, s);
    view.eval();
    copy_gpu_inplace(
        zero,
        view,
        view.shape(),
        view.strides(),
        view.strides(),
        0,
        0,
        CopyType::Scalar,
        s);
    omarchy::get_command_encoder(s).synchronize();
    const auto* pp = parent.data<uint8_t>();
    CHECK(pp[0] == 5);
    CHECK(pp[1] == 0);
    CHECK(pp[2] == 0);
    CHECK(pp[3] == 8);
  }

  SUBCASE("three bytes") {
    array parent({5, 6, 7, 8}, uint8);
    array view = slice(parent, {0}, {3}, {1}, s);
    view.eval();
    copy_gpu_inplace(
        zero,
        view,
        view.shape(),
        view.strides(),
        view.strides(),
        0,
        0,
        CopyType::Scalar,
        s);
    omarchy::get_command_encoder(s).synchronize();
    const auto* pp = parent.data<uint8_t>();
    CHECK(pp[0] == 0);
    CHECK(pp[1] == 0);
    CHECK(pp[2] == 0);
    CHECK(pp[3] == 8);
  }
}

TEST_CASE("nonzero scalar fill honors a slice view offset") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array parent({1, 2, 3, 4, 5, 6, 70, 8}, int32);
  array view = slice(parent, {2}, {6}, {1}, s);
  view.eval();
  array seven(7, int32);
  copy_gpu_inplace(
      seven,
      view,
      view.shape(),
      view.strides(),
      view.strides(),
      0,
      0,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();

  CHECK(view.buffer().ptr() == parent.buffer().ptr());
  const auto* pp = parent.data<int32_t>();
  CHECK(pp[0] == 1);
  CHECK(pp[1] == 2);
  CHECK(pp[2] == 7);
  CHECK(pp[3] == 7);
  CHECK(pp[4] == 7);
  CHECK(pp[5] == 7);
  CHECK(pp[6] == 70);
  CHECK(pp[7] == 8);
}

TEST_CASE("nonzero scalar fill keeps negative and large int32 exact") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // Destinations are 4-item views over 8-item parents: the explicit
  // o_offset starts the fill inside the parent and the edges must keep
  // their bytes.
  SUBCASE("negative value at a nonzero destination offset") {
    array parent({9, 9, 9, 9, 9, 9, 9, 9}, int32);
    array view = slice(parent, {1}, {5}, {1}, s);
    view.eval();
    array neg(-1, int32);
    copy_gpu_inplace(
        neg,
        view,
        view.shape(),
        view.strides(),
        view.strides(),
        0,
        /*o_offset=*/2,
        CopyType::Scalar,
        s);
    omarchy::get_command_encoder(s).synchronize();
    CHECK(words_equal(
        parent,
        {9u,
         9u,
         9u,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         0xFFFFFFFFu,
         9u}));
  }
  // float32 cannot represent 16777217 (it rounds to 16777216); an exact
  // word proves the scalar rode a raw-word transport, not a float.
  SUBCASE("integer beyond the float32 exact range") {
    array parent({9, 9, 9, 9}, int32);
    parent.eval();
    array big(16777217, int32);
    copy_gpu_inplace(
        big,
        parent,
        parent.shape(),
        parent.strides(),
        parent.strides(),
        0,
        0,
        CopyType::Scalar,
        s);
    omarchy::get_command_encoder(s).synchronize();
    CHECK(words_equal(
        parent,
        {16777217u, 16777217u, 16777217u, 16777217u}));
  }

  SUBCASE("large odd int32 stays exact") {
    array parent({9, 9, 9, 9, 9, 9}, int32);
    array view = slice(parent, {0}, {4}, {1}, s);
    view.eval();
    array odd(1000000007, int32);
    copy_gpu_inplace(
        odd,
        view,
        view.shape(),
        view.strides(),
        view.strides(),
        0,
        0,
        CopyType::Scalar,
        s);
    omarchy::get_command_encoder(s).synchronize();
    CHECK(words_equal(
        parent,
        {1000000007u, 1000000007u, 1000000007u, 1000000007u, 9u, 9u}));
  }
}

TEST_CASE("nonzero scalar fill writes uint32 max bit-exact") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array parent({3, 3, 3, 3, 3, 3}, uint32);
  array view = slice(parent, {1}, {5}, {1}, s);
  view.eval();
  array umax(4294967295u, uint32);
  copy_gpu_inplace(
      umax,
      view,
      view.shape(),
      view.strides(),
      view.strides(),
      0,
      0,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();
  CHECK(words_equal(parent, {3u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, 3u}));

  // The all-ones word pattern also round-trips through a fresh output.
  array out = full({3}, 4294967295u, uint32, s);
  out.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(words_equal(out, {4294967295u, 4294967295u, 4294967295u}));
}

TEST_CASE("nonzero integer scalar fills convert without host evaluation") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // int64 rides the 64-bit fill (both little-endian words ride the
  // alpha/beta slots bit-exactly, behind shaderInt64); it must never
  // crash.
  array wide = full({2}, 5, int64, s);
  wide.eval();
  omarchy::get_command_encoder(s).synchronize();
  REQUIRE_EQ(wide.size(), 2u);
  CHECK_EQ(wide.data<int64_t>()[0], int64_t(5));
  CHECK_EQ(wide.data<int64_t>()[1], int64_t(5));

  array out = full({4}, 0.0f, float32, s);
  out.eval();
  array seven(7, int32);
  copy_gpu_inplace(
      seven,
      out,
      out.shape(),
      seven.strides(),
      out.strides(),
      0,
      0,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();
  for (int i = 0; i < 4; ++i) {
    CHECK(out.data<float>()[i] == 7.0f);
  }
}

TEST_CASE("nonzero scalar fill leaves an empty output untouched") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array out = full({0}, 16777217, int32, s);
  out.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK_EQ(out.size(), 0);
  CHECK_EQ(out.nbytes(), 0);
}

TEST_CASE("full ones and full_like fill exact integers") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array f = full({5}, 16777217, int32, s);
  f.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(words_equal(
      f,
      {16777217u, 16777217u, 16777217u, 16777217u, 16777217u}));

  array o = ones({4}, uint32, s);
  o.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(words_equal(o, {1u, 1u, 1u, 1u}));

  array parent({1, 2, 3, 4, 5, 6}, int32);
  array v = slice(parent, {1}, {5}, {1}, s);
  v.eval();
  array like = full_like(v, -3, s);
  like.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(like.buffer().ptr() != parent.buffer().ptr());
  CHECK(words_equal(like, {0xFFFFFFFDu, 0xFFFFFFFDu, 0xFFFFFFFDu, 0xFFFFFFFDu}));
}

TEST_CASE("reshape shares lazily and copies with the source offset") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array x({100, 101, 102, 103, 104, 105, 106}, int32);
  array v = slice(x, {1}, {7}, {1}, s);
  v.eval();

  // Row-contiguous reshape is a lazy view of the parent buffer.
  array shared = reshape(v, {2, 3}, s);
  shared.eval();
  CHECK(shared.buffer().ptr() == x.buffer().ptr());
  const auto* sp = shared.data<int32_t>();
  CHECK(sp[0] == 101);
  CHECK(sp[5] == 106);

  // A col-contiguous view cannot reshape lazily; the general gather must
  // start at the view's byte offset and read through the view's strides,
  // so rows interleave exactly as upstream and the CPU backend do.
  array vt = transpose(reshape(v, {2, 3}, s), s);
  vt.eval();
  CHECK(vt.flags().contiguous);
  CHECK_FALSE(vt.flags().row_contiguous);
  array r = reshape(vt, {2, 3}, s);
  r.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(r.buffer().ptr() != x.buffer().ptr());
  CHECK(values_equal(r, {101, 104, 102, 105, 103, 106}));

  std::vector<uint16_t> half_values{999, 1, 2, 3, 4, 5, 6, 777};
  array half_parent(half_values.begin(), Shape{8}, uint16);
  array half_view = transpose(
      reshape(slice(half_parent, {1}, {7}, {1}, s), {2, 3}, s), s);
  array half_reshaped = reshape(half_view, {2, 3}, s);
  half_reshaped.eval();
  omarchy::get_command_encoder(s).synchronize();
  const uint16_t half_expected[6] = {1, 4, 2, 5, 3, 6};
  for (size_t i = 0; i < 6; ++i) {
    CHECK_EQ(half_reshaped.data<uint16_t>()[i], half_expected[i]);
  }

  std::vector<uint8_t> bool_values{1, 1, 0, 1, 0, 0, 1, 1};
  array bool_parent(bool_values.begin(), Shape{8}, bool_);
  array bool_view = transpose(
      reshape(slice(bool_parent, {1}, {7}, {1}, s), {2, 3}, s), s);
  array bool_reshaped = reshape(bool_view, {2, 3}, s);
  bool_reshaped.eval();
  omarchy::get_command_encoder(s).synchronize();
  const bool bool_expected[6] = {true, false, false, false, true, true};
  for (size_t i = 0; i < 6; ++i) {
    CHECK_EQ(bool_reshaped.data<bool>()[i], bool_expected[i]);
  }
}

namespace {

// Build an integer-family array from host values. Bool sources go
// through a byte vector, never std::vector<bool> (bit-packed proxy;
// measured 2026-10-03).
array int_values_array(const std::vector<int64_t>& values, Dtype dtype) {
  Shape shape{static_cast<int>(values.size())};
  switch (dtype) {
    case bool_: {
      std::vector<uint8_t> v;
      for (int64_t x : values) {
        v.push_back(x != 0 ? 1 : 0);
      }
      return array(v.begin(), shape, bool_);
    }
    case uint8: {
      std::vector<uint8_t> v(values.begin(), values.end());
      return array(v.begin(), shape, uint8);
    }
    case int8: {
      std::vector<int8_t> v(values.begin(), values.end());
      return array(v.begin(), shape, int8);
    }
    case uint16: {
      std::vector<uint16_t> v(values.begin(), values.end());
      return array(v.begin(), shape, uint16);
    }
    case int16: {
      std::vector<int16_t> v(values.begin(), values.end());
      return array(v.begin(), shape, int16);
    }
    case uint32: {
      std::vector<uint32_t> v(values.begin(), values.end());
      return array(v.begin(), shape, uint32);
    }
    case int32: {
      std::vector<int32_t> v(values.begin(), values.end());
      return array(v.begin(), shape, int32);
    }
    case uint64: {
      std::vector<uint64_t> v(values.begin(), values.end());
      return array(v.begin(), shape, uint64);
    }
    case int64: {
      std::vector<int64_t> v(values.begin(), values.end());
      return array(v.begin(), shape, int64);
    }
    default:
      throw std::runtime_error("unsupported test dtype");
  }
}

// The exact bytes a static_cast chain from source value to destination
// must produce: canonicalize the source value (sign/zero extend to 64
// bits), then truncate to the destination width; a bool destination
// stores 0/1 by nonzero.
uint64_t source_bits(int64_t v, Dtype src) {
  switch (src) {
    case bool_:
      return v != 0 ? 1u : 0u;
    case uint8:
      return static_cast<uint8_t>(v);
    case int8:
      return static_cast<uint64_t>(
          static_cast<int64_t>(static_cast<int8_t>(v)));
    case uint16:
      return static_cast<uint16_t>(v);
    case int16:
      return static_cast<uint64_t>(
          static_cast<int64_t>(static_cast<int16_t>(v)));
    case uint32:
      return static_cast<uint32_t>(v);
    case int32:
      return static_cast<uint64_t>(
          static_cast<int64_t>(static_cast<int32_t>(v)));
    case uint64:
      return static_cast<uint64_t>(v);
    case int64:
      return static_cast<uint64_t>(v);
    default:
      return 0;
  }
}

std::vector<uint8_t> expected_cast_bytes(
    const std::vector<int64_t>& values,
    Dtype src,
    Dtype dst) {
  std::vector<uint8_t> out;
  for (int64_t v : values) {
    uint64_t canonical = source_bits(v, src);
    if (dst == bool_) {
      out.push_back(canonical != 0 ? 1 : 0);
      continue;
    }
    size_t n = static_cast<size_t>(size_of(dst));
    uint64_t bits = n == 8
        ? canonical
        : (canonical & ((1ull << (8 * n)) - 1));
    for (size_t i = 0; i < n; ++i) {
      out.push_back(static_cast<uint8_t>(bits >> (8 * i)));
    }
  }
  return out;
}

array small_numeric_array(
    const std::vector<float>& values,
    Dtype dtype,
    bool nonzero_imaginary = false) {
  Shape shape{static_cast<int>(values.size())};
  if (dtype == complex64) {
    std::vector<complex64_t> complex_values;
    complex_values.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      complex_values.emplace_back(
          values[i], nonzero_imaginary ? static_cast<float>(i + 1) : 0.0f);
    }
    return array(complex_values.begin(), shape, complex64);
  }
  return array(values.begin(), shape, dtype);
}

} // namespace

TEST_CASE("dtype converting copies cover the integer family and bool") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // Nine elements: a partial tail word for the packed-byte legs.
  const std::vector<int64_t> values = {
      0, 1, 3, 200, 255, 127, 128, -1, -128};
  const std::vector<Dtype> dtypes = {
      bool_, uint8, int8, uint16, int16, uint32, int32, uint64, int64};
  for (Dtype src : dtypes) {
    array in = int_values_array(values, src);
    in.eval();
    for (Dtype dst : dtypes) {
      std::vector<uint8_t> expected = expected_cast_bytes(values, src, dst);
      std::optional<array> out;
      bool caught = false;
      std::string message;
      try {
        out = astype(in, dst, s);
        out->eval();
        omarchy::get_command_encoder(s).synchronize();
      } catch (const std::runtime_error& e) {
        caught = true;
        message = e.what();
      }
      if (caught) {
        // Only a device without shaderInt64 may refuse a leg, and only
        // a 64-bit leg; the refusal must carry the exact name.
        CHECK(message.find("[omarchy]") != std::string::npos);
        CHECK(message.find("dtype converting copy") != std::string::npos);
        bool sixty_four_leg = src == int64 || src == uint64 || dst == int64 ||
            dst == uint64;
        CHECK(sixty_four_leg);
        continue;
      }
      CHECK(std::memcmp(
                out->data<uint8_t>(), expected.data(), expected.size()) == 0);
    }
  }
}

TEST_CASE("dtype converting copies cover every numeric dtype pair") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  const std::vector<Dtype> dtypes = {
      bool_, uint8, int8, uint16, int16, uint32, int32,
      uint64, int64, float16, float32, bfloat16, complex64};
  const std::vector<float> values = {0.0f, 1.0f, 2.0f, 127.0f};
  for (Dtype src : dtypes) {
    std::vector<float> expected_values = src == bool_
        ? std::vector<float>{0.0f, 1.0f, 1.0f, 1.0f}
        : values;
    array in = small_numeric_array(values, src, src == complex64);
    in.eval();
    for (Dtype dst : dtypes) {
      if (src == dst) {
        continue;
      }
      array out = astype(in, dst, s);
      out.eval();
      omarchy::get_command_encoder(s).synchronize();
      array expected = small_numeric_array(expected_values, dst);
      CHECK(std::memcmp(
                out.data<uint8_t>(),
                expected.data<uint8_t>(),
                expected.nbytes()) == 0);
    }
  }
}

TEST_CASE("numeric casts preserve signed width and floating conversion") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  auto check_float32 = [&](array in, const std::vector<float>& expected) {
    array out = astype(in, float32, s);
    out.eval();
    omarchy::get_command_encoder(s).synchronize();
    REQUIRE(out.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      CHECK(out.data<float>()[i] == expected[i]);
    }
  };

  check_float32(
      array({int8_t(-128), int8_t(127)}, {2}, int8), {-128.0f, 127.0f});
  check_float32(
      array({uint8_t(0), uint8_t(255)}, {2}, uint8), {0.0f, 255.0f});
  check_float32(
      array({int16_t(-32768), int16_t(32767)}, {2}, int16),
      {-32768.0f, 32767.0f});
  check_float32(
      array({uint16_t(0), uint16_t(65535)}, {2}, uint16),
      {0.0f, 65535.0f});
  check_float32(
      array(
          {std::numeric_limits<int32_t>::min(),
           std::numeric_limits<int32_t>::max()},
          {2},
          int32),
      {static_cast<float>(std::numeric_limits<int32_t>::min()),
       static_cast<float>(std::numeric_limits<int32_t>::max())});
  check_float32(
      array(
          {uint32_t(0), std::numeric_limits<uint32_t>::max()}, {2}, uint32),
      {0.0f, static_cast<float>(std::numeric_limits<uint32_t>::max())});
  check_float32(
      array(
          {std::numeric_limits<int64_t>::min(),
           std::numeric_limits<int64_t>::max()},
          {2},
          int64),
      {static_cast<float>(std::numeric_limits<int64_t>::min()),
       static_cast<float>(std::numeric_limits<int64_t>::max())});
  check_float32(
      array(
          {uint64_t(0), std::numeric_limits<uint64_t>::max()}, {2}, uint64),
      {0.0f, static_cast<float>(std::numeric_limits<uint64_t>::max())});

  array fractional = array({-127.75f, -1.9f, 0.0f, 126.9f}, float32);
  array signed_out = astype(fractional, int8, s);
  signed_out.eval();
  omarchy::get_command_encoder(s).synchronize();
  const int8_t signed_expected[] = {-127, -1, 0, 126};
  CHECK(std::memcmp(
            signed_out.data<int8_t>(), signed_expected, sizeof(signed_expected)) ==
      0);

  array half_out = astype(
      array({int64_t(2049), int64_t(-2049)}, {2}, int64), float16, s);
  array brain_out = astype(
      array({int64_t(257), int64_t(-257)}, {2}, int64), bfloat16, s);
  half_out.eval();
  brain_out.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(static_cast<float>(half_out.data<float16_t>()[0]) == 2048.0f);
  CHECK(static_cast<float>(half_out.data<float16_t>()[1]) == -2048.0f);
  CHECK(static_cast<float>(brain_out.data<bfloat16_t>()[0]) == 256.0f);
  CHECK(static_cast<float>(brain_out.data<bfloat16_t>()[1]) == -256.0f);
}

TEST_CASE("scalar and strided numeric copies use GPU casts") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  array scalar_out = zeros({5}, float32, s);
  scalar_out.eval();
  array scalar(int64_t(-7), int64);
  copy_gpu_inplace(
      scalar,
      scalar_out,
      scalar_out.shape(),
      scalar_out.strides(),
      scalar_out.strides(),
      0,
      0,
      CopyType::Scalar,
      s);
  omarchy::get_command_encoder(s).synchronize();
  for (int i = 0; i < 5; ++i) {
    CHECK(scalar_out.data<float>()[i] == -7.0f);
  }

  array base = reshape(
      array({int64_t(1), int64_t(2), int64_t(3), int64_t(4),
             int64_t(5), int64_t(6)},
            {6},
            int64),
      {2, 3},
      s);
  array src = transpose(base, {1, 0}, s);
  src.eval();
  array parent = full({8}, -9.0f, float32, s);
  array dst = reshape(slice(parent, {1}, {7}, {1}, s), {3, 2}, s);
  dst.eval();
  copy_gpu_inplace(
      src,
      dst,
      src.shape(),
      src.strides(),
      dst.strides(),
      0,
      0,
      CopyType::GeneralGeneral,
      s);
  omarchy::get_command_encoder(s).synchronize();
  const float expected[] = {-9.0f, 1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f, -9.0f};
  CHECK(std::memcmp(parent.data<float>(), expected, sizeof(expected)) == 0);
}

TEST_CASE("byte dtype casts write packed edge words exactly") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // A uint8 view at byte offset 1 inside its parent: the cast must not
  // clobber the untouched lead or tail bytes of the edge words.
  std::vector<int64_t> vals = {100, 200, 0, 1, 255, 3, 7};
  array parent = zeros({9}, uint8, s);
  parent.eval();
  array view = slice(parent, {1}, {8}, {1}, s);
  view.eval();
  array src = int_values_array(vals, int32);
  src.eval();
  copy_gpu_inplace(
      src,
      view,
      src.shape(),
      src.strides(),
      view.strides(),
      0,
      0,
      CopyType::Vector,
      s);
  omarchy::get_command_encoder(s).synchronize();
  const auto* pp = parent.data<uint8_t>();
  CHECK(pp[0] == 0);
  for (size_t i = 0; i < vals.size(); ++i) {
    CHECK(pp[i + 1] == static_cast<uint8_t>(vals[i]));
  }
  CHECK(pp[8] == 0);

  // The same shape with a bool destination keeps the 0/1 canonical.
  array bparent = zeros({5}, bool_, s);
  bparent.eval();
  array bview = slice(bparent, {1}, {4}, {1}, s);
  bview.eval();
  array bsrc = int_values_array({0, 5, -2}, int32);
  bsrc.eval();
  copy_gpu_inplace(
      bsrc,
      bview,
      bsrc.shape(),
      bsrc.strides(),
      bview.strides(),
      0,
      0,
      CopyType::Vector,
      s);
  omarchy::get_command_encoder(s).synchronize();
  const auto* bp = bparent.data<bool>();
  CHECK(bp[0] == false);
  CHECK(bp[1] == false);
  CHECK(bp[2] == true);
  CHECK(bp[3] == true);
  CHECK(bp[4] == false);
}

TEST_CASE("nonzero scalar fills cover bool and the 8-bit integers") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array tb = full({2}, true, bool_, s);
  tb.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(tb.nbytes() == 2);
  const auto* bp = tb.data<bool>();
  CHECK(bp[0] == true);
  CHECK(bp[1] == true);

  // Five int8 bytes of 0xFD straddle a word boundary at offset 0.
  array fi = full({5}, -3, int8, s);
  fi.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* ip = fi.data<int8_t>();
  for (int i = 0; i < 5; ++i) {
    CHECK(ip[i] == -3);
  }

  array fu = full({7}, 200, uint8, s);
  fu.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* up = fu.data<uint8_t>();
  for (int i = 0; i < 7; ++i) {
    CHECK(up[i] == 200);
  }

  // A bool fill into an odd-offset view leaves the parent's edge
  // bytes untouched.
  array parent = zeros({6}, bool_, s);
  parent.eval();
  array v = slice(parent, {1}, {5}, {1}, s);
  v.eval();
  array t(true, bool_);
  copy_gpu_inplace(
      t, v, v.shape(), v.strides(), v.strides(), 0, 0, CopyType::Scalar, s);
  omarchy::get_command_encoder(s).synchronize();
  const auto* pp = parent.data<bool>();
  CHECK(pp[0] == false);
  CHECK(pp[1] == true);
  CHECK(pp[2] == true);
  CHECK(pp[3] == true);
  CHECK(pp[4] == true);
  CHECK(pp[5] == false);
}

TEST_CASE("arange covers uint32") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array a = arange(0.0, 10.0, 2.0, uint32, s);
  a.eval();
  omarchy::get_command_encoder(s).synchronize();
  CHECK(a.dtype() == uint32);
  const auto* p = a.data<uint32_t>();
  const uint32_t expected[5] = {0, 2, 4, 6, 8};
  REQUIRE(a.size() == 5);
  for (int i = 0; i < 5; ++i) {
    CHECK(p[i] == expected[i]);
  }

  array b = arange(4.0, 0.0, -1.0, uint32, s);
  b.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* q = b.data<uint32_t>();
  const uint32_t down[4] = {4, 3, 2, 1};
  REQUIRE(b.size() == 4);
  for (int i = 0; i < 4; ++i) {
    CHECK(q[i] == down[i]);
  }
}

TEST_CASE("negative strides flip through the strided copy engine") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array x({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f}, float32);
  x.eval();
  array r = flip(x, 0, s);
  array rf = full(r.shape(), r, s);
  rf.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* rp = rf.data<float>();
  for (int i = 0; i < 8; ++i) {
    CHECK(rp[i] == static_cast<float>(7 - i));
  }

  // Two-dimensional flip on a non-zero axis.
  array m({0.f, 1.f, 2.f, 3.f, 4.f, 5.f}, float32);
  m = reshape(m, {2, 3}, s);
  m.eval();
  array mf = full(m.shape(), flip(m, 1, s), s);
  mf.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* mp = mf.data<float>();
  const float mexpected[6] = {2.f, 1.f, 0.f, 5.f, 4.f, 3.f};
  for (int i = 0; i < 6; ++i) {
    CHECK(mp[i] == mexpected[i]);
  }

  // A reversed destination view: the negative stride sits on the
  // output side of a GeneralGeneral copy.
  array parent({9.f, 9.f, 9.f, 9.f, 9.f, 9.f, 9.f, 9.f}, float32);
  parent.eval();
  array dst = slice(parent, {4}, {1}, {-1}, s);
  dst.eval();
  array src({1.f, 2.f, 3.f}, float32);
  src.eval();
  copy_gpu_inplace(
      src,
      dst,
      src.shape(),
      src.strides(),
      dst.strides(),
      0,
      0,
      CopyType::GeneralGeneral,
      s);
  omarchy::get_command_encoder(s).synchronize();
  const auto* gp = parent.data<float>();
  CHECK(gp[0] == 9.f);
  CHECK(gp[1] == 9.f);
  CHECK(gp[2] == 3.f);
  CHECK(gp[3] == 2.f);
  CHECK(gp[4] == 1.f);
  CHECK(gp[5] == 9.f);
  CHECK(gp[6] == 9.f);
  CHECK(gp[7] == 9.f);
}

TEST_CASE("strided copy covers bool") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  array b({1, 0, 1, 1, 0, 1}, bool_);
  b = reshape(b, {2, 3}, s);
  b.eval();
  array t = transpose(b, {1, 0}, s);
  array tm = full(t.shape(), t, s);
  tm.eval();
  omarchy::get_command_encoder(s).synchronize();
  REQUIRE(tm.dtype() == bool_);
  REQUIRE(tm.nbytes() == 6);
  const auto* tp = tm.data<bool>();
  const bool texpected[6] = {true, true, false, false, true, true};
  for (int i = 0; i < 6; ++i) {
    CHECK(tp[i] == texpected[i]);
  }
}

TEST_CASE("strided copies cover the narrow and 64-bit integers") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // Transpose rides GeneralGeneral for byte, halfword, and 8-byte
  // items. Values sit at the dtype edges and, for the wider dtypes, in
  // upper byte lanes, so a lane-dropping transport fails the compare.
  array m8 = reshape(
      int_values_array({-128, 127, -1, 0, 3, -3}, int8), {2, 3}, s);
  m8.eval();
  array t8 = transpose(m8, {1, 0}, s);
  array tm8 = full(t8.shape(), t8, s);
  tm8.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* p8 = tm8.data<int8_t>();
  const int8_t e8[6] = {-128, 0, 127, 3, -1, -3};
  for (int i = 0; i < 6; ++i) {
    CHECK(p8[i] == e8[i]);
  }

  array m16 = reshape(
      int_values_array({256, -32768, 32767, -1, 1234, -256}, int16),
      {2, 3},
      s);
  m16.eval();
  array t16 = transpose(m16, {1, 0}, s);
  array tm16 = full(t16.shape(), t16, s);
  tm16.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* p16 = tm16.data<int16_t>();
  const int16_t e16[6] = {256, -1, -32768, 1234, 32767, -256};
  for (int i = 0; i < 6; ++i) {
    CHECK(p16[i] == e16[i]);
  }

  array m64 = reshape(
      int_values_array(
          {-4294967296LL,
           1,
           4294967297LL,
           -1,
           1099511627776LL,
           -1099511627777LL},
          int64),
      {2, 3},
      s);
  m64.eval();
  array t64 = transpose(m64, {1, 0}, s);
  array tm64 = full(t64.shape(), t64, s);
  tm64.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* p64 = tm64.data<int64_t>();
  const int64_t e64[6] = {
      -4294967296LL,
      -1,
      1,
      1099511627776LL,
      4294967297LL,
      -1099511627777LL};
  for (int i = 0; i < 6; ++i) {
    CHECK(p64[i] == e64[i]);
  }

  // Negative strides: a flip of each dtype exercises the signed input
  // index across all three item widths.
  array x8 = int_values_array({-128, 127, -1, 5}, int8);
  x8.eval();
  array r8 = flip(x8, 0, s);
  array rf8 = full(r8.shape(), r8, s);
  rf8.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* q8 = rf8.data<int8_t>();
  const int8_t f8[4] = {5, -1, 127, -128};
  for (int i = 0; i < 4; ++i) {
    CHECK(q8[i] == f8[i]);
  }

  array x16 = int_values_array({256, -32768, 32767, -2}, int16);
  x16.eval();
  array r16 = flip(x16, 0, s);
  array rf16 = full(r16.shape(), r16, s);
  rf16.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* q16 = rf16.data<int16_t>();
  const int16_t f16[4] = {-2, 32767, -32768, 256};
  for (int i = 0; i < 4; ++i) {
    CHECK(q16[i] == f16[i]);
  }

  array x64 = int_values_array(
      {-4294967296LL, 1, 4294967297LL, -1}, int64);
  x64.eval();
  array r64 = flip(x64, 0, s);
  array rf64 = full(r64.shape(), r64, s);
  rf64.eval();
  omarchy::get_command_encoder(s).synchronize();
  const auto* q64 = rf64.data<int64_t>();
  const int64_t f64[4] = {
      -1, 4294967297LL, 1, -4294967296LL};
  for (int i = 0; i < 4; ++i) {
    CHECK(q64[i] == f64[i]);
  }

  // A reversed destination view: the negative stride sits on the
  // output side of a GeneralGeneral copy of 8-byte items.
  array parent = int_values_array({0, 0, 0, 0, 0, 0, 0, 0}, int64);
  parent.eval();
  array dst = slice(parent, {4}, {1}, {-1}, s);
  dst.eval();
  array src64 = int_values_array({11, 22, 33}, int64);
  src64.eval();
  copy_gpu_inplace(
      src64,
      dst,
      src64.shape(),
      src64.strides(),
      dst.strides(),
      0,
      0,
      CopyType::GeneralGeneral,
      s);
  omarchy::get_command_encoder(s).synchronize();
  const auto* gp = parent.data<int64_t>();
  CHECK(gp[0] == 0);
  CHECK(gp[1] == 0);
  CHECK(gp[2] == 33);
  CHECK(gp[3] == 22);
  CHECK(gp[4] == 11);
  CHECK(gp[5] == 0);
  CHECK(gp[6] == 0);
  CHECK(gp[7] == 0);
}


TEST_CASE("rank-six byte copies use external metadata and nonzero offsets") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  const Shape base_shape{2, 1, 2, 1, 2, 1};
  const Shape output_shape{2, 2, 2, 2, 2, 2};

  std::vector<uint8_t> source_values{99, 1, 0, 1, 1, 0, 0, 1, 0, 77};
  array source_parent(source_values.begin(), Shape{10}, bool_);
  array source = reshape(slice(source_parent, {1}, {9}, {1}, s), base_shape, s);
  array expanded = broadcast_to(source, output_shape, s);
  expanded.eval();
  std::vector<uint8_t> destination_values(66, 1);
  array destination_parent(destination_values.begin(), Shape{66}, bool_);
  array destination = reshape(
      slice(destination_parent, {1}, {65}, {1}, s), output_shape, s);
  destination.eval();
  copy_gpu_inplace(
      expanded,
      destination,
      output_shape,
      expanded.strides(),
      destination.strides(),
      0,
      0,
      CopyType::GeneralGeneral,
      s);
  omarchy::get_command_encoder(s).synchronize();

  const auto* result = destination_parent.data<bool>();
  CHECK(result[0]);
  CHECK(result[65]);
  for (size_t flat = 0; flat < 64; ++flat) {
    size_t source_index = ((flat >> 5) & 1u) * 4u +
        ((flat >> 3) & 1u) * 2u + ((flat >> 1) & 1u);
    CHECK_EQ(result[flat + 1], source_values[source_index + 1] != 0);
  }
}

TEST_CASE("rank-six strided casts preserve narrow values and offsets") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  const Shape base_shape{2, 1, 2, 1, 2, 1};
  const Shape output_shape{2, 2, 2, 2, 2, 2};

  std::vector<int8_t> source_values{
      42, -128, 127, -7, 0, 3, -4, 99, -1, 24};
  array source_parent(source_values.begin(), Shape{10}, int8);
  array source = reshape(slice(source_parent, {1}, {9}, {1}, s), base_shape, s);
  array expanded = broadcast_to(source, output_shape, s);
  expanded.eval();
  std::vector<int16_t> destination_values(66, -1234);
  array destination_parent(destination_values.begin(), Shape{66}, int16);
  array destination = reshape(
      slice(destination_parent, {1}, {65}, {1}, s), output_shape, s);
  destination.eval();
  copy_gpu_inplace(
      expanded,
      destination,
      output_shape,
      expanded.strides(),
      destination.strides(),
      0,
      0,
      CopyType::GeneralGeneral,
      s);
  omarchy::get_command_encoder(s).synchronize();

  const auto* result = destination_parent.data<int16_t>();
  CHECK_EQ(result[0], -1234);
  CHECK_EQ(result[65], -1234);
  for (size_t flat = 0; flat < 64; ++flat) {
    size_t source_index = ((flat >> 5) & 1u) * 4u +
        ((flat >> 3) & 1u) * 2u + ((flat >> 1) & 1u);
    CHECK_EQ(
        result[flat + 1],
        static_cast<int16_t>(source_values[source_index + 1]));
  }
}

// Bindings cover the array, not its power-of-two allocation: a
// 3/4-of-the-limit array (1.5 GiB in a 2 GiB bin on Honeykrisp) binds
// under maxStorageBufferRange and stays exact at its last items. An array
// one bin past the limit is refused by name instead of reaching the
// driver, and the stream keeps working after the refusal.
TEST_CASE("storage-buffer bindings stay within maxStorageBufferRange") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  const size_t limit = std::get<size_t>(
      gpu::device_info(0).at("max_storage_buffer_range"));
  // ponytail: sized for Honeykrisp's INT32_MAX; a larger limit would need
  // 12+ GiB of test arrays.
  if (limit > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    skip("sized for a 2 GiB storage-buffer limit.");
    return;
  }
  Stream s = gpu_stream();

  {
    const int n = static_cast<int>(limit / sizeof(int32_t) / 4 * 3);
    array x = arange(0.0, static_cast<double>(n), 1.0, int32, s);
    array tail = add(slice(x, {n - 4}, {n}, s), array(1, int32), s);
    array peak = max(x, s);
    eval(tail, peak);
    omarchy::get_command_encoder(s).synchronize();
    CHECK(values_equal(tail, {n - 3, n - 2, n - 1, n}));
    CHECK(peak.item<int32_t>() == n - 1);
  }

  const int over = static_cast<int>(limit / sizeof(int32_t) + 1);
  std::string message;
  try {
    eval(sum(zeros({over}, int32, s), s));
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message.find("maxStorageBufferRange") != std::string::npos);
  CHECK(sum(array({1, 2, 3}, int32), s).item<int32_t>() == 6);
}


TEST_CASE("bool source cast writes every element past the dispatch clamp") {
  // cast.comp SOURCE_BOOL reads one 4-byte condition word per thread with
  // no grid-stride loop: dispatch_count = (count + 3) / 4 words clamps at
  // 65535 x 256, so counts above 67,107,840 bools leave the tail uncast.
  // 2^26 = 67,108,864 exceeds it by 1024 elements; first bad element =
  // 65535 * 256 * 4 = 67,107,840.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  const int64_t count = 1LL << 26;
  const int64_t first_bad = 65535LL * 256 * 4;
  // The compared array and the cast output are float32 arrays of `count`
  // elements, so each binding is count * 4 bytes. A device whose
  // maxStorageBufferRange cannot host one binding cannot run this case.
  const size_t limit = std::get<size_t>(
      gpu::device_info(0).at("max_storage_buffer_range"));
  if (limit < static_cast<size_t>(count) * sizeof(float)) {
    skip("device maxStorageBufferRange cannot host this test's arrays.");
    return;
  }

  array x = arange(0.0, static_cast<double>(count), 1.0, float32, s);
  array cond = greater(x, array(static_cast<double>(count) / 2.0, float32), s);
  array casted = astype(cond, float32, s);
  eval(casted);
  omarchy::get_command_encoder(s).synchronize();
  const float* got = casted.data<float>();

  const std::vector<int64_t> samples = {
      0,
      1,
      first_bad - 1,
      first_bad,
      first_bad + 1,
      count - 1};
  for (int64_t i : samples) {
    float expected = (i > count / 2) ? 1.0f : 0.0f;
    INFO("bool cast mismatch at ", i, ": got ", got[i],
         " expected ", expected);
    CHECK_EQ(got[i], expected);
  }
}

// concatenate copies each input into a strided window of the output whose
// data_size is the input's element count, while its strides reach to the
// end of the output row block. The binding must cover the strided reach:
// a device with robust buffer access drops every write past the bound
// range (discrete GPUs lost heads 4-7 of an 8-head KV-cache grow).
TEST_CASE("a strided output window binds every byte its strides reach") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  array out = zeros({2, 6}, int32, s);
  out.eval();
  auto flags = out.flags();
  flags.row_contiguous = false;
  flags.col_contiguous = false;
  flags.contiguous = false;
  array window(Shape{2, 3}, int32, nullptr, {});
  window.copy_shared_buffer(out, out.strides(), flags, window.size(), 0);
  // The last element the window reaches is row 1, column 2: item 8.
  CHECK(omarchy::binding(window).range >= 9 * sizeof(int32_t));
}

TEST_CASE("concatenate along an inner axis writes every element") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  array a = reshape(arange(0, 8 * 32 * 16, int32, s), {8, 32, 16}, s);
  array b = zeros({8, 32, 16}, int32, s);
  array c = concatenate({a, b}, 1, s);
  c.eval();
  omarchy::get_command_encoder(s).synchronize();
  std::vector<int32_t> expected(8 * 64 * 16, 0);
  for (int h = 0; h < 8; ++h) {
    for (int r = 0; r < 32; ++r) {
      for (int d = 0; d < 16; ++d) {
        expected[(h * 64 + r) * 16 + d] = (h * 32 + r) * 16 + d;
      }
    }
  }
  CHECK(values_equal(c, expected));
}

TEST_CASE("CopyGeneralU128 and SliceUpdatePairU128 are bit-identical to scalar paths") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  struct ScopedCopyU128Env {
    std::optional<std::string> prev;
    explicit ScopedCopyU128Env(const char* val) {
      if (const char* old = std::getenv("MLX_OMARCHY_COPY_U128")) {
        prev = old;
      }
      setenv("MLX_OMARCHY_COPY_U128", val, 1);
    }
    ~ScopedCopyU128Env() {
      if (prev) {
        setenv("MLX_OMARCHY_COPY_U128", prev->c_str(), 1);
      } else {
        unsetenv("MLX_OMARCHY_COPY_U128");
      }
    }
  };

  auto raw_bytes = [&](const array& a) {
    omarchy::get_command_encoder(s).synchronize();
    const auto* p = static_cast<const uint8_t*>(a.data<void>());
    return std::vector<uint8_t>(p, p + a.nbytes());
  };

  auto check_case = [&](const char* label, auto make_output) {
    std::vector<uint8_t> ref_bytes;
    std::vector<uint8_t> got_bytes;
    {
      ScopedCopyU128Env off("0");
      array out = make_output();
      out.eval();
      ref_bytes = raw_bytes(out);
    }
    {
      ScopedCopyU128Env on("1");
      array out = make_output();
      out.eval();
      got_bytes = raw_bytes(out);
    }
    INFO(label);
    REQUIRE(got_bytes.size() == ref_bytes.size());
    CHECK(got_bytes == ref_bytes);
  };

  // 4D SDPA output transpose + reshape across bf16, f16, f32, u8, u16, u32, u64.
  for (Dtype dt : {bfloat16, float16, float32, uint8, uint16, uint32, uint64}) {
    const int n = 1 * 4 * 16 * 32;
    array src = reshape(astype(arange(0, n, int32, s), dt, s), {1, 4, 16, 32}, s);
    src.eval();
    check_case("4D SDPA transpose", [&]() {
      return reshape(transpose(src, {0, 2, 1, 3}, s), {1, 16, 128}, s);
    });
  }

  // Negative outer stride (flip outer dim) with 16B-aligned contiguous inner dim.
  {
    array src = reshape(astype(arange(0, 8 * 16, int32, s), bfloat16, s), {8, 16}, s);
    src.eval();
    check_case("negative outer stride bf16", [&]() {
      array f = flip(src, 0, s);
      return full(f.shape(), f, s);
    });
  }

  // Non-zero 16B-aligned input offset + transpose.
  {
    array base = reshape(astype(arange(0, 4 * 16 * 32, int32, s), bfloat16, s), {4, 16, 32}, s);
    base.eval();
    check_case("aligned offset transpose bf16", [&]() {
      array sub = slice(base, {1, 2, 0}, {3, 10, 32}, s);
      return reshape(transpose(sub, {1, 0, 2}, s), {8, 64}, s);
    });
  }

  // Rank > 4 (axis_metadata path).
  {
    array src = reshape(
        astype(arange(0, 2 * 3 * 2 * 4 * 16, int32, s), bfloat16, s),
        {2, 3, 2, 4, 16},
        s);
    src.eval();
    check_case("rank-5 transpose bf16", [&]() {
      return reshape(transpose(src, {2, 0, 3, 1, 4}, s), {2, 2, 4, 48}, s);
    });
  }

  // Unaligned inner dim (fallback to scalar path).
  {
    array src = reshape(astype(arange(0, 4 * 8 * 12, int32, s), bfloat16, s), {4, 8, 12}, s);
    src.eval();
    check_case("unaligned inner dim fallback bf16", [&]() {
      return reshape(transpose(src, {1, 0, 2}, s), {8, 48}, s);
    });
  }

  // Paired KV SliceUpdate (bf16 and f16, contiguous and transposed updates).
  for (Dtype dt : {bfloat16, float16}) {
    array k_base = zeros({1, 4, 32, 32}, dt, s);
    array v_base = zeros({1, 4, 32, 32}, dt, s);
    array k_upd = reshape(astype(arange(1, 1 + 4 * 12 * 32, int32, s), dt, s), {1, 4, 12, 32}, s);
    array v_upd = transpose(
        reshape(astype(arange(100, 100 + 12 * 4 * 32, int32, s), dt, s), {1, 12, 4, 32}, s),
        {0, 2, 1, 3},
        s);
    eval({k_base, v_base, k_upd, v_upd});
    auto run_pair = [&](const char* val) {
      ScopedCopyU128Env env(val);
      array ko = slice_update(
          k_base, k_upd, Shape{0, 0, 8, 0}, Shape{1, 4, 20, 32}, s);
      array vo = slice_update(
          v_base, v_upd, Shape{0, 0, 8, 0}, Shape{1, 4, 20, 32}, s);
      eval({ko, vo});
      return std::pair<std::vector<uint8_t>, std::vector<uint8_t>>{
          raw_bytes(ko), raw_bytes(vo)};
    };
    auto ref = run_pair("0");
    auto got = run_pair("1");
    CHECK(got.first == ref.first);
    CHECK(got.second == ref.second);
  }
}

TEST_CASE("replay output-offset patch honors the eager destination span") {
  // copy.cpp's strided arm refuses a destination window whose index span
  // leaves i32 before selecting units; the dispatch-replay patch must apply
  // the same bound to a re-derived offset instead of only rejecting
  // negatives. A fabricated patch carries the window span directly, so the
  // check is exercised without allocating 2^31 elements (w7H).
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();
  array idx = array({0, 1, 2}, int32);
  idx.eval();

  auto replay_with = [&](int64_t base, int64_t span_lo, int64_t span_hi) {
    omarchy::CommandEncoder::Capture cap;
    omarchy::CommandEncoder::ReplayPatch patch;
    patch.node_idx = 0;
    patch.base_items = static_cast<uint64_t>(base);
    patch.divisor = 1;
    patch.span_lo = span_lo;
    patch.span_hi = span_hi;
    patch.dims.push_back(
        {0, 0, 1, static_cast<int64_t>(idx.size()), 1});
    cap.patches.push_back(patch);
    return omarchy::get_command_encoder(s).replay(cap, {idx});
  };

  // items + span_hi past INT32_MAX: the window's top edge leaves the i32
  // index span — eager would reject, replay must abort.
  CHECK_FALSE(replay_with(
      1, 0, std::numeric_limits<int32_t>::max()));
  // items + span_lo below zero: the window's bottom edge underflows.
  CHECK_FALSE(replay_with(0, -1, 0));
  // A negative re-derived offset stays refused with a zero span.
  CHECK_FALSE(replay_with(-1, 0, 0));
}

TEST_CASE("replay write leaves keep their captured buffer") {
  // plan_write_sinks restricts leaf rebinds to read bindings: a write
  // binding covering a caller input's window is a dead store into
  // donated storage, and rebinding it would scribble on a live array
  // the graph never returns. Write leaves on inputs the output list
  // does not hand back keep their captured buffer — maybe_capture pins
  // it in Capture::held — and reads of that window after the first
  // write follow the sink so the recipe's dataflow stays consistent.
  using CmdEnc = omarchy::CommandEncoder;
  const VkBuffer in_buf =
      reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(0x1000));
  const omarchy::TrackedRange win{in_buf, 0, 16};
  auto leaf = [&](uint32_t node, uint32_t slot, uint32_t input) {
    return CmdEnc::ReplayLeaf{node, slot, input, in_buf, win};
  };
  // PendingNode is private to the encoder; fabricate through the
  // capture's own node list and write the hazard sets directly.
  auto add_node = [&](CmdEnc::Capture& cap, bool reads, bool writes) {
    cap.nodes.emplace_back();
    auto& n = cap.nodes.back();
    if (writes) {
      n.nw = 1;
      n.wr[0] = win;
    }
    if (reads) {
      n.nr = 1;
      n.rd[0] = win;
    }
  };

  {
    // Read at node 0 sees the caller's bytes, write at node 1 sinks,
    // and the read at node 2 follows the write onto the pinned buffer.
    CmdEnc::Capture cap;
    add_node(cap, true, false);
    add_node(cap, false, true);
    add_node(cap, true, false);
    cap.leaves = {
        leaf(0, CmdEnc::kReplaySrcSlot, 0),
        leaf(1, CmdEnc::kReplayDstSlot, 0),
        leaf(2, CmdEnc::kReplaySrcSlot, 0)};
    std::unordered_set<uint32_t> pins;
    CHECK(cap.plan_write_sinks({}, pins));
    CHECK_FALSE(cap.leaves[0].sink);
    CHECK(cap.leaves[1].sink);
    CHECK(cap.leaves[2].sink);
    CHECK(pins == std::unordered_set<uint32_t>{0});
  }
  {
    // A dispatch binding in the node's write set is a write leaf too.
    CmdEnc::Capture cap;
    add_node(cap, false, true);
    cap.leaves = {leaf(0, 0, 0)};
    std::unordered_set<uint32_t> pins;
    CHECK(cap.plan_write_sinks({}, pins));
    CHECK(cap.leaves[0].sink);
    CHECK(pins == std::unordered_set<uint32_t>{0});
  }
  {
    // One binding read and written by its own node cannot split a read
    // rebind from a write sink — the recipe must stay eager.
    CmdEnc::Capture cap;
    add_node(cap, true, true);
    cap.leaves = {leaf(0, 0, 0)};
    std::unordered_set<uint32_t> pins;
    CHECK_FALSE(cap.plan_write_sinks({}, pins));
  }
  {
    // An input the graph returns as an output takes the in-place
    // donation contract — its write leaf rebinds normally.
    CmdEnc::Capture cap;
    add_node(cap, false, true);
    cap.leaves = {leaf(0, CmdEnc::kReplayDstSlot, 0)};
    std::unordered_set<uint32_t> pins;
    CHECK(cap.plan_write_sinks({0}, pins));
    CHECK_FALSE(cap.leaves[0].sink);
    CHECK(pins.empty());
  }
  {
    // Reads on a different input are untouched by another input's sink.
    CmdEnc::Capture cap;
    add_node(cap, false, true);
    add_node(cap, true, false);
    cap.leaves = {
        leaf(0, CmdEnc::kReplayDstSlot, 0),
        leaf(1, CmdEnc::kReplaySrcSlot, 1)};
    std::unordered_set<uint32_t> pins;
    CHECK(cap.plan_write_sinks({}, pins));
    CHECK(cap.leaves[0].sink);
    CHECK_FALSE(cap.leaves[1].sink);
  }
}

TEST_CASE(
    "the vkCmdCopyBuffer route declines copies Vulkan cannot express") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = gpu_stream();

  // 2-byte elements, so an odd element offset or count is a byte offset or
  // size of 2 mod 4, which vkCmdCopyBuffer's offsets and size may not be
  // (VUID-vkCmdCopyBuffer-srcOffset-01570 / dstOffset-01571 / size-01572).
  std::vector<uint16_t> bits{
      0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800};
  array raw(bits.begin(), Shape{8}, uint16);
  array src = view(raw, float16, s);

  auto copies = [] { return omarchy::trace::counters().vk_buffer_copies.load(); };

  struct Case {
    const char* name;
    int64_t start;
    int64_t stop;
    uint64_t expect_copies;
  };
  // The first case is the aligned control: byte offset 4, size 8 bytes.
  for (const Case& c : {
           Case{"aligned offset and size", 2, 6, 1},
           Case{"odd element offset", 1, 5, 0},
           Case{"odd element count", 0, 3, 0}}) {
    auto len = static_cast<size_t>(c.stop - c.start);
    std::vector<uint16_t> dst_bits(len, 0x7c00u);
    array dst_raw(dst_bits.begin(), Shape{static_cast<int>(len)}, uint16);
    array dst = view(dst_raw, float16, s);
    // clang rejects the implicit int64_t -> int narrowing in a braced Shape;
    // the slice bounds here are small by construction.
    array v = slice(src, {static_cast<int>(c.start)},
                    {static_cast<int>(c.stop)}, {1}, s);

    uint64_t before = copies();
    copy_gpu_inplace(
        v,
        dst,
        dst.shape(),
        v.strides(),
        dst.strides(),
        /*i_offset=*/0,
        /*o_offset=*/0,
        CopyType::General,
        s);
    omarchy::get_command_encoder(s).synchronize();
    uint64_t took_vkcmd = copies() - before;

    INFO(c.name);
    CHECK_EQ(took_vkcmd, c.expect_copies);
    // Either route lands the same bits; the shader path is the correct one
    // for the misaligned cases, not a silent no-op.
    const auto* actual = dst_raw.data<uint16_t>();
    for (size_t i = 0; i < len; ++i) {
      CHECK_EQ(actual[i], bits[static_cast<size_t>(c.start) + i]);
    }
  }
}
