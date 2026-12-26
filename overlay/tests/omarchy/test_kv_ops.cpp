// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// KV-cache plumbing tests: Concatenate and SliceUpdate (None-reduce) on the
// Omarchy backend, including paired independent key/value updates.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/io.h"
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

void check_values(
    array value,
    const std::vector<float>& expected,
    const Stream& stream,
    double epsilon = 1e-5) {
  value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  REQUIRE_EQ(value.size(), expected.size());
  const float* values = value.data<float>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK(values[index] == doctest::Approx(expected[index]).epsilon(epsilon));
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

bool compute_available() {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
    return false;
  }
  return true;
}

} // namespace

TEST_CASE("Concatenate axis 0 and axis -1 of 2D fp32 arrays") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array a({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, float32);
  array b({5.0f, 6.0f, 7.0f, 8.0f}, {2, 2}, float32);

  // Axis 0 with row-contiguous inputs uses the buffer-copy path.
  array rows = concatenate({a, b}, 0, stream);
  CHECK_EQ(rows.shape(), Shape{4, 2});
  check_values(rows, {1, 2, 3, 4, 5, 6, 7, 8}, stream);

  // Axis -1 must go through the strided-copy window path.
  array cols = concatenate({a, b}, -1, stream);
  CHECK_EQ(cols.shape(), Shape{2, 4});
  check_values(cols, {1, 2, 5, 6, 3, 4, 7, 8}, stream);
}

TEST_CASE("Concatenate 3D KV-cache shape along axis 1") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // prev tokens and new tokens, heads*dim laid out on the last axis.
  array prev({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f},
             {1, 2, 4},
             float32);
  array next({10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f},
             {1, 2, 4},
             float32);

  array cache = concatenate({prev, next}, 1, stream);
  CHECK_EQ(cache.shape(), Shape{1, 4, 4});
  check_values(
      cache,
      {0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17},
      stream);
}

TEST_CASE("Concatenate fp16 KV blocks") {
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
  array prev = astype(
      array({1.0f, 2.0f, 3.0f, 4.0f}, {1, 2, 2}, float32), float16, stream);
  array next = astype(
      array({5.0f, 6.0f, 7.0f, 8.0f}, {1, 2, 2}, float32), float16, stream);

  array cache = concatenate({prev, next}, 1, stream);
  CHECK_EQ(cache.dtype(), float16);
  check_values(
      astype(cache, float32, stream), {1, 2, 3, 4, 5, 6, 7, 8}, stream, 1e-3);
}


TEST_CASE("paired fp16 KV slice updates wait for a lazy second update") {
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

  array key_cache = astype(
      array({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f},
            {1, 2, 4},
            float32),
      float16,
      stream);
  array value_cache = astype(
      array({10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f},
            {1, 2, 4},
            float32),
      float16,
      stream);
  array key = astype(
      array({100.0f, 101.0f, 102.0f, 103.0f}, {1, 1, 4}, float32),
      float16,
      stream);
  array value = transpose(
      astype(
          array({200.0f, 201.0f, 202.0f, 203.0f}, {1, 4, 1}, float32),
          float16,
          stream),
      {0, 2, 1});
  eval({key_cache, value_cache, key});
  omarchy::get_command_encoder(stream).synchronize();

  array updated_key = slice_update(
      key_cache, key, Shape{0, 1, 0}, Shape{1, 2, 4}, stream);
  array updated_value = slice_update(
      value_cache, value, Shape{0, 1, 0}, Shape{1, 2, 4}, stream);
  uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
  eval({updated_key, updated_value});
  omarchy::get_command_encoder(stream).synchronize();
  CHECK_EQ(
      omarchy::trace::counters().vk_compute_dispatches.load() - before, 2);

  check_values(
      astype(updated_key, float32, stream),
      {0, 1, 2, 3, 100, 101, 102, 103},
      stream,
      1e-3);
  check_values(
      astype(updated_value, float32, stream),
      {10, 11, 12, 13, 200, 201, 202, 203},
      stream,
      1e-3);
}


// Producer-direct KV write: the decode-shaped SliceUpdate pair whose
// keys rows come from a forward RoPE and whose values rows come from a
// fused GEMV Add epilogue. With MLX_OMARCHY_KV_DIRECT on, both
// producers store their rows straight into the updated cache copies and
// the merged pair dispatch is deleted (one fewer compute dispatch);
// the produced caches must be bit-identical to the merged-dispatch run.
// The values side is exercised three ways: the planner's original
// single Reshape, the model's reshape-then-transpose pair, and the
// model chain with a second consumer on the view, which must refuse
// the direct write and keep the merged dispatch.
TEST_CASE("producer-direct KV write is bit-exact against the merged pair") {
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
  // The merged pair comes from the fused GEMV groups; pin that route on,
  // since its unset default is off on some parts
  // (omarchy::fused_gemv_off_default_part).
  struct FusedGemvOn {
    FusedGemvOn() { setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1); }
    ~FusedGemvOn() { unsetenv("MLX_OMARCHY_FUSED_GEMV"); }
  } fused_gemv_on;

  // Caches [1, 2, 8, 4]: two kv heads, eight slots, head dim 4. Rows
  // 0-2 hold distinct f16-exact values; the append targets row 3.
  std::vector<float> base(64);
  for (int index = 0; index < 64; ++index) {
    base[index] = static_cast<float>(index);
  }
  array keys_cache =
      astype(array(base.data(), {1, 2, 8, 4}, float32), float16, stream);
  array values_cache =
      astype(array(base.data(), {1, 2, 8, 4}, float32), float16, stream);

  // Two 4-bit/group-64 transposed projections (k = 64, n = 8) against
  // one shared x row, each with an f16 bias epilogue. Weights, scales,
  // biases, and x are evaluated first: the GEMV group contract requires
  // them ready when the group dispatches.
  std::vector<uint32_t> words(64, 0xA5A5A5A5u);
  array kw(words.data(), {8, 8}, uint32);
  array vw(words.data(), {8, 8}, uint32);
  std::vector<float> scales_float(8, 0.25f);
  std::vector<float> biases_float(8, -0.5f);
  std::vector<float> x_float(64, 0.125f);
  array kscales =
      astype(array(scales_float.data(), {8, 1}, float32), float16, stream);
  array kbiases =
      astype(array(biases_float.data(), {8, 1}, float32), float16, stream);
  array vscales =
      astype(array(scales_float.data(), {8, 1}, float32), float16, stream);
  array vbiases =
      astype(array(biases_float.data(), {8, 1}, float32), float16, stream);
  array x = astype(array(x_float.data(), {1, 64}, float32), float16, stream);
  std::vector<float> kadd_float(8, 0.5f);
  std::vector<float> vadd_float(8, -0.25f);
  array kadd = astype(array(kadd_float.data(), {8}, float32), float16, stream);
  array vadd = astype(array(vadd_float.data(), {8}, float32), float16, stream);
  eval({keys_cache,
        values_cache,
        kw,
        vw,
        kscales,
        kbiases,
        vscales,
        vbiases,
        x,
        kadd,
        vadd});
  omarchy::get_command_encoder(stream).synchronize();

  // What the caches' storage reveals about a run: whether each updated
  // cache reused its input cache's buffer, and how many buffer copies
  // ran.
  struct RunFacts {
    bool keys_in_place{false};
    bool values_in_place{false};
    uint64_t buffer_copies{0};
  } run;
  // Extra consumer of the pre-update keys cache: 0 none; 1 a non-view
  // (AsType); 2 the same behind a Slice view that covers the append row.
  int pre_probe_mode = 0;
  std::optional<array> pre_probe;
  std::optional<array> extra_probe;
  // Without cache arguments the graph updates the test's own caches, so
  // it is never their last holder. A caller that passes fresh caches
  // leaves the SliceUpdate edge as the only holder once the lambda drops
  // its own handles.
  auto build_and_eval = [&](int chain,
                            std::optional<array> keys_arg = std::nullopt,
                            std::optional<array> values_arg = std::nullopt) {
    array keys_in = keys_arg ? std::move(*keys_arg) : keys_cache;
    array values_in = values_arg ? std::move(*values_arg) : values_cache;
    keys_arg.reset();
    values_arg.reset();
    array kproj = quantized_matmul(
        x,
        kw,
        kscales,
        kbiases,
        /*transpose=*/true,
        /*group_size=*/64,
        /*bits=*/4,
        "affine", std::nullopt,
        stream);
    array vproj = quantized_matmul(
        x,
        vw,
        vscales,
        vbiases,
        /*transpose=*/true,
        /*group_size=*/64,
        /*bits=*/4,
        "affine", std::nullopt,
        stream);
    array ksum = add(kproj, kadd, stream);
    array vsum = add(vproj, vadd, stream);
    array krow = reshape(ksum, Shape{1, 2, 1, 4}, stream);
    array vrow = chain == 0
        ? reshape(vsum, Shape{1, 2, 1, 4}, stream)
        : transpose(
              reshape(vsum, Shape{1, 1, 2, 4}, stream), {0, 2, 1, 3}, stream);
    array krot =
        fast::rope(krow, 4, false, 10000.0f, 1.0f, 3, std::nullopt, stream);
    array updated_keys = slice_update(
        keys_in, krot, Shape{0, 0, 3, 0}, Shape{1, 2, 4, 4}, stream);
    array updated_values = slice_update(
        values_in, vrow, Shape{0, 0, 3, 0}, Shape{1, 2, 4, 4}, stream);
    pre_probe.reset();
    if (pre_probe_mode == 1) {
      pre_probe = astype(keys_in, float32, stream);
    } else if (pre_probe_mode == 2) {
      pre_probe = astype(
          slice(keys_in, Shape{0, 0, 0, 0}, Shape{1, 2, 6, 4}, stream),
          float32,
          stream);
    }
    const void* keys_before = keys_in.data<void>();
    const void* values_before = values_in.data<void>();
    keys_in = array(0.0f);
    values_in = array(0.0f);
    std::vector<array> outputs = {updated_keys, updated_values};
    extra_probe.reset();
    if (chain == 2) {
      extra_probe = astype(vrow, float32, stream);
      outputs.push_back(*extra_probe);
    }
    if (pre_probe) {
      outputs.push_back(*pre_probe);
    }
    uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
    uint64_t copies_before = omarchy::trace::counters().vk_buffer_copies.load();
    eval(outputs);
    omarchy::get_command_encoder(stream).synchronize();
    uint64_t dispatches =
        omarchy::trace::counters().vk_compute_dispatches.load() - before;
    run.buffer_copies =
        omarchy::trace::counters().vk_buffer_copies.load() - copies_before;
    run.keys_in_place = updated_keys.data<void>() == keys_before;
    run.values_in_place = updated_values.data<void>() == values_before;
    return std::make_tuple(
        std::move(updated_keys), std::move(updated_values), dispatches);
  };

  auto bit_pattern = [](const array& value) {
    return std::vector<uint16_t>(
        value.data<uint16_t>(), value.data<uint16_t>() + value.size());
  };
  auto bit_pattern32 = [](const array& value) {
    return std::vector<uint32_t>(
        value.data<uint32_t>(), value.data<uint32_t>() + value.size());
  };

  auto check_isolation = [&](const array& keys_on, const array& values_on) {
    // Window isolation: everything outside the appended row 3 keeps the
    // cache's bits, and the appended rows actually changed.
    auto keys_bits = bit_pattern(keys_on);
    auto values_bits = bit_pattern(values_on);
    auto base_bits = bit_pattern(astype(keys_cache, float16, stream));
    int key_changes = 0;
    int value_changes = 0;
    for (int index = 0; index < 64; ++index) {
      // [1, 2, 8, 4]: head block of 32, four elements per slot; the
      // appended row is slot 3 of each head.
      bool window = (index % 32) / 4 == 3;
      if (window) {
        key_changes += keys_bits[index] != base_bits[index] ? 1 : 0;
        value_changes += values_bits[index] != base_bits[index] ? 1 : 0;
      } else {
        REQUIRE_EQ(keys_bits[index], base_bits[index]);
        REQUIRE_EQ(values_bits[index], base_bits[index]);
      }
    }
    // Two kv heads x four elements: every appended element moved.
    CHECK_EQ(key_changes, 8);
    CHECK_EQ(value_changes, 8);
  };

  // chain 0: single Reshape (the planner's original form).
  setenv("MLX_OMARCHY_KV_DIRECT", "0", 1);
  auto [keys_off, values_off, dispatches_off] = build_and_eval(0);
  setenv("MLX_OMARCHY_KV_DIRECT", "1", 1);
  auto [keys_on, values_on, dispatches_on] = build_and_eval(0);
  unsetenv("MLX_OMARCHY_KV_DIRECT");

  // Bit-exact: the direct write stores the same bytes the merged pair
  // dispatch stores, in the same positions.
  REQUIRE_EQ(bit_pattern(keys_on), bit_pattern(keys_off));
  REQUIRE_EQ(bit_pattern(values_on), bit_pattern(values_off));

  // The direct write deletes exactly the merged pair dispatch; both
  // arms paste two window rows over full-cache copies.
  CHECK_EQ(dispatches_off - dispatches_on, 1);
  check_isolation(keys_on, values_on);

  // chain 1: the model's reshape-then-transpose view pair.
  setenv("MLX_OMARCHY_KV_DIRECT", "0", 1);
  auto [tkeys_off, tvalues_off, tdispatches_off] = build_and_eval(1);
  setenv("MLX_OMARCHY_KV_DIRECT", "1", 1);
  auto [tkeys_on, tvalues_on, tdispatches_on] = build_and_eval(1);
  unsetenv("MLX_OMARCHY_KV_DIRECT");

  REQUIRE_EQ(bit_pattern(tkeys_on), bit_pattern(tkeys_off));
  REQUIRE_EQ(bit_pattern(tvalues_on), bit_pattern(tvalues_off));
  CHECK_EQ(tdispatches_off - tdispatches_on, 1);
  check_isolation(tkeys_on, tvalues_on);

  // chain 2: a second consumer on the view must refuse the direct
  // write: the merged pair stays (no dispatch delta), the pair outputs
  // and the second consumer keep the merged-run bits, and both arms
  // agree on the probe.
  setenv("MLX_OMARCHY_KV_DIRECT", "0", 1);
  auto [pkeys_off, pvalues_off, pdispatches_off] = build_and_eval(2);
  auto probe_off = bit_pattern32(*extra_probe);
  setenv("MLX_OMARCHY_KV_DIRECT", "1", 1);
  auto [pkeys_on, pvalues_on, pdispatches_on] = build_and_eval(2);
  auto probe_on = bit_pattern32(*extra_probe);
  unsetenv("MLX_OMARCHY_KV_DIRECT");

  REQUIRE_EQ(bit_pattern(pkeys_on), bit_pattern(pkeys_off));
  REQUIRE_EQ(bit_pattern(pvalues_on), bit_pattern(pvalues_off));
  REQUIRE_EQ(probe_on, probe_off);
  CHECK_EQ(pdispatches_off, pdispatches_on);
  check_isolation(pkeys_on, pvalues_on);

  // In place: a cache whose only holder is the SliceUpdate (the decode
  // loop's shape, where the cache handle is replaced by the update's
  // output) takes the new rows in its own buffer, so the full-cache copy
  // disappears. Any other holder keeps the copy.
  auto fresh_cache = [&] {
    array cache =
        astype(array(base.data(), {1, 2, 8, 4}, float32), float16, stream);
    cache.eval();
    omarchy::get_command_encoder(stream).synchronize();
    return cache;
  };
  setenv("MLX_OMARCHY_KV_DIRECT", "1", 1);
  auto [hkeys, hvalues, hdispatches] = build_and_eval(0);
  CHECK_FALSE(run.keys_in_place);
  CHECK_FALSE(run.values_in_place);
  const uint64_t held_copies = run.buffer_copies;
  auto [ikeys, ivalues, idispatches] =
      build_and_eval(0, fresh_cache(), fresh_cache());
  CHECK(run.keys_in_place);
  CHECK(run.values_in_place);
  CHECK_EQ(held_copies - run.buffer_copies, 2);
  CHECK_EQ(hdispatches, idispatches);
  REQUIRE_EQ(bit_pattern(ikeys), bit_pattern(hkeys));
  REQUIRE_EQ(bit_pattern(ivalues), bit_pattern(hvalues));
  check_isolation(ikeys, ivalues);

  // A second reader of the pre-update keys cache (a non-view consumer,
  // then a view over rows the update overwrites) must see the old rows:
  // the keys update stays a copy, and the untouched values cache still
  // goes in place.
  for (int mode : {1, 2}) {
    pre_probe_mode = mode;
    auto [rkeys, rvalues, rdispatches] = build_and_eval(0);
    auto reference_probe = bit_pattern32(*pre_probe);
    auto [skeys, svalues, sdispatches] =
        build_and_eval(0, fresh_cache(), fresh_cache());
    CHECK_FALSE(run.keys_in_place);
    CHECK(run.values_in_place);
    CHECK_EQ(bit_pattern32(*pre_probe), reference_probe);
    REQUIRE_EQ(bit_pattern(skeys), bit_pattern(rkeys));
    REQUIRE_EQ(bit_pattern(svalues), bit_pattern(rvalues));
    check_isolation(skeys, svalues);
  }
  pre_probe_mode = 0;

  // MLX_OMARCHY_KV_INPLACE=0 forces the copy on an exclusive cache.
  setenv("MLX_OMARCHY_KV_INPLACE", "0", 1);
  auto [fkeys, fvalues, fdispatches] =
      build_and_eval(0, fresh_cache(), fresh_cache());
  CHECK_FALSE(run.keys_in_place);
  CHECK_FALSE(run.values_in_place);
  CHECK_EQ(run.buffer_copies, held_copies);
  REQUIRE_EQ(bit_pattern(fkeys), bit_pattern(hkeys));
  REQUIRE_EQ(bit_pattern(fvalues), bit_pattern(hvalues));
  unsetenv("MLX_OMARCHY_KV_INPLACE");

  // The merged pair dispatch (no direct window: the batch >= 2 decode
  // shape, where no single-row GEMV group exists) follows the same
  // donation rule: an exclusive cache takes the rows in its own buffer
  // with no copy, a held cache keeps the copy, bits identical either way.
  setenv("MLX_OMARCHY_KV_DIRECT", "0", 1);
  auto [mkeys, mvalues, mdispatches] = build_and_eval(0);
  CHECK_FALSE(run.keys_in_place);
  CHECK_FALSE(run.values_in_place);
  const uint64_t merged_held_copies = run.buffer_copies;
  auto [pkeys, pvalues, pdispatches] =
      build_and_eval(0, fresh_cache(), fresh_cache());
  CHECK(run.keys_in_place);
  CHECK(run.values_in_place);
  CHECK_EQ(merged_held_copies - run.buffer_copies, 2);
  CHECK_EQ(mdispatches, pdispatches);
  REQUIRE_EQ(bit_pattern(pkeys), bit_pattern(mkeys));
  REQUIRE_EQ(bit_pattern(pvalues), bit_pattern(mvalues));
  REQUIRE_EQ(bit_pattern(pkeys), bit_pattern(hkeys));
  check_isolation(pkeys, pvalues);
  setenv("MLX_OMARCHY_KV_INPLACE", "0", 1);
  auto [qkeys, qvalues, qdispatches] =
      build_and_eval(0, fresh_cache(), fresh_cache());
  CHECK_FALSE(run.keys_in_place);
  CHECK_FALSE(run.values_in_place);
  CHECK_EQ(run.buffer_copies, merged_held_copies);
  REQUIRE_EQ(bit_pattern(qkeys), bit_pattern(mkeys));
  unsetenv("MLX_OMARCHY_KV_INPLACE");
  // An exclusively held contiguous slice at a nonzero buffer offset is
  // dense and donatable, but the pair kernel indexes its outputs from
  // byte zero, so it keeps the copy and the same bits.
  auto offset_cache = [&] {
    std::vector<float> two(128);
    for (int index = 0; index < 128; ++index) {
      two[index] = index < 64 ? -1000.0f : static_cast<float>(index - 64);
    }
    array wide =
        astype(array(two.data(), {2, 2, 8, 4}, float32), float16, stream);
    array view = slice(wide, Shape{1, 0, 0, 0}, Shape{2, 2, 8, 4}, stream);
    view.eval();
    omarchy::get_command_encoder(stream).synchronize();
    REQUIRE_EQ(view.offset(), 64 * static_cast<int64_t>(view.itemsize()));
    return view;
  };
  auto [okeys, ovalues, odispatches] =
      build_and_eval(0, offset_cache(), offset_cache());
  CHECK_FALSE(run.keys_in_place);
  CHECK_FALSE(run.values_in_place);
  CHECK_EQ(run.buffer_copies, merged_held_copies);
  REQUIRE_EQ(bit_pattern(okeys), bit_pattern(mkeys));
  REQUIRE_EQ(bit_pattern(ovalues), bit_pattern(mvalues));
  unsetenv("MLX_OMARCHY_KV_DIRECT");
}

TEST_CASE("SliceUpdate row window keeps surrounding data") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // KV-cache shape: write two new rows at positions 2..3 of 4.
  array src({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
             8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f},
            {1, 4, 4},
            float32);
  array upd({100.0f, 101.0f, 102.0f, 103.0f, 200.0f, 201.0f, 202.0f, 203.0f},
            {1, 2, 4},
            float32);

  array updated = slice_update(src, upd, Shape{0, 2, 0}, Shape{1, 4, 4}, stream);
  CHECK_EQ(updated.shape(), Shape{1, 4, 4});
  check_values(
      updated,
      {0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102, 103, 200, 201, 202, 203},
      stream);
}

TEST_CASE("KV cache growth: slice_update steps then concatenate when full") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array cache = zeros({1, 8, 4}, float32, stream);

  array k0({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}, {1, 2, 4},
           float32);
  array k1({9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f},
           {1, 2, 4},
           float32);

  cache = slice_update(cache, k0, Shape{0, 0, 0}, Shape{1, 2, 4}, stream);
  cache = slice_update(cache, k1, Shape{0, 2, 0}, Shape{1, 4, 4}, stream);
  check_values(
      cache,
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      stream);

  // Cache is half full; grow it and keep writing.
  array grown = concatenate({cache, zeros({1, 8, 4}, float32, stream)},
                            1,
                            stream);
  CHECK_EQ(grown.shape(), Shape{1, 16, 4});
  check_values(
      grown,
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      stream);

  array k2({17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f, 24.0f},
           {1, 2, 4},
           float32);
  array extended = slice_update(grown, k2, Shape{0, 8, 0}, Shape{1, 10, 4}, stream);
  check_values(
      extended,
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       17, 18, 19, 20, 21, 22, 23, 24,
       0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0},
      stream);
}

TEST_CASE("SliceUpdate appends in place under the eager donation rule") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto fresh_cache = [&] {
    array cache({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
                 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f},
                {1, 4, 4},
                float32);
    cache.eval();
    omarchy::get_command_encoder(stream).synchronize();
    return cache;
  };
  array upd({100.0f, 101.0f, 102.0f, 103.0f,
             200.0f, 201.0f, 202.0f, 203.0f},
            {1, 2, 4},
            float32);
  const std::vector<float> expected{0, 1, 2, 3, 100, 101, 102, 103,
                                    200, 201, 202, 203, 12, 13, 14, 15};

  // Decode-loop shape: once the caller drops its handle, the update's
  // input slot is the cache's last holder, so the paste lands in the
  // cache's own buffer and no full-cache copy exists.
  std::weak_ptr<void> base_storage;
  array updated = [&] {
    array cache = fresh_cache();
    base_storage = cache.data_shared_ptr();
    return slice_update(cache, upd, Shape{0, 1, 0}, Shape{1, 3, 4}, stream);
  }();
  updated.eval();
  CHECK_EQ(updated.data_shared_ptr().get(), base_storage.lock().get());
  check_values(updated, expected, stream);

  // A second holder keeps the copy: the output gets a fresh buffer and
  // the shared cache still reads its old rows.
  array held = fresh_cache();
  array copied = slice_update(held, upd, Shape{0, 1, 0}, Shape{1, 3, 4}, stream);
  copied.eval();
  CHECK_NE(copied.data_shared_ptr().get(), held.data_shared_ptr().get());
  check_values(copied, expected, stream);
  check_values(
      held,
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
      stream);

  // MLX_OMARCHY_KV_INPLACE=0 forces the copy on an exclusive cache.
  setenv("MLX_OMARCHY_KV_INPLACE", "0", 1);
  std::weak_ptr<void> forced_base;
  array forced = [&] {
    array cache = fresh_cache();
    forced_base = cache.data_shared_ptr();
    return slice_update(cache, upd, Shape{0, 1, 0}, Shape{1, 3, 4}, stream);
  }();
  forced.eval();
  unsetenv("MLX_OMARCHY_KV_INPLACE");
  CHECK_NE(forced.data_shared_ptr().get(), forced_base.lock().get());
  check_values(forced, expected, stream);
}

TEST_CASE("SliceUpdate add folds the update into the copied window") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  array src({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, float32);
  array upd({10.0f, 20.0f}, {1, 2}, float32);

  array out = slice_update_add(src, upd, Shape{0, 0}, Shape{1, 2}, stream);
  out.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* v = out.data<float>();
  CHECK_EQ(v[0], 11.0f);
  CHECK_EQ(v[1], 22.0f);
  CHECK_EQ(v[2], 3.0f);
  CHECK_EQ(v[3], 4.0f);
}

// Exact integer comparison against an evaluated int32 result.
void check_int32_values(
    array value,
    const std::vector<int32_t>& expected,
    const Stream& stream) {
  value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  REQUIRE_EQ(value.dtype(), int32);
  REQUIRE_EQ(value.size(), expected.size());
  const int32_t* values = value.data<int32_t>();
  for (size_t index = 0; index < expected.size(); ++index) {
    CHECK_EQ(values[index], expected[index]);
  }
}

TEST_CASE("int32 to float32 and back round-trips exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // |value| <= 2^24 stays exact in float32.
  std::vector<int32_t> values = {
      0, 1, -1, 42, -42, 1000000, -999999, 16777216, -16777216};
  array ints(values.data(), Shape{static_cast<int>(values.size())}, int32);

  array floats = astype(ints, float32, stream);
  check_values(
      floats,
      {0.0f,
       1.0f,
       -1.0f,
       42.0f,
       -42.0f,
       1000000.0f,
       -999999.0f,
       16777216.0f,
       -16777216.0f},
      stream);

  array back = astype(floats, int32, stream);
  check_int32_values(back, values, stream);
}

TEST_CASE("float32 to int32 truncates toward zero") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Upstream astype float->int truncates: mlx/random.cpp pins
  // "-1.7 becomes -1" and the CPU kernel applies static_cast.
  array floats(
      {-1.7f,
       1.7f,
       -0.5f,
       0.5f,
       3.999f,
       -3.999f,
       2.0f,
       -2.0f,
       100.25f,
       -100.25f},
      {10},
      float32);

  array ints = astype(floats, int32, stream);
  check_int32_values(ints, {-1, 1, 0, 0, 3, -3, 2, -2, 100, -100}, stream);
}

TEST_CASE("scalar int32 astype to float32") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The mx.fast.rope composed fallback casts the int32 scalar offset to
  // float32 through a data_size-1 converting copy.
  array positive = astype(array(42, int32), float32, stream);
  check_values(positive, {42.0f}, stream);

  array negative = astype(array(-7, int32), float32, stream);
  check_values(negative, {-7.0f}, stream);
}

TEST_CASE("int32 and float16 casts convert through the 16-bit gates") {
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
  // int32 -> float16 -> int32 round-trips on exact f16 values.
  array ints({2048, -2048, 7, -7, 0}, {5}, int32);
  array halves = astype(ints, float16, stream);
  check_values(astype(halves, float32, stream), {2048, -2048, 7, -7, 0}, stream);
  check_int32_values(astype(halves, int32, stream), {2048, -2048, 7, -7, 0}, stream);

  // float16 -> int32 truncates toward zero.
  array halves_frac({1.5f, -1.5f, 2.75f, -2.75f}, {4}, float32);
  array truncated =
      astype(astype(halves_frac, float16, stream), int32, stream);
  check_int32_values(truncated, {1, -1, 2, -2}, stream);
}

TEST_CASE("int32 and bfloat16 casts convert through the 16-bit gates") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.storage_buffer_16bit_access || !capabilities.shader_int16) {
    skip("Vulkan device lacks required BF16 storage features.");
    return;
  }
  // int32 -> bfloat16 -> int32 round-trips on exact bf16 values.
  array ints({16, -16, 256, -256, 3, -3}, {6}, int32);
  array brains = astype(ints, bfloat16, stream);
  check_int32_values(astype(brains, int32, stream), {16, -16, 256, -256, 3, -3}, stream);

  // bfloat16 -> int32 truncates the widened value toward zero.
  array floats_frac({2.75f, -2.75f}, {2}, float32);
  array truncated =
      astype(astype(floats_frac, bfloat16, stream), int32, stream);
  check_int32_values(truncated, {2, -2}, stream);
}

TEST_CASE("mx.fast.rope matches a host rotation on the composed fallback") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The composed fallback used to stop at the int32 scalar -> float32
  // offset cast, then at the half-split slice views (the named
  // "non-contiguous Multiply" blocker). Strided slice views now
  // materialize at eval, so the full rotation runs and is compared
  // against a host-computed reference.
  std::vector<float> x_values(2 * 1 * 4 * 12);
  for (size_t index = 0; index < x_values.size(); ++index) {
    x_values[index] = static_cast<float>(index);
  }
  array x(x_values.begin(), Shape{2, 1, 4, 12}, float32);

  array out = fast::rope(
      x,
      /*dims=*/8,
      /*traditional=*/false,
      /*base=*/10000.0f,
      /*scale=*/1.0f,
      /*offset=*/0,
      std::nullopt,
      stream);

  // Host reference: non-traditional half-split rotation of dims 0..7 and
  // passthrough of dims 8..11.
  const float inv_log_step = -std::log(10000.0f) / 4.0f;
  std::vector<float> expected(x_values.size(), 0.0f);
  for (int batch = 0; batch < 2; ++batch) {
    for (int token = 0; token < 4; ++token) {
      for (int i = 0; i < 4; ++i) {
        float theta =
            static_cast<float>(token) *
            std::exp(static_cast<float>(i) * inv_log_step);
        float cos_v = std::cos(theta);
        float sin_v = std::sin(theta);
        size_t row = (batch * 4 + token) * 12;
        float x1 = x_values[row + i];
        float x2 = x_values[row + 4 + i];
        expected[row + i] = x1 * cos_v - x2 * sin_v;
        expected[row + 4 + i] = x1 * sin_v + x2 * cos_v;
        expected[row + 8 + i] = x_values[row + 8 + i];
      }
    }
  }
  check_values(out, expected, stream, 1e-4);
}

TEST_CASE("safetensors load round-trips float32 through the gpu stream") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const std::string path =
      (std::filesystem::temp_directory_path() /
       "mlx_omarchy_kv_roundtrip_f32.safetensors")
          .string();

  // save_safetensors evals through the default stream; gpu_stream() has
  // already set the default device to the gpu.
  std::unordered_map<std::string, array> weights;
  weights.insert({"w", array({0.25f, -3.5f, 1000.0f, 1.0f}, {2, 2}, float32)});
  save_safetensors(path, std::move(weights));

  // The load pins an explicit gpu stream. The io layer resolves a default
  // stream to Device::cpu when a CPU backend exists (mlx-io-device.patch),
  // so the explicit stream keeps the round-trip on the gpu in every build.
  auto loaded = load_safetensors(path, stream);
  array out = loaded.first.at("w");
  out.eval();
  omarchy::get_command_encoder(stream).synchronize();
  REQUIRE_EQ(out.shape(), Shape{2, 2});
  const float* values = out.data<float>();
  CHECK_EQ(values[0], 0.25f);
  CHECK_EQ(values[1], -3.5f);
  CHECK_EQ(values[2], 1000.0f);
  CHECK_EQ(values[3], 1.0f);
  std::remove(path.c_str());
}

TEST_CASE("safetensors load round-trips bf16 bit patterns") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.storage_buffer_16bit_access || !capabilities.shader_int16) {
    skip("Vulkan device lacks required BF16 storage features.");
    return;
  }
  const std::string path =
      (std::filesystem::temp_directory_path() /
       "mlx_omarchy_kv_roundtrip_bf16.safetensors")
          .string();

  array brains =
      astype(array({1.0f, 2.0f, 0.5f, -4.0f}, {4}, float32), bfloat16, stream);
  std::unordered_map<std::string, array> weights;
  weights.insert({"b", brains});
  save_safetensors(path, std::move(weights));

  auto loaded = load_safetensors(path, stream);
  array out = loaded.first.at("b");
  CHECK_EQ(out.dtype(), bfloat16);
  array widened = astype(out, float32, stream);
  widened.eval();
  omarchy::get_command_encoder(stream).synchronize();
  REQUIRE_EQ(widened.size(), 4u);
  const float* values = widened.data<float>();
  CHECK_EQ(values[0], 1.0f);
  CHECK_EQ(values[1], 2.0f);
  CHECK_EQ(values[2], 0.5f);
  CHECK_EQ(values[3], -4.0f);
  std::remove(path.c_str());
}

TEST_CASE("Q4 Q8 KV page strides match dense BF16 dequantization bit-exactly") {
  if (!compute_available()) {
    return;
  }
  const auto stream = gpu_stream();
  const auto& capabilities = omarchy::device(0).capabilities();
  if (!capabilities.storage_buffer_16bit_access || !capabilities.shader_int16) {
    skip("Vulkan device lacks required BF16 storage features.");
    return;
  }
  // Different batch/head/page extents and distinct typed offsets/pitches
  // expose mistakes in logical->physical row and slab address calculation.
  constexpr int b = 2, h = 3, pages = 5, t = 7, d = 128;
  struct Env {
    const char* key = "MLX_OMARCHY_KV_PAGE_DEQUANT";
    std::optional<std::string> previous;
    Env() {
      if (const char* value = std::getenv(key)) {
        previous = value;
      }
      setenv(key, "1", 1);
    }
    ~Env() {
      if (previous) {
        setenv(key, previous->c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  } enable;
  for (const int bits : {4, 8}) {
    CAPTURE(bits);
    const int width = d * bits / 32;
    const int groups = d / 64;
    const int packed_stride = b * h * t * width + 32;
    const int scale_stride = b * h * t * groups + 12;
    const int bias_stride = b * h * t * groups + 19;
    std::vector<uint32_t> codes(11 + pages * packed_stride);
    std::vector<float> scales(17 + pages * scale_stride);
    std::vector<float> biases(7 + pages * bias_stride);
    for (size_t i = 0; i < codes.size(); ++i) {
      codes[i] = static_cast<uint32_t>(i * 0x9e3779b9u);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = static_cast<float>(i % 79 + 1) * 0.0078125f;
    }
    for (size_t i = 0; i < biases.size(); ++i) {
      biases[i] = static_cast<float>(static_cast<int>(i % 33) - 16) * 0.125f;
    }
    const auto view = [&](array flat, int cols, int pitch, int offset) {
      return as_strided(
          flat, {b, h, pages, t, cols}, {h * t * cols, t * cols, pitch, cols, 1},
          offset, stream);
    };
    auto w = view(array(codes.begin(), {static_cast<int>(codes.size())}, uint32),
                  width, packed_stride, 11);
    auto s = view(array(scales.begin(), {static_cast<int>(scales.size())}, bfloat16),
                  groups, scale_stride, 17);
    auto v = view(array(biases.begin(), {static_cast<int>(biases.size())}, bfloat16),
                  groups, bias_stride, 7);
    auto got = dequantize(w, s, v, 64, bits, "affine", {}, {}, stream);
    auto expect = dequantize(
        contiguous(w, false, stream), contiguous(s, false, stream),
        contiguous(v, false, stream), 64, bits, "affine", {}, {}, stream);
    got.eval();
    expect.eval();
    omarchy::get_command_encoder(stream).synchronize();
    REQUIRE_EQ(got.dtype(), bfloat16);
    REQUIRE_EQ(expect.dtype(), bfloat16);
    REQUIRE_EQ(got.size(), static_cast<size_t>(b * h * pages * t * d));
    REQUIRE_EQ(got.shape(), expect.shape());
    CHECK_EQ(std::memcmp(
                 got.data<bfloat16_t>(), expect.data<bfloat16_t>(), got.nbytes()),
             0);
  }
}
