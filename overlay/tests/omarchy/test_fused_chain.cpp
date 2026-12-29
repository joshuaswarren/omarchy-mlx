// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// FuseDecodeChains fused-chain coverage. Fusion defaults on and
// MLX_OMARCHY_FUSED_CHAIN=0 disables it. Equivalence cases set their intended
// mode explicitly. The fused path must match the
// per-node path BIT-EXACT for float32, float16, and bfloat16: the
// chain shader rounds every intermediate to the storage dtype exactly
// like the per-node path materializes them.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <unordered_set>
#include <typeinfo>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/fused_chain.h"
#include "mlx/backend/omarchy/tape_index.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/compile.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

#include "parity_negative_control.h"

using namespace mlx::core;
using mlx::core::omarchy::trace::counters;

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
    skip("no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1).");
    return false;
  }
  return true;
}

bool dense_group_available(const Stream& stream) {
  const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
  return caps.storage_buffer_16bit_access && caps.shader_int16 &&
      caps.subgroup_size == 32u &&
      (caps.subgroup_operations &
       VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0u;
}

// The equivalence cases below prove something only when the fused path
// actually runs, so each one opts in explicitly.
void enable_fusion() {
  setenv("MLX_OMARCHY_FUSED_CHAIN", "1", 1);
}

void sync_stream(const Stream& stream) {
  omarchy::get_command_encoder(stream).synchronize();
}

array as_float32(const array& value, const Stream& stream) {
  if (value.dtype() == float32) {
    return value;
  }
  return astype(value, float32, stream);
}

// epsilon > 0: absolute tolerance after widening to float32.
// epsilon == 0: exact float equality (no NaN operands expected).
// epsilon < 0: BITWISE compare of the widened float32 patterns, for
// cases that carry NaN/inf payloads where == would lie.
void check_compiled_matches_eager(
    const std::function<std::vector<array>(const std::vector<array>&)>& fn,
    const std::vector<array>& inputs,
    Dtype dtype,
    const Stream& stream,
    double epsilon,
    bool shapeless = false) {
  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  set_compile_mode(CompileMode::disabled);
  std::vector<array> eager_outputs = fn(inputs);
  for (auto& out : eager_outputs) {
    out.eval();
  }
  sync_stream(stream);
  enable_fusion();
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, shapeless);
  std::vector<array> compiled_outputs = compiled_fn(inputs);
  for (auto& out : compiled_outputs) {
    out.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::disabled);

  REQUIRE_EQ(eager_outputs.size(), compiled_outputs.size());
  for (size_t j = 0; j < eager_outputs.size(); ++j) {
    REQUIRE_EQ(eager_outputs[j].shape(), compiled_outputs[j].shape());
    array eager32 = as_float32(eager_outputs[j], stream);
    array compiled32 = as_float32(compiled_outputs[j], stream);
    eager32.eval();
    compiled32.eval();
    sync_stream(stream);
    parity_control::break_parity(compiled32);
    if (epsilon < 0.0) {
      const uint32_t* eager =
          reinterpret_cast<const uint32_t*>(eager32.data<float>());
      const uint32_t* compiled =
          reinterpret_cast<const uint32_t*>(compiled32.data<float>());
      for (size_t index = 0; index < eager32.size(); ++index) {
        INFO("bitwise mismatch at ", index, " eager=0x", std::hex,
             eager[index], " compiled=0x", compiled[index]);
        CHECK_EQ(eager[index], compiled[index]);
      }
    } else {
      const float* eager = eager32.data<float>();
      const float* compiled = compiled32.data<float>();
      for (size_t index = 0; index < eager32.size(); ++index) {
        if (epsilon == 0.0) {
          INFO("exact mismatch at ", index, " eager=", eager[index],
               " compiled=", compiled[index]);
          CHECK_EQ(eager[index], compiled[index]);
        } else {
          double diff = std::abs(
              static_cast<double>(eager[index]) -
              static_cast<double>(compiled[index]));
          INFO("tolerance mismatch at ", index, " eager=", eager[index],
               " compiled=", compiled[index], " diff=", diff);
          CHECK(diff <= epsilon);
        }
      }
    }
  }
}

} // namespace

namespace {

// Pins the compiled 3-op swiglu evaluation to exactly ONE dispatch: a
// silent per-node fallback would also match values in the equivalence
// checks below, so it is ruled out here by count.
void assert_chain_collapses(Dtype dtype, const Stream& stream) {
  std::vector<array> inputs{random::normal(Shape{4, 64}, dtype),
                            random::normal(Shape{4, 64}, dtype)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::enabled);
  auto fused_fn = compile([](const std::vector<array>& in) {
    array gate = in[0];
    array up = in[1];
    return std::vector<array>{gate * sigmoid(gate) * up};
  });
  (void)fused_fn(inputs); // warm: traces + compiles
  sync_stream(stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  for (auto& out : fused_fn(inputs)) {
    out.eval();
  }
  sync_stream(stream);
  uint64_t dispatches = counters().vk_compute_dispatches.load() - before;
  set_compile_mode(CompileMode::disabled);
  CHECK_EQ(dispatches, 1);
}

} // namespace

TEST_CASE("fused swiglu-shaped chain matches eager (f32)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  assert_chain_collapses(float32, stream);
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array gate = in[0];
        array up = in[1];
        return std::vector<array>{gate * sigmoid(gate) * up};
      },
      std::vector<array>{random::normal(Shape{4, 64}, float32),
                         random::normal(Shape{4, 64}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("fused swiglu-shaped chain matches eager (f16, bit-exact)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // The chain shader rounds every intermediate to f16 storage exactly
  // like the per-node path materializes them, so the differential check
  // is exact, not a tolerance band.
  assert_chain_collapses(float16, stream);
  auto swiglu = [](const std::vector<array>& in) {
    return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
  };
  check_compiled_matches_eager(
      swiglu,
      {random::normal(Shape{4, 64}, float16),
       random::normal(Shape{4, 64}, float16)},
      float16,
      stream,
      -1.0);

  // Each lane changes by one FP16 ULP if the final multiply uses the
  // unrounded SiLU product. Lane 0 yields 0x3f5c, not 0x3f5b.
  check_compiled_matches_eager(
      swiglu,
      {array({1.5f, -1.5f, 0.75f, 0.625f}, {4}, float16),
       array({1.5f, 1.25f, 0.75f, 1.75f}, {4}, float16)},
      float16,
      stream,
      -1.0);
}

TEST_CASE("chain with tiled row leaf (mod-last) matches eager") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        // scale * (gate * sigmoid(gate)): leaf scale is [K] tiled.
        array gate = in[0];
        array scale = in[1];
        return std::vector<array>{gate * sigmoid(gate) * scale};
      },
      std::vector<array>{random::normal(Shape{4, 64}, float32),
                         random::normal(Shape{64}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("chain with row-broadcast leaf (div-last) matches eager") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        // per-row affine: row [B,1] broadcast against an elementwise run.
        array x = in[0];
        array row = in[1];
        array t = x * sigmoid(x);
        return std::vector<array>{t * row + t};
      },
      std::vector<array>{random::normal(Shape{4, 64}, float32),
                         random::normal(Shape{4, 1}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("strided (B,1,L) broadcast leaf refuses fusion and matches eager") {
  // F7 regression: a leaf shaped (B, 1, L) has data_size == count / last_dim
  // and used to select DivLast from the size alone. DivLast addressing reads
  // leaf_flat[index / last_dim], which indexes the leaf by the OUTPUT's
  // second-to-last axis instead of the leaf's last axis - every product in
  // the GDN state update (state * k[..., None, :]) misindexed, the state
  // grew ~100x per step, and Bonsai-2-27B logits went NaN from step 4.
  // The matcher must refuse the leaf and run per-node; compiled and eager
  // must agree exactly.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array s = in[0];
        array k = expand_dims(in[1], -2);
        return std::vector<array>{sum(s * k, -1, true)};
      },
      std::vector<array>{random::normal(Shape{1, 48, 128, 128}, float32),
                         random::normal(Shape{1, 48, 1, 128}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("chain with scalar leaf matches eager") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array x = in[0];
        return std::vector<array>{x * sigmoid(x) * x + 1.0f};
      },
      std::vector<array>{random::normal(Shape{8, 32}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("chain with offset (sliced) leaf matches eager") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // The tape inputs are slices of a larger buffer: contiguous, but with
  // a non-zero storage offset the leaf addressing must carry.
  array base = random::normal(Shape{8, 64}, float32);
  base.eval();
  sync_stream(stream);
  array gate = slice(base, {2, 0}, {6, 64}, {1, 1}, stream);
  array up = slice(base, {4, 0}, {8, 64}, {1, 1}, stream);
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array gate = in[0];
        array up = in[1];
        return std::vector<array>{gate * sigmoid(gate) * up};
      },
      std::vector<array>{gate, up},
      float32,
      stream,
      0.0);
}

TEST_CASE("chain with column-contiguous (transposed) leaf matches eager") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // A transpose is column-contiguous: still `contiguous`, but its storage
  // order is not its logical order. The fused leaf shader reads
  // row-major, so it must refuse this leaf and run the per-node path.
  // Admitting it fuses storage order and returns permuted values
  // (upstream test_compile_dynamic_dims).
  array base = random::normal(Shape{8, 64}, float32);
  base.eval();
  sync_stream(stream);
  array gate = transpose(base, {1, 0}, stream);
  array up = random::normal(Shape{64, 8}, float32);
  gate.eval();
  up.eval();
  sync_stream(stream);
  CHECK(gate.flags().contiguous);
  CHECK(!gate.flags().row_contiguous);
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array gate = in[0];
        array up = in[1];
        return std::vector<array>{gate * sigmoid(gate) * up};
      },
      std::vector<array>{gate, up},
      float32,
      stream,
      0.0);
}

TEST_CASE("special values carry through the chain bit-exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // Covers the two formulas the plain random suites cannot reach: the
  // unguarded sigmoid at exp overflow/underflow magnitudes (a
  // sign-guarded form produces inf/inf NaN here; the per-node path
  // produces 1.0 / 0.0), and NaN-propagating Maximum/Minimum (GLSL
  // max/min would return the non-NaN operand).
  std::vector<float> vals = {
      0.0f,
      1.0f,
      -1.0f,
      20.0f,
      -20.0f,
      100.0f,
      -100.0f,
      88.0f,
      89.0f,
      -88.0f,
      -89.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
      65504.0f,
      5e-8f};
  array gf = array(vals.begin(), Shape{static_cast<int>(vals.size())}, float32);
  array uf = array(vals.begin(), Shape{static_cast<int>(vals.size())}, float32);
  array gh = astype(gf, float16);
  array uh = astype(uf, float16);
  gf.eval();
  uf.eval();
  gh.eval();
  uh.eval();
  sync_stream(stream);
  auto swiglu = [](const std::vector<array>& in) {
    array gate = in[0];
    array up = in[1];
    return std::vector<array>{gate * sigmoid(gate) * up};
  };
  auto minmax = [](const std::vector<array>& in) {
    // A NaN operand must stay NaN (pattern-checked bitwise), and the
    // max->mul composition must round like per-node.
    array gate = in[0];
    array up = in[1];
    return std::vector<array>{maximum(gate, up) * minimum(gate, up)};
  };
  check_compiled_matches_eager(swiglu, {gf, uf}, float32, stream, -1.0);
  check_compiled_matches_eager(swiglu, {gh, uh}, float16, stream, -1.0);
  check_compiled_matches_eager(minmax, {gf, uf}, float32, stream, -1.0);
  check_compiled_matches_eager(minmax, {gh, uh}, float16, stream, -1.0);
}

TEST_CASE("independent same-shape siblings close and reopen chains") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // x*x + y*y: the second mul shares no data with the first, so it
  // must be REFUSED as an extension (extensions require the tail's
  // register), closing chain one; it then opens its own chain and the
  // add extends that one. Extending with a no-dependency sibling
  // would strand a non-tail interior member and lose it at close.
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array x = in[0];
        array y = in[1];
        return std::vector<array>{x * x + y * y};
      },
      std::vector<array>{random::normal(Shape{4, 64}, float32),
                         random::normal(Shape{4, 64}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("Q4 top1 merge returns bit-exact tokens across partial groups") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  if (caps.max_compute_work_group_invocations < 256 ||
      caps.max_compute_work_group_size[0] < 256) {
    skip("Q4 top1 merge requires a 256-lane workgroup");
    return;
  }

  // Group 256 wraps back to lane zero. Invalid partials must lose even
  // when their score is NaN and the only valid candidate is -infinity.
  constexpr int groups = 257;
  constexpr int rows = 5;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> scores(rows * groups, nan);
  std::vector<uint32_t> ids(rows * groups, UINT32_MAX);
  auto put = [&](int row, int group, float score, uint32_t id) {
    scores[row * groups + group] = score;
    ids[row * groups + group] = id;
  };
  put(0, 0, 4.f, 37);
  put(0, 255, 4.f, 12);
  put(1, 0, inf, 1);
  put(1, 63, nan, 42);
  put(1, 256, nan, 17);
  put(2, 127, -inf, 99);
  put(3, 15, -0.f, 5);
  put(3, 192, 0.f, 9);
  // Row four has no valid token.
  array values(scores.begin(), Shape{rows, groups}, float32);
  array indices(ids.begin(), Shape{rows, groups}, uint32);
  array out({77, 77, 77, 77, 77, 77, 77}, uint32);
  omarchy::ComputeParams params{};
  params.count = rows;
  params.reduce_size = groups;
  params.output_offset = 1;
  std::array bindings{
      omarchy::binding(values), omarchy::binding(indices), omarchy::binding(out)};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::QmmVecQ4Top1Merge, bindings, params, rows);
  encoder.synchronize();
  const uint32_t expected[] = {77, 12, 17, 99, 5, 0, 77};
  for (size_t i = 0; i < out.size(); ++i) {
    CHECK_EQ(out.data<uint32_t>()[i], expected[i]);
  }
}

TEST_CASE("fused chain kernel strides one forced workgroup") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // Direct ONE-GROUP dispatch of the fused kernel over MORE elements
  // than one group covers (the elementwise grid-stride test pattern):
  // no large allocations, and every value beyond the first 256 - the
  // wrap region - must match the eager path bit for bit.
  constexpr uint32_t kCount = 600;
  std::vector<float> gv(kCount);
  std::vector<float> uv(kCount);
  for (uint32_t i = 0; i < kCount; ++i) {
    gv[i] = static_cast<float>(i % 7) - 3.0f;
    uv[i] = static_cast<float>(i % 5) - 2.0f;
  }
  array gate = array(gv.begin(), Shape{static_cast<int>(kCount)}, float32);
  array up = array(uv.begin(), Shape{static_cast<int>(kCount)}, float32);
  array reference = gate * sigmoid(gate) * up;
  gate.eval();
  up.eval();
  reference.eval();
  auto& encoder = omarchy::get_command_encoder(stream);
  encoder.synchronize();

  // The swiglu program with two direct leaves:
  // r0 = sigmoid(leaf0); r1 = r0 * leaf0; out = r1 * leaf1.
  std::array<uint32_t, 3> words = {
      5u | (0x10u << 8) | (0x10u << 16) | (0u << 24),
      1u | (0x00u << 8) | (0x10u << 16) | (1u << 24),
      1u | (0x01u << 8) | (0x11u << 16) | (2u << 24)};
  auto program_buffer =
      omarchy::allocator().malloc(words.size() * sizeof(uint32_t));
  auto* program_vk = static_cast<omarchy::VulkanBuffer*>(program_buffer.ptr());
  std::memcpy(program_vk->data, words.data(), words.size() * sizeof(uint32_t));

  array output = zeros({static_cast<int>(kCount)}, float32, stream);
  output.eval();
  encoder.synchronize();
  auto binding = [](const array& value) {
    auto* buffer =
        static_cast<const omarchy::VulkanBuffer*>(value.buffer().ptr());
    return omarchy::ComputeBinding{buffer->buffer, 0, buffer->size};
  };
  omarchy::ComputeParams params;
  params.count = kCount;
  params.operation = static_cast<uint32_t>(words.size());
  params.lhs_size = kCount; // last_dim: direct leaves
  params.rhs_size = 2;      // dst_final register
  params.reduce_size = 0;   // leaf_offset[0]
  params.output_size = 0;   // leaf_offset[1]
  params.lhs_offset = 0;    // leaf_offset[2]
  params.rhs_offset = 0;    // leaf_mode[0] = direct
  params.output_offset = 0; // leaf_mode[1] = direct
  params.aux_size = 0;      // leaf_mode[2] = direct
  std::array<omarchy::ComputeBinding, 5> bindings{
      binding(gate),
      binding(up),
      binding(output),
      omarchy::ComputeBinding{program_vk->buffer, 0, program_vk->size},
      binding(output)};
  // ONE group for 600 elements: each invocation must stride.
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FusedChainF32, bindings, params, 1);
  encoder.synchronize();

  const float* got = output.data<float>();
  const float* want = reference.data<float>();
  for (uint32_t i = 0; i < kCount; ++i) {
    INFO("stride mismatch at ", i, " fused=", got[i], " eager=", want[i]);
    CHECK_EQ(got[i], want[i]);
  }
}

TEST_CASE("fused chain 256-lane output is byte-identical to 128-lane") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // G18G ran a phantom chain in subgroups 4-7 of the 256-lane
  // workgroup because every invocation fetched program_buf itself.
  // The program now travels lane 0 -> shared memory, so the 256-lane
  // and 128-lane (four-subgroup) variants must agree byte for byte.
  // 600 elements covers two+ workgroups at 256 lanes and five at 128.
  constexpr uint32_t kCount = 600;
  std::vector<float> gv(kCount);
  std::vector<float> uv(kCount);
  for (uint32_t i = 0; i < kCount; ++i) {
    gv[i] = static_cast<float>(i % 7) - 3.0f;
    uv[i] = static_cast<float>(i % 5) - 2.0f;
  }
  array gate = array(gv.begin(), Shape{static_cast<int>(kCount)}, float32);
  array up = array(uv.begin(), Shape{static_cast<int>(kCount)}, float32);
  array reference = gate * sigmoid(gate) * up;
  gate.eval();
  up.eval();
  reference.eval();
  auto& encoder = omarchy::get_command_encoder(stream);
  encoder.synchronize();

  // The swiglu program with two direct leaves:
  // r0 = sigmoid(leaf0); r1 = r0 * leaf0; out = r1 * leaf1.
  std::array<uint32_t, 3> words = {
      5u | (0x10u << 8) | (0x10u << 16) | (0u << 24),
      1u | (0x00u << 8) | (0x10u << 16) | (1u << 24),
      1u | (0x01u << 8) | (0x11u << 16) | (2u << 24)};
  auto program_buffer =
      omarchy::allocator().malloc(words.size() * sizeof(uint32_t));
  auto* program_vk = static_cast<omarchy::VulkanBuffer*>(program_buffer.ptr());
  std::memcpy(program_vk->data, words.data(), words.size() * sizeof(uint32_t));

  auto binding = [](const array& value) {
    auto* buffer =
        static_cast<const omarchy::VulkanBuffer*>(value.buffer().ptr());
    return omarchy::ComputeBinding{buffer->buffer, 0, buffer->size};
  };
  omarchy::ComputeParams params;
  params.count = kCount;
  params.operation = static_cast<uint32_t>(words.size());
  params.lhs_size = kCount; // last_dim: direct leaves
  params.rhs_size = 2;      // dst_final register
  params.reduce_size = 0;   // leaf_offset[0]
  params.output_size = 0;   // leaf_offset[1]
  params.lhs_offset = 0;    // leaf_offset[2]
  params.rhs_offset = 0;    // leaf_mode[0] = direct
  params.output_offset = 0; // leaf_mode[1] = direct
  params.aux_size = 0;      // leaf_mode[2] = direct

  auto run_variant = [&](omarchy::ComputeKernel kernel) {
    array output = zeros({static_cast<int>(kCount)}, float32, stream);
    output.eval();
    encoder.synchronize();
    std::array<omarchy::ComputeBinding, 5> bindings{
        binding(gate),
        binding(up),
        binding(output),
        omarchy::ComputeBinding{program_vk->buffer, 0, program_vk->size},
        binding(output)};
    encoder.dispatch_compute(
        kernel, bindings, params,
        (kCount + 255u) / 256u);
    encoder.synchronize();
    return output;
  };

  array wide = run_variant(omarchy::ComputeKernel::FusedChainF32);
  array narrow = run_variant(omarchy::ComputeKernel::FusedChainF32L128);

  REQUIRE_EQ(wide.nbytes(), narrow.nbytes());
  CHECK_EQ(std::memcmp(
               wide.data<float>(), narrow.data<float>(), wide.nbytes()),
           0);
  CHECK_EQ(std::memcmp(
               wide.data<float>(), reference.data<float>(), wide.nbytes()),
           0);
}

TEST_CASE("residual add chain (tape-input leaf) matches eager") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array x = in[0];
        return std::vector<array>{x * sigmoid(x) + x};
      },
      std::vector<array>{random::normal(Shape{16, 16}, float32)},
      float32,
      stream,
      0.0);
}

TEST_CASE("shape-changing node closes the chain without breaking values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  check_compiled_matches_eager(
      [](const std::vector<array>& in) {
        array x = in[0];
        // square changes nothing, but the sum reduction is not fusable:
        // the tape splits around it and both halves must stay correct.
        array t = x * x;
        array s = sum(t, -1, true);
        return std::vector<array>{t * sigmoid(x) + s};
      },
      std::vector<array>{random::normal(Shape{4, 64}, float32)},
      float32,
      stream,
      1e-5);
}

namespace {

// Counts vk dispatches for one more invocation of `step` after `warmups`.
uint64_t counted_dispatches(
    const std::function<array()>& step,
    int warmups,
    const Stream& stream) {
  for (int i = 0; i < warmups; ++i) {
    array out = step();
    out.eval();
  }
  sync_stream(stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  array out = step();
  out.eval();
  sync_stream(stream);
  return counters().vk_compute_dispatches.load() - before;
}

} // namespace

TEST_CASE("gated-in fused chain collapses eager and compiled swiglu") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{32, 32}, float32),
                            random::normal(Shape{32, 32}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        array gate = in[0];
        array up = in[1];
        return std::vector<array>{gate * sigmoid(gate) * up};
      };

  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);

  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);

  CHECK_EQ(eager, 1);
  CHECK_EQ(fused, 1);
}
TEST_CASE("MLX_OMARCHY_FOLD=0 keeps fold-claimed nodes materialized") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  // The crash shape from the Borealis fold=0 SIGSEGV: a 3-D bf16 swiglu
  // segment whose multiply lhs is a non-trailing-strided view, so
  // general_broadcast is true and the multiply reads a node the planner
  // would claim. With the switch on, that node used to end up hollow
  // (status evaluated, no data) and the unfused read crashed on its
  // null buffer.
  array gate = astype(
      random::normal(Shape{1, 1, 4096}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  array up_col = astype(
      random::normal(Shape{1, 4096, 1}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  gate.eval();
  up_col.eval();
  sync_stream(stream);

  auto run = [&]() {
    // transpose gives [1, 1, 4096] with stride[-1] != 1: shapes match,
    // trailing-broadcast fails, the general_broadcast path runs.
    array m = sigmoid(gate, stream) * transpose(up_col, {0, 2, 1}, stream);
    auto out = astype(m, float32, stream);
    out.eval();
    sync_stream(stream);
    return out;
  };

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  unsetenv("MLX_OMARCHY_FOLD");
  array baseline = run();

  setenv("MLX_OMARCHY_FUSED_CHAIN", "1", 1);
  setenv("MLX_OMARCHY_FOLD", "0", 1);
  array got = run();

  unsetenv("MLX_OMARCHY_FOLD");
  enable_fusion();

  REQUIRE_EQ(baseline.shape(), got.shape());
  baseline.eval();
  got.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("fold0 mismatch at ", i);
    CHECK_EQ(baseline.data<float>()[i], got.data<float>()[i]);
  }
}
TEST_CASE("eager bf16 swiglu is bit-exact and one dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array gate = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array up = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  gate.eval();
  up.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  array baseline = gate * sigmoid(gate) * up;
  baseline.eval();
  sync_stream(stream);

  enable_fusion();
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = gate * sigmoid(gate) * up;
  candidate.eval();
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  array baseline32 = astype(baseline, float32, stream);
  array candidate32 = astype(candidate, float32, stream);
  baseline32.eval();
  candidate32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("bf16 mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
  }
}
TEST_CASE("eager fusion materializes retained intermediate arrays") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array gate = random::normal(Shape{8, 64}, float16, std::nullopt, stream);
  array up = random::normal(Shape{8, 64}, float16, std::nullopt, stream);
  gate.eval();
  up.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  array baseline_sigmoid = sigmoid(gate);
  array baseline_inner = gate * baseline_sigmoid;
  array baseline_out = baseline_inner * up;
  baseline_out.eval();
  sync_stream(stream);

  enable_fusion();
  array candidate_sigmoid = sigmoid(gate);
  array candidate_inner = gate * candidate_sigmoid;
  array candidate_out = candidate_inner * up;
  uint64_t before = counters().vk_compute_dispatches.load();
  candidate_out.eval();
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  for (auto pair : std::array<std::pair<array, array>, 3>{
           std::pair{baseline_sigmoid, candidate_sigmoid},
           std::pair{baseline_inner, candidate_inner},
           std::pair{baseline_out, candidate_out}}) {
    array baseline32 = astype(pair.first, float32, stream);
    array candidate32 = astype(pair.second, float32, stream);
    baseline32.eval();
    candidate32.eval();
    sync_stream(stream);
    for (size_t i = 0; i < baseline32.size(); ++i) {
      CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
    }
  }
}

TEST_CASE("eager bf16 sigmoid-mul pair folds to one dispatch (gate, bit-exact)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array x = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array g = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  x.eval();
  g.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "0", 1);
  array baseline = x * sigmoid(g);
  baseline.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = x * sigmoid(g);
  candidate.eval();
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  array baseline32 = astype(baseline, float32, stream);
  array candidate32 = astype(candidate, float32, stream);
  baseline32.eval();
  candidate32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("bf16 mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
  }
}

TEST_CASE("f32 chain narrowed by a sole-consumer bf16 tail folds bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array a = random::normal(Shape{32, 64}, float32, std::nullopt, stream);
  array b = random::normal(Shape{32, 64}, float32, std::nullopt, stream);
  a.eval();
  b.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  array baseline = astype((a + b) / a, bfloat16, stream);
  baseline.eval();
  sync_stream(stream);

  enable_fusion();
  // This tape holds no prescan anchor primitive, so restore the
  // unconditional scan: without it the eager fusion state never plans
  // and the fold cannot engage on any device.
  setenv("MLX_OMARCHY_NO_FUSION_GATE", "1", 1);
  // Engagement is asserted per admission class through
  // last_dispatched_kernel (stored unconditionally at dispatch). Tail
  // admitted: the tape's last dispatch is a FusedChainF32ToBF16 variant
  // and the whole tape folds to one dispatch. Tail refused: the
  // interior chain folds and the AsType evaluates as a standalone cast
  // - two dispatches with a non-chain kernel last. Both classes are
  // correct (member refusal closes the chain cleanly); a count that
  // matches neither - e.g. 3, the fold never engaged - fails.
  auto check_fold_class = [](uint64_t before) {
    const uint64_t delta =
        counters().vk_compute_dispatches.load() - before;
    const int64_t last = counters().last_dispatched_kernel.load();
    const bool tail_folded =
        last == static_cast<int64_t>(
                    omarchy::ComputeKernel::FusedChainF32ToBF16) ||
        last == static_cast<int64_t>(
                    omarchy::ComputeKernel::FusedChainF32ToBF16L128);
    INFO("last_dispatched_kernel=", last, " delta=", delta);
    CHECK_EQ(delta, static_cast<uint64_t>(tail_folded ? 1 : 2));
  };
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = astype((a + b) / a, bfloat16, stream);
  candidate.eval();
  sync_stream(stream);
  check_fold_class(before);

  setenv("MLX_OMARCHY_FUSED_CHAIN_LANES", "128", 1);
  uint64_t before128 = counters().vk_compute_dispatches.load();
  array candidate128 = astype((a + b) / a, bfloat16, stream);
  candidate128.eval();
  sync_stream(stream);
  check_fold_class(before128);
  unsetenv("MLX_OMARCHY_FUSED_CHAIN_LANES");
  unsetenv("MLX_OMARCHY_NO_FUSION_GATE");

  // Forced mixed-chain dispatch: r0 = leaf0 + leaf1, r1 = r0 / leaf0,
  // out = copy(r1) -> bf16. The f32 leaves are decoded through the
  // matrix_m leaf dtype codes (kLeafF32 in both 4-bit slots); the
  // F32_INTERMEDIATES kernel keeps registers in f32 and stores bf16.
  // Direct dispatch covers the kernels in the parity timeline on every
  // device, including ones whose eager admission refuses the tail.
  std::array<uint32_t, 3> words = {
      0u | (0x10u << 8) | (0x11u << 16) | (0u << 24),
      2u | (0x00u << 8) | (0x10u << 16) | (1u << 24),
      13u | (0x01u << 8) | (0x01u << 16) | (2u << 24)};
  auto program_buffer =
      omarchy::allocator().malloc(words.size() * sizeof(uint32_t));
  auto* program_vk =
      static_cast<omarchy::VulkanBuffer*>(program_buffer.ptr());
  std::memcpy(
      program_vk->data, words.data(), words.size() * sizeof(uint32_t));

  auto& encoder = omarchy::get_command_encoder(stream);
  auto binding = [](const array& value) {
    auto* buffer =
        static_cast<const omarchy::VulkanBuffer*>(value.buffer().ptr());
    return omarchy::ComputeBinding{buffer->buffer, 0, buffer->size};
  };
  const uint32_t forced_count = static_cast<uint32_t>(a.size());
  omarchy::ComputeParams params;
  params.count = forced_count;
  params.operation = static_cast<uint32_t>(words.size());
  params.lhs_size = forced_count; // last_dim: direct leaves
  params.rhs_size = 2;            // dst_final register
  params.reduce_size = 0;         // leaf_offset[0]
  params.output_size = 0;         // leaf_offset[1]
  params.lhs_offset = 0;          // leaf_offset[2]
  params.rhs_offset = 0;          // leaf_mode[0] = direct
  params.output_offset = 0;       // leaf_mode[1] = direct
  params.aux_size = 0;            // leaf_mode[2] = direct
  params.matrix_m = 4u | (4u << 4); // leaf0/leaf1 = kLeafF32

  auto run_forced = [&](omarchy::ComputeKernel kernel) {
    array output =
        zeros({static_cast<int>(forced_count)}, bfloat16, stream);
    output.eval();
    encoder.synchronize();
    std::array<omarchy::ComputeBinding, 6> bindings{
        binding(a),
        binding(b),
        binding(output),
        omarchy::ComputeBinding{program_vk->buffer, 0, program_vk->size},
        binding(output),
        binding(output)};
    encoder.dispatch_compute(
        kernel, bindings, params, (forced_count + 255u) / 256u);
    encoder.synchronize();
    return output;
  };
  array forced32 = as_float32(
      run_forced(omarchy::ComputeKernel::FusedChainF32ToBF16), stream);
  array forced128_32 = as_float32(
      run_forced(omarchy::ComputeKernel::FusedChainF32ToBF16L128), stream);

  array baseline32 = astype(baseline, float32, stream);
  array candidate32 = astype(candidate, float32, stream);
  array candidate128_32 = astype(candidate128, float32, stream);
  baseline32.eval();
  candidate32.eval();
  candidate128_32.eval();
  forced32.eval();
  forced128_32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("narrow-tail mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
    CHECK_EQ(baseline32.data<float>()[i], candidate128_32.data<float>()[i]);
    CHECK_EQ(baseline32.data<float>()[i], forced32.data<float>()[i]);
    CHECK_EQ(baseline32.data<float>()[i], forced128_32.data<float>()[i]);
  }
}
TEST_CASE("widening AsType leaf folds as dead cast (bit-exact)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  // The slot-0/1 uint-word leaf decode reads up to 3 bytes past the
  // last bf16 element; encode_leaf enforces this as read_end = byte_end
  // + 3 against the VkBuffer's true size (robustBufferAccess is off),
  // so an exact-size w buffer refuses the fold on devices that report
  // real allocation sizes. Back w with a larger buffer so the padded
  // read stays in bounds everywhere.
  array wbuf = astype(random::normal(Shape{2080}), bfloat16, stream);
  array a = random::normal(Shape{32, 64}, float32, std::nullopt, stream);
  wbuf.eval();
  a.eval();
  sync_stream(stream);
  array w = reshape(slice(wbuf, {0}, {2048}, stream), Shape{32, 64}, stream);
  w.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  array baseline = (astype(w, float32, stream) + a) / a;
  baseline.eval();
  sync_stream(stream);

  enable_fusion();
  setenv("MLX_OMARCHY_NO_FUSION_GATE", "1", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = (astype(w, float32, stream) + a) / a;
  candidate.eval();
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_NO_FUSION_GATE");
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  array baseline32 = as_float32(baseline, stream);
  array candidate32 = as_float32(candidate, stream);
  baseline32.eval();
  candidate32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("dead-cast leaf mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
  }
}
TEST_CASE("eager bf16 sigmoid-mul pair folds to one dispatch (silu, bit-exact)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array x = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  x.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "0", 1);
  array baseline = x * sigmoid(x);
  baseline.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = x * sigmoid(x);
  candidate.eval();
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  array baseline32 = astype(baseline, float32, stream);
  array candidate32 = astype(candidate, float32, stream);
  baseline32.eval();
  candidate32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("bf16 mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
  }
}

TEST_CASE("eager bf16 sigmoid-mul-mul chain folds to one dispatch (bit-exact)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array g = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array x = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array y = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  g.eval();
  x.eval();
  y.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "0", 1);
  array baseline = sigmoid(g) * x * y;
  baseline.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = sigmoid(g) * x * y;
  candidate.eval();
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  array baseline32 = astype(baseline, float32, stream);
  array candidate32 = astype(candidate, float32, stream);
  baseline32.eval();
  candidate32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("bf16 mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
  }
}

TEST_CASE("eager sigmoid-mul-mul chain keeps a retained interior multiply materialized") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array g = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array x = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array y = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  g.eval();
  x.eval();
  y.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  array inner = sigmoid(g) * x;
  array out = inner * y;
  eval({inner, out});
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");

  // The retained multiply is an outside reference, so the tail stays the
  // chain output (sigma -> output_mul) and materializes; the residual
  // multiply dispatches alone. Both must hold bit-exact values.
  setenv("MLX_OMARCHY_EAGER_SIGMUL", "0", 1);
  array ref_inner = sigmoid(g) * x;
  array ref_out = ref_inner * y;
  eval({ref_inner, ref_out});
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");

  for (auto pair : std::array<std::pair<array, array>, 2>{
           std::pair{ref_inner, inner}, std::pair{ref_out, out}}) {
    array ref32 = astype(pair.first, float32, stream);
    array got32 = astype(pair.second, float32, stream);
    ref32.eval();
    got32.eval();
    sync_stream(stream);
    for (size_t i = 0; i < ref32.size(); ++i) {
      INFO("bf16 mismatch at ", i);
      CHECK_EQ(ref32.data<float>()[i], got32.data<float>()[i]);
    }
  }
}

// mul(sigma(a), sigma(b)): both sigmoid operands are interior members —
// the second joins as a fork branch head and the join reads both
// registers, so the whole expression is one FusedChain dispatch.
TEST_CASE("eager bf16 sigmoid-sigmoid mul folds to one dispatch (fork, bit-exact)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array a = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  array b = astype(random::normal(Shape{32, 32}), bfloat16, stream);
  a.eval();
  b.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "0", 1);
  array baseline = sigmoid(a) * sigmoid(b);
  baseline.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = sigmoid(a) * sigmoid(b);
  candidate.eval();
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);

  array baseline32 = astype(baseline, float32, stream);
  array candidate32 = astype(candidate, float32, stream);
  baseline32.eval();
  candidate32.eval();
  sync_stream(stream);
  for (size_t i = 0; i < baseline32.size(); ++i) {
    INFO("bf16 mismatch at ", i);
    CHECK_EQ(baseline32.data<float>()[i], candidate32.data<float>()[i]);
  }
}

// A retained fork sigmoid is an outside reference: the chain falls
// back to a single-sigmoid fold on the other operand, the retained
// array materializes through its own dispatch, and values stay
// bit-exact.
TEST_CASE("eager sigmoid-sigmoid mul keeps a retained fork sigmoid materialized") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array a = astype(random::normal(Shape{16, 64}), bfloat16, stream);
  array b = astype(random::normal(Shape{16, 64}), bfloat16, stream);
  a.eval();
  b.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  array s = sigmoid(b);
  array out = sigmoid(a) * s;
  eval({s, out});
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");

  array ref_s = sigmoid(b);
  array ref_out = sigmoid(a) * ref_s;
  eval({ref_s, ref_out});
  sync_stream(stream);

  for (auto pair : std::array<std::pair<array, array>, 2>{
           std::pair{s, ref_s}, std::pair{out, ref_out}}) {
    array a32 = astype(pair.first, float32, stream);
    array b32 = astype(pair.second, float32, stream);
    a32.eval();
    b32.eval();
    sync_stream(stream);
    for (size_t i = 0; i < a32.size(); ++i) {
      CHECK_EQ(a32.data<float>()[i], b32.data<float>()[i]);
    }
  }
}

TEST_CASE("eager sigmoid-mul fold keeps a retained sigmoid materialized") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array x = astype(random::normal(Shape{16, 64}), bfloat16, stream);
  array g = astype(random::normal(Shape{16, 64}), bfloat16, stream);
  x.eval();
  g.eval();
  sync_stream(stream);

  array s = sigmoid(g);
  array out = x * s;
  out.eval();
  sync_stream(stream);

  array ref_s = sigmoid(g);
  array ref_out = x * ref_s;
  ref_s.eval();
  ref_out.eval();
  sync_stream(stream);

  for (auto pair : std::array<std::pair<array, array>, 2>{
           std::pair{s, ref_s}, std::pair{out, ref_out}}) {
    array a32 = astype(pair.first, float32, stream);
    array b32 = astype(pair.second, float32, stream);
    a32.eval();
    b32.eval();
    sync_stream(stream);
    for (size_t i = 0; i < a32.size(); ++i) {
      CHECK_EQ(a32.data<float>()[i], b32.data<float>()[i]);
    }
  }
}

// Cached lazy plans skip materializing interior members because the
// scan proved them tape-private. The plan key does not see descriptor
// use counts, so a replayed tape whose interior is retained must fail
// revalidation and replan — otherwise the retained array is marked
// evaluated without ever receiving a buffer.
TEST_CASE("eager sigmoid-mul lazy plan revalidates a retained interior on replay") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  array g = astype(random::normal(Shape{16, 64}), bfloat16, stream);
  array x = astype(random::normal(Shape{16, 64}), bfloat16, stream);
  g.eval();
  x.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_EAGER_SIGMUL", "1", 1);
  // Warm the plan cache with a tape-private sigmoid.
  array warm = x * sigmoid(g);
  warm.eval();
  sync_stream(stream);

  const auto before = omarchy::fold_plan_cache_stats();
  // Identical tape, but the sigmoid is now retained: the cached lazy
  // plan must revalidate privacy, refuse, and replan unfused.
  array s = sigmoid(g);
  array out = x * s;
  out.eval();
  sync_stream(stream);
  unsetenv("MLX_OMARCHY_EAGER_SIGMUL");
  const auto after = omarchy::fold_plan_cache_stats();
  CHECK_EQ(
      after.revalidation_fallbacks, before.revalidation_fallbacks + 1);

  array ref_s = sigmoid(g);
  array ref_out = x * ref_s;
  eval({ref_s, ref_out});
  sync_stream(stream);

  for (auto pair : std::array<std::pair<array, array>, 2>{
           std::pair{s, ref_s}, std::pair{out, ref_out}}) {
    array a32 = astype(pair.first, float32, stream);
    array b32 = astype(pair.second, float32, stream);
    a32.eval();
    b32.eval();
    sync_stream(stream);
    for (size_t i = 0; i < a32.size(); ++i) {
      CHECK_EQ(a32.data<float>()[i], b32.data<float>()[i]);
    }
  }
}

TEST_CASE("gate off keeps the per-node dispatch stream") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  std::vector<array> inputs{random::normal(Shape{32, 32}, float32),
                            random::normal(Shape{32, 32}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        array gate = in[0];
        array up = in[1];
        return std::vector<array>{gate * sigmoid(gate) * up};
      };

  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);

  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn);
  uint64_t per_node = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);

  // Default-off is byte-for-byte the pre-chain tape: same dispatch
  // count, same stream.
  CHECK_EQ(per_node, eager);
}

namespace {

std::string evaluation_error(array value) {
  try {
    value.eval();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

} // namespace

TEST_CASE("bf16 compiled tape fuses and matches eager exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::enabled);
  // The model fragment: mlx_lm compiles swiglu with shapeless=True.
  // The fused bf16 chain rounds every instruction to the storage
  // dtype, so it matches the per-node eager sequence bit for bit.
  // Compiled calls are lazy: values are compared at eval time.
  auto fn = compile([](const std::vector<array>& in) {
    return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
  });
  array a = astype(random::normal(Shape{8, 8}), bfloat16);
  array b = astype(random::normal(Shape{8, 8}), bfloat16);
  a.eval();
  b.eval();

  set_compile_mode(CompileMode::disabled);
  std::vector<array> eager = {a * sigmoid(a) * b};
  for (auto& out : eager) {
    out.eval();
  }
  sync_stream(stream);

  set_compile_mode(CompileMode::enabled);
  std::vector<array> fused_out = fn({a, b});
  for (auto& out : fused_out) {
    out.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::disabled);

  const uint16_t* eager_data = eager[0].data<uint16_t>();
  const uint16_t* fused_data = fused_out[0].data<uint16_t>();
  for (size_t index = 0; index < eager[0].size(); ++index) {
    INFO("element ", index, " eager=0x", std::hex, eager_data[index],
         " fused=0x", fused_data[index], std::dec);
    CHECK_EQ(eager_data[index], fused_data[index]);
  }
}

// The model fragment: mlx_lm compiles swiglu with shapeless=True, and a
// shapeless trace keeps the broadcast_arrays identity pairs (including the
// stop-gradient operand copies). Before identity-broadcast normalization
// that tape walked as three one-instruction chains; it must cost exactly
// one three-instruction dispatch like the non-shapeless tape does.
TEST_CASE("shapeless swiglu fragment collapses identity broadcast pairs (f32)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{4, 64}, float32),
                            random::normal(Shape{4, 64}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };

  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  CHECK_EQ(eager, 1);
  CHECK_EQ(fused, 1);
  check_compiled_matches_eager(fn, inputs, float32, stream, 0.0, true);
}

TEST_CASE("shapeless swiglu fragment collapses identity broadcast pairs (f16)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{4, 64}, float16),
                            random::normal(Shape{4, 64}, float16)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };

  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  CHECK_EQ(eager, 1);
  CHECK_EQ(fused, 1);
  check_compiled_matches_eager(fn, inputs, float16, stream, -1.0, true);
}

TEST_CASE("shapeless fragment serves new shapes with one dispatch each") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  std::vector<array> warm{random::normal(Shape{4, 64}, float32),
                          random::normal(Shape{4, 64}, float32)};
  for (auto& in : warm) {
    in.eval();
  }
  array warm_out = compiled_fn(warm)[0];
  warm_out.eval();
  sync_stream(stream);
  for (Shape shape : {Shape{2, 64}, Shape{1, 64}}) {
    std::vector<array> in{random::normal(shape, float32),
                          random::normal(shape, float32)};
    for (auto& a : in) {
      a.eval();
    }
    set_compile_mode(CompileMode::disabled);
    array want = fn(in)[0];
    want.eval();
    sync_stream(stream);
    set_compile_mode(CompileMode::enabled);
    uint64_t fused = counted_dispatches(
        [&] { return compiled_fn(in)[0]; }, 0, stream);
    set_compile_mode(CompileMode::disabled);
    array got = compiled_fn(in)[0];
    got.eval();
    sync_stream(stream);
    CHECK_EQ(fused, 1);
    array got32 = as_float32(got, stream);
    array want32 = as_float32(want, stream);
    got32.eval();
    want32.eval();
    sync_stream(stream);
    const uint32_t* got_words =
        reinterpret_cast<const uint32_t*>(got32.data<float>());
    const uint32_t* want_words =
        reinterpret_cast<const uint32_t*>(want32.data<float>());
    for (size_t index = 0; index < want32.size(); ++index) {
      INFO("shape-reuse mismatch at ", index);
      CHECK_EQ(got_words[index], want_words[index]);
    }
  }
  set_compile_mode(CompileMode::disabled);
}

TEST_CASE("broadcast identity is reclassified per eval shape") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  // Traced with row [1,64] against gate [1,64], every broadcast pair is an
  // identity at the trace shape. Serving gate [4,64] with row [1,64] makes
  // the row-side pair a REAL broadcast again: the walk must reclassify per
  // evaluation, fuse only the identity prefix, and drop the rest to the
  // per-node view path.
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };
  set_compile_mode(CompileMode::enabled);
  std::vector<array> trace_in{random::normal(Shape{1, 64}, float32),
                              random::normal(Shape{1, 64}, float32)};
  for (auto& in : trace_in) {
    in.eval();
  }
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t identity = counted_dispatches(
      [&] { return compiled_fn(trace_in)[0]; }, 2, stream);
  CHECK_EQ(identity, 1);

  std::vector<array> grown{random::normal(Shape{4, 64}, float32),
                           random::normal(Shape{1, 64}, float32)};
  for (auto& in : grown) {
    in.eval();
  }
  set_compile_mode(CompileMode::disabled);
  array want = fn(grown)[0];
  want.eval();
  sync_stream(stream);
  set_compile_mode(CompileMode::enabled);
  uint64_t mixed = counted_dispatches(
      [&] { return compiled_fn(grown)[0]; }, 0, stream);
  set_compile_mode(CompileMode::disabled);
  CHECK_EQ(mixed, 2);
  array got = compiled_fn(grown)[0];
  got.eval();
  sync_stream(stream);
  array got32 = as_float32(got, stream);
  array want32 = as_float32(want, stream);
  got32.eval();
  want32.eval();
  sync_stream(stream);
  const uint32_t* got_words =
      reinterpret_cast<const uint32_t*>(got32.data<float>());
  const uint32_t* want_words =
      reinterpret_cast<const uint32_t*>(want32.data<float>());
  for (size_t index = 0; index < want32.size(); ++index) {
    INFO("reclassified mismatch at ", index);
    CHECK_EQ(got_words[index], want_words[index]);
  }
}

TEST_CASE("identity broadcast as tape output resolves through the alias") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{4, 64}, float32),
                            random::normal(Shape{4, 64}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        array t = in[0] * sigmoid(in[0]);
        auto outs = broadcast_arrays({t, in[1]});
        return std::vector<array>{t, outs[0]};
      };
  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[1]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[1]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  // The second tape output is an identity broadcast: it resolves through
  // the alias to its source, dispatches nothing, and the fragment's one
  // chain carries the two compute nodes.
  CHECK_EQ(eager, 2);
  CHECK_EQ(fused, 1);
  check_compiled_matches_eager(fn, inputs, float32, stream, 0.0, true);
}

TEST_CASE("identity broadcast as tape output resolves through the alias") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{4, 64}, float32),
                            random::normal(Shape{4, 64}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        auto outs = broadcast_arrays({in[0], in[1]});
        return std::vector<array>{outs[0]};
      };
  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  // The tape's only node is an identity broadcast and the tape output is
  // that node itself: nothing dispatches, and the output resolves through
  // the alias to the input's buffer.
  CHECK_EQ(eager, 0);
  CHECK_EQ(fused, 0);
  check_compiled_matches_eager(fn, inputs, float32, stream, 0.0, true);
}

TEST_CASE("nonidentity broadcast keeps the per-node fallback (shapeless)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{4, 64}, float32),
                            random::normal(Shape{64}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };
  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  // The scale-side broadcast is real ([64] to [4,64]): the identity prefix
  // still fuses, the scale side keeps the per-node view, and the tail mul
  // refuses the non-contiguous leaf.
  CHECK_EQ(eager, 1);
  CHECK_EQ(fused, 2);
  check_compiled_matches_eager(fn, inputs, float32, stream, 0.0, true);
}
TEST_CASE("square row-broadcast leaf fuses and matches eager") {
  // ModLast safety is a stride property, not a shape or flags property.
  // A row scale broadcast across a SQUARE output - (1, 64) view of a
  // [64] row over (64, 64), outer stride 0, last-axis stride 1 - reads
  // flat[index % 64] correctly and must keep fusing to one eager
  // dispatch, bit-exact against eager. This is the positive twin of the
  // column refusal below: same output shape, same data_size, same
  // contiguous flag, different strides.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{64, 64}, float32),
                            random::normal(Shape{64}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };
  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  CHECK_EQ(eager, 1);
  CHECK_EQ(fused, 2);
  // Value-check the fusion-enabled EAGER output counted above against a
  // fusion-disabled reference: the dispatch pin alone does not prove the
  // fused bytes are right. Bitwise (uint32 pattern compare).
  {
    array fused_out = fn(inputs)[0];
    fused_out.eval();
    sync_stream(stream);
    setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
    array ref = fn(inputs)[0];
    ref.eval();
    sync_stream(stream);
    setenv("MLX_OMARCHY_FUSED_CHAIN", "1", 1);
    set_compile_mode(CompileMode::disabled);
    array a = as_float32(fused_out, stream);
    array b = as_float32(ref, stream);
    a.eval();
    b.eval();
    sync_stream(stream);
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(a.data<float>());
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(b.data<float>());
    for (size_t i = 0; i < a.size(); ++i) {
      INFO("fused-eager bitwise mismatch at ", i, " got=0x", std::hex,
           pa[i], " ref=0x", pb[i]);
      CHECK_EQ(pa[i], pb[i]);
    }
  }
  check_compiled_matches_eager(fn, inputs, float32, stream, -1.0, true);
}
TEST_CASE("square column-broadcast leaf refuses fusion and matches eager") {
  // (64, 1) column expanded to (64, 64) has strides (1, 0): element
  // (r, c) reads flat[r], which ModLast (flat[index % last_dim])
  // cannot express. Shape, data_size (64), and the contiguous flag
  // match the row-broadcast case exactly, so only the stride check
  // separates them - admitting the column view silently misindexed
  // every product (hardware: fused sum 1.32 vs per-node -9.23 on the
  // guard-less tree). The matcher must refuse the leaf and run the
  // tail per-node; eager and compiled must agree bit for bit.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::vector<array> inputs{random::normal(Shape{64, 64}, float32),
                            random::normal(Shape{64, 1}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };
  set_compile_mode(CompileMode::disabled);
  uint64_t eager = counted_dispatches(
      [&] { return fn(inputs)[0]; }, 1, stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  uint64_t fused = counted_dispatches(
      [&] { return compiled_fn(inputs)[0]; }, 2, stream);
  set_compile_mode(CompileMode::disabled);
  // The column leaf is refused: the identity prefix still fuses and
  // the tail mul runs per-node - two dispatches on both paths. The
  // fusion-enabled EAGER output counted above is value-checked
  // bitwise against a fusion-disabled reference.
  CHECK_EQ(eager, 2);
  CHECK_EQ(fused, 2);
  {
    array eager_out = fn(inputs)[0];
    eager_out.eval();
    sync_stream(stream);
    setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
    array ref = fn(inputs)[0];
    ref.eval();
    sync_stream(stream);
    setenv("MLX_OMARCHY_FUSED_CHAIN", "1", 1);
    set_compile_mode(CompileMode::disabled);
    array a = as_float32(eager_out, stream);
    array b = as_float32(ref, stream);
    a.eval();
    b.eval();
    sync_stream(stream);
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(a.data<float>());
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(b.data<float>());
    for (size_t i = 0; i < a.size(); ++i) {
      INFO("fused-eager bitwise mismatch at ", i, " got=0x", std::hex,
           pa[i], " ref=0x", pb[i]);
      CHECK_EQ(pa[i], pb[i]);
    }
  }
  check_compiled_matches_eager(fn, inputs, float32, stream, -1.0, true);
}

TEST_CASE("incompatible call-time shapes refuse like eager (shapeless)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        array t = in[0] * sigmoid(in[0]);
        auto outs = broadcast_arrays({t, in[1]});
        return std::vector<array>{t, outs[0]};
      };
  std::vector<array> trace_in{random::normal(Shape{4, 64}, float32),
                              random::normal(Shape{4, 64}, float32)};
  for (auto& in : trace_in) {
    in.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  for (auto& out : compiled_fn(trace_in)) {
    out.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::disabled);

  std::vector<array> bad{random::normal(Shape{4, 64}, float32),
                         random::normal(Shape{8, 64}, float32)};
  for (auto& in : bad) {
    in.eval();
  }
  sync_stream(stream);
  std::string eager_error;
  try {
    auto outs = fn(bad);
    for (auto& out : outs) {
      out.eval();
    }
  } catch (const std::exception& e) {
    eager_error = e.what();
  }
  CHECK(eager_error.find("[broadcast_shapes]") != std::string::npos);

  set_compile_mode(CompileMode::enabled);
  std::string compiled_error;
  try {
    auto outs = compiled_fn(bad);
    for (auto& out : outs) {
      out.eval();
    }
    sync_stream(stream);
  } catch (const std::exception& e) {
    compiled_error = e.what();
  }
  set_compile_mode(CompileMode::disabled);
  CHECK(compiled_error.find("[broadcast_shapes]") != std::string::npos);
  INFO("eager: ", eager_error, " | compiled: ", compiled_error);
  CHECK_EQ(eager_error, compiled_error);
}

TEST_CASE("zero-sized inputs stay correct end to end (shapeless)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [](const std::vector<array>& in) {
        return std::vector<array>{in[0] * sigmoid(in[0]) * in[1]};
      };
  std::vector<array> inputs{zeros(Shape{0, 64}, float32),
                            zeros(Shape{0, 64}, float32)};
  for (auto& in : inputs) {
    in.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn, /*shapeless=*/true);
  auto outs = compiled_fn(inputs);
  CHECK_EQ(outs[0].shape(), Shape{0, 64});
  for (auto& out : outs) {
    out.eval();
  }
  sync_stream(stream);
  set_compile_mode(CompileMode::disabled);
  array want = fn(inputs)[0];
  want.eval();
  sync_stream(stream);
  CHECK_EQ(outs[0].shape(), want.shape());
}

// DecodeFusion: eager Q4 decode GEMV groups (fused_chain.h
// GemvFusionMember, primitives.cpp dispatch_quantized_gemv_group). The
// fused dispatch must be bit-exact against the per-node path for every
// member output and every folded Add, in every dtype the kernel ships.
namespace {

struct QuantizedLinear {
  array w = zeros({1});
  array scales = zeros({1});
  array biases = zeros({1});
  array bias = zeros({1});
};

QuantizedLinear make_linear(int n, int k, Dtype dtype, const Stream& stream) {
  QuantizedLinear linear;
  // Affine quantize runs in float32 here (the GPU quantizer refuses
  // bf16 input); the packed words are dtype-free and the parameters
  // cast to the leg's dtype like a converted checkpoint.
  array w = multiply(
      random::normal(Shape{n, k}, float32, std::nullopt, stream),
      array(0.05f), stream);
  auto parts = quantize(w, 64, 4, "affine", std::nullopt, stream);
  linear.w = parts[0];
  linear.scales = astype(parts[1], dtype, stream);
  linear.biases = astype(parts[2], dtype, stream);
  linear.bias = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), dtype, stream);
  for (array* a : {&linear.w, &linear.scales, &linear.biases, &linear.bias}) {
    a->eval();
  }
  sync_stream(stream);
  return linear;
}

array project(const array& x, const QuantizedLinear& l, const Stream& s) {
  return quantized_matmul(x, l.w, l.scales, l.biases, true, 64, 4, "affine", std::nullopt, s);
}

std::vector<float> flat32(const array& value, const Stream& stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  sync_stream(stream);
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

void expect_bit_exact(const array& a, const array& b, const Stream& stream) {
  array a32 = astype(a, float32, stream);
  array b32 = astype(b, float32, stream);
  a32.eval();
  b32.eval();
  sync_stream(stream);
  parity_control::break_parity(b32);
  REQUIRE_EQ(a32.size(), b32.size());
  for (size_t i = 0; i < a32.size(); ++i) {
    INFO("mismatch at ", i);
    CHECK_EQ(a32.data<float>()[i], b32.data<float>()[i]);
  }
}

} // namespace

TEST_CASE("eager q4 decode gemv group folds q/k/v and their biases") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  for (Dtype dtype : {float16, bfloat16, float32}) {
    const int k = 896;
    auto q = make_linear(896, k, dtype, stream);
    auto kk = make_linear(128, k, dtype, stream);
    auto v = make_linear(128, k, dtype, stream);
    array x = astype(
        random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), dtype,
        stream);
    x.eval();
    sync_stream(stream);
    auto forward = [&] {
      array q_raw = project(x, q, stream);
      array k_raw = project(x, kk, stream);
      array v_raw = project(x, v, stream);
      return std::vector<array>{
          q_raw, k_raw, v_raw, add(q_raw, q.bias, stream),
          add(k_raw, kk.bias, stream), add(v_raw, v.bias, stream)};
    };

    setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
    auto baseline = forward();
    // Evaluate the three biased outputs; the raw ones ride along.
    eval({baseline[3], baseline[4], baseline[5]});
    sync_stream(stream);

    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    auto candidate = forward();
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({candidate[3], candidate[4], candidate[5]});
    sync_stream(stream);
    INFO("dtype ", dtype);
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
    for (size_t i = 0; i < baseline.size(); ++i) {
      INFO("output ", i);
      expect_bit_exact(baseline[i], candidate[i], stream);
    }
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 decode gemv group: gate/up pair and residual fold") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 896;
  auto gate = make_linear(4864, k, float16, stream);
  auto up = make_linear(4864, k, float16, stream);
  auto down = make_linear(k, 4864, float16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), float16,
      stream);
  h.eval();
  sync_stream(stream);
  // mlx-lm's block tail: gate/up share x, SwiGLU, down, residual add
  // against the tape-computed residual stream h2 (an ancestor of the
  // GEMV, so it is evaluated before the group dispatches). Per node:
  // 2 gemv + 1 swiglu + 1 gemv + 1 multiply + 1 add = 6; with the
  // SwiGLU store epilogue the gate/up dispatch stores silu(gate) * up
  // directly: gate/up+swiglu (1) + down with the residual folded (1)
  // + multiply (1) = 3.
  auto forward = [&] {
    array h2 = multiply(h, array(2.0f, float16), stream);
    array x = h2;
    array g = project(x, gate, stream);
    array u = project(x, up, stream);
    array act = multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
    array d = project(act, down, stream);
    return std::vector<array>{act, d, add(h2, d, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[2]});
  sync_stream(stream);
  uint64_t per_node = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[2]});
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(per_node, 6);
  CHECK_EQ(fused, 3);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_MULTI_F16_R2S16");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 f16 decode gemv group r2s16w2 upfront fast is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 1024;
  auto q = make_linear(512, k, float16, stream);
  auto kk = make_linear(128, k, float16, stream);
  auto v = make_linear(256, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  array bq = astype(
      random::normal(Shape{1, 1, 512}, float32, std::nullopt, stream),
      float16, stream);
  eval({x, bq});
  sync_stream(stream);
  const auto& hw = omarchy::device(0).hardware_capabilities();
  const auto& caps = omarchy::device(0).capabilities();
  const bool sg32_512 =
      (hw.subgroup_size == 32u || hw.subgroup_size_32_admitted_max_wg >= 512u) &&
      caps.max_compute_work_group_invocations >= 512u &&
      caps.max_compute_work_group_size[0] >= 512u;

  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);

  // 1. Plain <=3 members -> QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M
  {
    auto forward_plain = [&] {
      return std::vector<array>{
          project(x, q, stream), project(x, kk, stream), project(x, v, stream)};
    };
    setenv("MLX_OMARCHY_MULTI_F16_R2S16", "0", 1);
    omarchy::env_note_eval();
    auto base = forward_plain();
    eval({base[0], base[1], base[2]});
    sync_stream(stream);

    unsetenv("MLX_OMARCHY_MULTI_F16_R2S16");
    omarchy::env_note_eval();
    auto cand = forward_plain();
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({cand[0], cand[1], cand[2]});
    sync_stream(stream);
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
    if (sg32_512) {
      CHECK_EQ(
          counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(
              omarchy::ComputeKernel::QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M));
    }
    for (size_t i = 0; i < base.size(); ++i) {
      expect_bit_exact(base[i], cand[i], stream);
    }
  }

  // 2. With addend (bias/residual) -> QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast
  {
    auto forward_bias = [&] {
      return std::vector<array>{
          add(project(x, q, stream), bq, stream),
          project(x, kk, stream),
          project(x, v, stream)};
    };
    setenv("MLX_OMARCHY_MULTI_F16_R2S16", "0", 1);
    omarchy::env_note_eval();
    auto base = forward_bias();
    eval({base[0], base[1], base[2]});
    sync_stream(stream);

    unsetenv("MLX_OMARCHY_MULTI_F16_R2S16");
    omarchy::env_note_eval();
    auto cand = forward_bias();
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({cand[0], cand[1], cand[2]});
    sync_stream(stream);
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
    if (sg32_512) {
      CHECK_EQ(
          counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(
              omarchy::ComputeKernel::QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast));
    }
    for (size_t i = 0; i < base.size(); ++i) {
      expect_bit_exact(base[i], cand[i], stream);
    }
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 decode gemv swiglu epilogue folds gate/up in every 16-bit dtype") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 896;
  const int n = 512;
  for (Dtype dtype : {float16, bfloat16}) {
    auto gate = make_linear(n, k, dtype, stream);
    auto up = make_linear(n, k, dtype, stream);
    array x = astype(
        random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), dtype,
        stream);
    x.eval();
    sync_stream(stream);
    auto forward = [&] {
      array g = project(x, gate, stream);
      array u = project(x, up, stream);
      return std::vector<array>{
          g, u, multiply(multiply(g, sigmoid(g, stream), stream), u, stream)};
    };
    setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
    auto baseline = forward();
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({baseline[2]});
    sync_stream(stream);
    uint64_t per_node = counters().vk_compute_dispatches.load() - before;

    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    auto candidate = forward();
    before = counters().vk_compute_dispatches.load();
    eval({candidate[2]});
    sync_stream(stream);
    uint64_t fused = counters().vk_compute_dispatches.load() - before;
    INFO("dtype ", dtype);
    // Baseline: gate gemv + up gemv + swiglu chain. Fold: one paired
    // dispatch; a silent per-node fallback would dispatch 3.
    CHECK_EQ(per_node, 3);
    CHECK_EQ(fused, 1);
    // The folded act is bit-exact, and both projections alias its
    // buffer (their only readers were the deleted swiglu dispatch).
    expect_bit_exact(baseline[2], candidate[2], stream);
    CHECK_EQ(candidate[0].data_shared_ptr(), candidate[2].data_shared_ptr());
    CHECK_EQ(candidate[1].data_shared_ptr(), candidate[2].data_shared_ptr());
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}
TEST_CASE("eager q4 clipped GeGLU gate-up is bit-exact in one dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  struct RestoreEnv {
    std::vector<std::pair<std::string, std::optional<std::string>>> entries;
    void set(const char* name, const char* value) {
      const char* old = std::getenv(name);
      entries.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
      setenv(name, value, 1);
    }
    ~RestoreEnv() {
      for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (it->second) {
          setenv(it->first.c_str(), it->second->c_str(), 1);
        } else {
          unsetenv(it->first.c_str());
        }
      }
      omarchy::env_note_eval();
    }
  } env;
  env.set("MLX_OMARCHY_FUSED_CHAIN", "1");
  env.set("MLX_OMARCHY_FUSED_GEMV", "1");
  env.set("MLX_OMARCHY_FUSED_GEMV_SWIGLU", "1");
  env.set("MLX_OMARCHY_QMM_GEGLU_FUSION", "1");
  env.set("MLX_OMARCHY_QMM_GEGLU_CLIP", "0");
  env.set("MLX_OMARCHY_QMM_GEOM", "2x8w2");
  env.set("MLX_OMARCHY_SWIGLU_R1", "0");
  env.set("MLX_OMARCHY_QMM_FAST_ONLY", "0");
  omarchy::env_note_eval();

  constexpr int k = 896;
  constexpr int n = 512;
  // q=0, scale=0 and a one-hot input make the first group's affine
  // bias the exact GEMV readout. Drive both sides of +/-10 as well as
  // the interior so the test checks the omitted clamp, not just the fold.
  constexpr float gates[] = {
      -64.0f, -12.0f, -10.0625f, -10.0f, -9.9375f, -3.0f, -0.25f,
      0.0f, 0.25f, 3.0f, 9.9375f, 10.0f, 10.0625f, 12.0f, 64.0f};
  constexpr float values[] = {-2.0f, -0.25f, 0.125f, 2.0f};
  auto linear = [&](const auto& pattern) {
    QuantizedLinear linear;
    std::vector<float> biases(n * (k / 64), 0.0f);
    for (int row = 0; row < n; ++row) {
      biases[row * (k / 64)] = pattern[row % std::size(pattern)];
    }
    linear.w = zeros({n, k / 8}, uint32, stream);
    linear.scales = zeros({n, k / 64}, bfloat16, stream);
    linear.biases = astype(
        array(biases.data(), {n, k / 64}, float32), bfloat16, stream);
    eval({linear.w, linear.scales, linear.biases});
    return linear;
  };
  auto gate = linear(gates);
  auto up = linear(values);
  std::vector<float> input(k, 0.0f);
  input[0] = 1.0f;
  auto x = astype(array(input.data(), {1, 1, k}, float32), bfloat16, stream);
  eval({x});
  sync_stream(stream);

  auto build = [&](bool retain_gate, float cubic) {
    const auto bf = [](float value) { return array(value, bfloat16); };
    const auto g = project(x, gate, stream);
    const auto u = project(x, up, stream);
    const auto t = clip(g, bf(-10.0f), bf(10.0f), stream);
    const auto factor = add(bf(1.0f), tanh(multiply(
        bf(std::sqrt(2.0f / 3.14159265358979323846f)),
        add(t, multiply(bf(cubic), power(t, bf(3.0f), stream), stream), stream),
        stream), stream), stream);
    const auto stopped = stop_gradient(factor, stream);
    const auto activation = add(
        multiply(multiply(bf(0.5f), g, stream), stopped, stream),
        multiply(multiply(bf(0.5f), t, stream), subtract(factor, stopped, stream), stream),
        stream);
    std::vector<array> result{multiply(activation, u, stream)};
    if (retain_gate) {
      result.push_back(g);
    }
    return result;
  };
  auto run = [&](const char* flag, bool retain = false, float cubic = 0.044715f) {
    setenv("MLX_OMARCHY_QMM_GEGLU_CLIP", flag, 1);
    omarchy::env_note_eval();
    auto result = build(retain, cubic);
    const auto before = counters().vk_compute_dispatches.load();
    eval(result);
    sync_stream(stream);
    return std::make_pair(
        result, counters().vk_compute_dispatches.load() - before);
  };
  auto exact = [&](const std::vector<array>& ref, const std::vector<array>& got) {
    REQUIRE_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      expect_bit_exact(view(ref[i], uint16, stream), view(got[i], uint16, stream), stream);
    }
  };

  auto [baseline, baseline_dispatches] = run("0");
  CHECK_GT(baseline_dispatches, 1u);
  // A second identical tape exercises fold-plan instantiation, not
  // just the cold matcher. Both must avoid every intermediate store.
  for (int i = 0; i < 2; ++i) {
    auto [candidate, dispatches] = run("1");
    CHECK_EQ(dispatches, 1u);
    exact(baseline, candidate);
  }
  for (const auto& [retain, cubic] :
       {std::pair{true, 0.044715f}, std::pair{false, 0.01f}}) {
    auto [ref, off] = run("0", retain, cubic);
    auto [got, on] = run("1", retain, cubic);
    CHECK_GT(on, 1u);
    CHECK_EQ(on, off);
    exact(ref, got);
  }
}

TEST_CASE("eager q4 decode gemv swiglu epilogue env gate off keeps the chain") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 896;
  auto gate = make_linear(512, k, float16, stream);
  auto up = make_linear(512, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), float16,
      stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    array g = project(x, gate, stream);
    array u = project(x, up, stream);
    return std::vector<array>{
        g, u, multiply(multiply(g, sigmoid(g, stream), stream), u, stream)};
  };
  // Each case names the GEMV route explicitly (1, 0, unset) or turns the
  // master gate off, so the dispatch counts below measure the route the
  // case asks for on every part.
  auto run = [&](const char* gemv, const char* chain) {
    if (gemv) {
      setenv("MLX_OMARCHY_FUSED_GEMV", gemv, 1);
    } else {
      unsetenv("MLX_OMARCHY_FUSED_GEMV");
    }
    setenv("MLX_OMARCHY_FUSED_CHAIN", chain, 1);
    auto out = forward();
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({out[2]});
    sync_stream(stream);
    return std::make_pair(
        out[2], counters().vk_compute_dispatches.load() - before);
  };
  setenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU", "0", 1);
  auto [on, n_on] = run("1", "1");
  auto [off, n_off] = run("0", "1");
  auto [unset, n_unset] = run(nullptr, "1");
  auto [master_off, n_master_off] = run("1", "0");
  unsetenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  enable_fusion();
  // Gate/up group (1) plus the standalone swiglu chain (1): the fold
  // is off, so the chain dispatch exists and the projections keep
  // their own buffers.
  CHECK_EQ(n_on, 2);
  CHECK_GT(n_off, n_on);
  CHECK_GE(n_master_off, n_off);
  const std::string& dev_name =
      omarchy::get_command_encoder(stream).device().capabilities().device_name;
  omarchy::env_note_eval();
  const bool part_on = !omarchy::fused_gemv_off_default_part(dev_name) &&
      !omarchy::qmm_f16_gemv_unfused_default(dev_name);
  CHECK_EQ(n_unset, part_on ? n_on : n_off);
  expect_bit_exact(off, on, stream);
  expect_bit_exact(off, unset, stream);
  expect_bit_exact(off, master_off, stream);
}

TEST_CASE("eager q4 decode gemv group refuses an addend it has not computed") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 896;
  auto a = make_linear(256, k, float16, stream);
  auto b = make_linear(256, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), float16,
      stream);
  x.eval();
  sync_stream(stream);
  // y_b is y_a's only consumer's other operand and a member of the same
  // group: unscheduled when the group would dispatch, so the whole
  // group falls back to the per-node path (3 dispatches, same values).
  auto forward = [&] {
    array y_a = project(x, a, stream);
    array y_b = project(x, b, stream);
    return std::vector<array>{y_b, add(y_a, y_b, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  auto baseline = forward();
  eval({baseline[1]});
  sync_stream(stream);
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  auto candidate = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({candidate[1]});
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 3);
  expect_bit_exact(baseline[0], candidate[0], stream);
  expect_bit_exact(baseline[1], candidate[1], stream);
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}
// MLX_OMARCHY_QMM_VEC_Q4_WORD=0 is a documented switch. The out-gate prologue
// fold used to be adopted at plan time without consulting it, while the group
// dispatch refuses every group when the Q4 word path is off, so the first
// decode step threw "out-gate prologue group refused after fold adoption".
// With the switch off, the fold must not be adopted and the product must
// evaluate on the per-node path, bit-exact with the unfused run.
TEST_CASE("eager q4 out-gate prologue with the Q4 word path off keeps the per-node product") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
  if (!(caps.storage_buffer_16bit_access && caps.shader_int16 &&
        caps.subgroup_size == 32u &&
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u)) {
    skip("the out-gate prologue needs bf16 storage and 32-lane subgroup arithmetic");
    return;
  }
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  setenv("MLX_OMARCHY_QMM_VEC_Q4_WORD", "0", 1);
  setenv("MLX_OMARCHY_OUTGATE_FOLD", "1", 1);
  const int k = 2048;
  auto o_proj = make_linear(2048, k, bfloat16, stream);
  array gate = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), bfloat16,
      stream);
  array out = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream), bfloat16,
      stream);
  eval({gate, out});
  sync_stream(stream);
  auto forward = [&] {
    return project(multiply(sigmoid(gate, stream), out, stream), o_proj, stream);
  };

  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  array baseline = forward();
  baseline.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  array candidate = forward();
  CHECK_NOTHROW(candidate.eval());
  sync_stream(stream);
  expect_bit_exact(baseline, candidate, stream);

  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_OUTGATE_FOLD");
  unsetenv("MLX_OMARCHY_QMM_VEC_Q4_WORD");
}

TEST_CASE("eager dense bf16 decode gemv groups qkv and gate up") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!dense_group_available(stream)) {
    skip("dense grouped bf16 GEMV requires a 32-lane shuffle subgroup.");
    return;
  }
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 896;
  auto weight = [&](int n) {
    array w = astype(
        random::normal(Shape{n, k}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    w.eval();
    return transpose(w, {1, 0}, stream);
  };
  array q = weight(896);
  array key = weight(128);
  array value = weight(128);
  array gate = weight(4864);
  array up = weight(4864);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  eval({q, key, value, gate, up, x});
  sync_stream(stream);

  auto qkv = [&] {
    return std::vector<array>{
        matmul(x, q, stream),
        matmul(x, key, stream),
        matmul(x, value, stream)};
  };
  auto gate_up = [&] {
    return std::vector<array>{matmul(x, gate, stream), matmul(x, up, stream)};
  };
  auto run = [&](const std::function<std::vector<array>()>& forward,
                 uint64_t expected_per_node) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
    auto baseline = forward();
    uint64_t before = counters().vk_compute_dispatches.load();
    eval(baseline);
    sync_stream(stream);
    CHECK_EQ(
        counters().vk_compute_dispatches.load() - before,
        expected_per_node);

    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    auto candidate = forward();
    before = counters().vk_compute_dispatches.load();
    eval(candidate);
    sync_stream(stream);
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
    REQUIRE_EQ(baseline.size(), candidate.size());
    for (size_t i = 0; i < baseline.size(); ++i) {
      expect_bit_exact(baseline[i], candidate[i], stream);
    }
  };

  run(qkv, 3);
  run(gate_up, 2);
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager dense bf16 decode gemv rejects a partial row group") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!dense_group_available(stream)) {
    skip("dense grouped bf16 GEMV requires a 32-lane shuffle subgroup.");
    return;
  }
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  constexpr int k = 896;
  auto weight = [&] {
    array w = astype(
        random::normal(Shape{130, k}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    w.eval();
    return transpose(w, {1, 0}, stream);
  };
  array a = weight();
  array b = weight();
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  eval({a, b, x});
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{matmul(x, a, stream), matmul(x, b, stream)};
  };

  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  auto baseline = forward();
  eval(baseline);
  sync_stream(stream);
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  auto candidate = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval(candidate);
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 2);
  for (size_t i = 0; i < baseline.size(); ++i) {
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}


// Multi-token (verify / small-batch) q4 GEMV groups: the token dimension
// rides inside the k walk of the multi-weight column (QMM_VEC_TOKENS).
// The invariant is PER-ROW bit-identity: each row of the (M, n) output
// and of every folded Add must equal the same row computed alone at
// M = 1 through the single-row fused route.
namespace {

struct TokenGroupModel {
  QuantizedLinear q;
  QuantizedLinear k;
  QuantizedLinear v;
};

TokenGroupModel make_token_model(int n_qkv, int k, Dtype dtype, const Stream& s) {
  return TokenGroupModel{
      make_linear(n_qkv, k, dtype, s),
      make_linear(n_qkv, k, dtype, s),
      make_linear(n_qkv, k, dtype, s)};
}

} // namespace

TEST_CASE("token-multi q4 gemv group is per-row bit-identical to the single-row route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // (k, n_qkv, n_down) covers the qmv_fast tile (k%512==0), the single
  // word tile, and an n past the 8-column guard.
  int formed_cells = 0;
  for (auto [k, n_qkv] : {std::pair<int, int>{896, 512}, {448, 130}}) {
    for (int tokens : {2, 3, 4, 5, 8, 9, 12, 16}) {
      auto model = make_token_model(n_qkv, k, bfloat16, stream);
      array x = astype(
          random::normal(Shape{tokens, k}, float32, std::nullopt, stream),
          bfloat16,
          stream);
      array residual = astype(
          random::normal(Shape{tokens, n_qkv}, float32, std::nullopt, stream),
          bfloat16,
          stream);
      eval({x, residual});
      sync_stream(stream);
      auto forward = [&](const array& xin, const array& rin) {
        array q_raw = project(xin, model.q, stream);
        array v_raw = project(xin, model.v, stream);
        array qkv_bias = add(q_raw, model.q.bias, stream);
        array attn_residual = add(rin, v_raw, stream);
        return std::vector<array>{qkv_bias, attn_residual};
      };

      // Baseline: each token row alone through the single-row route.
      setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
      setenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "0", 1);
      std::vector<array> baselines;
      for (int m = 0; m < tokens; ++m) {
        // Contiguous offset-0 copies: a strided slice would ride its
        // buffer offset into the single-row route and stop testing the
        // per-row contract.
        array x_row = astype(
            slice(x, {m, 0}, {m + 1, k}, stream), bfloat16, stream);
        array r_row = astype(
            slice(residual, {m, 0}, {m + 1, residual.shape(1)}, stream),
            bfloat16,
            stream);
        eval({x_row, r_row});
        sync_stream(stream);
        auto row_out = forward(x_row, r_row);
        baselines.push_back(row_out[0]);
        baselines.push_back(row_out[1]);
      }
      eval(baselines);
      sync_stream(stream);

      // Candidate: one multi-row forward through the token route.
      // Self-consistency probe: two evaluations of the same graph must
      // agree bit for bit (isolates kernel nondeterminism from a wrong
      // chain).
      setenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "1", 1);
      auto candidate = forward(x, residual);
      eval(candidate);
      sync_stream(stream);
      auto candidate_again = forward(x, residual);
      eval(candidate_again);
      sync_stream(stream);
      {
        std::vector<float> a = flat32(candidate[0], stream);
        std::vector<float> b = flat32(candidate_again[0], stream);
        for (size_t i = 0; i < a.size(); ++i) {
          if (a[i] != b[i]) {
            INFO("CANDIDATE NONDETERMINISTIC at ", i, ": ", a[i], " vs ", b[i]);
            CHECK_EQ(a[i], b[i]);
          }
        }
      }
      {
        std::vector<float> a = flat32(candidate[1], stream);
        std::vector<float> b = flat32(candidate_again[1], stream);
        for (size_t i = 0; i < a.size(); ++i) {
          if (a[i] != b[i]) {
            INFO("CANDIDATE2 NONDETERMINISTIC at ", i, ": ", a[i], " vs ", b[i]);
            CHECK_EQ(a[i], b[i]);
          }
        }
      }
      auto candidate3 = forward(x, residual);
      uint64_t before = counters().vk_compute_dispatches.load();
      eval(candidate3);
      sync_stream(stream);
      uint64_t dispatches = counters().vk_compute_dispatches.load() - before;
      candidate = candidate3;
      // The token route serves rows 2..8 (dispatch_quantized_gemv_group
      // refuses more). It plans without epilogues, so a formed group is one
      // dispatch plus the two eager Adds. Anything above that is the
      // composed route: cast + matmul pairs on a cooperative-matrix device,
      // two FMA matmuls plus the Adds (4) where the matmul reads bf16
      // directly. The composed matmul accumulates in its own order, so a
      // per-row bit-identity claim against the single-row GEMV does not
      // apply to it, and comparing it flakes on 1-ulp rounding. Skip those
      // cells instead of misreporting them.
      constexpr uint64_t kFormedGroupDispatches = 3u;
      if (tokens > 8 || dispatches > kFormedGroupDispatches) {
        MESSAGE("SKIPPING cell: gemv group did not form (tokens=", tokens,
                " dispatches=", dispatches, ")");
        unsetenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI");
        continue;
      }
      INFO("k ", k, " n_qkv ", n_qkv, " tokens ", tokens);
      CHECK_LE(dispatches, kFormedGroupDispatches);
      ++formed_cells;
      for (int m = 0; m < tokens; ++m) {
        array cand0 = slice(candidate[0], {m, 0}, {m + 1, candidate[0].shape(1)}, stream);
        array cand1 = slice(candidate[1], {m, 0}, {m + 1, candidate[1].shape(1)}, stream);
        INFO("row ", m);
        expect_bit_exact(baselines[2 * m], cand0, stream);
        expect_bit_exact(baselines[2 * m + 1], cand1, stream);
      }
      unsetenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI");
    }
  }
  {
    // A run that skips every cell proves nothing, so the token group must
    // form on the parts where its per-row bit identity was measured (G16S).
    // Other subgroup-32 parts report the count until their own runs exist.
    const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
    if (caps.subgroup_size == 32u &&
        (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u) {
      if (caps.device_name.find("G16S") != std::string::npos) {
        CHECK_GT(formed_cells, 0);
      } else {
        MESSAGE("token group formed in ", formed_cells, " cells");
      }
    }
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("token-multi q4 gemv kill switch restores the single-row fence") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 896;
  auto model = make_token_model(256, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{4, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  eval({x});
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        add(project(x, model.q, stream), model.q.bias, stream)};
  };

  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  auto baseline = forward();
  eval(baseline);
  sync_stream(stream);

  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  setenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "0", 1);
  auto composed = forward();
  eval(composed);
  sync_stream(stream);

  setenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "1", 1);
  auto candidate = forward();
  eval(candidate);
  sync_stream(stream);

  setenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "0", 1);
  auto switched = forward();
  eval(switched);
  sync_stream(stream);

  expect_bit_exact(baseline[0], candidate[0], stream);
  expect_bit_exact(baseline[0], composed[0], stream);
  expect_bit_exact(composed[0], switched[0], stream);
  unsetenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("fused gemv default: the part rule") {
  CHECK(omarchy::fused_gemv_off_default_part("Apple M4 (G16G B1)"));
  CHECK(omarchy::fused_gemv_off_default_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::fused_gemv_off_default_part(
      "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
  CHECK_FALSE(omarchy::fused_gemv_off_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::fused_gemv_off_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::fused_gemv_off_default_part(""));
  // BMG also keeps the epilogue-only route off: on ANV the residual-norm
  // epilogue's ticket costs more than the composed fallback (measured
  // 35.3 vs 44.6 tok/s on Qwen3.8-9B ctx512).
  CHECK(omarchy::gemv_epilogue_only_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gemv_epilogue_only_part(
      "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
}

TEST_CASE("norm apple default: the part rule") {
  CHECK(omarchy::norm_apple_off_default_part(
      "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
  CHECK_FALSE(omarchy::norm_apple_off_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::norm_apple_off_default_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::norm_apple_off_default_part(""));
}

TEST_CASE("sdpa online rope default: G13G is off") {
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS");
  CHECK_EQ(omarchy::sdpa_online_rope_max_keys("Apple M1 (G13G B1)", 128, false), 0u);
  CHECK_EQ(omarchy::sdpa_online_rope_max_keys("Apple M1 (G13G B1)", 256, true), 0u);
  CHECK(omarchy::sdpa_online_rope_max_keys("Apple M1 Max (G13C C0)", 128, false) != 0u);
  CHECK(omarchy::sdpa_online_rope_max_keys("Apple M2 Max (G14C B1)", 128, false) != 0u);
  CHECK(omarchy::sdpa_online_rope_max_keys("Apple M6 (G18G B1)", 128, false) != 0u);
  CHECK_EQ(omarchy::sdpa_online_rope_max_keys("Apple M4 Pro (G16S B1)", 128, false), 0u);
  CHECK_EQ(omarchy::sdpa_online_rope_max_keys("Apple M4 Pro (G16S B1)", 256, false), 767u);
  CHECK_EQ(omarchy::sdpa_online_rope_max_keys("Apple M4 Pro (G16S B1)", 256, true), 768u);
  CHECK_FALSE(omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 128));
}

TEST_CASE("sdpa out-transpose default: G13G is off") {
  CHECK_FALSE(omarchy::sdpa_transpose_default("Apple M1 (G13G B1)"));
  CHECK(omarchy::sdpa_transpose_default("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::sdpa_transpose_default("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::sdpa_transpose_default("Apple M6 (G18G B1)"));
  CHECK(omarchy::sdpa_transpose_default("NVIDIA GeForce RTX 5060 Ti"));
}

TEST_CASE("sdpa kv coherent: G13G only") {
  unsetenv("MLX_OMARCHY_SDPA_KV_COHERENT");
  CHECK(omarchy::sdpa_kv_coherent_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::sdpa_kv_coherent_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::sdpa_kv_coherent_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::sdpa_kv_coherent_part("Apple M6 (G18G B1)"));
  CHECK_FALSE(omarchy::sdpa_kv_coherent_part(""));
}

TEST_CASE("gemv epilogue-only route: the part rule") {
  CHECK(omarchy::gemv_epilogue_only_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::gemv_epilogue_only_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::gemv_epilogue_only_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gemv_epilogue_only_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::gemv_epilogue_only_part(""));
}

TEST_CASE("gemv balanced QKV route: part and width guards") {
  CHECK(omarchy::gemv_balanced_qkv_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_part(""));

  CHECK(omarchy::gemv_balanced_qkv_widths_ok({4096, 1024, 1024}));
  CHECK(omarchy::gemv_balanced_qkv_widths_ok({4096, 512, 512}));
  CHECK(omarchy::gemv_balanced_qkv_widths_ok({8192, 1024, 1024}));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_widths_ok({6144, 2048, 16, 16}));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_widths_ok({8192, 4096, 32, 32}));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_widths_ok({9728, 9728}));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_widths_ok({4096, 256, 256}));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_widths_ok({8192, 512, 512}));
}

TEST_CASE("gemv balanced pair route: width guard") {
  // MLP gate/up pairs (equal widths).
  CHECK(omarchy::gemv_balanced_pair_widths_ok(6144, 6144));
  CHECK(omarchy::gemv_balanced_pair_widths_ok(9728, 9728));
  CHECK(omarchy::gemv_balanced_pair_widths_ok(12288, 12288));
  // Split-pair GDN in_proj: [6144, 2048] + [16, 16].
  CHECK(omarchy::gemv_balanced_pair_widths_ok(6144, 2048));
  CHECK(omarchy::gemv_balanced_pair_widths_ok(16, 16));
  CHECK(omarchy::gemv_balanced_pair_widths_ok(8192, 2048));
  // Pairs beyond the 4:1 ratio stay per-node.
  CHECK_FALSE(omarchy::gemv_balanced_pair_widths_ok(6144, 16));
  CHECK_FALSE(omarchy::gemv_balanced_pair_widths_ok(4096, 512));
  CHECK_FALSE(omarchy::gemv_balanced_pair_widths_ok(4096, 1023));
  CHECK_FALSE(omarchy::gemv_balanced_pair_widths_ok(0, 16));
  CHECK_FALSE(omarchy::gemv_balanced_pair_widths_ok(-1, 16));
}

TEST_CASE("eager q4 decode gemv split pairs: width-ordered interleaved window") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 2048;
  // GDN in_proj window in observed tape order [2048, 16, 16, 6144]:
  // stride-2 pairing on tape order probes (2048,16) and (16,6144), both
  // outside the 4:1 width ratio, so without width ordering the window
  // stays on the per-node path even though balanced pairs exist.
  auto in_proj = make_linear(2048, k, bfloat16, stream);
  auto a_proj = make_linear(16, k, bfloat16, stream);
  auto b_proj = make_linear(16, k, bfloat16, stream);
  auto out_proj = make_linear(6144, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        project(x, in_proj, stream),
        project(x, a_proj, stream),
        project(x, b_proj, stream),
        project(x, out_proj, stream)};
  };
  // Pin the epilogue-only route: multi-member fused GEMV off, balanced
  // pairs on — the combination G14C resolves by default.
  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  setenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV", "1", 1);
  setenv("MLX_OMARCHY_GEMV_BALANCED_QKV", "0", 1);
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2], baseline[3]});
  sync_stream(stream);
  uint64_t per_node = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_GEMV_BALANCED_QKV", "1", 1);
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2], candidate[3]});
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(per_node, 4);
  // Width ordering recovers [6144,2048] + [16,16]: two paired dispatches.
  CHECK_EQ(fused, 2);
  // Reordering changes planning only: each output stays bit-exact against
  // its own per-node projection.
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV");
  unsetenv("MLX_OMARCHY_GEMV_BALANCED_QKV");
}

TEST_CASE("qmm residual norm default: shape, device capabilities and overrides") {
  const char* names[] = {
      "MLX_OMARCHY_FUSED_CHAIN", "MLX_OMARCHY_QMM_RESIDUAL_NORM"};
  std::vector<std::optional<std::string>> saved;
  for (const char* var : names) {
    const char* v = std::getenv(var);
    saved.push_back(v ? std::optional<std::string>(v) : std::nullopt);
    unsetenv(var);
  }
  omarchy::CapabilityReport caps;
  caps.device_name = "Unlisted Vulkan GPU";
  caps.subgroup_size = 32;
  caps.subgroup_operations = VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  caps.max_compute_work_group_invocations = 512;
  caps.max_compute_work_group_size[0] = 512;
  CHECK(omarchy::qmm_residual_norm_enabled(caps, 256, false));
  CHECK(omarchy::qmm_residual_norm_enabled(caps, 2048, false));
  CHECK(omarchy::qmm_residual_norm_enabled(caps, 2560, false));
  CHECK(omarchy::qmm_residual_norm_enabled(caps, 4096, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 0, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 1024, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 4095, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 4097, false));

  auto dgpu_caps = caps;
  dgpu_caps.device_name = "NVIDIA GeForce RTX 5060 Ti";
  CHECK(omarchy::qmm_residual_norm_enabled(dgpu_caps, 2560, false));
  // 1024 is a measured G13C-only width (fast_norm halving-tree epilogue,
  // params bit 26): every other part keeps the standalone norm dispatch.
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(dgpu_caps, 1024, false));

  auto apple = caps;
  apple.unified_memory = true;
  apple.device_name = "Apple M1 (G13G)";
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2560, false));
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2048, false));
  apple.device_name = "Apple M1 Max (G13C)";
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2560, false));
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 1024, false));
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 1024, true));
  apple.device_name = "Apple M2 Max (G14C B1)";
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2560, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(apple, 1024, false));
  apple.device_name = "Apple M4 Pro (G16S B1)";
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2560, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(apple, 1024, false));
  // G18G (Apple M6): 2560 fold is bit-exact via the R2S8W2Vec mirror
  // epilogue (256x10 tree matches FastRmsNormAppleBF16; fast variants do
  // not). 1024 stays a measured G13C-only width on G18G too.
  apple.device_name = "Apple M6 (G18G B1)";
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2560, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(apple, 1024, false));
  // 2304 (Inkling-2-Mini hidden) is a measured G17C-only width
  // (w7C verification set); every other part keeps the standalone norm.
  apple.device_name = "Apple M5 Max (G17C B1)";
  CHECK(omarchy::qmm_residual_norm_enabled(apple, 2304, false));
  apple.device_name = "Apple M2 Max (G14C B1)";
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(apple, 2304, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 2304, false));

  auto g13g_caps = caps;
  g13g_caps.unified_memory = true;
  g13g_caps.device_name = "Apple M1 (G13G B1)";
  CHECK(omarchy::qmm_residual_norm_enabled(g13g_caps, 2560, false));
  CHECK(omarchy::qmm_residual_norm_enabled(g13g_caps, 2048, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(g13g_caps, 1024, false));

  auto limited = caps;
  limited.device_name = "Apple M2 Max (G14C B1)";
  limited.subgroup_size = 16;
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(limited, 4096, false));
  // A subgroup-64 device admits the same 32-lane kernels only through the
  // requiredSubgroupSize = 32 pin (DEC-18).
  auto sg64 = caps;
  sg64.device_name = "AMD Radeon RX 9070";
  sg64.subgroup_size = 64;
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(sg64, 2048, false));
  sg64.subgroup_size_32_wide_admitted = true;
  CHECK(omarchy::qmm_residual_norm_enabled(sg64, 2048, false));
  limited.subgroup_size = 32;
  limited.subgroup_operations = 0;
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(limited, 4096, false));
  limited.subgroup_operations = caps.subgroup_operations;
  limited.max_compute_work_group_invocations = 256;
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(limited, 4096, false));
  CHECK(omarchy::qmm_residual_norm_enabled(limited, 4096, true));
  limited.max_compute_work_group_size[0] = 255;
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(limited, 4096, true));

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::qmm_residual_norm_enabled(caps, 2560, false));
  CHECK(omarchy::qmm_residual_norm_enabled(g13g_caps, 2560, false));
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(limited, 2048, true));

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 4096, false));

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::qmm_residual_norm_enabled(caps, 4096, false));

  for (size_t i = 0; i < saved.size(); ++i) {
    if (saved[i]) {
      setenv(names[i], saved[i]->c_str(), 1);
    } else {
      unsetenv(names[i]);
    }
  }
  omarchy::env_note_eval();
}

TEST_CASE("f16 resnorm epilogue pins 32-lane subgroups on non-32-native drivers") {
  using mlx::core::omarchy::ComputeKernel;
  using mlx::core::omarchy::kernel_subgroup32_workgroup;
  // The epilogue stages 256 threads as 8 x 32-lane slots; without the
  // table entry create_pipeline keeps the device default on drivers
  // whose native subgroup size is not 32.
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmVecQ4ResNormF16R2S8) == 256u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmVecQ4ResNormBF16R2S8W2) == 256u);
  // Every blocked G13C HD=128 online-rope SDPA variant runs 32 x 32-lane
  // subgroups (1024 lanes); missing B6/B8 previously left them unpinned at
  // wave64 on RADV.
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13C) == 1024u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4) == 1024u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB6) == 1024u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8) == 1024u);
  CHECK(kernel_subgroup32_workgroup(
            ComputeKernel::QmmVecQ4WordSubgroupF16R2S32W2) == 1024u);
}

TEST_CASE("eager q4 decode gemv residual+norm fold f16 at width 3072") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // f16 tape at Llama-3.2-3B hidden width: the fold rides
  // QmmVecQ4ResNormF16R2S8 and its epilogue mirrors the FastTrioNormF16 /
  // FastRmsNormF16 256-thread shared tree (params bit 26). Fold on vs off
  // must stay bit-exact and collapse qmm + residual-add + norm into one
  // dispatch.
  const int k = 3072;
  const int n = 3072;
  auto down = make_linear(n, k, float16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      float16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), float16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-5f, stream)};
  };
  const bool fold_admits = omarchy::qmm_residual_norm_enabled(
      omarchy::device().capabilities(), n, false);

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t per_node = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;

  if (fold_admits) {
    CHECK_EQ(per_node, 2);
    CHECK_EQ(fused, 1);
  } else {
    CHECK_EQ(fused, per_node);
  }
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv residual+norm fold at width 1024") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // 1024 is not an Apple-admitted norm width, so the fold takes the
  // fast_norm-mirroring epilogue (params bit 26) instead of the Apple
  // reduction tree. Fold on vs off must stay bit-exact and collapse the
  // qmm + residual-add + standalone-norm triple into one dispatch.
  const int k = 896;
  const int n = 1024;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      bfloat16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), bfloat16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-6f, stream)};
  };
  const bool fold_admits = omarchy::qmm_residual_norm_enabled(
      omarchy::device().capabilities(), n, false);

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t per_node = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;

  // Composed is 2 dispatches: the residual add already rides the
  // group's add epilogue, so the baseline is group + standalone norm.
  if (fold_admits) {
    CHECK_EQ(per_node, 2);
    CHECK_EQ(fused, 1);
  } else {
    CHECK_EQ(fused, per_node);
  }
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv group r2s19 fast3w sibling is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The 608-thread (38 cols/WG) R2S19 sibling of the 256-thread
  // R2S8W2Fast3w pick shares the UPFIFO + MULTI_3W code path and each
  // column's in-slot reduction tree, so the two workgroup widths must
  // produce identical bits. Env pins the 2x8w2 geometry, the non-upfront
  // base and the fast-tile upgrade so both arms resolve deterministically
  // on any subgroup-32 part that admits 608-lane workgroups.
  const int k = 1024;
  auto q = make_linear(512, k, bfloat16, stream);
  auto kk = make_linear(128, k, bfloat16, stream);
  auto v = make_linear(256, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        project(x, q, stream), project(x, kk, stream),
        project(x, v, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  setenv("MLX_OMARCHY_QMM_GEOM", "2x8w2", 1);
  setenv("MLX_OMARCHY_Q4_UPFRONT", "0", 1);
  setenv("MLX_OMARCHY_QMM_FAST_ONLY", "1", 1);

  setenv("MLX_OMARCHY_MULTI_3W_R2S19", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_MULTI_3W_R2S19", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  uint64_t s19_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(s19_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_MULTI_3W_R2S19");
  unsetenv("MLX_OMARCHY_QMM_FAST_ONLY");
  unsetenv("MLX_OMARCHY_Q4_UPFRONT");
  unsetenv("MLX_OMARCHY_QMM_GEOM");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 decode gemv group r1s8 fast3w sibling is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The 256-thread (8 cols/WG) R1 sibling of the 256-thread
  // R2S8W2Fast3w pick shares the UPFIFO + MULTI_3W code path and each
  // column's in-slot reduction tree, so the two row depths must
  // produce identical bits. Env pins the 2x8w2 geometry, the
  // non-upfront base and the fast-tile upgrade so both arms resolve
  // deterministically on any subgroup-32 part.
  const int k = 1024;
  auto q = make_linear(512, k, bfloat16, stream);
  auto kk = make_linear(128, k, bfloat16, stream);
  auto v = make_linear(256, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        project(x, q, stream), project(x, kk, stream),
        project(x, v, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  setenv("MLX_OMARCHY_QMM_GEOM", "2x8w2", 1);
  setenv("MLX_OMARCHY_Q4_UPFRONT", "0", 1);
  setenv("MLX_OMARCHY_QMM_FAST_ONLY", "1", 1);

  setenv("MLX_OMARCHY_MULTI_3W_R1S8", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_MULTI_3W_R1S8", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  uint64_t r1_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(r1_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_MULTI_3W_R1S8");
  unsetenv("MLX_OMARCHY_QMM_FAST_ONLY");
  unsetenv("MLX_OMARCHY_Q4_UPFRONT");
  unsetenv("MLX_OMARCHY_QMM_GEOM");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 decode gemv group r2s4 fast3w sibling is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The 128-thread (4 cols/WG) R2 sibling of the 256-thread
  // R2S8W2Fast3w pick shares the UPFIFO + MULTI_3W code path and each
  // column's in-slot reduction tree, so the two workgroup widths must
  // produce identical bits. Env pins the 2x8w2 geometry, the
  // non-upfront base and the fast-tile upgrade so both arms resolve
  // deterministically on any subgroup-32 part.
  const int k = 1024;
  auto q = make_linear(512, k, bfloat16, stream);
  auto kk = make_linear(128, k, bfloat16, stream);
  auto v = make_linear(256, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        project(x, q, stream), project(x, kk, stream),
        project(x, v, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  setenv("MLX_OMARCHY_QMM_GEOM", "2x8w2", 1);
  setenv("MLX_OMARCHY_Q4_UPFRONT", "0", 1);
  setenv("MLX_OMARCHY_QMM_FAST_ONLY", "1", 1);

  setenv("MLX_OMARCHY_MULTI_3W_R2S4", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_MULTI_3W_R2S4", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  uint64_t s4_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(s4_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_MULTI_3W_R2S4");
  unsetenv("MLX_OMARCHY_QMM_FAST_ONLY");
  unsetenv("MLX_OMARCHY_Q4_UPFRONT");
  unsetenv("MLX_OMARCHY_QMM_GEOM");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 f16 decode gemv group r2s4w2 sibling is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The f16 W2 multi sibling (uvec2 paired-word weight loads) keeps the
  // plain F16 kernel's per-lane strided accumulation order, so the two
  // picks must produce identical bits. The default-on arm is the
  // kill-switch baseline: both resolve on any subgroup-32 part.
  const int k = 1024;
  auto q = make_linear(512, k, float16, stream);
  auto kk = make_linear(128, k, float16, stream);
  auto v = make_linear(256, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        project(x, q, stream), project(x, kk, stream),
        project(x, v, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);

  setenv("MLX_OMARCHY_MULTI_F16_R2S4W2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_MULTI_F16_R2S4W2", "1", 1);
  setenv("MLX_OMARCHY_MULTI_F16_R2S8W2", "0", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  uint64_t w2_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(w2_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_MULTI_F16_R2S4W2");
  unsetenv("MLX_OMARCHY_MULTI_F16_R2S8W2");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 f16 decode gemv group r2s8w2 sibling is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The f16 R2S8W2 multi sibling doubles the slot count to 16 columns per
  // 256-lane workgroup while keeping each column's lane-strided
  // accumulation chain; the pick must produce bits identical to the
  // R2S4W2 arm. The default-on arm is the kill-switch baseline: both
  // resolve on any part that admits a 256-lane subgroup-32 pin.
  const int k = 1024;
  auto q = make_linear(512, k, float16, stream);
  auto kk = make_linear(128, k, float16, stream);
  auto v = make_linear(256, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    return std::vector<array>{
        project(x, q, stream), project(x, kk, stream),
        project(x, v, stream)};
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  setenv("MLX_OMARCHY_MULTI_F16_R2S16", "0", 1);

  setenv("MLX_OMARCHY_MULTI_F16_R2S8W2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  unsetenv("MLX_OMARCHY_MULTI_F16_R2S8W2");
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  uint64_t w2_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(w2_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 f16 decode swiglu r2s16w2 fast is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 1024;
  const int n = 512;
  auto gate_w = make_linear(n, k, float16, stream);
  auto up_w = make_linear(n, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    array g = project(x, gate_w, stream);
    array u = project(x, up_w, stream);
    return multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
  };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);

  setenv("MLX_OMARCHY_SWIGLU_F16", "0", 1);
  omarchy::env_note_eval();
  array base = forward();
  base.eval();
  sync_stream(stream);

  unsetenv("MLX_OMARCHY_SWIGLU_F16");
  omarchy::env_note_eval();
  array cand = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  cand.eval();
  sync_stream(stream);
  uint64_t cand_disps = counters().vk_compute_dispatches.load() - before;
  int64_t cand_kernel = counters().last_dispatched_kernel.load();

  const auto& hw = omarchy::device(0).hardware_capabilities();
  const auto& caps = omarchy::device(0).capabilities();
  const bool sg32_512 =
      (hw.subgroup_size == 32u || hw.subgroup_size_32_admitted_max_wg >= 512u) &&
      caps.max_compute_work_group_invocations >= 512u &&
      caps.max_compute_work_group_size[0] >= 512u;
  CHECK_EQ(cand_disps, 1);
  if (sg32_512) {
    CHECK_EQ(
        cand_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4SwigluF16R2S16W2Fast));
  }
  expect_bit_exact(base, cand, stream);
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 f16 decode gemv word r2s32w2 is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int k = 512;
  const int n = 65536;
  auto w = make_linear(n, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] { return project(x, w, stream); };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);

  setenv("MLX_OMARCHY_LM_R2S32", "0", 1);
  omarchy::env_note_eval();
  array base = forward();
  base.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_LM_R2S32", "1", 1);
  omarchy::env_note_eval();
  array cand = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  cand.eval();
  sync_stream(stream);
  uint64_t cand_disps = counters().vk_compute_dispatches.load() - before;
  int64_t cand_kernel = counters().last_dispatched_kernel.load();

  const auto& hw = omarchy::device(0).hardware_capabilities();
  const auto& caps = omarchy::device(0).capabilities();
  const bool sg32_1024 =
      (hw.subgroup_size == 32u || hw.subgroup_size_32_admitted_max_wg >= 1024u) &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u;
  CHECK_EQ(cand_disps, 1);
  if (sg32_1024) {
    CHECK_EQ(
        cand_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupF16R2S32W2));
  }
  expect_bit_exact(base, cand, stream);
  unsetenv("MLX_OMARCHY_LM_R2S32");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 f16 decode gemv word r2s4w2 sibling is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The f16 W2 single-weight sibling (uvec2 paired-word weight loads)
  // keeps the plain F16 kernel's per-lane strided accumulation order, so
  // the two picks must produce identical bits. The default-on arm is the
  // kill-switch baseline: both resolve on any subgroup-32 part.
  const int k = 1024;
  auto w = make_linear(512, k, float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      float16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] { return project(x, w, stream); };
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);

  setenv("MLX_OMARCHY_WORD_F16_R2S4W2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_WORD_F16_R2S4W2", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate});
  sync_stream(stream);
  uint64_t w2_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(w2_dispatches, 1);
  INFO("output 0");
  expect_bit_exact(baseline, candidate, stream);
  unsetenv("MLX_OMARCHY_WORD_F16_R2S4W2");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("eager q4 decode gemv word r2s8w2 pipelined p2 variant is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_W2_PIPE build of the 256-lane plain-W2 R2S8W2 fast word tile
  // (QmmVecQ4WordSubgroupBF16R2S8W2FastP2) primes iteration 0's loads
  // then issues iteration wi_+1's weight/scale/bias/x loads before wi_'s
  // fma block - identical accumulation order as the serial fast-tile
  // loop; only load issue timing moves. Env pins hold the pick on the
  // serial R2S8W2 build (the BMG decode route: fast-only and word-R2S4
  // both vetoed) so the P2 arm upgrades exactly that kernel; the veto
  // (P2=0) selects the serial-load variant.
  const int k = 2560;
  const int n = 2560;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  sync_stream(stream);
  auto forward = [&] { return project(h, down, stream); };
  setenv("MLX_OMARCHY_QMM_GEOM", "2x8w2", 1);
  setenv("MLX_OMARCHY_QMM_FAST_ONLY", "0", 1);
  setenv("MLX_OMARCHY_WORD_R2S4", "0", 1);

  setenv("MLX_OMARCHY_WORD_R2S8W2_P2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  uint64_t serial_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t serial_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_WORD_R2S8W2_P2", "1", 1);
  omarchy::env_note_eval();
  // Drop the serial arm's cached plan: a cache hit re-instantiates the
  // prior arm's dispatch instead of planning this arm's own pick.
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  INFO("output 0");
  expect_bit_exact(baseline, candidate, stream);
  // The baseline arm's own dispatch is the admission probe: when it
  // dispatched the plain R2S8W2 word tile, this runner admits the
  // geometry and the P2 pick must dispatch the pipelined variant as the
  // same single dispatch. Where the baseline took another kernel there
  // is no identity to pin; bit-exactness above is unconditional either
  // way.
  if (serial_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2)) {
    CHECK_EQ(serial_dispatches, 1);
    CHECK_EQ(p2_dispatches, 1);
    CHECK_EQ(
        p2_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2FastP2));
  }
  unsetenv("MLX_OMARCHY_WORD_R2S8W2_P2");
  unsetenv("MLX_OMARCHY_WORD_R2S4");
  unsetenv("MLX_OMARCHY_QMM_FAST_ONLY");
  unsetenv("MLX_OMARCHY_QMM_GEOM");
  omarchy::env_note_eval();
}

TEST_CASE("f16 gather_qmm swiglu fold is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The f16 twin of GatherQmmQ4W2R2S8SwigluBF16 runs the identical
  // K-loop and subgroupAdd tree as the eager GatherQmmQ4W2R4S8F16 pick
  // for the const-zero (decode) lhs, and the epilogue mirrors
  // SwigluF16's f16 RNE rounds, so the fold must be bit-exact. The
  // kill-switch arm replays the unfused chain and is the baseline. The
  // matcher admits f16 only when the lhs is a const-zero broadcast, so
  // lhs = arange(1) here.
  const int E = 8, K = 1024, N = 256, M = 4;
  array wg = multiply(
      random::normal(Shape{E, N, K}, float32, std::nullopt, stream),
      array(0.05f), stream);
  array wu = multiply(
      random::normal(Shape{E, N, K}, float32, std::nullopt, stream),
      array(0.05f), stream);
  auto qg = quantize(wg, 64, 4, "affine", std::nullopt, stream);
  auto qu = quantize(wu, 64, 4, "affine", std::nullopt, stream);
  array gs = astype(qg[1], float16, stream);
  array gb = astype(qg[2], float16, stream);
  array us = astype(qu[1], float16, stream);
  array ub = astype(qu[2], float16, stream);
  array x = astype(
      random::normal(Shape{1, 1, K}, float32, std::nullopt, stream),
      float16, stream);
  const uint32_t ids[4] = {7u, 2u, 11u % E, 0u};
  array rhs = array(ids, Shape{M}, uint32);
  array lhs = arange(1, uint32, stream);
  eval({qg[0], qu[0], gs, gb, us, ub, x, rhs, lhs});
  sync_stream(stream);
  auto forward = [&] {
    array g = gather_qmm(
        x, qg[0], gs, gb, lhs, rhs, true, 64, 4, "affine", std::nullopt,
        false, stream);
    array u = gather_qmm(
        x, qu[0], us, ub, lhs, rhs, true, 64, 4, "affine", std::nullopt,
        false, stream);
    return multiply(multiply(sigmoid(g, stream), g, stream), u, stream);
  };

  setenv("MLX_OMARCHY_GATHER_SWIGLU_F16", "0", 1);
  omarchy::env_note_eval();
  array baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  unsetenv("MLX_OMARCHY_GATHER_SWIGLU_F16");
  omarchy::env_note_eval();
  array candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate});
  sync_stream(stream);
  uint64_t fused_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_LT(fused_dispatches, base_dispatches);
  INFO("fused vs unfused gather-qmm swiglu f16");
  expect_bit_exact(baseline, candidate, stream);
  unsetenv("MLX_OMARCHY_GATHER_SWIGLU_F16");
}

TEST_CASE("sorted bf16 gather_qmm swiglu yields to coopmat8 f16 bridge when enabled and folds when disabled") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& dev = omarchy::get_command_encoder(stream).device();
  const auto& caps = dev.capabilities();
  constexpr uint32_t kTileCm8SharedBytes =
      (32u * 5u + 128u * 5u) * 16u + 4u * 64u * 4u + 32u * 8u;
  if (!omarchy::gather_qmm_sub_default_part(caps.device_name, caps.driver_sha) ||
      !caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.shader_int16 || !caps.cooperative_matrix_f16_8 ||
      (caps.subgroup_size != 32u &&
       caps.subgroup_size_32_admitted_max_wg < 256u) ||
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u ||
      caps.max_compute_work_group_invocations < 256u ||
      caps.max_compute_work_group_size[0] < 256u ||
      caps.max_compute_shared_memory_size < kTileCm8SharedBytes ||
      dev.compute().binding_limit() < 10u) {
    return;
  }

  enable_fusion();
  set_compile_mode(CompileMode::disabled);

  const int E = 4, K = 128, N = 128, M = 128;
  array wg = multiply(
      random::normal(Shape{E, N, K}, float32, std::nullopt, stream),
      array(0.1f), stream);
  array wu = multiply(
      random::normal(Shape{E, N, K}, float32, std::nullopt, stream),
      array(0.1f), stream);
  auto qg = quantize(wg, 64, 4, "affine", std::nullopt, stream);
  auto qu = quantize(wu, 64, 4, "affine", std::nullopt, stream);
  array gs = astype(qg[1], bfloat16, stream);
  array gb = astype(qg[2], bfloat16, stream);
  array us = astype(qu[1], bfloat16, stream);
  array ub = astype(qu[2], bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, K}, float32, std::nullopt, stream),
      bfloat16, stream);
  std::vector<uint32_t> ids;
  ids.reserve(M);
  for (int e = 0; e < E; ++e) {
    ids.insert(ids.end(), M / E, static_cast<uint32_t>(e));
  }
  array rhs(ids.begin(), Shape{M}, uint32);
  eval({qg[0], qu[0], gs, gb, us, ub, x, rhs});
  sync_stream(stream);

  auto forward = [&] {
    array g = gather_qmm(
        x, qg[0], gs, gb, std::nullopt, rhs, true, 64, 4, "affine",
        std::nullopt, /*sorted_indices=*/true, stream);
    array u = gather_qmm(
        x, qu[0], us, ub, std::nullopt, rhs, true, 64, 4, "affine",
        std::nullopt, /*sorted_indices=*/true, stream);
    return multiply(multiply(sigmoid(g, stream), g, stream), u, stream);
  };

  auto restore_env = [] {
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT");
    unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16");
    unsetenv("MLX_OMARCHY_GATHER_QMM_TILE");
    unsetenv("MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL");
    omarchy::env_note_eval();
  };

  // With the F16 bridge enabled, EagerFusionScope must yield (not fold into
  // the decode SwiGLU kernel) so gate/up reach GatherQmmTileAffineCoopmat8ExpBF16AsF16.
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "1", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT", "1", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT16", "0", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_TILE", "0", 1);
  setenv("MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL", "0", 1);
  omarchy::env_note_eval();

  // Prove a standalone gate call takes the F16 bridge kernel under these envs.
  array single_g = gather_qmm(
      x, qg[0], gs, gb, std::nullopt, rhs, true, 64, 4, "affine",
      std::nullopt, /*sorted_indices=*/true, stream);
  eval({single_g});
  sync_stream(stream);
  int64_t gate_kernel = counters().last_dispatched_kernel.load();

  array bridged = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({bridged});
  sync_stream(stream);
  uint64_t bridged_dispatches =
      counters().vk_compute_dispatches.load() - before;
  int64_t bridged_last = counters().last_dispatched_kernel.load();

  // Disable the F16 bridge (and native coopmat8 if the hardware advertises
  // bf16 8x8x8) so the same sorted pair folds into GatherQmmQ4W2R2S8SwigluBF16.
  setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "0", 1);
  if (caps.cooperative_matrix_bf16_8) {
    setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "0", 1);
  }
  omarchy::env_note_eval();

  array folded = forward();
  before = counters().vk_compute_dispatches.load();
  eval({folded});
  sync_stream(stream);
  uint64_t folded_dispatches =
      counters().vk_compute_dispatches.load() - before;
  int64_t folded_last = counters().last_dispatched_kernel.load();

  restore_env();

  const int64_t bridge_kernel = static_cast<int64_t>(
      omarchy::ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16AsF16);
  const int64_t swiglu_kernel = static_cast<int64_t>(
      omarchy::ComputeKernel::GatherQmmQ4W2R2S8SwigluBF16);
  CHECK_EQ(gate_kernel, bridge_kernel);
  CHECK_NE(bridged_last, swiglu_kernel);
  CHECK_EQ(folded_last, swiglu_kernel);
  CHECK_LT(folded_dispatches, bridged_dispatches);

  array bridged_f32 = astype(bridged, float32, stream);
  array folded_f32 = astype(folded, float32, stream);
  eval({bridged_f32, folded_f32});
  sync_stream(stream);
  REQUIRE_EQ(bridged_f32.size(), folded_f32.size());
  const float* got_bridged = bridged_f32.data<float>();
  const float* got_folded = folded_f32.data<float>();
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < folded_f32.size(); ++i) {
    double d = double(got_bridged[i]) - double(got_folded[i]);
    num += d * d;
    den += double(got_folded[i]) * double(got_folded[i]);
  }
  double rel_l2 = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
  CHECK_LE(rel_l2, 0.01);
}

TEST_CASE("eager q4 decode gemv residual+norm fold r2s19 vec sibling is bit-exact at width 2048") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The 608-thread (38 cols/WG) R2S19 sibling of the 256-thread
  // R2S8W2Vec mirror kernel keeps the same RESNORM_VEC epilogue, which
  // is hardwired to lanes<256 / sub_lane<8, so the 256x8 norm tree is
  // identical and the fold must stay bit-exact. Width 2048 is the fold's
  // universally admitted width (2560 stays a named-part exception), so
  // the case exercises the sibling on the software device as well. Env
  // pins the 2x8w2 geometry, the vec route and the fold so both arms
  // resolve deterministically on any subgroup-32 part that admits
  // 608-lane workgroups.
  const int k = 1024;
  const int n = 2048;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      bfloat16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), bfloat16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-5f, stream)};
  };
  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_VEC", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_VEC4", "0", 1);
  setenv("MLX_OMARCHY_QMM_GEOM", "2x8w2", 1);
  setenv("MLX_OMARCHY_QMM_FAST_ONLY", "0", 1);
  omarchy::env_note_eval();

  setenv("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t s19_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(base_dispatches, 1);
  CHECK_EQ(s19_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC");
  unsetenv("MLX_OMARCHY_QMM_FAST_ONLY");
  unsetenv("MLX_OMARCHY_QMM_GEOM");
  unsetenv("MLX_OMARCHY_RESNORM_VEC4");
  unsetenv("MLX_OMARCHY_RESNORM_VEC");
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}


TEST_CASE("eager q4 decode gemv residual+norm fold d4096 pipelined p2 variant is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_W2_PIPE build of the 1024-lane D4096 fast tile
  // (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2) primes iteration 0's
  // loads then issues iteration wi_+1's weight/scale/bias/x loads before
  // wi_'s fma block - identical accumulation order, 0-ULP by
  // construction. Env pins take the fold through the R2S32W2 vec4
  // fast-tile route on any subgroup-32 part that admits 1024-lane
  // workgroups; the veto (P2=0) selects the serial-load variant.
  const int k = 4096;
  const int n = 4096;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      bfloat16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), bfloat16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-5f, stream)};
  };
  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_VEC4", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_R2S32", "1", 1);
  setenv("MLX_OMARCHY_G14C_FAST_ONLY", "1", 1);

  setenv("MLX_OMARCHY_RESNORM_D4096_P2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t serial_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t serial_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_RESNORM_D4096_P2", "1", 1);
  omarchy::env_note_eval();
  // Drop the serial arm's cached fold plan: a cache hit re-instantiates
  // the prior arm's plan instead of planning this arm's own dispatch.
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  CHECK_EQ(serial_dispatches, 1);
  CHECK_EQ(p2_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  // The baseline arm's own dispatch is the admission probe: when it
  // dispatched the D4096 fast tile, this runner admits the geometry and
  // the P2 pick must dispatch the pipelined variant. Where the baseline
  // did not take the fast tile there is no identity to pin;
  // bit-exactness above is unconditional either way.
  if (serial_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096)) {
    CHECK_EQ(
        p2_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::
                QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2));
  }
  unsetenv("MLX_OMARCHY_RESNORM_D4096_P2");
  unsetenv("MLX_OMARCHY_G14C_FAST_ONLY");
  unsetenv("MLX_OMARCHY_RESNORM_R2S32");
  unsetenv("MLX_OMARCHY_RESNORM_VEC4");
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv residual+norm fold d4096 512-lane epilogue p3 variant matches p2 within bf16 rounding") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const std::string p3_dev =
      omarchy::get_command_encoder(stream).device().capabilities().device_name;
  if (p3_dev.find("llvmpipe") != std::string::npos ||
      p3_dev.find("lavapipe") != std::string::npos) {
    skip("the 512-lane RMSNorm epilogue misexecutes on lavapipe "
         "(16-lane halves; no parity gate can run it there)");
    return;
  }
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_RESNORM_D4096_512T build of the pipelined 1024-lane D4096 fast
  // tile (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3) keeps the P2 dot loop
  // and only moves the last-workgroup RMSNorm epilogue to 512 lanes with
  // 1 uvec4/thread. Its 8-term/16-partial reduction tree is a different
  // f32 association order than P2's 16-term/8-partial tree, so outputs can
  // differ by ~1 bf16 ULP on a small fraction of rows - the check below is
  // an allclose bound, not bit-exact. Env pins take the fold through the
  // R2S32W2 vec4 fast-tile route on any subgroup-32 part that admits
  // 1024-lane workgroups; P3=1 selects the 512-lane epilogue, P3=0 the
  // 256-lane P2 epilogue.
  const int k = 4096;
  const int n = 4096;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      bfloat16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), bfloat16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-5f, stream)};
  };
  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_VEC4", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_R2S32", "1", 1);
  setenv("MLX_OMARCHY_G14C_FAST_ONLY", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_D4096_P2", "1", 1);

  setenv("MLX_OMARCHY_RESNORM_D4096_P3", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_RESNORM_D4096_P3", "1", 1);
  omarchy::env_note_eval();
  // Drop the P2 arm's cached fold plan: a cache hit re-instantiates
  // the prior arm's plan instead of planning this arm's own dispatch.
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t p3_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p3_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  CHECK_EQ(p2_dispatches, 1);
  CHECK_EQ(p3_dispatches, 1);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    // The 512-lane epilogue's different f32 reduction order allows ~1
    // bf16 ULP on a small fraction of rows; bf16 granularity bound.
    CHECK(allclose(baseline[i], candidate[i], 1e-2, 1e-2, false, stream)
              .item<bool>());
  }
  // Where the baseline arm dispatched the pipelined D4096 tile, the P3
  // arm must dispatch the 512-lane-epilogue variant.
  if (p2_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2)) {
    CHECK_EQ(
        p3_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::
                QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3));
  }
  unsetenv("MLX_OMARCHY_RESNORM_D4096_P3");
  unsetenv("MLX_OMARCHY_RESNORM_D4096_P2");
  unsetenv("MLX_OMARCHY_G14C_FAST_ONLY");
  unsetenv("MLX_OMARCHY_RESNORM_R2S32");
  unsetenv("MLX_OMARCHY_RESNORM_VEC4");
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv residual+norm fold d2560 r2s10 pipelined p2 variant is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_W2_PIPE build of the 320-lane D2560 midSB fast tile
  // (QmmVecQ4ResNormBF16R2S10W2VecFastP2) primes iteration 0's loads
  // then issues iteration wi_+1's weight/scale/bias/x loads before
  // wi_'s fma block - identical accumulation order as the serial
  // Q4_ROWS_LOWREG_BODY. Env pins take the fold through the D2560
  // R2S10 vec fast route on any part that admits 320-lane workgroups;
  // the veto (P2=0) selects the serial-load variant.
  const int k = 2560;
  const int n = 2560;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      bfloat16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), bfloat16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-5f, stream)};
  };
  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_VEC", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_D2560_R2S10", "1", 1);

  setenv("MLX_OMARCHY_RESNORM_D2560_P2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t serial_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t serial_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_RESNORM_D2560_P2", "1", 1);
  omarchy::env_note_eval();
  // Drop the serial arm's cached fold plan: a cache hit re-instantiates
  // the prior arm's plan instead of planning this arm's own dispatch.
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  // The baseline arm's own dispatch is the admission probe: when it
  // dispatched the D2560 R2S10 fast tile, this runner admits the
  // geometry and the P2 pick must dispatch the pipelined variant, each
  // as the fold's single dispatch. Where the baseline did not take the
  // fast tile (e.g. lavapipe, which does not admit the 320-lane tile and
  // runs the matvec+add fold plus a standalone norm) there is no
  // identity to pin; bit-exactness above is unconditional either way.
  if (serial_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFast)) {
    CHECK_EQ(serial_dispatches, 1);
    CHECK_EQ(p2_dispatches, 1);
    CHECK_EQ(
        p2_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFastP2));
  }
  unsetenv("MLX_OMARCHY_RESNORM_D2560_P2");
  unsetenv("MLX_OMARCHY_RESNORM_D2560_R2S10");
  unsetenv("MLX_OMARCHY_RESNORM_VEC");
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv residual+norm fold r2s8 pipelined p2 variant is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_W2_PIPE build of the 256-lane R2S8 midSB fast tile
  // (QmmVecQ4ResNormBF16R2S8W2VecFastP2) primes iteration 0's loads
  // then issues iteration wi_+1's weight/scale/bias/x loads before
  // wi_'s fma block - identical accumulation order as the serial
  // Q4_ROWS_LOWREG_BODY. The R2S8 twin is the fast-tile fallback for
  // every non-2560 resnorm-fold width. Env pins take the fold through
  // the fast route on any part (MLX_OMARCHY_QMM_FAST_ONLY lets a
  // software device admit it); the veto (P2=0) selects the serial-load
  // variant.
  const int k = 2048;
  const int n = 2048;
  auto down = make_linear(n, k, bfloat16, stream);
  array h = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  h.eval();
  array resid = astype(
      random::normal(Shape{1, 1, n}, float32, std::nullopt, stream),
      bfloat16, stream);
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), bfloat16,
      stream);
  resid.eval();
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array d = project(h, down, stream);
    array sum = add(resid, d, stream);
    return std::vector<array>{sum, fast::rms_norm(sum, nw, 1e-5f, stream)};
  };
  setenv("MLX_OMARCHY_QMM_RESIDUAL_NORM", "1", 1);
  setenv("MLX_OMARCHY_RESNORM_VEC", "1", 1);
  setenv("MLX_OMARCHY_QMM_FAST_ONLY", "1", 1);

  setenv("MLX_OMARCHY_RESNORM_R2S8_P2", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t serial_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t serial_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_RESNORM_R2S8_P2", "1", 1);
  omarchy::env_note_eval();
  // Drop the serial arm's cached fold plan: a cache hit re-instantiates
  // the prior arm's plan instead of planning this arm's own dispatch.
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  // The baseline arm's own dispatch is the admission probe: when it
  // dispatched the R2S8 fast tile, this runner admits the geometry and
  // the P2 pick must dispatch the pipelined variant, each as the
  // fold's single dispatch. Where the baseline did not take the fast
  // tile there is no identity to pin; bit-exactness above is
  // unconditional either way.
  if (serial_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFast)) {
    CHECK_EQ(serial_dispatches, 1);
    CHECK_EQ(p2_dispatches, 1);
    CHECK_EQ(
        p2_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFastP2));
  }
  unsetenv("MLX_OMARCHY_RESNORM_R2S8_P2");
  unsetenv("MLX_OMARCHY_QMM_FAST_ONLY");
  unsetenv("MLX_OMARCHY_RESNORM_VEC");
  unsetenv("MLX_OMARCHY_QMM_RESIDUAL_NORM");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv swiglu r2s19 pipelined p2 variant is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_W2_PIPE build of the 608-lane plain-W2 R2S19 swiglu tile
  // (QmmVecQ4SwigluBF16R2S19W2FastP2) primes iteration 0's loads then
  // issues iteration wi_+1's weight/scale/bias/x loads before wi_'s fma
  // block - identical accumulation order as the serial
  // Q4_ROWS_LOWREG_BODY. Env pins force the dedicated bf16 swiglu fold
  // onto the R2S19 pick on any part that admits 608-lane workgroups;
  // the veto (P2=0) selects the serial-load variant.
  const int k = 2560;
  const int n = 9728;
  auto gate = make_linear(n, k, bfloat16, stream);
  auto up = make_linear(n, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    array g = project(x, gate, stream);
    array u = project(x, up, stream);
    return multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
  };
  setenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU", "1", 1);
  setenv("MLX_OMARCHY_SWIGLU_R1", "0", 1);
  setenv("MLX_OMARCHY_SWIGLU_R2S19", "1", 1);

  setenv("MLX_OMARCHY_SWIGLU_R2S19_P2", "0", 1);
  omarchy::env_note_eval();
  array baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  uint64_t serial_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t serial_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_SWIGLU_R2S19_P2", "1", 1);
  omarchy::env_note_eval();
  // Drop the serial arm's cached fold plan: a cache hit re-instantiates
  // the prior arm's plan instead of planning this arm's own dispatch.
  omarchy::clear_fold_plan_cache();
  array candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  CHECK_EQ(serial_dispatches, 1);
  CHECK_EQ(p2_dispatches, 1);
  expect_bit_exact(baseline, candidate, stream);
  // The baseline arm's own dispatch is the admission probe: when it
  // dispatched the R2S19 swiglu tile, this runner admits the geometry
  // and the P2 pick must dispatch the pipelined variant. Where the
  // baseline did not take the fast tile there is no identity to pin;
  // bit-exactness above is unconditional either way.
  if (serial_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4SwigluBF16R2S19W2Fast)) {
    CHECK_EQ(
        p2_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4SwigluBF16R2S19W2FastP2));
  }
  unsetenv("MLX_OMARCHY_SWIGLU_R2S19_P2");
  unsetenv("MLX_OMARCHY_SWIGLU_R2S19");
  unsetenv("MLX_OMARCHY_SWIGLU_R1");
  unsetenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 prefill swiglu load-ahead tiles are bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // Same k order as the shipped tile; only the activation reads differ. The twin
  // returns NaN if a lane holds other matrix cells than it expects, which fails here.
  // Several column tiles and K steps, not a model's width: a runner without the tile
  // spends the whole case in the separate steps (39 s of the CI gate at 9728 x 2560).
  using K = omarchy::ComputeKernel;
  const int k = 320;
  const int n = 640;
  auto gate = make_linear(n, k, bfloat16, stream);
  auto up = make_linear(n, k, bfloat16, stream);
  setenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU", "1", 1);
  // Whole 128-row tiles, then a last tile shifted back over the previous one.
  for (const int m : {256, 200, 511}) {
    CAPTURE(m);
    array x = astype(
        random::normal(Shape{1, m, k}, float32, std::nullopt, stream), bfloat16, stream);
    x.eval();
    sync_stream(stream);
    auto run = [&](const char* ahead) {
      setenv("MLX_OMARCHY_QMM_LOAD_AHEAD", ahead, 1);
      omarchy::env_note_eval();
      omarchy::clear_fold_plan_cache();
      array g = project(x, gate, stream);
      array u = project(x, up, stream);
      array out = multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
      eval({out});
      sync_stream(stream);
      return std::pair{out, omarchy::trace::counters().last_dispatched_kernel.load()};
    };
    const auto [shipped, shipped_kernel] = run("0");
    const auto [ahead, ahead_kernel] = run("1");
    expect_bit_exact(shipped, ahead, stream);
    // The shipped arm is the admission probe: a runner that takes the fused tile
    // must take its twin. Elsewhere both arms run the separate steps.
    const bool whole = m % 128 == 0;
    if (shipped_kernel ==
        static_cast<int64_t>(
            whole ? K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu
                  : K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM)) {
      CHECK_EQ(
          ahead_kernel,
          static_cast<int64_t>(
              whole ? K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluAhead
                    : K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftMAhead));
    } else {
      MESSAGE("fused SwiGLU prefill tile not admitted here; only the separate steps ran");
    }
  }
  unsetenv("MLX_OMARCHY_QMM_LOAD_AHEAD");
  unsetenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU");
  omarchy::env_note_eval();
}

TEST_CASE("eager q4 decode gemv swiglu r2s32 pipelined p2 variant is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The QMM_W2_PIPE build of the 1024-lane R2S32W2 fast swiglu tile
  // (QmmVecQ4SwigluBF16R2S32W2FastP2) primes iteration 0's loads then
  // issues iteration wi_+1's weight/scale/bias/x loads before wi_'s fma
  // block - identical accumulation order as the serial Q4_ROWS_LOWREG_BODY.
  // Env pins force the dedicated bf16 swiglu fold onto the R2S32 pick on any
  // part that admits 1024-lane workgroups (n % 64 == 0); the veto
  // (P2=0) selects the serial-load variant. On runners that cannot admit
  // the 1024-lane tile (e.g. lavapipe) the serial arm falls back, the
  // kernel-id check below is skipped, and bit-exactness still holds.
  const int k = 2560;
  const int n = 9728; // n % 64 == 0
  auto gate = make_linear(n, k, bfloat16, stream);
  auto up = make_linear(n, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16, stream);
  x.eval();
  sync_stream(stream);
  auto forward = [&] {
    array g = project(x, gate, stream);
    array u = project(x, up, stream);
    return multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
  };
  setenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU", "1", 1);
  setenv("MLX_OMARCHY_SWIGLU_R1", "0", 1);
  setenv("MLX_OMARCHY_SWIGLU_R2S32", "1", 1);

  setenv("MLX_OMARCHY_SWIGLU_R2S32_P2", "0", 1);
  omarchy::env_note_eval();
  array baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  uint64_t serial_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t serial_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  setenv("MLX_OMARCHY_SWIGLU_R2S32_P2", "1", 1);
  omarchy::env_note_eval();
  // Drop the serial arm's cached fold plan: a cache hit re-instantiates
  // the prior arm's plan instead of planning this arm's own dispatch.
  omarchy::clear_fold_plan_cache();
  array candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate});
  sync_stream(stream);
  uint64_t p2_dispatches =
      counters().vk_compute_dispatches.load() - before;
  const int64_t p2_kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();

  CHECK_EQ(serial_dispatches, 1);
  CHECK_EQ(p2_dispatches, 1);
  expect_bit_exact(baseline, candidate, stream);
  // The baseline arm's own dispatch is the admission probe: when it
  // dispatched the R2S32W2 fast swiglu tile, this runner admits the
  // 1024-lane geometry and the P2 pick must dispatch the pipelined
  // variant. Where the baseline did not take the fast tile (e.g. the
  // 1024-lane tile cannot run on lavapipe) there is no identity to pin;
  // bit-exactness above is unconditional either way.
  if (serial_kernel ==
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4SwigluBF16R2S32W2Fast)) {
    CHECK_EQ(
        p2_kernel,
        static_cast<int64_t>(
            omarchy::ComputeKernel::QmmVecQ4SwigluBF16R2S32W2FastP2));
  }
  unsetenv("MLX_OMARCHY_SWIGLU_R2S32_P2");
  unsetenv("MLX_OMARCHY_SWIGLU_R2S32");
  unsetenv("MLX_OMARCHY_SWIGLU_R1");
  unsetenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU");
  omarchy::env_note_eval();
}

TEST_CASE("eager f16 moe router neg-partition fold is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // qwen2_moe router shape: softmax(precise) -> argpartition(-probs, K-1)
  // on the last axis -> slice [..., :K] -> stop_gradient ->
  // take_along_axis. The f16 fold collapses the five-node chain into one
  // MoeRegTopkRenormF16 dispatch; MLX_OMARCHY_MOE_ROUTER_FUSE=0 keeps the
  // unfused chain. Both arms must produce identical bits on any part
  // that admits a 32-lane workgroup.
  const int e = 60;
  const int k = 4;
  array logits = astype(
      random::normal(Shape{2, 1, e}, float32, std::nullopt, stream),
      float16, stream);
  logits.eval();
  sync_stream(stream);
  auto forward = [&] {
    array probs = softmax(logits, -1, true, stream);
    array part = argpartition(negative(probs, stream), k - 1, -1, stream);
    array inds = stop_gradient(
        slice(part, Shape{0, 0, 0}, Shape{2, 1, k}, stream), stream);
    array scores = take_along_axis(probs, inds, -1, stream);
    return std::vector<array>{inds, scores};
  };

  setenv("MLX_OMARCHY_MOE_ROUTER_FUSE", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1]});
  sync_stream(stream);
  uint64_t base_dispatches =
      counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_MOE_ROUTER_FUSE", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1]});
  sync_stream(stream);
  uint64_t fused_dispatches =
      counters().vk_compute_dispatches.load() - before;

  CHECK_EQ(fused_dispatches, 1);
  CHECK_LT(fused_dispatches, base_dispatches);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_MOE_ROUTER_FUSE");
  omarchy::env_note_eval();
}

TEST_CASE("greedy prune default: the part rule and overrides") {
  CHECK_FALSE(omarchy::greedy_prune_off_default_part("Apple M2 Max (G14C B1)"));
  CHECK_FALSE(omarchy::greedy_prune_off_default_part("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::greedy_prune_off_default_part("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::greedy_prune_off_default_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::greedy_prune_off_default_part(""));

  const char* prev = std::getenv("MLX_OMARCHY_NO_GREEDY_PRUNE");
  std::optional<std::string> saved =
      prev ? std::optional<std::string>(prev) : std::nullopt;
  unsetenv("MLX_OMARCHY_NO_GREEDY_PRUNE");

  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  CHECK(omarchy::greedy_prune_enabled(g14c));
  CHECK(omarchy::greedy_prune_enabled(g13c));

  setenv("MLX_OMARCHY_NO_GREEDY_PRUNE", "1", 1);
  CHECK_FALSE(omarchy::greedy_prune_enabled(g14c));
  CHECK_FALSE(omarchy::greedy_prune_enabled(g13c));

  setenv("MLX_OMARCHY_NO_GREEDY_PRUNE", "0", 1);
  CHECK(omarchy::greedy_prune_enabled(g14c));
  CHECK(omarchy::greedy_prune_enabled(g13c));

  if (saved) {
    setenv("MLX_OMARCHY_NO_GREEDY_PRUNE", saved->c_str(), 1);
  } else {
    unsetenv("MLX_OMARCHY_NO_GREEDY_PRUNE");
  }
}

TEST_CASE("greedy word over staged default: the part rule and overrides") {
  CHECK(omarchy::greedy_word_over_staged_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::greedy_word_over_staged_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::greedy_word_over_staged_part("Apple M1 Pro (G13S C0)"));
  CHECK(omarchy::greedy_word_over_staged_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::greedy_word_over_staged_part("Apple M6 (G18G B1)"));
  CHECK(omarchy::greedy_word_over_staged_part("Apple M5 Max (G17C B1)"));
  CHECK_FALSE(omarchy::greedy_word_over_staged_part("Apple M4 (G16G B1)"));
  CHECK(omarchy::greedy_word_over_staged_part("Apple M4 Pro (G16S B1)"));
  CHECK(omarchy::greedy_word_over_staged_part("NVIDIA GeForce RTX 5060 Ti"));
  CHECK_FALSE(omarchy::greedy_word_over_staged_part("NVIDIA GeForce RTX 4090"));
  CHECK_FALSE(omarchy::greedy_word_over_staged_part(""));

  const char* prev = std::getenv("MLX_OMARCHY_GREEDY_WORD");
  std::optional<std::string> saved =
      prev ? std::optional<std::string>(prev) : std::nullopt;
  unsetenv("MLX_OMARCHY_GREEDY_WORD");

  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g16g = "Apple M4 (G16G B1)";
  const std::string g17c = "Apple M5 Max (G17C B1)";
  const std::string g16s = "Apple M4 Pro (G16S B1)";
  CHECK(omarchy::greedy_word_preferred(g14c));
  CHECK(omarchy::greedy_word_preferred(g13c));
  CHECK_FALSE(omarchy::greedy_word_preferred(g16g));
  CHECK(omarchy::greedy_word_preferred(g17c));
  CHECK(omarchy::greedy_word_preferred(g16s));

  setenv("MLX_OMARCHY_GREEDY_WORD", "0", 1);
  CHECK_FALSE(omarchy::greedy_word_preferred(g14c));
  CHECK_FALSE(omarchy::greedy_word_preferred(g13c));
  CHECK_FALSE(omarchy::greedy_word_preferred(g16g));
  CHECK_FALSE(omarchy::greedy_word_preferred(g17c));
  CHECK_FALSE(omarchy::greedy_word_preferred(g16s));

  setenv("MLX_OMARCHY_GREEDY_WORD", "1", 1);
  CHECK(omarchy::greedy_word_preferred(g14c));
  CHECK(omarchy::greedy_word_preferred(g13c));
  CHECK(omarchy::greedy_word_preferred(g16g));
  CHECK(omarchy::greedy_word_preferred(g17c));
  CHECK(omarchy::greedy_word_preferred(g16s));

  if (saved) {
    setenv("MLX_OMARCHY_GREEDY_WORD", saved->c_str(), 1);
  } else {
    unsetenv("MLX_OMARCHY_GREEDY_WORD");
  }
}

TEST_CASE("fused gemv swiglu default: G14C balanced pairs and overrides") {
  const char* names[] = {
      "MLX_OMARCHY_FUSED_CHAIN",
      "MLX_OMARCHY_FUSED_GEMV",
      "MLX_OMARCHY_QMM_EPILOGUE_GEMV",
      "MLX_OMARCHY_GEMV_BALANCED_QKV",
      "MLX_OMARCHY_FUSED_GEMV_SWIGLU"};
  std::vector<std::optional<std::string>> saved;
  for (const char* var : names) {
    const char* v = std::getenv(var);
    saved.push_back(v ? std::optional<std::string>(v) : std::nullopt);
    unsetenv(var);
  }
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g16g = "Apple M4 (G16G B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g13g = "Apple M1 (G13G B1)";

  omarchy::env_note_eval();
  CHECK(omarchy::gemv_balanced_qkv_route_enabled(g14c));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g13c));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g13g));
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g16g));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g14c));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g13c));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g13g));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g16g));

  // Explicit MLX_OMARCHY_GEMV_BALANCED_QKV=0 turns balanced QKV and G14C SwiGLU off.
  setenv("MLX_OMARCHY_GEMV_BALANCED_QKV", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g14c));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g13g));
  unsetenv("MLX_OMARCHY_GEMV_BALANCED_QKV");

  // G13G/G13C can opt into the G14C epilogue-only + balanced-QKV + split-pair + SwiGLU
  // regime via FUSED_GEMV=0 + QMM_EPILOGUE_GEMV=1 + GEMV_BALANCED_QKV=1.
  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  setenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV", "1", 1);
  setenv("MLX_OMARCHY_GEMV_BALANCED_QKV", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::gemv_balanced_qkv_route_enabled(g13g));
  CHECK(omarchy::gemv_balanced_qkv_route_enabled(g13c));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g13g));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g13c));
  CHECK_FALSE(omarchy::fused_route_enabled("MLX_OMARCHY_FUSED_GEMV", g13g));
  // SwiGLU kill switch still wins on the balanced-QKV route.
  setenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU", "0", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::gemv_balanced_qkv_route_enabled(g13g));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g13g));
  unsetenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU");
  // Epilogue-only kill switch disables balanced-QKV on G13G even when GEMV_BALANCED_QKV=1.
  setenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g13g));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g13g));
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV");
  unsetenv("MLX_OMARCHY_GEMV_BALANCED_QKV");

  setenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g13c));
  unsetenv("MLX_OMARCHY_FUSED_GEMV_SWIGLU");

  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g13c));
  unsetenv("MLX_OMARCHY_FUSED_GEMV");

  setenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g14c));
  CHECK(omarchy::fused_gemv_swiglu_route_enabled(g13c));
  unsetenv("MLX_OMARCHY_QMM_EPILOGUE_GEMV");

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::gemv_balanced_qkv_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g14c));
  CHECK_FALSE(omarchy::fused_gemv_swiglu_route_enabled(g13c));

  for (size_t i = 0; i < std::size(names); ++i) {
    if (saved[i]) {
      setenv(names[i], saved[i]->c_str(), 1);
    } else {
      unsetenv(names[i]);
    }
  }
  omarchy::env_note_eval();
}

// The gates through fused_route_enabled: the decision is made per call
// for the device name passed in, so alternating parts in one process (both
// orders) never inherit an earlier answer. Unset, only the GEMV route
// follows the part rule; the trio is on on every part. An explicit 1 or 0
// wins on every part, and MLX_OMARCHY_FUSED_CHAIN=0 turns both routes off.
TEST_CASE("fused gemv and trio defaults: per device, either order, a setting wins") {
  const char* names[] = {
      "MLX_OMARCHY_FUSED_CHAIN", "MLX_OMARCHY_FUSED_GEMV",
      "MLX_OMARCHY_FUSED_TRIO"};
  std::vector<std::optional<std::string>> saved;
  for (const char* var : names) {
    const char* v = std::getenv(var);
    saved.push_back(v ? std::optional<std::string>(v) : std::nullopt);
    unsetenv(var);
  }
  const std::string m4 = "Apple M4 (G16G B1)";
  const std::string m1 = "Apple M1 (G13G B1)";
  omarchy::env_note_eval();
  for (const char* var : {"MLX_OMARCHY_FUSED_GEMV", "MLX_OMARCHY_FUSED_TRIO"}) {
    INFO(var);
    const bool m4_unset = std::strcmp(var, "MLX_OMARCHY_FUSED_TRIO") == 0;
    CHECK_EQ(omarchy::fused_route_enabled(var, m4), m4_unset);
    CHECK(omarchy::fused_route_enabled(var, m1));
    CHECK_EQ(omarchy::fused_route_enabled(var, m4), m4_unset);
    CHECK(omarchy::fused_route_enabled(var, m1));
    setenv(var, "1", 1);
    omarchy::env_note_eval();
    CHECK(omarchy::fused_route_enabled(var, m4));
    CHECK(omarchy::fused_route_enabled(var, m1));
    setenv(var, "0", 1);
    omarchy::env_note_eval();
    CHECK_FALSE(omarchy::fused_route_enabled(var, m1));
    CHECK_FALSE(omarchy::fused_route_enabled(var, m4));
    setenv(var, "1", 1);
    setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
    omarchy::env_note_eval();
    CHECK_FALSE(omarchy::fused_route_enabled(var, m4));
    CHECK_FALSE(omarchy::fused_route_enabled(var, m1));
    unsetenv("MLX_OMARCHY_FUSED_CHAIN");
    unsetenv(var);
    omarchy::env_note_eval();
  }
  // The trio gate does not depend on the GEMV gate, set or unset.
  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::fused_route_enabled("MLX_OMARCHY_FUSED_TRIO", m4));
  setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::fused_route_enabled("MLX_OMARCHY_FUSED_TRIO", m4));
  for (size_t i = 0; i < saved.size(); ++i) {
    if (saved[i]) {
      setenv(names[i], saved[i]->c_str(), 1);
    } else {
      unsetenv(names[i]);
    }
  }
  omarchy::env_note_eval();
}

// MLX_OMARCHY_FUSED_TRIO=1 reaches the RoPE-pair planner with the GEMV
// route off: the f16 query/key RoPE pair of one decode step runs as one
// FastTrioRopePairF16 dispatch, and its outputs equal the standalone
// RoPE kernel's bit for bit.
TEST_CASE("fused trio override plans the rope pair with the gemv route off") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array q = astype(
      random::normal(Shape{1, 8, 1, 64}, float32, std::nullopt, stream),
      float16, stream);
  array k = astype(
      random::normal(Shape{1, 2, 1, 64}, float32, std::nullopt, stream),
      float16, stream);
  array offset = array(17, int32);
  eval({q, k, offset});
  sync_stream(stream);
  auto run = [&](const char* trio) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", trio, 1);
    array qr = fast::rope(
        q, 64, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
    array kr = fast::rope(
        k, 64, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({qr, kr});
    sync_stream(stream);
    return std::make_tuple(
        qr, kr, counters().vk_compute_dispatches.load() - before,
        counters().last_dispatched_kernel.load());
  };
  auto [q_pair, k_pair, n_pair, last_pair] = run("1");
  auto [q_solo, k_solo, n_solo, last_solo] = run("0");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  CHECK_EQ(n_pair, 1);
  CHECK_EQ(last_pair,
      static_cast<int64_t>(omarchy::ComputeKernel::FastTrioRopePairF16));
  CHECK_EQ(n_solo, 2);
  CHECK_NE(last_solo,
      static_cast<int64_t>(omarchy::ComputeKernel::FastTrioRopePairF16));
  expect_bit_exact(q_solo, q_pair, stream);
  expect_bit_exact(k_solo, k_pair, stream);
}

// FastRopeNormPair*: one dispatch rotates the bf16 rope_rms_norm pair of
// one decode step when the two calls share state but differ in head
// count (8 q heads, 2 kv heads). Phase A evals only the pair so the
// kernel id and the 2->1 dispatch merge are observable; phase B places
// the k output behind a producer-direct KV window into the keys cache
// (with a dense-GEMV values member) and requires bit-exact agreement
// with the unpaired run.
TEST_CASE("rope norm pair covers unequal heads and the kv window") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // D=128 is the decode 4B head width; the norm-pair host selects the
  // 64-thread two-element build (M2D-3) at this row length.
  const int D = 128;
  array xq = astype(
      random::normal(Shape{1, 8, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xk = astype(
      random::normal(Shape{1, 2, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array offset = array(17, int32);
  array keys_init = astype(
      random::normal(Shape{1, 2, 8, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array values_init = astype(
      random::normal(Shape{1, 2, 8, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  // The values member of the producer-direct pair: a dense bf16 decode
  // GEMV row reshaped into the cache append row. Dense groups only
  // form with at least two matmuls on a shared input, so a sibling
  // projection on the same x stands in for the second member; the
  // slice_update pair contract also needs identical dtype and shapes
  // on both caches.
  std::vector<float> xv_float(D, 0.125f);
  array xv =
      astype(array(xv_float.data(), {1, D}, float32), bfloat16, stream);
  array wv = astype(
      random::normal(Shape{D, 2 * D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wv2 = astype(
      random::normal(Shape{D, 2 * D}, float32, std::nullopt, stream),
      bfloat16, stream);
  const int64_t norm_pair_a = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairBF16);
  const int64_t norm_pair_b = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairAppleBF16);
  const int64_t norm_pair_w64 = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairBF16W64);
  const int64_t norm_pair_sg128 = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairSg128BF16);
  auto pair_kernel_seen = [&](int64_t last) {
    return last == norm_pair_a || last == norm_pair_b ||
        last == norm_pair_w64 || last == norm_pair_sg128;
  };
  // Phase A: only the two rope outputs on the tape. The pair collapses
  // two rope dispatches into one and leaves its kernel id as the most
  // recent dispatch.
  auto run_pair = [&](const char* trio) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", trio, 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", trio, 1);
    array qr = fast::rope_rms_norm(
        xq, D, wq, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    array kr = fast::rope_rms_norm(
        xk, D, wk, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({qr, kr});
    sync_stream(stream);
    return std::make_tuple(
        qr, kr, counters().vk_compute_dispatches.load() - before,
        counters().last_dispatched_kernel.load());
  };
  eval({xq, xk, wq, wk, offset, keys_init, values_init, xv, wv, wv2});
  sync_stream(stream);
  auto [q_pair, k_pair, n_pair, last_pair] = run_pair("1");
  auto [q_solo, k_solo, n_solo, last_solo] = run_pair("0");
  CHECK_EQ(n_pair, 1);
  CHECK(pair_kernel_seen(last_pair));
  CHECK_EQ(n_solo, 2);
  CHECK_FALSE(pair_kernel_seen(last_solo));
  expect_bit_exact(q_solo, q_pair, stream);
  expect_bit_exact(k_solo, k_pair, stream);
  // Phase B: the k rope output feeds slice_update into the keys cache
  // while a dense GEMV values row feeds the values cache — the
  // producer-direct window pair. Both arms write the same result
  // whether or not the planner arms the direct write.
  std::vector<float> keys_host(1 * 2 * 8 * D);
  std::vector<float> values_host(1 * 2 * 8 * D);
  {
    array keys_f32 = astype(keys_init, float32, stream);
    array values_f32 = astype(values_init, float32, stream);
    eval({keys_f32, values_f32});
    sync_stream(stream);
    std::memcpy(
        keys_host.data(), keys_f32.data<float>(), keys_host.size() * 4);
    std::memcpy(
        values_host.data(),
        values_f32.data<float>(),
        values_host.size() * 4);
  }
  auto run_window = [&](const char* trio) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", trio, 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", trio, 1);
    // Each arm's cache comes straight from host data through astype so
    // its buffer has one owner: a copy() of the evaluated cache can
    // share the source buffer, which blocks the donation the in-place
    // window checks for.
    array keys_cache = astype(
        array(keys_host.data(), {1, 2, 8, D}, float32), bfloat16,
        stream);
    array values_cache = astype(
        array(values_host.data(), {1, 2, 8, D}, float32), bfloat16,
        stream);
    eval({keys_cache, values_cache});
    sync_stream(stream);
    const void* keys_before = keys_cache.data<void>();
    array vproj = matmul(xv, wv, stream);
    array vrest = matmul(xv, wv2, stream);
    array vrow = reshape(vproj, Shape{1, 2, 1, D}, stream);
    array qr = fast::rope_rms_norm(
        xq, D, wq, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    array kr = fast::rope_rms_norm(
        xk, D, wk, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    array keys_out = slice_update(
        keys_cache, kr, Shape{0, 0, 3, 0}, Shape{1, 2, 4, D}, stream);
    array values_out = slice_update(
        values_cache, vrow, Shape{0, 0, 3, 0}, Shape{1, 2, 4, D}, stream);
    // The in-place arm needs the cache buffers donatable, which means
    // the slice_update edge must be the last handle — drop the locals
    // before eval as the kv_ops window cases do.
    keys_cache = array(0.0f);
    values_cache = array(0.0f);
    eval({keys_out, values_out, qr, vrest});
    sync_stream(stream);
    return std::make_tuple(
        qr, keys_out, values_out, keys_out.data<void>() == keys_before);
  };
  auto [wq_pair, keys_pair, values_pair, in_place_pair] = run_window("1");
  auto [wq_solo, keys_solo, values_solo, in_place_solo] = run_window("0");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  // Advisory only: this graph pins data_uses=2 on the keys cache at
  // eval (two slice_updates plus the sibling GEMVs hold a second use),
  // so donation correctly declines and the pair never writes in place
  // — measured under MLX_OMARCHY_KV_TRACE, which shows
  // donatable=1 data_uses=2 in both arms. Scoping every cache and GEMV
  // handle out before eval does not lower the count. Bit-exactness is
  // the shipped contract.
  WARN(in_place_pair);
  expect_bit_exact(wq_solo, wq_pair, stream);
  expect_bit_exact(keys_solo, keys_pair, stream);
  expect_bit_exact(values_solo, values_pair, stream);
}

// The pair kernel's Apple selection mirrors the solo fused dispatch:
// D=128 rows at decode counts take the subgroup-tree build where the
// part admits it (here forced by MLX_OMARCHY_NORM_APPLE_128); the shared
// guard alone never serves 128. 32 q heads + 8 kv heads is the 4B
// decode shape.
// Partial rotary (dims < D): the pair kernel's passthrough tail passes
// the normalized values beyond 2*half_dims straight through, matching
// the solo FastRopeNorm dispatch bit for bit. The host gates admit it:
// D even, half_dims even, weight covers the full row. D=256/dims=64 is
// the 2B decode qk-norm shape (25% rotary).
TEST_CASE("rope norm pair covers partial rotary dims < D") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int D = 256;
  const int dims = 64;
  array xq = astype(
      random::normal(Shape{1, 8, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xk = astype(
      random::normal(Shape{1, 2, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array offset = array(17, int32);
  const int64_t norm_pair_a = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairBF16);
  const int64_t norm_pair_b = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairAppleBF16);
  const int64_t norm_pair_w64 = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairBF16W64);
  const int64_t norm_pair_sg128 = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairSg128BF16);
  auto pair_kernel_seen = [&](int64_t last) {
    return last == norm_pair_a || last == norm_pair_b ||
        last == norm_pair_w64 || last == norm_pair_sg128;
  };
  auto run_pair = [&](const char* trio) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", trio, 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", trio, 1);
    array qr = fast::rope_rms_norm(
        xq, dims, wq, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    array kr = fast::rope_rms_norm(
        xk, dims, wk, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({qr, kr});
    sync_stream(stream);
    return std::make_tuple(
        qr, kr, counters().vk_compute_dispatches.load() - before,
        counters().last_dispatched_kernel.load());
  };
  eval({xq, xk, wq, wk, offset});
  sync_stream(stream);
  auto [q_pair, k_pair, n_pair, last_pair] = run_pair("1");
  auto [q_solo, k_solo, n_solo, last_solo] = run_pair("0");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  CHECK_EQ(n_pair, 1);
  CHECK(pair_kernel_seen(last_pair));
  CHECK_EQ(n_solo, 2);
  CHECK_FALSE(pair_kernel_seen(last_solo));
  expect_bit_exact(q_solo, q_pair, stream);
  expect_bit_exact(k_solo, k_pair, stream);
}

TEST_CASE("rope norm pair D=128 picks the Apple build on admitted parts") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  const bool subgroup_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u;
  const int D = 128;
  array xq = astype(
      random::normal(Shape{1, 32, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xk = astype(
      random::normal(Shape{1, 8, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array offset = array(17, int32);
  auto run_pair = [&](const char* apple128) {
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", "1", 1);
    setenv("MLX_OMARCHY_NORM_APPLE_128", apple128, 1);
    array qr = fast::rope_rms_norm(
        xq, D, wq, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    array kr = fast::rope_rms_norm(
        xk, D, wk, 1e-5f, false, 10000.0f, 1.0f, offset, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({qr, kr});
    sync_stream(stream);
    return std::make_tuple(
        qr, kr, counters().vk_compute_dispatches.load() - before,
        counters().last_dispatched_kernel.load());
  };
  eval({xq, xk, wq, wk, offset});
  sync_stream(stream);
  auto [qa, ka, na, last_a] = run_pair("1");
  auto [qb, kb, nb, last_b] = run_pair("0");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  unsetenv("MLX_OMARCHY_NORM_APPLE_128");
  CHECK_EQ(na, 1);
  CHECK_EQ(nb, 1);
  const int64_t pair_apple = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairAppleBF16);
  const int64_t pair_plain = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairBF16);
  const int64_t pair_w64 = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairBF16W64);
  const int64_t pair_sg128 = static_cast<int64_t>(
      omarchy::ComputeKernel::FastRopeNormPairSg128BF16);
  if (subgroup_ready) {
    CHECK_EQ(last_a, pair_apple);
  } else {
    CHECK((last_a == pair_plain || last_a == pair_w64 || last_a == pair_sg128));
  }
  CHECK((last_b == pair_plain || last_b == pair_w64 || last_b == pair_sg128));
  expect_bit_exact(qa, qb, stream);
  expect_bit_exact(ka, kb, stream);
}

TEST_CASE("FastRopeNormPairSg128BF16 is bit-exact to solo RoPE+RMSNorm at prefill T=64") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgFeat =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool sg128_ok =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 64u) &&
      (caps.subgroup_operations & kSgFeat) == kSgFeat;
  if (!sg128_ok) {
    return;
  }
  const int T = 64;
  const int D = 128;
  array q_raw = astype(
      random::normal(Shape{1, T, 32, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array k_raw = astype(
      random::normal(Shape{1, T, 8, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array offset = array(37, int32);
  eval({q_raw, k_raw, wq, wk, offset});
  sync_stream(stream);

  auto run = [&](const char* pair_flag) {
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", pair_flag, 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR_SG128", "1", 1);
    setenv("MLX_OMARCHY_NORM_APPLE_128", "0", 1);
    array qt = transpose(q_raw, {0, 2, 1, 3}, stream);
    array kt = transpose(k_raw, {0, 2, 1, 3}, stream);
    array qr = fast::rope_rms_norm(
        qt, D, wq, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
    array kr = fast::rope_rms_norm(
        kt, D, wk, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({qr, kr});
    sync_stream(stream);
    return std::make_tuple(
        qr, kr, counters().vk_compute_dispatches.load() - before,
        counters().last_dispatched_kernel.load());
  };
  auto [q_solo, k_solo, n_solo, last_solo] = run("0");
  auto [q_pair, k_pair, n_pair, last_pair] = run("1");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR_SG128");
  unsetenv("MLX_OMARCHY_NORM_APPLE_128");
  CHECK_EQ(n_solo, 2);
  CHECK_EQ(n_pair, 1);
  CHECK_EQ(
      last_pair,
      static_cast<int64_t>(omarchy::ComputeKernel::FastRopeNormPairSg128BF16));
  expect_bit_exact(q_solo, q_pair, stream);
  expect_bit_exact(k_solo, k_pair, stream);
}

// The single-input FastRopeNormSg128BF16 twin of the paired kernel: the
// same zero-barrier subgroup tree, so it must be bit-identical to the
// W128 shared-memory tree it replaces at prefill row counts.
TEST_CASE("FastRopeNormSg128BF16 is bit-identical to FastRopeNormBF16W128") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgFeat =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool sg128_ok =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & kSgFeat) == kSgFeat;
  if (!sg128_ok) {
    return;
  }
  const int T = 64;
  const int D = 128;
  array q_raw = astype(
      random::normal(Shape{1, T, 32, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16,
      stream);
  array offset = array(37, int32);
  eval({q_raw, wq, offset});
  sync_stream(stream);

  auto run = [&](const char* sg128_flag) {
    setenv("MLX_OMARCHY_ROPE_NORM_SG128", sg128_flag, 1);
    setenv("MLX_OMARCHY_NORM_APPLE_128", "0", 1);
    omarchy::env_note_eval();
    array qt = transpose(q_raw, {0, 2, 1, 3}, stream);
    array qr = fast::rope_rms_norm(
        qt, D, wq, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({qr});
    sync_stream(stream);
    return std::make_pair(
        qr, counters().last_dispatched_kernel.load());
  };
  auto [q_w128, last_w128] = run("0");
  auto [q_sg128, last_sg128] = run("1");
  unsetenv("MLX_OMARCHY_ROPE_NORM_SG128");
  unsetenv("MLX_OMARCHY_NORM_APPLE_128");
  omarchy::env_note_eval();
  CHECK_EQ(
      last_w128,
      static_cast<int64_t>(omarchy::ComputeKernel::FastRopeNormBF16W128));
  CHECK_EQ(
      last_sg128,
      static_cast<int64_t>(omarchy::ComputeKernel::FastRopeNormSg128BF16));
  expect_bit_exact(q_w128, q_sg128, stream);
}

// The planner decides per node from the node's own stream: in one eval
// that mixes the GPU stream and a CPU stream, CPU nodes of the shapes the
// fused routes plan on the GPU (a single-row 4-bit projection, a
// single-row dense bf16 projection and an f16 SwiGLU chain) are left to
// the CPU, and both streams' results agree.
TEST_CASE("fused planner leaves CPU-stream nodes to the CPU") {
  if (!compute_available()) {
    return;
  }
  Stream gpu = gpu_stream();
  Stream cpu = default_stream(Device::cpu);
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
  array w = random::normal(Shape{256, 256}, float32, std::nullopt, cpu);
  auto q = quantize(w, 64, 4, "affine", std::nullopt, cpu);
  array x = random::normal(Shape{1, 1, 256}, float32, std::nullopt, cpu);
  array wb = astype(w, bfloat16, cpu);
  array xb = astype(x, bfloat16, cpu);
  array g = astype(
      random::normal(Shape{1, 1, 512}, float32, std::nullopt, cpu), float16,
      cpu);
  array u = astype(
      random::normal(Shape{1, 1, 512}, float32, std::nullopt, cpu), float16,
      cpu);
  eval({w, q[0], q[1], q[2], x, wb, xb, g, u});
  auto legs = [&](const Stream& s) {
    return std::vector<array>{
        quantized_matmul(x, q[0], q[1], q[2], true, 64, 4, "affine", std::nullopt, s),
        matmul(xb, transpose(wb, {1, 0}, s), s),
        multiply(multiply(g, sigmoid(g, s), s), u, s)};
  };
  auto on_gpu = legs(gpu);
  auto on_cpu = legs(cpu);
  std::vector<array> all = on_gpu;
  all.insert(all.end(), on_cpu.begin(), on_cpu.end());
  std::string error;
  try {
    eval(all);
  } catch (const std::exception& e) {
    error = e.what();
  }
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  REQUIRE_MESSAGE(error.empty(), error);
  sync_stream(gpu);
  const float tolerance[] = {1e-3f, 0.5f, 2e-2f};
  for (size_t i = 0; i < on_gpu.size(); ++i) {
    array d = max(
        abs(subtract(astype(on_gpu[i], float32, cpu),
                     astype(on_cpu[i], float32, cpu), cpu),
            cpu),
        cpu);
    d.eval();
    INFO("leg ", i);
    CHECK(d.item<float>() < tolerance[i]);
  }
}

TEST_CASE("outgate fold default: G13 and G14C default off, env overrides") {
  struct EnvReset {
    ~EnvReset() {
      unsetenv("MLX_OMARCHY_OUTGATE_FOLD");
    }
  } env_reset;

  CHECK_FALSE(omarchy::outgate_fold_default_for_device("Apple M1 Max (G13C C0)"));
  CHECK_FALSE(omarchy::outgate_fold_default_for_device("Apple M1 (G13G B1)"));
  CHECK_FALSE(omarchy::outgate_fold_default_for_device("Apple M1 Pro (G13S C0)"));
  CHECK_FALSE(omarchy::outgate_fold_default_for_device("Apple M2 Max (G14C B1)"));
  // G17C joined the exclusion after the Inkling-2-Mini-4bit FUSED_CHAIN
  // ABBA ran 8% slower fused (21.72 vs 23.63 tok/s, G2 dispatch).
  CHECK_FALSE(omarchy::outgate_fold_default_for_device("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::outgate_fold_default_for_device(
      "llvmpipe (LLVM 19.1.7, 256 bits)"));

  setenv("MLX_OMARCHY_OUTGATE_FOLD", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::outgate_fold_enabled());
  setenv("MLX_OMARCHY_OUTGATE_FOLD", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::outgate_fold_enabled());
}

// FUSE-4 dual-write projection GEMV (MLX_OMARCHY_QMM_DUAL_OUT): member
// outputs as strided views of a caller-provided parent buffer. The
// dual-write route must be byte-identical to the whole-buffer group
// route (and through it to the per-node baseline), refuse without the
// flag, and serve a q/k/v triple or a gate/up pair in one dispatch.
namespace {

uint64_t dualout_fnv1a64(const void* data, size_t bytes) {
  const uint8_t* p = (const uint8_t*)data;
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

// Raw storage bits of a 16-bit array: the digest covers the stored
// bytes exactly, no widening.
std::vector<uint16_t> dualout_raw16(const array& value) {
  if (value.dtype() == bfloat16) {
    auto* p = value.data<bfloat16_t>();
    const uint16_t* w = reinterpret_cast<const uint16_t*>(p);
    return std::vector<uint16_t>(w, w + value.size());
  }
  auto* p = value.data<float16_t>();
  const uint16_t* w = reinterpret_cast<const uint16_t*>(p);
  return std::vector<uint16_t>(w, w + value.size());
}

// The dual-write entry point (fused_chain.h); a thin wrapper so the
// cases below read like the env-flag routes they pin.
bool mx_omarchy_dualout_dispatch(
    std::vector<mlx::core::omarchy::GemvFusionMember>& members,
    const Stream& stream) {
  return mlx::core::omarchy::dispatch_quantized_gemv_group(
      members, nullptr, stream);
}

} // namespace

TEST_CASE("dual-write group refuses view members without the flag") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const int k = 128;
  auto a = make_linear(96, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  x.eval();
  sync_stream(stream);
  array parent = zeros({192}, bfloat16, stream);
  parent.eval();
  sync_stream(stream);

  std::vector<mlx::core::omarchy::GemvFusionMember> members;
  members.push_back({project(x, a, stream), std::nullopt, std::nullopt});
  members[0].out_view = {parent, 0u};
  unsetenv("MLX_OMARCHY_QMM_DUAL_OUT");
  uint64_t before = counters().vk_compute_dispatches.load();
  CHECK_FALSE(mx_omarchy_dualout_dispatch(members, stream));
  CHECK_EQ(counters().vk_compute_dispatches.load(), before);
  setenv("MLX_OMARCHY_QMM_DUAL_OUT", "0", 1);
  CHECK_FALSE(mx_omarchy_dualout_dispatch(members, stream));
  unsetenv("MLX_OMARCHY_QMM_DUAL_OUT");
}

TEST_CASE("dual-write group refuses a KV-window member (wAP review of 798)") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const int k = 128;
  auto a = make_linear(64, k, bfloat16, stream);
  auto b = make_linear(64, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  x.eval();
  sync_stream(stream);
  array parent = zeros({128}, bfloat16, stream);
  parent.eval();
  sync_stream(stream);
  array window_base = zeros({16}, bfloat16, stream);
  window_base.eval();
  sync_stream(stream);

  std::vector<mlx::core::omarchy::GemvFusionMember> members;
  members.push_back({project(x, a, stream), std::nullopt, std::nullopt});
  members.push_back({project(x, b, stream), std::nullopt, std::nullopt});
  members[0].out_view = {parent, 0u};
  // A KV-window member mixes two store contracts in one group: the route
  // must refuse even though only member[1] carries the window and the
  // kernel's per-member dual_i check would keep the stores apart.
  members[1].sum_window = mlx::core::omarchy::KvDirectWindow{
      window_base, window_base, 0u, {1u, 1u, 1u, 1u}, 1u};
  setenv("MLX_OMARCHY_QMM_DUAL_OUT", "1", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  CHECK_FALSE(mx_omarchy_dualout_dispatch(members, stream));
  CHECK_EQ(counters().vk_compute_dispatches.load(), before);
  unsetenv("MLX_OMARCHY_QMM_DUAL_OUT");
}

TEST_CASE("dual-write group serves q/k/v and gate/up views byte-identically") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const int k = 128;
  for (Dtype dtype : {bfloat16, float16}) {
    // The q/k/v triple: three linears of different N against one x.
    auto q = make_linear(96, k, dtype, stream);
    auto kk = make_linear(64, k, dtype, stream);
    auto v = make_linear(32, k, dtype, stream);
    // The gate/up pair: equal N against one x.
    auto gate = make_linear(64, k, dtype, stream);
    auto up = make_linear(64, k, dtype, stream);
    array x = astype(
        random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
        dtype,
        stream);
    x.eval();
    sync_stream(stream);

    // Per-node baseline: plain quantized_matmul evals, no fusion.
    std::vector<array> baseline;
    for (const QuantizedLinear* l : {&q, &kk, &v, &gate, &up}) {
      baseline.push_back(project(x, *l, stream));
    }
    eval(baseline);
    sync_stream(stream);
    std::vector<uint64_t> baseline_digests;
    for (const auto& out : baseline) {
      auto raw = dualout_raw16(out);
      baseline_digests.push_back(
          dualout_fnv1a64(raw.data(), raw.size() * 2));
    }

    setenv("MLX_OMARCHY_QMM_DUAL_OUT", "1", 1);
    // Triple: parent 192 wide, members at 0 / 96 / 160.
    array qkv_parent = zeros({192}, dtype, stream);
    qkv_parent.eval();
    sync_stream(stream);
    std::vector<mlx::core::omarchy::GemvFusionMember> triple;
    triple.push_back({project(x, q, stream), std::nullopt, std::nullopt});
    triple.push_back({project(x, kk, stream), std::nullopt, std::nullopt});
    triple.push_back({project(x, v, stream), std::nullopt, std::nullopt});
    triple[0].out_view = {qkv_parent, 0u};
    triple[1].out_view = {qkv_parent, 96u};
    triple[2].out_view = {qkv_parent, 160u};
    uint64_t before = counters().vk_compute_dispatches.load();
    CHECK(mx_omarchy_dualout_dispatch(triple, stream));
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
    qkv_parent.eval();
    sync_stream(stream);

    // Pair: parent 128 wide, members at 0 / 64.
    array gu_parent = zeros({128}, dtype, stream);
    gu_parent.eval();
    sync_stream(stream);
    std::vector<mlx::core::omarchy::GemvFusionMember> pair;
    pair.push_back({project(x, gate, stream), std::nullopt, std::nullopt});
    pair.push_back({project(x, up, stream), std::nullopt, std::nullopt});
    pair[0].out_view = {gu_parent, 0u};
    pair[1].out_view = {gu_parent, 64u};
    before = counters().vk_compute_dispatches.load();
    CHECK(mx_omarchy_dualout_dispatch(pair, stream));
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
    gu_parent.eval();
    sync_stream(stream);

    // Byte identity: every parent view equals its baseline output, and
    // the digest over the stored bytes pins that identity.
    auto expect_view = [&](const array& parent,
                           uint32_t offset,
                           size_t n,
                           size_t which) {
      INFO("member ", which, " dtype ", dtype);
      array view = astype(
          reshape(
              slice(parent, {static_cast<int>(offset)},
                    {static_cast<int>(offset + n)}, stream),
              {1, 1, static_cast<int>(n)},
              stream),
          parent.dtype(),
          stream);
      view.eval();
      sync_stream(stream);
      expect_bit_exact(baseline[which], view, stream);
      auto want = dualout_raw16(view);
      uint64_t got = dualout_fnv1a64(want.data(), want.size() * 2);
      CHECK_EQ(got, baseline_digests[which]);
    };
    expect_view(qkv_parent, 0u, 96u, 0);
    expect_view(qkv_parent, 96u, 64u, 1);
    expect_view(qkv_parent, 160u, 32u, 2);
    expect_view(gu_parent, 0u, 64u, 3);
    expect_view(gu_parent, 64u, 64u, 4);
    unsetenv("MLX_OMARCHY_QMM_DUAL_OUT");
  }
}

// Member views must carry a real data_size: fresh output nodes hold
// data_size 0 until set_data, and a zero span makes is_trailing_broadcast
// fail, dropping consumers off the BinaryVec/UnaryVec path (and letting
// reshaped views reach the dims==0 modulo). The view alias must record
// the view span, not the node's pre-set_data zero.
TEST_CASE("dual-write member view keeps a real data_size") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const int k = 128;
  auto a = make_linear(64, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  x.eval();
  sync_stream(stream);
  array parent = zeros({64}, bfloat16, stream);
  parent.eval();
  sync_stream(stream);

  std::vector<mlx::core::omarchy::GemvFusionMember> members;
  members.push_back({project(x, a, stream), std::nullopt, std::nullopt});
  members[0].out_view = {parent, 0u};
  setenv("MLX_OMARCHY_QMM_DUAL_OUT", "1", 1);
  CHECK(mx_omarchy_dualout_dispatch(members, stream));
  unsetenv("MLX_OMARCHY_QMM_DUAL_OUT");

  CHECK_EQ(members[0].node.data_size(), members[0].node.size());
  CHECK_NE(members[0].node.data_size(), 0);
}

// 2304-wide residual-norm epilogue (Inkling-2-Mini hidden): the planner
// admits the fold on G17C only, and dispatch_quantized_gemv_group mirrors
// that on the hardware report — the flag-26 halving tree fires inside the
// group dispatch on G17C and every other part keeps the composed chain.
TEST_CASE("2304 residual-norm epilogue dispatches only on G17C") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const bool g17c =
      omarchy::get_command_encoder(stream)
          .device()
          .hardware_capabilities()
          .device_name.find("G17C") != std::string::npos;
  const int n = 2304;
  const int k = 512;
  auto w = make_linear(n, k, bfloat16, stream);
  array x = astype(
      random::normal(Shape{1, 1, k}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  x.eval();
  array resid = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  resid.eval();
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  nw.eval();
  sync_stream(stream);

  array qmm = project(x, w, stream);
  array sum = add(qmm, resid, stream);
  array norm_out = fast::rms_norm(sum, nw, 1e-6f, stream);
  std::vector<mlx::core::omarchy::GemvFusionMember> members;
  members.push_back({qmm, sum, resid});
  mlx::core::omarchy::ResNormPlan plan{norm_out, nw, 1e-6f, false};
  bool done = false;
  REQUIRE(mlx::core::omarchy::dispatch_quantized_gemv_group(
      members, nullptr, stream, nullptr, &plan, &done));
  if (!g17c) {
    // The dispatch refuses what the planner would never attach here;
    // the standalone norm still evals the sum it materialized.
    CHECK_FALSE(done);
    return;
  }
  CHECK(done);
  array ref = fast::rms_norm(
      add(project(x, w, stream), resid, stream), nw, 1e-6f, stream);
  ref.eval();
  sync_stream(stream);
  expect_bit_exact(norm_out, ref, stream);
}

// TapeIndex scratch-map contract (EagerFusionScope): growth past the
// prepared estimate, swap-shrink releasing capacity, and generation-wrap
// rezeroing. TapeIndex<>, the production table, runs a 32-bit generation;
// the 8-bit instance reaches the wrap path in 256 prepares.
TEST_CASE("TapeIndex grows past the prepared estimate") {
  omarchy::TapeIndex<int> t;
  CHECK(t.find(0) == nullptr);
  CHECK(t.count(0) == 0);
  t.prepare(1);
  CHECK(t.table_size() == 16);
  for (std::uintptr_t k = 0; k < 64; ++k) {
    CHECK(t.put_if_absent(k, static_cast<int>(k)));
  }
  CHECK(t.size() == 64);
  CHECK(t.table_size() >= 64);
  for (std::uintptr_t k = 0; k < 64; ++k) {
    const int* v = t.find(k);
    REQUIRE(v != nullptr);
    CHECK(*v == static_cast<int>(k));
  }
  CHECK(!t.put_if_absent(7, 99));
  CHECK(*t.find(7) == 7);
}

TEST_CASE("TapeIndex operator[] grows and survives a shrink") {
  omarchy::TapeIndex<int> t;
  t.prepare(4000);
  CHECK(t.table_size() >= 8000);
  for (std::uintptr_t k = 0; k < 6000; ++k) {
    t[k] = static_cast<int>(k) + 1;
  }
  CHECK(t.size() == 6000);
  for (std::uintptr_t k = 0; k < 6000; ++k) {
    CHECK(t[k] == static_cast<int>(k) + 1);
  }
  t.prepare(1);
  CHECK(t.table_size() == 16);
  CHECK(t.find(0) == nullptr);
  for (std::uintptr_t k = 0; k < 100; ++k) {
    t[k] = static_cast<int>(k);
  }
  CHECK(t.size() == 100);
}

TEST_CASE("TapeIndex generation wrap rezeros stale slots") {
  omarchy::TapeIndex<int, std::uint8_t> t;
  t.prepare(1);
  t.put_if_absent(42, 7);
  CHECK(*t.find(42) == 7);
  // 255 more prepares wrap the 8-bit generation counter 255->0 through
  // the rezero path; the stale gen-1 entry must not survive.
  for (int i = 0; i < 255; ++i) {
    t.prepare(1);
  }
  CHECK(t.find(42) == nullptr);
  CHECK(t.put_if_absent(42, 8));
  CHECK(*t.find(42) == 8);
}

namespace {

// Fused RMSNorm+RoPE epilogue (MLX_OMARCHY_ROPE_EPI): the q/k member
// rows' norm+rotate tail on the token decode group. These cases check
// the epilogue against the unfused path on real tensors across
// multiple token rows and rope heads (direct tensor parity, not
// generated-ID parity), plus the refusal contracts: differing q/k rope
// states must not share the query's plan parameters, and a head dim the
// token4 scratch cannot hold must refuse when the member route is off.
struct RopeEpiEnv {
  RopeEpiEnv() {
    setenv("MLX_OMARCHY_FUSED_CHAIN", "1", 1);
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "1", 1);
    setenv("MLX_OMARCHY_ROPE_EPI", "1", 1);
  }
  ~RopeEpiEnv() {
    unsetenv("MLX_OMARCHY_FUSED_CHAIN");
    unsetenv("MLX_OMARCHY_FUSED_GEMV");
    unsetenv("MLX_OMARCHY_QMM_VEC_TOKEN_MULTI");
    unsetenv("MLX_OMARCHY_ROPE_EPI");
    unsetenv("MLX_OMARCHY_ROPE_EPI_MEMBER");
  }
};

// Decode tape: three 4-bit/group-64 transposed projections sharing one
// bf16 multi-row x; the q and k outputs reach rope_rms_norm through a
// reshape+transpose chain; the k rope feeds the keys slice update and
// the v view feeds the values update (the producer-direct pair).
struct RopeEpiTape {
  int t = 4;
  int q_heads = 4;
  int kv_heads = 2;
  int head_dim = 64;
  int k = 64;
  array x{0};
  array qw{0};
  array qs{0};
  array qb{0};
  array kw{0};
  array ks{0};
  array kb{0};
  array vw{0};
  array vs{0};
  array vb{0};
  array wq{0};
  array wk{0};
  array off{0};
  array keys_cache{0};
  array values_cache{0};
};

RopeEpiTape make_rope_epi_tape(const Stream& stream, int head_dim) {
  RopeEpiTape tp;
  tp.head_dim = head_dim;
  const int nq = tp.q_heads * tp.head_dim;
  const int nk = tp.kv_heads * tp.head_dim;
  const int words = tp.k / 8;
  const int groups = tp.k / 64;
  auto make_words = [words](int n, uint32_t salt) {
    std::vector<uint32_t> w(static_cast<size_t>(n) * words);
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = (salt + static_cast<uint32_t>(i)) * 2654435761u;
    }
    return array(w.data(), {n, words}, uint32);
  };
  std::vector<float> xf(tp.t * tp.k);
  for (size_t i = 0; i < xf.size(); ++i) {
    xf[i] = static_cast<float>(static_cast<int>((i * 37 + 11) % 17) - 8) *
        0.0625f;
  }
  tp.x = astype(
      array(xf.data(), {1, tp.t, tp.k}, float32), bfloat16, stream);
  tp.qw = make_words(nq, 1u);
  tp.kw = make_words(nk, 7u);
  tp.vw = make_words(nk, 13u);
  std::vector<float> scale_v(nq, 0.25f);
  std::vector<float> bias_v(nq, -0.125f);
  tp.qs = astype(
      array(scale_v.data(), {nq, groups}, float32), bfloat16, stream);
  tp.qb = astype(
      array(bias_v.data(), {nq, groups}, float32), bfloat16, stream);
  std::vector<float> kscale_v(nk, 0.5f);
  std::vector<float> kbias_v(nk, 0.25f);
  tp.ks = astype(
      array(kscale_v.data(), {nk, groups}, float32), bfloat16, stream);
  tp.kb = astype(
      array(kbias_v.data(), {nk, groups}, float32), bfloat16, stream);
  tp.vs = astype(
      array(kscale_v.data(), {nk, groups}, float32), bfloat16, stream);
  tp.vb = astype(
      array(kbias_v.data(), {nk, groups}, float32), bfloat16, stream);
  std::vector<float> wq_v(tp.head_dim);
  std::vector<float> wk_v(tp.head_dim);
  for (int i = 0; i < tp.head_dim; ++i) {
    wq_v[i] = 1.0f + static_cast<float>(i % 8) * 0.0078125f;
    wk_v[i] = 1.0f + static_cast<float>((i + 3) % 8) * 0.0078125f;
  }
  tp.wq = astype(
      array(wq_v.data(), {tp.head_dim}, float32), bfloat16, stream);
  tp.wk = astype(
      array(wk_v.data(), {tp.head_dim}, float32), bfloat16, stream);
  tp.off = array(3, int32);
  std::vector<float> cache_v(tp.kv_heads * 8 * tp.head_dim);
  for (size_t i = 0; i < cache_v.size(); ++i) {
    cache_v[i] = static_cast<float>(i % 128) * 0.0078125f - 0.5f;
  }
  tp.keys_cache = astype(
      array(
          cache_v.data(), {1, tp.kv_heads, 8, tp.head_dim}, float32),
      bfloat16, stream);
  tp.values_cache = astype(
      array(
          cache_v.data(), {1, tp.kv_heads, 8, tp.head_dim}, float32),
      bfloat16, stream);
  eval({tp.x,
        tp.qw,
        tp.qs,
        tp.qb,
        tp.kw,
        tp.ks,
        tp.kb,
        tp.vw,
        tp.vs,
        tp.vb,
        tp.wq,
        tp.wk,
        tp.off,
        tp.keys_cache,
        tp.values_cache});
  sync_stream(stream);
  return tp;
}

struct RopeEpiOut {
  array q;
  array keys;
  array values;
  uint64_t dispatches{0};
  int64_t last_kernel{-1};
};

RopeEpiOut rope_epi_eval(
    const RopeEpiTape& tp,
    const Stream& stream,
    int q_dims,
    int k_dims,
    float k_base,
    float k_scale) {
  array qp = quantized_matmul(
      tp.x, tp.qw, tp.qs, tp.qb, true, 64, 4, "affine", std::nullopt, stream);
  array kp = quantized_matmul(
      tp.x, tp.kw, tp.ks, tp.kb, true, 64, 4, "affine", std::nullopt, stream);
  array vp = quantized_matmul(
      tp.x, tp.vw, tp.vs, tp.vb, true, 64, 4, "affine", std::nullopt, stream);
  array qv = transpose(
      reshape(
          qp, Shape{1, tp.t, tp.q_heads, tp.head_dim}, stream),
      {0, 2, 1, 3},
      stream);
  array kv = transpose(
      reshape(
          kp, Shape{1, tp.t, tp.kv_heads, tp.head_dim}, stream),
      {0, 2, 1, 3},
      stream);
  array vv = transpose(
      reshape(
          vp, Shape{1, tp.t, tp.kv_heads, tp.head_dim}, stream),
      {0, 2, 1, 3},
      stream);
  array qrot = fast::rope_rms_norm(
      qv,
      q_dims,
      tp.wq,
      1e-6f,
      false,
      10000.0f,
      1.0f,
      tp.off,
      stream);
  array krot = fast::rope_rms_norm(
      kv,
      k_dims,
      tp.wk,
      1e-6f,
      false,
      k_base,
      k_scale,
      tp.off,
      stream);
  array uk = slice_update(
      tp.keys_cache,
      krot,
      Shape{0, 0, 3, 0},
      Shape{1, tp.kv_heads, 3 + tp.t, tp.head_dim},
      stream);
  array uv = slice_update(
      tp.values_cache,
      vv,
      Shape{0, 0, 3, 0},
      Shape{1, tp.kv_heads, 3 + tp.t, tp.head_dim},
      stream);
  RopeEpiOut out{qrot, uk, uv, 0, -1};
  out.dispatches = counters().vk_compute_dispatches.load();
  eval({qrot, uk, uv});
  sync_stream(stream);
  out.dispatches =
      counters().vk_compute_dispatches.load() - out.dispatches;
  out.last_kernel = counters().last_dispatched_kernel.load();
  return out;
}

bool rope_epi_caps(const Stream& stream) {
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  return caps.storage_buffer_16bit_access && caps.shader_int16 &&
      caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) !=
          0u;
}

} // namespace

// Per-member route (default): q/k member Rows8 dispatches carry the
// norm+rotate tail. The last-finisher-per-head protocol must produce
// the unfused path's exact bits on every one of the 4 token rows and
// 6 rope heads (4 q + 2 k), and the values window stays the same.
TEST_CASE("rope-epi member tail is bit-exact across rows and heads") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!rope_epi_caps(stream)) {
    skip("the rope-epi tail needs bf16 storage and 32-lane subgroup arithmetic");
    return;
  }
  RopeEpiEnv env;
  set_compile_mode(CompileMode::disabled);
  RopeEpiTape tp = make_rope_epi_tape(stream, 64);
  unsetenv("MLX_OMARCHY_ROPE_EPI");
  RopeEpiOut off = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  setenv("MLX_OMARCHY_ROPE_EPI", "1", 1);
  RopeEpiOut on = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  CHECK_EQ(
      on.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16));
  CHECK_NE(
      off.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16));
  expect_bit_exact(off.q, on.q, stream);
  expect_bit_exact(off.keys, on.keys, stream);
  expect_bit_exact(off.values, on.values, stream);
}

// Token4 route (MLX_OMARCHY_ROPE_EPI_MEMBER=0): the joint dispatch's
// per-head last finisher runs the same tail; same parity contract.
TEST_CASE("rope-epi token4 tail is bit-exact across rows and heads") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!rope_epi_caps(stream)) {
    skip("the rope-epi tail needs bf16 storage and 32-lane subgroup arithmetic");
    return;
  }
  RopeEpiEnv env;
  setenv("MLX_OMARCHY_ROPE_EPI_MEMBER", "0", 1);
  set_compile_mode(CompileMode::disabled);
  RopeEpiTape tp = make_rope_epi_tape(stream, 64);
  unsetenv("MLX_OMARCHY_ROPE_EPI");
  RopeEpiOut off = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  setenv("MLX_OMARCHY_ROPE_EPI", "1", 1);
  RopeEpiOut on = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  CHECK_EQ(
      on.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::
              QmmVecQ4MultiToken4RopeEpiSubgroupBF16));
  expect_bit_exact(off.q, on.q, stream);
  expect_bit_exact(off.keys, on.keys, stream);
  expect_bit_exact(off.values, on.values, stream);
}

// The plan stores the query rope's state for both sides: a keys rope
// with different rotation dims must refuse the fold and take the
// ordinary paths (values stay correct).
TEST_CASE("rope-epi refuses differing q/k rope states") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!rope_epi_caps(stream)) {
    skip("the rope-epi tail needs bf16 storage and 32-lane subgroup arithmetic");
    return;
  }
  RopeEpiEnv env;
  set_compile_mode(CompileMode::disabled);
  RopeEpiTape tp = make_rope_epi_tape(stream, 64);
  unsetenv("MLX_OMARCHY_ROPE_EPI");
  RopeEpiOut off = rope_epi_eval(tp, stream, 64, 32, 10000.0f, 1.0f);
  setenv("MLX_OMARCHY_ROPE_EPI", "1", 1);
  RopeEpiOut on = rope_epi_eval(tp, stream, 64, 32, 10000.0f, 1.0f);
  CHECK_NE(
      on.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16));
  CHECK_NE(
      on.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::
              QmmVecQ4MultiToken4RopeEpiSubgroupBF16));
  expect_bit_exact(off.q, on.q, stream);
  expect_bit_exact(off.keys, on.keys, stream);
  expect_bit_exact(off.values, on.values, stream);
}

// Head dim 192: the member route folds two reads per lane and still
// produces the unfused bits; the token4 mega-dispatch stages only 128
// floats of normed row per subgroup, so with the member route off the
// plan must refuse and fall back rather than overwrite a neighbor's
// scratch (the review's scratch-overrun finding).
TEST_CASE("rope-epi covers vd>128 on the member route and refuses token4") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!rope_epi_caps(stream)) {
    skip("the rope-epi tail needs bf16 storage and 32-lane subgroup arithmetic");
    return;
  }
  RopeEpiEnv env;
  set_compile_mode(CompileMode::disabled);
  RopeEpiTape tp = make_rope_epi_tape(stream, 192);
  unsetenv("MLX_OMARCHY_ROPE_EPI");
  RopeEpiOut off = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  setenv("MLX_OMARCHY_ROPE_EPI", "1", 1);
  RopeEpiOut on_member = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  CHECK_EQ(
      on_member.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16));
  expect_bit_exact(off.q, on_member.q, stream);
  expect_bit_exact(off.keys, on_member.keys, stream);
  expect_bit_exact(off.values, on_member.values, stream);
  setenv("MLX_OMARCHY_ROPE_EPI_MEMBER", "0", 1);
  RopeEpiOut on_token4 = rope_epi_eval(tp, stream, 64, 64, 10000.0f, 1.0f);
  unsetenv("MLX_OMARCHY_ROPE_EPI_MEMBER");
  CHECK_NE(
      on_token4.last_kernel,
      static_cast<int64_t>(
          omarchy::ComputeKernel::QmmVecQ4MultiToken4RopeEpiSubgroupBF16));
  expect_bit_exact(off.q, on_token4.q, stream);
  expect_bit_exact(off.keys, on_token4.keys, stream);
  expect_bit_exact(off.values, on_token4.values, stream);
}

// issue 1017 (SUP-309 drift): eval_gpu's online_wanted gate defers the
// online default to an explicit split-K override whenever
// MLX_OMARCHY_SDPA_ONLINE is unset. The fold planner and the fold-plan
// cache key must read the same state: an armed online-rope plan
// dispatches ahead of the online_wanted gate, so a split arm that only
// exported a split override would still run the fused online kernel.
TEST_CASE("sdpa online rope defers to explicit split overrides with SDPA_ONLINE unset") {
  omarchy::CapabilityReport caps;
  caps.device_name = "Apple M1 Max (G13C C0)";
  caps.subgroup_size = 32;
  caps.subgroup_operations =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  caps.max_compute_work_group_invocations = 1024;
  caps.max_compute_work_group_size[0] = 1024;
  caps.max_compute_shared_memory_size = 32768;

  const char* names[] = {
      "MLX_OMARCHY_SDPA_ONLINE",
      "MLX_OMARCHY_SDPA_ONLINE_ROPE",
      "MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS",
      "MLX_OMARCHY_SDPA_DECODE_SPLIT",
      "MLX_OMARCHY_SDPA_SPLIT_PV",
      "MLX_OMARCHY_SDPA_SPLIT_BK64",
      "MLX_OMARCHY_SDPA_SPLIT_MERGE",
      "MLX_OMARCHY_SDPA_SPLIT_P1KV",
      "MLX_OMARCHY_SDPA_SPLIT_QROPE",
      "MLX_OMARCHY_SDPA_ONEDISP"};
  std::vector<std::optional<std::string>> saved;
  for (const char* n : names) {
    const char* v = std::getenv(n);
    saved.push_back(v ? std::optional<std::string>(v) : std::nullopt);
    unsetenv(n);
  }
  omarchy::env_note_eval();

  // Control: the part default admits the fold on G13C at this k_len.
  CHECK(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));

  // Every explicit split-K override defers the default, matching
  // online_wanted in ScaledDotProductAttention::eval_gpu.
  for (int i = 3; i < 8; ++i) {
    setenv(names[i], "1", 1);
    omarchy::env_note_eval();
    CHECK_FALSE(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));
    unsetenv(names[i]);
    omarchy::env_note_eval();
  }

  // An explicit SDPA_ONLINE force still takes the online route.
  setenv("MLX_OMARCHY_SDPA_ONLINE", "1", 1);
  setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));
  // SDPA_ONLINE=0 still disables.
  setenv("MLX_OMARCHY_SDPA_ONLINE", "0", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));
  // An explicit ONLINE_ROPE opt-in wins over a split override.
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", "1", 1);
  omarchy::env_note_eval();
  CHECK(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
  omarchy::env_note_eval();

  // An explicit one-dispatch request defers too: without it the fold
  // claims the node before eval_gpu checks its onedisp gate, so the
  // opt-in never fires on real decode (omarchy-mlx#985).
  setenv("MLX_OMARCHY_SDPA_ONEDISP", "1", 1);
  omarchy::env_note_eval();
  CHECK_FALSE(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));
  unsetenv("MLX_OMARCHY_SDPA_ONEDISP");
  omarchy::env_note_eval();
  CHECK(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));

  // The fold-plan cache key tracks the same plan-time env state: a split
  // override set between dispatches must miss the cached fold plan, and
  // the other plan-time inputs (the qrope fold gate and the max-keys
  // ceiling) mix in too.
  auto k_unset = omarchy::compute_fold_plan_key({});
  for (int i = 0; i < 10; ++i) {
    setenv(names[i], "1", 1);
    omarchy::env_note_eval();
    CHECK_NE(k_unset, omarchy::compute_fold_plan_key({}));
    unsetenv(names[i]);
    omarchy::env_note_eval();
  }
  CHECK_EQ(k_unset, omarchy::compute_fold_plan_key({}));

  for (size_t i = 0; i < saved.size(); ++i) {
    if (saved[i]) {
      setenv(names[i], saved[i]->c_str(), 1);
    } else {
      unsetenv(names[i]);
    }
  }
  omarchy::env_note_eval();
}

// issue 1017 (SUP-309 drift), follow-up: a split override exported as
// "0" disables that arm - it is not a split-K request. The deference
// counted any set value, so an arm that wrote =0 instead of unsetting
// while leaving SDPA_ONLINE unset silently ran the legacy fused route
// instead of the online default: the same unset-toggle state in two
// arms dispatched different shader variants. decode_path_override's
// contract ("0" disables, non-"0" forces) governs the deference too:
// only an enabled override defers.
TEST_CASE("sdpa online rope ignores disabled split overrides with SDPA_ONLINE unset") {
  omarchy::CapabilityReport caps;
  caps.device_name = "Apple M1 Max (G13C C0)";
  caps.subgroup_size = 32;
  caps.subgroup_operations =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  caps.max_compute_work_group_invocations = 1024;
  caps.max_compute_work_group_size[0] = 1024;
  caps.max_compute_shared_memory_size = 32768;

  const char* names[] = {
      "MLX_OMARCHY_SDPA_ONLINE",
      "MLX_OMARCHY_SDPA_ONLINE_ROPE",
      "MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS",
      "MLX_OMARCHY_SDPA_DECODE_SPLIT",
      "MLX_OMARCHY_SDPA_SPLIT_PV",
      "MLX_OMARCHY_SDPA_SPLIT_BK64",
      "MLX_OMARCHY_SDPA_SPLIT_MERGE",
      "MLX_OMARCHY_SDPA_SPLIT_P1KV",
      "MLX_OMARCHY_SDPA_SPLIT_QROPE"};
  std::vector<std::optional<std::string>> saved;
  for (const char* n : names) {
    const char* v = std::getenv(n);
    saved.push_back(v ? std::optional<std::string>(v) : std::nullopt);
    unsetenv(n);
  }
  omarchy::env_note_eval();

  // Control: the part default admits the fold on G13C at this k_len.
  CHECK(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));

  // A disabled split override is not a split-K request: "0" must not
  // defer the online default (the SUP-309 drift vector).
  for (int i = 3; i < 8; ++i) {
    setenv(names[i], "0", 1);
    omarchy::env_note_eval();
    INFO(names[i]);
    CHECK(omarchy::sdpa_online_rope_enabled(caps, 512u, 128, false));
    unsetenv(names[i]);
    omarchy::env_note_eval();
  }

  for (size_t i = 0; i < saved.size(); ++i) {
    if (saved[i]) {
      setenv(names[i], saved[i]->c_str(), 1);
    } else {
      unsetenv(names[i]);
    }
  }
  omarchy::env_note_eval();
}

// Inkling-2 decode: the relative-attention logits node [1, H, 1, keys]
// grows its key axis by one each token, from either mask op. The plan key
// masks that axis (as it does for the KV slice) so steady-state decode hits
// the cached fold plan instead of replanning every step; every other axis
// still changes the key.
TEST_CASE("fold plan key masks the inkling rel-logits key axis") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  for (bool norm : {false, true}) {
    CAPTURE(norm);
    auto logits = [&](int heads, int num_keys) {
      array rel = zeros({1, heads, 16}, bfloat16, stream);
      array proj = zeros({16, 1024}, bfloat16, stream);
      if (norm) {
        return fast::inkling_rel_logits_mask_norm(
            rel, ones({heads, 16}, bfloat16, stream), proj, 8.0f, 1.0f,
            num_keys - 1, num_keys, 0, num_keys, 0, false, stream);
      }
      return fast::inkling_rel_logits_mask(
          rel, proj, num_keys - 1, num_keys, 0, num_keys, 0, false, stream);
    };
    const std::type_info& op = norm ? typeid(fast::InklingRelLogitsMaskNorm)
                                    : typeid(fast::InklingRelLogitsMask);
    array a = logits(24, 7);
    if (!a.has_primitive() || typeid(a.primitive()) != op) {
      continue; // fallback graph on this device; nothing to mask
    }
    array b = logits(24, 8);
    array c = logits(16, 7);
    CHECK_EQ(a.shape(3), 7);
    CHECK_EQ(b.shape(3), 8);
    CHECK_EQ(
        omarchy::compute_fold_plan_key({a}),
        omarchy::compute_fold_plan_key({b}));
    CHECK_NE(
        omarchy::compute_fold_plan_key({a}),
        omarchy::compute_fold_plan_key({c}));
  }
}

TEST_CASE("fold plan key masks the concat-grown KV sequence axis") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Imported step graphs thread cache state as an external input a
  // concatenate appends to each decode step; the key must be stable as the
  // appended leaf's sequence axis grows, like the SliceUpdate KV window.
  auto grown = [&](int heads, int len) {
    array state = zeros({1, heads, len, 256}, bfloat16, stream);
    array next = zeros({1, heads, 1, 256}, bfloat16, stream);
    return concatenate({state, next}, 2, stream);
  };
  array a = grown(2, 7);
  array b = grown(2, 8);
  array c = grown(3, 7);
  CHECK_EQ(a.shape(2), 8);
  CHECK_EQ(b.shape(2), 9);
  CHECK_EQ(
      omarchy::compute_fold_plan_key({a}),
      omarchy::compute_fold_plan_key({b}));
  CHECK_NE(
      omarchy::compute_fold_plan_key({a}),
      omarchy::compute_fold_plan_key({c}));
}

TEST_CASE("sdpa online rope norm: bit-exact output and k_cache with two fewer dispatches") {
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS");
  CHECK(omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 512u));
  CHECK(omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 2304u));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 2305u));
  CHECK(omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 512u, 256, true));
  CHECK(omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 4096u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 4097u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 Max (G13C C0)", 512u, 256, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 512u, 128, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 8448u, 128, false));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 8449u, 128, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 512u, 256, true));
  CHECK(omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 4096u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 4097u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M2 Max (G14C B1)", 512u, 256, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M6 (G18G B1)", 2305u, 128, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M6 (G18G B1)", 8448u, 128, false));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M6 (G18G B1)", 8449u, 128, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M6 (G18G B1)", 4096u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M6 (G18G B1)", 4097u, 256, true));
  // G13G stays off on every row (#1365/#1379): an explicit
  // SDPA_ONLINE_ROPE / _MAX_KEYS override is the only way in.
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 512u, 128, false));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 2304u, 128, false));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 2305u, 128, false));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 512u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 4096u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 4097u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M1 (G13G B1)", 512u, 256, false));
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M2 Max (G14C B1)", 8u, 512u), 4u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M2 Max (G14C B1)", 8u, 127u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M2 Max (G14C B1)", 16u, 512u), 2u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M2 Max (G14C B1)", 16u, 63u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M1 (G13G B1)", 8u, 512u), 2u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M1 (G13G B1)", 8u, 127u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M1 (G13G B1)", 16u, 512u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M6 (G18G B1)", 8u, 512u), 2u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M6 (G18G B1)", 8u, 127u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M6 (G18G B1)", 16u, 512u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M1 Max (G13C C0)", 8u, 512u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M1 Max (G13C C0)", 16u, 512u), 2u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M1 Max (G13C C0)", 16u, 63u), 1u);
  CHECK(omarchy::sdpa_outgate_default("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::sdpa_outgate_default("Apple M1 (G13G B1)"));
  CHECK(omarchy::sdpa_outgate_default("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::sdpa_outgate_default("Apple M6 (G18G B1)"));
  CHECK(omarchy::sdpa_outgate_default("Apple M4 (G16G B1)"));
  CHECK(omarchy::sdpa_outgate_default("Apple M4 Pro (G16S B1)"));
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M4 (G16G B1)", 8u, 512u), 2u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M4 (G16G B1)", 8u, 127u), 1u);
  CHECK_EQ(omarchy::sdpa_online_rope_split_default("Apple M4 (G16G B1)", 16u, 512u), 1u);
  CHECK(omarchy::sdpa_online_default("Apple M4 (G16G B1)", 1024u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M4 (G16G B1)", 1025u, 128));
  CHECK(omarchy::sdpa_online_rope_default("Apple M4 (G16G B1)", 1024u, 128, false));
  CHECK(omarchy::sdpa_online_rope_default("Apple M4 (G16G B1)", 4096u, 256, true));
  CHECK(!omarchy::sdpa_online_rope_default("Apple M4 (G16G B1)", 4097u, 256, true));
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16896u &&
      (caps.subgroup_operations & kFeatures) == kFeatures;
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int H = 32;
  const int KVH = 8;
  const int D = 128;
  const int CAP = 64;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  array xq_4d = astype(
      random::normal(Shape{1, H, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xk_4d = astype(
      random::normal(Shape{1, KVH, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xq_pre = astype(
      random::normal(Shape{1, 1, H, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xk_pre = astype(
      random::normal(Shape{1, 1, KVH, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16, stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16, stream);
  array keys_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array values_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  std::vector<float> xv_float(128, 0.125f);
  array xv = astype(array(xv_float.data(), {1, 128}, float32), bfloat16, stream);
  array wq_proj = transpose(
      astype(
          random::normal(Shape{H * D, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  array wk_proj = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  array wv = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  eval({xq_4d, xk_4d, xq_pre, xk_pre, wq, wk, keys_init, values_init, xv, wq_proj, wk_proj, wv});
  sync_stream(stream);
  std::vector<float> keys_host(1 * KVH * CAP * D);
  std::vector<float> values_host(1 * KVH * CAP * D);
  {
    array kf = astype(keys_init, float32, stream);
    array vf = astype(values_init, float32, stream);
    eval({kf, vf});
    sync_stream(stream);
    std::memcpy(keys_host.data(), kf.data<float>(), keys_host.size() * 4);
    std::memcpy(values_host.data(), vf.data<float>(), values_host.size() * 4);
  }
  enum class Mode { inline_norm, folded_norm, plain_rope };
  auto run = [&](Mode mode, int pos, const char* fuse_flag) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", "0", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE", "1", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", fuse_flag, 1);
    array keys_cache = astype(
        array(keys_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array values_cache = astype(
        array(values_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array offset = array(pos, int32);
    array offset_k = array(pos, int32);
    eval({keys_cache, values_cache, offset, offset_k});
    sync_stream(stream);
    const void* keys_before = keys_cache.data<void>();
    array qproj = matmul(xv, wq_proj, stream);
    array kproj = matmul(xv, wk_proj, stream);
    array vproj = matmul(xv, wv, stream);
    array vrow = transpose(
        reshape(vproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array qr(0.0f);
    array kr(0.0f);
    if (mode == Mode::inline_norm) {
      qr = fast::rope_rms_norm(
          xq_4d, D, wq, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
      kr = fast::rope_rms_norm(
          xk_4d, D, wk, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
    } else if (mode == Mode::folded_norm) {
      // Exact Qwen3-4B decode topology: lazy Q/K projections -> reshape ->
      // rms_norm -> transpose -> rope, evaluated with values_out listed first
      // so v_su visits before q_reshape/k_reshape on the tape.
      array q_lazy = reshape(qproj, Shape{1, 1, H, D}, stream);
      array k_lazy = reshape(kproj, Shape{1, 1, KVH, D}, stream);
      array qn = fast::rms_norm(q_lazy, wq, 1e-6f, stream);
      array kn = fast::rms_norm(k_lazy, wk, 1e-6f, stream);
      array qt = transpose(qn, {0, 2, 1, 3}, stream);
      array kt = transpose(kn, {0, 2, 1, 3}, stream);
      qr = fast::rope(qt, D, false, 1000000.0f, 1.0f, offset, std::nullopt, stream);
      kr = fast::rope(kt, D, false, 1000000.0f, 1.0f, offset_k, std::nullopt, stream);
    } else {
      qr = fast::rope(xq_4d, D, false, 1000000.0f, 1.0f, offset, std::nullopt, stream);
      kr = fast::rope(xk_4d, D, false, 1000000.0f, 1.0f, offset_k, std::nullopt, stream);
    }
    const int k_len = pos + 1;
    array keys_out = slice_update(
        keys_cache, kr, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    array values_out = slice_update(
        values_cache, vrow, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    keys_cache = array(0.0f);
    values_cache = array(0.0f);
    array k_view = slice(keys_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array v_view = slice(values_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array attn = fast::scaled_dot_product_attention(
        qr, k_view, v_view, scale, -1, "", std::nullopt, std::nullopt, false, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({values_out, keys_out, attn, qproj, kproj});
    sync_stream(stream);
    uint64_t launched = counters().vk_compute_dispatches.load() - before;
    int64_t last_k = counters().last_dispatched_kernel.load();
    return std::make_tuple(
        attn, keys_out, values_out, launched, last_k,
        keys_out.data<void>() == keys_before);
  };
  for (Mode mode : {Mode::inline_norm, Mode::folded_norm, Mode::plain_rope}) {
    for (int pos : {0, 36}) {
      auto [a_off, k_off, v_off, n_off, lk_off, ip_off] = run(mode, pos, "0");
      auto [a_on, k_on, v_on, n_on, lk_on, ip_on] = run(mode, pos, "1");
      INFO("mode=" << static_cast<int>(mode) << " pos=" << pos);
      if (ready) {
        CHECK(ip_on);
        CHECK_EQ(n_on + 2, n_off);
        CHECK_EQ(
            lk_on,
            static_cast<int64_t>(
                omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128));
      }
      expect_bit_exact(a_off, a_on, stream);
      expect_bit_exact(k_off, k_on, stream);
      expect_bit_exact(v_off, v_on, stream);
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("sdpa online rope batch2: keys-direct window, per-row dispatch, bit-exact") {
  // Batched decode: no GEMV group forms (flat-x contract), so the pair
  // can only go keys-direct and the fused kernel runs once per batch
  // row. The values member takes the ordinary path.
  // Known-flaky on this rig under load (assertion count wobbles between
  // identical baseline runs); a failure here is not a regression signal.
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16896u &&
      (caps.subgroup_operations & kFeatures) == kFeatures;
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int B = 2;
  const int H = 32;
  const int KVH = 8;
  const int D = 128;
  const int CAP = 64;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  array xq_4d = astype(
      random::normal(Shape{B, H, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xk_4d = astype(
      random::normal(Shape{B, KVH, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array keys_init = astype(
      random::normal(Shape{B, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array values_init = astype(
      random::normal(Shape{B, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array xv = astype(
      random::normal(Shape{B, 128}, float32, std::nullopt, stream),
      bfloat16, stream);
  array wv = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  eval({xq_4d, xk_4d, keys_init, values_init, xv, wv});
  sync_stream(stream);
  std::vector<float> keys_host(B * KVH * CAP * D);
  std::vector<float> values_host(B * KVH * CAP * D);
  {
    array kf = astype(keys_init, float32, stream);
    array vf = astype(values_init, float32, stream);
    eval({kf, vf});
    sync_stream(stream);
    std::memcpy(keys_host.data(), kf.data<float>(), keys_host.size() * 4);
    std::memcpy(values_host.data(), vf.data<float>(), values_host.size() * 4);
  }
  auto run = [&](int pos, const char* fuse_flag) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE", "1", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", fuse_flag, 1);
    array keys_cache = astype(
        array(keys_host.data(), {B, KVH, CAP, D}, float32), bfloat16, stream);
    array values_cache = astype(
        array(values_host.data(), {B, KVH, CAP, D}, float32), bfloat16, stream);
    array offset = array(pos, int32);
    array offset_k = array(pos, int32);
    eval({keys_cache, values_cache, offset, offset_k});
    sync_stream(stream);
    array vproj = matmul(xv, wv, stream);
    array vrow = transpose(
        reshape(vproj, Shape{B, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array qr = fast::rope(
        xq_4d, D, false, 1000000.0f, 1.0f, offset, std::nullopt, stream);
    array kr = fast::rope(
        xk_4d, D, false, 1000000.0f, 1.0f, offset_k, std::nullopt, stream);
    const int k_len = pos + 1;
    array keys_out = slice_update(
        keys_cache, kr, Shape{0, 0, pos, 0}, Shape{B, KVH, k_len, D}, stream);
    array values_out = slice_update(
        values_cache, vrow, Shape{0, 0, pos, 0}, Shape{B, KVH, k_len, D}, stream);
    keys_cache = array(0.0f);
    values_cache = array(0.0f);
    array k_view = slice(
        keys_out, Shape{0, 0, 0, 0}, Shape{B, KVH, k_len, D}, stream);
    array v_view = slice(
        values_out, Shape{0, 0, 0, 0}, Shape{B, KVH, k_len, D}, stream);
    array attn = fast::scaled_dot_product_attention(
        qr, k_view, v_view, scale, -1, "", std::nullopt, std::nullopt, false, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({values_out, keys_out, attn, vproj});
    sync_stream(stream);
    uint64_t launched = counters().vk_compute_dispatches.load() - before;
    int64_t last_k = counters().last_dispatched_kernel.load();
    return std::make_tuple(attn, keys_out, values_out, launched, last_k);
  };
  for (int pos : {0, 36}) {
    auto [a_off, k_off, v_off, n_off, lk_off] = run(pos, "0");
    auto [a_on, k_on, v_on, n_on, lk_on] = run(pos, "1");
    INFO("pos=" << pos);
    if (ready) {
      // Folded arm: q_rope and k_rope skip and the SDPA kernel
      // dispatches once per batch row, so fewer launches than the
      // unfused arm and a different last kernel than the plain decode
      // SDPA.
      CHECK_LT(n_on, n_off);
      CHECK_NE(lk_on, lk_off);
    }
    expect_bit_exact(a_off, a_on, stream);
    expect_bit_exact(k_off, k_on, stream);
    expect_bit_exact(v_off, v_on, stream);
  }
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("inkling qkvr norm stores the k/v rows into the cache windows") {
  // Inkling decode: the K and V outputs of one QKVR head-norm node feed a
  // SliceUpdate pair. The norm kernel stores both rows straight into the
  // cache windows, which deletes the pair's paste dispatch, and k and v
  // become views of those windows. Covers the plain and the K/V-conv
  // kernels and the transpose_qkv layout (heads ahead of the token axis,
  // re-indexed back by a view), each in place over three plan-cache
  // replays at fresh offsets, on a copy (the caller still holds the
  // caches), and with a cache grown in the same eval, which keeps the
  // paste dispatch.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int Hq = 8, Hkv = 2, D = 128, Dr = 16, K = 4, C = Hkv * D, CAP = 64;
  const float inv_scale = 1.0f / std::sqrt(static_cast<float>(K + 1));
  auto make = [&](Shape shape, float scale) {
    return astype(
        random::normal(shape, float32, std::nullopt, stream) * scale,
        bfloat16,
        stream);
  };
  array q = make({1, 1, Hq, D}, 2.0f);
  array qs = make({Hq, D}, 1.0f);
  array k = make({1, 1, Hkv, D}, 2.0f);
  array v = make({1, 1, Hkv, D}, 1.5f);
  array r = make({1, 1, Hq, Dr}, 2.0f);
  array rs = make({Hq, Dr}, 1.0f);
  array kst = make({1, K - 1, C}, 1.0f);
  array vst = make({1, K - 1, C}, 1.0f);
  array kw = make({C, K, 1}, 0.5f);
  array vw = make({C, K, 1}, 0.5f);
  array kc_init = make({1, Hkv, CAP, D}, 1.0f);
  array vc_init = make({1, Hkv, CAP, D}, 1.0f);
  eval({q, qs, k, v, r, rs, kst, vst, kw, vw, kc_init, vc_init});
  sync_stream(stream);
  const bool fused = !fast::InklingQkvrConvNorm::use_fallback(stream);
  // One decode step: the norm (mode 0 plain, 1 K/V conv, 2 plain with
  // transpose_qkv), then both cache writes at |pos|. Returns {keys, values,
  // q, r, k, v}; evaluating the caches evaluates the norm's outputs too.
  auto step = [&](const array& kc, const array& vc, int pos, int mode) {
    auto outs = mode == 1
        ? fast::inkling_qkvr_conv_norm(
              q, qs, k, v, r, rs, kst, kw, vst, vw, 10.0f, 8.0f, inv_scale,
              1.0f, 1e-6f, false, stream)
        : fast::inkling_qkvr_norm(
              q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, mode == 2, stream);
    // (1, Hkv, 1, D) either way; mode 2's k is already head-major.
    const std::vector<int> axes =
        mode == 2 ? std::vector<int>{2, 1, 0, 3} : std::vector<int>{0, 2, 1, 3};
    const Shape start{0, 0, pos, 0};
    const Shape stop{1, Hkv, pos + 1, D};
    return std::vector<array>{
        slice_update(kc, transpose(outs[1], axes, stream), start, stop, stream),
        slice_update(vc, transpose(outs[2], axes, stream), start, stop, stream),
        outs[0],
        outs[3],
        outs[1],
        outs[2]};
  };
  // A cache in a buffer of its own: copy() shares the source's buffer, so
  // its result is never donatable while the source lives. The f32 round
  // trip is exact for bf16.
  auto fresh = [&](const array& init) {
    array cache = astype(astype(init, float32, stream), bfloat16, stream);
    eval({cache});
    sync_stream(stream);
    return cache;
  };
  auto run_caches = [&](const std::vector<array>& outs) {
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval({outs[0], outs[1]});
    sync_stream(stream);
    return counters().vk_compute_dispatches.load() - before;
  };
  auto expect_same = [&](const std::vector<array>& a,
                         const std::vector<array>& b) {
    REQUIRE_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
      INFO("output " << i);
      expect_bit_exact(a[i], b[i], stream);
    }
  };
  // Float copies of a step's norm outputs: k and v can be views of the
  // caches, and holding them into the next step would keep that step from
  // donating the caches.
  auto snapshot = [&](const std::vector<array>& outs) {
    std::vector<array> snaps;
    for (size_t j = 2; j < outs.size(); ++j) {
      snaps.push_back(astype(outs[j], float32, stream));
    }
    eval(snaps);
    sync_stream(stream);
    return snaps;
  };
  setenv("MLX_OMARCHY_FOLD_PLAN_CACHE", "1", 1);
  for (int mode : {0, 1, 2}) {
    INFO("mode=" << mode);
    // In place: the caches are donated at every step, so each keeps its
    // buffer. Steps 2 and 3 replay the cached plan, which marks the pair
    // again at the fresh offset.
    std::vector<array> seq[2];
    std::vector<uint64_t> counts[2];
    for (int arm = 0; arm < 2; ++arm) {
      setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
      omarchy::clear_fold_plan_cache();
      array kc = fresh(kc_init);
      array vc = fresh(vc_init);
      uint64_t replay_hits = 0;
      for (int pos : {5, 6, 7}) {
        auto outs = step(kc, vc, pos, mode);
        const void* k_buf = kc.buffer().ptr();
        const void* v_buf = vc.buffer().ptr();
        kc = array(0.0f);
        vc = array(0.0f);
        const uint64_t hits = omarchy::fold_plan_cache_stats().hits;
        counts[arm].push_back(run_caches(outs));
        if (pos > 5) {
          replay_hits += omarchy::fold_plan_cache_stats().hits - hits;
        }
        CHECK(outs[0].buffer().ptr() == k_buf);
        CHECK(outs[1].buffer().ptr() == v_buf);
        for (auto& snap : snapshot(outs)) {
          seq[arm].push_back(std::move(snap));
        }
        kc = outs[0];
        vc = outs[1];
      }
      CHECK_GE(replay_hits, 2u);
      seq[arm].push_back(kc);
      seq[arm].push_back(vc);
    }
    expect_same(seq[0], seq[1]);
    if (fused) {
      for (size_t i = 0; i < 3; ++i) {
        CHECK_EQ(counts[1][i] + 1u, counts[0][i]);
      }
    }
    // On a copy: the caller still holds the caches, which keep their
    // rows, and the updated caches are fresh buffers.
    std::vector<array> copied[2];
    uint64_t copy_counts[2];
    for (int arm = 0; arm < 2; ++arm) {
      setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
      array kc = fresh(kc_init);
      array vc = fresh(vc_init);
      copied[arm] = step(kc, vc, 9, mode);
      copy_counts[arm] = run_caches(copied[arm]);
      CHECK(copied[arm][0].buffer().ptr() != kc.buffer().ptr());
      CHECK(copied[arm][1].buffer().ptr() != vc.buffer().ptr());
      expect_bit_exact(kc, kc_init, stream);
      expect_bit_exact(vc, vc_init, stream);
    }
    expect_same(copied[0], copied[1]);
    if (fused) {
      CHECK_EQ(copy_counts[1] + 1u, copy_counts[0]);
    }
    // A cache grown in the same eval is not ready when the norm runs, so
    // the pair keeps its paste dispatch.
    std::vector<array> grown[2];
    uint64_t grow_counts[2];
    for (int arm = 0; arm < 2; ++arm) {
      setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
      const array pad = zeros({1, Hkv, CAP, D}, bfloat16, stream);
      array kc = concatenate({fresh(kc_init), pad}, 2, stream);
      array vc = concatenate({fresh(vc_init), pad}, 2, stream);
      grown[arm] = step(kc, vc, CAP + 1, mode);
      kc = array(0.0f);
      vc = array(0.0f);
      grow_counts[arm] = run_caches(grown[arm]);
    }
    expect_same(grown[0], grown[1]);
    CHECK_EQ(grow_counts[0], grow_counts[1]);
  }
  unsetenv("MLX_OMARCHY_KV_DIRECT");
  unsetenv("MLX_OMARCHY_FOLD_PLAN_CACHE");
}

// A Q4 decode step's q/k/v projections store the new rows straight into the
// caches. Binding the window gives each cache SliceUpdate its storage when
// the projections fire, before the SliceUpdate's own turn, which still reads
// its inputs to alias the cache: releasing the fired plan must not have
// cleared them.
TEST_CASE("q4 qkv projections store the k/v rows into owned caches in place") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  constexpr int K = 512, H = 4, D = 128, CAP = 32;
  auto make = [&](Shape shape, float scale) {
    return astype(
        random::normal(shape, float32, std::nullopt, stream) * scale,
        bfloat16,
        stream);
  };
  std::vector<std::vector<array>> proj;
  for (int i = 0; i < 3; ++i) {
    proj.push_back(quantize(
        make({H * D, K}, 0.05f), 64, 4, "affine", std::nullopt, stream));
  }
  array q_weight = make({D}, 1.0f), k_weight = make({D}, 1.0f);
  array kc_init = make({1, H, CAP, D}, 1.0f), vc_init = make({1, H, CAP, D}, 1.0f);
  std::vector<array> xs;
  for (int i = 0; i < 3; ++i) {
    xs.push_back(make({1, 1, K}, 1.0f));
  }
  std::vector<array> leaves{q_weight, k_weight, kc_init, vc_init};
  for (const auto& p : proj) {
    leaves.insert(leaves.end(), p.begin(), p.end());
  }
  leaves.insert(leaves.end(), xs.begin(), xs.end());
  eval(leaves);
  sync_stream(stream);
  auto fresh = [&](const array& init) {
    array cache = astype(astype(init, float32, stream), bfloat16, stream);
    eval({cache});
    sync_stream(stream);
    return cache;
  };
  auto step = [&](const array& x, const array& kc, const array& vc, int pos) {
    auto heads = [&](int i) {
      return transpose(
          reshape(
              quantized_matmul(
                  x, proj[i][0], proj[i][1], proj[i][2], true, 64, 4, "affine",
                  std::nullopt, stream),
              Shape{1, 1, H, D},
              stream),
          {0, 2, 1, 3},
          stream);
    };
    auto rope = [&](const array& h, const array& w) {
      return fast::rope(
          fast::rms_norm(h, w, 1e-6f, stream), D, false, 10000.0f, 1.0f, pos,
          std::nullopt, stream);
    };
    array q = rope(heads(0), q_weight);
    array k = rope(heads(1), k_weight);
    const Shape lo{0, 0, pos, 0}, hi{1, H, pos + 1, D};
    return std::vector<array>{
        slice_update(kc, k, lo, hi, stream),
        slice_update(vc, heads(2), lo, hi, stream),
        q};
  };
  std::vector<array> rows[2];
  int in_place = 0;
  for (int arm = 0; arm < 2; ++arm) {
    setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
    omarchy::clear_fold_plan_cache();
    array kc = fresh(kc_init);
    array vc = fresh(vc_init);
    for (int i = 0; i < 3; ++i) {
      auto outs = step(xs[i], kc, vc, 5 + i);
      const void* k_buf = kc.buffer().ptr();
      kc = array(0.0f);
      vc = array(0.0f);
      eval(outs);
      sync_stream(stream);
      in_place += arm == 1 && outs[0].buffer().ptr() == k_buf;
      kc = outs[0];
      vc = outs[1];
      rows[arm].push_back(outs[2]);
    }
    rows[arm].push_back(kc);
    rows[arm].push_back(vc);
  }
  unsetenv("MLX_OMARCHY_KV_DIRECT");
  CHECK_EQ(in_place, 3);
  for (size_t i = 0; i < rows[0].size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(rows[0][i], rows[1][i], stream);
  }
}

TEST_CASE("inkling qkvr norm stores multi-token k/v rows into cache windows") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int Hq = 8, Hkv = 8, D = 128, Dr = 16, CAP = 64;
  auto make = [&](Shape shape, float scale) {
    return astype(
        random::normal(shape, float32, std::nullopt, stream) * scale,
        bfloat16,
        stream);
  };
  auto fresh = [&](const array& init) {
    array cache = astype(astype(init, float32, stream), bfloat16, stream);
    eval({cache});
    sync_stream(stream);
    return cache;
  };
  auto run_caches = [&](const std::vector<array>& outs) {
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval({outs[0], outs[1]});
    sync_stream(stream);
    return counters().vk_compute_dispatches.load() - before;
  };
  auto expect_same = [&](const std::vector<array>& a,
                         const std::vector<array>& b) {
    REQUIRE_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
      INFO("output " << i);
      expect_bit_exact(a[i], b[i], stream);
    }
  };
  auto snapshot = [&](const std::vector<array>& outs) {
    std::vector<array> snaps;
    for (size_t j = 2; j < outs.size(); ++j) {
      snaps.push_back(astype(outs[j], float32, stream));
    }
    eval(snaps);
    sync_stream(stream);
    return snaps;
  };
  const bool sg32 = !fast::InklingQkvrConvNorm::use_fallback(stream);
  array qs = make({Hq, D}, 1.0f);
  array rs = make({Hq, Dr}, 1.0f);
  array kc_init = make({1, Hkv, CAP, D}, 1.0f);
  array vc_init = make({1, Hkv, CAP, D}, 1.0f);
  eval({qs, rs, kc_init, vc_init});
  sync_stream(stream);

  setenv("MLX_OMARCHY_FOLD_PLAN_CACHE", "1", 1);
  setenv("MLX_OMARCHY_KV_DIRECT_MULTITOKEN", "1", 1);
  // Cover both L=5 and Hkv==L==8 with transpose_qkv=true (direct empty view
  // chain, Inkling-2-Mini MTP verify) and transpose_qkv=false (transpose0213).
  for (int L : {5, 8}) {
    array q = make({1, L, Hq, D}, 2.0f);
    array k = make({1, L, Hkv, D}, 2.0f);
    array v = make({1, L, Hkv, D}, 1.5f);
    array r = make({1, L, Hq, Dr}, 2.0f);
    eval({q, k, v, r});
    sync_stream(stream);
    for (bool tqkv : {true, false}) {
      INFO("L=" << L << " tqkv=" << tqkv);
      auto step = [&](const array& kc, const array& vc, int pos) {
        auto outs = fast::inkling_qkvr_norm(
            q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, tqkv, stream);
        array ku = tqkv ? outs[1] : transpose(outs[1], {0, 2, 1, 3}, stream);
        array vu = tqkv ? outs[2] : transpose(outs[2], {0, 2, 1, 3}, stream);
        const Shape start{0, 0, pos, 0};
        const Shape stop{1, Hkv, pos + L, D};
        return std::vector<array>{
            slice_update(kc, ku, start, stop, stream),
            slice_update(vc, vu, start, stop, stream),
            outs[0],
            outs[3],
            outs[1],
            outs[2]};
      };
      std::vector<array> seq[2];
      std::vector<uint64_t> counts[2];
      for (int arm = 0; arm < 2; ++arm) {
        setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
        omarchy::clear_fold_plan_cache();
        array kc = fresh(kc_init);
        array vc = fresh(vc_init);
        uint64_t replay_hits = 0;
        for (int pos : {4, 16, 28}) {
          auto outs = step(kc, vc, pos);
          const void* k_buf = kc.buffer().ptr();
          const void* v_buf = vc.buffer().ptr();
          kc = array(0.0f);
          vc = array(0.0f);
          const uint64_t hits = omarchy::fold_plan_cache_stats().hits;
          counts[arm].push_back(run_caches(outs));
          if (pos > 4) {
            replay_hits += omarchy::fold_plan_cache_stats().hits - hits;
          }
          CHECK(outs[0].buffer().ptr() == k_buf);
          CHECK(outs[1].buffer().ptr() == v_buf);
          for (auto& snap : snapshot(outs)) {
            seq[arm].push_back(std::move(snap));
          }
          kc = outs[0];
          vc = outs[1];
        }
        CHECK_GE(replay_hits, 2u);
        seq[arm].push_back(kc);
        seq[arm].push_back(vc);
      }
      expect_same(seq[0], seq[1]);
      if (sg32) {
        for (size_t i = 0; i < 3; ++i) {
          CHECK_EQ(counts[1][i] + 1u, counts[0][i]);
        }
      }
    }
  }
  // Negative 1: Hkv == L == 8 with transpose_qkv=false and NO transpose must
  // NOT claim direct windows (keeps paste dispatch and stays bit-exact).
  {
    const int L = 8;
    array q = make({1, L, Hq, D}, 2.0f);
    array k = make({1, L, Hkv, D}, 2.0f);
    array v = make({1, L, Hkv, D}, 1.5f);
    array r = make({1, L, Hq, Dr}, 2.0f);
    eval({q, k, v, r});
    sync_stream(stream);
    std::vector<array> res[2];
    uint64_t dc[2];
    for (int arm = 0; arm < 2; ++arm) {
      setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
      omarchy::clear_fold_plan_cache();
      array kc = fresh(kc_init);
      array vc = fresh(vc_init);
      auto outs = fast::inkling_qkvr_norm(
          q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, false, stream);
      res[arm] = {
          slice_update(
              kc, outs[1], Shape{0, 0, 4, 0}, Shape{1, Hkv, 4 + L, D}, stream),
          slice_update(
              vc, outs[2], Shape{0, 0, 4, 0}, Shape{1, Hkv, 4 + L, D}, stream)};
      kc = array(0.0f);
      vc = array(0.0f);
      dc[arm] = run_caches(res[arm]);
    }
    expect_same(res[0], res[1]);
    CHECK_EQ(dc[0], dc[1]);
  }
  // Negative 2: non-unit time stride (step=2) must NOT claim direct windows.
  {
    const int L = 4;
    array q = make({1, L, Hq, D}, 2.0f);
    array k = make({1, L, Hkv, D}, 2.0f);
    array v = make({1, L, Hkv, D}, 1.5f);
    array r = make({1, L, Hq, Dr}, 2.0f);
    eval({q, k, v, r});
    sync_stream(stream);
    std::vector<array> res[2];
    uint64_t dc[2];
    for (int arm = 0; arm < 2; ++arm) {
      setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
      omarchy::clear_fold_plan_cache();
      array kc = fresh(kc_init);
      array vc = fresh(vc_init);
      auto outs = fast::inkling_qkvr_norm(
          q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, true, stream);
      res[arm] = {
          slice_update(
              kc, outs[1], Shape{0, 0, 4, 0}, Shape{1, Hkv, 4 + 2 * L, D},
              Shape{1, 1, 2, 1}, stream),
          slice_update(
              vc, outs[2], Shape{0, 0, 4, 0}, Shape{1, Hkv, 4 + 2 * L, D},
              Shape{1, 1, 2, 1}, stream)};
      kc = array(0.0f);
      vc = array(0.0f);
      dc[arm] = run_caches(res[arm]);
    }
    expect_same(res[0], res[1]);
    CHECK_EQ(dc[0], dc[1]);
  }
  // Negative 3: same-numel reshape changing (Hkv, L, D) must NOT claim direct
  // windows because dispatch indexes the window using producer dimensions.
  {
    const int L = 4;
    array q = make({1, L, Hq, D}, 2.0f);
    array k = make({1, L, Hkv, D}, 2.0f);
    array v = make({1, L, Hkv, D}, 1.5f);
    array r = make({1, L, Hq, Dr}, 2.0f);
    array kc_alt = make({1, Hkv / 2, CAP, D}, 1.0f);
    array vc_alt = make({1, Hkv / 2, CAP, D}, 1.0f);
    eval({q, k, v, r, kc_alt, vc_alt});
    sync_stream(stream);
    std::vector<array> res[2];
    uint64_t dc[2];
    for (int arm = 0; arm < 2; ++arm) {
      setenv("MLX_OMARCHY_KV_DIRECT", arm == 0 ? "0" : "1", 1);
      omarchy::clear_fold_plan_cache();
      array kc = fresh(kc_alt);
      array vc = fresh(vc_alt);
      auto outs = fast::inkling_qkvr_norm(
          q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, true, stream);
      array ku = reshape(outs[1], {1, Hkv / 2, L * 2, D}, stream);
      array vu = reshape(outs[2], {1, Hkv / 2, L * 2, D}, stream);
      res[arm] = {
          slice_update(
              kc, ku, Shape{0, 0, 4, 0}, Shape{1, Hkv / 2, 4 + L * 2, D}, stream),
          slice_update(
              vc, vu, Shape{0, 0, 4, 0}, Shape{1, Hkv / 2, 4 + L * 2, D}, stream)};
      kc = array(0.0f);
      vc = array(0.0f);
      dc[arm] = run_caches(res[arm]);
    }
    expect_same(res[0], res[1]);
    CHECK_EQ(dc[0], dc[1]);
  }
  unsetenv("MLX_OMARCHY_KV_DIRECT");
  unsetenv("MLX_OMARCHY_KV_DIRECT_MULTITOKEN");
  unsetenv("MLX_OMARCHY_FOLD_PLAN_CACHE");
}
TEST_CASE("fused add+rmsnorm pair matches composed path bit-exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // Strided Apple row, composed fallback, and all three register widths.
  for (Shape shape : {Shape{4, 256}, Shape{1, 512}, Shape{1, 2048},
                      Shape{2, 2048}, Shape{1, 2560}, Shape{1, 4096}}) {
    // Materialize x, r, w ONCE per shape so the baseline and candidate
    // graphs consume the identical tensors (w8E review of #944: fresh
    // random::normal inside forward() gave the two arms different
    // inputs and the bit-exact compare meant nothing).
    array x = astype(
        random::normal(shape, float32, std::nullopt, stream), bfloat16,
        stream);
    array r = astype(
        random::normal(shape, float32, std::nullopt, stream), bfloat16,
        stream);
    array w = astype(
        random::normal(Shape{shape.back()}, float32, std::nullopt, stream),
        bfloat16, stream);
    eval({x, r, w});
    sync_stream(stream);
    std::vector<QuantizedLinear> qkv;
    if (shape == Shape{1, 2048}) {
      for (int n : {256, 128, 128}) {
        qkv.push_back(make_linear(n, shape.back(), bfloat16, stream));
      }
    }
    auto forward = [&]() {
      array h = add(x, r, stream);
      array out = fast::rms_norm(h, w, 1e-5, stream);
      std::vector<array> outputs{h, out};
      for (const auto& projection : qkv) {
        outputs.push_back(project(out, projection, stream));
      }
      return outputs;
    };
    auto run = [&]() {
      auto outs = forward();
      eval(outs);
      sync_stream(stream);
      return outs;
    };

    setenv("MLX_OMARCHY_ADD_NORM_FUSE", "0", 1);
    auto baseline = run();
    uint64_t before = counters().vk_compute_dispatches.load();
    // Rebuild fresh nodes and eval them: the off arm dispatches the
    // composed add + norm pair as two kernels.
    auto off_again = forward();
    eval(off_again);
    sync_stream(stream);
    uint64_t per_node =
        counters().vk_compute_dispatches.load() - before;

    setenv("MLX_OMARCHY_ADD_NORM_FUSE", "1", 1);
    auto candidate = run();
    before = counters().vk_compute_dispatches.load();
    auto on_again = forward();
    eval(on_again);
    sync_stream(stream);
    uint64_t fused = counters().vk_compute_dispatches.load() - before;

    INFO("shape ", shape, " per_node ", per_node, " fused ", fused);
    // On Apple the default 2048-wide QKV case must exercise the fused shader.
    const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
    const bool expect_pair = !qkv.empty() && omarchy::is_apple_driver_id(caps.driver_id) &&
        std::getenv("MLX_OMARCHY_NORM_APPLE") == nullptr;
    if (expect_pair || fused != per_node) {
      CHECK_EQ(fused, per_node - 1);
    }
    for (size_t i = 0; i < baseline.size(); ++i) {
      INFO("output ", i);
      expect_bit_exact(
          view(baseline[i], uint16, stream), view(candidate[i], uint16, stream), stream);
    }
  }
  unsetenv("MLX_OMARCHY_ADD_NORM_FUSE");
}

// A fold plan releases its stashed member refs once when it reaches its
// final state, not once per later tape node. release_completed() runs
// on every node eval; the released flag bounds each plan's release
// block to a single execution. Before the flag, a plan done at node k
// was re-released by every one of the remaining tape nodes; before the
// release path existed the counter never moved at all. Both ancestors
// fail this check.
TEST_CASE("completed fold plan releases its member refs exactly once") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  Shape shape{2, 2048};
  array x = astype(
      random::normal(shape, float32, std::nullopt, stream), bfloat16,
      stream);
  array r = astype(
      random::normal(shape, float32, std::nullopt, stream), bfloat16,
      stream);
  array w = astype(
      random::normal(Shape{shape.back()}, float32, std::nullopt, stream),
      bfloat16, stream);
  eval({x, r, w});
  sync_stream(stream);
  // The pair's plan completes at the add's tape position; the trailing
  // elementwise nodes give release_completed() more nodes to sweep.
  // First confirm the fold fired on this device (one dispatch saved
  // vs the unfused run), then count release-block executions.
  auto forward = [&]() {
    array h = add(x, r, stream);
    array out = fast::rms_norm(h, w, 1e-5, stream);
    array tail = add(out, r, stream);
    array tail2 = add(tail, x, stream);
    return std::vector<array>{out, multiply(tail2, tail2, stream)};
  };
  setenv("MLX_OMARCHY_ADD_NORM_FUSE", "0", 1);
  auto off = forward();
  eval(off);
  sync_stream(stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  auto off2 = forward();
  eval(off2);
  sync_stream(stream);
  uint64_t per_node = counters().vk_compute_dispatches.load() - before;
  setenv("MLX_OMARCHY_ADD_NORM_FUSE", "1", 1);
  auto on = forward();
  eval(on);
  sync_stream(stream);
  before = counters().vk_compute_dispatches.load();
  omarchy::reset_test_release_count();
  auto on2 = forward();
  eval(on2);
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;
  INFO("per_node ", per_node, " fused ", fused,
       " releases ", omarchy::test_release_count());
  if (fused < per_node) {
    // The fold fired: exactly one plan ran its release block, once,
    // despite the trailing nodes each re-running the sweep.
    CHECK_EQ(omarchy::test_release_count(), 1);
  } else {
    skip("fold gate refused on this device; release-count check skipped.");
  }
  unsetenv("MLX_OMARCHY_ADD_NORM_FUSE");
}

namespace {
// bf16 row from raw bits: normal values times `scale`, fixed seed.
array norm_add_row(int width, uint32_t seed, float scale, bool specials) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<uint16_t> bits(width);
  for (auto& b : bits) {
    float v = dist(gen);
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    b = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  if (specials) {
    bits[3] = 0x8000; // -0.0
    bits[5] = 0x7fc1; // NaN with a payload
    bits[7] = 0x7f80; // +inf
  }
  return view(array(bits.data(), Shape{1, 1, width}, uint16), bfloat16);
}

// The raw words: NaN payloads and the sign of zero count too.
void expect_same_words(const array& a, const array& b, Stream stream) {
  expect_bit_exact(view(a, uint16, stream), view(b, uint16, stream), stream);
}
} // namespace

TEST_CASE("norm+add(+norm) fold matches the separate kernels bit-exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  constexpr int kLayers = 4;
  for (int width : {1536, 1152, 1000, 513}) {
    for (bool next : {true, false}) {
      for (bool residual_first : {true, false}) {
        for (int kind = 0; kind < 4; ++kind) {
          const float scale = std::array<float, 4>{1.0f, 1e-3f, 3e4f, 1.0f}[kind];
          std::vector<array> x, r, w1, w2;
          for (int l = 0; l < kLayers; ++l) {
            const uint32_t s = 1000u * kind + 10u * l;
            x.push_back(norm_add_row(width, s + 1, scale, false));
            r.push_back(norm_add_row(width, s + 2, 4.0f * scale, kind == 3 && l == 2));
            w1.push_back(reshape(norm_add_row(width, s + 3, 1.0f, false), {width}));
            w2.push_back(reshape(norm_add_row(width, s + 4, 1.0f, false), {width}));
          }
          for (auto* group : {&x, &r, &w1, &w2}) {
            eval(*group);
          }
          sync_stream(stream);
          auto forward = [&]() {
            std::vector<array> outs;
            array h = x[0];
            for (int l = 0; l < kLayers; ++l) {
              array p = fast::rms_norm(next ? h : x[l], w1[l], 1e-6, stream);
              array s = residual_first ? add(r[l], p, stream) : add(p, r[l], stream);
              outs.push_back(s);
              if (next) {
                h = fast::rms_norm(s, w2[l], 1e-5, stream);
                outs.push_back(h);
              }
            }
            return outs;
          };
          auto run = [&](uint64_t& dispatches) {
            auto outs = forward();
            const uint64_t before = counters().vk_compute_dispatches.load();
            eval(outs);
            sync_stream(stream);
            dispatches = counters().vk_compute_dispatches.load() - before;
            return outs;
          };
          uint64_t separate = 0, first = 0, replayed = 0;
          setenv("MLX_OMARCHY_NORM_ADD_NORM", "0", 1);
          auto baseline = run(separate);
          setenv("MLX_OMARCHY_NORM_ADD_NORM", "1", 1);
          auto candidate = run(first);
          // Asked after the eval: environment reads are cached per eval.
          const bool folds = omarchy::norm_add_fold_enabled(stream, width, 1);
          auto again = run(replayed); // through the plan cache
          INFO("width ", width, " next ", next, " residual_first ", residual_first, " kind ", kind, " separate ", separate, " folded ", first, " ", replayed);
          if (folds) {
            CHECK_EQ(first, uint64_t(kLayers));
            CHECK_EQ(replayed, uint64_t(kLayers));
            CHECK_GT(separate, first);
          } else {
            CHECK_EQ(first, separate);
          }
          for (size_t i = 0; i < baseline.size(); ++i) {
            INFO("output ", i);
            expect_same_words(baseline[i], candidate[i], stream);
            expect_same_words(baseline[i], again[i], stream);
          }
        }
      }
    }
  }
  unsetenv("MLX_OMARCHY_NORM_ADD_NORM");
}

TEST_CASE("norm+add fold leaves a first norm with another reader alone") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int width = 1536;
  array x = norm_add_row(width, 1, 1.0f, false);
  array r = norm_add_row(width, 2, 4.0f, false);
  array w = reshape(norm_add_row(width, 3, 1.0f, false), {width});
  eval({x, r, w});
  sync_stream(stream);
  setenv("MLX_OMARCHY_NORM_ADD_NORM", "0", 1);
  array p0 = fast::rms_norm(x, w, 1e-6, stream);
  array s0 = add(r, p0, stream);
  eval({s0, p0});
  sync_stream(stream);
  setenv("MLX_OMARCHY_NORM_ADD_NORM", "1", 1);
  SUBCASE("the first norm is an output of the same eval") {
    array p = fast::rms_norm(x, w, 1e-6, stream);
    array s = add(r, p, stream);
    eval({s, p});
    sync_stream(stream);
    expect_same_words(s0, s, stream);
    expect_same_words(p0, p, stream);
  }
  SUBCASE("the caller reads the first norm in a later eval") {
    array p = fast::rms_norm(x, w, 1e-6, stream);
    array s = add(r, p, stream);
    eval({s});
    sync_stream(stream);
    array later = add(p, p, stream);
    array expected = add(p0, p0, stream);
    eval({later, expected});
    sync_stream(stream);
    expect_same_words(s0, s, stream);
    expect_same_words(expected, later, stream);
  }
  SUBCASE("the add reads the first norm twice") {
    array p = fast::rms_norm(x, w, 1e-6, stream);
    array s = add(p, p, stream);
    array expected = add(p0, p0, stream);
    eval({s, expected});
    sync_stream(stream);
    expect_same_words(expected, s, stream);
  }
  unsetenv("MLX_OMARCHY_NORM_ADD_NORM");
}

TEST_CASE("fused rmsnorm+rmsnorm pair128 matches solo dispatches bit-exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // Shapes: the GDN per-head q/k norm pair ([1,16,128]) is the driver;
  // a 2-row 64-wide and a 4-row 128-wide exercise the row loop and a
  // narrower half-workgroup.
  for (Shape shape : {Shape{1, 16, 128}, Shape{2, 64}, Shape{4, 128}}) {
    // Materialize the inputs once per shape so the off and on arms
    // consume the identical tensors (w8E review of #944).
    array q = astype(
        random::normal(shape, float32, std::nullopt, stream), bfloat16,
        stream);
    array k = astype(
        random::normal(shape, float32, std::nullopt, stream), bfloat16,
        stream);
    array wq = astype(
        random::normal(Shape{shape.back()}, float32, std::nullopt, stream),
        bfloat16, stream);
    array wk = astype(
        random::normal(Shape{shape.back()}, float32, std::nullopt, stream),
        bfloat16, stream);
    eval({q, k, wq, wk});
    sync_stream(stream);
    auto forward = [&]() {
      array qn = fast::rms_norm(q, wq, 1e-6f, stream);
      array kn = fast::rms_norm(k, wk, 1e-6f, stream);
      // One downstream consumer keeps both outputs live on the tape.
      return std::vector<array>{qn, kn, add(qn, kn, stream)};
    };
    auto run = [&]() {
      auto outs = forward();
      eval(outs);
      sync_stream(stream);
      return outs;
    };

    setenv("MLX_OMARCHY_NORM_PAIR128", "0", 1);
    auto baseline = run();
    uint64_t before = counters().vk_compute_dispatches.load();
    auto off_again = forward();
    eval(off_again);
    sync_stream(stream);
    uint64_t per_node =
        counters().vk_compute_dispatches.load() - before;

    setenv("MLX_OMARCHY_NORM_PAIR128", "1", 1);
    auto candidate = run();
    before = counters().vk_compute_dispatches.load();
    auto on_again = forward();
    eval(on_again);
    sync_stream(stream);
    uint64_t fused = counters().vk_compute_dispatches.load() - before;

    INFO("shape ", shape, " per_node ", per_node, " fused ", fused);
    if (omarchy::norm_norm_pair_enabled(
            omarchy::get_command_encoder(stream)
                .device()
                .capabilities()
                .device_name)) {
      // The device admits the fold and this tape has no other anchor
      // op: the pair must dispatch, saving exactly one dispatch.
      CHECK_EQ(fused, per_node - 1);
    } else {
      CHECK_EQ(fused, per_node);
    }
    for (size_t i = 0; i < baseline.size(); ++i) {
      INFO("output ", i);
      expect_bit_exact(baseline[i], candidate[i], stream);
    }
  }
  unsetenv("MLX_OMARCHY_NORM_PAIR128");
}

TEST_CASE("add+norm fold refuses non-contiguous addends, composed matches") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // A transposed addend (row_contiguous=false) must refuse the fold and
  // produce the composed chain's bits, not corrupt output (#944 review).
  // {2048,1} transposed would be trivially contiguous, so use a
  // 2-row tensor transposed to {2,2048} plus a broadcast to the
  // operating shape.
  array xt = astype(
      random::normal(Shape{2048, 2}, float32, std::nullopt, stream),
      bfloat16, stream);
  array x = broadcast_to(transpose(xt, {1, 0}, stream), Shape{2, 2048},
                         stream);
  array r = astype(
      random::normal(Shape{2, 2048}, float32, std::nullopt, stream),
      bfloat16, stream);
  array w = astype(
      random::normal(Shape{2048}, float32, std::nullopt, stream), bfloat16,
      stream);
  eval({x, r, w});
  sync_stream(stream);
  auto forward = [&]() {
    array h = add(x, r, stream);
    array out = fast::rms_norm(h, w, 1e-5, stream);
    return std::vector<array>{h, out};
  };
  setenv("MLX_OMARCHY_ADD_NORM_FUSE", "0", 1);
  auto baseline = forward();
  eval(baseline);
  sync_stream(stream);
  setenv("MLX_OMARCHY_ADD_NORM_FUSE", "1", 1);
  auto candidate = forward();
  eval(candidate);
  sync_stream(stream);
  for (size_t i = 0; i < baseline.size(); ++i) {
    INFO("output ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_ADD_NORM_FUSE");
}

TEST_CASE("sdpa outgate and online-rope hd256: bit-exact output and k_cache") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool online_ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 17152u &&
      (caps.subgroup_operations & kFeatures) == kFeatures;
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int H = 8;
  const int KVH = 2;
  const int D = 256;
  const int ROPE_DIMS = 64;
  const int CAP = 512;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<float> xv_float(128, 0.125f);
  array xv = astype(array(xv_float.data(), {1, 128}, float32), bfloat16, stream);
  array wq_proj = transpose(
      astype(
          random::normal(Shape{H * D * 2, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  array wk_proj = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  array wv_proj = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16, stream),
      stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16, stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream), bfloat16, stream);
  array keys_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array values_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  eval({xv, wq_proj, wk_proj, wv_proj, wq, wk, keys_init, values_init});
  sync_stream(stream);
  std::vector<float> keys_host(1 * KVH * CAP * D);
  std::vector<float> values_host(1 * KVH * CAP * D);
  {
    array kf = astype(keys_init, float32, stream);
    array vf = astype(values_init, float32, stream);
    eval({kf, vf});
    sync_stream(stream);
    std::memcpy(keys_host.data(), kf.data<float>(), keys_host.size() * 4);
    std::memcpy(values_host.data(), vf.data<float>(), values_host.size() * 4);
  }
  auto run = [&](int pos, const char* online_flag, const char* rope_flag,
                 const char* outgate_flag) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", "0", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE", online_flag, 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", rope_flag, 1);
    setenv("MLX_OMARCHY_SDPA_OUTGATE", outgate_flag, 1);
    array keys_cache = astype(
        array(keys_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array values_cache = astype(
        array(values_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array offset = array(pos, int32);
    eval({keys_cache, values_cache, offset});
    sync_stream(stream);
    array qproj = matmul(xv, wq_proj, stream);
    array kproj = matmul(xv, wk_proj, stream);
    array vproj = matmul(xv, wv_proj, stream);
    array qg = reshape(qproj, Shape{1, 1, H, D * 2}, stream);
    auto parts = split(qg, 2, -1, stream);
    array q_t = transpose(parts[0], {0, 2, 1, 3}, stream);
    array k_t = transpose(
        reshape(kproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array v_t = transpose(
        reshape(vproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array qn = fast::rms_norm(q_t, wq, 1e-6f, stream);
    array kn = fast::rms_norm(k_t, wk, 1e-6f, stream);
    array qr = fast::rope(
        qn, ROPE_DIMS, false, 10000000.0f, 1.0f, offset, std::nullopt, stream);
    array kr = fast::rope(
        kn, ROPE_DIMS, false, 10000000.0f, 1.0f, offset, std::nullopt, stream);
    const int k_len = pos + 1;
    array keys_out = slice_update(
        keys_cache, kr, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    array values_out = slice_update(
        values_cache, v_t, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    keys_cache = array(0.0f);
    values_cache = array(0.0f);
    array k_view = slice(keys_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array v_view = slice(values_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array attn = fast::scaled_dot_product_attention(
        qr, k_view, v_view, scale, -1, "", std::nullopt, std::nullopt, false, stream);
    array attn_flat = reshape(
        transpose(attn, {0, 2, 1, 3}, stream), Shape{1, 1, H * D}, stream);
    array gate_flat = reshape(parts[1], Shape{1, 1, H * D}, stream);
    array gated = multiply(attn_flat, sigmoid(gate_flat, stream), stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({values_out, keys_out, gated});
    sync_stream(stream);
    uint64_t launched = counters().vk_compute_dispatches.load() - before;
    int64_t last_k = counters().last_dispatched_kernel.load();
    return std::make_tuple(gated, keys_out, launched, last_k);
  };
  // The generic eager chain already folds the sigmoid+multiply
  // pair in each baseline arm, so the outgate/online-rope routes
  // marginal savings shrink by one dispatch under the default
  // planner (MLX_OMARCHY_EAGER_CHAIN=0 restores the old deltas).
  const char* ecs = getenv("MLX_OMARCHY_EAGER_CHAIN");
  const int chain_delta = (ecs && ecs[0] == '0' && ecs[1] == '\0') ? 1 : 0;
  for (int pos : {0, 36, 319}) {
    // 1. Online HD=256 + Outgate only (deletes CopyGeneral + Sigmoid + Multiply).
    auto [g_base, k_base, n_base, lk_base] = run(pos, "32", "0", "0");
    auto [g_og, k_og, n_og, lk_og] = run(pos, "32", "0", "1");
    INFO("online+outgate pos=" << pos);
    if (online_ready) {
      CHECK_EQ(n_og + 2 + chain_delta, n_base);
      CHECK_EQ(
          lk_og,
          static_cast<int64_t>(
              omarchy::ComputeKernel::SdpaDecodeOnlineOutgateSg32BF16Hd256));
    }
    expect_bit_exact(g_base, g_og, stream);
    expect_bit_exact(k_base, k_og, stream);
    // 2. OnlineRope HD=256 (dims=64) + Outgate (6 dispatches -> 1), non-split.
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT", "1", 1);
    auto [g_or, k_or, n_or, lk_or] = run(pos, "32", "1", "1");
    unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT");
    INFO("online-rope+outgate pos=" << pos);
    if (online_ready) {
      CHECK_EQ(n_or + 4 + chain_delta, n_base);
      CHECK_EQ(
          lk_or,
          static_cast<int64_t>(
              omarchy::ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256));
    }
    expect_bit_exact(g_base, g_or, stream);
    expect_bit_exact(k_base, k_or, stream);
    if (pos == 319 && online_ready) {
      for (const char* sp : {"2", "4", "8"}) {
        setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT", sp, 1);
        auto [g_sp, k_sp, n_sp, lk_sp] = run(pos, "32", "1", "1");
        unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT");
        INFO("online-rope-split=" << sp << " pos=" << pos);
        CHECK_EQ(n_sp + 4 + chain_delta, n_base);
        CHECK_EQ(
            lk_sp,
            static_cast<int64_t>(
                omarchy::ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split));
        expect_bit_exact(k_base, k_sp, stream);
        auto md = max(abs(astype(g_base, float32, stream) - astype(g_sp, float32, stream)), stream);
        eval({md});
        CHECK_MESSAGE(md.item<float>() <= 2e-2f, "split=", sp, " max_diff=", md.item<float>());
      }
    }
    // 3. Split-K HD=256 + Outgate (online disabled).
    auto [g_sp_base, k_sp_base, n_sp_base, lk_sp_base] = run(pos, "0", "0", "0");
    auto [g_sp_og, k_sp_og, n_sp_og, lk_sp_og] = run(pos, "0", "0", "1");
    INFO("splitk+outgate pos=" << pos);
    expect_bit_exact(g_sp_base, g_sp_og, stream);
    expect_bit_exact(k_sp_base, k_sp_og, stream);
    (void)n_sp_base;
    (void)n_sp_og;
    (void)lk_sp_base;
    (void)lk_sp_og;
  }
  unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("sdpa online-rope outgate with inkling_gated_mul tail: bit-exact and route") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool online_ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 17152u &&
      (caps.subgroup_operations & kFeatures) == kFeatures;
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int H = 8;
  const int KVH = 2;
  const int D = 128;
  const int ROPE_DIMS = 128;
  const int CAP = 96;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<float> xv_float(128, 0.125f);
  array xv = astype(array(xv_float.data(), {1, 128}, float32), bfloat16, stream);
  array wq_proj = transpose(
      astype(
          random::normal(
              Shape{H * D * 2, 128}, float32, random::key(0x5da01u), stream),
          bfloat16, stream),
      stream);
  array wk_proj = transpose(
      astype(
          random::normal(
              Shape{KVH * D, 128}, float32, random::key(0x5da02u), stream),
          bfloat16, stream),
      stream);
  array wv_proj = transpose(
      astype(
          random::normal(
              Shape{KVH * D, 128}, float32, random::key(0x5da03u), stream),
          bfloat16, stream),
      stream);
  array wq = astype(
      random::normal(Shape{D}, float32, random::key(0x5da04u), stream),
      bfloat16, stream);
  array wk = astype(
      random::normal(Shape{D}, float32, random::key(0x5da05u), stream),
      bfloat16, stream);
  array keys_init = astype(
      random::normal(
          Shape{1, KVH, CAP, D}, float32, random::key(0x5da06u), stream),
      bfloat16, stream);
  array values_init = astype(
      random::normal(
          Shape{1, KVH, CAP, D}, float32, random::key(0x5da07u), stream),
      bfloat16, stream);
  eval({xv, wq_proj, wk_proj, wv_proj, wq, wk, keys_init, values_init});
  sync_stream(stream);
  std::vector<float> keys_host(1 * KVH * CAP * D);
  std::vector<float> values_host(1 * KVH * CAP * D);
  {
    array kf = astype(keys_init, float32, stream);
    array vf = astype(values_init, float32, stream);
    eval({kf, vf});
    sync_stream(stream);
    std::memcpy(keys_host.data(), kf.data<float>(), keys_host.size() * 4);
    std::memcpy(values_host.data(), vf.data<float>(), values_host.size() * 4);
  }
  // Same tape shape as the sibling case, except the attention output
  // feeds fast::inkling_gated_mul(attn, reshape(gate)) directly — the
  // Inkling decode tail — instead of the multiply(sigmoid) chain.
  auto run = [&](int pos, const char* outgate_flag) {
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", "0", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE", "32", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", "1", 1);
    setenv("MLX_OMARCHY_SDPA_OUTGATE", outgate_flag, 1);
    array keys_cache = astype(
        array(keys_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array values_cache = astype(
        array(values_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array offset = array(pos, int32);
    eval({keys_cache, values_cache, offset});
    sync_stream(stream);
    array qproj = matmul(xv, wq_proj, stream);
    array kproj = matmul(xv, wk_proj, stream);
    array vproj = matmul(xv, wv_proj, stream);
    array qg = reshape(qproj, Shape{1, 1, H, D * 2}, stream);
    auto parts = split(qg, 2, -1, stream);
    array q_t = transpose(parts[0], {0, 2, 1, 3}, stream);
    array k_t = transpose(
        reshape(kproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array v_t = transpose(
        reshape(vproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array qn = fast::rms_norm(q_t, wq, 1e-6f, stream);
    array kn = fast::rms_norm(k_t, wk, 1e-6f, stream);
    array qr = fast::rope(
        qn, ROPE_DIMS, false, 10000000.0f, 1.0f, offset, std::nullopt, stream);
    array kr = fast::rope(
        kn, ROPE_DIMS, false, 10000000.0f, 1.0f, offset, std::nullopt, stream);
    const int k_len = pos + 1;
    array keys_out = slice_update(
        keys_cache, kr, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    array values_out = slice_update(
        values_cache, v_t, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    keys_cache = array(0.0f);
    values_cache = array(0.0f);
    array k_view = slice(keys_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array v_view = slice(values_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array attn = transpose(
        fast::scaled_dot_product_attention(
            qr, k_view, v_view, scale, -1, "", std::nullopt, std::nullopt,
            false, stream),
        {0, 2, 1, 3},
        stream);
    array gate_view = reshape(parts[1], attn.shape(), stream);
    array gated = fast::inkling_gated_mul(attn, gate_view, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval({values_out, keys_out, gated});
    sync_stream(stream);
    uint64_t launched = counters().vk_compute_dispatches.load() - before;
    int64_t last_k = counters().last_dispatched_kernel.load();
    return std::make_tuple(gated, keys_out, launched, last_k);
  };
  const int pos = 36;
  auto [g_base, k_base, n_base, lk_base] = run(pos, "0");
  auto [g_og, k_og, n_og, lk_og] = run(pos, "1");
  INFO("online-rope+gatedmul-outgate pos=" << pos);
  if (online_ready) {
    CHECK_EQ(n_base, n_og + 1);
    CHECK_EQ(
        lk_base,
        static_cast<int64_t>(omarchy::ComputeKernel::InklingGatedMulBF16));
    const auto expected_rope_og =
        omarchy::sdpa_g13c_fast_default_part(caps.device_name)
        ? omarchy::ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128G13C
        : omarchy::ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128;
    CHECK_EQ(lk_og, static_cast<int64_t>(expected_rope_og));
  }
  expect_bit_exact(g_base, g_og, stream);
  expect_bit_exact(k_base, k_og, stream);
  unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("FastRmsNormSg and FastAddRmsNormSg write all lanes bit-exact under buffer reuse") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);

  // Seed the 4096-byte allocator reuse cache with NaN/high-magnitude words so
  // any lane left unwritten by a subgroup-indexed norm kernel surfaces
  // immediately instead of reading zeroed pages.
  {
    std::vector<float> dirty(256, std::numeric_limits<float>::quiet_NaN());
    std::vector<array> trash;
    for (int i = 0; i < 8; ++i) {
      trash.push_back(array(dirty.data(), {256}, float32));
    }
    eval(trash);
    sync_stream(stream);
  }

  for (Dtype dt : {bfloat16, float16}) {
    const char* sg_env =
        dt == bfloat16 ? "MLX_OMARCHY_NORM_BF16_SG" : "MLX_OMARCHY_NORM_F16_SG";
    const char* v4_env = "MLX_OMARCHY_NORM_BF16_VEC4";
    for (int rows : {2, 5, 8}) {
      for (int width : {64, 128, 192, 320, 512}) {
        array a = astype(
            random::normal(
                Shape{rows, width},
                float32,
                random::key(static_cast<uint64_t>(rows * 1009 + width)),
                stream),
            dt,
            stream);
        array w = astype(
            random::normal(
                Shape{width},
                float32,
                random::key(static_cast<uint64_t>(rows * 3037 + width)),
                stream),
            dt,
            stream);
        eval({a, w});
        sync_stream(stream);

        // Standalone RMSNorm: SG kernel vs scalar reference.
        setenv(v4_env, "0", 1);
        setenv(sg_env, "0", 1);
        array ref = fast::rms_norm(a, w, 1e-6f, stream);
        eval(ref);
        sync_stream(stream);

        setenv(sg_env, "1", 1);
        array got = fast::rms_norm(a, w, 1e-6f, stream);
        eval(got);
        sync_stream(stream);

        INFO("standalone dt=" << dt << " rows=" << rows << " width=" << width);
        expect_bit_exact(got, ref, stream);
      }
    }

    // Fused residual Add + RMSNorm: exercise default admission (rows >= 4096)
    // plus an odd-row tail so inactive warps in the final workgroup are
    // covered for both bf16 and f16 SG kernels.
    const std::vector<std::pair<int, int>> fused_shapes = (dt == bfloat16)
        ? std::vector<std::pair<int, int>>{{4096, 128}, {5, 192}}
        : std::vector<std::pair<int, int>>{{4096, 128}, {4097, 128}};
    for (auto [rows, width] : fused_shapes) {
      array a = astype(
          random::normal(
              Shape{rows, width},
              float32,
              random::key(static_cast<uint64_t>(rows * 1009 + width)),
              stream),
          dt,
          stream);
      array b = astype(
          random::normal(
              Shape{rows, width},
              float32,
              random::key(static_cast<uint64_t>(rows * 2027 + width)),
              stream),
          dt,
          stream);
      array w = astype(
          random::normal(
              Shape{width},
              float32,
              random::key(static_cast<uint64_t>(rows * 3037 + width)),
              stream),
          dt,
          stream);
      eval({a, b, w});
      sync_stream(stream);

      setenv("MLX_OMARCHY_ADD_NORM_FUSE", "0", 1);
      setenv("MLX_OMARCHY_ADD_NORM_BF16_VEC4", "0", 1);
      setenv(sg_env, "0", 1);
      array ref_sum = add(a, b, stream);
      array ref_norm = fast::rms_norm(ref_sum, w, 1e-6f, stream);
      eval({ref_sum, ref_norm});
      sync_stream(stream);

      setenv("MLX_OMARCHY_ADD_NORM_FUSE", "1", 1);
      if (dt == bfloat16 && rows < 4096) {
        setenv("MLX_OMARCHY_ADD_NORM_BF16_SG", "1", 1);
      } else {
        unsetenv("MLX_OMARCHY_ADD_NORM_BF16_SG");
      }
      setenv(sg_env, "1", 1);
      array got_sum = add(a, b, stream);
      array got_norm = fast::rms_norm(got_sum, w, 1e-6f, stream);
      eval({got_sum, got_norm});
      sync_stream(stream);

      INFO("add+norm dt=" << dt << " rows=" << rows << " width=" << width);
      expect_bit_exact(got_sum, ref_sum, stream);
      expect_bit_exact(got_norm, ref_norm, stream);
    }
    unsetenv("MLX_OMARCHY_ADD_NORM_BF16_SG");
    unsetenv("MLX_OMARCHY_ADD_NORM_BF16_VEC4");
    unsetenv(sg_env);
  }
  unsetenv("MLX_OMARCHY_ADD_NORM_FUSE");
  unsetenv("MLX_OMARCHY_NORM_BF16_VEC4");
}

TEST_CASE("prologue fold accepts uint32 token ids bit-exact and collapses 4 dispatches to 1") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int V = 128;
  const int D = 2048;
  array w = astype(
      random::normal(Shape{V, D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  auto q = quantize(w, 64, 4, "affine", std::nullopt, stream);
  array ids_u32 = array(std::vector<uint32_t>{42u}.data(), Shape{1, 1}, uint32);
  eval(std::vector<array>{q[0], q[1], q[2], ids_u32});
  sync_stream(stream);
  auto run_embed = [&](const char* fold_flag) {
    setenv("MLX_OMARCHY_PROLOGUE_FOLD", fold_flag, 1);
    array gw = take(q[0], ids_u32, 0, stream);
    array gs = take(q[1], ids_u32, 0, stream);
    array gb = take(q[2], ids_u32, 0, stream);
    array out = dequantize(gw, gs, gb, 64, 4, "affine", std::nullopt, bfloat16, stream);
    uint64_t before = counters().vk_compute_dispatches.load();
    eval(std::vector<array>{out});
    sync_stream(stream);
    uint64_t launched = counters().vk_compute_dispatches.load() - before;
    unsetenv("MLX_OMARCHY_PROLOGUE_FOLD");
    return std::make_pair(out, launched);
  };
  auto [ref_out, ref_n] = run_embed("0");
  auto [fold_out, fold_n] = run_embed("1");
  CHECK(ref_n >= 4u);
  CHECK_EQ(fold_n, 1u);
  expect_bit_exact(ref_out, fold_out, stream);
}


namespace {

std::deque<array> collect_lazy_tape(const std::vector<array>& outputs) {
  std::deque<array> tape;
  std::unordered_set<std::uintptr_t> visited;
  std::function<void(const array&)> dfs = [&](const array& a) {
    if (!a.has_primitive() || !visited.insert(a.id()).second) {
      return;
    }
    for (const auto& inp : a.inputs()) {
      dfs(inp);
    }
    tape.push_front(a);
  };
  for (const auto& out : outputs) {
    dfs(out);
  }
  return tape;
}

} // namespace

TEST_CASE("FoldPlanKey matches identical graphs and misses on shape, op, wiring, alias, attribute, and config changes") {
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  auto mk_vec = [&](int n, Dtype dt) {
    array a = zeros(Shape{1, 1, n}, dt, s);
    eval({a});
    return a;
  };
  auto mk_q4 = [&](int n, int k, int group_size = 64, int bits = 4) {
    array w = zeros(Shape{n, k}, bfloat16, s);
    auto q = quantize(w, group_size, bits, "affine", std::nullopt, s);
    eval(q);
    return q;
  };

  array x = mk_vec(128, bfloat16);
  array x_alt = mk_vec(128, bfloat16);
  array x_wide = mk_vec(256, bfloat16);
  array x_f16 = mk_vec(128, float16);
  array r = mk_vec(128, bfloat16);
  array nw = zeros(Shape{128}, bfloat16, s);
  eval({nw});
  auto q4_a = mk_q4(128, 128, 64, 4);
  auto q4_b = mk_q4(128, 128, 64, 4);
  auto q8_a = mk_q4(128, 128, 64, 8);
  auto q4_g32 = mk_q4(128, 128, 32, 4);
  auto q4_wide = mk_q4(256, 256, 64, 4);
  array w_f16 = zeros(Shape{128, 128}, float16, s);
  auto q4_f16 = quantize(w_f16, 64, 4, "affine", std::nullopt, s);
  eval(q4_f16);
  sync_stream(s);

  // 1. Identical freshly built graphs -> identical key.
  auto build_base = [&](const array& in_x,
                        const std::vector<array>& qa,
                        const std::vector<array>& qb,
                        int bits,
                        int group_size,
                        float eps,
                        bool distinct_x) {
    const array& x2 = distinct_x ? x_alt : in_x;
    array y0 = quantized_matmul(
        in_x, qa[0], qa[1], qa[2], true, group_size, bits, "affine", std::nullopt, s);
    array y1 = quantized_matmul(
        x2, qb[0], qb[1], qb[2], true, group_size, bits, "affine", std::nullopt, s);
    array sum = add(y0, r, s);
    array normed = fast::rms_norm(sum, nw, eps, s);
    array prod = multiply(y1, normed, s);
    return collect_lazy_tape({prod});
  };

  auto k_base_1 = omarchy::compute_fold_plan_key(
      build_base(x, q4_a, q4_b, 4, 64, 1e-6f, false));
  auto k_base_2 = omarchy::compute_fold_plan_key(
      build_base(x, q4_a, q4_b, 4, 64, 1e-6f, false));
  CHECK_EQ(k_base_1, k_base_2);

  // 2. Op change (add vs subtract with same shapes/dtypes).
  {
    array y0 = quantized_matmul(
        x, q4_a[0], q4_a[1], q4_a[2], true, 64, 4, "affine", std::nullopt, s);
    array y1 = quantized_matmul(
        x, q4_b[0], q4_b[1], q4_b[2], true, 64, 4, "affine", std::nullopt, s);
    array diff = subtract(y0, r, s);
    array normed = fast::rms_norm(diff, nw, 1e-6f, s);
    array prod = multiply(y1, normed, s);
    auto k_op = omarchy::compute_fold_plan_key(collect_lazy_tape({prod}));
    CHECK_NE(k_base_1, k_op);
  }

  // 3. Shape change (128 vs 256).
  {
    array r_w = mk_vec(256, bfloat16);
    array nw_w = zeros(Shape{256}, bfloat16, s);
    eval({nw_w});
    array y0 = quantized_matmul(
        x_wide, q4_wide[0], q4_wide[1], q4_wide[2], true, 64, 4, "affine", std::nullopt, s);
    array y1 = quantized_matmul(
        x_wide, q4_wide[0], q4_wide[1], q4_wide[2], true, 64, 4, "affine", std::nullopt, s);
    array sum = add(y0, r_w, s);
    array normed = fast::rms_norm(sum, nw_w, 1e-6f, s);
    array prod = multiply(y1, normed, s);
    auto k_shape = omarchy::compute_fold_plan_key(collect_lazy_tape({prod}));
    CHECK_NE(k_base_1, k_shape);
  }

  // 4. Dtype change (bfloat16 vs float16).
  {
    array r_f16 = mk_vec(128, float16);
    array nw_f16 = zeros(Shape{128}, float16, s);
    eval({nw_f16});
    array y0 = quantized_matmul(
        x_f16, q4_f16[0], q4_f16[1], q4_f16[2], true, 64, 4, "affine", std::nullopt, s);
    array y1 = quantized_matmul(
        x_f16, q4_f16[0], q4_f16[1], q4_f16[2], true, 64, 4, "affine", std::nullopt, s);
    array sum = add(y0, r_f16, s);
    array normed = fast::rms_norm(sum, nw_f16, 1e-6f, s);
    array prod = multiply(y1, normed, s);
    auto k_dtype = omarchy::compute_fold_plan_key(collect_lazy_tape({prod}));
    CHECK_NE(k_base_1, k_dtype);
  }

  // 5. Edge / wiring change (identical per-node op/dtype/shape sequence,
  // different internal producer edge into the consumer).
  {
    auto build_wired = [&](bool wire_a) {
      array a = sigmoid(x, s);
      array b = negative(x, s);
      array c = add(a, b, s);
      array d = multiply(wire_a ? a : b, c, s);
      return collect_lazy_tape({a, b, c, d});
    };
    auto kw_a = omarchy::compute_fold_plan_key(build_wired(true));
    auto kw_b = omarchy::compute_fold_plan_key(build_wired(false));
    CHECK_NE(kw_a, kw_b);
  }

  // 6. External-input aliasing change (shared x vs distinct same-shape x_alt).
  auto k_alias = omarchy::compute_fold_plan_key(
      build_base(x, q4_a, q4_b, 4, 64, 1e-6f, true));
  CHECK_NE(k_base_1, k_alias);

  // 7. Primitive attribute changes (QMM bits, QMM group_size, RMSNorm eps).
  auto k_bits = omarchy::compute_fold_plan_key(
      build_base(x, q8_a, q8_a, 8, 64, 1e-6f, false));
  auto k_gs = omarchy::compute_fold_plan_key(
      build_base(x, q4_g32, q4_g32, 4, 32, 1e-6f, false));
  auto k_eps = omarchy::compute_fold_plan_key(
      build_base(x, q4_a, q4_b, 4, 64, 1e-5f, false));
  CHECK_NE(k_base_1, k_bits);
  CHECK_NE(k_base_1, k_gs);
  CHECK_NE(k_base_1, k_eps);

  // 8. RoPE + Transpose attributes + KV-cache dynamic pos/k_len invariance.
  auto build_kv_step = [&](int cap,
                           int pos,
                           int rope_dims,
                           bool traditional,
                           float base_freq,
                           float rope_scale,
                           std::vector<int> axes) {
    array kc = zeros(Shape{1, 2, cap, 128}, bfloat16, s);
    array vc = zeros(Shape{1, 2, cap, 128}, bfloat16, s);
    array q_in = zeros(Shape{1, 1, 4, 128}, bfloat16, s);
    array k_in = zeros(Shape{1, 1, 2, 128}, bfloat16, s);
    array v_in = zeros(Shape{1, 1, 2, 128}, bfloat16, s);
    array off = array(pos, int32);
    eval({kc, vc, q_in, k_in, v_in, off});
    array q_t = transpose(q_in, axes, s);
    array k_t = transpose(k_in, axes, s);
    array v_t = transpose(v_in, axes, s);
    array qr = fast::rope(
        q_t, rope_dims, traditional, base_freq, rope_scale, off, std::nullopt, s);
    array kr = fast::rope(
        k_t, rope_dims, traditional, base_freq, rope_scale, off, std::nullopt, s);
    const int k_len = pos + 1;
    array k_out = slice_update(
        kc, kr, Shape{0, 0, pos, 0}, Shape{1, 2, k_len, 128}, s);
    array v_out = slice_update(
        vc, v_t, Shape{0, 0, pos, 0}, Shape{1, 2, k_len, 128}, s);
    array k_view = slice(k_out, Shape{0, 0, 0, 0}, Shape{1, 2, k_len, 128}, s);
    array v_view = slice(v_out, Shape{0, 0, 0, 0}, Shape{1, 2, k_len, 128}, s);
    array attn = fast::scaled_dot_product_attention(
        qr, k_view, v_view, 0.0883883476f, -1, "", std::nullopt, std::nullopt, false, s);
    return collect_lazy_tape({k_out, v_out, attn});
  };
  auto k_kv10 = build_kv_step(256, 10, 128, false, 10000.0f, 1.0f, {0, 2, 1, 3});
  auto k_kv11 = build_kv_step(256, 11, 128, false, 10000.0f, 1.0f, {0, 2, 1, 3});
  auto key_kv10 = omarchy::compute_fold_plan_key(k_kv10);
  auto key_kv11 = omarchy::compute_fold_plan_key(k_kv11);
  // Consecutive decode positions inside the same KV capacity share one key.
  CHECK_EQ(key_kv10, key_kv11);

  // KV capacity growth misses.
  auto key_kv_cap = omarchy::compute_fold_plan_key(
      build_kv_step(512, 10, 128, false, 10000.0f, 1.0f, {0, 2, 1, 3}));
  CHECK_NE(key_kv10, key_kv_cap);

  // RoPE attribute changes miss.
  CHECK_NE(
      key_kv10,
      omarchy::compute_fold_plan_key(
          build_kv_step(256, 10, 64, false, 10000.0f, 1.0f, {0, 2, 1, 3})));
  CHECK_NE(
      key_kv10,
      omarchy::compute_fold_plan_key(
          build_kv_step(256, 10, 128, true, 10000.0f, 1.0f, {0, 2, 1, 3})));
  CHECK_NE(
      key_kv10,
      omarchy::compute_fold_plan_key(
          build_kv_step(256, 10, 128, false, 1000000.0f, 1.0f, {0, 2, 1, 3})));
  CHECK_NE(
      key_kv10,
      omarchy::compute_fold_plan_key(
          build_kv_step(256, 10, 128, false, 10000.0f, 0.5f, {0, 2, 1, 3})));

  // Transpose axes change misses.
  {
    array sq = zeros(Shape{1, 2, 2, 128}, bfloat16, s);
    eval({sq});
    auto kt_a = omarchy::compute_fold_plan_key(
        collect_lazy_tape({transpose(sq, {0, 2, 1, 3}, s)}));
    auto kt_b = omarchy::compute_fold_plan_key(
        collect_lazy_tape({transpose(sq, {0, 1, 2, 3}, s)}));
    CHECK_NE(kt_a, kt_b);
  }

  // 3D Squeeze dropping the unit head axis from a 4D KV Slice(SliceUpdate)
  // (as in QSAIndexer._update_cache) shares one key across consecutive decode
  // positions in the same capacity, while a non-KV 3D Squeeze does not mask.
  {
    auto build_idx_step = [&](int cap, int pos) {
      array kc = zeros(Shape{1, 1, cap, 128}, bfloat16, s);
      array nk = zeros(Shape{1, 1, 1, 128}, bfloat16, s);
      eval({kc, nk});
      const int k_len = pos + 1;
      array k_out = slice_update(
          kc, nk, Shape{0, 0, pos, 0}, Shape{1, 1, k_len, 128}, s);
      array k_view = slice(k_out, Shape{0, 0, 0, 0}, Shape{1, 1, k_len, 128}, s);
      array k_3d = squeeze(k_view, {1}, s);
      array win = slice(k_3d, Shape{0, k_len - 4, 0}, Shape{1, k_len, 128}, s);
      return collect_lazy_tape({k_out, win});
    };
    auto key_idx10 = omarchy::compute_fold_plan_key(build_idx_step(256, 10));
    auto key_idx11 = omarchy::compute_fold_plan_key(build_idx_step(256, 11));
    CHECK_EQ(key_idx10, key_idx11);
    auto key_idx_cap = omarchy::compute_fold_plan_key(build_idx_step(512, 10));
    CHECK_NE(key_idx10, key_idx_cap);

    array plain4 = zeros(Shape{1, 1, 64, 128}, bfloat16, s);
    eval({plain4});
    auto kp_a = omarchy::compute_fold_plan_key(collect_lazy_tape(
        {squeeze(slice(plain4, Shape{0, 0, 0, 0}, Shape{1, 1, 10, 128}, s), {1}, s)}));
    auto kp_b = omarchy::compute_fold_plan_key(collect_lazy_tape(
        {squeeze(slice(plain4, Shape{0, 0, 0, 0}, Shape{1, 1, 11, 128}, s), {1}, s)}));
    CHECK_NE(kp_a, kp_b);
  }

  // Non-KV 4D Slice (not over a SliceUpdate) must NOT mask axis 2.
  {
    array plain = zeros(Shape{1, 2, 64, 128}, bfloat16, s);
    eval({plain});
    auto ks1 = omarchy::compute_fold_plan_key(collect_lazy_tape(
        {slice(plain, Shape{0, 0, 0, 0}, Shape{1, 2, 11, 128}, s)}));
    auto ks2 = omarchy::compute_fold_plan_key(collect_lazy_tape(
        {slice(plain, Shape{0, 0, 0, 0}, Shape{1, 2, 12, 128}, s)}));
    CHECK_NE(ks1, ks2);
  }

  // 9. Fold configuration env toggle changes miss.
  auto tape_cfg = build_base(x, q4_a, q4_b, 4, 64, 1e-6f, false);
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  auto key_cfg_on = omarchy::compute_fold_plan_key(tape_cfg);
  setenv("MLX_OMARCHY_FUSED_GEMV", "0", 1);
  auto key_cfg_off = omarchy::compute_fold_plan_key(tape_cfg);
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  CHECK_NE(key_cfg_on, key_cfg_off);
}

TEST_CASE("FoldPlanCache reuses decode fold plan bit-exact with fresh KV offsets and fallback safety") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);

  const int H = 8;
  const int KVH = 2;
  const int D = 256;
  const int ROPE_DIMS = 64;
  const int CAP = 64;
  const int IN_DIM = 512;
  const int MLP_DIM = 512;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));

  array x = astype(
      random::normal(Shape{1, 1, IN_DIM}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  array resid = astype(
      random::normal(Shape{1, 1, IN_DIM}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  auto mk_qweight = [&](int out_dim, int in_dim) {
    array w = astype(
        random::normal(Shape{out_dim, in_dim}, float32, std::nullopt, stream) *
            0.05f,
        bfloat16,
        stream);
    return quantize(w, 64, 4, "affine", std::nullopt, stream);
  };
  auto wq = mk_qweight(H * D * 2, IN_DIM);
  auto wk = mk_qweight(KVH * D, IN_DIM);
  auto wv = mk_qweight(KVH * D, IN_DIM);
  auto wgate = mk_qweight(MLP_DIM, IN_DIM);
  auto wup = mk_qweight(MLP_DIM, IN_DIM);
  auto wdown = mk_qweight(IN_DIM, MLP_DIM);
  array norm_q = astype(ones(Shape{D}, float32, stream), bfloat16, stream);
  array norm_k = astype(ones(Shape{D}, float32, stream), bfloat16, stream);
  array norm_post = astype(ones(Shape{IN_DIM}, float32, stream), bfloat16, stream);
  array kc_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream) * 0.1f,
      bfloat16,
      stream);
  array vc_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream) * 0.1f,
      bfloat16,
      stream);
  eval({x, resid, norm_q, norm_k, norm_post, kc_init, vc_init,
        wq[0], wq[1], wq[2], wk[0], wk[1], wk[2], wv[0], wv[1], wv[2],
        wgate[0], wgate[1], wgate[2], wup[0], wup[1], wup[2],
        wdown[0], wdown[1], wdown[2]});
  sync_stream(stream);

  auto run_sequence = [&](const char* cache_flag, bool mismatch_last_offset) {
    setenv("MLX_OMARCHY_FOLD_PLAN_CACHE", cache_flag, 1);
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_SDPA_OUTGATE", "1", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE", "32", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", "1", 1);
    omarchy::clear_fold_plan_cache();

    array kc = copy(kc_init, stream);
    array vc = copy(vc_init, stream);
    eval({kc, vc});
    sync_stream(stream);

    std::vector<array> outs;
    for (int step = 0; step < 4; ++step) {
      const int pos = 10 + step;
      const int k_len = pos + 1;
      array off_q = array(pos, int32);
      array off_k = array(
          (mismatch_last_offset && step == 3) ? (pos + 1) : pos, int32);
      array step_x = x + astype(array(static_cast<float>(step) * 0.01f), bfloat16, stream);
      eval({off_q, off_k, step_x});
      sync_stream(stream);

      array qproj = quantized_matmul(
          step_x, wq[0], wq[1], wq[2], true, 64, 4, "affine", std::nullopt, stream);
      array kproj = quantized_matmul(
          step_x, wk[0], wk[1], wk[2], true, 64, 4, "affine", std::nullopt, stream);
      array vproj = quantized_matmul(
          step_x, wv[0], wv[1], wv[2], true, 64, 4, "affine", std::nullopt, stream);
      array qg = reshape(qproj, Shape{1, 1, H, D * 2}, stream);
      auto parts = split(qg, 2, -1, stream);
      array q_t = transpose(parts[0], {0, 2, 1, 3}, stream);
      array k_t = transpose(
          reshape(kproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
      array v_t = transpose(
          reshape(vproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
      array qn = fast::rms_norm(q_t, norm_q, 1e-6f, stream);
      array kn = fast::rms_norm(k_t, norm_k, 1e-6f, stream);
      array qr = fast::rope(
          qn, ROPE_DIMS, false, 10000000.0f, 1.0f, off_q, std::nullopt, stream);
      array kr = fast::rope(
          kn, ROPE_DIMS, false, 10000000.0f, 1.0f, off_k, std::nullopt, stream);
      array keys_out = slice_update(
          kc, kr, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
      array values_out = slice_update(
          vc, v_t, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
      kc = array(0.0f);
      vc = array(0.0f);
      array k_view = slice(
          keys_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
      array v_view = slice(
          values_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
      array attn = fast::scaled_dot_product_attention(
          qr, k_view, v_view, scale, -1, "", std::nullopt, std::nullopt, false, stream);
      array attn_flat = reshape(
          transpose(attn, {0, 2, 1, 3}, stream), Shape{1, 1, H * D}, stream);
      array gate_flat = reshape(parts[1], Shape{1, 1, H * D}, stream);
      array gated = multiply(attn_flat, sigmoid(gate_flat, stream), stream);

      // SwiGLU + Residual-RMSNorm block in the same eval tape.
      array g = quantized_matmul(
          step_x, wgate[0], wgate[1], wgate[2], true, 64, 4, "affine", std::nullopt, stream);
      array u = quantized_matmul(
          step_x, wup[0], wup[1], wup[2], true, 64, 4, "affine", std::nullopt, stream);
      array swiglu = multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
      array down = quantized_matmul(
          swiglu, wdown[0], wdown[1], wdown[2], true, 64, 4, "affine", std::nullopt, stream);
      array res_sum = add(down, resid, stream);
      array res_norm = fast::rms_norm(res_sum, norm_post, 1e-6f, stream);

      eval({values_out, keys_out, gated, res_norm});
      sync_stream(stream);
      kc = keys_out;
      vc = values_out;
      outs.push_back(gated);
      outs.push_back(res_norm);
    }
    outs.push_back(kc);
    outs.push_back(vc);
    auto stats = omarchy::fold_plan_cache_stats();
    unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
    unsetenv("MLX_OMARCHY_SDPA_ONLINE");
    unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
    unsetenv("MLX_OMARCHY_FUSED_TRIO");
    unsetenv("MLX_OMARCHY_FUSED_GEMV");
    unsetenv("MLX_OMARCHY_FOLD_PLAN_CACHE");
    return std::make_pair(outs, stats);
  };

  auto [outs_off, stats_off] = run_sequence("0", false);
  auto [outs_on, stats_on] = run_sequence("1", false);
  CHECK_EQ(stats_off.hits, 0u);
  CHECK_EQ(stats_off.misses, 0u);
  // Step 0 misses and caches; steps 1, 2, 3 hit the cached fold plan.
  CHECK_EQ(stats_on.misses, 1u);
  CHECK_EQ(stats_on.hits, 3u);
  CHECK_EQ(stats_on.revalidation_fallbacks, 0u);
  REQUIRE_EQ(outs_off.size(), outs_on.size());
  for (size_t i = 0; i < outs_off.size(); ++i) {
    INFO("output index=" << i);
    expect_bit_exact(outs_off[i], outs_on[i], stream);
  }

  // Revalidation fallback: step 3 breaks rope_offset_shared (off_q != off_k).
  // Must cleanly decline the cached plan, fall back, and match cache-off bit-exact.
  auto [outs_fb_off, stats_fb_off] = run_sequence("0", true);
  auto [outs_fb_on, stats_fb_on] = run_sequence("1", true);
  (void)stats_fb_off;
  CHECK_GE(stats_fb_on.hits, 2u);
  REQUIRE_EQ(outs_fb_off.size(), outs_fb_on.size());
  for (size_t i = 0; i < outs_fb_off.size(); ++i) {
    INFO("fallback output index=" << i);
    expect_bit_exact(outs_fb_off[i], outs_fb_on[i], stream);
  }
}


TEST_CASE(
    "sdpa online rope g13c blocked softmax: b2 (<1024) and b4 (>=1024) match baseline") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  const bool ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16896u &&
      (caps.subgroup_operations & kFeatures) == kFeatures;
  const bool is_g13d =
      caps.device_name.find("G13D") != std::string::npos;
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);

  const int H = 8;
  const int KVH = 2;
  const int D = 128;
  const int CAP = 8448;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  array xq_4d = astype(
      random::normal(Shape{1, H, 1, D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  array xk_4d = astype(
      random::normal(Shape{1, KVH, 1, D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  array wq = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  array wk = astype(
      random::normal(Shape{D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  std::vector<float> xv_float(128, 0.125f);
  array xv = astype(array(xv_float.data(), {1, 128}, float32), bfloat16, stream);
  array wq_proj = transpose(
      astype(
          random::normal(Shape{H * D, 128}, float32, std::nullopt, stream),
          bfloat16,
          stream),
      stream);
  array wk_proj = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16,
          stream),
      stream);
  array wv = transpose(
      astype(
          random::normal(Shape{KVH * D, 128}, float32, std::nullopt, stream),
          bfloat16,
          stream),
      stream);
  array keys_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  array values_init = astype(
      random::normal(Shape{1, KVH, CAP, D}, float32, std::nullopt, stream),
      bfloat16,
      stream);
  eval({xq_4d, xk_4d, wq, wk, xv, wq_proj, wk_proj, wv, keys_init, values_init});
  sync_stream(stream);

  std::vector<float> keys_host(1 * KVH * CAP * D);
  std::vector<float> values_host(1 * KVH * CAP * D);
  {
    array kf = astype(keys_init, float32, stream);
    array vf = astype(values_init, float32, stream);
    eval({kf, vf});
    sync_stream(stream);
    std::memcpy(keys_host.data(), kf.data<float>(), keys_host.size() * 4);
    std::memcpy(values_host.data(), vf.data<float>(), values_host.size() * 4);
  }

  const char* prev_g13c = std::getenv("MLX_OMARCHY_SDPA_G13C_FAST");
  std::string saved_g13c = prev_g13c ? std::string(prev_g13c) : std::string();
  const bool had_g13c = (prev_g13c != nullptr);

  auto run = [&](int pos,
                 const char* g13c_flag,
                 const char* blk_flag,
                 const char* rope_flag = "1") {
    setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
    setenv("MLX_OMARCHY_FUSED_TRIO", "1", 1);
    setenv("MLX_OMARCHY_ROPE_NORM_PAIR", "0", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE", "1", 1);
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE", rope_flag, 1);
    setenv("MLX_OMARCHY_SDPA_G13C_FAST", g13c_flag, 1);
    if (blk_flag != nullptr) {
      setenv("MLX_OMARCHY_SDPA_G13C_BLK", blk_flag, 1);
    } else {
      unsetenv("MLX_OMARCHY_SDPA_G13C_BLK");
    }

    array keys_cache = astype(
        array(keys_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array values_cache = astype(
        array(values_host.data(), {1, KVH, CAP, D}, float32), bfloat16, stream);
    array offset = array(pos, int32);
    eval({keys_cache, values_cache, offset});
    sync_stream(stream);

    array qproj = matmul(xv, wq_proj, stream);
    array kproj = matmul(xv, wk_proj, stream);
    array vproj = matmul(xv, wv, stream);
    array vrow = transpose(
        reshape(vproj, Shape{1, 1, KVH, D}, stream), {0, 2, 1, 3}, stream);
    array qr = fast::rope_rms_norm(
        xq_4d, D, wq, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
    array kr = fast::rope_rms_norm(
        xk_4d, D, wk, 1e-6f, false, 1000000.0f, 1.0f, offset, stream);
    const int k_len = pos + 1;
    array keys_out = slice_update(
        keys_cache, kr, Shape{0, 0, pos, 0}, Shape{1, KVH, k_len, D}, stream);
    array values_out = slice_update(
        values_cache,
        vrow,
        Shape{0, 0, pos, 0},
        Shape{1, KVH, k_len, D},
        stream);
    keys_cache = array(0.0f);
    values_cache = array(0.0f);
    array k_view =
        slice(keys_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array v_view =
        slice(values_out, Shape{0, 0, 0, 0}, Shape{1, KVH, k_len, D}, stream);
    array attn = fast::scaled_dot_product_attention(
        qr, k_view, v_view, scale, -1, "", std::nullopt, std::nullopt, false, stream);
    eval({values_out, keys_out, attn, qproj, kproj});
    sync_stream(stream);
    int64_t last_k = counters().last_dispatched_kernel.load();
    return std::make_tuple(attn, keys_out, last_k);
  };

  // The fused kernel keeps the unfused online kernel's bits past 2304 keys,
  // up to the 8448-key default cap on G14C and G18G.
  for (int pos : {2304, 4098, 8447}) {
    auto [a_unfused, k_unfused, lk_unfused] = run(pos, "0", nullptr, "0");
    auto [a_fused, k_fused, lk_fused] = run(pos, "0", nullptr);
    INFO("pos=" << pos);
    if (ready) {
      CHECK_EQ(
          lk_unfused,
          static_cast<int64_t>(
              omarchy::ComputeKernel::SdpaDecodeOnlineSg32BF16Hd128));
      CHECK_EQ(
          lk_fused,
          static_cast<int64_t>(
              omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128));
    }
    expect_bit_exact(a_unfused, a_fused, stream);
    expect_bit_exact(k_unfused, k_fused, stream);
  }

  // Cover b2kv (<1024: 0 & 1 tail keys) and b4kf (>=1024: 0, 1, 2, 3 tail
  // keys, then the long lengths up to the 8448-key cap).
  for (int pos :
       {135, 511, 1023, 1056, 1089, 1122, 1155, 2304, 4098, 8447}) {
    auto [a_base, k_base, lk_base] = run(pos, "0", nullptr);
    auto [a_fast, k_fast, lk_fast] = run(pos, "1", nullptr);
    const int k_len = pos + 1;
    INFO("pos=" << pos << " k_len=" << k_len);
    if (ready) {
      CHECK_EQ(
          lk_base,
          static_cast<int64_t>(
              omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128));
      const auto expect_kernel = (k_len >= 1024)
          ? (is_g13d
                 ? omarchy::ComputeKernel::
                       SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8
                 : omarchy::ComputeKernel::
                       SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4)
          : omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13C;
      CHECK_EQ(lk_fast, static_cast<int64_t>(expect_kernel));
    }
    expect_bit_exact(k_base, k_fast, stream);

    array ab_f = astype(a_base, float32, stream);
    array af_f = astype(a_fast, float32, stream);
    eval({ab_f, af_f});
    sync_stream(stream);
    const size_t n = ab_f.size();
    const float* pb = ab_f.data<float>();
    const float* pf = af_f.data<float>();
    uint32_t max_bf16_ulp = 0u;
    for (size_t i = 0; i < n; ++i) {
      uint32_t ub = 0u;
      uint32_t uf = 0u;
      std::memcpy(&ub, &pb[i], 4);
      std::memcpy(&uf, &pf[i], 4);
      uint16_t hb = static_cast<uint16_t>(ub >> 16);
      uint16_t hf = static_cast<uint16_t>(uf >> 16);
      int32_t ob = (hb & 0x8000u) ? -static_cast<int32_t>(hb & 0x7fffu)
                                  : static_cast<int32_t>(hb);
      int32_t of = (hf & 0x8000u) ? -static_cast<int32_t>(hf & 0x7fffu)
                                  : static_cast<int32_t>(hf);
      uint32_t diff = static_cast<uint32_t>(ob > of ? (ob - of) : (of - ob));
      if (diff > max_bf16_ulp) {
        max_bf16_ulp = diff;
      }
    }
    // BEY-05: the G13D default at k_len>=1024 is BLK=8, whose rescale
    // grouping differs from the baseline kernel's — accumulation order
    // moves up to 2 bf16-ULP (observed 2 at k_len=1123); G13C joined
    // the 1-ULP-exact BLK=4 route (2026-12-13 Borealis re-measurement),
    // <1024 keeps the long-standing BLK=2 route and the tighter bound.
    CHECK_LE(max_bf16_ulp, (k_len >= 1024 && is_g13d) ? 2u : 1u);
  }

  // BEY-05: forced-BLK env override. k_len 2049 hits every tail class
  // (2049 = 2*1024+1: mod 2,4,6,8 all non-zero patterns plus block
  // boundaries); 512 exercises forced BLK>2 below the 1024 auto gate.
  for (int pos : {511, 2048}) {
    auto [a_base, k_base, lk_base] = run(pos, "0", nullptr);
    for (const auto& [flag, kern] :
         std::vector<std::pair<const char*, omarchy::ComputeKernel>>{
             {"2", omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13C},
             {"4",
              omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4},
             {"6",
              omarchy::ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB6},
             {"8",
              omarchy::ComputeKernel::
                  SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8}}) {
      auto [a_ovr, k_ovr, lk_ovr] = run(pos, "1", flag);
      INFO("pos=" << pos << " blk=" << flag);
      if (ready) {
        CHECK_EQ(lk_ovr, static_cast<int64_t>(kern));
      }
      expect_bit_exact(k_base, k_ovr, stream);
      array ab_f = astype(a_base, float32, stream);
      array af_f = astype(a_ovr, float32, stream);
      eval({ab_f, af_f});
      sync_stream(stream);
      const size_t n = ab_f.size();
      const float* pb = ab_f.data<float>();
      const float* pf = af_f.data<float>();
      uint32_t max_bf16_ulp = 0u;
      for (size_t i = 0; i < n; ++i) {
        uint32_t ub = 0u;
        uint32_t uf = 0u;
        std::memcpy(&ub, &pb[i], 4);
        std::memcpy(&uf, &pf[i], 4);
        uint16_t hb = static_cast<uint16_t>(ub >> 16);
        uint16_t hf = static_cast<uint16_t>(uf >> 16);
        int32_t ob = (hb & 0x8000u) ? -static_cast<int32_t>(hb & 0x7fffu)
                                    : static_cast<int32_t>(hb);
        int32_t of = (hf & 0x8000u) ? -static_cast<int32_t>(hf & 0x7fffu)
                                    : static_cast<int32_t>(hf);
        uint32_t diff = static_cast<uint32_t>(ob > of ? (ob - of) : (of - ob));
        if (diff > max_bf16_ulp) {
          max_bf16_ulp = diff;
        }
      }
      CHECK_LE(max_bf16_ulp, 1u);
    }
  }

  // Invalid values keep the default route.
  {
    auto [a_base, k_base, lk_base] = run(2048, "0", nullptr);
    auto [a_ovr, k_ovr, lk_ovr] = run(2048, "1", "5");
    if (ready) {
      CHECK_EQ(
          lk_ovr,
          static_cast<int64_t>(
              is_g13d
                  ? omarchy::ComputeKernel::
                        SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8
                  : omarchy::ComputeKernel::
                        SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4));
    }
  }

  unsetenv("MLX_OMARCHY_SDPA_G13C_BLK");
  if (had_g13c) {
    setenv("MLX_OMARCHY_SDPA_G13C_FAST", saved_g13c.c_str(), 1);
  } else {
    unsetenv("MLX_OMARCHY_SDPA_G13C_FAST");
  }
  unsetenv("MLX_OMARCHY_SDPA_ONLINE_ROPE");
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  unsetenv("MLX_OMARCHY_ROPE_NORM_PAIR");
  unsetenv("MLX_OMARCHY_FUSED_TRIO");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
}

TEST_CASE("dispatch_rope_pair two-arg overload links and matches unfused rope") {
  // Q-24: the two-arg overload is the planner's plain-pair route. It
  // shipped as a declaration plus a call site with no definition, which
  // hid a link error behind dead code. This test calls the overload
  // directly so the symbol cannot regress, and pins the pair kernel's
  // output bit-exact against the unfused ropes.
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const int D = 64;
  array q = astype(
      random::normal(Shape{1, 8, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array k = astype(
      random::normal(Shape{1, 2, 1, D}, float32, std::nullopt, stream),
      bfloat16, stream);
  array offset = array(5, int32);
  eval({q, k, offset});
  sync_stream(stream);

  array q_ref = fast::rope(
      q, D, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  array k_ref = fast::rope(
      k, D, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  eval({q_ref, k_ref});
  sync_stream(stream);

  array qr = fast::rope(
      q, D, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  array kr = fast::rope(
      k, D, false, 10000.0f, 1.0f, offset, std::nullopt, stream);
  std::array<array, 2> nodes{qr, kr};
  bool fired = omarchy::dispatch_rope_pair(nodes, stream);
  if (fired) {
    sync_stream(stream);
    expect_bit_exact(q_ref, nodes[0], stream);
    expect_bit_exact(k_ref, nodes[1], stream);
  } else {
    // The capability gate refused: the ordinary path stays exact and the
    // link contract (the symbol resolves) is still exercised.
    eval({qr, kr});
    sync_stream(stream);
    expect_bit_exact(q_ref, qr, stream);
    expect_bit_exact(k_ref, kr, stream);
  }
}

// The RMSNorm -> RoPE fold computes the norm inside the rope dispatch and
// never gives the norm or the view between them a buffer. A caller that
// keeps that view and ropes it again in a later eval must still read it:
// the planner folds only nodes that nothing outside the graph holds.
TEST_CASE("rope norm fold leaves a caller-held norm view readable") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  unsetenv("MLX_OMARCHY_ROPE_NORM_FOLD");
  array x = astype(
      random::normal(Shape{1, 16, 8, 128}, float32, std::nullopt, stream),
      bfloat16, stream);
  array w = astype(
      random::normal(Shape{128}, float32, std::nullopt, stream), bfloat16,
      stream);
  eval({x, w});
  sync_stream(stream);
  auto normed_view = [&] {
    return transpose(fast::rms_norm(x, w, 1e-6f, stream), {0, 2, 1, 3}, stream);
  };
  auto rope_of = [&](const array& in) {
    return fast::rope(in, 128, false, 1e6f, 1.0f, 0, std::nullopt, stream);
  };

  // Reference: the norm view materialised in an eval of its own.
  array ref_in = normed_view();
  eval({ref_in});
  sync_stream(stream);
  array ref = rope_of(ref_in);
  eval({ref});
  sync_stream(stream);

  // Nothing outside the graph holds the view: the fold may fire.
  array folded = rope_of(normed_view());
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({folded});
  sync_stream(stream);
  const uint64_t folded_dispatches =
      counters().vk_compute_dispatches.load() - before;

  // The caller holds the view across two evals (this crashed when the
  // fold claimed it: the second rope read a buffer-less input).
  array held = normed_view();
  array first = rope_of(held);
  before = counters().vk_compute_dispatches.load();
  eval({first});
  sync_stream(stream);
  const uint64_t held_dispatches =
      counters().vk_compute_dispatches.load() - before;
  CHECK(held.data_shared_ptr() != nullptr);
  array second = rope_of(held);
  eval({second});
  sync_stream(stream);

  MESSAGE("[rope-norm fold] dispatches folded ", folded_dispatches,
          " held ", held_dispatches);
  CHECK_LT(folded_dispatches, held_dispatches);
  expect_bit_exact(ref, first, stream);
  expect_bit_exact(ref, second, stream);
  // The fused path matches the materialised norm at bf16 granularity.
  CHECK(allclose(ref, folded, 1e-2, 1e-2, false, stream).item<bool>());
}

TEST_CASE("SdpaCausalFlashCoopmatBF16Steel folds out-transpose bit-exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!caps.cooperative_matrix_bf16 ||
      !caps.storage_buffer_16bit_access ||
      !caps.shader_int16 ||
      caps.subgroup_size != 32u) {
    return;
  }
  for (int q_len : {128, 131}) {
    const int heads = 8;
    const int kv_heads = 2;
    const int D = 128;
    array q = astype(
        random::normal(Shape{1, heads, q_len, D}, float32, std::nullopt, stream),
        bfloat16, stream);
    array k = astype(
        random::normal(Shape{1, kv_heads, q_len, D}, float32, std::nullopt, stream),
        bfloat16, stream);
    array v = astype(
        random::normal(Shape{1, kv_heads, q_len, D}, float32, std::nullopt, stream),
        bfloat16, stream);
    eval({q, k, v});
    sync_stream(stream);
    auto run = [&](const char* tr_flag) {
      setenv("MLX_OMARCHY_SDPA_FLASH_STEEL", "1", 1);
      setenv("MLX_OMARCHY_SDPA_TRANSPOSE", tr_flag, 1);
      array y = reshape(
          transpose(
              fast::scaled_dot_product_attention(
                  q, k, v, 1.0f / std::sqrt(static_cast<float>(D)), -1, "causal",
                  std::nullopt, std::nullopt, false, stream),
              {0, 2, 1, 3},
              stream),
          {1, q_len, heads * D},
          stream);
      uint64_t before = counters().vk_compute_dispatches.load();
      eval({y});
      sync_stream(stream);
      return std::make_tuple(
          y,
          counters().vk_compute_dispatches.load() - before,
          counters().last_dispatched_kernel.load());
    };
    auto [ref, n_ref, last_ref] = run("0");
    auto [got, n_got, last_got] = run("1");
    unsetenv("MLX_OMARCHY_SDPA_FLASH_STEEL");
    unsetenv("MLX_OMARCHY_SDPA_TRANSPOSE");
    CHECK_EQ(n_ref, 2);
    CHECK_EQ(n_got, 1);
    CHECK_EQ(
        last_got,
        static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Steel));
    expect_bit_exact(ref, got, stream);
  }
}

TEST_CASE("eager message gate channel batch folds q/k/v triple") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int D = 128;
  const int R = 64;
  std::vector<array> h, w, wf, wm;
  for (int i = 0; i < 3; ++i) {
    h.push_back(add(
        random::normal(Shape{1, 1, D}, float32, std::nullopt, stream),
        full(Shape{1, 1, 1}, 1.0f, float32, stream),
        stream));
    w.push_back(astype(
        random::normal(Shape{R, 2 * D}, float32, std::nullopt, stream),
        bfloat16, stream));
    wf.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
    wm.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
  }
  // The model passes messages[..., i, :] slices of one buffer, and the
  // q/k/v hidden rows arrive as unevaluated tape nodes (layer
  // projections), so the fold must settle them mid-dispatch.
  array messages = reshape(
      add(random::normal(Shape{3 * D}, float32, std::nullopt, stream),
          full(Shape{1}, 1.0f, float32, stream),
          stream),
      Shape{1, 3, D},
      stream);
  for (int i = 0; i < 3; ++i) {
    w[i].eval();
    wf[i].eval();
    wm[i].eval();
  }
  sync_stream(stream);

  auto forward = [&] {
    std::vector<array> outs;
    for (int i = 0; i < 3; ++i) {
      array msg = slice(
          messages, Shape{0, i, 0}, Shape{1, i + 1, D}, stream);
      array st = fast::inkling_message_gate_pre_down(
          h[i], msg, w[i], 1e-6f, stream);
      outs.push_back(fast::inkling_message_gate_post(
          st, wf[i], wm[i], h[i], msg, stream));
    }
    return outs;
  };

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "0", 1);
  omarchy::clear_fold_plan_cache();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  const uint64_t solo = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "1", 1);
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  const uint64_t folded =
      counters().vk_compute_dispatches.load() - before;
  // The candidate tape holds only the six gate nodes (the h/messages
  // producers were realized by the baseline eval), so two dispatches is
  // exactly PreDownX3 + PostX3.
  CHECK(solo > folded);
  CHECK_EQ(folded, 2);
  for (size_t i = 0; i < 3; ++i) {
    INFO("channel ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_INKLING_MG_BATCH");
}

TEST_CASE("eager message gate pair stays unbatched") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int D = 128;
  const int R = 64;
  array h = random::normal(Shape{1, D}, float32, std::nullopt, stream);
  std::vector<array> msg, w, wf, wm;
  for (int i = 0; i < 2; ++i) {
    msg.push_back(random::normal(Shape{1, D}, float32, std::nullopt, stream));
    w.push_back(astype(
        random::normal(Shape{R, 2 * D}, float32, std::nullopt, stream),
        bfloat16, stream));
    wf.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
    wm.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
  }
  h.eval();
  for (int i = 0; i < 2; ++i) {
    msg[i].eval();
    w[i].eval();
    wf[i].eval();
    wm[i].eval();
  }
  sync_stream(stream);
  std::vector<array> outs;
  for (int i = 0; i < 2; ++i) {
    array st =
        fast::inkling_message_gate_pre_down(h, msg[i], w[i], 1e-6f, stream);
    outs.push_back(
        fast::inkling_message_gate_post(st, wf[i], wm[i], h, msg[i], stream));
  }
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({outs[0], outs[1]});
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 4);
}

TEST_CASE("eager message gate channel batch settles a declined foreign claim") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int D = 128;
  const int R = 64;
  // Inputs are realized up front and shared by both arms so the two tapes
  // are numerically identical; only the tape nodes are rebuilt per arm.
  std::vector<array> h_src, w, wf, wm;
  for (int i = 0; i < 3; ++i) {
    h_src.push_back(
        random::normal(Shape{1, 1, D}, float32, std::nullopt, stream));
    w.push_back(astype(
        random::normal(Shape{R, 2 * D}, float32, std::nullopt, stream),
        bfloat16, stream));
    wf.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
    wm.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
  }
  array messages_src = reshape(
      add(random::normal(Shape{3 * D}, float32, std::nullopt, stream),
          full(Shape{1}, 1.0f, float32, stream),
          stream),
      Shape{1, 3, D},
      stream);
  array claimed_src =
      random::normal(Shape{1, 1, D}, float32, std::nullopt, stream);
  for (int i = 0; i < 3; ++i) {
    h_src[i].eval();
    w[i].eval();
    wf[i].eval();
    wm[i].eval();
  }
  messages_src.eval();
  claimed_src.eval();
  sync_stream(stream);

  // `claimed` is channel 0's h input. When `phantom` is set it also feeds
  // a consumer already marked `available`, so its tape use-count never
  // drains and the tape never schedules it: it stays unscheduled and dead
  // through the first fixpoint, and the settle has to materialize it
  // mid-dispatch. In the claimed arm it is additionally registered as a
  // foreign skip claim whose owner never fires in this window, so only
  // the deferred fallback round can eval it ordinarily — the old code
  // dropped foreign skip-claimed nodes and returned false.
  auto forward = [&](bool phantom) {
    array claimed =
        add(claimed_src, full(Shape{1}, 1.0f, float32, stream), stream);
    array ghost = add(claimed, h_src[0], stream);
    if (phantom) {
      ghost.set_status(array::Status::available);
    }
    std::vector<array> outs;
    for (int i = 0; i < 3; ++i) {
      array hi = i == 0 ? claimed
                        : add(h_src[i],
                              full(Shape{1}, 1.0f, float32, stream),
                              stream);
      array msg = slice(
          messages_src, Shape{0, i, 0}, Shape{1, i + 1, D}, stream);
      array st = fast::inkling_message_gate_pre_down(
          hi, msg, w[i], 1e-6f, stream);
      outs.push_back(fast::inkling_message_gate_post(
          st, wf[i], wm[i], hi, msg, stream));
    }
    return std::tuple{outs, claimed, ghost};
  };
  auto run = [&](std::vector<array>& outs, array& ghost, bool phantom) {
    std::vector<array> targets{outs[0], outs[1], outs[2]};
    if (phantom) {
      targets.push_back(ghost);
    }
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval(std::move(targets));
    sync_stream(stream);
    return counters().vk_compute_dispatches.load() - before;
  };

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "0", 1);
  omarchy::clear_fold_plan_cache();
  auto [baseline, baseline_claim, baseline_ghost] = forward(false);
  const uint64_t solo = run(baseline, baseline_ghost, false);

  // Owners-resolve arm: the same unscheduled ancestor evals in the
  // settle's first fixpoint — no foreign claim, no fallback needed.
  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "1", 1);
  omarchy::clear_fold_plan_cache();
  auto [ref, ref_claim, ref_ghost] = forward(true);
  const uint64_t folded_ref = run(ref, ref_ghost, true);

  // Declined-owner arm: the foreign claim dead-ends the first fixpoint,
  // the deferred round evals it, and the fold still dispatches in one
  // pass.
  omarchy::clear_fold_plan_cache();
  auto [candidate, dead_claim, cand_ghost] = forward(true);
  omarchy::register_skip_claim_for_test(dead_claim);
  const uint64_t folded_claim = run(candidate, cand_ghost, true);
  unsetenv("MLX_OMARCHY_INKLING_MG_BATCH");

  CHECK(solo > folded_ref);
  CHECK_EQ(folded_claim, folded_ref);
  for (size_t i = 0; i < 3; ++i) {
    INFO("channel ", i);
    expect_bit_exact(baseline[i], ref[i], stream);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
}

TEST_CASE("eager message gate channel batch declines on per-channel eps") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int D = 128;
  const int R = 64;
  const float eps[3] = {1e-6f, 1e-5f, 1e-6f};
  std::vector<array> h, w, wf, wm;
  for (int i = 0; i < 3; ++i) {
    h.push_back(add(
        random::normal(Shape{1, 1, D}, float32, std::nullopt, stream),
        full(Shape{1, 1, 1}, 1.0f, float32, stream),
        stream));
    w.push_back(astype(
        random::normal(Shape{R, 2 * D}, float32, std::nullopt, stream),
        bfloat16, stream));
    wf.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
    wm.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
  }
  array messages = reshape(
      add(random::normal(Shape{3 * D}, float32, std::nullopt, stream),
          full(Shape{1}, 1.0f, float32, stream),
          stream),
      Shape{1, 3, D},
      stream);
  for (int i = 0; i < 3; ++i) {
    w[i].eval();
    wf[i].eval();
    wm[i].eval();
  }
  sync_stream(stream);

  auto forward = [&] {
    std::vector<array> outs;
    for (int i = 0; i < 3; ++i) {
      array msg = slice(
          messages, Shape{0, i, 0}, Shape{1, i + 1, D}, stream);
      array st = fast::inkling_message_gate_pre_down(
          h[i], msg, w[i], eps[i], stream);
      outs.push_back(fast::inkling_message_gate_post(
          st, wf[i], wm[i], h[i], msg, stream));
    }
    return outs;
  };

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "0", 1);
  omarchy::clear_fold_plan_cache();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  const uint64_t solo = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "1", 1);
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  const uint64_t folded =
      counters().vk_compute_dispatches.load() - before;
  // Channel 1 carries a different eps, so the triple must stay solo
  // (the x3 pair would dispatch exactly twice).
  CHECK_GT(folded, 2);
  for (size_t i = 0; i < 3; ++i) {
    INFO("channel ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_INKLING_MG_BATCH");
}

TEST_CASE("eager message gate channel batch declines non-contiguous input") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int D = 128;
  const int R = 64;
  std::vector<array> h, w, wf, wm;
  for (int i = 0; i < 3; ++i) {
    h.push_back(add(
        random::normal(Shape{1, 1, D}, float32, std::nullopt, stream),
        full(Shape{1, 1, 1}, 1.0f, float32, stream),
        stream));
    w.push_back(astype(
        random::normal(Shape{R, 2 * D}, float32, std::nullopt, stream),
        bfloat16, stream));
    wf.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
    wm.push_back(random::normal(Shape{D, R}, float32, std::nullopt, stream));
  }
  // Channel 1 reads a transposed down-weight view: the base is
  // realized first so the transpose stays a strided {1,D} view.
  array w1_dense = astype(
      random::normal(Shape{2 * D, R}, float32, std::nullopt, stream),
      bfloat16, stream);
  w1_dense.eval();
  w[1] = transpose(w1_dense, {1, 0}, stream);
  array messages = reshape(
      add(random::normal(Shape{3 * D}, float32, std::nullopt, stream),
          full(Shape{1}, 1.0f, float32, stream),
          stream),
      Shape{1, 3, D},
      stream);
  for (int i = 0; i < 3; ++i) {
    w[i].eval();
    wf[i].eval();
    wm[i].eval();
  }
  sync_stream(stream);
  CHECK(!w[1].flags().row_contiguous);

  auto forward = [&] {
    std::vector<array> outs;
    for (int i = 0; i < 3; ++i) {
      array msg = slice(
          messages, Shape{0, i, 0}, Shape{1, i + 1, D}, stream);
      array st = fast::inkling_message_gate_pre_down(
          h[i], msg, w[i], 1e-6f, stream);
      outs.push_back(fast::inkling_message_gate_post(
          st, wf[i], wm[i], h[i], msg, stream));
    }
    return outs;
  };

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "0", 1);
  omarchy::clear_fold_plan_cache();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline[0], baseline[1], baseline[2]});
  sync_stream(stream);
  const uint64_t solo = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_INKLING_MG_BATCH", "1", 1);
  omarchy::clear_fold_plan_cache();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate[0], candidate[1], candidate[2]});
  sync_stream(stream);
  const uint64_t folded =
      counters().vk_compute_dispatches.load() - before;
  // The x3 kernels index bound ranges densely, so the batch must
  // decline and replay all three pairs solo (the x3 pair would
  // dispatch exactly twice).
  CHECK_GT(folded, 2);
  for (size_t i = 0; i < 3; ++i) {
    INFO("channel ", i);
    expect_bit_exact(baseline[i], candidate[i], stream);
  }
  unsetenv("MLX_OMARCHY_INKLING_MG_BATCH");
}

namespace {

// fast::inkling_moe_combine feeding fast::inkling_post_mlp_conv_res at
// decode (L == 1), with the shapes the model passes.
struct CombineConvRes {
  array experts;
  array route;
  array st;
  array cw;
  array res;

  CombineConvRes(int B, int TK, int C, const Stream& stream)
      : experts(bf16_normal({B, 1, TK, C}, 0.5f, stream)),
        route(random::uniform(Shape{B, 1, TK}, float32, std::nullopt, stream)),
        st(bf16_normal({B, 3, C}, 0.5f, stream)),
        cw(bf16_normal({C, 4, 1}, 0.25f, stream)),
        res(random::normal(Shape{B, 1, C}, float32, std::nullopt, stream)) {
    eval({experts, route, st, cw, res});
    sync_stream(stream);
  }

  static array bf16_normal(Shape shape, float scale, const Stream& stream) {
    return astype(
        multiply(
            random::normal(shape, float32, std::nullopt, stream),
            array(scale),
            stream),
        bfloat16,
        stream);
  }

  std::vector<array> forward(const Stream& stream, bool keep_x) const {
    array x = fast::inkling_moe_combine(experts, route, stream);
    auto outs = fast::inkling_post_mlp_conv_res(
        st, x, cw, res, 0.4472136f, 1e-6f, stream);
    if (keep_x) {
      outs.push_back(x);
    }
    return outs;
  }

  // Dispatches of one eval of forward(), and its outputs.
  std::pair<uint64_t, std::vector<array>> run(
      const Stream& stream, bool fused, bool keep_x = false) const {
    if (fused) {
      enable_fusion();
    } else {
      setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
    }
    omarchy::clear_fold_plan_cache();
    auto outs = forward(stream, keep_x);
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval(outs);
    sync_stream(stream);
    return {counters().vk_compute_dispatches.load() - before, outs};
  }
};

// The conv-res split kernels need subgroup-32 arithmetic, and the combine
// variants one binding more than the plain ones (10 with the apply tail).
bool combine_convres_split_route(const Stream& stream) {
  auto& dev = omarchy::get_command_encoder(stream).device();
  const auto& caps = dev.capabilities();
  return caps.subgroup_size == 32u &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 10u;
}

} // namespace

TEST_CASE("eager moe combine folds into the post-mlp conv-res split") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const bool split_route = combine_convres_split_route(stream);
  // Inkling-2-Mini decode (C = 2304, 9 chunks), a short last chunk with a
  // top-k tail below the 4-expert step, and two tokens.
  const int shapes[3][3] = {{1, 8, 2304}, {1, 6, 600}, {2, 8, 512}};
  // The split pass with a separate norm apply (G13C's default), then the
  // last-workgroup apply route (the other parts' default), so every device
  // runs both combine kernels.
  for (const char* apply : {"0", "1"}) {
    setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", apply, 1);
    for (const auto& s : shapes) {
      INFO("B=", s[0], " TK=", s[1], " C=", s[2], " apply=", std::string(apply));
      CombineConvRes g(s[0], s[1], s[2], stream);
      auto [unfused, baseline] = g.run(stream, false);
      auto [folded, candidate] = g.run(stream, true);
      if (split_route) {
        CHECK_EQ(folded + 1, unfused);
      }
      for (size_t i = 0; i < 3; ++i) {
        INFO("output ", i);
        expect_bit_exact(baseline[i], candidate[i], stream);
      }
    }
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
  }
}

TEST_CASE("eager moe combine fold replays or declines off its contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  CombineConvRes g(1, 8, 2304, stream);
  auto [unfused, baseline] = g.run(stream, false);
  SUBCASE("planned, then refused off the split route: the combine replays") {
    setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("a combine output the caller keeps is not folded") {
    auto [n, candidate] = g.run(stream, true, true);
    CHECK_EQ(n, unfused);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(baseline[i], candidate[i], stream);
    }
  }
}

namespace {

// An Inkling split conv-norm (post-attention or post-MLP) whose normed
// output is the partial row of a depth attention, with or without its
// RMSNorm, as at decode. With `combine`, the post-MLP x is an
// InklingMoeCombine of 8 expert rows (L == 1).
struct ConvNormDepth {
  bool post_mlp;
  bool with_norm;
  bool combine;
  array experts;
  array route;
  array st;
  array x;
  array cw;
  array res;
  array blocks;
  array queries;
  array nw;
  float scale;

  ConvNormDepth(
      bool post_mlp,
      bool with_norm,
      int B,
      int L,
      int C,
      int K,
      int Q,
      const Stream& stream,
      bool combine = false)
      : post_mlp(post_mlp),
        with_norm(with_norm),
        combine(combine),
        experts(CombineConvRes::bf16_normal({B, L, 8, C}, 0.5f, stream)),
        route(random::uniform(Shape{B, L, 8}, float32, std::nullopt, stream)),
        st(CombineConvRes::bf16_normal({B, 3, C}, 0.5f, stream)),
        x(CombineConvRes::bf16_normal({B, L, C}, 0.5f, stream)),
        cw(CombineConvRes::bf16_normal({C, 4, 1}, 0.25f, stream)),
        res(post_mlp
                ? random::normal(Shape{B, L, C}, float32, std::nullopt, stream)
                : CombineConvRes::bf16_normal({B, L, C}, 1.0f, stream)),
        blocks(random::normal(Shape{K, B, L, C}, float32, std::nullopt, stream)),
        queries(random::normal(Shape{Q, C}, float32, std::nullopt, stream)),
        nw(CombineConvRes::bf16_normal(
            Q == 1 ? Shape{C} : Shape{Q, C}, 1.0f, stream)),
        scale(1.0f / std::sqrt(static_cast<float>(C))) {
    eval({experts, route, st, x, cw, res, blocks, queries, nw});
    sync_stream(stream);
  }

  // The producer's other two outputs and the consumer output; the normed
  // output last when `keep_normed`.
  std::vector<array> forward(const Stream& stream, bool keep_normed) const {
    std::vector<array> outs;
    std::vector<array> conv;
    if (post_mlp) {
      const array xv =
          combine ? fast::inkling_moe_combine(experts, route, stream) : x;
      conv = fast::inkling_post_mlp_conv_res(
          st, xv, cw, res, 0.4472136f, 1e-6f, stream);
      outs = {conv[0], conv[1]};
    } else {
      conv = fast::inkling_post_attn_conv_norm(
          st, x, cw, res, 0.4472136f, 1e-6f, true, stream);
      outs = {conv[0], conv[2]};
    }
    const array normed = conv[post_mlp ? 2 : 1];
    conv.clear();
    outs.push_back(
        with_norm ? fast::depth_attention_norm(
                        blocks, normed, queries, nw, scale, 1e-6f, stream)
                  : fast::depth_attention(blocks, normed, queries, scale, stream));
    if (keep_normed) {
      outs.push_back(normed);
    }
    return outs;
  }

  // Dispatches of one eval of forward(), and its outputs.
  std::pair<uint64_t, std::vector<array>> run(
      const Stream& stream, bool fused, bool keep_normed = false) const {
    if (fused) {
      enable_fusion();
    } else {
      setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
    }
    omarchy::clear_fold_plan_cache();
    auto outs = forward(stream, keep_normed);
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval(outs);
    sync_stream(stream);
    return {counters().vk_compute_dispatches.load() - before, outs};
  }
};

} // namespace

TEST_CASE("eager conv-norm NormApply folds into the depth-attention load") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const bool split_route = combine_convres_split_route(stream);
  // Inkling-2-Mini decode (C = 2304, 9 chunks), a short last chunk
  // (C = 600), two rows by batch and by length, one query (sliding layers)
  // and three (full layers).
  const int shapes[4][5] = {
      {1, 1, 2304, 3, 1}, {1, 1, 600, 1, 3}, {2, 1, 512, 5, 1}, {1, 2, 512, 2, 3}};
  // The split pass with a separate NormApply (G13C's default) folds; the
  // last-workgroup apply route has no NormApply to fold.
  for (const char* apply : {"0", "1"}) {
    setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", apply, 1);
    for (const bool post_mlp : {false, true}) {
      for (const bool with_norm : {false, true}) {
        for (const auto& s : shapes) {
          INFO("post_mlp=", post_mlp, " norm=", with_norm, " B=", s[0], " L=", s[1],
               " C=", s[2], " K=", s[3], " Q=", s[4], " apply=", std::string(apply));
          ConvNormDepth g(post_mlp, with_norm, s[0], s[1], s[2], s[3], s[4], stream);
          auto [unfused, baseline] = g.run(stream, false);
          auto [folded, candidate] = g.run(stream, true);
          if (split_route) {
            CHECK_EQ(folded + (apply[0] == '0' ? 1 : 0), unfused);
          }
          for (size_t i = 0; i < 3; ++i) {
            INFO("output ", i);
            expect_bit_exact(baseline[i], candidate[i], stream);
          }
        }
      }
    }
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
  }
}

TEST_CASE("eager conv-norm NormApply fold shares the conv-res with the combine fold") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", "0", 1);
  for (const bool with_norm : {false, true}) {
    INFO("norm=", with_norm);
    ConvNormDepth g(true, with_norm, 1, 1, 2304, 3, 1, stream, true);
    auto [unfused, baseline] = g.run(stream, false);
    auto [folded, candidate] = g.run(stream, true);
    if (combine_convres_split_route(stream)) {
      CHECK_EQ(folded + 2, unfused);
    }
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(baseline[i], candidate[i], stream);
    }
    // Off the split route the combine replays and the producer has no
    // NormApply to defer.
    setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, refused] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("refused output ", i);
      expect_bit_exact(ref[i], refused[i], stream);
    }
  }
  unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
}

TEST_CASE("eager conv-norm NormApply fold applies late or declines off its contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", "0", 1);
  ConvNormDepth g(true, true, 1, 1, 2304, 3, 1, stream);
  SUBCASE("a consumer off the vec4 route runs the NormApply itself") {
    setenv("MLX_OMARCHY_INKLING_DEPTH_VEC4", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_DEPTH_VEC4");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("a producer off the split route leaves nothing to fold") {
    setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("a normed output the caller keeps is not folded") {
    auto [ref_n, ref] = g.run(stream, false, true);
    auto [n, candidate] = g.run(stream, true, true);
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 4; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
}

namespace {

// A bf16 residual row whose magnitude doubles from one 32-channel subgroup to
// the next in each group of eight. Every chunk's eight sum-of-squares
// subgroup partials then span 2^14, so their addition order shows in the RMS
// scale.
array subgroup_scaled_res(int C, const Stream& stream) {
  array sg = bitwise_and(
      right_shift(arange(C, int32, stream), array(5), stream), array(7), stream);
  array mult = astype(left_shift(array(1), sg, stream), float32, stream);
  array row = astype(
      CombineConvRes::bf16_normal({1, 1, C}, 1.0f, stream), float32, stream);
  return astype(multiply(row, mult, stream), bfloat16, stream);
}

// The Inkling decode attention tail: the o_proj (a 4-bit group-64
// QuantizedMatmul of one token, N == C) feeding
// fast::inkling_post_attn_conv_norm, whose normed output is the partial row
// of a depth attention, with or without its RMSNorm.
struct OprojConvNormDepth {
  bool with_norm;
  array attn;
  std::vector<array> wq;
  array st;
  array cw;
  array res;
  array blocks;
  array queries;
  array nw;
  float scale;

  OprojConvNormDepth(bool with_norm, int k, int C, int K, int Q, const Stream& stream)
      : with_norm(with_norm),
        attn(CombineConvRes::bf16_normal({1, 1, k}, 1.0f, stream)),
        wq(quantize(
            CombineConvRes::bf16_normal({C, k}, 0.05f, stream),
            64,
            4,
            "affine",
            std::nullopt,
            stream)),
        st(CombineConvRes::bf16_normal({1, 3, C}, 0.5f, stream)),
        cw(CombineConvRes::bf16_normal({C, 4, 1}, 0.25f, stream)),
        res(subgroup_scaled_res(C, stream)),
        blocks(random::normal(Shape{K, 1, 1, C}, float32, std::nullopt, stream)),
        queries(random::normal(Shape{Q, C}, float32, std::nullopt, stream)),
        nw(CombineConvRes::bf16_normal(
            Q == 1 ? Shape{C} : Shape{Q, C}, 1.0f, stream)),
        scale(1.0f / std::sqrt(static_cast<float>(C))) {
    eval({attn, wq[0], wq[1], wq[2], st, cw, res, blocks, queries, nw});
    sync_stream(stream);
  }

  // The conv-norm's residual and new state and the consumer output; the
  // o_proj row last when `keep_x`.
  std::vector<array> forward(const Stream& stream, bool keep_x) const {
    array x = quantized_matmul(
        attn, wq[0], wq[1], wq[2], true, 64, 4, "affine", std::nullopt, stream);
    auto conv = fast::inkling_post_attn_conv_norm(
        st, x, cw, res, 0.4472136f, 1e-6f, true, stream);
    std::vector<array> outs{conv[0], conv[2]};
    const array normed = conv[1];
    conv.clear();
    outs.push_back(
        with_norm ? fast::depth_attention_norm(
                        blocks, normed, queries, nw, scale, 1e-6f, stream)
                  : fast::depth_attention(blocks, normed, queries, scale, stream));
    if (keep_x) {
      outs.push_back(x);
    }
    return outs;
  }

  // Dispatches of one fused-chain eval of forward(), and its outputs; with
  // `fold` off, MLX_OMARCHY_INKLING_OPROJ_CONVRES=0. Only the run with the
  // fold off clears the fold plan cache, so the run with it on after it
  // takes the fold only when the flag is part of the plan key.
  std::pair<uint64_t, std::vector<array>> run(
      const Stream& stream, bool fold, bool keep_x = false) const {
    enable_fusion();
    if (fold) {
      unsetenv("MLX_OMARCHY_INKLING_OPROJ_CONVRES");
    } else {
      setenv("MLX_OMARCHY_INKLING_OPROJ_CONVRES", "0", 1);
    }
    if (!fold) {
      omarchy::clear_fold_plan_cache();
    }
    auto outs = forward(stream, keep_x);
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval(outs);
    sync_stream(stream);
    unsetenv("MLX_OMARCHY_INKLING_OPROJ_CONVRES");
    return {counters().vk_compute_dispatches.load() - before, outs};
  }
};

// The fold's GEMV is the R2S4W2 batch-1 column; MLX_OMARCHY_WORD_R2S4=1 and
// MLX_OMARCHY_G14C_FAST_ONLY=1 make the composed o_proj take it on every
// part, so both sides of each comparison run the same column.
bool oproj_convres_route(const Stream& stream) {
  return combine_convres_split_route(stream) &&
      omarchy::get_command_encoder(stream).device().compute().binding_limit() >=
      11u;
}

struct OprojColumn {
  OprojColumn() {
    setenv("MLX_OMARCHY_WORD_R2S4", "1", 1);
    setenv("MLX_OMARCHY_G14C_FAST_ONLY", "1", 1);
  }
  ~OprojColumn() {
    unsetenv("MLX_OMARCHY_WORD_R2S4");
    unsetenv("MLX_OMARCHY_G14C_FAST_ONLY");
  }
};

} // namespace

TEST_CASE("eager o_proj GEMV folds the post-attention conv-norm split") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const OprojColumn column;
  const bool route = oproj_convres_route(stream);
  // Inkling-2-Mini decode's 9 chunks (C = 2304) with one query (sliding
  // layers), and a last chunk of 64 channels (C = 2112) with three (full
  // layers). k = 1024 keeps the o_proj on the B1 column.
  const int shapes[2][4] = {{1024, 2304, 3, 1}, {1024, 2112, 5, 3}};
  for (const auto& s : shapes) {
    OprojConvNormDepth g(false, s[0], s[1], s[2], s[3], stream);
    // The split pass with a separate NormApply (G13C's default) and the
    // last-workgroup apply route both fold: the consumer applies the scale.
    for (const char* apply : {"0", "1"}) {
      setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", apply, 1);
      for (const bool with_norm : {false, true}) {
        INFO("norm=", with_norm, " k=", s[0], " C=", s[1], " K=", s[2],
             " Q=", s[3], " apply=", std::string(apply));
        g.with_norm = with_norm;
        auto [unfolded, baseline] = g.run(stream, false);
        auto [folded, candidate] = g.run(stream, true);
        if (route) {
          CHECK_EQ(folded + 1, unfolded);
        }
        for (size_t i = 0; i < 3; ++i) {
          INFO("output ", i);
          expect_bit_exact(baseline[i], candidate[i], stream);
        }
      }
      unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
    }
  }
}

TEST_CASE("eager o_proj conv-norm fold replays or declines off its contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const OprojColumn column;
  setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", "0", 1);
  OprojConvNormDepth g(true, 1024, 2304, 3, 1, stream);
  SUBCASE("a consumer off the vec4 route forms the partials by dispatch") {
    setenv("MLX_OMARCHY_INKLING_DEPTH_VEC4", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_DEPTH_VEC4");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("off the split route the o_proj replays") {
    setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("off the R2S4W2 batch-1 column the o_proj replays") {
    setenv("MLX_OMARCHY_WORD_B1", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_WORD_B1");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("an o_proj row the caller keeps is not folded") {
    auto [ref_n, ref] = g.run(stream, false, true);
    auto [n, candidate] = g.run(stream, true, true);
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 4; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
}

TEST_CASE("eager f32 softcap chain folds Divide-Tanh-Multiply to one dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array logits = random::normal(Shape{1, 512}, float32);
  // The model writes `tanh(logits / c) * c` with a Python float, so each
  // side materializes its own scalar array holding the same value.
  array cap_in(15.0f);
  array cap_out(15.0f);
  logits.eval();
  cap_in.eval();
  cap_out.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_SOFTCAP_CHAIN", "0", 1);
  array baseline = multiply(tanh(divide(logits, cap_in, stream), stream),
                            cap_out, stream);
  baseline.eval();
  sync_stream(stream);

  unsetenv("MLX_OMARCHY_SOFTCAP_CHAIN");
  uint64_t before = counters().vk_compute_dispatches.load();
  array candidate = multiply(tanh(divide(logits, cap_in, stream), stream),
                             cap_out, stream);
  candidate.eval();
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
  expect_bit_exact(baseline, candidate, stream);

  // One shared cap array (tanh(logits / c) * c with c reused) folds too.
  before = counters().vk_compute_dispatches.load();
  array shared = multiply(tanh(divide(logits, cap_in, stream), stream),
                          cap_in, stream);
  shared.eval();
  sync_stream(stream);
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, 1);
  expect_bit_exact(baseline, shared, stream);
}

TEST_CASE("eager f32 softcap chain declines on unequal caps") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array logits = random::normal(Shape{1, 512}, float32);
  array cap_in(15.0f);
  array cap_out(30.0f);
  logits.eval();
  cap_in.eval();
  cap_out.eval();
  sync_stream(stream);

  setenv("MLX_OMARCHY_SOFTCAP_CHAIN", "0", 1);
  uint64_t before = counters().vk_compute_dispatches.load();
  array baseline = multiply(tanh(divide(logits, cap_in, stream), stream),
                            cap_out, stream);
  baseline.eval();
  sync_stream(stream);
  const uint64_t unfolded =
      counters().vk_compute_dispatches.load() - before;

  unsetenv("MLX_OMARCHY_SOFTCAP_CHAIN");
  before = counters().vk_compute_dispatches.load();
  array candidate = multiply(tanh(divide(logits, cap_in, stream), stream),
                             cap_out, stream);
  candidate.eval();
  sync_stream(stream);
  // Unequal caps are not the softcap motif: the fold declines and the
  // three ops take their own dispatches.
  CHECK_EQ(counters().vk_compute_dispatches.load() - before, unfolded);
  expect_bit_exact(baseline, candidate, stream);
}

TEST_CASE("eager AsType(bf16->f32) -> rms_norm fold is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  // The model motif: hidden_states.astype(float32) feeds an unweighted
  // f32 fast::rms_norm; the fold binds the bf16 source and widens
  // in-register, erasing the standalone Cast dispatch bit-identically.
  const int n = 2304;
  array x = astype(
      random::normal(Shape{4, n}, float32, std::nullopt, stream), bfloat16,
      stream);
  x.eval();
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), float32,
      stream);
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array xf = astype(x, float32, stream);
    return fast::rms_norm(xf, nw, 1e-5f, stream);
  };
  const auto& caps = omarchy::device().capabilities();
  const bool fold_admits =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0 &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u;

  setenv("MLX_OMARCHY_CAST_NORM_BF16IN", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  uint64_t per_node = counters().vk_compute_dispatches.load() - before;

  setenv("MLX_OMARCHY_CAST_NORM_BF16IN", "1", 1);
  omarchy::env_note_eval();
  auto candidate = forward();
  before = counters().vk_compute_dispatches.load();
  eval({candidate});
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;

  if (fold_admits) {
    CHECK_EQ(per_node, 2);
    CHECK_EQ(fused, 1);
  } else {
    CHECK_EQ(fused, per_node);
  }
  INFO("folded output");
  expect_bit_exact(baseline, candidate, stream);
  unsetenv("MLX_OMARCHY_CAST_NORM_BF16IN");
  omarchy::env_note_eval();
}

TEST_CASE("eager AsType(bf16->f32) -> rms_norm fold declines a shared cast") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int n = 2304;
  array x = astype(
      random::normal(Shape{4, n}, float32, std::nullopt, stream), bfloat16,
      stream);
  x.eval();
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), float32,
      stream);
  nw.eval();
  sync_stream(stream);
  // The cast has two consumers (the norm plus an external root), so the
  // fold must decline: the f32 intermediate has to materialize.
  auto forward = [&] {
    array xf = astype(x, float32, stream);
    array normed = fast::rms_norm(xf, nw, 1e-5f, stream);
    return std::vector<array>{xf, normed};
  };
  setenv("MLX_OMARCHY_CAST_NORM_BF16IN", "1", 1);
  omarchy::env_note_eval();
  auto outs = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({outs[0], outs[1]});
  sync_stream(stream);
  uint64_t fused = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(fused, 2);
  INFO("cast copy");
  expect_bit_exact(outs[0], astype(x, float32, stream), stream);
  unsetenv("MLX_OMARCHY_CAST_NORM_BF16IN");
  omarchy::env_note_eval();
}

TEST_CASE("eager AsType(bf16->f32) -> rms_norm fold honors the vec4 norm opt-out") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  const int n = 2304;
  array x = astype(
      random::normal(Shape{4, n}, float32, std::nullopt, stream), bfloat16,
      stream);
  x.eval();
  // Full-width weight: the scalar FastRmsNormF32 fallback rejects a unit
  // weight, so the opt-out baseline needs the per-channel form.
  array nw = astype(
      random::normal(Shape{n}, float32, std::nullopt, stream), float32,
      stream);
  nw.eval();
  sync_stream(stream);
  auto forward = [&] {
    array xf = astype(x, float32, stream);
    return fast::rms_norm(xf, nw, 1e-5f, stream);
  };
  // Scalar-norm baseline: the vec4 f32 path is opted out, so the unfused
  // pair runs Cast + scalar FastRmsNormF32 (2 dispatches).
  setenv("MLX_OMARCHY_NORM_F32_VEC4", "0", 1);
  setenv("MLX_OMARCHY_CAST_NORM_BF16IN", "0", 1);
  omarchy::env_note_eval();
  auto baseline = forward();
  uint64_t before = counters().vk_compute_dispatches.load();
  eval({baseline});
  sync_stream(stream);
  const uint64_t per_node = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(per_node, 2);
  // With the fold allowed — and even under force-admit — the same opt-out
  // must decline it: the fold runs the vec4 math the flag turns off.
  for (const char* mode : {"1", "2"}) {
    setenv("MLX_OMARCHY_CAST_NORM_BF16IN", mode, 1);
    omarchy::env_note_eval();
    auto candidate = forward();
    before = counters().vk_compute_dispatches.load();
    eval({candidate});
    sync_stream(stream);
    CHECK_EQ(counters().vk_compute_dispatches.load() - before, 2);
    INFO("vec4 opt-out, mode ", mode);
    expect_bit_exact(baseline, candidate, stream);
  }
  unsetenv("MLX_OMARCHY_CAST_NORM_BF16IN");
  unsetenv("MLX_OMARCHY_NORM_F32_VEC4");
  omarchy::env_note_eval();
}

namespace {

// The Inkling decode MoE tail: the expert output GEMM (a transposed nvfp4
// gather_qmm of 8 index rows, m == 1, per-expert output global scales), the
// view to the combine's expert rows, fast::inkling_moe_combine and
// fast::inkling_post_mlp_conv_res, whose normed output is the partial row
// of a depth attention, with or without its RMSNorm.
struct ExpertsConvNormDepth {
  bool with_norm;
  array x;
  array w;
  array scales;
  array gs;
  array lhs;
  array rhs;
  array route;
  array st;
  array cw;
  array res;
  array blocks;
  array queries;
  array nw;
  float scale;

  static array expert_ids() {
    static const uint32_t ids[8] = {7u, 2u, 11u, 0u, 5u, 9u, 3u, 8u};
    return array(ids, Shape{8}, uint32);
  }

  ExpertsConvNormDepth(bool with_norm, int k, int C, int K, int Q, const Stream& stream)
      : with_norm(with_norm),
        x(CombineConvRes::bf16_normal({8, 1, k}, 1.0f, stream)),
        w(random::bits(Shape{12, C, k / 8}, 4, std::nullopt, stream)),
        scales(astype(
            random::randint(
                array(0x28), array(0x48), Shape{12, C, k / 16}, int32,
                std::nullopt, stream),
            uint8,
            stream)),
        gs(random::uniform(
            array(2000.0f), array(2688.0f), Shape{12}, float32, std::nullopt,
            stream)),
        lhs(arange(8, uint32, stream)),
        rhs(expert_ids()),
        route(random::uniform(Shape{1, 1, 8}, float32, std::nullopt, stream)),
        st(CombineConvRes::bf16_normal({1, 3, C}, 0.5f, stream)),
        cw(CombineConvRes::bf16_normal({C, 4, 1}, 0.25f, stream)),
        res(astype(subgroup_scaled_res(C, stream), float32, stream)),
        blocks(random::normal(Shape{K, 1, 1, C}, float32, std::nullopt, stream)),
        queries(random::normal(Shape{Q, C}, float32, std::nullopt, stream)),
        nw(CombineConvRes::bf16_normal(
            Q == 1 ? Shape{C} : Shape{Q, C}, 1.0f, stream)),
        scale(1.0f / std::sqrt(static_cast<float>(C))) {
    eval({x, w, scales, gs, lhs, rhs, route, st, cw, res, blocks, queries, nw});
    sync_stream(stream);
  }

  // The conv-res's residual and new state and the consumer output; the
  // expert rows last when `keep_rows`.
  std::vector<array> forward(const Stream& stream, bool keep_rows) const {
    array rows = gather_qmm(
        x, w, scales, std::nullopt, lhs, rhs, true, 16, 4, "nvfp4", gs, false,
        stream);
    array xv = fast::inkling_moe_combine(
        reshape(rows, {1, 1, 8, rows.shape(-1)}, stream), route, stream);
    auto conv = fast::inkling_post_mlp_conv_res(
        st, xv, cw, res, 0.4472136f, 1e-6f, stream);
    std::vector<array> outs{conv[0], conv[1]};
    const array normed = conv[2];
    conv.clear();
    outs.push_back(
        with_norm ? fast::depth_attention_norm(
                        blocks, normed, queries, nw, scale, 1e-6f, stream)
                  : fast::depth_attention(blocks, normed, queries, scale, stream));
    if (keep_rows) {
      outs.push_back(rows);
    }
    return outs;
  }

  // Dispatches of one fused-chain eval of forward(), and its outputs; with
  // `fold` off, MLX_OMARCHY_INKLING_GATHER_CONVRES=0. Only the run with the
  // fold off clears the fold plan cache, so the run with it on after it
  // takes the fold only when the flag is part of the plan key.
  std::pair<uint64_t, std::vector<array>> run(
      const Stream& stream, bool fold, bool keep_rows = false) const {
    enable_fusion();
    if (fold) {
      setenv("MLX_OMARCHY_INKLING_GATHER_CONVRES", "1", 1);
    } else {
      setenv("MLX_OMARCHY_INKLING_GATHER_CONVRES", "0", 1);
      omarchy::clear_fold_plan_cache();
    }
    auto outs = forward(stream, keep_rows);
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval(outs);
    sync_stream(stream);
    unsetenv("MLX_OMARCHY_INKLING_GATHER_CONVRES");
    return {counters().vk_compute_dispatches.load() - before, outs};
  }
};

// The fold's gather is the lanes-8 two-rows-per-lane kernel;
// MLX_OMARCHY_GATHER_NVFP4_LANES=8 makes the composed gather take it on
// every part, so both sides of each comparison run the same kernel.
struct ExpertsLanes8 {
  ExpertsLanes8() {
    setenv("MLX_OMARCHY_GATHER_NVFP4_LANES", "8", 1);
  }
  ~ExpertsLanes8() {
    unsetenv("MLX_OMARCHY_GATHER_NVFP4_LANES");
  }
};

bool gather_convres_route(const Stream& stream) {
  auto& dev = omarchy::get_command_encoder(stream).device();
  const auto& caps = dev.capabilities();
  return combine_convres_split_route(stream) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u &&
      caps.storage_buffer_16bit_access &&
      omarchy::gather_qmm_sub_fp_epilogue_default_part(
          caps.device_name, caps.driver_sha) &&
      dev.compute().binding_limit() >= 13u;
}

// Bitwise equality, signed zeros included (expect_bit_exact compares
// values, and +0.0 == -0.0).
void expect_same_bits(const array& a, const array& b, const Stream& stream) {
  const Dtype bits = a.itemsize() == 2 ? uint16 : uint32;
  array same = array_equal(view(a, bits, stream), view(b, bits, stream), false, stream);
  same.eval();
  CHECK(same.item<bool>());
}

} // namespace

TEST_CASE("eager expert output GEMM folds the post-mlp combine conv-res split") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const ExpertsLanes8 lanes;
  const bool route = gather_convres_route(stream);
  // Inkling-2-Mini decode's 9 chunks (C = 2304) with one query (sliding
  // layers), and a last chunk of 64 channels (C = 2112) with three (full
  // layers).
  const int shapes[2][4] = {{512, 2304, 3, 1}, {256, 2112, 5, 3}};
  // Fixed inputs: MLX seeds from the clock otherwise. On lavapipe about one
  // seed in twenty made the two kernels round an expert row apart while the
  // gather's output scale was not `precise`; these four are among them.
  for (const uint64_t seed : {4u, 5u, 34u, 35u}) {
    INFO("seed ", seed);
    random::seed(seed);
    for (const auto& s : shapes) {
      ExpertsConvNormDepth g(false, s[0], s[1], s[2], s[3], stream);
      // The split pass with a separate NormApply (G13C's default) and the
      // last-workgroup apply route both fold: the consumer applies the scale.
      for (const char* apply : {"0", "1"}) {
        setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", apply, 1);
        for (const bool with_norm : {false, true}) {
          INFO("norm=", with_norm, " k=", s[0], " C=", s[1], " K=", s[2],
               " Q=", s[3], " apply=", std::string(apply));
          g.with_norm = with_norm;
          auto [unfolded, baseline] = g.run(stream, false);
          auto [folded, candidate] = g.run(stream, true);
          if (route) {
            CHECK_EQ(folded + 1, unfolded);
          }
          for (size_t i = 0; i < 3; ++i) {
            INFO("output ", i);
            expect_bit_exact(baseline[i], candidate[i], stream);
          }
        }
        unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
      }
    }
  }
}

TEST_CASE("eager expert output GEMM fold replays or declines off its contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const ExpertsLanes8 lanes;
  setenv("MLX_OMARCHY_INKLING_CONVRES_FUSED", "0", 1);
  ExpertsConvNormDepth g(true, 512, 2304, 3, 1, stream);
  SUBCASE("a consumer off the vec4 route forms the partials by dispatch") {
    setenv("MLX_OMARCHY_INKLING_DEPTH_VEC4", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_DEPTH_VEC4");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("off the lanes-8 gather the gather replays") {
    setenv("MLX_OMARCHY_GATHER_NVFP4_LANES", "16", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("off the split route the gather replays") {
    setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("expert rows the caller keeps are not folded") {
    auto [ref_n, ref] = g.run(stream, false, true);
    auto [n, candidate] = g.run(stream, true, true);
    CHECK_EQ(n, ref_n);
    for (size_t i = 0; i < 4; ++i) {
      INFO("output ", i);
      expect_bit_exact(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("zero routing weights keep the split kernel's signed zeros") {
    // Every expert product is a signed zero. The split kernel's sum starts
    // from +0.0, so x is +0.0 even where all eight rows are negative, and
    // the new-state row stores x.
    g.route = zeros_like(g.route, stream);
    eval({g.route});
    auto [ref_n, ref] = g.run(stream, false);
    auto [n, candidate] = g.run(stream, true);
    if (gather_convres_route(stream)) {
      CHECK_EQ(n + 1, ref_n);
    }
    for (size_t i = 0; i < 3; ++i) {
      INFO("output ", i);
      expect_same_bits(ref[i], candidate[i], stream);
    }
  }
  SUBCASE("G17C leaves the gather conv-res fold off by default") {
    auto& dev = omarchy::get_command_encoder(stream).device();
    if (dev.capabilities().device_name.find("G17C") != std::string::npos) {
      auto [ref_n, ref] = g.run(stream, false);
      enable_fusion();
      unsetenv("MLX_OMARCHY_INKLING_GATHER_CONVRES");
      auto outs = g.forward(stream, false);
      const uint64_t before = counters().vk_compute_dispatches.load();
      eval(outs);
      sync_stream(stream);
      const uint64_t default_n = counters().vk_compute_dispatches.load() - before;
      CHECK_EQ(default_n, ref_n);
      for (size_t i = 0; i < 3; ++i) {
        INFO("output ", i);
        expect_bit_exact(ref[i], outs[i], stream);
      }
    }
  }
  unsetenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
}

// ---------------------------------------------------------------------
// Eager elementwise-chain fusion: the planner folds same-shape,
// sole-consumer elementwise runs into one FusedChain dispatch on the
// eager path. The scope only opens when the tape carries an anchor op
// (tanh, sum, ...), so each fused arm below ends in an anchor. The
// unfused reference materializes every intermediate across eval
// boundaries, where no tape can hold a fusable run.
// ---------------------------------------------------------------------

TEST_CASE("eager elementwise chain collapses to one dispatch and stays bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array u = random::normal(Shape{256}, float32);
  u.eval();
  sync_stream(stream);
  array m_ref = multiply(u, array(2.0f), stream);
  m_ref.eval();
  array w_ref = add(m_ref, array(-1.0f), stream);
  w_ref.eval();
  array out_ref = tanh(w_ref, stream);
  out_ref.eval();
  sync_stream(stream);
  // [Multiply -> Add -> Tanh] fills all three leaf slots AND
  // materializes intermediates: leaf slot 2 doubles as the first
  // intermediate writeback in fused_chain.comp, so this is the shape
  // that clobbered leaf2 before the writeback was gated on a free slot.
  array out = tanh(
      add(multiply(u, array(2.0f), stream), array(-1.0f), stream), stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(n, 1);
  expect_bit_exact(out_ref, out, stream);
}

TEST_CASE("eager elementwise chain reads tape-produced scalar leaves bit-exactly") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array u = random::normal(Shape{256}, float32);
  array v1 = random::normal(Shape{256}, float32);
  array v2 = random::normal(Shape{256}, float32);
  eval({u, v1, v2});
  sync_stream(stream);
  array s1 = sum(v1, stream);
  array s2 = sum(v2, stream);
  eval({s1, s2});
  array m_ref = multiply(u, s1, stream);
  m_ref.eval();
  array w_ref = add(m_ref, s2, stream);
  w_ref.eval();
  array out_ref = tanh(w_ref, stream);
  out_ref.eval();
  sync_stream(stream);
  // Same shape, but the scalar leaves are produced inside the fused
  // tape itself (the random::uniform range/lo pattern that exposed the
  // leaf-slot writeback collision).
  array s1b = sum(v1, stream);
  array s2b = sum(v2, stream);
  array out = tanh(add(multiply(u, s1b, stream), s2b, stream), stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(n, 3);  // two reduces + one chain dispatch (five unfused)
  expect_bit_exact(out_ref, out, stream);
}

TEST_CASE("eager elementwise chain degrades cleanly past the leaf cap") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array u = random::normal(Shape{256}, float32);
  u.eval();
  sync_stream(stream);
  array d0 = divide(u, array(2.0f), stream);
  d0.eval();
  array d1 = minimum(d0, array(3.0f), stream);
  d1.eval();
  array d2 = multiply(d1, array(4.0f), stream);
  d2.eval();
  array d3 = add(d2, array(5.0f), stream);
  d3.eval();
  array out_ref = tanh(d3, stream);
  out_ref.eval();
  sync_stream(stream);
  // The planner accounts leaves as it extends, so the run splits at
  // the 3-leaf cap into two complete chains - [Divide -> Minimum] and
  // [Multiply -> Add -> Tanh] reading the materialized tail - rather
  // than degrading mid-eval.
  array out = tanh(
      add(
          multiply(
              minimum(divide(u, array(2.0f), stream), array(3.0f), stream),
              array(4.0f),
              stream),
          array(5.0f),
          stream),
      stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(n, 2);
  expect_bit_exact(out_ref, out, stream);
}

TEST_CASE("eager cast-edge head folds bool->f32 into the chain") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array x = random::normal(Shape{256}, float32);
  array w = random::normal(Shape{256}, float32);
  x.eval();
  w.eval();
  sync_stream(stream);
  // Reference under the per-node path.
  array mask_ref = astype(greater(x, array(0.0f), stream), float32, stream);
  array out_ref = multiply(mask_ref, w, stream);
  out_ref.eval();
  sync_stream(stream);
  // astype(bool->f32) heads the chain and multiply extends it: the cast
  // dispatches zero kernels of its own, so the pair costs one chain
  // dispatch plus the comparison.
  array out = multiply(
      astype(greater(x, array(0.0f), stream), float32, stream),
      w,
      stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(n, 2);  // Greater + one FusedChain (AsType + Multiply fused)
  expect_bit_exact(out_ref, out, stream);
}

TEST_CASE("eager cast-edge head folds bf16->f32 into the chain") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array x = random::normal(Shape{8, 32}, bfloat16);
  array w = random::normal(Shape{8, 32}, float32);
  x.eval();
  w.eval();
  sync_stream(stream);
  array cast_ref = astype(x, float32, stream);
  array out_ref = minimum(multiply(cast_ref, w, stream), array(1.0f), stream);
  out_ref.eval();
  sync_stream(stream);
  // Three chain members [AsType, Multiply, Minimum] share one dispatch;
  // the f32 leaf decode of the bf16 source matches the CastBF16F32
  // kernel's widening exactly.
  array out = minimum(
      multiply(astype(x, float32, stream), w, stream),
      array(1.0f),
      stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(n, 1);
  expect_bit_exact(out_ref, out, stream);
}

TEST_CASE("eager cast-edge f32->f16 narrowing keeps its own dispatch") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array x = random::normal(Shape{128}, float32);
  array w = random::normal(Shape{128}, float16);
  x.eval();
  w.eval();
  sync_stream(stream);
  // float16_t rounding differs from the chain's integer RNE on M1, so
  // the f32->f16 edge is deliberately refused and stays a CastF32F16
  // dispatch; the result is still correct by the standalone kernel.
  array out = add(
      astype(x, float16, stream),
      multiply(w, array(2.0f, float16), stream),
      stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK(n >= 2);  // cast + fused (or per-node) elementwise run
  array ref = add(
      astype(x, float16, stream),
      multiply(w, array(2.0f, float16), stream),
      stream);
  ref.eval();
  sync_stream(stream);
  expect_bit_exact(ref, out, stream);
}

TEST_CASE("eager chain leaves fold-claimed nodes to their own roles") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);
  array x = random::normal(Shape{256}, float32);
  array w = random::normal(Shape{256}, float32);
  x.eval();
  w.eval();
  sync_stream(stream);
  // The multiply is claimed by another fold role (registered through the
  // test hook). The elem-chain scan must not scoop it into a group:
  // folding its AsType producer would strand the chain head without a
  // materialized buffer when the claimed member evaluates through its
  // own role instead of the chain (the add_norm double-claim crash).
  array mask = astype(greater(x, array(0.0f), stream), float32, stream);
  array out = multiply(mask, w, stream);
  omarchy::register_skip_claim_for_test(out);
  array out_ref = multiply(
      astype(greater(x, array(0.0f), stream), float32, stream),
      w,
      stream);
  out_ref.eval();
  sync_stream(stream);
  uint64_t before = counters().vk_compute_dispatches.load();
  out.eval();
  sync_stream(stream);
  uint64_t n = counters().vk_compute_dispatches.load() - before;
  CHECK_EQ(n, 3);  // Greater + AsType + Multiply: no chain may form
  expect_bit_exact(out_ref, out, stream);
}

TEST_CASE("qmm f16 gemv unfused default policy and bit-exact parity") {
  using namespace omarchy;
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string radv_no_drv = "AMD Radeon RX 9070";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)";
  const std::string llp = "llvmpipe (LLVM 15.0.6, 256 bits)";

  const char* saved_env = std::getenv("MLX_OMARCHY_F16_GEMV_UNFUSED");
  std::optional<std::string> saved =
      saved_env ? std::optional<std::string>(saved_env) : std::nullopt;
  const char* saved_fg_env = std::getenv("MLX_OMARCHY_FUSED_GEMV");
  std::optional<std::string> saved_fg =
      saved_fg_env ? std::optional<std::string>(saved_fg_env) : std::nullopt;
  auto restore_env = [&]() {
    if (saved) {
      setenv("MLX_OMARCHY_F16_GEMV_UNFUSED", saved->c_str(), 1);
    } else {
      unsetenv("MLX_OMARCHY_F16_GEMV_UNFUSED");
    }
    if (saved_fg) {
      setenv("MLX_OMARCHY_FUSED_GEMV", saved_fg->c_str(), 1);
    } else {
      unsetenv("MLX_OMARCHY_FUSED_GEMV");
    }
    omarchy::env_note_eval();
  };

  unsetenv("MLX_OMARCHY_F16_GEMV_UNFUSED");
  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  omarchy::env_note_eval();
  CHECK(qmm_f16_gemv_unfused_default(radv));
  CHECK(!qmm_f16_gemv_unfused_default(radv_no_drv));
  CHECK(!qmm_f16_gemv_unfused_default(g14c));
  CHECK(!qmm_f16_gemv_unfused_default(b60));
  CHECK(!qmm_f16_gemv_unfused_default(llp));

  setenv("MLX_OMARCHY_F16_GEMV_UNFUSED", "", 1);
  omarchy::env_note_eval();
  CHECK(qmm_f16_gemv_unfused_default(radv));
  CHECK(!qmm_f16_gemv_unfused_default(g14c));

  // Explicit MLX_OMARCHY_FUSED_GEMV=1 overrides the RADV default unless
  // MLX_OMARCHY_F16_GEMV_UNFUSED is explicitly set.
  unsetenv("MLX_OMARCHY_F16_GEMV_UNFUSED");
  setenv("MLX_OMARCHY_FUSED_GEMV", "1", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_f16_gemv_unfused_default(radv));

  setenv("MLX_OMARCHY_F16_GEMV_UNFUSED", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_f16_gemv_unfused_default(radv));
  CHECK(qmm_f16_gemv_unfused_default(g14c));
  CHECK(qmm_f16_gemv_unfused_default(llp));

  unsetenv("MLX_OMARCHY_FUSED_GEMV");
  setenv("MLX_OMARCHY_F16_GEMV_UNFUSED", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_f16_gemv_unfused_default(radv));

  if (compute_available()) {
    Stream stream = gpu_stream();
    enable_fusion();
    set_compile_mode(CompileMode::disabled);
    // Qwen1.5-MoE unaligned pair (N=60, N=1) and aligned SwiGLU pair (N=512, K=2048).
    array x = random::normal(Shape{1, 1, 2048}, float16);
    array w0_f = random::normal(Shape{60, 2048}, float16);
    array w1_f = random::normal(Shape{1, 2048}, float16);
    array wg_f = random::normal(Shape{512, 2048}, float16);
    array wu_f = random::normal(Shape{512, 2048}, float16);
    auto q0 = quantize(w0_f, 64, 4, "affine", std::nullopt, stream);
    auto q1 = quantize(w1_f, 64, 4, "affine", std::nullopt, stream);
    auto qg = quantize(wg_f, 64, 4, "affine", std::nullopt, stream);
    auto qu = quantize(wu_f, 64, 4, "affine", std::nullopt, stream);
    eval(std::vector<array>{x, q0[0], q0[1], q0[2], q1[0], q1[1], q1[2],
                            qg[0], qg[1], qg[2], qu[0], qu[1], qu[2]});
    sync_stream(stream);

    auto run_block = [&](const char* flag) {
      setenv("MLX_OMARCHY_F16_GEMV_UNFUSED", flag, 1);
      omarchy::env_note_eval();
      array r0 = quantized_matmul(
          x, q0[0], q0[1], q0[2], true, 64, 4, "affine", std::nullopt, stream);
      array r1 = quantized_matmul(
          x, q1[0], q1[1], q1[2], true, 64, 4, "affine", std::nullopt, stream);
      array g = quantized_matmul(
          x, qg[0], qg[1], qg[2], true, 64, 4, "affine", std::nullopt, stream);
      array u = quantized_matmul(
          x, qu[0], qu[1], qu[2], true, 64, 4, "affine", std::nullopt, stream);
      array sw = multiply(multiply(g, sigmoid(g, stream), stream), u, stream);
      eval(std::vector<array>{r0, r1, sw});
      sync_stream(stream);
      return std::tuple<array, array, array>{r0, r1, sw};
    };

    auto [r0_f, r1_f, sw_f] = run_block("0");
    auto [r0_u, r1_u, sw_u] = run_block("1");
    expect_bit_exact(r0_f, r0_u, stream);
    expect_bit_exact(r1_f, r1_u, stream);
    expect_bit_exact(sw_f, sw_u, stream);
  }
  restore_env();
}

TEST_CASE("q4 gather_qmm moe epilogue fold is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);

  const int E = 16;
  const int K = 128;
  const int N = 256;
  const int top_k = 8;
  const int HC = 4;
  array wf = multiply(
      random::normal(Shape{E, N, K}, float32, std::nullopt, stream),
      array(0.05f),
      stream);
  auto q = quantize(wf, 64, 4, "affine", std::nullopt, stream);
  array w = q[0];
  array s = astype(q[1], bfloat16, stream);
  array b = astype(q[2], bfloat16, stream);
  eval(std::vector<array>{w, s, b});
  sync_stream(stream);

  for (int M : {1, 4}) {
    const int idx_n = M * top_k;
    array x = astype(
        random::normal(Shape{1, M, top_k, 1, K}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    std::vector<uint32_t> rhs_vec(idx_n);
    for (int i = 0; i < idx_n; ++i) {
      rhs_vec[i] = static_cast<uint32_t>((i * 7 + 3) % E);
    }
    array rhs = array(rhs_vec.data(), Shape{1, M, top_k}, uint32);
    array weights = softmax(
        random::normal(Shape{1, M, top_k}, float32, std::nullopt, stream),
        -1,
        true,
        stream);
    array shared_exp = astype(
        random::normal(Shape{1, M, N}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    array shared_gate = astype(
        random::normal(Shape{1, M, 1}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    array hyper = astype(
        random::normal(Shape{1, M, HC * N}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    array inject = astype(
        random::normal(Shape{1, M, HC}, float32, std::nullopt, stream),
        bfloat16,
        stream);
    eval(std::vector<array>{
        x, rhs, weights, shared_exp, shared_gate, hyper, inject});
    sync_stream(stream);

    auto run_chain = [&](bool with_hc) {
      array lhs = reshape(
          arange(idx_n, uint32, stream), Shape{1, M, top_k}, stream);
      array g = gather_qmm(
          x, w, s, b, lhs, rhs, true, 64, 4, "affine", std::nullopt, false,
          stream);
      array g_sq = squeeze(g, -2, stream);
      array cmb = fast::inkling_moe_combine(g_sq, weights, stream);
      array shr =
          fast::moe_shared_residual(cmb, shared_exp, shared_gate, stream);
      return with_hc ? fast::hc_inject(hyper, shr, inject, HC, stream) : shr;
    };

    for (bool with_hc : {false, true}) {
      setenv("MLX_OMARCHY_GATHER_Q4_WSUM", "0", 1);
      omarchy::env_note_eval();
      uint64_t before = counters().vk_compute_dispatches.load();
      array ref = run_chain(with_hc);
      eval({ref});
      sync_stream(stream);
      uint64_t ref_dispatches =
          counters().vk_compute_dispatches.load() - before;

      unsetenv("MLX_OMARCHY_GATHER_Q4_WSUM");
      unsetenv("MLX_OMARCHY_GATHER_Q4_MOE_EPI");
      omarchy::env_note_eval();
      before = counters().vk_compute_dispatches.load();
      array got = run_chain(with_hc);
      eval({got});
      sync_stream(stream);
      uint64_t fused_dispatches =
          counters().vk_compute_dispatches.load() - before;

      // Second eval exercises FoldPlanTemplate instantiation cache.
      array got2 = run_chain(with_hc);
      eval({got2});
      sync_stream(stream);

      CHECK_LT(fused_dispatches, ref_dispatches);
      expect_bit_exact(ref, got, stream);
      expect_bit_exact(ref, got2, stream);
    }
  }
  unsetenv("MLX_OMARCHY_GATHER_Q4_WSUM");
  unsetenv("MLX_OMARCHY_GATHER_Q4_MOE_EPI");
  omarchy::env_note_eval();
}

namespace {

// Raw bf16 bits, so a signed zero or a NaN payload counts as a difference.
void expect_same_bf16_bits(
    const array& a, const array& b, const Stream& stream) {
  REQUIRE_EQ(a.dtype(), bfloat16);
  REQUIRE_EQ(b.dtype(), bfloat16);
  REQUIRE_EQ(a.size(), b.size());
  array ab = contiguous(view(a, uint16, stream), false, stream);
  array bb = contiguous(view(b, uint16, stream), false, stream);
  eval({ab, bb});
  sync_stream(stream);
  for (size_t i = 0; i < ab.size(); ++i) {
    INFO("mismatch at ", i);
    CHECK_EQ(ab.data<uint16_t>()[i], bb.data<uint16_t>()[i]);
  }
}

// A decode sublayer's tail: the Q4 g64 output projection of one row, then
// fast::hc_inject of that row into the hyper-connection streams.
struct ProjectionInject {
  int hc;
  array x;
  std::vector<array> wq;
  array hyper;
  array inject;

  // x starts `x_pad` elements into its buffer.
  ProjectionInject(int k, int n, int hc, const Stream& stream, int x_pad = 0)
      : hc(hc),
        x(CombineConvRes::bf16_normal({1, 1, k + x_pad}, 1.0f, stream)),
        wq(quantize(
            CombineConvRes::bf16_normal({n, k}, 0.05f, stream),
            64,
            4,
            "affine",
            std::nullopt,
            stream)),
        hyper(CombineConvRes::bf16_normal({1, 1, hc * n}, 1.0f, stream)),
        inject(CombineConvRes::bf16_normal({1, 1, hc}, 0.7f, stream)) {
    eval({x, wq[0], wq[1], wq[2], hyper, inject});
    sync_stream(stream);
    if (x_pad != 0) {
      x = slice(x, {0, 0, x_pad}, {1, 1, k + x_pad}, stream);
      eval({x});
      sync_stream(stream);
    }
  }

  array project(const Stream& stream) const {
    return quantized_matmul(
        x, wq[0], wq[1], wq[2], true, 64, 4, "affine", std::nullopt, stream);
  }

  // Dispatches of one eval, the last kernel it dispatched, and its outputs:
  // the injected streams, then the projected row when `keep_row`.
  struct Run {
    uint64_t dispatches;
    int64_t last_kernel;
    std::vector<array> outs;
  };
  Run run(const Stream& stream, const char* fold, bool keep_row = false) const {
    enable_fusion();
    setenv("MLX_OMARCHY_QMM_HC_INJECT", fold, 1);
    omarchy::env_note_eval();
    array row = project(stream);
    std::vector<array> outs{fast::hc_inject(hyper, row, inject, hc, stream)};
    if (keep_row) {
      outs.push_back(row);
    }
    row = array(0.0f);
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval(outs);
    sync_stream(stream);
    unsetenv("MLX_OMARCHY_QMM_HC_INJECT");
    omarchy::env_note_eval();
    return {
        counters().vk_compute_dispatches.load() - before,
        counters().last_dispatched_kernel.load(),
        outs};
  }
};

bool projection_inject_subgroups(const Stream& stream) {
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  return (caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
          caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
}

// MLX_OMARCHY_WORD_R2S4=0 keeps the fold on the plain 2x4 column, the G17C
// pick, on every part. The composed side then runs the part's own word
// column, so these cases also pin that the tile does not move the bits.
struct PlainColumn {
  PlainColumn() {
    setenv("MLX_OMARCHY_WORD_R2S4", "0", 1);
  }
  ~PlainColumn() {
    unsetenv("MLX_OMARCHY_WORD_R2S4");
  }
};

} // namespace

TEST_CASE("q4 output projection folds hc_inject on the plain column") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const PlainColumn column;
  const bool route = projection_inject_subgroups(stream);
  // Qwen4-35B-A3B's stream count and width, one lane block, the N % 8 != 0
  // loop with an odd last row pair, and other stream counts.
  const int shapes[][3] = {
      {1024, 2048, 4}, {64, 64, 4}, {192, 21, 4}, {512, 256, 1}, {128, 40, 7}};
  for (const auto& s : shapes) {
    INFO("k=", s[0], " n=", s[1], " hc=", s[2]);
    omarchy::clear_fold_plan_cache();
    const ProjectionInject g(s[0], s[1], s[2], stream);
    const auto ref = g.run(stream, "0");
    // The second run takes the plan from the fold plan cache.
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto got = g.run(stream, "1");
      if (route) {
        CHECK_EQ(got.dispatches + 1, ref.dispatches);
        CHECK_EQ(
            got.last_kernel,
            static_cast<int64_t>(
                omarchy::ComputeKernel::QmmVecQ4WordSubgroupBF16B1HcInjectEpi));
      }
      expect_same_bf16_bits(ref.outs[0], got.outs[0], stream);
    }
  }
}

TEST_CASE("q4 output projection folds hc_inject on the r2s4w2 fast column") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const OprojColumn column;
  const bool route = projection_inject_subgroups(stream);
  for (const int k : {512, 4096}) {
    INFO("k=", k);
    omarchy::clear_fold_plan_cache();
    const ProjectionInject g(k, 2048, 4, stream);
    const auto ref = g.run(stream, "0");
    for (int repeat = 0; repeat < 2; ++repeat) {
      const auto got = g.run(stream, "1");
      if (route) {
        CHECK_EQ(got.dispatches + 1, ref.dispatches);
        CHECK_EQ(
            got.last_kernel,
            static_cast<int64_t>(omarchy::ComputeKernel::
                                     QmmVecQ4WordSubgroupBF16R2S4W2FastB1HcInjectEpi));
      }
      expect_same_bf16_bits(ref.outs[0], got.outs[0], stream);
    }
  }
}

TEST_CASE("q4 projection hc_inject fold keeps bf16 edge values") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const PlainColumn column;
  ProjectionInject g(128, 64, 4, stream);
  // Signed zeros, infinities, subnormals, the largest finite value and
  // round-to-even neighbors of one, spread over all four streams.
  const uint16_t edge[] = {
      0x0000, 0x8000, 0x7f80, 0xff80, 0x0001, 0x8001, 0x7f7f, 0xff7f,
      0x3f80, 0x3f81, 0xbf80, 0xbf81, 0x0080, 0x8080, 0x3b80};
  std::vector<uint16_t> bits(4 * 64);
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = edge[i % std::size(edge)];
  }
  g.hyper = view(array(bits.data(), Shape{1, 1, 256}, uint16), bfloat16, stream);
  // Stream scales: negative zero, one, the largest finite value (its
  // products overflow) and the smallest normal (its products underflow).
  const uint16_t scales[] = {0x8000, 0x3f80, 0x7f7f, 0x0080};
  g.inject = view(array(scales, Shape{1, 1, 4}, uint16), bfloat16, stream);
  eval({g.hyper, g.inject});
  sync_stream(stream);
  const auto ref = g.run(stream, "0");
  const auto got = g.run(stream, "1");
  if (projection_inject_subgroups(stream)) {
    CHECK_EQ(got.dispatches + 1, ref.dispatches);
  }
  expect_same_bf16_bits(ref.outs[0], got.outs[0], stream);
}

TEST_CASE("q4 projection hc_inject fold replays or declines off its contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const PlainColumn column;
  omarchy::clear_fold_plan_cache();
  SUBCASE("a row the caller keeps is not folded") {
    const ProjectionInject g(128, 64, 4, stream);
    const auto ref = g.run(stream, "0", true);
    const auto got = g.run(stream, "1", true);
    CHECK_EQ(got.dispatches, ref.dispatches);
    expect_same_bf16_bits(ref.outs[0], got.outs[0], stream);
    expect_same_bf16_bits(ref.outs[1], got.outs[1], stream);
  }
  SUBCASE("an x row off the 16-byte grid replays the projection") {
    const ProjectionInject g(128, 64, 4, stream, 4);
    const auto ref = g.run(stream, "0");
    const auto got = g.run(stream, "1");
    CHECK_EQ(got.dispatches, ref.dispatches);
    expect_same_bf16_bits(ref.outs[0], got.outs[0], stream);
  }
  SUBCASE("the word column switched off replays the projection") {
    const ProjectionInject g(128, 64, 4, stream);
    setenv("MLX_OMARCHY_QMM_VEC_Q4_WORD", "0", 1);
    const auto ref = g.run(stream, "0");
    const auto got = g.run(stream, "1");
    unsetenv("MLX_OMARCHY_QMM_VEC_Q4_WORD");
    CHECK_EQ(got.dispatches, ref.dispatches);
    expect_same_bf16_bits(ref.outs[0], got.outs[0], stream);
  }
  SUBCASE("a projection that also reads as the stream scales is not folded") {
    // Square on purpose: hc == n lets one row serve as x and inject.
    const ProjectionInject g(64, 8, 8, stream);
    auto eval_pair = [&](const char* fold) {
      enable_fusion();
      setenv("MLX_OMARCHY_QMM_HC_INJECT", fold, 1);
      omarchy::env_note_eval();
      array out = [&] {
        array row = g.project(stream);
        return fast::hc_inject(g.hyper, row, row, g.hc, stream);
      }();
      eval({out});
      sync_stream(stream);
      unsetenv("MLX_OMARCHY_QMM_HC_INJECT");
      omarchy::env_note_eval();
      return out;
    };
    const array ref = eval_pair("0");
    const array got = eval_pair("1");
    expect_same_bf16_bits(ref, got, stream);
  }
}

// Two sublayers in one eval, as a decode layer runs them: the projection
// fold writes the streams that the MoE gather epilogue fold then reads.
TEST_CASE("q4 projection hc_inject fold feeds the moe epilogue fold") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  set_compile_mode(CompileMode::disabled);
  const PlainColumn column;
  constexpr int E = 8;
  constexpr int K = 128;
  constexpr int N = 256;
  constexpr int top_k = 4;
  constexpr int HC = 4;
  omarchy::clear_fold_plan_cache();
  const ProjectionInject g(K, N, HC, stream);
  auto q = quantize(
      CombineConvRes::bf16_normal({E, N, K}, 0.05f, stream), 64, 4, "affine",
      std::nullopt, stream);
  array xe = CombineConvRes::bf16_normal({1, 1, top_k, 1, K}, 1.0f, stream);
  array shared = CombineConvRes::bf16_normal({1, 1, N}, 1.0f, stream);
  array gate = CombineConvRes::bf16_normal({1, 1, 1}, 1.0f, stream);
  array inject2 = CombineConvRes::bf16_normal({1, 1, HC}, 0.7f, stream);
  const uint32_t ids[top_k] = {5, 0, 7, 2};
  array rhs(ids, Shape{1, 1, top_k}, uint32);
  array weights = softmax(
      random::normal(Shape{1, 1, top_k}, float32, std::nullopt, stream), -1,
      true, stream);
  eval({q[0], q[1], q[2], xe, shared, gate, inject2, rhs, weights});
  sync_stream(stream);
  auto layer = [&](const char* fold) {
    enable_fusion();
    setenv("MLX_OMARCHY_QMM_HC_INJECT", fold, 1);
    omarchy::env_note_eval();
    array out = [&] {
      array h = fast::hc_inject(
          g.hyper, g.project(stream), g.inject, HC, stream);
      array lhs =
          reshape(arange(top_k, uint32, stream), Shape{1, 1, top_k}, stream);
      array experts = squeeze(
          gather_qmm(
              xe, q[0], q[1], q[2], lhs, rhs, true, 64, 4, "affine",
              std::nullopt, false, stream),
          -2, stream);
      array mlp = fast::moe_shared_residual(
          fast::inkling_moe_combine(experts, weights, stream), shared, gate,
          stream);
      return fast::hc_inject(h, mlp, inject2, HC, stream);
    }();
    const uint64_t before = counters().vk_compute_dispatches.load();
    eval({out});
    sync_stream(stream);
    unsetenv("MLX_OMARCHY_QMM_HC_INJECT");
    omarchy::env_note_eval();
    return std::pair{counters().vk_compute_dispatches.load() - before, out};
  };
  const auto [ref_n, ref] = layer("0");
  for (int repeat = 0; repeat < 2; ++repeat) {
    const auto [n, got] = layer("1");
    if (projection_inject_subgroups(stream)) {
      CHECK_EQ(n + 1, ref_n);
    }
    expect_same_bf16_bits(ref, got, stream);
  }
}

TEST_CASE("qwen4 fused bf16 router topk fold is bit-exact") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  enable_fusion();
  set_compile_mode(CompileMode::disabled);

  random::seed(173);
  for (auto [E, K_dim, top_k] : {std::array{256, 256, 8}, {37, 256, 8},
                                {256, 2048, 8}, {255, 264, 16}}) {
    INFO("experts=", E, " width=", K_dim, " top_k=", top_k);
    array w = astype(
        multiply(
            random::normal(Shape{E, K_dim}, float32, std::nullopt, stream),
            array(0.1f),
            stream),
        bfloat16,
        stream);
    eval({w});
    sync_stream(stream);
    for (int M : {1, 4, 64}) {
      CAPTURE(M);
      // Tie all experts across the full ticket range on the boundary case.
      array x = M == 64 ? zeros(Shape{1, M, K_dim}, bfloat16, stream)
                        : astype(
                              random::normal(
                                  Shape{1, M, K_dim}, float32, std::nullopt, stream),
                              bfloat16,
                              stream);
      eval({x});
      sync_stream(stream);

      auto run_router = [&]() -> std::pair<array, array> {
        array xf = reshape(astype(x, float32, stream), Shape{M, K_dim}, stream);
        array wf = astype(transpose(w, {1, 0}, stream), float32, stream);
        array logits = reshape(matmul(xf, wf, stream), Shape{1, M, E}, stream);
        array neg = negative(logits, stream);
        array part = argpartition(neg, top_k - 1, -1, stream);
        array sl = slice(part, {0, 0, 0}, {1, M, top_k}, {1, 1, 1}, stream);
        array inds = stop_gradient(sl, stream);
        array gathered = take_along_axis(logits, inds, -1, stream);
        array scores = softmax(gathered, -1, true, stream);
        return {inds, scores};
      };

      setenv("MLX_OMARCHY_QWEN4_ROUTER_FUSED", "0", 1);
      omarchy::env_note_eval();
      uint64_t before = counters().vk_compute_dispatches.load();
      auto [ref_inds, ref_scores] = run_router();
      eval(std::vector<array>{ref_inds, ref_scores});
      sync_stream(stream);
      uint64_t ref_dispatches =
          counters().vk_compute_dispatches.load() - before;

      unsetenv("MLX_OMARCHY_QWEN4_ROUTER_FUSED");
      omarchy::env_note_eval();
      before = counters().vk_compute_dispatches.load();
      auto [got_inds, got_scores] = run_router();
      eval(std::vector<array>{got_inds, got_scores});
      sync_stream(stream);
      uint64_t fused_dispatches =
          counters().vk_compute_dispatches.load() - before;

      // Second eval exercises FoldPlanTemplate instantiation cache.
      auto [got2_inds, got2_scores] = run_router();
      eval(std::vector<array>{got2_inds, got2_scores});
      sync_stream(stream);

      CHECK_LT(fused_dispatches, ref_dispatches);
      parity_control::break_parity(got_scores);
      expect_same_bits(ref_inds, got_inds, stream);
      expect_same_bits(ref_scores, got_scores, stream);
      expect_same_bits(ref_inds, got2_inds, stream);
      expect_same_bits(ref_scores, got2_scores, stream);
    }
  }
  unsetenv("MLX_OMARCHY_QWEN4_ROUTER_FUSED");
  omarchy::env_note_eval();
}
