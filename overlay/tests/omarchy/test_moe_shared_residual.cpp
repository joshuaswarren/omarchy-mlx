// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
// Fused shared-expert gated residual (fast::moe_shared_residual). One
// dispatch must replace the composed Sigmoid -> Multiply -> Add chain of
// Qwen4's MoE __call__ (`out + sigmoid(gate) * shared`), byte-exact —
// the kernel rounds the sigmoid's store and the product's store to bf16,
// the same double rounding the ElementwiseLite and BinarySimple stores
// apply. The reference side is the composed chain itself, not a
// re-derivation, so the test fails if the fused kernel's arithmetic
// drifts from the ops it folds. Geometry is Qwen4-35B-A3B decode: d=2048.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include <cstdint>
#include <vector>
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;
using mlx::core::omarchy::trace::MlxOmarchyTraceSnapshot;

namespace {
constexpr int D = 2048;

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

array pattern(Shape shape, uint32_t seed, float scale, float shift) {
  size_t n = 1;
  for (auto d : shape) n *= static_cast<size_t>(d);
  std::vector<float> v;
  v.reserve(n);
  uint32_t x = seed;
  for (size_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    v.push_back(((x >> 8) & 0xffff) / 65536.0f * scale - shift);
  }
  return array(v.data(), shape, float32);
}

array bf16(Shape shape, uint32_t seed, float scale, Stream s) {
  return astype(pattern(shape, seed, scale, scale / 2), bfloat16, s);
}

uint64_t compute_dispatches() {
  MlxOmarchyTraceSnapshot snapshot{};
  REQUIRE(mlx_omarchy_trace_snapshot_abi_size() == sizeof(snapshot));
  mlx_omarchy_trace_snapshot(&snapshot);
  return snapshot.vk_compute_dispatches;
}
}  // namespace

TEST_CASE("moe_shared_residual is byte-exact against the composed chain") {
  Stream s = gpu_stream();
  auto residual = bf16({1, 1, D}, 7, 0.5f, s);
  auto expert = bf16({1, 1, D}, 11, 0.25f, s);
  auto gate = bf16({1, 1, 1}, 13, 2.0f, s);

  auto composed = [&] {
    return add(residual, multiply(expert, sigmoid(gate, s), s), s);
  };
  const uint64_t before_ref = compute_dispatches();
  auto ref = composed();
  eval(ref);
  CHECK_GT(compute_dispatches() - before_ref, 1u);

  const uint64_t before = compute_dispatches();
  auto got = fast::moe_shared_residual(residual, expert, gate, s);
  eval(got);
  CHECK_EQ(compute_dispatches() - before, 1u);
  REQUIRE_EQ(got.shape(), ref.shape());
  REQUIRE_EQ(got.dtype(), ref.dtype());
  REQUIRE_MESSAGE(array_equal(got, ref, s).item<bool>(), "residual drifted");

  // A held (non-donatable) input still writes a fresh buffer.
  CHECK_NE(
      got.data_shared_ptr().get(), residual.data_shared_ptr().get());

  // Batched rows {2, 1, d} stay fused: one dispatch, byte-exact per row.
  auto r2 = concatenate({residual, residual}, 0, s);
  auto e2 = concatenate({expert, expert}, 0, s);
  auto g2 = bf16({2, 1, 1}, 17, 2.0f, s);
  auto ref2 = add(r2, multiply(e2, sigmoid(g2, s), s), s);
  eval({r2, e2, g2, ref2});
  const uint64_t before2 = compute_dispatches();
  auto got2 = fast::moe_shared_residual(r2, e2, g2, s);
  eval(got2);
  CHECK_EQ(compute_dispatches() - before2, 1u);
  CHECK(array_equal(got2, ref2, s).item<bool>());

  // A broadcastable gate without the [*, 1] per-row layout composes
  // exactly the chain (a single scalar serving two rows must not be
  // flat-indexed by the kernel).
  auto ref3 = add(r2, multiply(e2, sigmoid(gate, s), s), s);
  eval(ref3);
  const uint64_t before3 = compute_dispatches();
  auto got3 = fast::moe_shared_residual(r2, e2, gate, s);
  eval(got3);
  CHECK_GT(compute_dispatches() - before3, 1u);
  CHECK(array_equal(got3, ref3, s).item<bool>());
}

TEST_CASE("Qwen4 routed combine folds the shared residual only after 16 rows") {
  Stream s = gpu_stream();
  for (int rows : {16, 17, 128}) {
    CAPTURE(rows);
    auto routed = bf16({2, rows, 8, D}, 21, 2.0f, s);
    auto weights = pattern({2, rows, 8}, 22, 0.4f, 0.1f);
    auto shared = bf16({2, rows, D}, 23, 0.5f, s);
    auto gate = bf16({2, rows, 1}, 24, 8.0f, s);
    // Slice a non-zero batch offset and test the 16/17-token boundary.
    routed = slice(routed, {1, 0, 0, 0}, {2, rows, 8, D}, s);
    weights = slice(weights, {1, 0, 0}, {2, rows, 8}, s);
    shared = slice(shared, {1, 0, 0}, {2, rows, D}, s);
    gate = slice(gate, {1, 0, 0}, {2, rows, 1}, s);
    eval({routed, weights, shared, gate});

    const auto before_split = compute_dispatches();
    auto ref = fast::moe_shared_residual(
        fast::inkling_moe_combine(routed, weights, s), shared, gate, s);
    eval(ref);
    REQUIRE_EQ(compute_dispatches() - before_split, 2u);

    const auto before = compute_dispatches();
    auto got = fast::qwen4_moe_combine_shared(routed, weights, shared, gate, s);
    eval(got);
    CHECK_EQ(compute_dispatches() - before, rows == 16 ? 2u : 1u);
    REQUIRE_EQ(got.shape(), ref.shape());
    REQUIRE_EQ(got.dtype(), bfloat16);
    CHECK(array_equal(got, ref, s).item<bool>());
  }
}
