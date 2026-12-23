// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
// Fused Qwen4 hyper-connection mixer (fast::hc_residual_mix). Two dispatches
// must replace the composed GatedResidual chain — group RMSNorm, the g64
// affine down GEMV, the silu/hc gate, the g64 up GEMV and the
// sigmoid*normed mean combine — and must return the same bytes for mixed and
// inject. The reference side is the composed chain itself, not a
// re-derivation, so the test fails if either fused kernel's arithmetic drifts
// from the ops it folds. Geometry is Qwen4-35B-A3B: d=2048, hc=4,
// lowrank=256, hd=8192.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include <cstdint>
#include <limits>
#include <vector>
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;
using mlx::core::omarchy::trace::MlxOmarchyTraceSnapshot;

namespace {
constexpr int D = 2048, HC = 4, LOWRANK = 256;
constexpr int HD = HC * D;
constexpr float EPS = 1e-6f;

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
    v.push_back(
        shift + scale * (static_cast<float>(static_cast<double>(x % 20000u) / 10000.0) - 1.0f));
  }
  return array(v.data(), shape, float32);
}

array bf16(Shape shape, uint32_t seed, float scale, Stream s, float shift = 0.0f) {
  return astype(pattern(shape, seed, scale, shift), bfloat16, s);
}

uint64_t compute_dispatches() {
  MlxOmarchyTraceSnapshot snapshot{};
  REQUIRE(mlx_omarchy_trace_snapshot_abi_size() == sizeof(snapshot));
  mlx_omarchy_trace_snapshot(&snapshot);
  return snapshot.vk_compute_dispatches;
}
}  // namespace

TEST_CASE("hc_residual_mix matches the composed chain byte for byte") {
  if (!gpu::is_available()) {
    return;
  }
  Stream s = gpu_stream();
  array hyper = bf16({HD}, 11u, 1.0f, s);
  array norm_w = bf16({HD}, 12u, 0.25f, s, 1.0f);
  auto qd = quantize(
      bf16({LOWRANK + HC, HD}, 13u, 0.05f, s), 64, 8, "affine", std::nullopt, s);
  auto qu = quantize(
      bf16({HD, LOWRANK}, 14u, 0.05f, s), 64, 8, "affine", std::nullopt, s);
  eval(std::vector<array>{hyper, norm_w, qd[0], qd[1], qd[2], qu[0], qu[1], qu[2]});

  // The composed GatedResidual chain, one op per production dispatch.
  auto composed = [&]() -> std::vector<array> {
    auto normed = multiply(
        reshape(
            fast::rms_norm(reshape(hyper, {1, HC, D}, s), std::nullopt, EPS, s),
            {HD},
            s),
        norm_w,
        s);
    auto down = quantized_matmul(
        normed, qd[0], qd[1], qd[2], true, 64, 8, "affine", std::nullopt, s);
    auto parts = split(down, Shape{LOWRANK}, -1, s);
    auto u =
        divide(parts[0], array(static_cast<float>(HC), bfloat16), s);
    u = multiply(u, sigmoid(u, s), s);
    auto up =
        quantized_matmul(u, qu[0], qu[1], qu[2], true, 64, 8, "affine", std::nullopt, s);
    auto mixed = mean(
        multiply(
            sigmoid(reshape(up, {HC, D}, s), s),
            reshape(normed, {HC, D}, s),
            s),
        std::vector<int>{-2},
        false,
        s);
    auto inject = multiply(
        array(2.0f, bfloat16),
        sigmoid(
            divide(parts[1], array(static_cast<float>(HC), bfloat16), s),
            s),
        s);
    eval(std::vector<array>{mixed, inject});
    return {mixed, inject};
  };

  auto fused = [&]() -> std::pair<std::vector<array>, uint64_t> {
    const uint64_t before = compute_dispatches();
    auto out = fast::hc_residual_mix(
        hyper,
        norm_w,
        qd[0],
        qd[1],
        qd[2],
        qu[0],
        qu[1],
        qu[2],
        LOWRANK,
        HC,
        EPS,
        s);
    eval(out);
    return {out, compute_dispatches() - before};
  };

  std::vector<array> ref;
  {
    const uint64_t before = compute_dispatches();
    ref = composed();
    // Elementwise tail fusion can fold the composed chain down to the
    // fused route's count (G13G measures 2): assert it ran work and did
    // not end on a fused kernel, never that it costs more.
    CHECK_GE(compute_dispatches() - before, 2u);
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::HcMixUpCombineBF16));
  }

  auto [got, dispatches] = fused();
  // Read the last kernel before array_equal: the comparisons dispatch
  // their own ops.
  const auto last_fused =
      omarchy::trace::counters().last_dispatched_kernel.load();
  REQUIRE(got.size() == 2u);
  CHECK_EQ(got[0].shape(), ref[0].shape());
  CHECK_EQ(got[1].shape(), ref[1].shape());
  CHECK_EQ(got[0].dtype(), ref[0].dtype());
  CHECK_EQ(got[1].dtype(), ref[1].dtype());
  CHECK_MESSAGE(
      array_equal(got[0], ref[0], s).item<bool>(), "mixed drifted");
  CHECK_MESSAGE(
      array_equal(got[1], ref[1], s).item<bool>(), "inject drifted");
  CHECK_EQ(dispatches, 2u);
  CHECK_EQ(
      last_fused,
      static_cast<int64_t>(omarchy::ComputeKernel::HcMixUpCombineBF16));

  // A second row (prefill shape) rides the fused kernels per row.
  const uint64_t before2 = compute_dispatches();
  auto out2 = fast::hc_residual_mix(
      reshape(concatenate({hyper, hyper}, 0, s), {2, HD}, s),
      norm_w,
      qd[0],
      qd[1],
      qd[2],
      qu[0],
      qu[1],
      qu[2],
      LOWRANK,
      HC,
      EPS,
      s);
  eval(out2);
  const auto last_batched =
      omarchy::trace::counters().last_dispatched_kernel.load();
  CHECK_GE(compute_dispatches() - before2, 2u);
  CHECK_EQ(
      last_batched,
      static_cast<int64_t>(omarchy::ComputeKernel::HcMixUpCombineBF16));
  CHECK(array_equal(
            slice(out2[0], {0, 0}, {1, D}, s), reshape(ref[0], {1, D}, s), s)
            .item<bool>());
}

TEST_CASE("hc_residual_mix matches the composed chain byte for byte (Q4)") {
  if (!gpu::is_available()) {
    return;
  }
  Stream s = gpu_stream();
  array hyper = bf16({HD}, 21u, 1.0f, s);
  array norm_w = bf16({HD}, 22u, 0.25f, s, 1.0f);
  auto qd = quantize(
      bf16({LOWRANK + HC, HD}, 23u, 0.05f, s), 64, 4, "affine", std::nullopt, s);
  auto qu = quantize(
      bf16({HD, LOWRANK}, 24u, 0.05f, s), 64, 4, "affine", std::nullopt, s);
  eval(std::vector<array>{hyper, norm_w, qd[0], qd[1], qd[2], qu[0], qu[1], qu[2]});

  auto composed = [&]() -> std::vector<array> {
    auto normed = multiply(
        reshape(
            fast::rms_norm(reshape(hyper, {1, HC, D}, s), std::nullopt, EPS, s),
            {HD},
            s),
        norm_w,
        s);
    auto down = quantized_matmul(
        normed, qd[0], qd[1], qd[2], true, 64, 4, "affine", std::nullopt, s);
    auto parts = split(down, Shape{LOWRANK}, -1, s);
    auto u =
        divide(parts[0], array(static_cast<float>(HC), bfloat16), s);
    u = multiply(u, sigmoid(u, s), s);
    auto up =
        quantized_matmul(u, qu[0], qu[1], qu[2], true, 64, 4, "affine", std::nullopt, s);
    auto mixed = mean(
        multiply(
            sigmoid(reshape(up, {HC, D}, s), s),
            reshape(normed, {HC, D}, s),
            s),
        std::vector<int>{-2},
        false,
        s);
    auto inject = multiply(
        array(2.0f, bfloat16),
        sigmoid(
            divide(parts[1], array(static_cast<float>(HC), bfloat16), s),
            s),
        s);
    eval(std::vector<array>{mixed, inject});
    return {mixed, inject};
  };

  auto fused = [&]() -> std::pair<std::vector<array>, uint64_t> {
    const uint64_t before = compute_dispatches();
    auto out = fast::hc_residual_mix(
        hyper,
        norm_w,
        qd[0],
        qd[1],
        qd[2],
        qu[0],
        qu[1],
        qu[2],
        LOWRANK,
        HC,
        EPS,
        s);
    eval(out);
    return {out, compute_dispatches() - before};
  };

  std::vector<array> ref;
  {
    const uint64_t before = compute_dispatches();
    ref = composed();
    CHECK_GE(compute_dispatches() - before, 2u);
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::HcMixUpCombineQ4BF16));
  }

  auto [got, dispatches] = fused();
  const auto last_fused =
      omarchy::trace::counters().last_dispatched_kernel.load();
  REQUIRE(got.size() == 2u);
  CHECK_EQ(got[0].shape(), ref[0].shape());
  CHECK_EQ(got[1].shape(), ref[1].shape());
  CHECK_EQ(got[0].dtype(), ref[0].dtype());
  CHECK_EQ(got[1].dtype(), ref[1].dtype());
  CHECK_MESSAGE(
      array_equal(got[0], ref[0], s).item<bool>(), "mixed drifted");
  CHECK_MESSAGE(
      array_equal(got[1], ref[1], s).item<bool>(), "inject drifted");
  CHECK_EQ(dispatches, 2u);
  CHECK_EQ(
      last_fused,
      static_cast<int64_t>(omarchy::ComputeKernel::HcMixUpCombineQ4BF16));

  // A second row (prefill shape) rides the fused kernels per row.
  const uint64_t before2 = compute_dispatches();
  auto out2 = fast::hc_residual_mix(
      reshape(concatenate({hyper, hyper}, 0, s), {2, HD}, s),
      norm_w,
      qd[0],
      qd[1],
      qd[2],
      qu[0],
      qu[1],
      qu[2],
      LOWRANK,
      HC,
      EPS,
      s);
  eval(out2);
  const auto last_batched =
      omarchy::trace::counters().last_dispatched_kernel.load();
  CHECK_GE(compute_dispatches() - before2, 2u);
  CHECK_EQ(
      last_batched,
      static_cast<int64_t>(omarchy::ComputeKernel::HcMixUpCombineQ4BF16));
  CHECK(array_equal(
            slice(out2[0], {0, 0}, {1, D}, s), reshape(ref[0], {1, D}, s), s)
            .item<bool>());
}

TEST_CASE("hc_residual_mix matches the composed chain for mixed Q4 down and Q8 up") {
  if (!gpu::is_available()) {
    return;
  }
  Stream s = gpu_stream();
  array hyper = bf16({HD}, 31u, 1.0f, s);
  array norm_w = bf16({HD}, 32u, 0.25f, s, 1.0f);
  auto qd = quantize(
      bf16({LOWRANK + HC, HD}, 33u, 0.05f, s), 64, 4, "affine", std::nullopt, s);
  auto qu = quantize(
      bf16({HD, LOWRANK}, 34u, 0.05f, s), 64, 8, "affine", std::nullopt, s);
  eval(std::vector<array>{hyper, norm_w, qd[0], qd[1], qd[2], qu[0], qu[1], qu[2]});

  auto normed = multiply(
      reshape(
          fast::rms_norm(reshape(hyper, {1, HC, D}, s), std::nullopt, EPS, s),
          {HD},
          s),
      norm_w,
      s);
  auto down = quantized_matmul(
      normed, qd[0], qd[1], qd[2], true, 64, 4, "affine", std::nullopt, s);
  auto parts = split(down, Shape{LOWRANK}, -1, s);
  auto u = divide(parts[0], array(static_cast<float>(HC), bfloat16), s);
  u = multiply(u, sigmoid(u, s), s);
  auto up = quantized_matmul(
      u, qu[0], qu[1], qu[2], true, 64, 8, "affine", std::nullopt, s);
  auto mixed = mean(
      multiply(
          sigmoid(reshape(up, {HC, D}, s), s),
          reshape(normed, {HC, D}, s),
          s),
      std::vector<int>{-2},
      false,
      s);
  auto inject = multiply(
      array(2.0f, bfloat16),
      sigmoid(divide(parts[1], array(static_cast<float>(HC), bfloat16), s), s),
      s);
  eval(std::vector<array>{mixed, inject});

  auto got = fast::hc_residual_mix(
      hyper, norm_w, qd[0], qd[1], qd[2], qu[0], qu[1], qu[2],
      LOWRANK, HC, EPS, s);
  eval(got);
  CHECK_MESSAGE(array_equal(got[0], mixed, s).item<bool>(), "mixed drifted");
  CHECK_MESSAGE(array_equal(got[1], inject, s).item<bool>(), "inject drifted");
}

// fast::hc_inject (qwen4_exp _inject4): one dispatch must replace the
// composed Multiply -> Add pair, byte-exact — the kernel rounds the
// product to bf16 and reloads it before the add, the same double
// rounding the two BinarySimple stores apply.
TEST_CASE("hc_inject is byte-exact against the composed broadcast chain") {
  Stream s = gpu_stream();
  auto hyper = bf16({HD}, 7, 0.5f, s);
  auto x = bf16({D}, 11, 0.25f, s);
  auto inject = bf16({HC}, 13, 0.25f, s);

  auto composed = [&] {
    auto prod = multiply(
        expand_dims(x, -2, s), expand_dims(inject, -1, s), s);
    return add(reshape(hyper, {HC, D}, s), prod, s);
  };
  const uint64_t before_ref = compute_dispatches();
  auto ref = reshape(composed(), {HD}, s);
  eval(ref);
  // Elementwise fusion can fold Multiply -> Add to one dispatch (G13G
  // measures 1): the baseline check is that it ran, not that it costs
  // more than the fused route.
  CHECK_GE(compute_dispatches() - before_ref, 1u);
  CHECK_NE(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::HcInjectBF16));

  const uint64_t before = compute_dispatches();
  auto got = fast::hc_inject(hyper, x, inject, HC, s);
  eval(got);
  CHECK_EQ(compute_dispatches() - before, 1u);
  CHECK_EQ(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::HcInjectBF16));
  REQUIRE_EQ(got.shape(), ref.shape());
  REQUIRE_EQ(got.dtype(), ref.dtype());
  REQUIRE_MESSAGE(
      array_equal(got, ref, s).item<bool>(), "hyper_next drifted");

  // A held (non-donatable) input still writes a fresh buffer.
  CHECK_NE(
      got.data_shared_ptr().get(), hyper.data_shared_ptr().get());

  // Batched hyper {2, HD} with dense per-row x/inject: still one
  // dispatch. Zero-stride broadcast views lack row_contiguous, so the
  // rows come from concatenate. Inputs are materialized first so the
  // window counts only the inject kernel, not lazy copies.
  auto hyper_b = bf16({HD}, 17, 0.5f, s);
  auto x_b = bf16({D}, 19, 0.25f, s);
  auto inj_b = bf16({HC}, 23, 0.25f, s);
  auto hyper2 = concatenate(
      {expand_dims(hyper, 0, s), expand_dims(hyper_b, 0, s)}, 0, s);
  auto x2 = concatenate(
      {reshape(x, {1, D}, s), reshape(x_b, {1, D}, s)}, 0, s);
  auto inj2 = concatenate(
      {reshape(inject, {1, HC}, s), reshape(inj_b, {1, HC}, s)}, 0, s);
  eval(hyper2);
  eval(x2);
  eval(inj2);
  auto ref2 = reshape(
      add(reshape(hyper2, {2, HC, D}, s),
          multiply(
              expand_dims(x2, -2, s), expand_dims(inj2, -1, s), s),
          s),
      {2, HD},
      s);
  eval(ref2);
  const uint64_t before2 = compute_dispatches();
  auto got2 = fast::hc_inject(hyper2, x2, inj2, HC, s);
  eval(got2);
  CHECK_EQ(compute_dispatches() - before2, 1u);
  CHECK_EQ(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::HcInjectBF16));
  CHECK_MESSAGE(
      array_equal(got2, ref2, s).item<bool>(),
      "batched per-row inject drifted");

  // The model's decode geometry: hyper {B*hc, HD} with shared
  // x {1, D} and inject {1, HC} broadcast across the stream rows —
  // _inject's [1,4,8192] + [1,2048] + [1,4] call.
  auto hyper4 = concatenate(
      {expand_dims(hyper, 0, s), expand_dims(hyper, 0, s),
       expand_dims(hyper, 0, s), expand_dims(hyper, 0, s)},
      0,
      s);
  auto ref4 = reshape(
      add(reshape(hyper4, {4, HC, D}, s),
          multiply(
              expand_dims(x, -2, s), expand_dims(inject, -1, s), s),
          s),
      {4, HD},
      s);
  eval(ref4);
  eval(hyper4);
  auto x4 = reshape(x, {1, D}, s);
  auto inj4 = reshape(inject, {1, HC}, s);
  eval(x4);
  eval(inj4);
  const uint64_t before3 = compute_dispatches();
  auto got3 = fast::hc_inject(hyper4, x4, inj4, HC, s);
  eval(got3);
  CHECK_EQ(compute_dispatches() - before3, 1u);
  CHECK_EQ(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::HcInjectBF16));
  CHECK_MESSAGE(
      array_equal(got3, ref4, s).item<bool>(),
      "batched shared-row inject drifted");

  // An empty hyper has no rows to fuse: it stays composed rather than
  // dispatching a kernel that would bind a null output buffer.
  auto hyper0 = bf16({0, HD}, 29, 0.5f, s);
  eval(hyper0);
  const uint64_t before0 = compute_dispatches();
  auto got0 = fast::hc_inject(hyper0, x, inject, HC, s);
  eval(got0);
  CHECK_EQ(compute_dispatches() - before0, 1u);
  CHECK_NE(
      omarchy::trace::counters().last_dispatched_kernel.load(),
      static_cast<int64_t>(omarchy::ComputeKernel::HcInjectBF16));
  CHECK_EQ(got0.size(), 0u);
}

TEST_CASE("hc_combine is byte-exact against sigmoid, multiply and mean") {
  Stream s = gpu_stream();
  // Rows past the 8 that hc_residual_mix takes.
  for (int rows : {9, 128, 512}) {
    CAPTURE(rows);
    // The wide pattern reaches both saturated ends of the sigmoid.
    for (float scale : {0.5f, 40.0f}) {
      CAPTURE(scale);
      auto up = bf16({1, rows, HD}, 7u + rows, scale, s);
      auto normed = bf16({1, rows, HD}, 11u + rows, 3.0f, s);
      eval(up, normed);
      auto ref = mean(
          multiply(
              reshape(sigmoid(up, s), {1, rows, HC, D}, s),
              reshape(normed, {1, rows, HC, D}, s),
              s),
          -2,
          false,
          s);
      eval(ref);
      const uint64_t before = compute_dispatches();
      auto got = fast::hc_combine(up, normed, HC, s);
      eval(got);
      CHECK_EQ(compute_dispatches() - before, 1u);
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(omarchy::ComputeKernel::HcCombineBF16));
      REQUIRE_EQ(got.shape(), ref.shape());
      CHECK(array_equal(view(got, uint16, s), view(ref, uint16, s), s)
                .item<bool>());
    }
  }
}

TEST_CASE("hc_combine reads lazily transposed rows in the right order") {
  Stream s = gpu_stream();
  auto up = transpose(bf16({HD, 16}, 3, 2.0f, s), {1, 0}, s);
  auto normed = transpose(bf16({HD, 16}, 5, 2.0f, s), {1, 0}, s);
  auto got = fast::hc_combine(up, normed, HC, s);
  auto ref = mean(
      multiply(
          reshape(sigmoid(up, s), {16, HC, D}, s),
          reshape(normed, {16, HC, D}, s),
          s),
      -2,
      false,
      s);
  CHECK(array_equal(view(got, uint16, s), view(ref, uint16, s), s).item<bool>());
}

TEST_CASE("hc_combine keeps the composed signs, infinities and NaNs") {
  Stream s = gpu_stream();
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  // Four streams of two columns a row, so every case meets every other one.
  std::vector<float> u{-0.0f, -200.0f, 200.0f, inf, -inf, nan, 1e-30f, 0.0f};
  std::vector<float> n{-0.0f, 5.0f, -5.0f, inf, 3e38f, 1.0f, -1e-38f, -0.0f};
  std::vector<float> uv, nv;
  for (float a : u) {
    for (float b : n) {
      for (int c = 0; c < 8; ++c) {
        uv.push_back(c % 2 ? u[c] : a);
        nv.push_back(c % 2 ? n[c] : b);
      }
    }
  }
  auto up = astype(array(uv.data(), {64, 8}, float32), bfloat16, s);
  auto normed = astype(array(nv.data(), {64, 8}, float32), bfloat16, s);
  auto got = fast::hc_combine(up, normed, 4, s);
  auto ref = mean(
      multiply(
          reshape(sigmoid(up, s), {64, 4, 2}, s),
          reshape(normed, {64, 4, 2}, s),
          s),
      -2,
      false,
      s);
  // A NaN's payload is not part of the contract; where it lies is.
  auto is_nan = isnan(ref, s);
  CHECK(array_equal(isnan(got, s), is_nan, s).item<bool>());
  auto zero = zeros_like(ref, s);
  CHECK(array_equal(
            view(where(is_nan, zero, got, s), uint16, s),
            view(where(is_nan, zero, ref, s), uint16, s),
            s)
            .item<bool>());
}

TEST_CASE("hc_combine composes other dtypes and rejects bad shapes") {
  Stream s = gpu_stream();
  auto up = pattern({3, 8}, 3, 1.0f, 0.0f);
  auto normed = pattern({3, 8}, 5, 1.0f, 0.0f);
  auto got = fast::hc_combine(up, normed, 4, s);
  CHECK_EQ(got.dtype(), float32);
  CHECK_EQ(got.shape(), Shape{3, 2});
  CHECK_THROWS_AS(fast::hc_combine(up, normed, 0, s), std::invalid_argument);
  CHECK_THROWS_AS(fast::hc_combine(up, normed, 3, s), std::invalid_argument);
  CHECK_THROWS_AS(
      fast::hc_combine(up, pattern({3, 4}, 5, 1.0f, 0.0f), 4, s),
      std::invalid_argument);
}

TEST_CASE("hc_inject rejects invalid stream counts and scalar hyper") {
  Stream s = gpu_stream();
  auto hyper = bf16({HD}, 7, 0.5f, s);
  auto x = bf16({D}, 11, 0.25f, s);
  auto inject = bf16({HC}, 13, 0.25f, s);
  CHECK_THROWS_AS(
      fast::hc_inject(hyper, x, inject, 0, s), std::invalid_argument);
  CHECK_THROWS_AS(
      fast::hc_inject(hyper, x, inject, -3, s), std::invalid_argument);
  auto scalar = bf16({}, 7, 0.5f, s);
  CHECK_THROWS_AS(
      fast::hc_inject(scalar, x, inject, HC, s), std::invalid_argument);

  // Same element total as x but wrong layout ([2, D/2] not [1, D] or
  // [rows, D]): must compose, never silently fuse. The composed chain
  // throws on the broadcast mismatch when fast::hc_inject builds it.
  auto xbad = reshape(x, {2, D / 2}, s);
  eval(xbad);
  CHECK_THROWS(fast::hc_inject(hyper, xbad, inject, HC, s));
}
