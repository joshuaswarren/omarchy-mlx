// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
// Indexed decode attention (fast::indexed_attention): one dispatch walks the
// picked K/V row list inside the decode shader instead of gathering rows
// first. The reference is the composed gather + masked
// scaled_dot_product_attention over the same list — including -1 padding —
// so the test fails if the fused kernel drifts from the composition.
// Geometry is the Qwen4 QSA decode layer: 16 query heads over 2 key-value
// heads, head dim 256, up to 2048 selected rows.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/version.h"
#include "mlx/transforms.h"

using namespace mlx::core;
using mlx::core::omarchy::trace::MlxOmarchyTraceSnapshot;

namespace {

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

bool have_gpu() {
  if (!gpu::is_available()) {
    std::cout << "Skipping: no qualifying Vulkan device\n";
    return false;
  }
  return true;
}

array pattern(Shape shape, uint32_t seed, float scale, float shift) {
  size_t n = 1;
  for (auto d : shape)
    n *= static_cast<size_t>(d);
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
  // When linked to a wheel, the inline counter in this executable is not libmlx's counter.
  MlxOmarchyTraceSnapshot snapshot{};
  REQUIRE(mlx_omarchy_trace_snapshot_abi_size() == sizeof(snapshot));
  mlx_omarchy_trace_snapshot(&snapshot);
  return snapshot.vk_compute_dispatches;
}

// The composed path, exactly what the model runs without the fused op:
// gather the picked rows out of the flat [B*Hkv*T, D] buffers and run a
// masked attention over the selected length. A -1 index selects row 0 and is
// masked out.
array composed(
    const array& q,
    const array& k,
    const array& v,
    const array& idx,
    float scale,
    Stream s) {
  const int B = q.shape(0);
  const int Hkv = k.shape(1);
  const int T = k.shape(2);
  const int S = idx.shape(1);
  const int D = k.shape(3);
  auto clipped =
      maximum(minimum(idx, array(T - 1, idx.dtype()), s), array(0, idx.dtype()), s);
  auto first = reshape(arange(0, B * Hkv, 1, int32, s) * T, {B, Hkv, 1}, s);
  auto rows = first + reshape(clipped, {B, 1, S}, s);
  Shape flat{B * Hkv * T, D};
  auto kg = take(reshape(k, flat, s), rows, 0, s);
  auto vg = take(reshape(v, flat, s), rows, 0, s);
  auto mask = astype(
      reshape(
          where(
              greater_equal(idx, array(0, idx.dtype()), s),
              array(0.0f),
              array(-std::numeric_limits<float>::infinity()),
              s),
          {B, 1, 1, S},
          s),
      q.dtype(),
      s);
  return fast::scaled_dot_product_attention(
      q, kg, vg, scale, -1, "", mask, std::nullopt, false, s);
}

array index_list(const std::vector<int>& rows, Stream s) {
  std::vector<int> r = rows;
  while (r.size() < rows.size() + 8) {
    r.push_back(-1); // padded tail: the kernel and the compose both skip -1
  }
  return array(r.data(), {1, static_cast<int>(r.size())}, int32);
}

float max_diff(const array& a, const array& b) {
  auto d = max(abs(astype(a, float32) - astype(b, float32)));
  eval(d);
  return d.item<float>();
}

} // namespace

TEST_CASE("the indexed decode attention matches the gathered masked SDPA") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 16, Hkv = 2, T = 3072, D = 256;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  for (uint32_t seed : {7u, 13u, 91u}) {
    auto q = bf16({1, H, 1, D}, seed, 0.4f, s);
    auto k = bf16({1, Hkv, T, D}, seed + 1, 0.3f, s);
    auto v = bf16({1, Hkv, T, D}, seed + 2, 0.3f, s);
    std::vector<int> rows;
    for (int i = 0; i < 512; ++i) {
      rows.push_back((i * 37 + seed) % T);
    }
    auto idx = index_list(rows, s);
    auto want = composed(q, k, v, idx, scale, s);
    auto got = fast::indexed_attention(q, k, v, idx, scale, s);
    eval(want, got);
    const float err = max_diff(got, want);
    CHECK_MESSAGE(err <= 2e-2f, "indexed diff seed=", seed, " max_diff=", err);
  }
}

TEST_CASE("the indexed decode attention is one dispatch where the compose is many") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 16, Hkv = 2, T = 3072, D = 256;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto q = bf16({1, H, 1, D}, 5, 0.4f, s);
  auto k = bf16({1, Hkv, T, D}, 6, 0.3f, s);
  auto v = bf16({1, Hkv, T, D}, 7, 0.3f, s);
  std::vector<int> rows(1024);
  for (int i = 0; i < 1024; ++i) {
    rows[i] = (i * 5) % T;
  }
  auto idx = index_list(rows, s);
  // Warm up: compile pipelines, settle caches.
  eval(fast::indexed_attention(q, k, v, idx, scale, s));
  eval(composed(q, k, v, idx, scale, s));
  const uint64_t before = compute_dispatches();
  auto got = fast::indexed_attention(q, k, v, idx, scale, s);
  eval(got);
  const uint64_t fused = compute_dispatches() - before;
  const uint64_t before2 = compute_dispatches();
  auto want = composed(q, k, v, idx, scale, s);
  eval(want);
  const uint64_t composed_n = compute_dispatches() - before2;
  std::cout << "[indexed_attention] libmlx " << mlx::core::version()
            << ": composed " << composed_n << " dispatches, fused " << fused
            << "\n";
  CHECK_MESSAGE(composed_n >= 3, "composed dispatches=", composed_n);
  // The fused kernel needs 1024-invocation workgroups and sg32 features;
  // devices without them (e.g. lavapipe) take the composed fallback.
  // INDEXED_ATTENTION_REQUIRE_ENGAGED=1 (the hardware tickets) turns that
  // fallback into a failure.
  if (fused == composed_n &&
      std::getenv("INDEXED_ATTENTION_REQUIRE_ENGAGED") == nullptr) {
    std::cout << "Skipping the engagement check: this device does not "
                 "admit the sg32 1024-thread indexed kernel\n";
    return;
  }
  CHECK_MESSAGE(fused == 1, "fused dispatches=", fused);
}

TEST_CASE("unsupported inputs still return the composed result") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 4, Hkv = 2, T = 256, D = 128; // HD=128: outside the kernel gate
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto q = bf16({1, H, 1, D}, 3, 0.4f, s);
  auto k = bf16({1, Hkv, T, D}, 4, 0.3f, s);
  auto v = bf16({1, Hkv, T, D}, 5, 0.3f, s);
  std::vector<int> rows;
  for (int i = 0; i < 64; ++i) {
    rows.push_back((i * 11) % T);
  }
  auto idx = index_list(rows, s);
  auto want = composed(q, k, v, idx, scale, s);
  auto got = fast::indexed_attention(q, k, v, idx, scale, s);
  eval(want, got);
  const float err = max_diff(got, want);
  CHECK_MESSAGE(err <= 2e-2f, "fallback diff max_diff=", err);
}

TEST_CASE("indexed attention A/B timing") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 16, Hkv = 2, T = 3072, D = 256;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto q = bf16({1, H, 1, D}, 5, 0.4f, s);
  auto k = bf16({1, Hkv, T, D}, 6, 0.3f, s);
  auto v = bf16({1, Hkv, T, D}, 7, 0.3f, s);
  std::vector<int> rows(2048);
  for (int i = 0; i < 2048; ++i) {
    rows[i] = (i * 5) % T;
  }
  auto idx = index_list(rows, s);
  const int iters = 50;
  auto timed = [&](std::function<array()> fn) {
    eval(fn());  // warm
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      eval(fn());
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  };
  const double fused_us =
      timed([&] { return fast::indexed_attention(q, k, v, idx, scale, s); });
  const double composed_us =
      timed([&] { return composed(q, k, v, idx, scale, s); });
  std::cout << "[indexed_attention] timing: fused " << fused_us
            << " us, composed " << composed_us << " us over " << iters
            << " iters\n";
}
