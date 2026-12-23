// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
// Qwen4 QSA indexer select (fast::indexer_scores + fast::indexer_expand):
// per-block relevance scores and the top-k pick expansion, each one
// dispatch, replacing the ~13-op composed tail. The reference reproduces
// the model's composed chain exactly, so the test fails if either kernel
// drifts from it. Neither kernel needs subgroup features, so the fused
// path engages on software Vulkan too; INDEXER_SELECT_REQUIRE_ENGAGED=1
// still pins engagement for the hardware tickets.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/env.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/version.h"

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
        shift +
        scale * (static_cast<float>(
                     static_cast<double>(x % 20000u) / 10000.0) -
                 1.0f));
  }
  return array(v.data(), shape, float32);
}

uint64_t compute_dispatches() {
  // When linked to a wheel, the inline counter in this executable is not
  // libmlx's counter.
  MlxOmarchyTraceSnapshot snapshot{};
  REQUIRE(mlx_omarchy_trace_snapshot_abi_size() == sizeof(snapshot));
  mlx_omarchy_trace_snapshot(&snapshot);
  return snapshot.vk_compute_dispatches;
}

// The composed scoring path: relu(q . block_keys^T) summed over heads,
// scaled, with block columns at or past n_complete masked to -inf.
array composed_scores(
    const array& q,
    const array& bk,
    int offset,
    int r,
    float scale,
    Stream s) {
  const int B = q.shape(0);
  const int S = q.shape(2);
  const int nb = bk.shape(1);
  auto sc = matmul(
      q, astype(swapaxes(expand_dims(bk, 1, s), -1, -2, s), float32, s), s);
  sc = sum(maximum(sc, array(0.0f), s), {1}, false, s);
  sc = multiply(sc, array(scale), s);
  auto cols = reshape(arange(0, nb, 1, int32, s), {1, 1, nb}, s);
  auto n_complete = broadcast_to(
      floor_divide(
          arange(offset + 1, offset + 1 + S, 1, int32, s), array(r, int32), s),
      {B, S},
      s);
  return where(
      less(cols, reshape(n_complete, {B, S, 1}, s), s),
      sc,
      array(-std::numeric_limits<float>::infinity()),
      s);
}

// The composed expansion tail: picked-score gather, own-block column
// concat, token arithmetic, validity mask and the kv_len clamp.
std::pair<array, array> composed_expand(
    const array& scores,
    const array& top,
    int offset,
    int kv_len,
    int r,
    Stream s) {
  const int B = scores.shape(0);
  const int S = scores.shape(1);
  const int k = top.shape(2);
  auto n_complete = broadcast_to(
      floor_divide(
          arange(offset + 1, offset + 1 + S, 1, int32, s), array(r, int32), s),
      {B, S},
      s);
  auto picked = greater(
      take_along_axis(scores, top, 2, s),
      array(-std::numeric_limits<float>::infinity()),
      s);
  auto ids = concatenate(
      {astype(top, int32, s), expand_dims(n_complete, -1, s)}, -1, s);
  auto tok = reshape(
      add(
          expand_dims(ids, -1, s) * r,
          reshape(arange(0, r, 1, int32, s), {1, 1, 1, r}, s),
          s),
      {B, S, (k + 1) * r},
      s);
  auto ones = broadcast_to(array(true), {B, S, 1}, s);
  auto valid = logical_and(
      repeat(concatenate({picked, ones}, -1, s), r, -1, s),
      less_equal(
          tok,
          reshape(arange(kv_len - S, kv_len, 1, int32, s), {1, S, 1}, s),
          s),
      s);
  return {minimum(tok, array(kv_len - 1, int32), s), valid};
}

float max_diff(const array& a, const array& b) {
  // Clamp -inf (masked columns) so both-masked positions do not yield NaN.
  const array floor(-3.0e38f);
  auto x = maximum(astype(a, float32), floor);
  auto y = maximum(astype(b, float32), floor);
  auto d = max(abs(x - y));
  eval(d);
  return d.item<float>();
}

bool arrays_equal(const array& a, const array& b) {
  auto eq = all(equal(a, b));
  eval(eq);
  return eq.item<bool>();
}

} // namespace

TEST_CASE("indexer scores match the composed relu-sum masked matmul") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 4, D = 128, kv_len = 640;
  const int r = 4, nb = kv_len / r;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  for (uint32_t seed : {3u, 29u}) {
    for (int offset : {0, 160, 636}) {
      for (bool use_bf16 : {false, true}) {
        auto q = pattern({1, H, 1, D}, seed, 0.5f, 0.0f);
        // block_keys as the strided ::r view of the cache, like the model.
        auto cache = pattern({1, kv_len, D}, seed + 1, 0.4f, 0.0f);
        auto bk =
            slice(cache, {0, r - 1, 0}, {1, nb * r, D}, {1, r, 1}, s);
        if (use_bf16) {
          // Model caches are bf16: exercises the IndexerScoreBF16 kernel.
          // Requires storage_buffer_16bit_access; lavapipe and Honeykrisp
          // both expose it, so skip only when the device truly lacks it.
          bk = astype(bk, bfloat16, s);
        }
        auto want = composed_scores(q, bk, offset, r, scale, s);
        auto got = fast::indexer_scores(q, bk, offset, r, scale, s);
        eval(want, got);
        const float err = max_diff(got, want);
        // bf16 key quantisation widens the dot-product error slightly.
        CHECK_MESSAGE(
            err <= (use_bf16 ? 2e-2f : 1e-3f),
            "scores diff seed=", seed, " offset=", offset,
            " bf16=", use_bf16, " max_diff=", err);
      }
    }
  }
}

TEST_CASE("indexer scores write every element past the group-count clamp") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  // 2048 x 8192 = 65536 groups of 256, one more than the host dispatches.
  const int S = 2048, nb = 8192, r = 4, D = 8;
  const int offset = nb * r - S;
  auto q = pattern({1, 4, S, D}, 7u, 0.5f, 0.0f);
  auto bk = pattern({1, nb, D}, 11u, 0.4f, 0.0f);
  auto want = composed_scores(q, bk, offset, r, 1.0f, s);
  auto got = fast::indexer_scores(q, bk, offset, r, 1.0f, s);
  eval(want, got);
  CHECK(max_diff(got, want) <= 1e-3f);
}

TEST_CASE("row-layout indexer scores are bit-identical to the per-thread kernel") {
  if (!have_gpu()) return;
  using omarchy::ComputeKernel;
  auto s = gpu_stream();
  auto run = [&](const char* row, const array& q, const array& bk, int offset) {
    setenv("MLX_OMARCHY_INDEXER_SCORE_ROW", row, 1);
    omarchy::env_note_eval();
    auto out = fast::indexer_scores(q, bk, offset, 4, 0.0883883461f, s);
    eval(out);
    synchronize(s);
    const auto kernel = static_cast<ComputeKernel>(
        omarchy::trace::counters().last_dispatched_kernel.load());
    unsetenv("MLX_OMARCHY_INDEXER_SCORE_ROW");
    omarchy::env_note_eval();
    return std::pair{out, kernel};
  };
  struct Case {
    int B, H, S, D, nb, first; // first: leading keys elements to skip
    bool row_layout;
  };
  for (const Case c : {
           Case{1, 4, 1, 128, 160, 0, true},
           Case{1, 4, 7, 128, 300, 0, true}, // blocks span two workgroups
           Case{2, 8, 3, 64, 257, 0, true},
           Case{1, 4, 2, 128, 160, 2, true},
           Case{1, 6, 2, 128, 160, 0, false}, // heads not in fours
           Case{1, 4, 2, 60, 160, 0, false}, // width not in eights
       }) {
    for (bool bf16 : {false, true}) {
      for (int offset : {0, 2, 4 * c.nb / 2, 4 * c.nb}) {
        auto q = pattern({c.B, c.H, c.S, c.D}, 11, 0.5f, 0.0f);
        // Every fourth row of a wider cache, like the model's block keys.
        auto cache = pattern({c.B, c.nb * 4, c.D + c.first}, 12, 0.4f, 0.0f);
        if (bf16) {
          cache = astype(cache, bfloat16, s);
        }
        eval(q, cache);
        auto bk = slice(
            cache,
            {0, 3, c.first},
            {c.B, c.nb * 4, c.D + c.first},
            {1, 4, 1},
            s);
        auto [base, base_kernel] = run("0", q, bk, offset);
        auto [row, row_kernel] = run("1", q, bk, offset);
        CAPTURE(c.H);
        CAPTURE(c.D);
        CAPTURE(c.nb);
        CAPTURE(c.first);
        CAPTURE(bf16);
        CAPTURE(offset);
        const auto plain = bf16 ? ComputeKernel::IndexerScoreBF16
                                : ComputeKernel::IndexerScoreF32;
        const auto by_row = bf16 ? ComputeKernel::IndexerScoreRowBF16
                                 : ComputeKernel::IndexerScoreRowF32;
        CHECK_EQ(base_kernel, plain);
        CHECK_EQ(row_kernel, c.row_layout ? by_row : plain);
        CHECK(arrays_equal(view(row, uint32, s), view(base, uint32, s)));
      }
    }
  }
}

TEST_CASE("indexer expand matches the composed token/mask tail") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int kv_len = 640, r = 4, k = 6;
  const int nb = kv_len / r;
  // offset 8 -> n_complete 2 < k 6: masked picks land in top.
  for (int offset : {120, 636, 8}) {
    // Scores with a -inf tail: fewer than k pickable columns exercise the
    // masked-pick branch.
    std::vector<float> sc(1 * 1 * nb, 0.01f);
    for (int i = 0; i < nb; ++i) {
      sc[i] = static_cast<float>((i * 7) % 13) * 0.05f - 0.3f;
    }
    const int n_complete = (offset + 1) / r;
    for (int i = n_complete; i < nb; ++i) {
      sc[i] = -std::numeric_limits<float>::infinity();
    }
    auto scores = array(sc.data(), {1, 1, nb}, float32);
    auto top = astype(
        slice(
            argpartition(negative(scores, s), k - 1, -1, s),
            {0, 0, 0},
            {1, 1, k}),
        int32,
        s);
    auto [want_tok, want_valid] =
        composed_expand(scores, top, offset, kv_len, r, s);
    auto got = fast::indexer_expand(scores, top, offset, kv_len, r, s);
    eval({want_tok, want_valid, got[0], got[1]});
    CHECK_MESSAGE(
        arrays_equal(got[0], want_tok), "tok mismatch offset=", offset);
    CHECK_MESSAGE(
        arrays_equal(got[1], want_valid), "valid mismatch offset=", offset);
  }
}

TEST_CASE("indexer select is 2 dispatches where the composed tail is many") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 4, D = 128, kv_len = 640, r = 4, k = 32;
  const int nb = kv_len / r;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto q = pattern({1, H, 1, D}, 5, 0.5f, 0.0f);
  auto bk = pattern({1, nb, D}, 6, 0.4f, 0.0f);
  const int offset = 636;
  // Warm up pipelines and caches.
  {
    auto sc = fast::indexer_scores(q, bk, offset, r, scale, s);
    auto top = astype(
        slice(argpartition(negative(sc, s), k - 1, -1, s), {0, 0, 0}, {1, 1, k}),
        int32,
        s);
    eval(fast::indexer_expand(sc, top, offset, kv_len, r, s));
    auto cw = composed_scores(q, bk, offset, r, scale, s);
    eval(cw);
    auto ctop = astype(
        slice(
            argpartition(negative(cw, s), k - 1, -1, s),
            {0, 0, 0},
            {1, 1, k}),
        int32,
        s);
    { auto ce = composed_expand(cw, ctop, offset, kv_len, r, s); eval({ce.first, ce.second}); }
  }
  const uint64_t before = compute_dispatches();
  auto sc = fast::indexer_scores(q, bk, offset, r, scale, s);
  auto top = astype(
      slice(argpartition(negative(sc, s), k - 1, -1, s), {0, 0, 0}, {1, 1, k}),
      int32,
      s);
  eval(fast::indexer_expand(sc, top, offset, kv_len, r, s));
  const uint64_t fused = compute_dispatches() - before;
  const uint64_t before2 = compute_dispatches();
  auto cw = composed_scores(q, bk, offset, r, scale, s);
  auto ctop = astype(
      slice(argpartition(negative(cw, s), k - 1, -1, s), {0, 0, 0}, {1, 1, k}),
      int32,
      s);
  { auto ce = composed_expand(cw, ctop, offset, kv_len, r, s); eval({ce.first, ce.second}); }
  const uint64_t composed_n = compute_dispatches() - before2;
  std::cout << "[provenance] indexer_select mlx=" << mlx::core::version()
            << " device=\"" << omarchy::device(0).capabilities().device_name
            << "\" composed " << composed_n << " dispatches, fused " << fused
            << "\n";
  CHECK_MESSAGE(composed_n >= 6, "composed dispatches=", composed_n);
  if (fused == composed_n &&
      std::getenv("INDEXER_SELECT_REQUIRE_ENGAGED") == nullptr) {
    std::cout << "Skipping the engagement check: this device took the "
                 "composed path\n";
    return;
  }
  // score kernel + argpartition + slice/cast + expand kernel land well
  // under the composed count.
  CHECK_MESSAGE(fused < composed_n, "fused dispatches=", fused);
}

TEST_CASE("unsupported inputs still return the composed result") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int kv_len = 256, r = 4, k = 4;
  const int nb = kv_len / r;
  // bf16 scores fall outside the fused gate -> composed fallback, same math.
  auto scores = astype(pattern({1, 1, nb}, 9, 0.6f, -0.2f), bfloat16, s);
  auto top = astype(
      slice(
          argpartition(negative(scores, s), k - 1, -1, s),
          {0, 0, 0},
          {1, 1, k}),
      int32,
      s);
  const int offset = 200;
  auto got = fast::indexer_expand(scores, top, offset, kv_len, r, s);
  auto [want_tok, want_valid] =
      composed_expand(astype(scores, float32, s), top, offset, kv_len, r, s);
  eval({got[0], got[1], want_tok, want_valid});
  CHECK(arrays_equal(got[0], want_tok));
  CHECK(arrays_equal(got[1], want_valid));
}

// INDEXER_SCORE_BENCH=1 runs it. On a discrete card set
// MLX_OMARCHY_VRAM_ACTIVATIONS=1 too, or the keys stay in host memory and the
// numbers measure the link.
TEST_CASE("row-layout indexer score ABBA timing") {
  if (std::getenv("INDEXER_SCORE_BENCH") == nullptr || !have_gpu()) return;
  auto s = gpu_stream();
  const int H = 4, D = 128, r = 4, calls = 32, rounds = 12;
  std::cout << "[provenance] indexer_score_row mlx=" << mlx::core::version()
            << " device=\"" << omarchy::device(0).capabilities().device_name
            << "\"\n";
  struct Shape2 {
    int S, kv_len;
  };
  for (const Shape2 c : {Shape2{1, 8192}, Shape2{1, 32768}, Shape2{1, 262144},
                         Shape2{64, 8192}, Shape2{64, 32768}}) {
    const int nb = c.kv_len / r;
    // Computed on the GPU, so they live where the model's arrays do.
    auto q = multiply(pattern({1, H, c.S, D}, 5, 0.5f, 0.0f), array(1.0f), s);
    auto cache = astype(pattern({1, c.kv_len, D}, 6, 0.4f, 0.0f), bfloat16, s);
    eval(q, cache);
    auto bk = slice(cache, {0, r - 1, 0}, {1, c.kv_len, D}, {1, r, 1}, s);
    std::vector<array> last;
    auto run_us = [&](const char* row) {
      setenv("MLX_OMARCHY_INDEXER_SCORE_ROW", row, 1);
      omarchy::env_note_eval();
      // Every block is visible at these offsets, so each call does full work.
      std::vector<array> outs;
      for (int i = 0; i < calls; ++i) {
        outs.push_back(
            fast::indexer_scores(q, bk, c.kv_len + i, r, 0.0883883461f, s));
      }
      synchronize(s);
      const auto t0 = std::chrono::steady_clock::now();
      eval(outs);
      synchronize(s);
      const auto t1 = std::chrono::steady_clock::now();
      const auto want = row[0] == '1'
          ? omarchy::ComputeKernel::IndexerScoreRowBF16
          : omarchy::ComputeKernel::IndexerScoreBF16;
      REQUIRE_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(want));
      last = outs;
      return std::chrono::duration<double, std::micro>(t1 - t0).count() / calls;
    };
    run_us("0");
    const auto base_out = last;
    run_us("1");
    CHECK(arrays_equal(
        view(last.back(), uint32, s), view(base_out.back(), uint32, s)));
    std::vector<double> base, row;
    for (int i = 0; i < rounds; ++i) {
      base.push_back(run_us("0"));
      row.push_back(run_us("1"));
      row.push_back(run_us("1"));
      base.push_back(run_us("0"));
    }
    unsetenv("MLX_OMARCHY_INDEXER_SCORE_ROW");
    omarchy::env_note_eval();
    std::sort(base.begin(), base.end());
    std::sort(row.begin(), row.end());
    const size_t n = base.size();
    std::cout << "[indexer_score_row] S=" << c.S << " kv_len=" << c.kv_len
              << " base_us median=" << base[n / 2] << " p10=" << base[n / 10]
              << " p90=" << base[n * 9 / 10] << " | row_us median="
              << row[n / 2] << " p10=" << row[n / 10]
              << " p90=" << row[n * 9 / 10]
              << " | speedup=" << base[n / 2] / row[n / 2] << "x\n";
  }
}

TEST_CASE("indexer select A/B timing") {
  if (!have_gpu()) return;
  auto s = gpu_stream();
  const int H = 4, D = 128, kv_len = 8192, r = 4, k = 512;
  const int nb = kv_len / r;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto q = pattern({1, H, 1, D}, 5, 0.5f, 0.0f);
  auto bk = pattern({1, nb, D}, 6, 0.4f, 0.0f);
  const int offset = kv_len - 4;
  const int iters = 30;
  auto timed = [&](std::function<void()> fn) {
    fn(); // warm
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      fn();
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  };
  auto fused_step = [&] {
    auto sc = fast::indexer_scores(q, bk, offset, r, scale, s);
    auto top = astype(
        slice(
            argpartition(negative(sc, s), k - 1, -1, s),
            {0, 0, 0},
            {1, 1, k}),
        int32,
        s);
    eval(fast::indexer_expand(sc, top, offset, kv_len, r, s));
  };
  auto composed_step = [&] {
    auto sc = composed_scores(q, bk, offset, r, scale, s);
    auto top = astype(
        slice(
            argpartition(negative(sc, s), k - 1, -1, s),
            {0, 0, 0},
            {1, 1, k}),
        int32,
        s);
    { auto ce = composed_expand(sc, top, offset, kv_len, r, s); eval({ce.first, ce.second}); }
  };
  const double fused_us = timed(fused_step);
  const double composed_us = timed(composed_step);
  std::cout << "[indexer_select] timing: fused " << fused_us
            << " us, composed " << composed_us << " us over " << iters
            << " iters\n";
}
