// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// SdpaPrefillFlashBF16Hd128, 2026-10-05. The flash-style bf16 prefill
// route (online softmax, no materialized scores) must agree with the
// f32-score composition it replaces on every tile-boundary shape, fall
// through when anything outside its contract is asked (masks, causal,
// f16, non-contiguous), keep its per-q-tile dispatch split, and be
// run-to-run identical. The gate is per-op error vs an fp64 reference
// no worse than the composed path's (docs/numerics-gate.md); online
// softmax reassociates the sum, so agreement is at bf16 storage
// granularity, not bit identity. Shapes cover the tile tails
// (16/17/31/32/33/48/53/64, ragged q<k) where the famqwen flash probe
// lived.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/coopmat_select.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/sdpa_prefill_select.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

constexpr int kHd = 128;

bool compute_available() {
  if (!gpu::is_available()) {
    printf("Skipping: no qualifying Vulkan device\n");
    return false;
  }
  return true;
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

// Deterministic pseudo-random values in [-1, 1).
std::vector<float> pattern(size_t count, uint32_t seed) {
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

array make_bf16(Shape shape, uint32_t seed, Stream stream) {
  auto values = pattern(static_cast<size_t>(shape[0]) * shape[1] * shape[2] *
                            shape[3],
                        seed);
  array a = astype(
      array(values.begin(), shape, float32), bfloat16, stream);
  a.eval();
  omarchy::get_command_encoder(stream).synchronize();
  return a;
}

std::vector<float> flat(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

void set_flash_enabled(bool enabled) {
  if (enabled) {
    unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  } else {
    setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "0", 1);
  }
}

array sdpa(array q, array k, array v, Stream stream) {
  return fast::scaled_dot_product_attention(
      std::move(q),
      std::move(k),
      std::move(v),
      1.0f / std::sqrt(static_cast<float>(kHd)), -1,
      "",
      std::nullopt,
      {},
      false,
      stream);
}

struct Fp64Ref {
  std::vector<double> out;
  double rel_l2 = 0.0;
};

// Exact fp64 attention reference over the bf16-widened operands.
Fp64Ref fp64_reference(
    const array& q,
    const array& k,
    const array& v,
    Stream stream,
    bool causal = false) {
  auto qw = flat(q, stream);
  auto kw = flat(k, stream);
  auto vw = flat(v, stream);
  int b = q.shape(0), h = q.shape(1), lq = q.shape(2), lk = k.shape(2);
  float scale = 1.0f / std::sqrt(static_cast<float>(kHd));
  Fp64Ref ref;
  ref.out.resize(static_cast<size_t>(b) * h * lq * kHd);
  double accum_sq = 0.0;
  for (int bi = 0; bi < b; ++bi) {
    for (int hi = 0; hi < h; ++hi) {
      for (int i = 0; i < lq; ++i) {
        const int nk = causal ? i + (lk - lq) + 1 : lk;
        std::vector<double> scores(lk);
        double m = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < nk; ++j) {
          double dot = 0.0;
          for (int d = 0; d < kHd; ++d) {
            dot += static_cast<double>(
                       qw[((size_t)(bi * h + hi) * lq + i) * kHd + d]) *
                static_cast<double>(
                    kw[((size_t)(bi * h + hi) * lk + j) * kHd + d]);
          }
          scores[j] = dot * scale;
          m = std::max(m, scores[j]);
        }
        double sum = 0.0;
        for (int j = 0; j < nk; ++j) {
          scores[j] = std::exp(scores[j] - m);
          sum += scores[j];
        }
        for (int d = 0; d < kHd; ++d) {
          double o = 0.0;
          for (int j = 0; j < nk; ++j) {
            o += scores[j] *
                static_cast<double>(
                    vw[((size_t)(bi * h + hi) * lk + j) * kHd + d]);
          }
          o /= sum;
          size_t index = ((size_t)(bi * h + hi) * lq + i) * kHd + d;
          ref.out[index] = o;
          accum_sq += o * o;
        }
      }
    }
  }
  double norm = std::sqrt(accum_sq);
  ref.rel_l2 = norm;
  return ref;
}

// Relative-L2 error of a bf16 output against the fp64 reference.
double rel_l2_error(
    const std::vector<float>& got,
    const Fp64Ref& ref) {
  double sq = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    double diff = static_cast<double>(got[i]) - ref.out[i];
    sq += diff * diff;
  }
  return std::sqrt(sq) / ref.rel_l2;
}


uint64_t dispatches_for(const std::function<array()>& step, Stream stream) {
  array out = step();
  out.eval();
  omarchy::get_command_encoder(stream).synchronize();
  uint64_t before = omarchy::trace::counters().vk_compute_dispatches.load();
  out = step();
  out.eval();
  omarchy::get_command_encoder(stream).synchronize();
  uint64_t after = omarchy::trace::counters().vk_compute_dispatches.load();
  return after - before;
}
TEST_CASE("flash defers to the chunked composed route on coopmat devices") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
  const bool composed_serves = caps.cooperative_matrix_f32_8 &&
      caps.subgroup_size == 32u;
  // 8 x 16384^2 = 2.15e9 score elements: past the 2^30 storage-binding
  // bound that pushed prefill onto the flash kernel (2026-10-05). The
  // chunked composed route caps its f32 score chunks at 1 GiB, so the
  // binding never exists and the route measures 3.2x over flash at the
  // H3 demo shape (782 vs 245 GMAC/s, 2026-10-09 TFProf receipt).
  constexpr int length = 16384;
  constexpr int heads = 8;
  const uint64_t flash_tiles = static_cast<uint64_t>((length + 31) / 32);
  array q = make_bf16({1, heads, length, kHd}, 701, stream);
  array k = make_bf16({1, heads, length, kHd}, 702, stream);
  array v = make_bf16({1, heads, length, kHd}, 703, stream);
  const uint64_t default_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  std::vector<float> composed = flat(sdpa(q, k, v, stream), stream);
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "1", 1);
  const uint64_t pinned_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  std::vector<float> flashed = flat(sdpa(q, k, v, stream), stream);
  std::cout << "[defer] default=" << default_dispatches
            << " pinned_flash=" << pinned_dispatches << std::endl;
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  if (composed_serves) {
    CHECK_NE(default_dispatches, flash_tiles);
  } else {
    // No coopmat shape: flash stays the long-sequence route.
    CHECK_EQ(default_dispatches, flash_tiles);
  }
  CHECK_EQ(pinned_dispatches, flash_tiles);
  REQUIRE(composed.size() == flashed.size());
  for (size_t i = 0; i < composed.size(); ++i) {
    if (std::abs(composed[i] - flashed[i]) > 0.02) {
      CHECK_MESSAGE(
          false,
          "composed vs flash element ",
          i,
          " at lq=",
          length,
          ": ",
          composed[i],
          " vs ",
          flashed[i]);
      break;
    }
  }
}


} // namespace

TEST_CASE("big causal bf16 keeps the named storage-binding refusal") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  setenv("MLX_OMARCHY_SDPA_BF16_FAST", "1", 1);
  constexpr int q_length = 20480;
  constexpr int k_length = 16384;
  constexpr int heads = 8;
  // 8 x 20480 x 16384 bf16 scores bind 5368709120 bytes; the f32 fallback
  // the old unguarded path wandered into would bind 10737418240. The
  // refusal must name the bf16 storage binding (w7Q review, 2026-10-09).
  // k_length < q_length keeps the call out of the chunked composed route
  // (causal joins only when k_len >= q_len) so the materializing path —
  // the only one that can produce this refusal — is reached on every
  // device, coopmat-capable or not.
  const size_t limit = std::get<size_t>(
      gpu::device_info(0).at("max_storage_buffer_range"));
  if (limit == 0 ||
      static_cast<uint64_t>(heads) * q_length * k_length * 2u <= limit) {
    unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
    printf("Skipping: device storage-buffer limit fits the bf16 score "
           "plane\n");
    return;
  }
  array q = make_bf16({1, heads, q_length, kHd}, 801, stream);
  array k = make_bf16({1, heads, k_length, kHd}, 802, stream);
  array v = make_bf16({1, heads, k_length, kHd}, 803, stream);
  bool refused_at_bf16 = false;
  std::string refusal;
  try {
    array out = fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "causal",
        std::nullopt, {}, false, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
  } catch (const std::exception& e) {
    refusal = e.what();
    refused_at_bf16 =
        refusal.find("5368709120") != std::string::npos &&
        refusal.find("10737418240") == std::string::npos;
  }
  CHECK_MESSAGE(refused_at_bf16,
                "refusal message did not name the bf16 storage binding: ",
                refusal);
  unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
}

// CloudRift wave-3, RTX 5090: the fp32 composed path materializes the
// whole score matrix, so seq>=64k requests a 128 GiB vkAllocateMemory
// and the driver crashes natively (rc=-11) instead of returning the
// binding refusal seq=16k produces. The composed path must refuse the
// shape BEFORE allocating — a catchable error on every device, not a
// signal on the ones whose allocator chokes on the request.
TEST_CASE("fp32 prefill refuses an unbindable score matrix before allocating") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  const size_t limit = std::get<size_t>(
      gpu::device_info(0).at("max_storage_buffer_range"));
  // The wave-3 repro shape: fp32, 8 q heads over 1 kv head, head_dim 64,
  // S = 65536 -> 8 * 65536^2 * 4 = 137438953472 bytes of f32 scores.
  constexpr int64_t heads = 8;
  constexpr int64_t length = 65536;
  constexpr int64_t width = 64;
  const uint64_t score_bytes =
      static_cast<uint64_t>(heads) * length * length * sizeof(float);
  if (limit == 0 || score_bytes <= limit) {
    printf("Skipping: device storage-buffer limit exceeds the repro score "
           "plane\n");
    return;
  }
  auto make_f32 = [&](Shape shape, uint32_t seed) {
    auto values = pattern(
        static_cast<size_t>(shape[0]) * shape[1] * shape[2] * shape[3],
        seed);
    array a = array(values.begin(), shape, float32);
    a.eval();
    return a;
  };
  array q = make_f32({1, heads, length, width}, 811);
  array k = make_f32({1, 1, length, width}, 812);
  array v = make_f32({1, 1, length, width}, 813);
  std::string refusal;
  try {
    array out = fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(width)), -1, "",
        std::nullopt, {}, false, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
  } catch (const std::exception& e) {
    refusal = e.what();
  }
  CHECK_MESSAGE(!refusal.empty(),
                "fp32 composed path ran a 128 GiB score matrix to "
                "completion instead of refusing");
  CHECK_MESSAGE(
      refusal.find("materializes a 137438953472-byte score matrix") !=
          std::string::npos,
      "refusal came from the allocator or the encoder, not the "
      "pre-allocation score guard: ",
      refusal);
  // The stream must still work after the refusal.
  CHECK(sum(array({1, 2, 3}, int32), stream).item<int32_t>() == 6);
}

TEST_CASE("chunked composed keeps GQA rows in place against flash") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  // 32 q heads over 8 kv heads, L=4096 non-causal: the shape where the
  // unregrouped 4-D output view misplaced rows (w7Q, agent/w7q-sdpa-gqa-chunk
  // 282a06539). The composed-first default must agree with flash to the bf16
  // quantum, and the flash pin must stay available for the A/B.
  constexpr int length = 4096;
  array q = make_bf16({1, 32, length, kHd}, 901, stream);
  array k = make_bf16({1, 8, length, kHd}, 902, stream);
  array v = make_bf16({1, 8, length, kHd}, 903, stream);
  const uint64_t composed_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  std::vector<float> composed = flat(sdpa(q, k, v, stream), stream);
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "1", 1);
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);
  const uint64_t flashed_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  std::vector<float> flashed = flat(sdpa(q, k, v, stream), stream);
  std::cout << "[gqa-route] length=" << length
            << " composed=" << composed_dispatches
            << " flash=" << flashed_dispatches << std::endl;
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  REQUIRE(composed.size() == flashed.size());
  for (size_t i = 0; i < composed.size(); ++i) {
    if (std::abs(composed[i] - flashed[i]) > 0.02) {
      CHECK_MESSAGE(
          false,
          "composed vs flash GQA element ",
          i,
          " at lq=",
          length,
          ": ",
          composed[i],
          " vs ",
          flashed[i]);
      break;
    }
  }
}

TEST_CASE("MIN_L=1 with PREFILL_FLASH=0 issues the composed dispatch count") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "0", 1);
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);
  constexpr int length = 4096;
  array q = make_bf16({1, 4, length, kHd}, 731, stream);
  array k = make_bf16({1, 4, length, kHd}, 732, stream);
  array v = make_bf16({1, 4, length, kHd}, 733, stream);
  // The "0" decline must reach every flash override, including MIN_L=1
  // (w7Q review D3, 2026-10-09). Composed runs the dispatch chain; the
  // flash arm would issue (length + 31) / 32 = 128 q-tile dispatches.
  const uint64_t composed_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  std::cout << "[D3] decline+MIN_L composed dispatches = "
            << composed_dispatches << std::endl;
  const uint64_t flash_tiles = static_cast<uint64_t>((length + 31) / 32);
  CHECK_NE(composed_dispatches, flash_tiles);
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
}

TEST_CASE("the flash pin alone forces flash dispatches at small shapes") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  // 4 x 4096^2 = 67M score elements: below every flash_wants trigger. The
  // pin must still force the flash kernel, or a flash-vs-composed A/B at
  // small shapes compares composed with itself (w7Q review, 2026-10-09).
  constexpr int length = 4096;
  array q = make_bf16({1, 4, length, kHd}, 711, stream);
  array k = make_bf16({1, 4, length, kHd}, 712, stream);
  array v = make_bf16({1, 4, length, kHd}, 713, stream);
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "1", 1);
  const uint64_t pinned_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  std::cout << "[D1] pin-only flash dispatches = " << pinned_dispatches
            << " (expected " << (static_cast<uint64_t>((length + 31) / 32))
            << ")" << std::endl;
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  const uint64_t flash_tiles = static_cast<uint64_t>((length + 31) / 32);
  CHECK_EQ(pinned_dispatches, flash_tiles);
}

TEST_CASE("B60 flash tile reuse preserves both panels across ragged GQA tiles") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& hw = encoder.device().hardware_capabilities();
  if (hw.vendor_id != 0x8086u || hw.device_id != 0xe211u ||
      hw.driver_id != VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA) {
    MESSAGE("skip: paired flash requires an Arc Pro B60 on Mesa ANV");
    return;
  }
  using K = omarchy::ComputeKernel;
  struct EnvRestore {
    ~EnvRestore() {
      unsetenv("MLX_OMARCHY_SDPA_FLASH_TILE_REUSE");
      unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
    }
  } restore;
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "1", 1);
  // Last tile: only the first panel has a row, then both panels do.
  for (int lq : {65, 81}) {
    CAPTURE(lq);
    auto q = make_bf16({2, 4, lq, kHd}, 711, stream);
    auto k = make_bf16({2, 2, 97, kHd}, 712, stream);
    auto v = make_bf16({2, 2, 97, kHd}, 713, stream);
    auto run = [&](const char* reuse, K expected) {
      setenv("MLX_OMARCHY_SDPA_FLASH_TILE_REUSE", reuse, 1);
      auto out = sdpa(q, k, v, stream);
      out.eval();
      encoder.synchronize();
      CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
               static_cast<int64_t>(expected));
      return flat(out, stream);
    };
    const auto base = run("0", K::SdpaPrefillFlashBF16Hd128);
    const auto paired = run("1", K::SdpaPrefillFlashBF16Hd128Reuse);
    REQUIRE_EQ(base.size(), paired.size());
    CHECK_EQ(std::memcmp(base.data(), paired.data(), base.size() * sizeof(float)), 0);
  }
}

TEST_CASE("big masked bf16 keeps the named storage-binding refusal under BF16_FAST") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  setenv("MLX_OMARCHY_SDPA_BF16_FAST", "1", 1);
  constexpr int length = 16384;
  constexpr int heads = 8;
  // An additive mask (inputs == 4) takes the call outside the chunked
  // composed route, so the big-score skip must not fire: the refusal
  // names the bf16 storage binding (4294967296 bytes), not an
  // unchunked f32 allocation (8589934592 bytes) (w7Q review D2).
  array q = make_bf16({1, heads, length, kHd}, 821, stream);
  array k = make_bf16({1, heads, length, kHd}, 822, stream);
  array v = make_bf16({1, heads, length, kHd}, 823, stream);
  // Pre-allocate the mask at its full shape in bf16 (4.29 GB) so the
  // storage branch's scores-binding refusal surfaces as 4294967296.
  // Building via a broadcast-to + astype path would materialise the
  // f32 broadcast at 8.59 GB first and bind 8589934592 on both the fixed
  // and unfixed paths, collapsing the discriminator.
  array mask = full(Shape{1, heads, length, length}, 0.0f, bfloat16, stream);
  bool refused_at_bf16 = false;
  std::string refusal;
  try {
    array out = fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "", mask, {},
        false, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
  } catch (const std::exception& e) {
    refusal = e.what();
    refused_at_bf16 =
        refusal.find("4294967296") != std::string::npos &&
        refusal.find("8589934592") == std::string::npos;
  }
  CHECK_MESSAGE(refused_at_bf16,
                "refusal message did not name the bf16 storage binding: ",
                refusal);
  unsetenv("MLX_OMARCHY_SDPA_BF16_FAST");
}

TEST_CASE("flash bf16 prefill matches the composition on tile-boundary shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Engage the flash route on tiny shapes: the env floor is read per
  // call, so the whole tile-tail matrix rides the real kernel.
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);

  const int heads = 4;
  const int lengths[] = {16, 17, 31, 32, 33, 48, 53, 64, 200, 384};
  for (int lq : lengths) {
    int lk = lq;
    array q = make_bf16({1, heads, lq, kHd}, 11 + lq, stream);
    array k = make_bf16({1, heads, lk, kHd}, 22 + lq, stream);
    array v = make_bf16({1, heads, lk, kHd}, 33 + lq, stream);

    auto ref = fp64_reference(q, k, v, stream);
    std::vector<float> flash = flat(sdpa(q, k, v, stream), stream);
    const uint64_t flash_dispatches =
        dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
    set_flash_enabled(false);
    std::vector<float> composed = flat(sdpa(q, k, v, stream), stream);
    const uint64_t composed_dispatches =
        dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
    set_flash_enabled(true);
    std::cout << "[tile] lq=" << lq
              << " flash_dispatches=" << flash_dispatches
              << " composed_dispatches=" << composed_dispatches
              << std::endl;

    double flash_err = rel_l2_error(flash, ref);
    double composed_err = rel_l2_error(composed, ref);
    CHECK_MESSAGE(
        flash_err <= composed_err * 1.5 + 0.005,
        "flash rel-L2 ",
        flash_err,
        " vs composed ",
        composed_err,
        " at lq=",
        lq);
    CHECK_MESSAGE(
        flash_err <= 0.02,
        "flash rel-L2 ",
        flash_err,
        " exceeds the absolute cap at lq=",
        lq);
    for (size_t i = 0; i < flash.size(); ++i) {
      if (std::abs(flash[i] - composed[i]) > 0.02) {
        CHECK_MESSAGE(
            false,
            "flash vs composed element ",
            i,
            " at lq=",
            lq,
            ": ",
            flash[i],
            " vs ",
            composed[i]);
        break;
      }
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
}

TEST_CASE("flash prefill handles ragged and GQA shapes like the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);

  struct Case {
    int heads;
    int kv_heads;
    int lq;
    int lk;
  };
  const Case cases[] = {
      {4, 4, 33, 64}, // ragged q < k, tail q tile
      {4, 2, 32, 32}, // GQA repeats = 2
      {4, 1, 17, 48}, // GQA repeats = 4, ragged both ways
      {56, 56, 32, 32}, // H3-width head grid in one dispatch
  };
  for (const auto& c : cases) {
    array q = make_bf16({1, c.heads, c.lq, kHd}, 44 + c.lq, stream);
    array k = make_bf16({1, c.kv_heads, c.lk, kHd}, 55 + c.lk, stream);
    array v = make_bf16({1, c.kv_heads, c.lk, kHd}, 66 + c.lk, stream);

    std::vector<float> flash = flat(sdpa(q, k, v, stream), stream);
    const uint64_t flash_dispatches =
        dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
    set_flash_enabled(false);
    std::vector<float> composed = flat(sdpa(q, k, v, stream), stream);
    const uint64_t composed_dispatches =
        dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
    set_flash_enabled(true);
    std::cout << "[ragged] h=" << c.heads << " lq=" << c.lq
              << " flash=" << flash_dispatches
              << " composed=" << composed_dispatches << std::endl;
    for (size_t i = 0; i < flash.size(); ++i) {
      if (std::abs(flash[i] - composed[i]) > 0.02) {
        CHECK_MESSAGE(
            false,
            "flash vs composed element ",
            i,
            " (heads ",
            c.heads,
            "/",
            c.kv_heads,
            " lq ",
            c.lq,
            " lk ",
            c.lk,
            "): ",
            flash[i],
            " vs ",
            composed[i]);
        break;
      }
    }
  }

  // batch 2: the kernel's batch axis rides gl_WorkGroupID.z.
  {
    int l = 70;
    array qb = make_bf16({2, 4, l, kHd}, 88, stream);
    array kb = make_bf16({2, 4, l, kHd}, 89, stream);
    array vb = make_bf16({2, 4, l, kHd}, 90, stream);
    std::vector<float> flash_b = flat(sdpa(qb, kb, vb, stream), stream);
    const uint64_t flash_b_dispatches =
        dispatches_for([&] { return sdpa(qb, kb, vb, stream); }, stream);
    set_flash_enabled(false);
    std::vector<float> composed_b = flat(sdpa(qb, kb, vb, stream), stream);
    const uint64_t composed_b_dispatches =
        dispatches_for([&] { return sdpa(qb, kb, vb, stream); }, stream);
    set_flash_enabled(true);
    std::cout << "[batch2] flash=" << flash_b_dispatches
              << " composed=" << composed_b_dispatches << std::endl;
    for (size_t i = 0; i < flash_b.size(); ++i) {
      if (std::abs(flash_b[i] - composed_b[i]) > 0.02) {
        CHECK_MESSAGE(
            false, "batch-2 flash vs composed element ", i);
        break;
      }
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
}

TEST_CASE("chunked composed prefill keeps GQA rows in place") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& chunk_caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!(chunk_caps.cooperative_matrix_f32_8 && chunk_caps.subgroup_size == 32u)) {
    return;  // the chunked route lives in the bf16-direct coopmat composition
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  set_flash_enabled(false);
  struct EnvRestore {
    ~EnvRestore() {
      unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
      set_flash_enabled(true);
    }
  } restore;

  struct Case {
    int batch;
    int heads;
    int kv_heads;
    int length;
  };
  // The cap below gives 64-row chunks: 192 rows is three equal chunks, 200
  // rows ends in an 8-row tail chunk (nonzero row offset into the output),
  // batch 2 exercises the output's batch stride.
  const Case cases[] = {
      {1, 8, 8, 192}, // MHA control
      {1, 8, 2, 192}, // GQA repeats = 4
      {1, 6, 1, 192}, // GQA repeats = 6, one KV head
      {1, 8, 2, 200}, // GQA with a ragged tail chunk
      {2, 8, 2, 200}, // GQA, batch 2, ragged tail chunk
  };
  for (const auto& c : cases) {
    array q = make_bf16({c.batch, c.heads, c.length, kHd}, 301 + c.heads, stream);
    array k = make_bf16({c.batch, c.kv_heads, c.length, kHd}, 302 + c.heads, stream);
    array v = make_bf16({c.batch, c.kv_heads, c.length, kHd}, 303 + c.heads, stream);
    const uint64_t chunk_denom = static_cast<uint64_t>(c.batch) * c.heads *
        c.length * sizeof(float);
    unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
    const uint64_t whole_dispatches =
        dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
    std::vector<float> whole = flat(sdpa(q, k, v, stream), stream);
    setenv(
        "MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES",
        std::to_string(chunk_denom * 64).c_str(),
        1);
    const uint64_t chunked_dispatches =
        dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
    std::vector<float> chunked = flat(sdpa(q, k, v, stream), stream);
    unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
    // Without this the equality below passes trivially when both runs take
    // the unchunked route; the chunked route issues several dispatches per
    // 64-row chunk, so it must issue more than the single-pass route.
    CHECK_MESSAGE(
        chunked_dispatches > whole_dispatches,
        "chunk route not taken: batch ",
        c.batch,
        " heads ",
        c.heads,
        "/",
        c.kv_heads,
        " length ",
        c.length,
        ": dispatches whole ",
        whole_dispatches,
        " chunked ",
        chunked_dispatches);
    REQUIRE_EQ(chunked.size(), whole.size());
    double max_diff = 0.0;
    for (size_t i = 0; i < whole.size(); ++i) {
      max_diff = std::max(
          max_diff, static_cast<double>(std::abs(chunked[i] - whole[i])));
    }
    CHECK_MESSAGE(
        max_diff == 0.0,
        "chunked vs whole composed, batch ",
        c.batch,
        " heads ",
        c.heads,
        "/",
        c.kv_heads,
        " length ",
        c.length,
        ": max abs diff ",
        max_diff);
  }
  // EnvRestore resets the env even when a REQUIRE aborts the case.
}

TEST_CASE("flash prefill splits dispatches per q tile") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);
  const int heads = 4;
  array q = make_bf16({1, heads, 64, kHd}, 77, stream);
  array k = make_bf16({1, heads, 64, kHd}, 78, stream);
  array v = make_bf16({1, heads, 64, kHd}, 79, stream);
  uint64_t flash_dispatches =
      dispatches_for([&] { return sdpa(q, k, v, stream); }, stream);
  CHECK_EQ(flash_dispatches, 2u); // ceil(64/32) q tiles

  array q33 = make_bf16({1, heads, 33, kHd}, 87, stream);
  uint64_t ragged_dispatches = dispatches_for(
      [&] { return sdpa(q33, k, v, stream); }, stream);
  CHECK_EQ(ragged_dispatches, 2u);
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
}

TEST_CASE("flash prefill is run-to-run identical") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);
  const int heads = 4;
  array q = make_bf16({1, heads, 53, kHd}, 91, stream);
  array k = make_bf16({1, heads, 53, kHd}, 92, stream);
  array v = make_bf16({1, heads, 53, kHd}, 93, stream);
  std::vector<float> first = flat(sdpa(q, k, v, stream), stream);
  for (int run = 0; run < 2; ++run) {
    std::vector<float> again = flat(sdpa(q, k, v, stream), stream);
    CHECK(std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) ==
          0);
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
}

TEST_CASE("masked and causal prefill keep the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L", "1", 1);
  const int heads = 4;
  const int lq = 48;
  array q = make_bf16({1, heads, lq, kHd}, 101, stream);
  array k = make_bf16({1, heads, lq, kHd}, 102, stream);
  array v = make_bf16({1, heads, lq, kHd}, 103, stream);

  // Additive mask: flash must refuse (inputs 4) and compose.
  auto mask_values = pattern(heads * lq * lq, 104);
  array mask = astype(
      array(mask_values.begin(), Shape{1, heads, lq, lq}, float32),
      bfloat16,
      stream);
  mask.eval();
  omarchy::get_command_encoder(stream).synchronize();
  auto with_mask = [&](Stream s) {
    return fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "", mask, {}, false, s);
  };
  uint64_t masked_dispatches =
      dispatches_for([&] { return with_mask(stream); }, stream);
  CHECK(masked_dispatches > 2u); // not the 2-dispatch flash split
  std::vector<float> flash_env = flat(with_mask(stream), stream);
  set_flash_enabled(false);
  std::vector<float> composed_env = flat(with_mask(stream), stream);
  set_flash_enabled(true);
  for (size_t i = 0; i < flash_env.size(); ++i) {
    if (std::abs(flash_env[i] - composed_env[i]) > 0.02) {
      CHECK_MESSAGE(false, "masked route changed output at ", i);
      break;
    }
  }

  // Causal prefill: same refusal.
  uint64_t causal_dispatches = dispatches_for(
      [&] {
        return fast::scaled_dot_product_attention(
            q,
            k,
            v,
            1.0f / std::sqrt(static_cast<float>(kHd)), -1,
            "causal",
            std::nullopt,
            {},
            false,
            stream);
      },
      stream);
  CHECK(causal_dispatches > 2u);
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
}

namespace {

array sdpa_causal(array q, array k, array v, Stream stream) {
  return fast::scaled_dot_product_attention(
      std::move(q),
      std::move(k),
      std::move(v),
      1.0f / std::sqrt(static_cast<float>(kHd)), -1,
      "causal",
      std::nullopt,
      {},
      false,
      stream);
}

// Pseudo-random bf16 with two outlier channels (|x| up to about 70), the
// activation shape that made the composed causal route's error 6x its
// non-causal figure.
array make_bf16_outlier(Shape shape, uint32_t seed, Stream stream) {
  auto values = pattern(
      static_cast<size_t>(shape[0]) * shape[1] * shape[2] * shape[3], seed);
  for (size_t i = 0; i < values.size(); ++i) {
    const size_t d = i % kHd;
    if (d == 5 || d == 77) {
      values[i] *= 70.0f;
    }
  }
  array a = astype(array(values.begin(), shape, float32), bfloat16, stream);
  a.eval();
  omarchy::get_command_encoder(stream).synchronize();
  return a;
}

double max_abs_error(const std::vector<float>& got, const Fp64Ref& ref) {
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    worst = std::max(worst, std::abs(static_cast<double>(got[i]) - ref.out[i]));
  }
  return worst;
}

// One bf16 ulp at magnitude m: bf16 keeps 7 mantissa bits, so the
// representable spacing at m is 2^(ilogb(m) - 7).
double bf16_ulp(double m) {
  return m <= 0 ? 0.0 : std::ldexp(1.0, std::ilogb(m) - 7);
}

} // namespace

TEST_CASE("causal coopmat flash prefill is as accurate as the composed causal route") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The causal flash route needs the bf16 cooperative-matrix shape. A part
  // without it (M1 G13G) must fall back to the composed route.
  const auto& cf_caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  // Two flash routes share the MLX_OMARCHY_SDPA_CAUSAL_FLASH env: the
  // 8x8x8 wave32 kernel (k_len % 8 == 0, or any k_len on G13C via the hoisted tail twins)
  // and the 16x16x16 wave64 twin (q_len % 16 and k_len % 16; the shader backs
  // the last workgroup up a full tile). Eligibility is per-route so the
  // dispatch checks below hold on either part.
  const bool cf8 = cf_caps.cooperative_matrix_bf16_8 &&
      cf_caps.subgroup_size == 32u &&
      cf_caps.max_compute_work_group_invocations >= 128u &&
      cf_caps.max_compute_shared_memory_size >= 9216u;
  // Mirror the runtime's rule in primitives.cpp: the 16x16x16 route
  // engages on the advertised shape AND cf16_wave64 (native-or-pinnable
  // 64-lane subgroup with 64-invocation workgroups) AND >=6144 B of
  // shared memory — not bare subgroup_size == 64.
  const bool cf16 =
      omarchy::cooperative_matrix_advertises(
          cf_caps.cooperative_matrix_shapes,
          omarchy::sdpa_causal_flash_coopmat16_bf16_shape()) &&
      (cf_caps.subgroup_size_64_admitted ||
       (cf_caps.subgroup_size == 64u &&
        (cf_caps.required_subgroup_size == 0u ||
         cf_caps.required_subgroup_size == 64u))) &&
      cf_caps.max_compute_work_group_invocations >= 64u &&
      cf_caps.max_compute_work_group_size[0] >= 64u &&
      cf_caps.max_compute_shared_memory_size >= 6144u;
  const bool flash_engages = cf8 || cf16;
  // The hoisted-tail twins (k_len % 8 != 0) and the steel twin share the
  // dispatch site's admission helpers — call the production functions so
  // the mirror cannot drift (G13G admits ragged tails at any k_len,
  // G13D/G14C only for k_len <= 1024, env forces either way).
  const char* cf_tail_env =
      std::getenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL");
  const char* steel_env = std::getenv("MLX_OMARCHY_SDPA_FLASH_STEEL");
  const bool legacy_override =
      std::getenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK") != nullptr ||
      std::getenv("MLX_OMARCHY_SDPA_FLASH_KV") != nullptr ||
      std::getenv("MLX_OMARCHY_SDPA_FLASH_REGSM") != nullptr;
  const bool steel_selected =
      (steel_env != nullptr || !legacy_override) &&
      omarchy::sdpa_causal_flash_steel_requested(
          steel_env,
          cf_caps.device_name.c_str(),
          cf_caps.cooperative_matrix_f32_8,
          cf_caps.max_compute_work_group_invocations,
          cf_caps.max_compute_work_group_size[0],
          cf_caps.max_compute_shared_memory_size);
  auto cf_tail_ok = [&](int lk) {
    return omarchy::sdpa_causal_flash_tail_default(
        cf_tail_env, cf_caps.device_name.c_str(), static_cast<uint32_t>(lk));
  };
  struct Case {
    int heads;
    int kv_heads;
    int lq;
    int lk;
  };
  const Case cases[] = {
      {8, 8, 64, 64},
      {8, 2, 65, 65},   // ragged k_len % 8 == 1 (hoisted partial tail)
      {8, 2, 66, 66},   // ragged k_len % 16 == 2 (pad-route tail bound)
      {8, 2, 79, 79},   // ragged k_len % 16 == 15 (pad-route tail bound)
      {8, 2, 71, 71},   // ragged k_len % 8 == 7 (hoisted partial tail)
      {8, 2, 72, 72},
      {8, 1, 128, 128},
      {8, 2, 100, 199}, // q_len < k_len offset, ragged q tile and ragged k tail
      {8, 2, 100, 200}, // q_len < k_len offset, ragged q tile
      {8, 8, 96, 512},
      {8, 2, 511, 511}, // mlx-lm ctx=512 prefill (prompt[:-1], k_len % 8 == 7)
      {4, 1, 130, 1000}, // offset 870, tail key block
      {8, 2, 512, 512},
      {8, 1, 1000, 1000},
      {8, 8, 1024, 1024},
      {2, 1, 2047, 2047}, // mlx-lm ctx=2048 prefill (prompt[:-1], k_len % 8 == 7)
      {2, 1, 2048, 2048},
  };
  // Pin the pad route's staged k/v row bound through the production
  // helper (sdpa_prefill_select.h) the dispatch site calls: a 16-key
  // tile load at most touches row staged_K+14, so staging must give
  // every staged K % 16 at least staged_K+15 rows — 16..31 spare rows
  // at every alignment, swept over q pads so the k_len + q_pad term is
  // covered too. A regression in the production formula fails here.
  for (int k_len = 1; k_len <= 4096; ++k_len) {
    for (int q_len : {1, 16, 17, 65, 512, 2048}) {
      const int staged_k = k_len + ((q_len + 15) & ~15) - q_len;
      const int staged =
          omarchy::sdpa_causal_flash_pad_stage_rows(k_len, q_len);
      CHECK(staged >= staged_k + 15);
      CHECK(staged - staged_k >= 16);
      CHECK(staged % 16 == 0);
    }
  }
  // Save the inherited env state: the per-case probes below set and
  // clear both vars, so they must restore — not erase — an inherited
  // value. Unconditional unsetenv would let the eligible mirror
  // re-read default-on where the flash arm ran under an inherited
  // PAD=0.
  const char* flash_env_orig =
      std::getenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
  const char* pad_env_orig =
      std::getenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD");
  const std::string flash_env_saved =
      flash_env_orig != nullptr ? flash_env_orig : "";
  const std::string pad_env_saved =
      pad_env_orig != nullptr ? pad_env_orig : "";
  auto restore_env = [&] {
    if (flash_env_orig != nullptr) {
      setenv(
          "MLX_OMARCHY_SDPA_CAUSAL_FLASH", flash_env_saved.c_str(), 1);
    } else {
      unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
    }
    if (pad_env_orig != nullptr) {
      setenv(
          "MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD", pad_env_saved.c_str(), 1);
    } else {
      unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD");
    }
  };
  for (bool outlier : {false, true}) {
    for (const auto& c : cases) {
      auto make = outlier ? make_bf16_outlier : make_bf16;
      array q = make({1, c.heads, c.lq, kHd}, 101 + c.lq, stream);
      array k = make({1, c.kv_heads, c.lk, kHd}, 202 + c.lk, stream);
      array v = make_bf16({1, c.kv_heads, c.lk, kHd}, 303 + c.lk, stream);
      // The fp64 reference wants matching head counts: widen k and v.
      array kw = c.kv_heads == c.heads
          ? k
          : repeat(k, c.heads / c.kv_heads, 1, stream);
      array vw = c.kv_heads == c.heads
          ? v
          : repeat(v, c.heads / c.kv_heads, 1, stream);
      auto ref = fp64_reference(q, kw, vw, stream, true);

      // Pin composed with =0: G16S now defaults the flash route when the
      // env is unset, and this case has to compare the two arms, not
      // flash against itself.
      setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH", "0", 1);
      const uint64_t composed_dispatches = dispatches_for(
          [&] { return sdpa_causal(q, k, v, stream); }, stream);
      std::vector<float> composed =
          flat(sdpa_causal(q, k, v, stream), stream);
      setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH", "1", 1);
      const uint64_t flash_dispatches = dispatches_for(
          [&] { return sdpa_causal(q, k, v, stream); }, stream);
      std::vector<float> run1 = flat(sdpa_causal(q, k, v, stream), stream);
      std::vector<float> run2 = flat(sdpa_causal(q, k, v, stream), stream);
      std::vector<float> run3 = flat(sdpa_causal(q, k, v, stream), stream);
      restore_env();

      // MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD=0 must refuse the pad route:
      // a ragged case falls back to the composed arm (same dispatch
      // count) while an aligned case still flashes through its own
      // clause, so the kill switch is pinned on both.
      setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH", "1", 1);
      setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD", "0", 1);
      const uint64_t pad_refused_dispatches = dispatches_for(
          [&] { return sdpa_causal(q, k, v, stream); }, stream);
      restore_env();
      const bool eligible_no_pad =
          (cf8 && (c.lk % 8 == 0 || cf_tail_ok(c.lk) || steel_selected) &&
           c.lq >= 64 && c.lk >= c.lq) ||
          (cf16 && c.lq % 16 == 0 && c.lk % 16 == 0);
      if (eligible_no_pad && flash_engages) {
        CHECK_EQ(pad_refused_dispatches, 1u);
      } else {
        CHECK_EQ(pad_refused_dispatches, composed_dispatches);
      }

      // The env=1 pin bypasses the q_len floor on both routes; the tile
      // terms stay mandatory, so a flash dispatch is expected exactly
      // when the case satisfies the engaging route's alignment contract.
      const char* cf_pad_env =
          std::getenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD");
      const bool cf16_pad_env =
          cf_pad_env == nullptr || cf_pad_env[0] != '0';
      const bool eligible =
          (cf8 && (c.lk % 8 == 0 || cf_tail_ok(c.lk) || steel_selected) &&
           c.lq >= 64 && c.lk >= c.lq) ||
          (cf16 && c.lq % 16 == 0 && c.lk % 16 == 0) ||
          // Padded coopmat16 admission (MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD
          // default-on, pinned by the probe above): ragged q/k stages
          // into 16-padded temporaries.
          (cf16 && cf16_pad_env && c.lq >= 16 && c.lk >= c.lq);
      CAPTURE(outlier);
      CAPTURE(c.heads);
      CAPTURE(c.kv_heads);
      CAPTURE(c.lq);
      CAPTURE(c.lk);
      if (eligible && flash_engages) {
        CHECK_EQ(flash_dispatches, 1u);
      } else {
        CHECK_EQ(flash_dispatches, composed_dispatches);
      }
      CHECK(run1 == run2);
      CHECK(run1 == run3);
      const double flash_max = max_abs_error(run1, ref);
      const double composed_max = max_abs_error(composed, ref);
      const double flash_l2 = rel_l2_error(run1, ref);
      const double composed_l2 = rel_l2_error(composed, ref);
      // Both routes sit on the bf16 output-rounding floor, so a strict
      // inequality can flip on a few rounding-boundary elements: the gate
      // is a 5 % / 3 % tolerance (MatmulGap H35 amendment 2); the strict
      // result is printed beside it. On wave64 parts the kernel's
      // accumulation order lands exactly on the 1-ulp bound while the
      // composed route sits just under it, so the floor alternative
      // applies only when BOTH arms are within the analytic rounding
      // bound — one bf16 ulp at the reference magnitude for max, one
      // relative ulp (2^-8) for L2. Then the ratio is unresolvable
      // rounding noise; a flash arm that regresses against a tighter
      // composed arm still gates on the ratio, and a broken kernel sits
      // far above the floor.
      double ref_max = 0.0;
      for (double o : ref.out) {
        ref_max = std::max(ref_max, std::fabs(o));
      }
      const double ulp_floor = bf16_ulp(ref_max);
      // One bf16 ulp at half-unit output scale (2^-8 = 0.0039): these
      // softmax outputs sit at |out| <= ~1, so this is the tightest
      // bound that still means "at the bf16 rounding floor" rather
      // than a hidden regression (the old 2^-7 floor let a ~1.35x
      // rel-L2 gap through unchecked).
      const double l2_ulp_floor = bf16_ulp(0.5);
      MESSAGE(
          "outlier ", outlier, " h", c.heads, "/", c.kv_heads,
          " lq ", c.lq, " lk ", c.lk, ": max abs flash ", flash_max,
          " composed ", composed_max, " rel-L2 flash ", flash_l2,
          " composed ", composed_l2, " strict ",
          (flash_max <= composed_max && flash_l2 <= composed_l2));
      const bool max_ok = flash_max <= composed_max * 1.05 ||
          (flash_max <= ulp_floor && composed_max <= ulp_floor);
      const bool l2_ok = flash_l2 <= composed_l2 * 1.03 ||
          (flash_l2 <= l2_ulp_floor && composed_l2 <= l2_ulp_floor);
      CHECK_MESSAGE(
          max_ok, "flash max abs error ", flash_max, " composed ",
          composed_max, " ulp floor ", ulp_floor);
      CHECK_MESSAGE(
          l2_ok, "flash rel-L2 ", flash_l2, " composed ", composed_l2,
          " l2 ulp floor ", l2_ulp_floor);
    }
  }

}

TEST_CASE("chunked composed causal prefill is bit-identical to the whole pass") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& chunk_caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!(chunk_caps.cooperative_matrix_f32_8 && chunk_caps.subgroup_size == 32u)) {
    return;  // the chunked route lives in the bf16-direct coopmat composition
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  set_flash_enabled(false);
  // The causal flash twins sit ahead of the composed route on coopmat
  // devices and serve these small causal shapes in one dispatch, which
  // would starve the chunked arm the test is for. CAUSAL_FLASH=0 keeps
  // the comparison inside the composed family.
  setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH", "0", 1);
  struct EnvRestore {
    ~EnvRestore() {
      unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
      unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
      set_flash_enabled(true);
    }
  } restore;

  // Causal rows are independent too: a chunk starting at row r sees the keys up
  // to causal_offset + r, so the chunk carries that offset into the QK matmul,
  // the causal softmax and the PV matmul. The cap below gives 64-row chunks.
  // length_q 200 ends in an 8-row tail chunk; length_k 320 over 128 queries is
  // a cached prefix (offset 192, the chunked-prefill shape); batch 2 exercises
  // the output's batch stride.
  struct Case {
    int batch;
    int heads;
    int kv_heads;
    int length_q;
    int length_k;
  };
  const Case cases[] = {
      {1, 8, 8, 192, 192}, // MHA control, three equal chunks
      {1, 8, 2, 192, 192}, // GQA repeats = 4
      {1, 8, 2, 200, 200}, // GQA with a ragged tail chunk
      {1, 8, 2, 128, 320}, // cached prefix: causal offset 192
      {2, 8, 2, 200, 200}, // GQA, batch 2, ragged tail chunk
      {1, 8, 2, 512, 576}, // eight chunks: each score set is reused four times
  };
  for (const auto& c : cases) {
    array q = make_bf16({c.batch, c.heads, c.length_q, kHd}, 401 + c.heads, stream);
    array k = make_bf16({c.batch, c.kv_heads, c.length_k, kHd}, 402 + c.heads, stream);
    array v = make_bf16({c.batch, c.kv_heads, c.length_k, kHd}, 403 + c.heads, stream);
    const uint64_t chunk_denom = static_cast<uint64_t>(c.batch) * c.heads *
        c.length_k * sizeof(float);
    unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
    const uint64_t whole_dispatches =
        dispatches_for([&] { return sdpa_causal(q, k, v, stream); }, stream);
    std::vector<float> whole = flat(sdpa_causal(q, k, v, stream), stream);
    setenv(
        "MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES",
        std::to_string(chunk_denom * 64).c_str(),
        1);
    const uint64_t chunked_dispatches =
        dispatches_for([&] { return sdpa_causal(q, k, v, stream); }, stream);
    std::vector<float> chunked = flat(sdpa_causal(q, k, v, stream), stream);
    unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
    // Without this the equality below passes trivially when both runs take the
    // unchunked route; the chunked route issues several dispatches per chunk.
    CHECK_MESSAGE(
        chunked_dispatches > whole_dispatches,
        "causal chunk route not taken: batch ",
        c.batch,
        " heads ",
        c.heads,
        "/",
        c.kv_heads,
        " q ",
        c.length_q,
        " k ",
        c.length_k,
        ": dispatches whole ",
        whole_dispatches,
        " chunked ",
        chunked_dispatches);
    REQUIRE_EQ(chunked.size(), whole.size());
    size_t differing = 0;
    for (size_t i = 0; i < whole.size(); ++i) {
      differing += chunked[i] != whole[i] ? 1 : 0;
    }
    CHECK_MESSAGE(
        differing == 0,
        "chunked vs whole causal composed, batch ",
        c.batch,
        " heads ",
        c.heads,
        "/",
        c.kv_heads,
        " q ",
        c.length_q,
        " k ",
        c.length_k,
        ": ",
        differing,
        " of ",
        whole.size(),
        " elements differ");
  }
}

TEST_CASE("chunked sdpa refuses when the minimum tile cannot bind") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& chunk_caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!(chunk_caps.cooperative_matrix_f32_8 && chunk_caps.subgroup_size == 32u)) {
    return;  // the chunked route lives in the bf16-direct coopmat composition
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  set_flash_enabled(false);
  struct EnvRestore {
    ~EnvRestore() {
      unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
      set_flash_enabled(true);
    }
  } restore;

  // Chunk starts are multiples of 64 rows, so the smallest score tile a
  // chunk can bind is chunk_denom * 64 = batch*heads*k_len*4*64 bytes. A
  // cap below that — whether the device limit clamps it there or the
  // test knob sets it there — leaves no dispatchable chunk, and the
  // route must refuse instead of binding an out-of-range buffer.
  constexpr int heads = 8;
  constexpr int q_len = 128;
  constexpr int k_len = 4096;
  constexpr uint64_t min_tile =
      static_cast<uint64_t>(heads) * k_len * sizeof(float) * 64;
  static_assert(min_tile == 8388608, "tile math drifted");
  setenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES", "131072", 1);
  array q = make_bf16({1, heads, q_len, kHd}, 701, stream);
  array k = make_bf16({1, heads, k_len, kHd}, 702, stream);
  array v = make_bf16({1, heads, k_len, kHd}, 703, stream);
  std::string refusal;
  try {
    array out = fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "",
        std::nullopt, {}, false, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
  } catch (const std::exception& e) {
    refusal = e.what();
  }
  const bool names_tile_and_cap =
      refusal.find("8388608") != std::string::npos &&
      refusal.find("131072") != std::string::npos;
  CHECK_MESSAGE(
      names_tile_and_cap,
      "refusal did not name the minimum tile and the cap: ", refusal);
}

TEST_CASE("chunked sdpa prices a short query's smaller first tile") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& chunk_caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!(chunk_caps.cooperative_matrix_f32_8 && chunk_caps.subgroup_size == 32u)) {
    return;  // the chunked route lives in the bf16-direct coopmat composition
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  set_flash_enabled(false);
  struct EnvRestore {
    ~EnvRestore() {
      unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
      set_flash_enabled(true);
    }
  } restore;

  // q_len = 24 < 64: the single chunk is a 24-row tile, so the minimum
  // binding is denom*24 = 6291456 bytes, not denom*64 = 16777216. A cap
  // between the two admits the call; a cap below the true minimum
  // refuses it (wB4 review, #1941).
  constexpr int heads = 8;
  constexpr int q_len = 24;
  constexpr int k_len = 8192;
  array q = make_bf16({1, heads, q_len, kHd}, 711, stream);
  array k = make_bf16({1, heads, k_len, kHd}, 712, stream);
  array v = make_bf16({1, heads, k_len, kHd}, 713, stream);
  auto run = [&] {
    array out = fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "",
        std::nullopt, {}, false, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
  };
  setenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES", "8388608", 1);
  std::string refusal;
  try {
    run();
  } catch (const std::exception& e) {
    refusal = e.what();
  }
  CHECK_MESSAGE(
      refusal.empty(),
      "24-row tile (6291456 bytes) fits the 8388608 cap but was refused "
      "as 16777216: ",
      refusal);
  setenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES", "4194304", 1);
  refusal.clear();
  try {
    run();
  } catch (const std::exception& e) {
    refusal = e.what();
  }
  const bool names_tile_and_cap =
      refusal.find("6291456") != std::string::npos &&
      refusal.find("4194304") != std::string::npos;
  CHECK_MESSAGE(
      names_tile_and_cap,
      "refusal did not name the 24-row tile and the cap: ", refusal);
}

TEST_CASE("chunked causal prefill pins two score sets, not a pair per chunk") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& chunk_caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!(chunk_caps.cooperative_matrix_f32_8 && chunk_caps.subgroup_size == 32u)) {
    return;  // the chunked route lives in the bf16-direct coopmat composition
  }
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  set_flash_enabled(false);
  struct EnvRestore {
    ~EnvRestore() {
      unsetenv("MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES");
      set_flash_enabled(true);
    }
  } restore;

  // The encoder's temporaries hold no reference: a chunk's score, prob and
  // result arrays are freed at the end of its pass, so the live-byte count
  // never sees more than one chunk. The allocator parks each freed buffer
  // in its quarantine until the open batch submits and completes, and then
  // moves it to the reuse cache. After the layer drains, the cache holds
  // every distinct buffer the layer allocated, which is what a long prefill
  // pins in its batch. One pair per chunk makes 16 chunks of 64 rows hold
  // 64 MiB of score and prob matrices; two reused sets hold 8 MiB.
  const int batch = 1;
  const int heads = 8;
  const int length = 1024;
  const int chunk_rows = 64;
  array q = make_bf16({batch, heads, length, kHd}, 501, stream);
  array k = make_bf16({batch, 2, length, kHd}, 502, stream);
  array v = make_bf16({batch, 2, length, kHd}, 503, stream);
  const uint64_t chunk_denom =
      static_cast<uint64_t>(batch) * heads * length * sizeof(float);
  setenv(
      "MLX_OMARCHY_SDPA_CHUNK_MAX_BYTES",
      std::to_string(chunk_denom * chunk_rows).c_str(),
      1);
  {
    // One-time allocations (pipelines, staging) stay out of the measure.
    array warm = sdpa_causal(q, k, v, stream);
    warm.eval();
    omarchy::get_command_encoder(stream).synchronize();
  }
  auto wait_quiet = [] {
    for (int i = 0; i < 500 && omarchy::allocator().has_quarantined(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE_FALSE(omarchy::allocator().has_quarantined());
  };
  wait_quiet();
  clear_cache();
  {
    array out = sdpa_causal(q, k, v, stream);
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
  }
  wait_quiet();
  const uint64_t distinct = get_cache_memory();
  const uint64_t pair_bytes = 2ull * batch * heads * chunk_rows * length *
      sizeof(float);
  const uint64_t every_pair = (length / chunk_rows) * pair_bytes;
  std::cout << "[chunk-pin] cached_bytes=" << distinct
            << " every_pair_bytes=" << every_pair << std::endl;
  CHECK_MESSAGE(distinct > 0, "the allocator cached no buffer for the call");
  CHECK_MESSAGE(
      distinct < every_pair * 3 / 4,
      "the layer allocated ",
      distinct,
      " distinct bytes; one score and prob pair per chunk would allocate ",
      every_pair);
}

// The flash loop closes its submission every 4e9 multiply-accumulates so a
// long prefill stays under the per-job GPU timeout. commit() is not valid
// while a compiled tape records, so with the encoder in tape recording the
// tiles must stay in one submission, and the result must not change.
TEST_CASE("flash submission splits stay out of a recording tape") {
  if (!compute_available()) return;
  Stream stream = gpu_stream();
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH_MIN_L");
  setenv("MLX_OMARCHY_SDPA_PREFILL_FLASH", "1", 1);
  // 64 q tiles of 2 x 32 x 2048 x 128 x 8 MACs (1.3e8 each): eager splits
  // the dispatches into three submissions.
  constexpr int heads = 8;
  constexpr int length = 2048;
  array q = make_bf16({1, heads, length, kHd}, 41u, stream);
  array k = make_bf16({1, heads, length, kHd}, 42u, stream);
  array v = make_bf16({1, heads, length, kHd}, 43u, stream);
  auto& encoder = omarchy::get_command_encoder(stream);

  auto run = [&](bool tape) {
    encoder.synchronize();
    const uint64_t before =
        omarchy::trace::counters().commit_calls_with_work.load(std::memory_order_relaxed);
    array out = sdpa(q, k, v, stream);
    encoder.in_tape_recording = tape;
    out.eval();
    encoder.in_tape_recording = false;
    const uint64_t commits =
        omarchy::trace::counters().commit_calls_with_work.load(std::memory_order_relaxed) -
        before;
    return std::make_pair(flat(out, stream), commits);
  };
  const auto eager = run(false);
  const auto taped = run(true);
  unsetenv("MLX_OMARCHY_SDPA_PREFILL_FLASH");
  MESSAGE("eager commits ", eager.second, ", taped commits ", taped.second);
  CHECK(eager.second >= taped.second + 2);
  REQUIRE(eager.first.size() == taped.first.size());
  CHECK(std::memcmp(eager.first.data(), taped.first.data(),
                    eager.first.size() * sizeof(float)) == 0);
}

// #455: the Q_CHUNK=8 twin of the causal coopmat flash kernel (the default
// on every part since 2026-11-25) must give the same bytes as the 16-panel
// kernel it replaces (MLX_OMARCHY_SDPA_FLASH_QCHUNK=0). The twin keeps the
// per-key-block add order, so the match is exact, not a tolerance. The shapes
// cover the paths the twin changes most: the clamped last q tile
// (q_len % 32 != 0), the diagonal tile gating with a nonzero key offset
// (k_len > q_len), and the long-context lengths the e2e gain is claimed at.
// The route needs k_len % 8 == 0, so the 2048+17 row case pairs q_len 2065
// with k_len 2072. MLX_OMARCHY_SDPA_FLASH_KV=0 holds the KV_HEADS=1 kernel:
// unset, G16S takes the heads2 twin (#1527) and the kernel id would differ.
static bool causal_flash_route_available() {
  const auto& caps = omarchy::device(0).capabilities();
  if (caps.cooperative_matrix_bf16_8 && caps.subgroup_size == 32u) {
    return true;
  }
  MESSAGE("skip: the causal flash route needs the bf16 8x8 cooperative "
          "matrix and 32-lane subgroups (device ", caps.device_name, ")");
  return false;
}

TEST_CASE("causal flash Q_CHUNK=8 twin matches the 16-panel kernel exactly") {
  if (!compute_available() || !causal_flash_route_available()) return;
  Stream stream = gpu_stream();
  // The ids below name the coopMatLoad kernels; the plain-indexing twins have
  // their own case.
  setenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV", "0", 1);
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
  setenv("MLX_OMARCHY_SDPA_FLASH_KV", "0", 1);
  // The 16-panel kernel has no register-softmax twin: compare the
  // shared-memory Q_CHUNK=8 kernel.
  setenv("MLX_OMARCHY_SDPA_FLASH_REGSM", "0", 1);
  const int64_t twin_id = static_cast<int64_t>(
      omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8);
  const int64_t panel16_id = static_cast<int64_t>(
      omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16);
  struct Case {
    int q_len;
    int k_len;
    const char* what;
  };
  const Case cases[] = {
      {2065, 2072, "2048+17 rows: q_len % 32 = 17, key offset 7"},
      {8192, 8192, "L=8192 square"},
      {1024, 3072, "k_len > q_len: key offset 2048"},
      {2056, 2056, "q_len % 32 = 8, square"},
  };
  constexpr int q_heads = 32;
  constexpr int kv_heads = 8;
  uint32_t seed = 455u;
  for (const auto& c : cases) {
    CAPTURE(c.q_len);
    CAPTURE(c.k_len);
    array q = make_bf16({1, q_heads, c.q_len, kHd}, seed++, stream);
    array k = make_bf16({1, kv_heads, c.k_len, kHd}, seed++, stream);
    array v = make_bf16({1, kv_heads, c.k_len, kHd}, seed++, stream);
    auto run = [&](const char* qchunk, int64_t* kernel) {
      // Re-pinned per run: the cleanup below unsets it after each case.
      setenv("MLX_OMARCHY_SDPA_FLASH_KV", "0", 1);
      if (qchunk == nullptr) {
        unsetenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
      } else {
        setenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK", qchunk, 1);
      }
      array out = fast::scaled_dot_product_attention(
          q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "causal",
          std::nullopt, {}, false, stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      *kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return flat(out, stream);
    };
    int64_t twin_kernel = -1;
    int64_t panel16_kernel = -1;
    const auto twin = run(nullptr, &twin_kernel);
    const auto panel16 = run("0", &panel16_kernel);
    unsetenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
    unsetenv("MLX_OMARCHY_SDPA_FLASH_KV");
    size_t mismatches = 0;
    float max_abs = 0.0f;
    bool finite = true;
    for (size_t i = 0; i < twin.size(); ++i) {
      if (std::memcmp(&twin[i], &panel16[i], sizeof(float)) != 0) {
        ++mismatches;
        max_abs = std::max(max_abs, std::fabs(twin[i] - panel16[i]));
      }
      finite = finite && std::isfinite(twin[i]);
    }
    MESSAGE("[qchunk8 parity] ", std::string(c.what), ": q_len ", c.q_len, " k_len ",
            c.k_len, " kernels ", twin_kernel, "/", panel16_kernel,
            " mismatches ", mismatches, " of ", twin.size(), " max_abs ",
            max_abs);
    CHECK_EQ(twin_kernel, twin_id);
    CHECK_EQ(panel16_kernel, panel16_id);
    REQUIRE_EQ(twin.size(), panel16.size());
    CHECK(finite);
    CHECK_EQ(mismatches, 0u);
  }
  unsetenv("MLX_OMARCHY_SDPA_FLASH_REGSM");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV");
}

// #1527 made the KV_HEADS=2 twin (one workgroup serves two query heads that
// share a KV head, so K and V stage once per tile) the G16S default; the
// receipt and the dispatch comment call it bit-identical to the KV_HEADS=1
// Q_CHUNK=8 kernel. Pin that on every part that runs the route:
// MLX_OMARCHY_SDPA_FLASH_KV=heads2 forces the twin wherever the head pair is
// legal. GQA repeats 4 and 2 put the pair inside one KV group; the ragged
// case (k_len % 8 != 0, tail forced on) covers the Heads2Tail kernel.
TEST_CASE("causal flash KV_HEADS=2 twin matches the KV_HEADS=1 kernel exactly") {
  if (!compute_available() || !causal_flash_route_available()) return;
  Stream stream = gpu_stream();
  // The ids below name the coopMatLoad kernels; the plain-indexing twins have
  // their own case.
  setenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV", "0", 1);
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
  setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL", "1", 1);
  // Shared-memory twins here; the register twins have their own case.
  setenv("MLX_OMARCHY_SDPA_FLASH_REGSM", "0", 1);
  struct Case {
    int q_heads;
    int kv_heads;
    int q_len;
    int k_len;
    const char* what;
  };
  const Case cases[] = {
      {32, 8, 2065, 2072, "repeats 4, q_len % 32 = 17, key offset 7"},
      {16, 8, 1024, 3072, "repeats 2, key offset 2048"},
      {32, 8, 4096, 4096, "repeats 4, square"},
      {32, 8, 1000, 1027, "repeats 4, ragged k_len (tail twin)"},
  };
  uint32_t seed = 1527u;
  for (const auto& c : cases) {
    CAPTURE(c.q_heads);
    CAPTURE(c.q_len);
    CAPTURE(c.k_len);
    const bool ragged = c.k_len % 8 != 0;
    const auto heads2_id = static_cast<int64_t>(
        ragged ? omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Tail
               : omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2);
    const auto heads1_id = static_cast<int64_t>(
        ragged ? omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Tail
               : omarchy::ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8);
    array q = make_bf16({1, c.q_heads, c.q_len, kHd}, seed++, stream);
    array k = make_bf16({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
    array v = make_bf16({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
    auto run = [&](const char* kv, int64_t* kernel) {
      setenv("MLX_OMARCHY_SDPA_FLASH_KV", kv, 1);
      array out = fast::scaled_dot_product_attention(
          q, k, v, 1.0f / std::sqrt(static_cast<float>(kHd)), -1, "causal",
          std::nullopt, {}, false, stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      *kernel = omarchy::trace::counters().last_dispatched_kernel.load();
      return flat(out, stream);
    };
    int64_t heads2_kernel = -1;
    int64_t heads1_kernel = -1;
    const auto heads2 = run("heads2", &heads2_kernel);
    const auto heads1 = run("0", &heads1_kernel);
    size_t mismatches = 0;
    float max_abs = 0.0f;
    bool finite = true;
    for (size_t i = 0; i < heads2.size(); ++i) {
      if (std::memcmp(&heads2[i], &heads1[i], sizeof(float)) != 0) {
        ++mismatches;
        max_abs = std::max(max_abs, std::fabs(heads2[i] - heads1[i]));
      }
      finite = finite && std::isfinite(heads2[i]);
    }
    MESSAGE("[heads2 parity] ", std::string(c.what), ": kernels ", heads2_kernel,
            "/", heads1_kernel, " mismatches ", mismatches, " of ",
            heads2.size(), " max_abs ", max_abs);
    CHECK_EQ(heads2_kernel, heads2_id);
    CHECK_EQ(heads1_kernel, heads1_id);
    REQUIRE_EQ(heads2.size(), heads1.size());
    CHECK(finite);
    CHECK_EQ(mismatches, 0u);
  }
  unsetenv("MLX_OMARCHY_SDPA_FLASH_KV");
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_REGSM");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV");
}

// Register-resident softmax twins (-DREGSM=1): scores, max, sum and P stay
// in the cooperative-matrix registers and P feeds PV as an f32 operand.
// They reassociate nothing across rows, but P is no longer split into bf16
// hi/lo halves, so they are held to the shared-memory twins' error against
// a float64 reference (same 5 % / 3 % tolerance as the flash-vs-composed
// gate), and the KV_HEADS=2 register twin must equal the KV_HEADS=1 one
// bit for bit. Runs where the twins can be forced (Apple parts with the
// f32 8x8 shape); the ragged cases cover the tail twins.
TEST_CASE("causal flash register-softmax twins match the shared-memory twins") {
  if (!compute_available() || !causal_flash_route_available()) return;
  Stream stream = gpu_stream();
  // The ids below name the coopMatLoad kernels; the plain-indexing twins have
  // their own case.
  setenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV", "0", 1);
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!omarchy::sdpa_causal_flash_regsm_requested(
          "1", caps.device_name.c_str(), caps.cooperative_matrix_f32_8)) {
    return;
  }
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
  setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL", "1", 1);
  struct Case {
    int q_heads;
    int kv_heads;
    int q_len;
    int k_len;
    const char* what;
  };
  const Case cases[] = {
      {8, 2, 256, 256, "repeats 4, square"},
      {8, 2, 511, 511, "repeats 4, ragged square (tail twin)"},
      {8, 4, 300, 1003, "repeats 2, ragged k_len, key offset 703"},
      {8, 2, 1024, 1024, "repeats 4, square, four tiles per row block"},
      {4, 2, 65, 97, "repeats 2, ragged k_len, q_len % 32 = 1, key offset 32"},
  };
  using K = omarchy::ComputeKernel;
  uint32_t seed = 2026u;
  for (bool outlier : {false, true}) {
    for (const auto& c : cases) {
      CAPTURE(outlier);
      CAPTURE(c.q_len);
      CAPTURE(c.k_len);
      const bool ragged = c.k_len % 8 != 0;
      auto make = outlier ? make_bf16_outlier : make_bf16;
      array q = make({1, c.q_heads, c.q_len, kHd}, seed++, stream);
      array k = make({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
      array v = make_bf16({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
      array kw = repeat(k, c.q_heads / c.kv_heads, 1, stream);
      array vw = repeat(v, c.q_heads / c.kv_heads, 1, stream);
      auto ref = fp64_reference(q, kw, vw, stream, true);
      auto run = [&](const char* regsm, const char* kv, int64_t* kernel) {
        setenv("MLX_OMARCHY_SDPA_FLASH_REGSM", regsm, 1);
        setenv("MLX_OMARCHY_SDPA_FLASH_KV", kv, 1);
        array out = sdpa_causal(q, k, v, stream);
        out.eval();
        omarchy::get_command_encoder(stream).synchronize();
        *kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        return flat(out, stream);
      };
      int64_t rs1_kernel = -1, rs2_kernel = -1, sm1_kernel = -1, sm2_kernel = -1;
      const auto rs1 = run("1", "0", &rs1_kernel);
      const auto rs2 = run("1", "heads2", &rs2_kernel);
      const auto sm1 = run("0", "0", &sm1_kernel);
      const auto sm2 = run("0", "heads2", &sm2_kernel);
      CHECK_EQ(rs1_kernel, static_cast<int64_t>(
          ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8RsTail
                 : K::SdpaCausalFlashCoopmatBF16Qchunk8Rs));
      CHECK_EQ(rs2_kernel, static_cast<int64_t>(
          ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8Heads2RsTail
                 : K::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Rs));
      CHECK_EQ(sm1_kernel, static_cast<int64_t>(
          ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8Tail
                 : K::SdpaCausalFlashCoopmatBF16Qchunk8));
      CHECK_EQ(sm2_kernel, static_cast<int64_t>(
          ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Tail
                 : K::SdpaCausalFlashCoopmatBF16Qchunk8Heads2));
      REQUIRE_EQ(rs1.size(), rs2.size());
      size_t mismatches = 0;
      bool finite = true;
      for (size_t i = 0; i < rs1.size(); ++i) {
        mismatches += std::memcmp(&rs1[i], &rs2[i], sizeof(float)) != 0;
        finite = finite && std::isfinite(rs1[i]);
      }
      CHECK(finite);
      CHECK_EQ(mismatches, 0u);
      const double rs_max = max_abs_error(rs1, ref);
      const double sm_max = max_abs_error(sm1, ref);
      const double rs_l2 = rel_l2_error(rs1, ref);
      const double sm_l2 = rel_l2_error(sm1, ref);
      MESSAGE("[regsm] ", std::string(c.what), " outlier ", outlier,
              ": max abs regsm ", rs_max, " shared ", sm_max, " rel-L2 regsm ",
              rs_l2, " shared ", sm_l2, " heads2 mismatches ", mismatches);
      CHECK_MESSAGE(rs_max <= sm_max * 1.05,
                    "regsm max abs ", rs_max, " shared ", sm_max);
      CHECK_MESSAGE(rs_l2 <= sm_l2 * 1.03,
                    "regsm rel-L2 ", rs_l2, " shared ", sm_l2);
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_FLASH_REGSM");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_KV");
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV");
}

// PLAIN_KV twins (K and V read with plain indexing instead of coopMatLoad) do
// the same multiply-adds in the same order, so each must equal the kernel it
// replaces bit for bit, in both softmax forms and with whole and ragged k_len.
// A driver whose 8x8 lane layout is not the expected one yields NaN, which the
// finite check catches.
TEST_CASE("causal flash plain-indexing twins match the coopMatLoad kernels exactly") {
  if (!compute_available() || !causal_flash_route_available()) return;
  Stream stream = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  const bool regsm_available = omarchy::sdpa_causal_flash_regsm_requested(
      "1", caps.device_name.c_str(), caps.cooperative_matrix_f32_8);
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
  setenv("MLX_OMARCHY_SDPA_FLASH_KV", "0", 1);
  setenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL", "1", 1);
  struct Case {
    int q_heads;
    int kv_heads;
    int q_len;
    int k_len;
    const char* what;
  };
  const Case cases[] = {
      {32, 8, 2048, 2048, "repeats 4, square"},
      {8, 2, 1024, 3072, "key offset 2048"},
      {8, 4, 2065, 2072, "repeats 2, q_len % 32 = 17, key offset 7"},
      {8, 2, 511, 511, "ragged square (tail twin)"},
      {4, 4, 65, 97, "repeats 1, ragged k_len, key offset 32"},
  };
  using K = omarchy::ComputeKernel;
  uint32_t seed = 1223u;
  for (const char* regsm : {"0", "1"}) {
    const bool rs = regsm[0] == '1';
    if (rs && !regsm_available) continue;
    setenv("MLX_OMARCHY_SDPA_FLASH_REGSM", regsm, 1);
    for (const auto& c : cases) {
      CAPTURE(rs);
      CAPTURE(c.q_len);
      CAPTURE(c.k_len);
      const bool ragged = c.k_len % 8 != 0;
      array q = make_bf16({1, c.q_heads, c.q_len, kHd}, seed++, stream);
      array k = make_bf16({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
      array v = make_bf16({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
      auto run = [&](const char* plain, int64_t* kernel) {
        setenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV", plain, 1);
        array out = sdpa_causal(q, k, v, stream);
        out.eval();
        omarchy::get_command_encoder(stream).synchronize();
        *kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        return flat(out, stream);
      };
      int64_t loads_kernel = -1, plain_kernel = -1;
      const auto loads = run("0", &loads_kernel);
      const auto plain = run("1", &plain_kernel);
      CHECK_EQ(loads_kernel, static_cast<int64_t>(
          rs ? (ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8RsTail
                       : K::SdpaCausalFlashCoopmatBF16Qchunk8Rs)
             : (ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8Tail
                       : K::SdpaCausalFlashCoopmatBF16Qchunk8)));
      CHECK_EQ(plain_kernel, static_cast<int64_t>(
          rs ? (ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8RsTailPlainKv
                       : K::SdpaCausalFlashCoopmatBF16Qchunk8RsPlainKv)
             : (ragged ? K::SdpaCausalFlashCoopmatBF16Qchunk8TailPlainKv
                       : K::SdpaCausalFlashCoopmatBF16Qchunk8PlainKv)));
      REQUIRE_EQ(plain.size(), loads.size());
      size_t mismatches = 0;
      bool finite = true;
      for (size_t i = 0; i < plain.size(); ++i) {
        mismatches += std::memcmp(&plain[i], &loads[i], sizeof(float)) != 0;
        finite = finite && std::isfinite(plain[i]);
      }
      MESSAGE("[plain kv] ", std::string(c.what), " regsm ", rs, ": kernels ",
              loads_kernel, "/", plain_kernel, " mismatches ", mismatches,
              " of ", plain.size());
      CHECK(finite);
      CHECK_EQ(mismatches, 0u);
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_FLASH_PLAIN_KV");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_REGSM");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_KV");
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL");
}

// Shared-KV 256-thread causal flash prefill (SdpaCausalFlashCoopmatBF16Steel):
// eight 32-lane subgroups cover 64 query rows per workgroup, staging 24-key
// bf16 K/V tiles into padded shared memory, keeping Q and online softmax
// (exp2) in registers, and running bf16 P*V on the 8x8x8 matrix unit. Handles
// both aligned and ragged k_len in one kernel. Because P rounds to bf16 before
// PV (same quantization step as standard bf16 flash attention), check against
// the fp64 reference on normal and outlier inputs across aligned, ragged,
// prefix-offset, GQA, and MHA shapes.
TEST_CASE("causal flash shared-KV steel kernel matches fp64 reference") {
  if (!compute_available() || !causal_flash_route_available()) return;
  Stream stream = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (!omarchy::sdpa_causal_flash_steel_requested(
          "1",
          caps.device_name.c_str(),
          caps.cooperative_matrix_f32_8,
          caps.max_compute_work_group_invocations,
          caps.max_compute_work_group_size[0],
          caps.max_compute_shared_memory_size)) {
    return;
  }
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_QCHUNK");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_KV");
  unsetenv("MLX_OMARCHY_SDPA_FLASH_REGSM");
  unsetenv("MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL");
  struct Case {
    int q_heads;
    int kv_heads;
    int q_len;
    int k_len;
    const char* what;
  };
  const Case cases[] = {
      {8, 2, 64, 64, "repeats 4, min q_len=64"},
      {8, 2, 256, 256, "repeats 4, square"},
      {8, 2, 511, 511, "repeats 4, ragged square"},
      {8, 4, 300, 1003, "repeats 2, ragged k_len, key offset 703"},
      {4, 4, 65, 97, "MHA repeats 1, ragged q_len and k_len, key offset 32"},
      {8, 2, 1024, 1024, "repeats 4, square L=1024"},
  };
  using K = omarchy::ComputeKernel;
  uint32_t seed = 2027u;
  for (bool outlier : {false, true}) {
    for (const auto& c : cases) {
      CAPTURE(outlier);
      CAPTURE(c.q_len);
      CAPTURE(c.k_len);
      auto make = outlier ? make_bf16_outlier : make_bf16;
      array q = make({1, c.q_heads, c.q_len, kHd}, seed++, stream);
      array k = make({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
      array v = make_bf16({1, c.kv_heads, c.k_len, kHd}, seed++, stream);
      array kw = repeat(k, c.q_heads / c.kv_heads, 1, stream);
      array vw = repeat(v, c.q_heads / c.kv_heads, 1, stream);
      auto ref = fp64_reference(q, kw, vw, stream, true);
      setenv("MLX_OMARCHY_SDPA_FLASH_STEEL", "1", 1);
      array out = sdpa_causal(q, k, v, stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const int64_t dispatched =
          omarchy::trace::counters().last_dispatched_kernel.load();
      const auto got = flat(out, stream);
      CHECK_EQ(dispatched,
               static_cast<int64_t>(K::SdpaCausalFlashCoopmatBF16Steel));
      bool finite = true;
      for (float x : got) {
        finite = finite && std::isfinite(x);
      }
      CHECK(finite);
      const double max_err = max_abs_error(got, ref);
      const double l2_err = rel_l2_error(got, ref);
      MESSAGE("[steel] ", std::string(c.what), " outlier ", outlier,
              ": max abs ", max_err, " rel-L2 ", l2_err);
      CHECK_MESSAGE(max_err <= 0.02, "steel max abs ", max_err);
      CHECK_MESSAGE(l2_err <= 0.01, "steel rel-L2 ", l2_err);
    }
  }
  // Confirm MLX_OMARCHY_SDPA_FLASH_STEEL=0 falls back cleanly off the steel
  // kernel.
  array q = make_bf16({1, 8, 128, kHd}, 9991u, stream);
  array k = make_bf16({1, 2, 128, kHd}, 9992u, stream);
  array v = make_bf16({1, 2, 128, kHd}, 9993u, stream);
  setenv("MLX_OMARCHY_SDPA_FLASH_STEEL", "0", 1);
  array out_off = sdpa_causal(q, k, v, stream);
  out_off.eval();
  omarchy::get_command_encoder(stream).synchronize();
  CHECK_NE(omarchy::trace::counters().last_dispatched_kernel.load(),
           static_cast<int64_t>(K::SdpaCausalFlashCoopmatBF16Steel));
  unsetenv("MLX_OMARCHY_SDPA_FLASH_STEEL");
}
