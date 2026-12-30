// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Bf16FusedDecode, 2026-09-11. The fused single-query decode SDPA
// (SdpaDecodeNativeF16 / SdpaDecodeNativeBF16) must keep one dispatch per
// call, agree with the f32-score composition it replaced on the covered
// decode shapes, and refuse uncovered shapes by falling through to that
// composition rather than changing arithmetic. Route engagement is judged
// by the host-side dispatch counter (valid on any Vulkan device); the
// fused-route assertions only run when the capability probe shows the f16
// sentinel engaging, so software drivers skip them by name instead of
// testing the composition twice. The split-K route (test_sdpa_split.cpp) is the default for bf16 head width 128 decode on some parts, so
// every assertion here runs with it switched off: they judge the fused kernel.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

[[maybe_unused]] const int kPinFusedRoute = setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", "0", 1);

// Qwen2.5-0.5B decode attention shape.
constexpr int kHeads = 14;
constexpr int kKvHeads = 2;
constexpr int kKeys = 263;
constexpr int kCapacity = 320;
constexpr int kWidth = 64;
// std::sqrt is not a constant expression, so this cannot be constexpr under
// clang; it is read-only either way.
const float kScale = 1.0f / std::sqrt(float(kWidth));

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

std::vector<float> flat(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

void require_close(
    const std::vector<float>& got,
    const std::vector<float>& want,
    double tolerance,
    const std::string& what) {
  REQUIRE_EQ(got.size(), want.size());
  for (size_t index = 0; index < want.size(); ++index) {
    double diff = std::abs(static_cast<double>(got[index]) - want[index]);
    CHECK_MESSAGE(
        diff <= tolerance,
        what,
        " element ",
        index,
        ": got ",
        got[index],
        " want ",
        want[index]);
  }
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

// Strided KV-cache slices plus a fresh q, the exact decode layout mlx-lm
// hands the attention: q is contiguous, k and v are capacity-strided views.
struct CacheInputs {
  array q;
  array k;
  array v;

  CacheInputs(array q_, array k_, array v_)
      : q(std::move(q_)), k(std::move(k_)), v(std::move(v_)) {}
};

CacheInputs make_cache(Dtype dtype, Stream stream) {
  auto q_values = pattern(kHeads * kWidth, 11);
  auto k_values = pattern(kKvHeads * kCapacity * kWidth, 22);
  auto v_values = pattern(kKvHeads * kCapacity * kWidth, 33);
  array q = astype(
      array(q_values.begin(), Shape{1, kHeads, 1, kWidth}, float32),
      dtype,
      stream);
  array k_cache = astype(
      array(k_values.begin(), Shape{1, kKvHeads, kCapacity, kWidth}, float32),
      dtype,
      stream);
  array v_cache = astype(
      array(v_values.begin(), Shape{1, kKvHeads, kCapacity, kWidth}, float32),
      dtype,
      stream);
  array k = slice(
      k_cache, {0, 0, 0, 0}, {1, kKvHeads, kKeys, kWidth}, stream);
  array v = slice(
      v_cache, {0, 0, 0, 0}, {1, kKvHeads, kKeys, kWidth}, stream);
  q.eval();
  k.eval();
  v.eval();
  omarchy::get_command_encoder(stream).synchronize();
  return CacheInputs(std::move(q), std::move(k), std::move(v));
}

array sdpa_call(const CacheInputs& in, Stream stream) {
  return fast::scaled_dot_product_attention(
      in.q, in.k, in.v, kScale, -1, "", {}, std::nullopt, false, stream);
}

// The f32-score composition the fused route replaced, expressed with the
// same primitives: upcast, scale, scores matmul, softmax, probs matmul,
// downcast. GQA rides reshape shapes like the backend does.
array composition_reference(const CacheInputs& in, Stream stream) {
  int q_len = in.q.shape(2);
  array q32 = multiply(astype(in.q, float32, stream), array(kScale), stream);
  array k32 = astype(in.k, float32, stream);
  array v32 = astype(in.v, float32, stream);
  array qs = reshape(
      q32, Shape{1, kKvHeads, kHeads / kKvHeads, q_len, kWidth}, stream);
  array kt = swapaxes(
      reshape(k32, Shape{1, kKvHeads, 1, kKeys, kWidth}, stream),
      -1,
      -2,
      stream);
  array vs = reshape(v32, Shape{1, kKvHeads, 1, kKeys, kWidth}, stream);
  array scores = matmul(qs, kt, stream);
  array probs = softmax(scores, std::vector<int>{-1}, false, stream);
  array result = matmul(probs, vs, stream);
  return reshape(result, Shape{1, kHeads, q_len, kWidth}, stream);
}

bool bf16_route_ready(Stream stream) {
  // The composition-exact bf16 arm gates without subgroup requirements, so
  // it engages on any qualifying device - including llvmpipe, where the
  // bit-identity gate below is therefore exercised for real.
  CacheInputs bf16 = make_cache(bfloat16, stream);
  return dispatches_for([&] { return sdpa_call(bf16, stream); }, stream) == 1;
}

bool decode_route_ready(Stream stream) {
  // Sentinel: when the device qualifies, the f16 decode shape costs one
  // dispatch. Anything else means the fused route is refused here and the
  // fused-route assertions cannot be exercised on this device.
  CacheInputs f16 = make_cache(float16, stream);
  return dispatches_for([&] { return sdpa_call(f16, stream); }, stream) == 1;
}

} // namespace

TEST_CASE("fused bf16 decode SDPA is one dispatch and matches the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  bool fused_available = decode_route_ready(stream);
  if (!fused_available) {
    printf("Skipping fused-route assertions: decode route refuses on this "
           "device (composition agreement still exercised)\n");
  }

  CacheInputs bf16 = make_cache(bfloat16, stream);
  if (fused_available) {
    uint64_t dispatches =
        dispatches_for([&] { return sdpa_call(bf16, stream); }, stream);
    CHECK_EQ(dispatches, 1);
  }
  require_close(
      flat(sdpa_call(bf16, stream), stream),
      flat(composition_reference(bf16, stream), stream),
      0.01,
      "fused bf16 decode vs f32-score composition");
}

TEST_CASE("decode shapes the fused route must refuse fall through to the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // q_len=2 is not single-query decode: the fused route must refuse it and
  // the composition must still answer it correctly.
  auto q2_values = pattern(kHeads * 2 * kWidth, 44);
  CacheInputs kv = make_cache(bfloat16, stream);
  array q2 = astype(
      array(q2_values.begin(), Shape{1, kHeads, 2, kWidth}, float32),
      bfloat16,
      stream);
  q2.eval();
  omarchy::get_command_encoder(stream).synchronize();
  CacheInputs q2_inputs(q2, kv.k, kv.v);
  uint64_t dispatches = dispatches_for(
      [&] {
        return fast::scaled_dot_product_attention(
            q2, kv.k, kv.v, kScale, -1, "", {}, std::nullopt, false, stream);
      },
      stream);
  CHECK(dispatches > 1);
  require_close(
      flat(fast::scaled_dot_product_attention(
               q2, kv.k, kv.v, kScale, -1, "", {}, std::nullopt, false, stream),
           stream),
      flat(composition_reference(q2_inputs, stream), stream),
      0.01,
      "refused q_len=2 falls through to the composition");

  // An additive array mask rides mask_arr: the fused route takes no mask,
  // so this decode shape must also compose.
  auto mask_values = pattern(1 * kHeads * 1 * kKeys, 55);
  array mask = astype(
      array(mask_values.begin(), Shape{1, kHeads, 1, kKeys}, float32),
      bfloat16,
      stream);
  mask.eval();
  omarchy::get_command_encoder(stream).synchronize();
  uint64_t mask_dispatches = dispatches_for(
      [&] {
        return fast::scaled_dot_product_attention(
            kv.q, kv.k, kv.v, kScale, -1, "", mask, std::nullopt, false, stream);
      },
      stream);
  CHECK(mask_dispatches > 1);
  array masked_scores = multiply(
      astype(kv.q, float32, stream), array(kScale), stream);
  masked_scores = matmul(
      reshape(
          masked_scores,
          Shape{1, kKvHeads, kHeads / kKvHeads, 1, kWidth},
          stream),
      swapaxes(
          reshape(
              astype(kv.k, float32, stream),
              Shape{1, kKvHeads, 1, kKeys, kWidth},
              stream),
          -1,
          -2,
          stream),
      stream);
  array mask_ref = reshape(
      astype(mask, float32, stream),
      Shape{1, kKvHeads, kHeads / kKvHeads, 1, kKeys},
      stream);
  masked_scores = add(masked_scores, mask_ref, stream);
  array masked_out = matmul(
      softmax(masked_scores, std::vector<int>{-1}, false, stream),
      reshape(
          astype(kv.v, float32, stream),
          Shape{1, kKvHeads, 1, kKeys, kWidth},
          stream),
      stream);
  require_close(
      flat(fast::scaled_dot_product_attention(
               kv.q, kv.k, kv.v, kScale, -1, "", mask, std::nullopt, false, stream),
           stream),
      flat(reshape(masked_out, Shape{1, kHeads, 1, kWidth}, stream), stream),
      0.01,
      "refused additive-mask decode falls through to the composition");
}

namespace {

// Variable-context cache builder for the bit-identity gate: same decode
// layout as make_cache, any key count up to the capacity.
// composition_reference with the key count explicit: the fixed-shape
// helper above bakes kKeys into its reshapes.
array composition_reference_len(
    const CacheInputs& in,
    int keys,
    Stream stream) {
  int q_len = in.q.shape(2);
  array q32 = multiply(astype(in.q, float32, stream), array(kScale), stream);
  array k32 = astype(in.k, float32, stream);
  array v32 = astype(in.v, float32, stream);
  array qs = reshape(
      q32, Shape{1, kKvHeads, kHeads / kKvHeads, q_len, kWidth}, stream);
  array kt = swapaxes(
      reshape(k32, Shape{1, kKvHeads, 1, keys, kWidth}, stream), -1, -2,
      stream);
  array vs = reshape(v32, Shape{1, kKvHeads, 1, keys, kWidth}, stream);
  array scores = matmul(qs, kt, stream);
  array probs = softmax(scores, std::vector<int>{-1}, false, stream);
  array result = matmul(probs, vs, stream);
  // The real composition narrows to the output dtype through the RNE cast;
  // without this the reference carries f32 tails no bf16 route could store.
  return astype(
      reshape(result, Shape{1, kHeads, q_len, kWidth}, stream),
      bfloat16,
      stream);
}

CacheInputs make_cache_len(
    Dtype dtype,
    int keys,
    int capacity,
    Stream stream) {
  auto q_values = pattern(kHeads * kWidth, 11);
  auto k_values = pattern(kKvHeads * capacity * kWidth, 22);
  auto v_values = pattern(kKvHeads * capacity * kWidth, 33);
  array q = astype(
      array(q_values.begin(), Shape{1, kHeads, 1, kWidth}, float32),
      dtype,
      stream);
  array k_cache = astype(
      array(k_values.begin(), Shape{1, kKvHeads, capacity, kWidth}, float32),
      dtype,
      stream);
  array v_cache = astype(
      array(v_values.begin(), Shape{1, kKvHeads, capacity, kWidth}, float32),
      dtype,
      stream);
  array k = slice(
      k_cache, {0, 0, 0, 0}, {1, kKvHeads, keys, kWidth}, stream);
  array v = slice(
      v_cache, {0, 0, 0, 0}, {1, kKvHeads, keys, kWidth}, stream);
  q.eval();
  k.eval();
  v.eval();
  omarchy::get_command_encoder(stream).synchronize();
  return CacheInputs(std::move(q), std::move(k), std::move(v));
}

// The composition-exact contract is bit equality: the fused bf16 route and
// the f32-score composition must store the same bf16 words. Both sides are
// exact bf16 values widened to f32, so comparing the uint32 patterns is
// exact and catches sign-of-zero differences a numeric compare would miss.
void require_bit_identical(
    const array& got,
    const array& want,
    Stream stream) {
  auto got_bits = flat(got, stream);
  auto want_bits = flat(want, stream);
  REQUIRE_EQ(got_bits.size(), want_bits.size());
  for (size_t index = 0; index < want_bits.size(); ++index) {
    uint32_t a;
    uint32_t b;
    std::memcpy(&a, &got_bits[index], 4);
    std::memcpy(&b, &want_bits[index], 4);
    REQUIRE_MESSAGE(
        a == b,
        "bit mismatch at ",
        index,
        ": got ",
        got_bits[index],
        " want ",
        want_bits[index]);
  }
}

} // namespace

// The composition-exact bf16 arm must store the same words as the f32-score
// composition on every covered key count - one dispatch per call, bit-equal
// output - and must refuse past the shared-memory key bound by falling
// through to the composition it reproduces.
TEST_CASE("fused bf16 decode is bit-identical to the f32 composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  for (int keys : {1, 5, 16, 17, 64, 263, 320}) {
    CAPTURE(keys);
    CacheInputs in = make_cache_len(bfloat16, keys, 320, stream);
    if (bf16_route_ready(stream)) {
      uint64_t dispatches = dispatches_for(
          [&] { return sdpa_call(in, stream); }, stream);
      MESSAGE("keys ", keys, " dispatches ", dispatches);
      if (keys >= 256) {
        // Inside the arm's winning regime: one dispatch per call.
        CHECK_EQ(dispatches, 1);
      } else {
        // Below the measured 256-key crossover the composition is faster;
        // the perf gate routes there and both sides are bit-identical.
        CHECK(dispatches > 1);
      }
    }
    require_bit_identical(
        sdpa_call(in, stream), composition_reference_len(in, keys, stream), stream);
  }

  // Past the bf16 arm's shared-memory key bound the route must refuse and
  // the composition answers - the words are identical either way.
  CAPTURE(2100);
  CacheInputs long_cache = make_cache_len(bfloat16, 2100, 2100, stream);
  if (bf16_route_ready(stream)) {
    uint64_t dispatches = dispatches_for(
        [&] { return sdpa_call(long_cache, stream); }, stream);
    CHECK(dispatches > 1);
  }
  require_bit_identical(
      sdpa_call(long_cache, stream),
      composition_reference_len(long_cache, 2100, stream),
      stream);
}

namespace {

// Qwen3-TTS talker decode shape: head_dim 128, GQA 16 query heads over 8
// kv heads, strided capacity-backed KV views. The hd128 gap this file's
// route closes (SpeechOutputFast profile: every TTS and Qwen3.x chat
// decode attention fell back to the ~10-dispatch composition).
constexpr int kHd = 128;
constexpr int kHdHeads = 16;
constexpr int kHdKvHeads = 8;
const float kHdScale = 1.0f / std::sqrt(float(kHd));

struct HdCacheInputs {
  array q;
  array k;
  array v;
};

array hd_pattern_values(int count, uint32_t seed) {
  std::vector<float> values;
  values.reserve(count);
  uint32_t state = seed;
  for (int index = 0; index < count; ++index) {
    state = state * 1664525u + 1013904223u;
    values.push_back(
        static_cast<float>(static_cast<double>(state % 20000u) / 10000.0) -
        1.0f);
  }
  return array(values.begin(), Shape{count}, float32);
}

HdCacheInputs make_hd_cache(Dtype dtype, int keys, int capacity, Stream stream) {
  array q = astype(
      hd_pattern_values(kHdHeads * kHd, 11),
      dtype,
      stream);
  q = reshape(q, Shape{1, kHdHeads, 1, kHd}, stream);
  array k_cache = astype(
      hd_pattern_values(kHdKvHeads * capacity * kHd, 22), dtype, stream);
  k_cache = reshape(k_cache, Shape{1, kHdKvHeads, capacity, kHd}, stream);
  array v_cache = astype(
      hd_pattern_values(kHdKvHeads * capacity * kHd, 33), dtype, stream);
  v_cache = reshape(v_cache, Shape{1, kHdKvHeads, capacity, kHd}, stream);
  array k = slice(
      k_cache, {0, 0, 0, 0}, {1, kHdKvHeads, keys, kHd}, stream);
  array v = slice(
      v_cache, {0, 0, 0, 0}, {1, kHdKvHeads, keys, kHd}, stream);
  q.eval();
  k.eval();
  v.eval();
  omarchy::get_command_encoder(stream).synchronize();
  return HdCacheInputs{std::move(q), std::move(k), std::move(v)};
}

array hd_sdpa(const HdCacheInputs& in, Stream stream) {
  return fast::scaled_dot_product_attention(
      in.q, in.k, in.v, kHdScale, -1, "", {}, std::nullopt, false, stream);
}

// The f32-score composition, narrowed like the real route. The head width
// comes from the inputs, so the uncompiled-width refusal case (head_dim
// 100) composes at its own width instead of reshaping into 128.
array hd_composition(const HdCacheInputs& in, int keys, Stream stream) {
  const int width = in.q.shape(3);
  array q32 = multiply(astype(in.q, float32, stream), array(kHdScale), stream);
  array k32 = astype(in.k, float32, stream);
  array v32 = astype(in.v, float32, stream);
  array qs = reshape(
      q32, Shape{1, kHdKvHeads, kHdHeads / kHdKvHeads, 1, width}, stream);
  array kt = swapaxes(
      reshape(k32, Shape{1, kHdKvHeads, 1, keys, width}, stream), -1, -2,
      stream);
  array vs = reshape(v32, Shape{1, kHdKvHeads, 1, keys, width}, stream);
  array scores = matmul(qs, kt, stream);
  array probs = softmax(scores, std::vector<int>{-1}, false, stream);
  array result = matmul(probs, vs, stream);
  return astype(
      reshape(result, Shape{1, kHdHeads, 1, width}, stream),
      in.q.dtype(),
      stream);
}

void require_hd_bit_identical(
    const array& got,
    const array& want,
    Stream stream) {
  auto got_bits = flat(got, stream);
  auto want_bits = flat(want, stream);
  REQUIRE_EQ(got_bits.size(), want_bits.size());
  for (size_t index = 0; index < want_bits.size(); ++index) {
    uint32_t a;
    uint32_t b;
    std::memcpy(&a, &got_bits[index], 4);
    std::memcpy(&b, &want_bits[index], 4);
    REQUIRE_MESSAGE(
        a == b,
        "bit mismatch at ",
        index,
        ": got ",
        got_bits[index],
        " want ",
        want_bits[index]);
  }
}

bool hd_route_ready(Stream stream, Dtype dtype = bfloat16) {
  HdCacheInputs probe = make_hd_cache(dtype, 93, 128, stream);
  return dispatches_for([&] { return hd_sdpa(probe, stream); }, stream) == 1;
}

} // namespace

// Keep the engaged/refused key boundaries in sync with kDecodeBf16Windows
// in overlay/mlx/backend/omarchy/primitives.cpp: {64, 256, 2048},
// {128, 1, 7168}, {256, 12, 7168} (hd128 row measured on the M2 Max,
// 2026-10-01). Bitwise identity holds at every k either way.
TEST_CASE("fused hd128 bf16 decode is bit-identical to the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  bool fused_available = hd_route_ready(stream);
  if (!fused_available) {
    printf("Skipping hd128 fused-route assertions: route refuses on this "
           "device (composition agreement still exercised)\n");
  }
  for (int keys : {1, 5, 12, 34, 93, 263, 512, 2100}) {
    CAPTURE(keys);
    HdCacheInputs in = make_hd_cache(bfloat16, keys, keys < 512 ? 512 : keys, stream);
    if (fused_available) {
      // The hd128 row engages from the first key: one dispatch per call.
      uint64_t dispatches =
          dispatches_for([&] { return hd_sdpa(in, stream); }, stream);
      CHECK_EQ(dispatches, 1);
    }
    require_hd_bit_identical(hd_sdpa(in, stream), hd_composition(in, keys, stream), stream);
  }

  // Past the 7168-key shared-memory stream bound the hd128 route must
  // refuse and the composition answers - identical words either way.
  HdCacheInputs long_cache = make_hd_cache(bfloat16, 7200, 7200, stream);
  if (fused_available) {
    uint64_t dispatches =
        dispatches_for([&] { return hd_sdpa(long_cache, stream); }, stream);
    CHECK(dispatches > 1);
  }
  require_hd_bit_identical(
      hd_sdpa(long_cache, stream), hd_composition(long_cache, 7200, stream), stream);
}

// Batched decode (an mlx-lm BatchKVCache step: q from a [B, 1, H, D]
// projection transposed to [B, H, 1, D], capacity-strided K/V per row).
// Workgroup z walks the batch, so a B=4 call is still one dispatch and
// each row is bit-identical to that row decoded alone (before, B > 1 ran
// the ~10-dispatch composition). hd128 and hd256 (Qwen3.8's full-attention
// width: 8 q / 2 kv heads), keys inside both windows. Keep in sync with the
// MLX_OMARCHY_SDPA_DECODE_BATCH gate in primitives.cpp.
TEST_CASE("batched bf16 decode is one dispatch and per-row bit-identical") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!hd_route_ready(stream)) {
    printf("Skipping batched decode: route refuses on this device\n");
    return;
  }
  constexpr int kBatch = 4;
  constexpr int kCapacity = 320;
  struct Width {
    int hd;
    int heads;
    int kv_heads;
  };
  for (Width w : {Width{128, kHdHeads, kHdKvHeads}, Width{256, 8, 2}}) {
    const float scale = 1.0f / std::sqrt(float(w.hd));
    auto sdpa = [&](const HdCacheInputs& in) {
      return fast::scaled_dot_product_attention(
          in.q, in.k, in.v, scale, -1, "", {}, std::nullopt, false, stream);
    };
    for (int keys : {37, 263}) {
      CAPTURE(w.hd);
      CAPTURE(keys);
      array q = astype(
          hd_pattern_values(kBatch * w.heads * w.hd, 44), bfloat16, stream);
      q = transpose(
          reshape(q, Shape{kBatch, 1, w.heads, w.hd}, stream), {0, 2, 1, 3},
          stream);
      auto cache = [&](uint32_t seed) {
        array c = astype(
            hd_pattern_values(kBatch * w.kv_heads * kCapacity * w.hd, seed),
            bfloat16, stream);
        c = reshape(c, Shape{kBatch, w.kv_heads, kCapacity, w.hd}, stream);
        return slice(
            c, {0, 0, 0, 0}, {kBatch, w.kv_heads, keys, w.hd}, stream);
      };
      HdCacheInputs batched{q, cache(55), cache(66)};
      batched.q.eval();
      batched.k.eval();
      batched.v.eval();
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_EQ(dispatches_for([&] { return sdpa(batched); }, stream), 1);
      array out = sdpa(batched);
      for (int b = 0; b < kBatch; ++b) {
        CAPTURE(b);
        auto row = [&](const array& x) {
          Shape stop = x.shape();
          stop[0] = b + 1;
          return slice(x, {b, 0, 0, 0}, stop, stream);
        };
        HdCacheInputs one{row(batched.q), row(batched.k), row(batched.v)};
        require_hd_bit_identical(row(out), sdpa(one), stream);
      }
      // The switch is read per call: =0 in this process sends the same
      // batch back to the composition, which the bf16 arm reproduces bit
      // for bit.
      setenv("MLX_OMARCHY_SDPA_DECODE_BATCH", "0", 1);
      CHECK_GT(dispatches_for([&] { return sdpa(batched); }, stream), 1);
      array composed = sdpa(batched);
      unsetenv("MLX_OMARCHY_SDPA_DECODE_BATCH");
      require_hd_bit_identical(out, composed, stream);
    }
  }
}

TEST_CASE("masked batch-2 BF16 decode keeps the composed score semantics") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!hd_route_ready(stream) ||
      omarchy::get_command_encoder(stream).device().compute().binding_limit() < 5) {
    printf("Skipping: masked batch-2 BF16 decode route refuses on this device\n");
    return;
  }
  constexpr int keys = 263;
  auto in = make_hd_cache(bfloat16, keys, 320, stream);
  auto two_rows = [&](const array& a) {
    return concatenate({a, a}, 0, stream);
  };
  auto q = two_rows(in.q);
  auto k = two_rows(in.k);
  auto v = two_rows(in.v);
  const auto allowed = greater_equal(arange(keys, stream), array{17}, stream);
  auto mask = reshape(
      concatenate({allowed, zeros({keys}, bool_, stream)}, 0, stream),
      {2, 1, 1, keys}, stream);
  auto additive = where(
      mask, array(0.0f, bfloat16), array(-0x1.fep127f, bfloat16), stream);
  // Sliced, head-varying, key-strided mask: distinct non-zero offset, batch,
  // head, and key strides so swapped push constants or a dropped add fail.
  constexpr int strided_cols = keys * 2 + 5;
  auto strided_storage = reshape(
      astype(hd_pattern_values(2 * kHdHeads * strided_cols, 77), bfloat16, stream),
      {2, kHdHeads, 1, strided_cols}, stream);
  auto strided_mask = slice(
      strided_storage, {0, 0, 0, 3}, {2, kHdHeads, 1, 3 + keys * 2},
      {1, 1, 1, 2}, stream);
  q.eval();
  k.eval();
  v.eval();
  mask.eval();
  additive.eval();
  strided_mask.eval();
  omarchy::get_command_encoder(stream).synchronize();
  auto sdpa = [&](const array& m) {
    return fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(128.0f), -1, "", m, std::nullopt, false, stream);
  };
  setenv("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK", "0", 1);
  const auto composed_dispatches = dispatches_for([&] { return sdpa(mask); }, stream);
  auto composed = sdpa(mask);
  composed.eval();
  auto composed_strided = sdpa(strided_mask);
  composed_strided.eval();
  setenv("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK", "1", 1);
  const auto dispatches = dispatches_for([&] { return sdpa(additive); }, stream);
  const auto strided_dispatches = dispatches_for([&] { return sdpa(strided_mask); }, stream);
  const auto bool_dispatches = dispatches_for([&] { return sdpa(mask); }, stream);
  auto fused = sdpa(mask);
  fused.eval();
  auto fused_strided = sdpa(strided_mask);
  fused_strided.eval();
  unsetenv("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK");
  CHECK_EQ(dispatches, 1);
  CHECK_EQ(strided_dispatches, 1);
  CHECK_LT(bool_dispatches, composed_dispatches);
  require_hd_bit_identical(fused, composed, stream);
  require_hd_bit_identical(fused_strided, composed_strided, stream);
}

TEST_CASE("masked batch-8 BF16 decode keeps the composed score semantics") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (!hd_route_ready(stream) ||
      omarchy::get_command_encoder(stream).device().compute().binding_limit() < 5) {
    printf("Skipping: masked batch-8 BF16 decode route refuses on this device\n");
    return;
  }
  constexpr int keys = 263;
  auto in = make_hd_cache(bfloat16, keys, 320, stream);
  auto eight_rows = [&](const array& a) {
    return concatenate({a, a, a, a, a, a, a, a}, 0, stream);
  };
  auto q = eight_rows(in.q);
  auto k = eight_rows(in.k);
  auto v = eight_rows(in.v);
  // mlx_lm's batched left-padding mask: per-row cut points, broadcast over
  // heads and the query axis -> [8, 1, 1, keys] bool.
  auto r = broadcast_to(
      reshape(arange(keys, stream), {1, 1, 1, keys}, stream),
      {8, 1, 1, keys}, stream);
  auto cut = broadcast_to(
      reshape(
          array({0, 7, 17, 31, 63, 100, 128, 200}, int32),
          {8, 1, 1, 1}, stream),
      {8, 1, 1, keys}, stream);
  auto mask = greater_equal(r, cut, stream);
  auto additive = where(
      mask, array(0.0f, bfloat16), array(-0x1.fep127f, bfloat16), stream);
  q.eval();
  k.eval();
  v.eval();
  mask.eval();
  additive.eval();
  omarchy::get_command_encoder(stream).synchronize();
  auto sdpa = [&](const array& m) {
    return fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(128.0f), -1, "", m, std::nullopt, false, stream);
  };
  setenv("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK", "0", 1);
  const auto composed_dispatches = dispatches_for([&] { return sdpa(mask); }, stream);
  auto composed = sdpa(mask);
  composed.eval();
  auto composed_add = sdpa(additive);
  composed_add.eval();
  setenv("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK", "1", 1);
  const auto dispatches = dispatches_for([&] { return sdpa(additive); }, stream);
  const auto bool_dispatches = dispatches_for([&] { return sdpa(mask); }, stream);
  auto fused = sdpa(mask);
  fused.eval();
  auto fused_add = sdpa(additive);
  fused_add.eval();
  unsetenv("MLX_OMARCHY_SDPA_DECODE_BOOL_MASK");
  CHECK_EQ(dispatches, 1);
  CHECK_LT(bool_dispatches, composed_dispatches);
  require_hd_bit_identical(fused, composed, stream);
  require_hd_bit_identical(fused_add, composed_add, stream);
  // The cross-eval additive-mask memo lets a second sdpa call on the same
  // bool-mask buffer (mlx_lm batched decode hands one mask to every layer)
  // skip the conversion dispatches entirely: only the fused kernel runs.
  const auto memo_dispatches =
      dispatches_for([&] { return sdpa(mask); }, stream);
  CHECK_EQ(memo_dispatches, 1);
  auto memo = sdpa(mask);
  memo.eval();
  require_hd_bit_identical(memo, composed, stream);
}

TEST_CASE("fused hd128 f16 decode is one dispatch and matches the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The f16 arm is gated on the device (32-wide subgroups with basic,
  // arithmetic and shuffle operations, a 1024-lane workgroup, the shared
  // stream); a device below the gate composes. Probe the route like the
  // bf16 case so the dispatch-count assertions only run where it engages.
  const bool fused_available = hd_route_ready(stream, float16);
  if (!fused_available) {
    printf("Skipping hd128 f16 fused-route assertions: route refuses on "
           "this device (composition agreement still exercised)\n");
  }
  HdCacheInputs in = make_hd_cache(float16, 263, 320, stream);
  if (fused_available) {
    CHECK_EQ(dispatches_for([&] { return hd_sdpa(in, stream); }, stream), 1);
  }
  require_close(
      flat(hd_sdpa(in, stream), stream),
      flat(hd_composition(in, 263, stream), stream),
      0.01,
      "fused hd128 f16 decode vs f32-score composition");

  // Past the one-pass crossover the native-shape two-pass pair answers:
  // two dispatches, same composition agreement. G15S without a cooperative
  // matrix keeps the three-dispatch composition from 1024 keys up unless
  // MLX_OMARCHY_SDPA_F16_NO_COOPMAT overrides it.
  HdCacheInputs long_in = make_hd_cache(float16, 1100, 1100, stream);
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  const char* no_coopmat_env = std::getenv("MLX_OMARCHY_SDPA_F16_NO_COOPMAT");
  const bool no_coopmat_forced = no_coopmat_env != nullptr &&
      no_coopmat_env[0] != '\0' && std::strcmp(no_coopmat_env, "0") != 0;
  const bool g15s_one_pass_only = !caps.cooperative_matrix_f32_8 &&
      caps.device_name.find("G15S") != std::string::npos &&
      !no_coopmat_forced;
  if (fused_available) {
    CHECK_EQ(
        dispatches_for([&] { return hd_sdpa(long_in, stream); }, stream),
        g15s_one_pass_only ? uint64_t{3} : uint64_t{2});
  }
  require_close(
      flat(hd_sdpa(long_in, stream), stream),
      flat(hd_composition(long_in, 1100, stream), stream),
      0.01,
      "fused hd128 f16 two-pass vs f32-score composition");
}

TEST_CASE("native f16 two-pass transpose keeps every output component") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (caps.device_name.find("llvmpipe") != std::string::npos ||
      (!caps.cooperative_matrix_f32_8 &&
       !omarchy::sdpa_decode_f16_without_coopmat_part(caps.device_name, 1024)) ||
      !decode_route_ready(stream)) {
    printf("Skipping: native f16 two-pass decode is not admitted\n");
    return;
  }

  constexpr int heads = 4, kv_heads = 2;
  for (int width : {64, 128}) {
    for (int keys : {1024, 1025}) {
      CAPTURE(width);
      CAPTURE(keys);
      auto q = zeros({1, heads, 1, width}, float16, stream);
      auto k = zeros({1, kv_heads, keys, width}, float16, stream);
      // Uniform scores and a different dyadic value for each KV head and
      // component: swapping any row, lane or pair changes the output.
      auto component = [](int kv_head, int column) {
        return (kv_head * 128 + column - 63) / 128.0f;
      };
      std::vector<float> values(kv_heads * keys * width);
      for (int h = 0; h < kv_heads; ++h) {
        for (int t = 0; t < keys; ++t) {
          for (int c = 0; c < width; ++c) {
            values[(h * keys + t) * width + c] = component(h, c);
          }
        }
      }
      auto v = astype(
          array(values.data(), {1, kv_heads, keys, width}), float16, stream);
      q.eval();
      k.eval();
      v.eval();
      omarchy::get_command_encoder(stream).synchronize();
      auto run = [&] {
        return fast::scaled_dot_product_attention(
            q, k, v, 1.0f, -1, "", {}, std::nullopt, false, stream);
      };
      REQUIRE_EQ(dispatches_for(run, stream), 2u);
      auto output = flat(run(), stream);
      REQUIRE_EQ(output.size(), static_cast<size_t>(heads * width));
      for (int h = 0; h < heads; ++h) {
        for (int c = 0; c < width; ++c) {
          CHECK_EQ(output[h * width + c], component(h / (heads / kv_heads), c));
        }
      }
    }
  }
}

TEST_CASE("G15S f16 decode stays on one-pass below 1024 keys and avoids two-pass overflow") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(stream).device().capabilities();
  if (caps.device_name.find("G15S") == std::string::npos ||
      caps.cooperative_matrix_f32_8) {
    printf("Skipping: G15S f16 two-pass overflow check requires G15S without "
           "cooperative matrix\n");
    return;
  }

  struct EnvGuard {
    const char* name;
    bool had_value = false;
    std::string value;
    explicit EnvGuard(const char* n) : name(n) {
      if (const char* current = std::getenv(name)) {
        had_value = true;
        value = current;
      }
    }
    ~EnvGuard() {
      if (had_value) {
        setenv(name, value.c_str(), 1);
      } else {
        unsetenv(name);
      }
    }
  } guard("MLX_OMARCHY_SDPA_F16_NO_COOPMAT");
  unsetenv("MLX_OMARCHY_SDPA_F16_NO_COOPMAT");

  constexpr float kFill = 8192.0f;
  array q = zeros({1, kHdHeads, 1, kHd}, float16, stream);
  q.eval();
  omarchy::get_command_encoder(stream).synchronize();

  for (int keys : {1023, 1024, 4096, 8192}) {
    CAPTURE(keys);
    array k = zeros({1, kHdKvHeads, keys, kHd}, float16, stream);
    array v = full({1, kHdKvHeads, keys, kHd}, kFill, float16, stream);
    k.eval();
    v.eval();
    omarchy::get_command_encoder(stream).synchronize();

    auto run = [&] {
      return fast::scaled_dot_product_attention(
          q, k, v, kHdScale, -1, "", {}, std::nullopt, false, stream);
    };
    const uint64_t expected_dispatches =
        keys < 1024 ? uint64_t{1} : uint64_t{3};
    CHECK_EQ(dispatches_for(run, stream), expected_dispatches);

    const std::vector<float> got = flat(run(), stream);
    REQUIRE_EQ(got.size(), static_cast<size_t>(kHdHeads * kHd));
    size_t bad = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      if (!std::isfinite(got[i]) || got[i] != kFill) {
        if (bad == 0) {
          first_bad = i;
        }
        ++bad;
      }
    }
    CHECK_MESSAGE(
        bad == 0,
        "keys ",
        keys,
        ": ",
        bad,
        " of ",
        got.size(),
        " elements != ",
        kFill,
        " (first at ",
        first_bad,
        ": got ",
        got[first_bad],
        ")");
  }
}

TEST_CASE("hd128 decode shapes without a compiled width keep the composition") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // head_dim 100 is no multiple of 32: no compiled blob, the gate refuses,
  // and the composition answers within tolerance.
  auto q_values = pattern(kHdHeads * 100, 11);
  array q = astype(
      array(q_values.begin(), Shape{1, kHdHeads, 1, 100}, float32),
      bfloat16,
      stream);
  array k_cache = astype(
      array(pattern(kHdKvHeads * 320 * 100, 22).begin(),
            Shape{1, kHdKvHeads, 320, 100},
            float32),
      bfloat16,
      stream);
  array v_cache = astype(
      array(pattern(kHdKvHeads * 320 * 100, 33).begin(),
            Shape{1, kHdKvHeads, 320, 100},
            float32),
      bfloat16,
      stream);
  array k = slice(k_cache, {0, 0, 0, 0}, {1, kHdKvHeads, 93, 100}, stream);
  array v = slice(v_cache, {0, 0, 0, 0}, {1, kHdKvHeads, 93, 100}, stream);
  q.eval();
  k.eval();
  v.eval();
  omarchy::get_command_encoder(stream).synchronize();
  HdCacheInputs in{std::move(q), std::move(k), std::move(v)};
  uint64_t dispatches = dispatches_for([&] { return hd_sdpa(in, stream); }, stream);
  CHECK(dispatches > 1);
  require_close(
      flat(hd_sdpa(in, stream), stream),
      flat(hd_composition(in, 93, stream), stream),
      0.01,
      "head_dim 100 falls through to the composition");
}

namespace {

// Deterministic uint32 words for the packed tile buffers: any bit
// pattern is a legal nibble stream, so the packed buffers stay valid
// while exercising the full code range.
std::vector<uint32_t> pack_words(size_t count, uint32_t seed) {
  std::vector<uint32_t> values(count);
  uint32_t state = seed;
  for (auto& value : values) {
    state = state * 1664525u + 1013904223u;
    value = state;
  }
  return values;
}

} // namespace

// The fused KVarN K4V2 decode SDPA (SdpaDecodeKvarnK4V2Sg{8,16,32}BF16Hd128):
// every admitted workgroup variant must agree with the composed fallback
// (unpack + dense SDPA in the Hadamard frame) on packed-only,
// residual-only and mixed inputs, including the tile=8 boundary. Each
// variant is pinned with MLX_OMARCHY_KVARN_SDPA_SG and required to cost
// one dispatch, so a silent fallback cannot pass as kernel coverage.
TEST_CASE("fused kvarn k4v2 decode sdpa matches the composed fallback per workgroup variant") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  constexpr int kKd = 128;
  constexpr int kKKv = 2;
  constexpr int kKH = 4;
  const float kKScale = 0.088f;
  // bf16 output granularity plus the online-softmax fold order against
  // the fp32 composed fallback.
  const double kKTol = 0.02;

  // Inputs are materialized on the CPU backend and uploaded, so a
  // software Vulkan stack with broken cast kernels cannot poison the
  // operand buffers the kernel under test reads.
  auto f16v = [&](std::vector<float>& vals, Shape s) {
    return astype(array(vals.data(), s, float32), float16, Device::cpu);
  };
  auto bf16v = [&](std::vector<float>& vals, Shape s) {
    return astype(array(vals.data(), s, float32), bfloat16, Device::cpu);
  };
  auto u32v = [&](std::vector<uint32_t>& vals, Shape s) {
    return array(vals.data(), s, uint32);
  };

  struct Case {
    int tiles;
    int res;
    int tile;
    const char* name;
  };
  const Case cases[] = {
      {3, 24, 64, "mixed packed+residual"},
      {3, 0, 64, "packed only"},
      {0, 40, 64, "residual only"},
      {2, 8, 8, "tile=8 boundary"},
      {0, 1, 64, "single residual"},
      {1, 0, 8, "single packed tile"},
  };

  for (const Case& c : cases) {
    const int rows = c.tiles * kKKv;
    auto q_v = pattern(kKH * kKd, 5);
    auto kq_v = pack_words(
        static_cast<size_t>(rows) * kKd * (c.tile / 8), 11);
    auto ksc_v = pattern(static_cast<size_t>(rows) * kKd, 22);
    auto kzp_v = pattern(static_cast<size_t>(rows) * kKd, 33);
    auto ksr_v = pattern(static_cast<size_t>(rows) * c.tile, 44);
    auto vq_v = pack_words(
        static_cast<size_t>(rows) * c.tile * (kKd / 16), 55);
    auto vsr_v = pattern(static_cast<size_t>(rows) * c.tile, 66);
    auto vzp_v = pattern(static_cast<size_t>(rows) * c.tile, 77);
    auto vsc_v = pattern(static_cast<size_t>(rows) * kKd, 88);
    auto kr_v = pattern(static_cast<size_t>(kKKv) * c.res * kKd, 99);
    auto vr_v = pattern(static_cast<size_t>(kKKv) * c.res * kKd, 111);

    array q = bf16v(q_v, Shape{1, kKH, 1, kKd});
    array k_q = u32v(kq_v, Shape{rows, kKd, c.tile / 8});
    array k_scol = f16v(ksc_v, Shape{rows, kKd});
    array k_zp = f16v(kzp_v, Shape{rows, kKd});
    array k_srow = f16v(ksr_v, Shape{rows, c.tile});
    array v_q = u32v(vq_v, Shape{rows, c.tile, kKd / 16});
    array v_srow = f16v(vsr_v, Shape{rows, c.tile});
    array v_zp = f16v(vzp_v, Shape{rows, c.tile});
    array v_scol = f16v(vsc_v, Shape{rows, kKd});
    array k_res = bf16v(kr_v, Shape{1, kKKv, c.res, kKd});
    array v_res = bf16v(vr_v, Shape{1, kKKv, c.res, kKd});

    auto call = [&] {
      return fast::kvarn_sdpa_decode(
          q,
          k_q,
          k_scol,
          k_zp,
          k_srow,
          v_q,
          v_srow,
          v_zp,
          v_scol,
          k_res,
          v_res,
          kKScale,
          c.tile,
          stream);
    };
    auto call_cpu = [&] {
      return fast::kvarn_sdpa_decode(
          q,
          k_q,
          k_scol,
          k_zp,
          k_srow,
          v_q,
          v_srow,
          v_zp,
          v_scol,
          k_res,
          v_res,
          kKScale,
          c.tile,
          Device::cpu);
    };

    // The fused route must engage on this device; where the driver
    // cannot run it (llvmpipe's 32-lane subgroup reductions cover only
    // the aligned 16-lane half) the check skips on use_fallback before
    // any GPU-stream eval, because the composed fallback itself is not
    // safe to execute on the software rasterizer.
    if (fast::KvarnSdpaDecode::use_fallback(stream) ||
        dispatches_for(call, stream) != 1) {
      printf(
          "Skipping: fused kvarn sdpa route refused by this device\n");
      return;
    }

    // Composed-fallback reference evaluated on the CPU backend: the
    // composed ops are ground truth there, so a software Vulkan stack
    // with broken shift or SDPA kernels cannot poison the reference.
    auto flat_cpu = [&](const array& value) {
      array f32 = astype(value, float32, Device::cpu);
      f32.eval();
      const float* data = f32.data<float>();
      return std::vector<float>(data, data + f32.size());
    };
    const std::vector<float> ref = flat_cpu(call_cpu());

    for (const char* sg : {"8", "16", "32"}) {
      setenv("MLX_OMARCHY_KVARN_SDPA_SG", sg, 1);
      uint64_t dispatches = dispatches_for(call, stream);
      CHECK_MESSAGE(
          dispatches == 1,
          "sg=",
          sg,
          " ",
          c.name,
          " must stay one dispatch (got ",
          dispatches,
          ")");
      // The kernel writes the bf16 output on this device; the cast back
      // to f32 for comparison runs on CPU for the same reason as ref.
      require_close(
          flat_cpu(call()),
          ref,
          kKTol,
          std::string("sg=") + sg + " " + c.name);
    }
    unsetenv("MLX_OMARCHY_KVARN_SDPA_SG");
  }
}
