// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Split-K bf16 single-query decode SDPA (sdpa_decode_split_p1.comp + sdpa_decode_split_p2.comp, routed by MLX_OMARCHY_SDPA_DECODE_SPLIT=1 and by default on the
// parts of omarchy::sdpa_split_min_keys). The route
// computes in float32 in a different order from the fused kernel, so it is gated against a float64 reference, not against the fused kernel's bits:
// the maximum error of the split route against float64 must be no larger than the fused route's maximum error plus two half steps of the largest
// reference value (one bf16 rounding step, ref * 2^-8), the mean error no larger than the fused mean plus a quarter of that half step pair, and
// the maximum error at most three steps; it must be exactly two dispatches; and shapes it does not cover must keep their previous dispatch count
// and bits. A one-hot value pattern with uniform scores makes a dropped or doubled key visible. The route assertions run only when the device has
// 32-lane subgroup arithmetic (the guard of the route); otherwise the cases print Skipping.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/env.h"
#include "mlx/backend/omarchy/sdpa_split_share_select.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/ops.h"
#include "mlx/transforms.h"
#include "mlx/stream.h"

using namespace mlx::core;

namespace {

// Policy helpers cache getenv for one eval. A direct host assertion has
// no graph eval between overrides, so advance this thread's epoch here.
void set_policy_override(const char* name, const char* value = nullptr) {
  int result = value ? setenv(name, value, 1) : unsetenv(name);
  REQUIRE(result == 0);
  omarchy::env_note_eval();
}

bool compute_available() {
  if (!gpu::is_available()) {
    printf("Skipping: no qualifying Vulkan device\n");
    return false;
  }
  return true;
}

bool split_device_ready() {
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  return (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      caps.max_compute_work_group_invocations >= 128u &&
      caps.max_compute_work_group_size[0] >= 128u && (caps.subgroup_operations & need) == need;
}

// Exact mirror of the one-dispatch gate's device clauses in
// primitives.cpp (issue omarchy-mlx#985): the kernel's SPIR-V declares
// Int16 and StorageBuffer16BitAccess, so a part without them declines.
bool onedisp_device_ready() {
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  return caps.subgroup_size == 32u && caps.max_compute_work_group_invocations >= 32u &&
      caps.max_compute_work_group_size[0] >= 32u && (caps.subgroup_operations & need) == need &&
      caps.shader_int16 && caps.storage_buffer_16bit_access;
}

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

uint64_t dispatches() {
  return omarchy::trace::counters().vk_compute_dispatches.load();
}

// Mirrors the fused split+apply gate inside the convres split path in
// primitives.cpp: at decode sizes (B*L <= 64, >= 9 bindings) the split
// route collapses split+apply into a single dispatch by default, except on
// G13C; MLX_OMARCHY_INKLING_CONVRES_FUSED=0/1 forces either form.
bool convres_apply_fused(int64_t bl) {
  const char* env = std::getenv("MLX_OMARCHY_INKLING_CONVRES_FUSED");
  const bool on = env != nullptr && *env != '\0'
      ? std::strcmp(env, "0") != 0
      : omarchy::device(0).capabilities().device_name.find("G13C") == std::string::npos;
  return on && bl <= 64 &&
      omarchy::device(0).compute().binding_limit() >= 9u;
}

uint32_t split_binding_limit(const Stream& stream) {
  return omarchy::get_command_encoder(stream).device().compute().binding_limit();
}

std::vector<float> pattern(size_t count, uint32_t seed, float amplitude) {
  std::vector<float> values;
  values.reserve(count);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state = state * 1664525u + 1013904223u;
    values.push_back(amplitude * (static_cast<float>(state % 20000u) / 10000.0f - 1.0f));
  }
  return values;
}

// A bf16 device array from float values, and the stored (rounded) values.
struct Stored {
  array x;
  std::vector<float> values;
};

Stored make_bf16(const std::vector<float>& host, Shape shape, const Stream& stream) {
  array f(host.data(), shape, float32);
  array b = astype(f, bfloat16, stream);
  b.eval();
  array back = astype(b, float32, stream);
  back.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* p = back.data<float>();
  return {b, std::vector<float>(p, p + back.size())};
}

std::vector<float> flat(const array& value, const Stream& stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* p = copy.data<float>();
  return std::vector<float>(p, p + copy.size());
}

// float64 reference of single-query attention over the stored values.
std::vector<double> reference(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    int heads, int kv_heads, int keys, int capacity, int key_start, int width, double scale) {
  std::vector<double> out(static_cast<size_t>(heads) * width);
  int group = heads / kv_heads;
  for (int h = 0; h < heads; ++h) {
    int kvh = h / group;
    std::vector<double> s(keys);
    double mx = -1e300;
    for (int j = 0; j < keys; ++j) {
      double dot = 0.0;
      const float* kr = &k[(static_cast<size_t>(kvh) * capacity + key_start + j) * width];
      for (int d = 0; d < width; ++d) {
        dot += static_cast<double>(q[static_cast<size_t>(h) * width + d]) * kr[d];
      }
      s[j] = dot * scale;
      mx = std::max(mx, s[j]);
    }
    double sum = 0.0;
    for (int j = 0; j < keys; ++j) {
      s[j] = std::exp(s[j] - mx);
      sum += s[j];
    }
    for (int d = 0; d < width; ++d) {
      double acc = 0.0;
      for (int j = 0; j < keys; ++j) {
        acc += s[j] * v[(static_cast<size_t>(kvh) * capacity + key_start + j) * width + d];
      }
      out[static_cast<size_t>(h) * width + d] = acc / sum;
    }
  }
  return out;
}

struct Run {
  std::vector<float> out;
  uint64_t launched;
};

Run run_attention(
    const array& q, const array& k, const array& v, float scale, const char* split, const Stream& stream) {
  setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", split, 1);
  uint64_t before = dispatches();
  array r = fast::scaled_dot_product_attention(q, k, v, scale, -1, "", {}, std::nullopt, false, stream);
  r.eval();
  omarchy::get_command_encoder(stream).synchronize();
  uint64_t launched = dispatches() - before;
  return {flat(r, stream), launched};
}

struct Errors {
  double mean;
  double max;
};

Errors error_against(const std::vector<float>& out, const std::vector<double>& ref) {
  double sum = 0.0;
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double e = std::fabs(static_cast<double>(out[i]) - ref[i]);
    sum += e;
    worst = std::max(worst, e);
  }
  return {sum / static_cast<double>(ref.size()), worst};
}

// One decode shape: heads, kv heads, cache keys, capacity of the cache buffer, first key of the view. With one_hot the scores are uniform (K = 0)
// and the values are one-hot rows: output d is the share of keys whose index modulo the width is d, so a dropped or doubled key moves it.
void check_shape(int heads, int kv_heads, int keys, int capacity, int key_start, float amplitude, bool one_hot = false, int width = 128) {
  Stream stream = gpu_stream();
  Stored q = make_bf16(pattern(static_cast<size_t>(heads) * width, 11, amplitude), Shape{1, heads, 1, width}, stream);
  std::vector<float> k_host = pattern(static_cast<size_t>(kv_heads) * capacity * width, 23, amplitude);
  std::vector<float> v_host = pattern(static_cast<size_t>(kv_heads) * capacity * width, 37, 1.0f);
  if (one_hot) {
    std::fill(k_host.begin(), k_host.end(), 0.0f);
    for (size_t i = 0; i != v_host.size(); ++i) {
      size_t key = (i / width) % capacity;
      v_host[i] = (i % width) == (key % width) ? 1.0f : 0.0f;
    }
  }
  Stored kfull = make_bf16(k_host, Shape{1, kv_heads, capacity, width}, stream);
  Stored vfull = make_bf16(v_host, Shape{1, kv_heads, capacity, width}, stream);
  array k = slice(kfull.x, Shape{0, 0, key_start, 0}, Shape{1, kv_heads, key_start + keys, width}, stream);
  array v = slice(vfull.x, Shape{0, 0, key_start, 0}, Shape{1, kv_heads, key_start + keys, width}, stream);
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));
  std::vector<double> ref = reference(q.values, kfull.values, vfull.values, heads, kv_heads, keys, capacity, key_start, width, scale);
  Run fused = run_attention(q.x, k, v, scale, "0", stream);
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "0", 1);
  Run split = run_attention(q.x, k, v, scale, "1", stream);
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "1", 1);
  Run split_pv = run_attention(q.x, k, v, scale, "1", stream);
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_PV");
  Errors e_fused = error_against(fused.out, ref);
  Errors e_split = error_against(split.out, ref);
  Errors e_pv = error_against(split_pv.out, ref);
  INFO("heads " << heads << " kv " << kv_heads << " keys " << keys << " start " << key_start << " split launches " << split.launched);
  if (split_device_ready()) {
    CHECK(split.launched == 2);
    CHECK(split_pv.launched == 2);
  } else {
    printf("Skipping: split route not available on this device\n");
  }
  // The output is bf16: one rounding step of the largest reference magnitude bounds the representable difference.
  double rounding = 0.0;
  for (double r : ref) {
    rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
  }
  CHECK(e_split.max <= e_fused.max + 2.0 * rounding + 1e-6);
  CHECK(e_split.mean <= e_fused.mean + 0.25 * rounding + 1e-7);
  CHECK(e_split.max <= 3.0 * rounding + 1e-5);
  // The value-phase variant of pass 1 (8-byte value loads, four key partitions per dimension group) meets the same gates.
  CHECK(e_pv.max <= e_fused.max + 2.0 * rounding + 1e-6);
  CHECK(e_pv.mean <= e_fused.mean + 0.25 * rounding + 1e-7);
  CHECK(e_pv.max <= 3.0 * rounding + 1e-5);
  // The 64-key block variant (MLX_OMARCHY_SDPA_SPLIT_BK64) covers group 4 at head width 128 with the value phase on; other shapes keep the 128-key route.
  const bool bk64_shape = heads == 4 * kv_heads && width == 128;
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "1", 1);
  setenv("MLX_OMARCHY_SDPA_SPLIT_BK64", "1", 1);
  Run split_bk64 = run_attention(q.x, k, v, scale, "1", stream);
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_BK64");
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_PV");
  Errors e_bk64 = error_against(split_bk64.out, ref);
  if (split_device_ready()) {
    CHECK(split_bk64.launched == 2);
  }
  CHECK(e_bk64.max <= e_fused.max + 2.0 * rounding + 1e-6);
  CHECK(e_bk64.mean <= e_fused.mean + 0.25 * rounding + 1e-7);
  CHECK(e_bk64.max <= 3.0 * rounding + 1e-5);
  if (!bk64_shape) {
    CHECK(split_bk64.out == split_pv.out);
  }
  // The single-dispatch merge variant (MLX_OMARCHY_SDPA_SPLIT_MERGE) covers the same shape as the plain value-phase
  // route at group 4 and head width 128: the value-phase pass 1 with the merge folded into the last block's workgroup is
  // one dispatch, and its merge runs the same cooperative fold as pass 2. Its pass 1 always runs 128-key blocks, so the
  // bit pin is against the value-phase route with the 64-key block default forced off. Other shapes keep the
  // two-dispatch route and its bits. A second call on the same stream exercises the counter pool's self-cleaning.
  const bool merge_shape = heads == 4 * kv_heads && width == 128;
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "1", 1);
  Run split_pv128;
  if (merge_shape) {
    setenv("MLX_OMARCHY_SDPA_SPLIT_BK64", "0", 1);
    split_pv128 = run_attention(q.x, k, v, scale, "1", stream);
    unsetenv("MLX_OMARCHY_SDPA_SPLIT_BK64");
  }
  setenv("MLX_OMARCHY_SDPA_SPLIT_MERGE", "1", 1);
  Run split_merge = run_attention(q.x, k, v, scale, "1", stream);
  Run split_merge_again = run_attention(q.x, k, v, scale, "1", stream);
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_MERGE");
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_PV");
  Errors e_merge = error_against(split_merge.out, ref);
  if (split_device_ready()) {
    CHECK(split_merge.launched == (merge_shape && split_binding_limit(stream) >= 6 ? 1 : 2));
    CHECK(split_merge_again.launched == split_merge.launched);
    CHECK(split_merge_again.out == split_merge.out);
  }
  CHECK(e_merge.max <= e_fused.max + 2.0 * rounding + 1e-6);
  CHECK(e_merge.mean <= e_fused.mean + 0.25 * rounding + 1e-7);
  CHECK(e_merge.max <= 3.0 * rounding + 1e-5);
  if (merge_shape) {
    CHECK(split_merge.out == split_pv128.out);
  } else {
    CHECK(split_merge.out == split_pv.out);
  }
  // The one-dispatch subgroup route (MLX_OMARCHY_SDPA_ONEDISP, issue omarchy-mlx#985) covers 32 query heads over 8 key-value
  // heads at head width 128 with 512..640 keys: one 32-lane workgroup per query head, no shared memory, no scratch - one
  // dispatch. The fused kernel is also one dispatch, but its launch counter differs from the subgroup route's, so the
  // count is what proves the new kernel ran; outside the gate the call keeps the fused route and its bits exactly.
  const bool onedisp_shape = heads == 32 && kv_heads == 8 && width == 128 && keys >= 512 && keys <= 640;
  setenv("MLX_OMARCHY_SDPA_ONEDISP", "1", 1);
  Run onedisp = run_attention(q.x, k, v, scale, "0", stream);
  unsetenv("MLX_OMARCHY_SDPA_ONEDISP");
  Errors e_od = error_against(onedisp.out, ref);
  // On a 32-lane-subgroup device the gate is exactly one dispatch; elsewhere the flag declines and the call takes the same
  // route as the control arm (the fused kernel on Apple parts, a multi-dispatch generic path on software devices).
  CHECK(onedisp.launched == (onedisp_shape && onedisp_device_ready() ? 1 : fused.launched));
  // Outside the gate the flag declines and the fallback output must match the control arm's bits exactly. Inside the
  // gate a one-dispatch run is proven by the launch count; its bits can coincide with the fused arm's for any input.
  if (onedisp_device_ready() && !onedisp_shape) {
    CHECK(onedisp.out == fused.out);
  }
  CHECK(e_od.max <= e_fused.max + 2.0 * rounding + 1e-6);
  CHECK(e_od.mean <= e_fused.mean + 0.25 * rounding + 1e-7);
  CHECK(e_od.max <= 3.0 * rounding + 1e-5);
}

} // namespace

TEST_CASE("split-K decode SDPA: error against float64 and two dispatches, group 4") {
  if (!compute_available()) {
    return;
  }
  for (int keys : {1, 2, 17, 127, 128, 129, 255, 256, 500, 1023, 2048, 4097}) {
    check_shape(32, 8, keys, keys, 0, 1.0f);
  }
}

TEST_CASE("split-K decode SDPA: group sizes 1, 2 and 8, long and large-magnitude inputs") {
  if (!compute_available()) {
    return;
  }
  check_shape(16, 16, 500, 500, 0, 1.0f);
  check_shape(16, 8, 777, 777, 0, 1.0f);
  check_shape(64, 8, 300, 300, 0, 1.0f);
  check_shape(32, 8, 9000, 9000, 0, 1.0f);
  check_shape(32, 8, 500, 500, 0, 8.0f);
}

TEST_CASE("split-K decode SDPA: group sizes 3, 5, 6 and 7") {
  if (!compute_available()) {
    return;
  }
  check_shape(24, 8, 500, 500, 0, 1.0f);    // group 3
  check_shape(21, 7, 9000, 9000, 0, 1.0f);  // group 3, long
  check_shape(40, 8, 700, 700, 0, 1.0f);    // group 5 (Qwen2.5-14B shape)
  check_shape(24, 4, 400, 400, 0, 1.0f);    // group 6
  check_shape(28, 4, 3000, 3000, 0, 1.0f);  // group 7 (Qwen2-7B shape)
  check_shape(28, 4, 500, 640, 24, 1.0f);   // group 7, strided view
}

TEST_CASE("split-K decode SDPA: strided cache views") {
  if (!compute_available()) {
    return;
  }
  check_shape(32, 8, 500, 640, 0, 1.0f);
  check_shape(32, 8, 333, 640, 24, 1.0f);
  check_shape(32, 8, 130, 640, 5, 1.0f);
}

TEST_CASE("one-dispatch subgroup decode SDPA (issue omarchy-mlx#985): key window edges, strided views, key tails, magnitudes and non-finite inputs") {
  if (!compute_available()) {
    return;
  }
  // Route edge trace: 511 and 641 fall outside the 512..640 key window and keep the fused route's bits; the inside edges
  // take the one-dispatch kernel (check_shape asserts both sides through the MLX_OMARCHY_SDPA_ONEDISP arm).
  for (int keys : {511, 512, 513, 575, 576, 639, 640, 641}) {
    check_shape(32, 8, keys, keys, 0, 1.0f);
  }
  // Strided cache views inside the window, including key tails that are not a multiple of the kernel's four-key tile.
  check_shape(32, 8, 513, 640, 24, 1.0f);
  check_shape(32, 8, 599, 640, 17, 1.0f);
  check_shape(32, 8, 640, 700, 3, 1.0f);
  // Near-boundary magnitudes inside the window.
  check_shape(32, 8, 512, 512, 0, 8.0f);
  check_shape(32, 8, 560, 640, 5, 8.0f);
  // One-hot values with uniform scores expose a dropped or doubled key inside the window.
  check_shape(32, 8, 512, 512, 0, 1.0f, true);
  // A K view whose row stride is not a multiple of four (stored width 130) cannot take the kernel's 8-byte loads and
  // keeps the fused route's bits and dispatch count even inside the key window.
  {
    Stream stream = gpu_stream();
    Stored q = make_bf16(pattern(static_cast<size_t>(32) * 128, 3, 1.0f), Shape{1, 32, 1, 128}, stream);
    Stored kw = make_bf16(pattern(static_cast<size_t>(8) * 600 * 130, 4, 1.0f), Shape{1, 8, 600, 130}, stream);
    Stored v = make_bf16(pattern(static_cast<size_t>(8) * 600 * 128, 5, 1.0f), Shape{1, 8, 600, 128}, stream);
    const float scale = 1.0f / std::sqrt(128.0f);
    array k = slice(kw.x, Shape{0, 0, 0, 0}, Shape{1, 8, 600, 128}, stream);
    Run off = run_attention(q.x, k, v.x, scale, "0", stream);
    setenv("MLX_OMARCHY_SDPA_ONEDISP", "1", 1);
    Run on = run_attention(q.x, k, v.x, scale, "0", stream);
    unsetenv("MLX_OMARCHY_SDPA_ONEDISP");
    CHECK(on.launched == off.launched);
    CHECK(on.out == off.out);
  }
  // Non-finite inputs: a NaN key row makes its four query heads all-NaN in the float64 reference, and +/-Inf value
  // entries leave signed infinities in single output dimensions. The kernel must reproduce the same NaN/Inf pattern.
  {
    Stream stream = gpu_stream();
    const int keys = 560;
    const float fnan = std::numeric_limits<float>::quiet_NaN();
    const float finf = std::numeric_limits<float>::infinity();
    Stored q = make_bf16(pattern(static_cast<size_t>(32) * 128, 11, 1.0f), Shape{1, 32, 1, 128}, stream);
    std::vector<float> k_host = pattern(static_cast<size_t>(8) * keys * 128, 23, 1.0f);
    std::vector<float> v_host = pattern(static_cast<size_t>(8) * keys * 128, 37, 1.0f);
    k_host[(3 * keys + 100) * 128 + 5] = fnan;
    v_host[(5 * keys + 200) * 128 + 9] = finf;
    v_host[(1 * keys + 300) * 128 + 77] = -finf;
    Stored kfull = make_bf16(k_host, Shape{1, 8, keys, 128}, stream);
    Stored vfull = make_bf16(v_host, Shape{1, 8, keys, 128}, stream);
    const float scale = 1.0f / std::sqrt(128.0f);
    std::vector<double> ref = reference(q.values, kfull.values, vfull.values, 32, 8, keys, keys, 0, 128, scale);
    Run fused = run_attention(q.x, kfull.x, vfull.x, scale, "0", stream);
    setenv("MLX_OMARCHY_SDPA_ONEDISP", "1", 1);
    Run od = run_attention(q.x, kfull.x, vfull.x, scale, "0", stream);
    unsetenv("MLX_OMARCHY_SDPA_ONEDISP");
    CHECK(od.launched == (onedisp_device_ready() ? 1 : fused.launched));
    if (onedisp_device_ready()) {
      size_t nan_mismatch = 0;
      for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(ref[i])) {
          nan_mismatch += std::isnan(od.out[i]) ? 0 : 1;
        } else if (std::isinf(ref[i])) {
          nan_mismatch += (std::isinf(od.out[i]) && std::signbit(od.out[i]) == std::signbit(ref[i])) ? 0 : 1;
        }
      }
      CHECK(nan_mismatch == 0);
    } else {
      // NaN elements never compare equal; match the fallback route's bits element-wise instead.
      size_t mismatched = 0;
      for (size_t i = 0; i < od.out.size(); ++i) {
        mismatched += (od.out[i] == fused.out[i] || (std::isnan(od.out[i]) && std::isnan(fused.out[i]))) ? 0 : 1;
      }
      CHECK(mismatched == 0);
    }
  }
}

TEST_CASE("one-dispatch gate refusal names the vetoed clause (omarchy-mlx#985 debug line)") {
  // The eval_gpu gate delegates its clause order to
  // omarchy::sdpa_onedisp_refusal so MLX_OMARCHY_SDPA_ONEDISP_DEBUG can name
  // the veto; this matrix pins every reason string in order.
  omarchy::SdpaOnedispGate ok;
  ok.env_on = true;
  ok.device_ready = true;
  ok.decode_env_allows = true;
  ok.dtypes_bf16 = true;
  ok.inputs = 3;
  ok.has_sinks = false;
  ok.output_logsumexp = false;
  ok.batch = 1;
  ok.q_len = 1;
  ok.heads = 32;
  ok.kv_heads = 8;
  ok.head_dim = 128;
  ok.v_dim = 128;
  ok.k_len = 512;
  ok.qkv_nonneg_strides = true;
  ok.last_strides_unit = true;
  ok.kv_strides_aligned = true;
  CHECK(omarchy::sdpa_onedisp_refusal(ok) == nullptr);

  omarchy::SdpaOnedispGate g = ok;
  g.env_on = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "env") == 0);
  g = ok;
  g.device_ready = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "device") == 0);
  g = ok;
  g.decode_env_allows = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "decode_env") == 0);
  g = ok;
  g.dtypes_bf16 = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "dtype") == 0);
  g = ok;
  g.inputs = 4;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "inputs") == 0);
  g = ok;
  g.has_sinks = true;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "sinks") == 0);
  g = ok;
  g.output_logsumexp = true;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "logsumexp") == 0);
  g = ok;
  g.batch = 2;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "batch") == 0);
  g = ok;
  g.q_len = 4;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "q_len") == 0);
  g = ok;
  g.kv_heads = 4;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "heads") == 0);
  g = ok;
  g.head_dim = 256;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "head_dim") == 0);
  g = ok;
  g.v_dim = 64;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "head_dim") == 0);
  g = ok;
  g.k_len = 511;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "k_len") == 0);
  g = ok;
  g.k_len = 641;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "k_len") == 0);
  g = ok;
  g.qkv_nonneg_strides = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "strides") == 0);
  g = ok;
  g.last_strides_unit = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "stride3") == 0);
  g = ok;
  g.kv_strides_aligned = false;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "kv_strides4") == 0);
  // Order: an early clause masks a later failure so the named reason is the
  // actual veto.
  g = ok;
  g.inputs = 5;
  g.k_len = 9999;
  CHECK(std::strcmp(omarchy::sdpa_onedisp_refusal(g), "inputs") == 0);
  // The remaining debug reason, "kv_offsets4", is emitted eval-side: it
  // fires only after the gate accepts, when the K/V buffer offsets are not
  // 4-aligned, so the pure helper never returns it (primitives.cpp).
}

TEST_CASE("split-K decode SDPA: head width 256 (the Qwen3.5 and Qwen3.8 full-attention layers), groups 1, 2, 4 and 8") {
  if (!compute_available()) {
    return;
  }
  for (int keys : {1, 17, 127, 128, 129, 255, 257, 500, 2048, 4097}) {
    check_shape(16, 4, keys, keys, 0, 1.0f, false, 256);
  }
  check_shape(8, 2, 777, 777, 0, 1.0f, false, 256);
  check_shape(8, 8, 300, 300, 0, 1.0f, false, 256);
  check_shape(8, 4, 513, 513, 0, 1.0f, false, 256);
  check_shape(32, 4, 400, 400, 0, 1.0f, false, 256);
  check_shape(16, 4, 9000, 9000, 0, 1.0f, false, 256);
  check_shape(16, 4, 500, 500, 0, 8.0f, false, 256);
  check_shape(16, 4, 500, 640, 0, 1.0f, false, 256);
  check_shape(16, 4, 333, 640, 24, 1.0f, false, 256);
}

TEST_CASE("split-K decode SDPA: sharing out 8 query heads of width 256 keeps every bit") {
  if (!compute_available() || !split_device_ready()) {
    return;
  }
  Stream stream = new_stream(Device::gpu);
  const char* was = std::getenv("MLX_OMARCHY_SDPA_SPLIT_SHARE");
  const std::optional<std::string> before = was ? std::optional<std::string>(was) : std::nullopt;
  const int width = 256;
  const float scale = 1.0f / 16.0f;
  for (int kv_heads : {1, 2, 3}) {
    const int heads = 8 * kv_heads;
    // Both sides of a block edge and of the eight-key value step.
    for (int keys : {1, 7, 127, 128, 129, 555, 1024, 4097}) {
      CAPTURE(kv_heads);
      CAPTURE(keys);
      // A cache longer than its keys, as the model has it.
      const int capacity = keys + 40;
      Stored q = make_bf16(pattern(size_t(heads) * width, 3, 2.0f), {1, heads, 1, width}, stream);
      Stored kfull = make_bf16(pattern(size_t(kv_heads) * capacity * width, 5, 2.0f), {1, kv_heads, capacity, width}, stream);
      Stored vfull = make_bf16(pattern(size_t(kv_heads) * capacity * width, 7, 2.0f), {1, kv_heads, capacity, width}, stream);
      array k = slice(kfull.x, {0, 0, 0, 0}, {1, kv_heads, keys, width}, stream);
      array v = slice(vfull.x, {0, 0, 0, 0}, {1, kv_heads, keys, width}, stream);
      setenv("MLX_OMARCHY_SDPA_SPLIT_SHARE", "1", 1);
      Run whole = run_attention(q.x, k, v, scale, "1", stream);
      CHECK(whole.launched == 2);
      for (const char* share : {"2", "4", "8"}) {
        CAPTURE(share);
        setenv("MLX_OMARCHY_SDPA_SPLIT_SHARE", share, 1);
        Run shared = run_attention(q.x, k, v, scale, "1", stream);
        CHECK(shared.launched == 2);
        REQUIRE(shared.out.size() == whole.out.size());
        CHECK(std::memcmp(shared.out.data(), whole.out.data(), whole.out.size() * sizeof(float)) == 0);
      }
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
  if (before) {
    setenv("MLX_OMARCHY_SDPA_SPLIT_SHARE", before->c_str(), 1);
  } else {
    unsetenv("MLX_OMARCHY_SDPA_SPLIT_SHARE");
  }
}

TEST_CASE("split-K decode SDPA: head width 256 one-hot values and uniform scores expose a dropped or doubled key") {
  if (!compute_available()) {
    return;
  }
  for (int keys : {127, 128, 129, 255, 256, 257, 500}) {
    for (int heads : {4, 8, 16, 32}) {
      check_shape(heads, 4, keys, keys, 0, 1.0f, true, 256);
    }
  }
}

TEST_CASE("split-K decode SDPA: one-hot values and uniform scores expose a dropped or doubled key") {
  if (!compute_available()) {
    return;
  }
  for (int keys : {127, 128, 129, 255, 256, 257, 500}) {
    for (int heads : {8, 16, 32, 64}) {
      check_shape(heads, 8, keys, keys, 0, 1.0f, true);
    }
  }
}

TEST_CASE("split-K decode SDPA: misaligned K views keep the fused route and the unset flag follows the part rule") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int heads = 32;
  const int kv_heads = 8;
  const int keys = 300;
  const int stored_width = 130;
  Stored q = make_bf16(pattern(static_cast<size_t>(heads) * 128, 3, 1.0f), Shape{1, heads, 1, 128}, stream);
  Stored kw = make_bf16(pattern(static_cast<size_t>(kv_heads) * keys * stored_width, 4, 1.0f), Shape{1, kv_heads, keys, stored_width}, stream);
  Stored v = make_bf16(pattern(static_cast<size_t>(kv_heads) * keys * 128, 5, 1.0f), Shape{1, kv_heads, keys, 128}, stream);
  const float scale = 1.0f / std::sqrt(128.0f);
  // Key stride 130 (not a multiple of 8), then the same with a one-element start offset: both fall back to the previous route, bits and dispatches.
  for (int start : {0, 1}) {
    array k = slice(kw.x, Shape{0, 0, 0, start}, Shape{1, kv_heads, keys, start + 128}, stream);
    Run off = run_attention(q.x, k, v.x, scale, "0", stream);
    Run on = run_attention(q.x, k, v.x, scale, "1", stream);
    CHECK(on.launched == off.launched);
    CHECK(on.out == off.out);
  }
  // Flag unset (with online-softmax explicitly off so the split-K part rule is
  // exercised directly even on parts that default to online-softmax): the route
  // follows the part rule of this device at 300 keys and at 1000 keys (one
  // shape, 32 query heads and 8 key-value heads), with the bits and dispatch
  // count of the route it names.
  const auto& caps = omarchy::device(0).capabilities();
  const std::string part = caps.device_name;
  const bool pin32_non32_floor = caps.subgroup_size != 32u && caps.subgroup_size_32_admitted_max_wg >= 128u;
  setenv("MLX_OMARCHY_SDPA_ONLINE", "0", 1);
  for (int n : {300, 1000, 1024}) {
    Stored kn = make_bf16(pattern(static_cast<size_t>(kv_heads) * n * 128, 6, 1.0f), Shape{1, kv_heads, n, 128}, stream);
    Stored vn = make_bf16(pattern(static_cast<size_t>(kv_heads) * n * 128, 7, 1.0f), Shape{1, kv_heads, n, 128}, stream);
    Run fused = run_attention(q.x, kn.x, vn.x, scale, "0", stream);
    Run split = run_attention(q.x, kn.x, vn.x, scale, "1", stream);
    const bool want_split = split_device_ready() && (!pin32_non32_floor || n >= 1024) &&
        omarchy::sdpa_split_default(part, static_cast<uint32_t>(n));
    unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
    uint64_t before = dispatches();
    array r = fast::scaled_dot_product_attention(q.x, kn.x, vn.x, scale, -1, "", {}, std::nullopt, false, stream);
    r.eval();
    omarchy::get_command_encoder(stream).synchronize();
    CHECK(dispatches() - before == (want_split ? split.launched : fused.launched));
    CHECK(flat(r, stream) == (want_split ? split.out : fused.out));
  }
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
}

TEST_CASE("split-K decode SDPA default: the part rule and its key thresholds") {
  CHECK(omarchy::sdpa_split_min_keys("Apple M1 (G13G B1)") == 128);
  CHECK(omarchy::sdpa_split_min_keys("Apple M1 Max (G13C C0)") == 256);
  CHECK(omarchy::sdpa_split_min_keys("Apple M2 Max (G14C B1)") == 768);
  CHECK(omarchy::sdpa_split_min_keys("") == 320);
  CHECK(omarchy::sdpa_split_min_keys("Apple M1 Pro (G13S C0)") == 192);
  CHECK(omarchy::sdpa_split_min_keys("Apple M2 (G14G B0)") == 192);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M1 Pro (G13S C0)", 191));
  CHECK(omarchy::sdpa_split_default("Apple M1 Pro (G13S C0)", 192));
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M2 (G14G B0)", 191));
  CHECK(omarchy::sdpa_split_default("Apple M2 (G14G B0)", 192));
  CHECK(omarchy::sdpa_split_min_keys("Apple M2 Pro (G14S B1)") == 320);
  // Split-rows verify cap: uniform 16. G13G carried an 8-row cap for
  // omarchy-mlx#1365's 9-row verify flip; on current main the cap routes
  // verifies to the slower sdpa_rows arm while the split-K verify emits the
  // identical stream (w7Y jwm1 probe: pos46=1887 under both caps, +5-15%
  // spec-decode under 16), so G13G rejoins the other parts at 16.
  CHECK(omarchy::sdpa_split_rows_max_q("Apple M1 (G13G B1)") == 16u);
  CHECK(omarchy::sdpa_split_rows_max_q("Apple M1 Max (G13C C0)") == 16u);
  CHECK(omarchy::sdpa_split_rows_max_q("Apple M2 Max (G14C B1)") == 16u);
  CHECK(omarchy::sdpa_split_rows_max_q("") == 16u);
  // BMG G21 (Intel Arc Pro B60 eGPU): EG-1 showed the fused kernel at ~2 GB/s
  // on a fixed 32-group grid; EG-2 measured the split route winning at 512.
  CHECK(omarchy::sdpa_split_min_keys("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)") == 512);
  CHECK_FALSE(omarchy::sdpa_split_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 511));
  CHECK(omarchy::sdpa_split_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 512));
  // Ultra exclusions (#418): neither Ultra part is qualified for a nonzero
  // default, so both keep the fused kernel (min_keys 0) and the default is
  // off at any key length.
  CHECK(omarchy::sdpa_split_min_keys("Apple M1 Ultra (G13D B1)") == 320);
  CHECK(omarchy::sdpa_split_min_keys("Apple M2 Ultra (G14D B1)") == 320);
  CHECK(omarchy::sdpa_split_default("Apple M1 Ultra (G13D B1)", 4096));
  CHECK(omarchy::sdpa_split_default("Apple M2 Ultra (G14D B1)", 4096));
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M2 Max (G14C B1)", 767));
  CHECK(omarchy::sdpa_split_default("Apple M2 Max (G14C B1)", 768));
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M1 Max (G13C C0)", 255));
  CHECK(omarchy::sdpa_split_default("Apple M1 Max (G13C C0)", 256));
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M1 (G13G B1)", 127));
  CHECK(omarchy::sdpa_split_default("Apple M1 (G13G B1)", 128));
  CHECK(omarchy::sdpa_split_default("Apple M1 (G13G B1)", 1048576));
  CHECK(omarchy::sdpa_split_default("", 4096));
  CHECK(omarchy::sdpa_split_min_keys("Apple M4 Pro (G16S B1)") == 320);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M4 Pro (G16S B1)", 319));
  CHECK(omarchy::sdpa_split_default("Apple M4 Pro (G16S B1)", 320));
  CHECK(omarchy::sdpa_split_min_keys("Apple M4 (G16G B0)") == 320);
  CHECK(omarchy::sdpa_split_min_keys("Apple M5 Max (G17C B1)") == 768);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M5 Max (G17C B1)", 767));
  CHECK(omarchy::sdpa_split_default("Apple M5 Max (G17C B1)", 768));
  // Head width 256: G16S and G14C start at 768 keys, G15S at 1408; every other part keeps its width-128 threshold.
  CHECK(omarchy::sdpa_split_wide_min_keys("Apple M4 Pro (G16S B1)") == 768);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M4 Pro (G16S B1)", 767, 256));
  CHECK(omarchy::sdpa_split_default("Apple M4 Pro (G16S B1)", 768, 256));
  CHECK(omarchy::sdpa_split_wide_min_keys("Apple M2 Max (G14C B1)") == 768);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M2 Max (G14C B1)", 767, 256));
  CHECK(omarchy::sdpa_split_default("Apple M2 Max (G14C B1)", 768, 256));
  CHECK(omarchy::sdpa_split_wide_min_keys("Apple M5 Max (G17C B1)") == 768);
  // Workgroups that share 8 query heads at width 256: measured on G14C and G13C only.
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M1 Max (G13C C0)", 320) == 4);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M1 Max (G13C C0)", 1024) == 4);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M1 Max (G13C C0)", 1025) == 2);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M1 Max (G13C C0)", 4096) == 2);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M1 Max (G13C C0)", 4097) == 1);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M2 Max (G14C B1)", 768) == 4);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M2 Max (G14C B1)", 2048) == 4);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M2 Max (G14C B1)", 2049) == 2);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M2 Max (G14C B1)", 4096) == 2);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M2 Max (G14C B1)", 4097) == 1);
  CHECK(omarchy::sdpa_split_head_share(nullptr, "Apple M5 Max (G17C B1)", 1024) == 1);
  CHECK(omarchy::sdpa_split_head_share("8", "Apple M5 Max (G17C B1)", 1024) == 8);
  CHECK(omarchy::sdpa_split_head_share("1", "Apple M2 Max (G14C B1)", 768) == 1);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M5 Max (G17C B1)", 767, 256));
  CHECK(omarchy::sdpa_split_default("Apple M5 Max (G17C B1)", 768, 256));
  CHECK(omarchy::sdpa_split_default("Apple M4 Pro (G16S B1)", 320, 128));
  CHECK(omarchy::sdpa_split_wide_min_keys("Apple M1 Max (G13C C0)") == 320);
  CHECK_FALSE(omarchy::sdpa_split_default("Apple M1 Max (G13C C0)", 319, 256));
  CHECK(omarchy::sdpa_split_default("Apple M1 Max (G13C C0)", 320, 256));
  CHECK(omarchy::sdpa_split_wide_min_keys("Apple M1 (G13G B1)") == 128);
  CHECK(omarchy::sdpa_split_wide_min_keys("") == 320);
  CHECK(omarchy::sdpa_split_default("", 4096, 256));
}

TEST_CASE("fused bf16 decode SDPA: the part rule re-admits G17C after re-qualification") {
  omarchy::env_note_eval();
  // The arm's bitwise-identity contract with the f32-score composition
  // was qualified on G13/G14/G15/G16 silicon. The first G17C run
  // (capsim m5-g17c, 2026-12-02) stored ~1.3e3 words different from
  // the composition; the root cause was the composed q_len>1 route
  // producing bf16 intermediates where fp32 cooperative-matrix shapes
  // are absent, plus a contraction residue explicit fma() clears.
  // Re-qualified at capsim m5-g17c 15/15 differ=0 with the rows route
  // gated on the composed-f32-chain condition.
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M4 Pro (G16S B1)"));
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M4 (G16G B0)"));
  CHECK(omarchy::sdpa_decode_bf16_fused_part(""));
  // Env override for re-qualification on the part.
  set_policy_override("MLX_OMARCHY_SDPA_BF16_FUSED_PART", "1");
  CHECK(omarchy::sdpa_decode_bf16_fused_part("Apple M5 Max (G17C B1)"));
  set_policy_override("MLX_OMARCHY_SDPA_BF16_FUSED_PART", "0");
  CHECK_FALSE(omarchy::sdpa_decode_bf16_fused_part("Apple M1 (G13G B1)"));
  set_policy_override("MLX_OMARCHY_SDPA_BF16_FUSED_PART");
}

TEST_CASE("split-K decode SDPA: the value-phase variant default is on up to a key limit on G14C, G13C and G16S and off on G13G") {
  CHECK(omarchy::sdpa_split_pv_max_keys("Apple M2 Max (G14C B1)") == 2176);
  CHECK(omarchy::sdpa_split_pv_max_keys("Apple M1 Max (G13C C0)") == 1152);
  CHECK(omarchy::sdpa_split_pv_max_keys("Apple M1 (G13G B1)") == 0);
  CHECK(omarchy::sdpa_split_pv_max_keys("") == 2048);
  CHECK(omarchy::sdpa_split_pv_max_keys("Apple M2 Pro (G14S B1)") == 2048);
  CHECK(omarchy::sdpa_split_pv_default("Apple M2 Max (G14C B1)", 128));
  CHECK(omarchy::sdpa_split_pv_default("Apple M2 Max (G14C B1)", 2176));
  CHECK_FALSE(omarchy::sdpa_split_pv_default("Apple M2 Max (G14C B1)", 2177));
  CHECK(omarchy::sdpa_split_pv_default("Apple M1 Max (G13C C0)", 1152));
  CHECK_FALSE(omarchy::sdpa_split_pv_default("Apple M1 Max (G13C C0)", 1153));
  CHECK_FALSE(omarchy::sdpa_split_pv_default("Apple M1 (G13G B1)", 128));
  CHECK(omarchy::sdpa_split_pv_default("", 128));
  CHECK(omarchy::sdpa_split_pv_max_keys("Apple M4 Pro (G16S B1)") == 16384);
  CHECK(omarchy::sdpa_split_pv_default("Apple M4 Pro (G16S B1)", 320));
  CHECK(omarchy::sdpa_split_pv_default("Apple M4 Pro (G16S B1)", 16384));
  CHECK_FALSE(omarchy::sdpa_split_pv_default("Apple M4 Pro (G16S B1)", 16384 + 1));
  CHECK(omarchy::sdpa_split_pv_max_keys("Apple M5 Max (G17C B1)") == 2176);
  CHECK(omarchy::sdpa_split_pv_default("Apple M5 Max (G17C B1)", 320));
  CHECK(omarchy::sdpa_split_pv_default("Apple M5 Max (G17C B1)", 2176));
  CHECK_FALSE(omarchy::sdpa_split_pv_default("Apple M5 Max (G17C B1)", 2176 + 1));
}

TEST_CASE("split-K decode SDPA: the 64-key block variant default is on up to per-part key limits; unlisted parts take the 512-key newest-class ceiling") {
  CHECK(omarchy::sdpa_split_bk64_max_keys("Apple M2 Max (G14C B1)") == 1088);
  CHECK(omarchy::sdpa_split_bk64_max_keys("Apple M1 Max (G13C C0)") == 640);
  CHECK(omarchy::sdpa_split_bk64_max_keys("Apple M1 (G13G B1)") == 512);
  CHECK(omarchy::sdpa_split_bk64_max_keys("") == 512);
  CHECK(omarchy::sdpa_split_bk64_default("Apple M2 Max (G14C B1)", 128));
  CHECK(omarchy::sdpa_split_bk64_default("Apple M2 Max (G14C B1)", 1088));
  CHECK_FALSE(omarchy::sdpa_split_bk64_default("Apple M2 Max (G14C B1)", 1089));
  CHECK(omarchy::sdpa_split_bk64_default("Apple M1 Max (G13C C0)", 512));
  CHECK(omarchy::sdpa_split_bk64_default("Apple M1 Max (G13C C0)", 640));
  CHECK_FALSE(omarchy::sdpa_split_bk64_default("Apple M1 Max (G13C C0)", 641));
  CHECK(omarchy::sdpa_split_bk64_default("", 512));
  CHECK(omarchy::sdpa_split_bk64_max_keys("Apple M4 Pro (G16S B1)") == 512);
  CHECK(omarchy::sdpa_split_bk64_default("Apple M4 Pro (G16S B1)", 320));
  CHECK_FALSE(omarchy::sdpa_split_bk64_default("Apple M4 Pro (G16S B1)", 513));
  CHECK(omarchy::sdpa_split_bk64_max_keys("Apple M5 Max (G17C B1)") == 1088);
  CHECK(omarchy::sdpa_split_bk64_default("Apple M5 Max (G17C B1)", 320));
  CHECK_FALSE(omarchy::sdpa_split_bk64_default("Apple M5 Max (G17C B1)", 1089));
}

TEST_CASE("split-K decode SDPA: the width-256 value-phase variant needs group 4, V alignment, and follows its per-chip workgroup limit when unset") {
  const std::string m1 = "Apple M1 (G13G B1)";
  const std::string m1max = "Apple M1 Max (G13C C0)";
  const std::string m2max = "Apple M2 Max (G14C B1)";
  // Explicit flag value: selected at any part, any length and head count the split route covers.
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, 1, 9000, m1, 0, 8192, 256));
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, 1, 500, "", 0, 8192, 256));
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 8, 1, 9000, m1max, 0, 8192, 256));
  // Unset: pass 1 launches one workgroup per key-value head and 128-key block; the variant is on while that count is at most 16 on G13G, 64 on G13C and 68 on G14C.
  // The limit is one block wide: 128 keys are one block, 129 are two.
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups(m1) == 16);
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups(m1max) == 64);
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups(m2max) == 68);
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups("Apple M5 Max (G17C B1)") == 68);
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups("") == 68);
  struct Edge { uint32_t kv_heads; uint32_t last_on; };
  // G13G (16 workgroups): 1 head 2048 keys, 2 heads 1024 (the Qwen3.8-2B), 3 heads 640, 4 heads 512 (the Qwen3.8-9B), 8 heads 256.
  for (Edge e : {Edge{1, 2048}, Edge{2, 1024}, Edge{3, 640}, Edge{4, 512}, Edge{8, 256}}) {
    CHECK(omarchy::sdpa_split_pv_wide(256, 4, e.kv_heads, -1, e.last_on, m1, 0, 8192, 256));
    CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, e.kv_heads, -1, e.last_on + 1, m1, 0, 8192, 256));
  }
  // G13C (64 workgroups): 1 head 8192 keys, 2 heads 4096 (the 2B), 3 heads 2688, 4 heads 2048 (the 9B), 8 heads 1024.
  for (Edge e : {Edge{1, 8192}, Edge{2, 4096}, Edge{3, 2688}, Edge{4, 2048}, Edge{8, 1024}}) {
    CHECK(omarchy::sdpa_split_pv_wide(256, 4, e.kv_heads, -1, e.last_on, m1max, 0, 8192, 256));
    CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, e.kv_heads, -1, e.last_on + 1, m1max, 0, 8192, 256));
  }
  // G14C (68 workgroups): 1 head 8704 keys, 2 heads 4352 (the 2B), 3 heads 2816, 4 heads 2176 (the 9B at 2048 context), 8 heads 1024.
  for (Edge e : {Edge{1, 8704}, Edge{2, 4352}, Edge{3, 2816}, Edge{4, 2176}, Edge{8, 1024}}) {
    CHECK(omarchy::sdpa_split_pv_wide(256, 4, e.kv_heads, -1, e.last_on, m2max, 0, 8192, 256));
    CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, e.kv_heads, -1, e.last_on + 1, m2max, 0, 8192, 256));
  }
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 320, m1max, 0, 8192, 256));
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, 1, 4097, m1max, 0, 8192, 256));  // the explicit flag still selects it past the limit
  // Unlisted parts take the newest-class workgroup limit; no heads or no keys must not pass on a count of zero.
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 500, "", 0, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 0, m1max, 0, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 0, -1, 100, m1max, 0, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 0, -1, 0, m1, 0, 8192, 256));
  // A 32-bit product of key-value heads and blocks would wrap to 4 here (0x40000001 heads times 4 blocks is 2^32 + 4); the count is 64-bit.
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 0x40000001u, -1, 512, m1max, 0, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 0x40000001u, -1, 512, m1, 0, 8192, 256));
  // "0" keeps the old pass 1 everywhere.
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, 0, 500, m1, 0, 8192, 256));
  // Other widths and groups keep their own routes (group 8 would not fit its partial-sum tile in shared memory).
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(128, 4, 2, 1, 500, m1, 0, 8192, 256));
  for (uint32_t group : {1u, 2u, 8u}) {
    CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, group, 2, 1, 500, m1, 0, 8192, 256));
  }
  // V alignment: each of offset, head stride and key stride alone breaks it; multiples of 4 (enough for the width-128 variant) are not enough here.
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, 1, 500, m1, 4, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, 1, 500, m1, 0, 8196, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, 1, 500, m1, 0, 8192, 252));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 500, m1, 0, 8192, 252));
}

TEST_CASE("split-K decode SDPA: the M3 Pro (G15S) defaults and their variable overrides; the unlisted M3 (G15G) takes the newest-class defaults") {
  omarchy::env_note_eval();
  const std::string m3pro = "Apple M3 Pro (G15S B1)";
  const std::string m3 = "Apple M3 (G15G B1)";
  CHECK(omarchy::sdpa_split_min_keys(m3pro) == 192);
  CHECK_FALSE(omarchy::sdpa_split_default(m3pro, 191));
  CHECK(omarchy::sdpa_split_default(m3pro, 192));
  CHECK(omarchy::sdpa_split_wide_min_keys(m3pro) == 1408);
  CHECK_FALSE(omarchy::sdpa_split_default(m3pro, 1407, 256));
  CHECK(omarchy::sdpa_split_default(m3pro, 1408, 256));
  CHECK(omarchy::sdpa_split_pv_default(m3pro, 1280));
  CHECK_FALSE(omarchy::sdpa_split_pv_default(m3pro, 1281));
  CHECK(omarchy::sdpa_split_bk64_default(m3pro, 640));
  CHECK_FALSE(omarchy::sdpa_split_bk64_default(m3pro, 641));
  // Width 256, 36 workgroups: 2 key-value heads (the Qwen3.8-2B) through 2304 keys, 4 heads through 1152.
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups(m3pro) == 36);
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 2304, m3pro, 0, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 2305, m3pro, 0, 8192, 256));
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 4, -1, 1152, m3pro, 0, 8192, 256));
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 4, -1, 1153, m3pro, 0, 8192, 256));
  // The base M3 is unlisted: every rule gives it the newest-class default.
  CHECK(omarchy::sdpa_split_min_keys(m3) == 320);
  CHECK(omarchy::sdpa_split_wide_min_keys(m3) == 320);
  CHECK(omarchy::sdpa_split_pv_max_keys(m3) == 2048);
  CHECK(omarchy::sdpa_split_bk64_max_keys(m3) == 512);
  CHECK(omarchy::sdpa_split_pv_wide_max_workgroups(m3) == 68);
  CHECK(omarchy::sdpa_split_default(m3, 4096));
  // Each variable replaces the part value; the wide threshold falls back to the width-128 variable on a part without its own row.
  for (const char* name : {"MLX_OMARCHY_SDPA_SPLIT_MIN_KEYS", "MLX_OMARCHY_SDPA_SPLIT_WIDE_MIN_KEYS", "MLX_OMARCHY_SDPA_SPLIT_PV_MAX_KEYS",
                           "MLX_OMARCHY_SDPA_SPLIT_BK64_MAX_KEYS", "MLX_OMARCHY_SDPA_HD256_PV_LIMIT"}) {
    REQUIRE(std::getenv(name) == nullptr);
  }
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_MIN_KEYS", "4096");
  CHECK(omarchy::sdpa_split_min_keys(m3pro) == 4096);
  CHECK(omarchy::sdpa_split_min_keys(m3) == 4096);
  CHECK(omarchy::sdpa_split_wide_min_keys(m3) == 4096);
  CHECK(omarchy::sdpa_split_wide_min_keys(m3pro) == 1408);
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_MIN_KEYS");
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_WIDE_MIN_KEYS", "0");
  CHECK_FALSE(omarchy::sdpa_split_default(m3pro, 4096, 256));
  CHECK(omarchy::sdpa_split_default(m3pro, 4096, 128));
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_WIDE_MIN_KEYS");
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_PV_MAX_KEYS", "0");
  CHECK_FALSE(omarchy::sdpa_split_pv_default(m3pro, 320));
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_PV_MAX_KEYS");
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_BK64_MAX_KEYS", "0");
  CHECK_FALSE(omarchy::sdpa_split_bk64_default(m3pro, 320));
  set_policy_override("MLX_OMARCHY_SDPA_SPLIT_BK64_MAX_KEYS");
  set_policy_override("MLX_OMARCHY_SDPA_HD256_PV_LIMIT", "0");
  CHECK_FALSE(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 500, m3pro, 0, 8192, 256));
  set_policy_override("MLX_OMARCHY_SDPA_HD256_PV_LIMIT");
  CHECK(omarchy::sdpa_split_pv_wide(256, 4, 2, -1, 500, m3pro, 0, 8192, 256));
}

TEST_CASE("split-K decode SDPA: the width-256 value-phase variant meets the float64 gate at group 4, and the flag-off arm keeps the old pass 1") {
  if (!compute_available()) {
    return;
  }
  // check_shape runs three arms on every shape: the fused kernel, the split route with the flag off, and the split route with the flag on.
  // At these head-width-256 group-4 shapes the flag-on arm is the wide value-phase kernel (omarchy::sdpa_split_pv_wide selects it:
  // the selector test above pins that rule for exactly this width, group and alignment), the flag-off arm stays on the old pass 1,
  // and both are gated against the float64 reference with the same bounds the width-128 value-phase case uses.
  check_shape(8, 2, 500, 500, 0, 1.0f, false, 256);
  check_shape(8, 2, 1536, 1536, 0, 1.0f, false, 256);  // 2 key-value heads at the middle of the G13C range
  check_shape(8, 2, 3072, 3072, 0, 1.0f, false, 256);  // 2 key-value heads at the G13C table limit
  check_shape(16, 4, 1536, 1536, 0, 1.0f, false, 256); // 4 key-value heads at the G13C table limit
  check_shape(32, 8, 768, 768, 0, 1.0f, false, 256);   // 8 key-value heads (group 4 over 32 query heads)
  check_shape(16, 4, 777, 777, 0, 1.0f, false, 256);
  check_shape(16, 4, 129, 129, 0, 1.0f, false, 256);  // a single partial block
  check_shape(16, 4, 500, 640, 0, 1.0f, false, 256);  // strided view
  check_shape(16, 4, 500, 500, 0, 8.0f, false, 256);  // large magnitude
  check_shape(16, 4, 333, 640, 24, 1.0f, false, 256); // offset strided view
  check_shape(16, 4, 257, 257, 0, 1.0f, true, 256);   // one-hot values: a dropped or doubled key moves the output
}

TEST_CASE("split-K decode SDPA: the value-phase variant falls back to the old pass 1 when V is not 4-aligned") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int heads = 32;
  const int kv_heads = 8;
  const int keys = 300;
  const int stored_width = 130;
  Stored q = make_bf16(pattern(static_cast<size_t>(heads) * 128, 3, 1.0f), Shape{1, heads, 1, 128}, stream);
  Stored k = make_bf16(pattern(static_cast<size_t>(kv_heads) * keys * 128, 4, 1.0f), Shape{1, kv_heads, keys, 128}, stream);
  Stored vw = make_bf16(pattern(static_cast<size_t>(kv_heads) * keys * stored_width, 5, 1.0f), Shape{1, kv_heads, keys, stored_width}, stream);
  // Element offset 2 and key stride 130: even (the old pass 1 accepts it) but not a multiple of 4 (the variant needs that).
  array v = slice(vw.x, Shape{0, 0, 0, 2}, Shape{1, kv_heads, keys, 130}, stream);
  const float scale = 1.0f / std::sqrt(128.0f);
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "0", 1);
  Run off = run_attention(q.x, k.x, v, scale, "1", stream);
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "1", 1);
  Run on = run_attention(q.x, k.x, v, scale, "1", stream);
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_PV");
  CHECK(on.launched == off.launched);
  CHECK(on.out == off.out);
}

TEST_CASE("split-K decode SDPA: uncovered shapes keep their dispatch count") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Head width 64 and batch 2 are not covered: the flag must not change the route.
  for (int width : {64}) {
    Stored q = make_bf16(pattern(14 * width, 5, 1.0f), Shape{1, 14, 1, width}, stream);
    Stored k = make_bf16(pattern(2 * 300 * width, 6, 1.0f), Shape{1, 2, 300, width}, stream);
    Stored v = make_bf16(pattern(2 * 300 * width, 7, 1.0f), Shape{1, 2, 300, width}, stream);
    float scale = 1.0f / std::sqrt(static_cast<float>(width));
    Run off = run_attention(q.x, k.x, v.x, scale, "0", stream);
    Run on = run_attention(q.x, k.x, v.x, scale, "1", stream);
    CHECK(on.launched == off.launched);
    CHECK(on.out == off.out);
  }
  {
    Stored q = make_bf16(pattern(2 * 32 * 128, 8, 1.0f), Shape{2, 32, 1, 128}, stream);
    Stored k = make_bf16(pattern(2 * 8 * 300 * 128, 9, 1.0f), Shape{2, 8, 300, 128}, stream);
    Stored v = make_bf16(pattern(2 * 8 * 300 * 128, 10, 1.0f), Shape{2, 8, 300, 128}, stream);
    float scale = 1.0f / std::sqrt(128.0f);
    Run off = run_attention(q.x, k.x, v.x, scale, "0", stream);
    Run on = run_attention(q.x, k.x, v.x, scale, "1", stream);
    CHECK(on.launched == off.launched);
    CHECK(on.out == off.out);
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
}

TEST_CASE("split-K verify rows: each causal row equals the same token decoded alone, two dispatches per row") {
  if (!compute_available()) {
    return;
  }
  struct Case {
    int heads, kv_heads, width, keys, rows;
  };
  for (const Case& c : {Case{32, 8, 128, 500, 2}, Case{32, 8, 128, 2048, 4}, Case{32, 8, 128, 3000, 16}, Case{16, 4, 256, 700, 3}, Case{16, 16, 128, 130, 8}}) {
    Stream stream = gpu_stream();
    Stored q = make_bf16(pattern(static_cast<size_t>(c.heads) * c.rows * c.width, 5, 1.0f), Shape{1, c.heads, c.rows, c.width}, stream);
    Stored k = make_bf16(pattern(static_cast<size_t>(c.kv_heads) * c.keys * c.width, 6, 1.0f), Shape{1, c.kv_heads, c.keys, c.width}, stream);
    Stored v = make_bf16(pattern(static_cast<size_t>(c.kv_heads) * c.keys * c.width, 7, 1.0f), Shape{1, c.kv_heads, c.keys, c.width}, stream);
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.width));
    setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", "1", 1);
    // Pins the default: the route is on both with the flag unset and set
    // to "1"; "0" is the opt-out back to the composed route.
    for (const char* rows_env : {static_cast<const char*>(nullptr), "1"}) {
      if (rows_env) {
        setenv("MLX_OMARCHY_SDPA_SPLIT_ROWS", rows_env, 1);
      } else {
        unsetenv("MLX_OMARCHY_SDPA_SPLIT_ROWS");
      }
      uint64_t before = dispatches();
      array rows = fast::scaled_dot_product_attention(q.x, k.x, v.x, scale, -1, "causal", {}, std::nullopt, false, stream);
      rows.eval();
      omarchy::get_command_encoder(stream).synchronize();
      uint64_t launched = dispatches() - before;
      std::vector<float> got = flat(rows, stream);
      INFO("heads " << c.heads << " width " << c.width << " keys " << c.keys << " rows " << c.rows
           << " rows_env " << (rows_env ? rows_env : "unset"));
      if (!split_device_ready()) {
        printf("Skipping: split route not available on this device\n");
        break;
      }
      CHECK(launched == 2u * static_cast<uint64_t>(c.rows));
      for (int r = 0; r < c.rows; ++r) {
        const int visible = c.keys - c.rows + 1 + r;
        array qr = slice(q.x, Shape{0, 0, r, 0}, Shape{1, c.heads, r + 1, c.width}, stream);
        array kr = slice(k.x, Shape{0, 0, 0, 0}, Shape{1, c.kv_heads, visible, c.width}, stream);
        array vr = slice(v.x, Shape{0, 0, 0, 0}, Shape{1, c.kv_heads, visible, c.width}, stream);
        Run one = run_attention(qr, kr, vr, scale, "1", stream);
        for (int h = 0; h < c.heads; ++h) {
          for (int d = 0; d < c.width; ++d) {
            REQUIRE(got[(static_cast<size_t>(h) * c.rows + r) * c.width + d] == one.out[static_cast<size_t>(h) * c.width + d]);
          }
        }
      }
    }
    unsetenv("MLX_OMARCHY_SDPA_SPLIT_ROWS");
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
}

// The one-dispatch and split-ms decode routes with a mask and per-row sinks; false (and a skip line) when the
// device lacks them.
static bool masked_decode_routes_ready() {
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kMsFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool ready = (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
      caps.max_compute_work_group_invocations >= 1024u && caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16768u && (caps.subgroup_operations & kMsFeatures) == kMsFeatures &&
      omarchy::device(0).compute().binding_limit() >= 6u;
  if (!ready) {
    printf("Skipping: the decode SDPA mask and sinks routes are not available on this device\n");
  }
  return ready;
}

static uint32_t float_bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}

// An MTP verify round decodes its rows in one call: row r sees the keys up to its own position, and an additive -inf
// mask hides the later rows' keys. Greedy MTP emits plain decode's tokens only if every row's bits equal the same
// token decoded alone over its visible keys, whichever route each call takes: the one-dispatch kernel serves k_len <=
// 128, or q_len <= 2 up to 256 keys, and split-ms serves the rest. Inkling-2's shape: 24 query heads over 8 KV heads,
// per-row sinks. Two fold orders differ in a bf16 output only where their f32 values straddle a rounding step, so
// the cases sweep 1-, 2- and 3-block key counts with fresh data each (432 rows, 1.3 M outputs).
TEST_CASE("masked verify rows: each row of a multi-row masked decode SDPA equals the token decoded alone") {
  if (!compute_available() || !masked_decode_routes_ready()) {
    return;
  }
  constexpr int heads = 24;
  constexpr int kv_heads = 8;
  constexpr int width = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));
  struct Case {
    int keys, rows;
    uint32_t seed;
  };
  std::vector<Case> cases;
  for (int keys : {129, 130, 135, 140, 150, 160, 170, 176, 180, 192, 200, 208, 216, 224, 232, 240, 248, 250, 254,
                   255, 256, 257, 260, 300}) {
    for (int rows : {2, 3, 5, 8}) {
      cases.push_back(Case{keys, rows, static_cast<uint32_t>(31 + 8 * cases.size())});
    }
  }
  for (const Case& c : cases) {
    Stream stream = gpu_stream();
    Stored q = make_bf16(pattern(static_cast<size_t>(heads) * c.rows * width, c.seed, 1.0f),
                         Shape{1, heads, c.rows, width}, stream);
    Stored k = make_bf16(pattern(static_cast<size_t>(kv_heads) * c.keys * width, c.seed + 1, 1.0f),
                         Shape{1, kv_heads, c.keys, width}, stream);
    Stored v = make_bf16(pattern(static_cast<size_t>(kv_heads) * c.keys * width, c.seed + 2, 1.0f),
                         Shape{1, kv_heads, c.keys, width}, stream);
    std::vector<float> bias = pattern(static_cast<size_t>(heads) * c.rows * c.keys, c.seed + 3, 4.0f);
    for (int h = 0; h < heads; ++h) {
      for (int r = 0; r < c.rows; ++r) {
        for (int j = c.keys - c.rows + 1 + r; j < c.keys; ++j) {
          bias[(static_cast<size_t>(h) * c.rows + r) * c.keys + j] = -std::numeric_limits<float>::infinity();
        }
      }
    }
    Stored mask = make_bf16(bias, Shape{1, heads, c.rows, c.keys}, stream);
    Stored sinks =
        make_bf16(pattern(static_cast<size_t>(c.rows) * heads, c.seed + 4, 2.0f), Shape{c.rows, heads}, stream);
    std::vector<float> got =
        flat(fast::scaled_dot_product_attention(q.x, k.x, v.x, scale, -1, "", mask.x, sinks.x, false, stream), stream);
    for (int r = 0; r < c.rows; ++r) {
      const int visible = c.keys - c.rows + 1 + r;
      array qr = slice(q.x, Shape{0, 0, r, 0}, Shape{1, heads, r + 1, width}, stream);
      array kr = slice(k.x, Shape{0, 0, 0, 0}, Shape{1, kv_heads, visible, width}, stream);
      array vr = slice(v.x, Shape{0, 0, 0, 0}, Shape{1, kv_heads, visible, width}, stream);
      array mr = slice(mask.x, Shape{0, 0, r, 0}, Shape{1, heads, r + 1, visible}, stream);
      array sr = reshape(slice(sinks.x, Shape{r, 0}, Shape{r + 1, heads}, stream), Shape{heads}, stream);
      std::vector<float> want =
          flat(fast::scaled_dot_product_attention(qr, kr, vr, scale, -1, "", mr, sr, false, stream), stream);
      size_t mismatches = 0;
      for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < width; ++d) {
          mismatches += float_bits(got[(static_cast<size_t>(h) * c.rows + r) * width + d]) !=
              float_bits(want[static_cast<size_t>(h) * width + d]);
        }
      }
      INFO("keys " << c.keys << " rows " << c.rows << " row " << r << " visible " << visible);
      CHECK(mismatches == 0u);
    }
  }
}

// A sink far above every score makes each block's exp(m_b - max) underflow to 0, so with negative values each
// block's term is -0. Split-ms pass 2 adds the terms to a +0 accumulator and writes +0; the token decoded alone
// (one-dispatch kernel, two blocks) must write +0 too.
TEST_CASE("masked verify rows: a sink that drowns both key blocks still gives split-ms's +0") {
  if (!compute_available() || !masked_decode_routes_ready()) {
    return;
  }
  constexpr int heads = 24;
  constexpr int kv_heads = 8;
  constexpr int width = 128;
  constexpr int keys = 200;
  constexpr int rows = 3;
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));
  Stream stream = gpu_stream();
  Stored q = make_bf16(pattern(static_cast<size_t>(heads) * rows * width, 7, 0.01f), Shape{1, heads, rows, width},
                       stream);
  Stored k = make_bf16(pattern(static_cast<size_t>(kv_heads) * keys * width, 8, 0.01f),
                       Shape{1, kv_heads, keys, width}, stream);
  Stored v = make_bf16(std::vector<float>(static_cast<size_t>(kv_heads) * keys * width, -1.0f),
                       Shape{1, kv_heads, keys, width}, stream);
  std::vector<float> bias(static_cast<size_t>(heads) * rows * keys, 0.0f);
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      for (int j = keys - rows + 1 + r; j < keys; ++j) {
        bias[(static_cast<size_t>(h) * rows + r) * keys + j] = -std::numeric_limits<float>::infinity();
      }
    }
  }
  Stored mask = make_bf16(bias, Shape{1, heads, rows, keys}, stream);
  Stored sinks = make_bf16(std::vector<float>(static_cast<size_t>(rows) * heads, 120.0f), Shape{rows, heads}, stream);
  std::vector<float> got =
      flat(fast::scaled_dot_product_attention(q.x, k.x, v.x, scale, -1, "", mask.x, sinks.x, false, stream), stream);
  size_t not_plus_zero = 0;
  for (float x : got) {
    not_plus_zero += float_bits(x) != 0u;
  }
  CHECK(not_plus_zero == 0u);
  for (int r = 0; r < rows; ++r) {
    const int visible = keys - rows + 1 + r;
    array qr = slice(q.x, Shape{0, 0, r, 0}, Shape{1, heads, r + 1, width}, stream);
    array kr = slice(k.x, Shape{0, 0, 0, 0}, Shape{1, kv_heads, visible, width}, stream);
    array vr = slice(v.x, Shape{0, 0, 0, 0}, Shape{1, kv_heads, visible, width}, stream);
    array mr = slice(mask.x, Shape{0, 0, r, 0}, Shape{1, heads, r + 1, visible}, stream);
    array sr = reshape(slice(sinks.x, Shape{r, 0}, Shape{r + 1, heads}, stream), Shape{heads}, stream);
    std::vector<float> want =
        flat(fast::scaled_dot_product_attention(qr, kr, vr, scale, -1, "", mr, sr, false, stream), stream);
    size_t mismatches = 0;
    for (int h = 0; h < heads; ++h) {
      for (int d = 0; d < width; ++d) {
        mismatches += float_bits(got[(static_cast<size_t>(h) * rows + r) * width + d]) !=
            float_bits(want[static_cast<size_t>(h) * width + d]);
      }
    }
    INFO("row " << r << " visible " << visible);
    CHECK(mismatches == 0u);
  }
}

TEST_CASE("split-K P1KV: float64 accuracy gate and two-dispatch count across HD=128/256 and BK=32/64/128") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  const bool shuffle_ready =
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u;
  struct ShapeCase {
    int heads, kv_heads, width, keys;
    bool one_hot;
  };
  for (const ShapeCase& sc : {
           ShapeCase{32, 8, 128, 1, false},
           ShapeCase{32, 8, 128, 17, false},
           ShapeCase{32, 8, 128, 31, false},
           ShapeCase{32, 8, 128, 33, false},
           ShapeCase{32, 8, 128, 65, true},
           ShapeCase{32, 8, 128, 513, false},
           ShapeCase{16, 4, 256, 17, false},
           ShapeCase{16, 4, 256, 65, true},
           ShapeCase{16, 4, 256, 513, false},
       }) {
    Stream stream = gpu_stream();
    Stored q = make_bf16(
        pattern(static_cast<size_t>(sc.heads) * sc.width, 11, 1.0f),
        Shape{1, sc.heads, 1, sc.width},
        stream);
    std::vector<float> k_host =
        pattern(static_cast<size_t>(sc.kv_heads) * sc.keys * sc.width, 23, 1.0f);
    std::vector<float> v_host =
        pattern(static_cast<size_t>(sc.kv_heads) * sc.keys * sc.width, 37, 1.0f);
    if (sc.one_hot) {
      std::fill(k_host.begin(), k_host.end(), 0.0f);
      for (size_t i = 0; i != v_host.size(); ++i) {
        size_t key = (i / sc.width) % sc.keys;
        v_host[i] = (i % sc.width) == (key % sc.width) ? 1.0f : 0.0f;
      }
    }
    Stored k = make_bf16(k_host, Shape{1, sc.kv_heads, sc.keys, sc.width}, stream);
    Stored v = make_bf16(v_host, Shape{1, sc.kv_heads, sc.keys, sc.width}, stream);
    const float scale = 1.0f / std::sqrt(static_cast<float>(sc.width));
    std::vector<double> ref = reference(
        q.values, k.values, v.values, sc.heads, sc.kv_heads, sc.keys, sc.keys, 0, sc.width, scale);
    Run baseline = run_attention(q.x, k.x, v.x, scale, "0", stream);
    Errors e_base = error_against(baseline.out, ref);
    double rounding = 0.0;
    for (double r : ref) {
      rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
    }
    for (const char* bk : {"32", "64", "128"}) {
      setenv("MLX_OMARCHY_SDPA_SPLIT_P1KV", bk, 1);
      Run p1kv = run_attention(q.x, k.x, v.x, scale, "1", stream);
      unsetenv("MLX_OMARCHY_SDPA_SPLIT_P1KV");
      Errors e_p1kv = error_against(p1kv.out, ref);
      INFO("width=" << sc.width << " keys=" << sc.keys << " bk=" << bk);
      CHECK(e_p1kv.max <= e_base.max + 2.0 * rounding + 1e-6);
      CHECK(e_p1kv.mean <= e_base.mean + 0.25 * rounding + 1e-7);
      CHECK(e_p1kv.max <= 3.0 * rounding + 1e-5);
      if (split_device_ready() && (sc.width == 256 || shuffle_ready)) {
        CHECK(p1kv.launched == 2);
      }
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
}

TEST_CASE("online-softmax 1-dispatch SDPA: default gating, float64 accuracy, and single-dispatch count") {
  set_policy_override("MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS");
  CHECK(omarchy::sdpa_online_default("Apple M1 Max (G13C C0)", 512u, 128));
  CHECK(omarchy::sdpa_online_default("Apple M1 Max (G13C C0)", 2304u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M1 Max (G13C C0)", 2305u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M1 Max (G13C C0)", 512u, 256));
  CHECK(omarchy::sdpa_online_default("Apple M1 (G13G B1)", 512u, 128));
  CHECK(omarchy::sdpa_online_default("Apple M1 (G13G B1)", 2304u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M1 (G13G B1)", 2305u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M1 (G13G B1)", 512u, 256));
  CHECK(omarchy::sdpa_online_default("Apple M2 Max (G14C B1)", 512u, 128));
  CHECK(omarchy::sdpa_online_default("Apple M2 Max (G14C B1)", 8448u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M2 Max (G14C B1)", 8449u, 128));
  CHECK(omarchy::sdpa_online_default("Apple M2 Max (G14C B1)", 512u, 256));
  CHECK(omarchy::sdpa_online_default("Apple M2 Max (G14C B1)", 1024u, 256));
  CHECK(!omarchy::sdpa_online_default("Apple M2 Max (G14C B1)", 1025u, 256));
  CHECK(omarchy::sdpa_online_default("Apple M6 (G18G B1)", 2305u, 128));
  CHECK(omarchy::sdpa_online_default("Apple M6 (G18G B1)", 8448u, 128));
  CHECK(!omarchy::sdpa_online_default("Apple M6 (G18G B1)", 8449u, 128));
  CHECK(omarchy::sdpa_online_default("Apple M6 (G18G B1)", 1024u, 256));
  CHECK(!omarchy::sdpa_online_default("Apple M6 (G18G B1)", 1025u, 256));
  // BMG G21 (Intel Arc Pro B60 eGPU): online replaces the native decode
  // route below 512 keys and wins the Split-K band through the measured
  // 3071-key cap (receipt 2026-12-08-b60-sdpa-online). HD=256 measured
  // +5.5%/+7.0% decode at ctx512/2048 and +2.4%/+1.9% at ctx~2.4k/3.9k on
  // Qwen3.5-4B-4bit (receipt w7Z-jw16-b60-hd256-online), admitted through
  // its measured boundary 5023.
  CHECK(omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 3071u, 128));
  CHECK(!omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 3072u, 128));
  CHECK(omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 512u, 256));
  CHECK(omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 5023u, 256));
  CHECK(!omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 5024u, 256));
  // RTX 5060 Ti (proprietary 620.73.04): HD=128 admitted through the
  // no-crossover 17408 cap; HD=256 measured +42% at ctx2048 and +156%
  // at ctx8000 on Qwen3.5-4B-4bit (receipt
  // w7Z-jw16-5060ti-hd256-online), admitted through the measured
  // boundary 7959.
  CHECK(omarchy::sdpa_online_default("NVIDIA GeForce RTX 5060 Ti", 17408u, 128));
  CHECK(!omarchy::sdpa_online_default("NVIDIA GeForce RTX 5060 Ti", 17409u, 128));
  CHECK(omarchy::sdpa_online_default("NVIDIA GeForce RTX 5060 Ti", 512u, 256));
  CHECK(omarchy::sdpa_online_default("NVIDIA GeForce RTX 5060 Ti", 7959u, 256));
  CHECK(!omarchy::sdpa_online_default("NVIDIA GeForce RTX 5060 Ti", 7960u, 256));
  // The environment cap overrides the part entry.
  set_policy_override("MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS", "2048");
  CHECK(omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 2048u, 128));
  CHECK(!omarchy::sdpa_online_default("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)", 2049u, 128));
  set_policy_override("MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS");

  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kOnlineFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool online_sg32_ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16768u &&
      (caps.subgroup_operations & kOnlineFeatures) == kOnlineFeatures;
  const bool online_sg16_ready = caps.subgroup_size == 32u &&
      caps.max_compute_work_group_invocations >= 512u &&
      caps.max_compute_work_group_size[0] >= 512u &&
      caps.max_compute_shared_memory_size >= 8384u &&
      (caps.subgroup_operations & kOnlineFeatures) == kOnlineFeatures;
  struct ShapeCase {
    int heads, kv_heads, width, keys;
    bool one_hot;
  };
  for (const ShapeCase& sc : {
           ShapeCase{32, 8, 128, 1, false},
           ShapeCase{32, 8, 128, 15, false},
           ShapeCase{32, 8, 128, 31, false},
           ShapeCase{32, 8, 128, 32, false},
           ShapeCase{32, 8, 128, 33, false},
           ShapeCase{32, 8, 128, 65, true},
           ShapeCase{32, 8, 128, 513, false},
           ShapeCase{32, 8, 128, 544, false},
           ShapeCase{32, 8, 128, 2048, false},
           ShapeCase{32, 8, 128, 2305, false},
           ShapeCase{32, 8, 128, 4097, false},
           ShapeCase{32, 8, 128, 8448, false},
           ShapeCase{8, 2, 256, 1, false},
           ShapeCase{8, 2, 256, 15, false},
           ShapeCase{8, 2, 256, 16, false},
           ShapeCase{8, 2, 256, 17, false},
           ShapeCase{8, 2, 256, 31, false},
           ShapeCase{8, 2, 256, 32, false},
           ShapeCase{8, 2, 256, 33, false},
           ShapeCase{8, 2, 256, 65, true},
           ShapeCase{8, 2, 256, 513, false},
           ShapeCase{16, 4, 256, 17, false},
           ShapeCase{16, 4, 256, 544, false},
       }) {
    Stream stream = gpu_stream();
    Stored q = make_bf16(
        pattern(static_cast<size_t>(sc.heads) * sc.width, 11, 1.0f),
        Shape{1, sc.heads, 1, sc.width},
        stream);
    std::vector<float> k_host =
        pattern(static_cast<size_t>(sc.kv_heads) * sc.keys * sc.width, 23, 1.0f);
    std::vector<float> v_host =
        pattern(static_cast<size_t>(sc.kv_heads) * sc.keys * sc.width, 37, 1.0f);
    if (sc.one_hot) {
      std::fill(k_host.begin(), k_host.end(), 0.0f);
      for (size_t i = 0; i != v_host.size(); ++i) {
        size_t key = (i / sc.width) % sc.keys;
        v_host[i] = (i % sc.width) == (key % sc.width) ? 1.0f : 0.0f;
      }
    }
    Stored k = make_bf16(k_host, Shape{1, sc.kv_heads, sc.keys, sc.width}, stream);
    Stored v = make_bf16(v_host, Shape{1, sc.kv_heads, sc.keys, sc.width}, stream);
    const float scale = 1.0f / std::sqrt(static_cast<float>(sc.width));
    std::vector<double> ref = reference(
        q.values, k.values, v.values, sc.heads, sc.kv_heads, sc.keys, sc.keys, 0, sc.width, scale);
    setenv("MLX_OMARCHY_SDPA_ONLINE", "0", 1);
    Run baseline = run_attention(q.x, k.x, v.x, scale, "0", stream);
    Errors e_base = error_against(baseline.out, ref);
    double rounding = 0.0;
    for (double r : ref) {
      rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
    }
    setenv("MLX_OMARCHY_SDPA_ONLINE", "1", 1);
    Run online = run_attention(q.x, k.x, v.x, scale, "1", stream);
    unsetenv("MLX_OMARCHY_SDPA_ONLINE");
    Errors e_online = error_against(online.out, ref);
    INFO("width=" << sc.width << " keys=" << sc.keys << " mode=sg32");
    CHECK(e_online.max <= e_base.max + 2.0 * rounding + 1e-6);
    CHECK(e_online.mean <= e_base.mean + 0.25 * rounding + 1e-7);
    CHECK(e_online.max <= 3.0 * rounding + 1e-5);
    if (online_sg32_ready) {
      CHECK(online.launched == 1);
    }
    if (sc.width == 256) {
      setenv("MLX_OMARCHY_SDPA_ONLINE", "16", 1);
      Run online16 = run_attention(q.x, k.x, v.x, scale, "1", stream);
      unsetenv("MLX_OMARCHY_SDPA_ONLINE");
      Errors e_online16 = error_against(online16.out, ref);
      INFO("width=" << sc.width << " keys=" << sc.keys << " mode=sg16");
      CHECK(e_online16.max <= e_base.max + 2.0 * rounding + 1e-6);
      CHECK(e_online16.mean <= e_base.mean + 0.25 * rounding + 1e-7);
      CHECK(e_online16.max <= 3.0 * rounding + 1e-5);
      if (online_sg16_ready) {
        CHECK(online16.launched == 1);
      }
    }
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
}

// Even double precision loses a small dot product if the common BF16
// offset is added first. Include the optional sink in the same translation.
static double attention_bias_origin(
    const std::vector<float>* mask,
    const std::vector<float>* sinks,
    int head,
    int mask_head,
    int keys) {
  if (!mask) {
    return 0.0;
  }
  auto begin = mask->begin() + static_cast<size_t>(mask_head) * keys;
  double high = *std::max_element(begin, begin + keys);
  if (sinks) {
    high = std::max(high, static_cast<double>((*sinks)[head]));
  }
  return std::isfinite(high) ? high : 0.0;
}

static void set_finite_floor_mask(std::vector<float>& mask, int keys) {
  if (keys < 2 || mask.size() < static_cast<size_t>(keys)) {
    throw std::invalid_argument("finite-floor mask needs at least two keys");
  }
  // Keys 0 and 32 share a subgroup. Scaling either bias before subtracting
  // the max used to turn both into -inf and poison even the visible key.
  // Other heads have equal biases and must retain their QK differences.
  std::fill(mask.begin(), mask.end(), -0x1.fep127f);
  mask[1] = -std::numeric_limits<float>::infinity();
  mask[keys - 1] = 0.0f;
}

TEST_CASE("finite-floor test mask rejects missing keys") {
  std::vector<float> mask;
  CHECK_THROWS_AS(set_finite_floor_mask(mask, 0), std::invalid_argument);
  mask.resize(1);
  CHECK_THROWS_AS(set_finite_floor_mask(mask, 1), std::invalid_argument);
  CHECK_THROWS_AS(set_finite_floor_mask(mask, 2), std::invalid_argument);
}

TEST_CASE("online decode SDPA with additive mask and sinks matches fp64 reference and composed route") {
  if (!compute_available()) {
    return;
  }
  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags kOnlineFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool online_ms_ready =
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16768u &&
      (caps.subgroup_operations & kOnlineFeatures) == kOnlineFeatures &&
      omarchy::device(0).compute().binding_limit() >= 6u;

  auto ref_mask_sinks = [](const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v,
                           const std::vector<float>* mask,
                           int mask_heads,
                           const std::vector<float>* sinks,
                           int heads,
                           int kv_heads,
                           int keys,
                           int width,
                           double scale) {
    std::vector<double> out(static_cast<size_t>(heads) * width, 0.0);
    const int group = heads / kv_heads;
    for (int h = 0; h < heads; ++h) {
      const int kvh = h / group;
      const int mh = (mask_heads == 1) ? 0 : h;
      const double origin = attention_bias_origin(mask, sinks, h, mh, keys);
      std::vector<double> scores(keys);
      double mx = -std::numeric_limits<double>::infinity();
      for (int j = 0; j < keys; ++j) {
        double mval = mask ? static_cast<double>((*mask)[static_cast<size_t>(mh) * keys + j]) : 0.0;
        if (std::isinf(mval) && mval < 0.0) {
          scores[j] = -std::numeric_limits<double>::infinity();
          continue;
        }
        double dot = 0.0;
        const float* kr = &k[(static_cast<size_t>(kvh) * keys + j) * width];
        for (int d = 0; d < width; ++d) {
          dot += static_cast<double>(q[static_cast<size_t>(h) * width + d]) * kr[d];
        }
        scores[j] = dot * scale + (mval - origin);
        mx = std::max(mx, scores[j]);
      }
      double sink_val = -std::numeric_limits<double>::infinity();
      if (sinks != nullptr) {
        sink_val = static_cast<double>((*sinks)[h]) - origin;
        mx = std::max(mx, sink_val);
      }
      if (mx == -std::numeric_limits<double>::infinity()) {
        continue;
      }
      double sum = (sinks != nullptr) ? std::exp(sink_val - mx) : 0.0;
      std::vector<double> acc(width, 0.0);
      for (int j = 0; j < keys; ++j) {
        if (std::isinf(scores[j]) && scores[j] < 0.0) {
          continue;
        }
        double p = std::exp(scores[j] - mx);
        sum += p;
        const float* vr = &v[(static_cast<size_t>(kvh) * keys + j) * width];
        for (int d = 0; d < width; ++d) {
          acc[d] += p * static_cast<double>(vr[d]);
        }
      }
      for (int d = 0; d < width; ++d) {
        out[static_cast<size_t>(h) * width + d] = acc[d] / sum;
      }
    }
    return out;
  };

  struct Case {
    int heads;
    int kv_heads;
    int keys;
    bool use_mask;
    bool broadcast_mask;
    bool use_sinks;
    bool causal_no_mask;
    bool all_masked;
    bool finite_floor = false;
    bool absent_sink = false;
  };
  const std::vector<Case> cases{
      {24, 8, 1,    true,  false, true,  false, false},
      {24, 8, 15,   true,  false, true,  false, false},
      {24, 8, 31,   true,  false, true,  false, false},
      {24, 8, 32,   true,  false, true,  false, false},
      {24, 8, 33,   true,  false, true,  false, false},
      {24, 8, 256,  true,  false, true,  false, false},
      {24, 8, 1024, true,  false, true,  false, false},
      {24, 8, 2048, true,  false, true,  false, false},
      {24, 8, 65,   false, false, true,  false, false},
      {24, 8, 65,   false, false, true,  true,  false},
      {24, 8, 65,   true,  false, false, false, false},
      {24, 8, 65,   true,  true,  false, false, false},
      {24, 8, 64,   true,  false, true,  false, true},
      {24, 8, 64,   true,  false, false, false, true},
      {24, 8, 64,   true,  false, true,  false, true, false, true},
      // 257 keys exceed SingleMs and GQA ratio 5 excludes SplitMs.
      {5, 1, 257, true, false, false, false, false, true},
  };
  const int width = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));

  for (const Case& c : cases) {
    Stream stream = gpu_stream();
    Stored q = make_bf16(
        pattern(static_cast<size_t>(c.heads) * width, 101 + c.keys, 1.0f),
        Shape{1, c.heads, 1, width}, stream);
    Stored k = make_bf16(
        pattern(static_cast<size_t>(c.kv_heads) * c.keys * width, 203 + c.keys, 1.0f),
        Shape{1, c.kv_heads, c.keys, width}, stream);
    Stored v = make_bf16(
        pattern(static_cast<size_t>(c.kv_heads) * c.keys * width, 307 + c.keys, 1.0f),
        Shape{1, c.kv_heads, c.keys, width}, stream);

    const int mask_heads = c.broadcast_mask ? 1 : c.heads;
    std::optional<Stored> mask_st;
    if (c.use_mask) {
      std::vector<float> m_host =
          pattern(static_cast<size_t>(mask_heads) * c.keys, 409 + c.keys, 2.0f);
      for (int h = 0; h < mask_heads; ++h) {
        for (int j = 0; j < c.keys; ++j) {
          if (c.all_masked || (c.keys > 32 && j < c.keys / 4)) {
            m_host[static_cast<size_t>(h) * c.keys + j] =
                -std::numeric_limits<float>::infinity();
          }
        }
      }
      if (c.finite_floor) {
        set_finite_floor_mask(m_host, c.keys);
      }
      mask_st = make_bf16(m_host, Shape{1, mask_heads, 1, c.keys}, stream);
    }
    std::optional<Stored> sinks_st;
    if (c.use_sinks) {
      auto host = pattern(static_cast<size_t>(c.heads), 509 + c.keys, 2.5f);
      if (c.absent_sink) {
        std::fill(host.begin(), host.end(), -std::numeric_limits<float>::infinity());
      }
      sinks_st = make_bf16(host, Shape{c.heads}, stream);
    }

    std::vector<double> ref = ref_mask_sinks(
        q.values, k.values, v.values,
        mask_st ? &mask_st->values : nullptr, mask_heads,
        sinks_st ? &sinks_st->values : nullptr,
        c.heads, c.kv_heads, c.keys, width, scale);

    auto run_sdpa = [&](const char* online_flag) {
      if (online_flag != nullptr) {
        setenv("MLX_OMARCHY_SDPA_ONLINE", online_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_SDPA_ONLINE");
      }
      unsetenv("MLX_OMARCHY_SDPA_DECODE");
      const uint64_t before = dispatches();
      array out = fast::scaled_dot_product_attention(
          q.x, k.x, v.x, scale, -1,
          c.causal_no_mask ? "causal" : "",
          mask_st ? std::optional<array>(mask_st->x) : std::nullopt,
          sinks_st ? std::optional<array>(sinks_st->x) : std::nullopt,
          false,
          stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t launched = dispatches() - before;
      const int64_t kid = omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv("MLX_OMARCHY_SDPA_ONLINE");
      return std::tuple{flat(out, stream), launched, kid};
    };

    auto [base_out, base_disp, base_kid] = run_sdpa("0");
    auto [fast_out, fast_disp, fast_kid] = run_sdpa(nullptr);
    (void)base_disp;
    (void)base_kid;

    double rounding = 0.0;
    for (double r : ref) {
      rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
    }
    Errors e_base = error_against(base_out, ref);
    Errors e_fast = error_against(fast_out, ref);
    INFO("keys=" << c.keys << " mask=" << c.use_mask << " bcast=" << c.broadcast_mask
         << " sinks=" << c.use_sinks << " all_masked=" << c.all_masked);
    for (float x : fast_out) {
      CHECK(std::isfinite(x));
    }
    if (c.all_masked) {
      for (float x : base_out) {
        CHECK_EQ(x, 0.0f);
      }
      CHECK(e_fast.max == 0.0);
    } else {
      CHECK(e_fast.max <= e_base.max + 2.0 * rounding + 1e-6);
      CHECK(e_fast.mean <= e_base.mean + 0.25 * rounding + 1e-7);
      CHECK(e_fast.max <= 3.0 * rounding + 1e-5);
    }
    if (online_ms_ready) {
      // Route table (q_len==1): k_len<=256 -> Wave 9H single-dispatch Ms
      // kernel; k_len>=512 -> Wave 5D/6C split-Ms (P1+P2), which replaced
      // the serial online kernel. The composed online MaskSinks kernel is
      // the fallback when both Ms routes decline.
      if (c.finite_floor) {
        CHECK_EQ(fast_disp, 1u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeOnlineMaskSinksSg32BF16Hd128));
      } else if (c.keys <= 256) {
        CHECK_EQ(fast_disp, 1u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeSingleMsBF16Hd128));
      } else {
        CHECK_EQ(fast_disp, 2u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeSplitMsP2BF16Hd128));
      }
    }
  }
}
TEST_CASE("omarchy fast::depth_attention fused shader matches fallback") {
  if (!gpu::is_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::device(0);
  const auto& caps = dev.capabilities();
  const bool fused_ready =
      dev.compute().binding_limit() >= 4u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 1152u;
  const char* sg32_env = std::getenv("MLX_OMARCHY_INKLING_SG32");
  const bool sg32_on =
      !(sg32_env != nullptr && std::strcmp(sg32_env, "0") == 0);
  const char* depth_env = std::getenv("MLX_OMARCHY_INKLING_DEPTH_SPLIT");
  const bool depth_split =
      sg32_on &&
      !(depth_env != nullptr && std::strcmp(depth_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 4u &&
      caps.max_compute_shared_memory_size >= 64u;

  struct Case {
    int K;
    int B;
    int L;
    int Q;
    int D;
    bool sliced;
  };
  const std::vector<Case> cases{
      {1, 1, 1, 1, 2304, false},
      {1, 1, 1, 3, 2304, false},
      {4, 1, 1, 4, 2304, false},
      {8, 1, 1, 3, 2304, false},
      {15, 1, 1, 1, 256, false},
      {31, 1, 1, 2, 128, false},
      {4, 2, 5, 4, 300, false},
      {3, 1, 4, 3, 257, true},
  };

  uint32_t seed = 20261201u;
  auto next_val = [&]() -> float {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * 1.5f;
  };

  for (const auto& sc : cases) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(sc.D));
    const int k_alloc = sc.sliced ? sc.K + 2 : sc.K;
    const int d_alloc = sc.sliced ? sc.D + 7 : sc.D;
    std::vector<float> b_raw(
        static_cast<size_t>(k_alloc) * sc.B * sc.L * d_alloc);
    std::vector<float> p_raw(static_cast<size_t>(sc.B) * sc.L * d_alloc);
    std::vector<float> q_raw(static_cast<size_t>(sc.Q + (sc.sliced ? 1 : 0)) * d_alloc);
    for (float& v : b_raw) v = next_val();
    for (float& v : p_raw) v = next_val();
    for (float& v : q_raw) v = next_val();

    array b(b_raw.data(), Shape{k_alloc, sc.B, sc.L, d_alloc}, float32);
    array p(p_raw.data(), Shape{sc.B, sc.L, d_alloc}, float32);
    array q(q_raw.data(), Shape{sc.Q + (sc.sliced ? 1 : 0), d_alloc}, float32);
    if (sc.sliced) {
      b = slice(b, Shape{1, 0, 0, 3}, Shape{1 + sc.K, sc.B, sc.L, 3 + sc.D}, stream);
      p = slice(p, Shape{0, 0, 2}, Shape{sc.B, sc.L, 2 + sc.D}, stream);
      q = slice(q, Shape{1, 1}, Shape{1 + sc.Q, 1 + sc.D}, stream);
    }

    setenv("MLX_OMARCHY_DEPTH_ATTENTION", "0", 1);
    array ref = fast::depth_attention(b, p, q, scale, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_DEPTH_ATTENTION");

    const uint64_t disp_before = dispatches();
    array fused = fast::depth_attention(b, p, q, scale, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t disp_count = dispatches() - disp_before;

    const auto ref_v = flat(ref, stream);
    const auto fused_v = flat(fused, stream);
    REQUIRE(fused_v.size() == ref_v.size());
    double max_abs = 0.0;
    for (size_t i = 0; i < ref_v.size(); ++i) {
      max_abs = std::max(max_abs, std::abs(double(fused_v[i]) - double(ref_v[i])));
    }
    INFO("K=" << sc.K << " B=" << sc.B << " L=" << sc.L
              << " Q=" << sc.Q << " D=" << sc.D << " sliced=" << sc.sliced
              << " max_abs=" << max_abs << " disp=" << disp_count);
    CHECK(max_abs < 1e-5);
    if (fused_ready && !sc.sliced) {
      const char* vec4_env = std::getenv("MLX_OMARCHY_INKLING_DEPTH_VEC4");
      const bool vec4_on =
          !(vec4_env != nullptr && std::strcmp(vec4_env, "0") == 0);
      const bool split_forced =
          depth_env != nullptr && std::strcmp(depth_env, "1") == 0;
      const bool vec4_active = depth_split && vec4_on && !split_forced &&
          sc.D <= 3072 && (sc.D & 3) == 0 &&
          caps.max_compute_shared_memory_size >= 1152u;
      const bool dch = (sc.D + 255) / 256 > 1;
      const bool rows = static_cast<size_t>(sc.B) * sc.L * sc.Q <= 32u;
      CHECK(disp_count == (!vec4_active && depth_split && dch && rows ? 2u : 1u));
    }
  }
}

TEST_CASE("omarchy depth attention vec4: the q-major grid is byte-identical to the (N, Q) grid") {
  if (!gpu::is_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);
  struct Case {
    int K;
    int N;
    int Q;
    int D;
  };
  // N > 1 and Q > 1 take the q-major grid. D = 1028 and 2304 leave the second
  // and third vec4 lanes partly idle; K = 9 runs the 4-state loop plus a tail.
  const Case cases[] = {{3, 5, 3, 2304}, {9, 17, 4, 1028}, {1, 2, 2, 256}, {5, 33, 8, 3072}};
  uint32_t seed = 20261207u;
  auto make = [&](const Shape& shape, Dtype dt) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    const std::vector<float> buf = pattern(n, seed++, 1.5f);
    return astype(array(buf.data(), shape, float32), dt, stream);
  };
  for (const auto& c : cases) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    array blocks = make({c.K, 1, c.N, c.D}, float32);
    array partial = make({1, c.N, c.D}, float32);
    array queries = make({c.Q, c.D}, float32);
    array nw = make({c.Q, c.D}, bfloat16);
    eval({blocks, partial, queries, nw});
    for (bool norm : {false, true}) {
      auto run = [&](const char* q_major) {
        setenv("MLX_OMARCHY_INKLING_DEPTH_QMAJOR", q_major, 1);
        const uint64_t d0 = dispatches();
        array out = norm
            ? fast::depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6f, stream)
            : fast::depth_attention(blocks, partial, queries, scale, stream);
        out.eval();
        omarchy::get_command_encoder(stream).synchronize();
        const uint64_t disp = dispatches() - d0;
        unsetenv("MLX_OMARCHY_INKLING_DEPTH_QMAJOR");
        return std::make_pair(flat(out, stream), disp);
      };
      const auto pinned = run("0");
      const auto q_major = run("1");
      INFO("K=" << c.K << " N=" << c.N << " Q=" << c.Q << " D=" << c.D << " norm=" << norm);
      CHECK(q_major.second == pinned.second);
      REQUIRE(q_major.first.size() == pinned.first.size());
      CHECK(std::memcmp(q_major.first.data(), pinned.first.data(),
                        pinned.first.size() * sizeof(float)) == 0);
    }
  }
}

TEST_CASE("omarchy message gate batches: each token of an N <= 8 batch matches its N == 1 bits") {
  if (!gpu::is_available()) {
    return;
  }
  unsetenv("MLX_OMARCHY_INKLING_MG_ROWINV");
  const Stream stream = default_stream(Device::gpu);
  constexpr int D = 2304;
  constexpr int R = 64;
  constexpr int kMaxN = 8;
  // The pre-change batch kernels differed from the N == 1 kernels on about
  // 0.5-3% of rows; 100 trials at varied scales expose that every time.
  constexpr int kTrials = 100;
  array w = astype(array(pattern(R * 2 * D, 20261211u, 0.05f).data(), Shape{R, 2 * D}, float32),
                   bfloat16, stream);
  array wf = array(pattern(D * R, 20261212u, 0.1f).data(), Shape{D, R}, float32);
  array wm = array(pattern(D * R, 20261213u, 0.1f).data(), Shape{D, R}, float32);
  eval({w, wf, wm});
  using K = omarchy::ComputeKernel;
  // Runs one op and reports its last kernel and output bits.
  auto run = [&](array out) {
    out.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const auto kernel = static_cast<K>(omarchy::trace::counters().last_dispatched_kernel.load());
    return std::make_pair(kernel, flat(out, stream));
  };
  int pre_diff = 0, post_diff = 0, rows_checked = 0;
  K pre_single = K::Count, post_single = K::Count;
  for (int t = 0; t < kTrials; ++t) {
    const float amp = 0.1f * std::pow(300.0f, static_cast<float>(t) / kTrials);
    array h(pattern(kMaxN * D, 3000u + 3u * t, amp).data(), Shape{kMaxN, D}, float32);
    array m(pattern(kMaxN * D, 3001u + 3u * t, amp).data(), Shape{kMaxN, D}, float32);
    array st = astype(array(pattern(kMaxN * R, 3002u + 3u * t, 1.0f).data(), Shape{kMaxN, R}, float32),
                      bfloat16, stream);
    eval({h, m, st});
    auto rows = [&](const array& a, int first, int n) {
      return slice(a, Shape{first, 0}, Shape{first + n, a.shape(1)}, stream);
    };
    auto pre = [&](int first, int n) {
      return run(fast::inkling_message_gate_pre_down(rows(h, first, n), rows(m, first, n), w, 1e-6f, stream));
    };
    auto post = [&](int first, int n) {
      return run(fast::inkling_message_gate_post(
          rows(st, first, n), wf, wm, rows(h, first, n), rows(m, first, n), stream));
    };
    std::vector<std::pair<K, std::vector<float>>> pre1, post1;
    for (int i = 0; i < kMaxN; ++i) {
      pre1.push_back(pre(i, 1));
      post1.push_back(post(i, 1));
    }
    pre_single = pre1[0].first;
    post_single = post1[0].first;
    const bool pre_vec4 = pre_single == K::InklingMessageGatePreDownR2Vec4Sg32BF16 ||
        pre_single == K::InklingMessageGatePreDownVec4Sg32BF16;
    const bool post_vec2 = post_single == K::InklingMessageGatePostR64Vec2Sg32F32;
    for (int n = 2; n <= kMaxN; ++n) {
      const auto pre_n = pre(0, n);
      const auto post_n = post(0, n);
      INFO("trial=" << t << " n=" << n);
      // The bit contract covers the vec4 pre-down and R64 vec2 post routes;
      // other routes (fast parts, unbacked capabilities) only owe accuracy.
      if (pre_vec4) {
        CHECK(pre_n.first == pre_single);
      }
      if (post_vec2) {
        CHECK(post_n.first == K::InklingMessageGatePostBatch4R64Vec2Sg32F32);
      }
      for (int i = 0; i < n; ++i) {
        ++rows_checked;
        if (pre_vec4 &&
            std::memcmp(pre_n.second.data() + i * R, pre1[i].second.data(), R * sizeof(float)) != 0) {
          ++pre_diff;
        }
        if (post_vec2 &&
            std::memcmp(post_n.second.data() + i * D, post1[i].second.data(), D * sizeof(float)) != 0) {
          ++post_diff;
        }
      }
    }
  }
  INFO("rows=" << rows_checked << " pre kernel=" << static_cast<int>(pre_single)
               << " post kernel=" << static_cast<int>(post_single));
  CHECK(pre_diff == 0);
  CHECK(post_diff == 0);
}

TEST_CASE("omarchy fast::inkling_* Track A fused shaders match fallback") {
  if (!gpu::is_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::device(0);
  const auto& caps = dev.capabilities();
  const bool fused_ready =
      dev.compute().binding_limit() >= 6u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 4096u;
  const char* sg32_env = std::getenv("MLX_OMARCHY_INKLING_SG32");
  const bool sg32_on =
      !(sg32_env != nullptr && std::strcmp(sg32_env, "0") == 0);
  const char* convres_env = std::getenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
  const bool convres_split =
      sg32_on &&
      !(convres_env != nullptr && std::strcmp(convres_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 8u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 64u;


  uint32_t seed = 20261202u;
  auto next_val = [&](float amp = 1.2f) -> float {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
  };
  auto make_arr = [&](const Shape& shape, Dtype dt, float amp = 1.2f) -> array {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (float& v : buf) v = next_val(amp);
    array a(buf.data(), shape, float32);
    if (dt != float32) {
      a = astype(a, dt, stream);
    }
    a.eval();
    return a;
  };
  auto max_diff = [&](const array& a, const array& b) -> double {
    auto va = flat(a, stream);
    auto vb = flat(b, stream);
    REQUIRE(va.size() == vb.size());
    double m = 0.0;
    for (size_t i = 0; i < va.size(); ++i) {
      m = std::max(m, std::abs(double(va[i]) - double(vb[i])));
    }
    return m;
  };

  // 1. inkling_short_conv
  {
    for (int C : {1024, 2304}) {
      const int B = (C == 1024) ? 1 : 2;
      const int K = 4;
      const float inv_scale = 1.0f / std::sqrt(static_cast<float>(K + 1));
      array st = make_arr({B, K - 1, C}, bfloat16);
      array x = make_arr({B, 1, C}, bfloat16);
      array w = make_arr({C, K, 1}, bfloat16, 0.5f);

      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto ref = fast::inkling_short_conv(st, x, w, inv_scale, stream);
      eval(ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      auto fused = fast::inkling_short_conv(st, x, w, inv_scale, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      CHECK(max_diff(fused[0], ref[0]) < 2e-2);
      CHECK(max_diff(fused[1], ref[1]) == 0.0);
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 2. inkling_message_gate_pre
  {
    array h = make_arr({1, 1, 2304}, float32);
    array m = make_arr({1, 1, 2304}, float32);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_message_gate_pre(h, m, 1e-6f, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_message_gate_pre(h, m, 1e-6f, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused, ref) < 2e-2);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 3. inkling_message_gate_post
  {
    array st = make_arr({1, 1, 64}, bfloat16, 0.5f);
    array wf = make_arr({2304, 64}, float32, 0.2f);
    array wm = make_arr({2304, 64}, float32, 0.2f);
    array h = make_arr({1, 1, 2304}, float32);
    array m = make_arr({1, 1, 2304}, float32);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_message_gate_post(st, wf, wm, h, m, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_message_gate_post(st, wf, wm, h, m, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused, ref) < 1e-4);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 4. inkling_l2_clip (scaled/unscaled x tau=1.0/tau=1.35)
  {
    for (int D : {16, 128}) {
      array x = make_arr({1, 1, 24, D}, bfloat16, 2.0f);
      array sc = make_arr({24, D}, bfloat16, 1.5f);
      for (bool use_sc : {false, true}) {
        for (float tau : {1.0f, 1.35f}) {
          std::optional<array> sc_opt = use_sc ? std::optional<array>(sc) : std::nullopt;
          setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
          array ref = fast::inkling_l2_clip(x, sc_opt, 10.0f, tau, stream);
          ref.eval();
          unsetenv("MLX_OMARCHY_INKLING_FUSE");

          const uint64_t d0 = dispatches();
          array fused = fast::inkling_l2_clip(x, sc_opt, 10.0f, tau, stream);
          fused.eval();
          omarchy::get_command_encoder(stream).synchronize();
          const uint64_t dc = dispatches() - d0;

          CHECK(max_diff(fused, ref) < 2e-2);
          if (fused_ready) CHECK(dc == 1u);
        }
      }
    }
  }

  // 5. inkling_gated_mul
  {
    array x = make_arr({1, 1, 3072}, bfloat16);
    array g = make_arr({1, 1, 3072}, bfloat16, 2.0f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_gated_mul(x, g, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_gated_mul(x, g, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused, ref) < 2e-2);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 6. inkling_swiglu_interleaved
  {
    array gu = make_arr({1, 8, 1, 1536}, bfloat16, 3.0f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_swiglu_interleaved(gu, 4.0f, 25.0f, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_swiglu_interleaved(gu, 4.0f, 25.0f, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused, ref) < 5e-2);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 7. inkling_moe_router
  {
    array x = make_arr({1, 1, 2304}, bfloat16, 0.4f);
    array w = make_arr({128, 2304}, float32, 0.1f);
    array b = make_arr({128}, float32, 0.2f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    auto ref = fast::inkling_moe_router(x, w, b, 8, 8.0f, 1e-20f, stream);
    eval(ref);
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    auto fused = fast::inkling_moe_router(x, w, b, 8, 8.0f, 1e-20f, stream);
    eval(fused);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    auto ref_i = flat(ref[0], stream);
    auto ref_w = flat(ref[1], stream);
    auto fus_i = flat(fused[0], stream);
    auto fus_w = flat(fused[1], stream);
    REQUIRE(ref_i.size() == 8u);
    REQUIRE(fus_i.size() == 8u);
    std::vector<std::pair<int, float>> rp, fp;
    for (size_t k = 0; k < 8; ++k) {
      rp.emplace_back(static_cast<int>(ref_i[k]), ref_w[k]);
      fp.emplace_back(static_cast<int>(fus_i[k]), fus_w[k]);
    }
    std::sort(rp.begin(), rp.end());
    std::sort(fp.begin(), fp.end());
    for (size_t k = 0; k < 8; ++k) {
      CHECK(fp[k].first == rp[k].first);
      CHECK(std::abs(fp[k].second - rp[k].second) < 1e-4f);
    }
    if (fused_ready) CHECK((dc == 1u || dc == 2u));
  }

  // 8. inkling_moe_combine
  {
    array ex = make_arr({1, 1, 8, 2304}, bfloat16);
    array wt = make_arr({1, 1, 8}, float32, 1.0f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_moe_combine(ex, wt, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_moe_combine(ex, wt, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused, ref) < 3e-2);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 9. inkling_rel_mask (full + rotating sliding)
  {
    struct RelCase { int Hq, R, qpos, key_end, rot_idx, S, win; bool rot; };
    const std::vector<RelCase> rcases{
        {24, 1024, 69, 70, 0, 70, 0, false},
        {24, 1024, 1500, 1501, 0, 1501, 0, false},
        {24, 256, 300, 301, 73, 256, 256, true},
        {24, 256, 40, 41, 0, 41, 256, false},
    };
    for (const auto& rc : rcases) {
      array pb = make_arr({rc.Hq, rc.R}, bfloat16);
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      array ref = fast::inkling_rel_mask(
          pb, rc.qpos, rc.key_end, rc.rot_idx, rc.S, rc.win, rc.rot, stream);
      ref.eval();
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      array fused = fast::inkling_rel_mask(
          pb, rc.qpos, rc.key_end, rc.rot_idx, rc.S, rc.win, rc.rot, stream);
      fused.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      auto vr = flat(ref, stream);
      auto vf = flat(fused, stream);
      REQUIRE(vr.size() == vf.size());
      for (size_t i = 0; i < vr.size(); ++i) {
        if (std::isinf(vr[i])) {
          CHECK(std::isinf(vf[i]));
          CHECK(std::signbit(vf[i]) == std::signbit(vr[i]));
        } else {
          CHECK(vf[i] == vr[i]);
        }
      }
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 10. inkling_dyn_short_conv (register-only K=4 for L=1 & L=5, plus K!=4 fallback)
  {
    struct DynCase { int B, L, C, K, H; };
    for (const auto& dc_case : std::vector<DynCase>{
             {1, 1, 1024, 4, 8}, {1, 5, 1024, 4, 8}, {1, 1, 512, 3, 4}, {1, 4, 512, 6, 4}}) {
      const float inv_scale = 1.0f / std::sqrt(static_cast<float>(2 * dc_case.K + 1));
      array st = make_arr({dc_case.B, dc_case.K - 1, dc_case.C}, bfloat16);
      array x = make_arr({dc_case.B, dc_case.L, dc_case.C}, bfloat16);
      array dw = make_arr({dc_case.B, dc_case.L, dc_case.H * dc_case.K}, bfloat16, 0.4f);
      array sw = make_arr({dc_case.K, dc_case.C}, bfloat16, 0.4f);

      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto ref = fast::inkling_dyn_short_conv(st, x, dw, sw, dc_case.H, inv_scale, stream);
      eval(ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      auto fused = fast::inkling_dyn_short_conv(st, x, dw, sw, dc_case.H, inv_scale, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      CHECK(max_diff(fused[0], ref[0]) < 2e-2);
      CHECK(max_diff(fused[1], ref[1]) == 0.0);
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 11. inkling_rms_norm_cast (weighted + unweighted)
  {
    array x = make_arr({1, 1, 2304}, float32);
    array w = make_arr({2304}, bfloat16, 1.5f);
    for (bool use_w : {false, true}) {
      std::optional<array> wo = use_w ? std::optional<array>(w) : std::nullopt;
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      array ref = fast::inkling_rms_norm_cast(x, wo, 1e-6f, stream);
      ref.eval();
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      array fused = fast::inkling_rms_norm_cast(x, wo, 1e-6f, stream);
      fused.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      CHECK(max_diff(fused, ref) < 2e-2);
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 12. inkling_message_gate_post_norm
  {
    array st = make_arr({1, 1, 64}, bfloat16, 0.5f);
    array wf = make_arr({2304, 64}, float32, 0.2f);
    array wm = make_arr({2304, 64}, float32, 0.2f);
    array h = make_arr({1, 1, 2304}, float32);
    array m = make_arr({1, 1, 2304}, float32);
    array lnw = make_arr({2304}, bfloat16, 1.2f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_message_gate_post_norm(st, wf, wm, h, m, lnw, 1e-6f, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    // Default (MGNORM=0): 2-dispatch 288-WG coalesced MessageGatePost + RmsNormCast
    const uint64_t d0 = dispatches();
    array split = fast::inkling_message_gate_post_norm(st, wf, wm, h, m, lnw, 1e-6f, stream);
    split.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc_split = dispatches() - d0;
    CHECK(max_diff(split, ref) < 3e-2);
    if (fused_ready && dev.compute().binding_limit() >= 7u) CHECK(dc_split == 2u);

    // Opt-in MGNORM=1: 1-dispatch fused MessageGatePostNorm
    setenv("MLX_OMARCHY_INKLING_FUSE_MGNORM", "1", 1);
    const uint64_t d1 = dispatches();
    array fused = fast::inkling_message_gate_post_norm(st, wf, wm, h, m, lnw, 1e-6f, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc_fused = dispatches() - d1;
    unsetenv("MLX_OMARCHY_INKLING_FUSE_MGNORM");
    CHECK(max_diff(fused, ref) < 3e-2);
    if (fused_ready && dev.compute().binding_limit() >= 7u) CHECK(dc_fused == 1u);
  }

  // 13. inkling_qkvr_norm
  {
    array q = make_arr({1, 1, 24, 128}, bfloat16, 2.0f);
    array qs = make_arr({24, 128}, bfloat16, 1.5f);
    array k = make_arr({1, 1, 8, 128}, bfloat16, 2.0f);
    array v = make_arr({1, 1, 8, 128}, bfloat16, 1.5f);
    array r = make_arr({1, 1, 24, 16}, bfloat16, 2.0f);
    array rs = make_arr({24, 16}, bfloat16, 1.5f);
    for (float tau : {1.0f, 1.35f}) {
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto ref = fast::inkling_qkvr_norm(q, qs, k, v, r, rs, 10.0f, 10.0f, tau, 1e-6f, false, stream);
      eval(ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      auto fused = fast::inkling_qkvr_norm(q, qs, k, v, r, rs, 10.0f, 10.0f, tau, 1e-6f, false, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      for (size_t j = 0; j < 4; ++j) {
        CHECK(max_diff(fused[j], ref[j]) < 2e-2);
      }
      if (fused_ready && dev.compute().binding_limit() >= 10u) CHECK(dc == 1u);
    }

    // A zero head count runs the same composed ops as MLX_OMARCHY_INKLING_FUSE=0:
    // the guard's size checks divide by the head count (SIGFPE on x86).
    auto z = [&](const Shape& shape) { return zeros(shape, bfloat16, stream); };
    for (bool no_q : {true, false}) {
      CAPTURE(no_q);
      const std::vector<array> in = no_q
          ? std::vector<array>{z({1, 1, 0, 128}), z({0, 128}), k, v, z({1, 1, 0, 16}), z({0, 16})}
          : std::vector<array>{q, qs, z({1, 1, 0, 128}), z({1, 1, 0, 128}), r, rs};
      auto run = [&]() {
        return fast::inkling_qkvr_norm(
            in[0], in[1], in[2], in[3], in[4], in[5], 10.0f, 10.0f, 1.0f, 1e-6f, false, stream);
      };
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto ref = run();
      eval(ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");
      auto out = run();
      eval(out);
      for (size_t j = 0; j < 4; ++j) {
        CHECK(out[j].shape() == ref[j].shape());
        CHECK(array_equal(out[j], ref[j], stream).item<bool>());
      }
    }
  }

  // 14. inkling_post_attn_conv_norm
  {
    const int B = 1, C = 2304, K = 4;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(K + 1));
    array st = make_arr({B, K - 1, C}, bfloat16);
    array x = make_arr({B, 1, C}, bfloat16);
    array w = make_arr({C, K, 1}, bfloat16, 0.5f);
    array br = make_arr({B, 1, C}, bfloat16);
    for (bool add_res : {false, true}) {
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto ref = fast::inkling_post_attn_conv_norm(st, x, w, br, inv_scale, 1e-6f, add_res, stream);
      eval(ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      auto fused = fast::inkling_post_attn_conv_norm(st, x, w, br, inv_scale, 1e-6f, add_res, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      CHECK(max_diff(fused[0], ref[0]) < 1e-2);
      CHECK(max_diff(fused[1], ref[1]) < 1e-2);
      CHECK(max_diff(fused[2], ref[2]) == 0.0);
      if (fused_ready && dev.compute().binding_limit() >= 7u) {
        CHECK(dc == ((convres_split && !convres_apply_fused(1)) ? 2u : 1u));
      }
    }
    if (convres_split && dev.compute().binding_limit() >= 7u) {
      setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
      const uint64_t d0 = dispatches();
      auto nosplit = fast::inkling_post_attn_conv_norm(st, x, w, br, inv_scale, 1e-6f, true, stream);
      eval(nosplit);
      omarchy::get_command_encoder(stream).synchronize();
      unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
      CHECK(dispatches() - d0 == 1u);
    }
  }

  // 15. inkling_post_mlp_conv_res
  {
    const int B = 1, C = 2304, K = 4;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(K + 1));
    array st = make_arr({B, K - 1, C}, bfloat16);
    array x = make_arr({B, 1, C}, bfloat16);
    array w = make_arr({C, K, 1}, bfloat16, 0.5f);
    array res = make_arr({B, 1, C}, float32);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    auto ref = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_scale, 1e-6f, stream);
    eval(ref);
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    auto fused = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_scale, 1e-6f, stream);
    eval(fused);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused[0], ref[0]) < 2e-2);
    CHECK(max_diff(fused[1], ref[1]) == 0.0);
    CHECK(max_diff(fused[2], ref[2]) < 2e-2);
    if (fused_ready && dev.compute().binding_limit() >= 7u) {
      CHECK(dc == ((convres_split && !convres_apply_fused(1)) ? 2u : 1u));
    }
    if (convres_split && dev.compute().binding_limit() >= 7u) {
      setenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT", "0", 1);
      const uint64_t d1 = dispatches();
      auto nosplit = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_scale, 1e-6f, stream);
      eval(nosplit);
      omarchy::get_command_encoder(stream).synchronize();
      unsetenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
      CHECK(dispatches() - d1 == 1u);
      CHECK(max_diff(nosplit[2], ref[2]) < 2e-2);
    }
  }

  // 16. inkling_rel_logits_mask (L=1 full + rotating sliding + L=4 verify)
  {
    struct RlmCase { int L, Hq, Dr, R, q_start, key_end, rot_idx, S, win; bool rot; };
    const std::vector<RlmCase> cases{
        {1, 24, 16, 1024, 69, 70, 0, 70, 0, false},
        {1, 24, 16, 256, 300, 301, 73, 256, 256, true},
        {4, 24, 16, 256, 100, 104, 0, 104, 256, false},
    };
    for (const auto& rc : cases) {
      array rs = make_arr({rc.L, rc.Hq, rc.Dr}, bfloat16, 0.5f);
      array pr = make_arr({rc.Dr, rc.R}, bfloat16, 0.5f);
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      array ref = fast::inkling_rel_logits_mask(
          rs, pr, rc.q_start, rc.key_end, rc.rot_idx, rc.S, rc.win, rc.rot, stream);
      ref.eval();
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      array fused = fast::inkling_rel_logits_mask(
          rs, pr, rc.q_start, rc.key_end, rc.rot_idx, rc.S, rc.win, rc.rot, stream);
      fused.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      auto vr = flat(ref, stream);
      auto vf = flat(fused, stream);
      REQUIRE(vr.size() == vf.size());
      double max_fin = 0.0;
      for (size_t i = 0; i < vr.size(); ++i) {
        if (std::isinf(vr[i])) {
          CHECK(std::isinf(vf[i]));
          CHECK(std::signbit(vf[i]) == std::signbit(vr[i]));
        } else {
          max_fin = std::max(max_fin, std::abs(double(vf[i]) - double(vr[i])));
        }
      }
      CHECK(max_fin < 5e-2);
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 17. inkling_message_gate_pre_down (D=2304: chunked loop + 1-step tail;
  //     D=600: tail only; D=2048: chunked loop only; D=1900: threads split
  //     between the chunk loop and the tail, some exactly on the bound)
  for (int D : {2304, 600, 2048, 1900}) {
    array h = make_arr({1, 1, D}, float32);
    array m = make_arr({1, 1, D}, float32);
    array w = make_arr({64, 2 * D}, bfloat16, 0.1f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_message_gate_pre_down(h, m, w, 1e-6f, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_message_gate_pre_down(h, m, w, 1e-6f, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    CHECK(max_diff(fused, ref) < 8e-2);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 18. inkling_qkvr_conv_norm: bit-exact against the unfused K and V
  //     short convs + qkvr_norm. A raw K/V row at an unaligned offset is
  //     copied first, so that case costs one copy dispatch per operand.
  for (int raw_off : {0, 1}) {
    const int Hq = 24, Hkv = 8, D = 128, Dr = 16, K = 4, C = Hkv * D;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(K + 1));
    array q = make_arr({1, 1, Hq, D}, bfloat16, 2.0f);
    array qs = make_arr({Hq, D}, bfloat16, 1.5f);
    array kbuf = make_arr({1, 1, C + raw_off}, bfloat16, 2.0f);
    array vbuf = make_arr({1, 1, C + raw_off}, bfloat16, 1.5f);
    array kx = reshape(slice(kbuf, {0, 0, raw_off}, {1, 1, C + raw_off}, stream), {1, 1, Hkv, D}, stream);
    array vx = reshape(slice(vbuf, {0, 0, raw_off}, {1, 1, C + raw_off}, stream), {1, 1, Hkv, D}, stream);
    array r = make_arr({1, 1, Hq, Dr}, bfloat16, 2.0f);
    array rs = make_arr({Hq, Dr}, bfloat16, 1.5f);
    array kst = make_arr({1, K - 1, C}, bfloat16);
    array vst = make_arr({1, K - 1, C}, bfloat16);
    array kw = make_arr({C, K, 1}, bfloat16, 0.5f);
    array vw = make_arr({C, K, 1}, bfloat16, 0.5f);
    auto kc = fast::inkling_short_conv(kst, reshape(kx, {1, 1, C}, stream), kw, inv_scale, stream);
    auto vc = fast::inkling_short_conv(vst, reshape(vx, {1, 1, C}, stream), vw, inv_scale, stream);
    auto ref = fast::inkling_qkvr_norm(
        q, qs, reshape(kc[0], {1, 1, Hkv, D}, stream), reshape(vc[0], {1, 1, Hkv, D}, stream),
        r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, false, stream);
    eval(ref);
    eval(kc);
    eval(vc);

    const uint64_t d0 = dispatches();
    auto fused = fast::inkling_qkvr_conv_norm(
        q, qs, kx, vx, r, rs, kst, kw, vst, vw, 10.0f, 8.0f, inv_scale, 1.0f, 1e-6f, false, stream);
    eval(fused);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    REQUIRE(fused.size() == 6u);
    for (size_t j = 0; j < 4; ++j) {
      CHECK(array_equal(fused[j], ref[j], stream).item<bool>());
    }
    CHECK(array_equal(fused[4], kc[1], stream).item<bool>());
    CHECK(array_equal(fused[5], vc[1], stream).item<bool>());
    if (!fast::InklingQkvrConvNorm::use_fallback(stream)) {
      CHECK(dc == (raw_off == 0 ? 1u : 3u));
    }
  }

  // 19. inkling_qkvr_conv_norm refuses an empty head count or head width,
  //     which the fused kernel would leave unwritten (K/V and conv states).
  {
    const int Hq = 24, Hkv = 8, D = 128, Dr = 16, C = Hkv * D;
    array kst = make_arr({1, 3, C}, bfloat16);
    array kw = make_arr({C, 4, 1}, bfloat16, 0.5f);
    auto z = [&](const Shape& shape) { return zeros(shape, bfloat16, stream); };
    auto refuses = [&](int hq, int hkv, int d, int dr) {
      CAPTURE(hq);
      CAPTURE(hkv);
      CAPTURE(d);
      CAPTURE(dr);
      CHECK_THROWS_AS(
          fast::inkling_qkvr_conv_norm(
              z({1, 1, hq, d}), z({hq, d}), z({1, 1, hkv, d}), z({1, 1, hkv, d}), z({1, 1, hq, dr}),
              z({hq, dr}), kst, kw, kst, kw, 10.0f, 8.0f, 0.5f, 1.0f, 1e-6f, false, stream),
          std::invalid_argument);
    };
    refuses(0, Hkv, D, Dr);
    refuses(Hq, 0, D, Dr);
    refuses(Hq, Hkv, 0, Dr);
    refuses(Hq, Hkv, D, 0);
  }
}

TEST_CASE("omarchy single_ms sdpa + inkling_gated_mul outgate fold route contract") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& dev = omarchy::device(stream.device.index);
  const auto& caps = dev.capabilities();
  const uint32_t blimit = dev.compute().binding_limit();
  auto last_kernel = []() {
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  uint64_t seed = 424243u;
  auto next_val = [&](float amp) {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
  };
  auto make_arr = [&](const Shape& shape, Dtype dt, float amp = 0.6f) {
    size_t n = 1;
    for (auto d : shape) {
      n *= static_cast<size_t>(d);
    }
    std::vector<float> buf(n);
    for (float& v : buf) {
      v = next_val(amp);
    }
    array a(buf.data(), shape, float32);
    if (dt != float32) {
      a = astype(a, dt, stream);
    }
    a.eval();
    return a;
  };
  const bool single_ms_ok =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) !=
          0u &&
      caps.max_compute_work_group_invocations >= 128u &&
      caps.max_compute_work_group_size[0] >= 128u &&
      caps.max_compute_shared_memory_size >= 4096u;
  const bool outgate_on = omarchy::sdpa_outgate_default(caps.device_name);
  if (!single_ms_ok || blimit < 6u) {
    return;
  }
  const int H = 8, KVH = 2, D = 128, KL = 64;
  array q = make_arr({1, H, 1, D}, bfloat16);
  array k = make_arr({1, KVH, KL, D}, bfloat16);
  array v = make_arr({1, KVH, KL, D}, bfloat16);
  array gate = make_arr({1, 1, H * D}, bfloat16);
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  auto run = [&]() {
    const uint64_t d0 = dispatches();
    array att = transpose(
        fast::scaled_dot_product_attention(
            q, k, v, scale, -1, "", {}, std::nullopt, false, stream),
        {0, 2, 1, 3},
        stream);
    array g = reshape(gate, att.shape(), stream);
    array tail = fast::inkling_gated_mul(att, g, stream);
    eval(tail);
    omarchy::get_command_encoder(stream).synchronize();
    return std::tuple<uint64_t, int64_t, array>{
        dispatches() - d0, last_kernel(), tail};
  };
  const int64_t kUnfusedTail = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingGatedMulBF16);
  auto check_bit_parity = [&](const array& a, const array& b) {
    eval(a);
    eval(b);
    auto fa = astype(a, float32, stream);
    auto fb = astype(b, float32, stream);
    eval(fa);
    eval(fb);
    CHECK(fa.shape() == fb.shape());
    const size_t n = fa.size();
    std::vector<float> va(n), vbv(n);
    std::memcpy(va.data(), fa.data<float>(), n * sizeof(float));
    std::memcpy(vbv.data(), fb.data<float>(), n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
      CHECK(va[i] == vbv[i]);
    }
  };

  // Arm A: maskless sdpa rides the online route's outgate variant.
  {
    const int64_t kFusedOnline = static_cast<int64_t>(
        omarchy::ComputeKernel::SdpaDecodeOnlineOutgateSg32BF16Hd128);
    const auto [dc_def, last_def, out_def] = run();
    const bool fused_route = outgate_on && blimit >= 5u;
    if (fused_route) {
      CHECK(dc_def == 1u);
      CHECK(last_def == kFusedOnline);
    } else {
      CHECK(dc_def == 2u);
      CHECK(last_def == kUnfusedTail);
    }
    // Veto: the outgate plan must not fire even when a cached plan
    // from the first eval exists (dispatch-time recheck).
    setenv("MLX_OMARCHY_SDPA_OUTGATE", "0", 1);
    const auto [dc_veto, last_veto, out_veto] = run();
    unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
    CHECK(dc_veto == 2u);
    CHECK(last_veto == kUnfusedTail);
    if (fused_route) {
      check_bit_parity(out_def, out_veto);
    }
  }

  // Arm B: with attention sinks the sdpa takes the mask/sinks ms
  // block and the single_ms outgate variant (the Inkling decode
  // shape: sinks are always present).
  if (blimit >= 6u) {
    array sinks = make_arr({H}, bfloat16, 0.3f);
    auto run_ms = [&]() {
      const uint64_t d0 = dispatches();
      array att = transpose(
          fast::scaled_dot_product_attention(
              q, k, v, scale, -1, "", {}, sinks, false, stream),
          {0, 2, 1, 3},
          stream);
      array g = reshape(gate, att.shape(), stream);
      array tail = fast::inkling_gated_mul(att, g, stream);
      eval(tail);
      omarchy::get_command_encoder(stream).synchronize();
      return std::tuple<uint64_t, int64_t, array>{
          dispatches() - d0, last_kernel(), tail};
    };
    const int64_t kFusedMs = static_cast<int64_t>(
        omarchy::ComputeKernel::SdpaDecodeSingleMsOutgateBF16Hd128);
    const auto [dc_def, last_def, out_def] = run_ms();
    const bool fused_route = outgate_on && blimit >= 7u;
    if (fused_route) {
      CHECK(dc_def == 1u);
      CHECK(last_def == kFusedMs);
    } else {
      CHECK(dc_def == 2u);
      CHECK(last_def == kUnfusedTail);
    }
    setenv("MLX_OMARCHY_SDPA_OUTGATE", "0", 1);
    const auto [dc_veto, last_veto, out_veto] = run_ms();
    unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
    CHECK(dc_veto == 2u);
    CHECK(last_veto == kUnfusedTail);
    if (fused_route) {
      check_bit_parity(out_def, out_veto);
    }
  }

  // Arm C: a non-head-major transpose view of the sdpa output. With
  // H == D the (0,3,2,1) transpose produces a (1,D,1,H) tail that
  // passes the coarse shape gate but swaps head and feature indices;
  // the fold must decline and the tail dispatches unfused.
  {
    array q_c = make_arr({1, D, 1, D}, bfloat16);
    array gate_c = make_arr({1, 1, D * D}, bfloat16);
    const uint64_t d0 = dispatches();
    array att = transpose(
        fast::scaled_dot_product_attention(
            q_c, k, v, scale, -1, "", {}, std::nullopt, false, stream),
        {0, 3, 2, 1},
        stream);
    array g = reshape(gate_c, att.shape(), stream);
    array tail = fast::inkling_gated_mul(att, g, stream);
    eval(tail);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK(dispatches() - d0 >= 2u);
    CHECK(last_kernel() == kUnfusedTail);
  }

  // Arm D: the Inkling gate is a Slice of the packed q/r/gate/sink
  // projection row. Two views between the sdpa and the tail put that
  // Slice after the sdpa in the tape; the sdpa dispatch materializes
  // the view, so the fold still fires.
  if (blimit >= 6u) {
    array sinks = make_arr({H}, bfloat16, 0.3f);
    array row = make_arr({1, 1, 2 * H * D}, bfloat16);
    auto run_sliced = [&]() {
      const uint64_t d0 = dispatches();
      array sdpa = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "", {}, sinks, false, stream);
      array att = transpose(
          transpose(sdpa, {0, 2, 1, 3}, stream), {0, 2, 1, 3}, stream);
      array gate_view =
          slice(row, {0, 0, H * D}, {1, 1, 2 * H * D}, stream);
      array tail = fast::inkling_gated_mul(
          att, reshape(gate_view, att.shape(), stream), stream);
      eval(tail);
      omarchy::get_command_encoder(stream).synchronize();
      return std::tuple<uint64_t, int64_t, array>{
          dispatches() - d0, last_kernel(), tail};
    };
    const int64_t kFusedMs = static_cast<int64_t>(
        omarchy::ComputeKernel::SdpaDecodeSingleMsOutgateBF16Hd128);
    const auto [dc_def, last_def, out_def] = run_sliced();
    const bool fused_route = outgate_on && blimit >= 7u;
    if (fused_route) {
      CHECK(dc_def == 1u);
      CHECK(last_def == kFusedMs);
    } else {
      CHECK(dc_def == 2u);
      CHECK(last_def == kUnfusedTail);
    }
    setenv("MLX_OMARCHY_SDPA_OUTGATE", "0", 1);
    const auto [dc_veto, last_veto, out_veto] = run_sliced();
    unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
    CHECK(dc_veto == 2u);
    CHECK(last_veto == kUnfusedTail);
    if (fused_route) {
      check_bit_parity(out_def, out_veto);
    }
  }
}

TEST_CASE("multi-token sdpa + inkling_gated_mul outgate fold matches unfused bitwise") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& dev = omarchy::device(stream.device.index);
  const auto& caps = dev.capabilities();
  const uint32_t blimit = dev.compute().binding_limit();
  const bool ms_ok =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      caps.max_compute_work_group_invocations >= 128u &&
      caps.max_compute_work_group_size[0] >= 128u &&
      caps.max_compute_shared_memory_size >= 12288u &&
      blimit >= 7u;
  if (!ms_ok) {
    return;
  }
  uint64_t seed = 20261210u;
  auto next_val = [&](float amp) {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
  };
  auto make_arr = [&](const Shape& shape, Dtype dt, float amp = 0.6f) {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (float& v : buf) v = next_val(amp);
    array a(buf.data(), shape, float32);
    if (dt != float32) a = astype(a, dt, stream);
    a.eval();
    return a;
  };
  const float scale = 1.0f / std::sqrt(128.0f);
  struct Case { int H, KVH, L, KL; bool tok_major; };
  for (const auto& c : std::vector<Case>{
           {24, 8, 5, 96, true},
           {24, 8, 8, 256, true},
           {8, 2, 8, 256, true},
           {8, 2, 8, 256, false}}) {
    array q = make_arr({1, c.H, c.L, 128}, bfloat16);
    array k = make_arr({1, c.KVH, c.KL, 128}, bfloat16);
    array v = make_arr({1, c.KVH, c.KL, 128}, bfloat16);
    array mask = make_arr({1, c.H, c.L, c.KL}, bfloat16, 0.25f);
    array sinks = make_arr({c.L, c.H}, bfloat16, 0.3f);
    array packed = make_arr({1, c.L, c.H * 128 + 512}, bfloat16);
    array g_hm = make_arr({1, c.H, c.L, 128}, bfloat16);
    auto run_arm = [&](const char* outgate_val) {
      setenv("MLX_OMARCHY_SDPA_OUTGATE", outgate_val, 1);
      const uint64_t d0 = dispatches();
      array att = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "", {mask}, sinks, false, stream);
      array att_in = c.tok_major ? transpose(att, {0, 2, 1, 3}, stream) : att;
      array gate_in = c.tok_major
          ? reshape(
                slice(packed, Shape{0, 0, 256}, Shape{1, c.L, 256 + c.H * 128},
                      stream),
                Shape{1, c.L, c.H, 128},
                stream)
          : g_hm;
      array tail = fast::inkling_gated_mul(att_in, gate_in, stream);
      eval(tail);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;
      unsetenv("MLX_OMARCHY_SDPA_OUTGATE");
      return std::pair<uint64_t, array>{dc, tail};
    };
    const auto [dc_on, y_on] = run_arm("1");
    const auto [dc_off, y_off] = run_arm("0");
    INFO("H=" << c.H << " L=" << c.L << " KL=" << c.KL << " tok=" << c.tok_major);
    CHECK(array_equal(y_on, y_off, stream).item<bool>());
    CHECK(dc_on < dc_off);
  }
}

TEST_CASE("omarchy fast::depth_attention and inkling_moe_combine shape guards") {
  if (!gpu::is_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);

  // 1. depth_attention rejects blocks whose trailing dims do not match partial.
  {
    array bad_blocks = zeros({1, 1, 128}, float32, stream);
    array partial = zeros({2, 128}, float32, stream);
    array queries = zeros({1, 128}, float32, stream);
    CHECK_THROWS_AS(
        fast::depth_attention(bad_blocks, partial, queries, 1.0f / std::sqrt(128.0f), stream),
        std::invalid_argument);
  }

  // 1b. depth_attention_norm also rejects mismatched trailing dims.
  {
    array bad_blocks = zeros({1, 1, 128}, float32, stream);
    array partial = zeros({2, 128}, float32, stream);
    array queries = zeros({1, 128}, float32, stream);
    array nw = ones({128}, bfloat16, stream);
    CHECK_THROWS_AS(
        fast::depth_attention_norm(
            bad_blocks, partial, queries, nw, 1.0f / std::sqrt(128.0f), 1e-6f, stream),
        std::invalid_argument);
  }

  // 2. inkling_moe_combine falls back cleanly when weights broadcast across leading dims.
  {
    std::vector<float> ex_f(2 * 8 * 128);
    std::vector<float> wt_f(1 * 8);
    for (size_t i = 0; i < ex_f.size(); ++i) {
      ex_f[i] = static_cast<float>((int(i % 19) - 9)) * 0.25f;
    }
    for (size_t k = 0; k < wt_f.size(); ++k) {
      wt_f[k] = 0.1f * static_cast<float>(k + 1);
    }
    array ex = astype(array(ex_f.data(), Shape{2, 8, 128}, float32), bfloat16, stream);
    array wt(wt_f.data(), Shape{1, 8}, float32);
    ex.eval();
    wt.eval();

    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_moe_combine(ex, wt, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    array got = fast::inkling_moe_combine(ex, wt, stream);
    got.eval();
    omarchy::get_command_encoder(stream).synchronize();

    REQUIRE(got.shape() == ref.shape());
    auto vr = flat(ref, stream);
    auto vg = flat(got, stream);
    REQUIRE(vr.size() == vg.size());
    double max_abs = 0.0;
    for (size_t i = 0; i < vr.size(); ++i) {
      max_abs = std::max(max_abs, std::abs(double(vg[i]) - double(vr[i])));
    }
    CHECK(max_abs < 1e-5);
  }
}

TEST_CASE("omarchy Track A Wave 3: L=1..8 MTP verify SDPA/conv/mask, coalesced Sg32, depth_attention_norm") {
  if (!gpu::is_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::device(0);
  const auto& caps = dev.capabilities();
  const bool fused_ready =
      dev.compute().binding_limit() >= 7u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 4096u;
  constexpr VkSubgroupFeatureFlags kMsFeatures =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sdpa_ms_ready =
      dev.compute().binding_limit() >= 6u &&
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 1024u) &&
      caps.max_compute_work_group_invocations >= 1024u &&
      caps.max_compute_work_group_size[0] >= 1024u &&
      caps.max_compute_shared_memory_size >= 16768u &&
      (caps.subgroup_operations & kMsFeatures) == kMsFeatures;
  const char* sg32_env = std::getenv("MLX_OMARCHY_INKLING_SG32");
  const bool sg32_on =
      !(sg32_env != nullptr && std::strcmp(sg32_env, "0") == 0);
  const char* convres_env = std::getenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
  const bool convres_split =
      sg32_on &&
      !(convres_env != nullptr && std::strcmp(convres_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 8u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 64u;
  const char* depth_env = std::getenv("MLX_OMARCHY_INKLING_DEPTH_SPLIT");
  const bool depth_split =
      sg32_on &&
      !(depth_env != nullptr && std::strcmp(depth_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 4u &&
      caps.max_compute_shared_memory_size >= 64u;

  uint32_t seed = 20261209u;
  auto next_val = [&](float amp = 1.1f) -> float {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
  };
  auto make_arr = [&](const Shape& shape, Dtype dt, float amp = 1.1f) -> array {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (float& v : buf) v = next_val(amp);
    array a(buf.data(), shape, float32);
    if (dt != float32) a = astype(a, dt, stream);
    a.eval();
    return a;
  };
  auto max_diff = [&](const array& a, const array& b) -> double {
    auto va = flat(a, stream);
    auto vb = flat(b, stream);
    REQUIRE(va.size() == vb.size());
    double m = 0.0;
    for (size_t i = 0; i < va.size(); ++i) {
      m = std::max(m, std::abs(double(va[i]) - double(vb[i])));
    }
    return m;
  };

  // 1. Multi-query SDPA L=4 & L=8 with 2D (L, Hq) sinks matches L=1 BIT-EXACT (ident=True)!
  for (int L : {4, 8}) {
    const int Hq = 24, Hkv = 8, S = 96, D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    array q = make_arr({1, Hq, L, D}, bfloat16, 0.8f);
    array k = make_arr({1, Hkv, S, D}, bfloat16, 0.8f);
    array v = make_arr({1, Hkv, S, D}, bfloat16, 0.8f);
    array pb = make_arr({L, Hq, 256}, bfloat16, 0.5f);
    array mask = fast::inkling_rel_mask(pb, S - L, S, 0, S, 0, false, stream);
    array sinks = make_arr({L, Hq}, bfloat16, 0.5f);
    eval({mask, sinks});

    const uint64_t d0 = dispatches();
    array out_multi = fast::scaled_dot_product_attention(q, k, v, scale, -1, "", mask, sinks, false, stream);
    out_multi.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    // Compare each query position l in [0, L) against independent L=1 decode call!
    for (int l = 0; l < L; ++l) {
      array ql = slice(q, Shape{0, 0, l, 0}, Shape{1, Hq, l + 1, D}, stream);
      array ml = slice(mask, Shape{0, 0, l, 0}, Shape{1, Hq, l + 1, S}, stream);
      array sl = reshape(slice(sinks, Shape{l, 0}, Shape{l + 1, Hq}, stream), {Hq}, stream);
      array out_single = fast::scaled_dot_product_attention(ql, k, v, scale, -1, "", ml, sl, false, stream);
      array out_slice = slice(out_multi, Shape{0, 0, l, 0}, Shape{1, Hq, l + 1, D}, stream);
      eval({out_single, out_slice});
      double d = max_diff(out_slice, out_single);
      if (sdpa_ms_ready) {
        CHECK(d == 0.0);  // BIT-EXACT match to L=1 online decode!
      } else {
        CHECK(d < 2e-2);
      }
    }
    if (sdpa_ms_ready) {
      CHECK(dc == 1u);
    }
  }

  // 2. inkling_l2_clip f32 scale + Sg32
  {
    array x = make_arr({1, 2, 24, 128}, bfloat16, 2.0f);
    for (Dtype sdt : {float32, bfloat16}) {
      array sc = make_arr({24, 128}, sdt, 1.4f);
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      array ref = fast::inkling_l2_clip(x, sc, 10.0f, 1.25f, stream);
      ref.eval();
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      array fused = fast::inkling_l2_clip(x, sc, 10.0f, 1.25f, stream);
      fused.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;
      CHECK(max_diff(fused, ref) < 2e-2);
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 3. inkling_moe_router coalesced Sg32 (T=1, T=4, E=256, non-multiple-of-32 D=100;
  //    E=42/D=600 covers a partial last scores workgroup and the chunk tail;
  //    D=1000 puts some lanes exactly on the chunk-loop bound)
  {
    struct RC { int T, E, D, K; };
    for (const auto& rc : std::vector<RC>{{1, 128, 2304, 8}, {4, 128, 2304, 8}, {1, 256, 512, 8}, {2, 17, 100, 4}, {3, 42, 600, 6}, {2, 48, 1000, 8}}) {
      array x = make_arr({1, rc.T, rc.D}, bfloat16, 0.35f);
      array w = make_arr({rc.E, rc.D}, float32, 0.1f);
      array b = make_arr({rc.E}, float32, 0.25f);
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto ref = fast::inkling_moe_router(x, w, b, rc.K, 8.0f, 1e-20f, stream);
      eval(ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      auto ri = flat(ref[0], stream), rw = flat(ref[1], stream);
      for (int split_mode : {0, 1}) {
        setenv("MLX_OMARCHY_INKLING_ROUTER_SPLIT", split_mode ? "1" : "0", 1);
        const uint64_t d0 = dispatches();
        auto fused = fast::inkling_moe_router(x, w, b, rc.K, 8.0f, 1e-20f, stream);
        eval(fused);
        omarchy::get_command_encoder(stream).synchronize();
        const uint64_t dc = dispatches() - d0;
        unsetenv("MLX_OMARCHY_INKLING_ROUTER_SPLIT");

        auto fi = flat(fused[0], stream), fw = flat(fused[1], stream);
        for (int t = 0; t < rc.T; ++t) {
          std::vector<std::pair<int, float>> rp, fp;
          for (int k = 0; k < rc.K; ++k) {
            rp.emplace_back(static_cast<int>(ri[t * rc.K + k]), rw[t * rc.K + k]);
            fp.emplace_back(static_cast<int>(fi[t * rc.K + k]), fw[t * rc.K + k]);
          }
          std::sort(rp.begin(), rp.end());
          std::sort(fp.begin(), fp.end());
          for (int k = 0; k < rc.K; ++k) {
            CHECK(fp[k].first == rp[k].first);
            CHECK(std::abs(fp[k].second - rp[k].second) < 1e-4f);
          }
        }
        if (fused_ready) {
          if (split_mode == 0 || rc.E < 32 || rc.D < 512) {
            CHECK(dc == 1u);
          } else {
            CHECK((dc == 1u || dc == 2u));
          }
        }
      }
    }
    // Exact lowest-index tie-break check for InklingMoeRouterTopK (E=128 and E=256).
    for (int E : {128, 256}) {
      array x = zeros({1, 1, 512}, bfloat16, stream);
      array w = zeros({E, 512}, float32, stream);
      std::vector<float> bv(E, 0.0f);
      bv[3] = 2.0f;
      bv[35] = 2.0f;
      bv[67] = 2.0f;
      bv[99] = 1.0f;
      bv[E - 1] = 1.0f;
      array b(bv.data(), {E}, float32);
      setenv("MLX_OMARCHY_INKLING_ROUTER_SPLIT", "1", 1);
      auto fused = fast::inkling_moe_router(x, w, b, 5, 8.0f, 1e-20f, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      unsetenv("MLX_OMARCHY_INKLING_ROUTER_SPLIT");
      auto fi = flat(fused[0], stream);
      CHECK(static_cast<int>(fi[0]) == 3);
      CHECK(static_cast<int>(fi[1]) == 35);
      CHECK(static_cast<int>(fi[2]) == 67);
      CHECK(static_cast<int>(fi[3]) == 99);
      CHECK(static_cast<int>(fi[4]) == E - 1);
    }
  }

  // 4. L=4 MTP verify on inkling_short_conv, inkling_dyn_short_conv, inkling_rel_mask,
  //    inkling_post_attn_conv_norm, and inkling_post_mlp_conv_res
  {
    const int B = 1, L = 4, C = 1024, K = 4, H = 8;
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(K + 1));
    const float inv_d = 1.0f / std::sqrt(static_cast<float>(2 * K + 1));
    array st = make_arr({B, K - 1, C}, bfloat16);
    array x = make_arr({B, L, C}, bfloat16);
    array w = make_arr({C, K, 1}, bfloat16, 0.5f);

    // short_conv L=4
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    auto sc_ref = fast::inkling_short_conv(st, x, w, inv_s, stream);
    eval(sc_ref);
    unsetenv("MLX_OMARCHY_INKLING_FUSE");
    uint64_t d0 = dispatches();
    auto sc_f = fast::inkling_short_conv(st, x, w, inv_s, stream);
    eval(sc_f);
    omarchy::get_command_encoder(stream).synchronize();
    uint64_t dc_sc = dispatches() - d0;
    CHECK(max_diff(sc_f[0], sc_ref[0]) < 2e-2);
    CHECK(max_diff(sc_f[1], sc_ref[1]) == 0.0);
    if (fused_ready) CHECK(dc_sc == 1u);

    // dyn_short_conv L=4 (bf16 & f32 static_w)
    array dw = make_arr({B, L, H * K}, bfloat16, 0.4f);
    for (Dtype sw_dt : {bfloat16, float32}) {
      array sw = make_arr({K, C}, sw_dt, 0.4f);
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto dc_ref = fast::inkling_dyn_short_conv(st, x, dw, sw, H, inv_d, stream);
      eval(dc_ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");
      d0 = dispatches();
      auto dc_f = fast::inkling_dyn_short_conv(st, x, dw, sw, H, inv_d, stream);
      eval(dc_f);
      omarchy::get_command_encoder(stream).synchronize();
      uint64_t dc_dyn = dispatches() - d0;
      CHECK(max_diff(dc_f[0], dc_ref[0]) < 2e-2);
      CHECK(max_diff(dc_f[1], dc_ref[1]) == 0.0);
      if (fused_ready) CHECK(dc_dyn == 1u);
    }

    // post_attn_conv_norm L=4
    array br = make_arr({B, L, C}, bfloat16);
    for (bool add_r : {false, true}) {
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      auto pa_ref = fast::inkling_post_attn_conv_norm(st, x, w, br, inv_s, 1e-6f, add_r, stream);
      eval(pa_ref);
      unsetenv("MLX_OMARCHY_INKLING_FUSE");
      d0 = dispatches();
      auto pa_f = fast::inkling_post_attn_conv_norm(st, x, w, br, inv_s, 1e-6f, add_r, stream);
      eval(pa_f);
      omarchy::get_command_encoder(stream).synchronize();
      uint64_t dc_pa = dispatches() - d0;
      CHECK(max_diff(pa_f[0], pa_ref[0]) < 2e-2);
      CHECK(max_diff(pa_f[1], pa_ref[1]) < 2e-2);
      CHECK(max_diff(pa_f[2], pa_ref[2]) == 0.0);
      if (fused_ready) CHECK(dc_pa == ((convres_split && !convres_apply_fused(B * L)) ? 2u : 1u));
    }

    // post_mlp_conv_res L=4
    array res = make_arr({B, L, C}, float32);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    auto pm_ref = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_s, 1e-6f, stream);
    eval(pm_ref);
    unsetenv("MLX_OMARCHY_INKLING_FUSE");
    d0 = dispatches();
    auto pm_f = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_s, 1e-6f, stream);
    eval(pm_f);
    omarchy::get_command_encoder(stream).synchronize();
    uint64_t dc_pm = dispatches() - d0;
    CHECK(max_diff(pm_f[0], pm_ref[0]) < 3e-2);
    CHECK(max_diff(pm_f[1], pm_ref[1]) == 0.0);
    CHECK(max_diff(pm_f[2], pm_ref[2]) < 3e-2);
    if (fused_ready) CHECK(dc_pm == ((convres_split && !convres_apply_fused(B * L)) ? 2u : 1u));
  }

  // 5. depth_attention_norm (Q=1 shared & Q=3 per-query, bf16 & f32 weight)
  {
    for (int Q : {1, 3}) {
      const int K = 6, B = 1, L = 2, D = 2304;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      array blocks = make_arr({K, B, L, D}, float32);
      array partial = make_arr({B, L, D}, float32);
      array queries = make_arr({Q, D}, float32);
      array nw = (Q == 1) ? make_arr({D}, bfloat16) : make_arr({Q, D}, bfloat16);

      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      array ref = fast::depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6f, stream);
      ref.eval();
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      array fused = fast::depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6f, stream);
      fused.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;
      CHECK(max_diff(fused, ref) < 3e-2);
      const char* vec4_env = std::getenv("MLX_OMARCHY_INKLING_DEPTH_VEC4");
      const bool vec4_on =
          !(vec4_env != nullptr && std::strcmp(vec4_env, "0") == 0);
      const bool split_forced =
          depth_env != nullptr && std::strcmp(depth_env, "1") == 0;
      const bool vec4_active = depth_split && vec4_on && !split_forced &&
          dev.compute().binding_limit() >= 5u &&
          caps.max_compute_shared_memory_size >= 1152u;
      if (fused_ready) CHECK(dc == (!vec4_active && depth_split ? 3u : 1u));
      if (depth_split) {
        setenv("MLX_OMARCHY_INKLING_DEPTH_SPLIT", "0", 1);
        const uint64_t dn = dispatches();
        array nosplit = fast::depth_attention_norm(
            blocks, partial, queries, nw, scale, 1e-6f, stream);
        nosplit.eval();
        omarchy::get_command_encoder(stream).synchronize();
        unsetenv("MLX_OMARCHY_INKLING_DEPTH_SPLIT");
        CHECK(dispatches() - dn == 1u);
        CHECK(max_diff(nosplit, ref) < 3e-2);
      }
    }
    // 1c. Causal multi-query (L=4) with sinks must preserve causal masking
    // (must NOT route into non-causal online decode kernel).
    {
      const int Hq = 8, Hk = 4, L = 4, S = 12, D = 128;
      array q = make_arr({1, Hq, L, D}, bfloat16, 0.5f);
      array k = make_arr({1, Hk, S, D}, bfloat16, 0.5f);
      array v = make_arr({1, Hk, S, D}, bfloat16, 0.5f);
      array sinks = make_arr({L, Hq}, bfloat16, 1.5f);
      const float scale = 1.0f / std::sqrt(float(D));

      array out = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "causal", std::nullopt, sinks, false, stream);
      out.eval();

      // Compare against explicit causal additive mask + per-query sinks reference
      std::vector<float> cm(L * S, 0.0f);
      for (int qi = 0; qi < L; ++qi) {
        int lim = S - L + qi;
        for (int ki = 0; ki < S; ++ki) {
          cm[qi * S + ki] = (ki <= lim) ? 0.0f : -1e9f;
        }
      }
      array cm_arr = astype(array(cm.data(), Shape{1, 1, L, S}, float32), bfloat16, stream);
      array ref = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "", cm_arr, sinks, false, stream);
      ref.eval();
      CHECK(max_diff(out, ref) < 3e-2);
    }

    // 1d. 2D per-query sinks (L, Hq) via composed GPU route (SDPA_ONLINE=0 and HD=64).
    {
      const int Hq = 4, Hk = 2, L = 4, S = 10, D = 64;
      array q = make_arr({1, Hq, L, D}, bfloat16, 0.5f);
      array k = make_arr({1, Hk, S, D}, bfloat16, 0.5f);
      array v = make_arr({1, Hk, S, D}, bfloat16, 0.5f);
      // Strongly distinct sinks per query row so mis-indexing fails immediately.
      std::vector<float> sv(L * Hq);
      for (int qi = 0; qi < L; ++qi) {
        for (int h = 0; h < Hq; ++h) {
          sv[qi * Hq + h] = (qi % 2 == 0) ? 4.0f : -4.0f;
        }
      }
      array sinks = astype(array(sv.data(), Shape{L, Hq}, float32), bfloat16, stream);
      const float scale = 1.0f / std::sqrt(float(D));

      setenv("MLX_OMARCHY_SDPA_ONLINE", "0", 1);
      array out = fast::scaled_dot_product_attention(
          q, k, v, scale, -1, "", std::nullopt, sinks, false, stream);
      out.eval();
      unsetenv("MLX_OMARCHY_SDPA_ONLINE");

      // Compare each query row against 1D single-row SDPA
      std::vector<array> rows;
      for (int qi = 0; qi < L; ++qi) {
        array q1 = slice(q, {0, 0, qi, 0}, {1, Hq, qi + 1, D}, stream);
        array s1 = reshape(slice(sinks, {qi, 0}, {qi + 1, Hq}, stream), {Hq}, stream);
        rows.push_back(fast::scaled_dot_product_attention(
            q1, k, v, scale, -1, "", std::nullopt, s1, false, stream));
      }
      array ref = concatenate(rows, 2, stream);
      ref.eval();
      CHECK(max_diff(out, ref) < 3e-2);
    }
  }
}

TEST_CASE("omarchy Track A Wave 5: strided MessageGate and transpose-0213 GatedMul") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto make_arr = [&](Shape sh, Dtype dt, float scale = 0.25f) {
    size_t n = 1;
    for (int d : sh) n *= static_cast<size_t>(d);
    std::vector<float> data(n);
    for (size_t i = 0; i < n; ++i) {
      data[i] = static_cast<float>(static_cast<int>((i * 41 + 17) % 29) - 14) * scale * 0.1f;
    }
    return astype(array(data.data(), sh, float32), dt, stream);
  };
  auto max_diff = [&](const array& a, const array& b) {
    array af = astype(a, float32, stream);
    array bf = astype(b, float32, stream);
    af.eval();
    bf.eval();
    const float* pa = af.data<float>();
    const float* pb = bf.data<float>();
    double md = 0.0;
    for (size_t i = 0; i < af.size(); ++i) {
      md = std::max(md, static_cast<double>(std::fabs(pa[i] - pb[i])));
    }
    return md;
  };

  // 1. Strided MessageGatePreDown + MessageGatePost + MessageGatePostNorm across N=1,2,4,5,6,8
  //    using [1, N, 3, D] / [1, N, 4, D] slices (exact Inkling attention_inputs/messages layout).
  const int D = 512;
  const int R = 64;
  array w_down = make_arr({R, 2 * D}, bfloat16, 0.3f);
  array wf = make_arr({D, R}, float32, 0.2f);
  array wm = make_arr({D, R}, float32, 0.2f);
  array lnw = make_arr({D}, bfloat16, 1.0f);
  eval({w_down, wf, wm, lnw});

  for (int N : {1, 2, 4, 5, 6, 8}) {
    array h_bank = make_arr({1, N, 3, D}, float32, 0.8f);
    array m_bank = make_arr({1, N, 4, D}, float32, 0.8f);
    eval({h_bank, m_bank});

    // Non-contiguous strided views (stride 3*D and 4*D along N)
    array h_strided = squeeze(slice(h_bank, {0, 0, 1, 0}, {1, N, 2, D}, stream), 2, stream);
    array m_strided = squeeze(slice(m_bank, {0, 0, 2, 0}, {1, N, 3, D}, stream), 2, stream);
    array h_contig = contiguous(h_strided, false, stream);
    array m_contig = contiguous(m_strided, false, stream);
    eval({h_contig, m_contig});

    // Compare multi-token strided MessageGatePreDown against single-token contiguous rows
    array st_multi = fast::inkling_message_gate_pre_down(h_strided, m_strided, w_down, 1e-6f, stream);
    st_multi.eval();
    std::vector<array> st_rows;
    for (int t = 0; t < N; ++t) {
      array ht = slice(h_contig, {0, t, 0}, {1, t + 1, D}, stream);
      array mt = slice(m_contig, {0, t, 0}, {1, t + 1, D}, stream);
      st_rows.push_back(fast::inkling_message_gate_pre_down(ht, mt, w_down, 1e-6f, stream));
    }
    array st_ref = concatenate(st_rows, 1, stream);
    st_ref.eval();
    CHECK(max_diff(st_multi, st_ref) == 0.0);

    // Compare multi-token strided MessageGatePost against single-token contiguous rows
    array post_multi = fast::inkling_message_gate_post(st_multi, wf, wm, h_strided, m_strided, stream);
    post_multi.eval();
    std::vector<array> post_rows;
    for (int t = 0; t < N; ++t) {
      array stt = slice(st_ref, {0, t, 0}, {1, t + 1, R}, stream);
      array ht = slice(h_contig, {0, t, 0}, {1, t + 1, D}, stream);
      array mt = slice(m_contig, {0, t, 0}, {1, t + 1, D}, stream);
      post_rows.push_back(fast::inkling_message_gate_post(stt, wf, wm, ht, mt, stream));
    }
    array post_ref = concatenate(post_rows, 1, stream);
    post_ref.eval();
    CHECK(max_diff(post_multi, post_ref) == 0.0);

    // Compare strided MessageGatePostNorm against contiguous reference
    array pn_strided = fast::inkling_message_gate_post_norm(
        st_multi, wf, wm, h_strided, m_strided, lnw, 1e-6f, stream);
    array pn_contig = fast::inkling_message_gate_post_norm(
        st_ref, wf, wm, h_contig, m_contig, lnw, 1e-6f, stream);
    eval({pn_strided, pn_contig});
    CHECK(max_diff(pn_strided, pn_contig) == 0.0);
  }

  // 1b. Odd-offset operands at R=64: the N=1 reference takes the plain
  //     Sg32 walk (not the vec2 kernel), so the batch kernel must match
  //     that order too (flag bit 0 clear).
  for (int N : {2, 5}) {
    array st_bank = make_arr({1, N * R + 1}, bfloat16, 0.5f);
    array wf_bank = make_arr({1, D * R + 1}, float32, 0.2f);
    array wm_bank = make_arr({1, D * R + 1}, float32, 0.2f);
    array h_bank = make_arr({1, N, 3, D}, float32, 0.8f);
    array m_bank = make_arr({1, N, 4, D}, float32, 0.8f);
    eval({st_bank, wf_bank, wm_bank, h_bank, m_bank});
    array st_odd =
        reshape(slice(st_bank, {0, 1}, {1, N * R + 1}, stream), {1, N, R}, stream);
    array wf_odd =
        reshape(slice(wf_bank, {0, 1}, {1, D * R + 1}, stream), {D, R}, stream);
    array wm_odd =
        reshape(slice(wm_bank, {0, 1}, {1, D * R + 1}, stream), {D, R}, stream);
    array h_strided = squeeze(slice(h_bank, {0, 0, 1, 0}, {1, N, 2, D}, stream), 2, stream);
    array m_strided = squeeze(slice(m_bank, {0, 0, 2, 0}, {1, N, 3, D}, stream), 2, stream);
    array post_multi = fast::inkling_message_gate_post(
        st_odd, wf_odd, wm_odd, h_strided, m_strided, stream);
    post_multi.eval();
    std::vector<array> post_rows;
    for (int t = 0; t < N; ++t) {
      array stt = slice(st_odd, {0, t, 0}, {1, t + 1, R}, stream);
      array ht = slice(h_strided, {0, t, 0}, {1, t + 1, D}, stream);
      array mt = slice(m_strided, {0, t, 0}, {1, t + 1, D}, stream);
      post_rows.push_back(fast::inkling_message_gate_post(stt, wf_odd, wm_odd, ht, mt, stream));
    }
    array post_ref = concatenate(post_rows, 1, stream);
    post_ref.eval();
    CHECK(max_diff(post_multi, post_ref) == 0.0);
  }

  // 2. Transpose-0213 zero-copy InklingGatedMul ([1, H, L, D].transpose(0, 2, 1, 3))
  for (int L : {1, 4, 5, 6, 8}) {
    const int H = 16, Dh = 128;
    array x_bhld = make_arr({1, H, L, Dh}, bfloat16, 0.7f);
    array g_blhd = make_arr({1, L, H, Dh}, bfloat16, 0.7f);
    eval({x_bhld, g_blhd});
    array x_trans = transpose(x_bhld, {0, 2, 1, 3}, stream);
    array x_contig = contiguous(x_trans, false, stream);
    x_contig.eval();
    array out_zero_copy = fast::inkling_gated_mul(x_trans, g_blhd, stream);
    array out_contig = fast::inkling_gated_mul(x_contig, g_blhd, stream);
    eval({out_zero_copy, out_contig});
    CHECK(max_diff(out_zero_copy, out_contig) == 0.0);
  }

  // 3. Multi-token weight-reusing fused InklingMoeRouter (N=1..8 incl. odd N) bit-identical to N=1
  {
    const int E = 128, Dr = 512, top_k = 8;
    array rw = make_arr({E, Dr}, float32, 0.25f);
    array rb = make_arr({E}, float32, 0.1f);
    eval({rw, rb});
    for (int N : {1, 2, 3, 4, 5, 6, 7, 8}) {
      array rx = make_arr({1, N, Dr}, bfloat16, 0.6f);
      rx.eval();
      auto multi = fast::inkling_moe_router(rx, rw, rb, top_k, 8.0f, 1e-20f, stream);
      eval(multi);
      std::vector<array> idx_rows, wt_rows;
      for (int t = 0; t < N; ++t) {
        array xt = slice(rx, {0, t, 0}, {1, t + 1, Dr}, stream);
        auto single = fast::inkling_moe_router(xt, rw, rb, top_k, 8.0f, 1e-20f, stream);
        idx_rows.push_back(single[0]);
        wt_rows.push_back(single[1]);
      }
      array idx_ref = concatenate(idx_rows, 1, stream);
      array wt_ref = concatenate(wt_rows, 1, stream);
      eval({idx_ref, wt_ref});
      CHECK(max_diff(multi[0], idx_ref) == 0.0);
      CHECK(max_diff(multi[1], wt_ref) == 0.0);
    }
  }

  // 4. InklingQkvrNorm transpose_qkv=true outputs contiguous [1, H, L, D] bit-identical to transpose(0,2,1,3)
  for (int L : {1, 4, 5, 6, 8}) {
    const int Hq = 8, Hkv = 2, Dq = 128, Dr = 16;
    array q = make_arr({1, L, Hq, Dq}, bfloat16, 0.7f);
    array qs = make_arr({Hq, Dq}, bfloat16, 0.9f);
    array k = make_arr({1, L, Hkv, Dq}, bfloat16, 0.7f);
    array v = make_arr({1, L, Hkv, Dq}, bfloat16, 0.7f);
    array r = make_arr({1, L, Hq, Dr}, bfloat16, 0.7f);
    array rs = make_arr({Hq, Dr}, bfloat16, 0.9f);
    eval({q, qs, k, v, r, rs});
    auto ref = fast::inkling_qkvr_norm(q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, false, stream);
    auto tr = fast::inkling_qkvr_norm(q, qs, k, v, r, rs, 10.0f, 8.0f, 1.0f, 1e-6f, true, stream);
    eval(ref);
    eval(tr);
    CHECK(tr[0].shape() == Shape{1, Hq, L, Dq});
    CHECK(tr[1].shape() == Shape{1, Hkv, L, Dq});
    CHECK(tr[2].shape() == Shape{1, Hkv, L, Dq});
    CHECK(tr[3].shape() == Shape{1, L, Hq, Dr});
    CHECK(max_diff(tr[0], transpose(ref[0], {0, 2, 1, 3}, stream)) == 0.0);
    CHECK(max_diff(tr[1], transpose(ref[1], {0, 2, 1, 3}, stream)) == 0.0);
    CHECK(max_diff(tr[2], transpose(ref[2], {0, 2, 1, 3}, stream)) == 0.0);
    CHECK(max_diff(tr[3], ref[3]) == 0.0);
  }
}

TEST_CASE("omarchy inkling ops: strided operands ride in_strides, no materialize") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  auto& dev = omarchy::device(0);
  const auto& caps = dev.capabilities();
  const bool fused_ready =
      dev.compute().binding_limit() >= 10u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 4096u;
  const char* sg32_env = std::getenv("MLX_OMARCHY_INKLING_SG32");
  const bool sg32_on =
      !(sg32_env != nullptr && std::strcmp(sg32_env, "0") == 0);
  const char* convres_env = std::getenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
  const bool convres_split =
      sg32_on &&
      !(convres_env != nullptr && std::strcmp(convres_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 8u;

  auto make_arr = [&](Shape sh, Dtype dt, float scale = 0.25f) {
    size_t n = 1;
    for (int d : sh) n *= static_cast<size_t>(d);
    std::vector<float> data(n);
    for (size_t i = 0; i < n; ++i) {
      data[i] = static_cast<float>(static_cast<int>((i * 41 + 17) % 29) - 14) * scale * 0.1f;
    }
    return astype(array(data.data(), sh, float32), dt, stream);
  };
  auto max_diff = [&](const array& a, const array& b) {
    array af = astype(a, float32, stream);
    array bf = astype(b, float32, stream);
    af.eval();
    bf.eval();
    const float* pa = af.data<float>();
    const float* pb = bf.data<float>();
    double md = 0.0;
    for (size_t i = 0; i < af.size(); ++i) {
      md = std::max(md, static_cast<double>(std::fabs(pa[i] - pb[i])));
    }
    return md;
  };

  // 1. inkling_short_conv with channel-slice st/x views (the MTP verify
  //    layout): last dim contiguous, batch and row strides padded.
  for (int L : {1, 4}) {
    const int B = 2, C = 512, K = 4, pad = 6;
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(K + 1));
    array st_bank = make_arr({B, K - 1, C + pad}, bfloat16);
    array x_bank = make_arr({B, L, C + pad}, bfloat16);
    array w = make_arr({C, K, 1}, bfloat16, 0.5f);
    eval({st_bank, x_bank, w});
    array st_v = slice(st_bank, {0, 0, 0}, {B, K - 1, C}, stream);
    array x_v = slice(x_bank, {0, 0, 0}, {B, L, C}, stream);
    array st_c = contiguous(st_v, false, stream);
    array x_c = contiguous(x_v, false, stream);
    eval({st_c, x_c});

    auto ref = fast::inkling_short_conv(st_c, x_c, w, inv_s, stream);
    eval(ref);
    const uint64_t d0 = dispatches();
    auto got = fast::inkling_short_conv(st_v, x_v, w, inv_s, stream);
    eval(got);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;
    CHECK(max_diff(got[0], ref[0]) == 0.0);
    CHECK(max_diff(got[1], ref[1]) == 0.0);
    if (fused_ready) CHECK(dc == 1u);

    // Kill switch: STRIDED=0 restores the materialize path (still exact).
    setenv("MLX_OMARCHY_INKLING_STRIDED", "0", 1);
    auto leg = fast::inkling_short_conv(st_v, x_v, w, inv_s, stream);
    eval(leg);
    unsetenv("MLX_OMARCHY_INKLING_STRIDED");
    CHECK(max_diff(leg[0], ref[0]) == 0.0);
    CHECK(max_diff(leg[1], ref[1]) == 0.0);
  }

  // 2. inkling_qkvr_norm with head-slice views of a packed bank. The
  //    fused path requires ndim==4 (and shape(0)==1) when
  //    transpose_qkv=true, so the tqkv legs use [1,N,H,D] bank views.
  {
    const int N = 3, Hq = 24, Hkv = 8, Dq = 128, Dr = 16;
    array qkv_bank = make_arr({N, Hq + 2 * Hkv, Dq}, bfloat16);
    array r_bank = make_arr({N, Hq + 4, Dr}, bfloat16);
    array qkv4_bank = make_arr({1, N, Hq + 2 * Hkv, Dq}, bfloat16);
    array r4_bank = make_arr({1, N, Hq + 4, Dr}, bfloat16);
    array qs_bank = make_arr({Hq + 2, Dq + 8}, bfloat16, 0.5f);
    array rs_bank = make_arr({Hq + 2, Dr + 8}, bfloat16, 0.5f);
    eval({qkv_bank, r_bank, qkv4_bank, r4_bank, qs_bank, rs_bank});
    array q_v = slice(qkv_bank, {0, 0, 0}, {N, Hq, Dq}, stream);
    array k_v = slice(qkv_bank, {0, Hq, 0}, {N, Hq + Hkv, Dq}, stream);
    array v_v = slice(qkv_bank, {0, Hq + Hkv, 0}, {N, Hq + 2 * Hkv, Dq}, stream);
    array r_v = slice(r_bank, {0, 0, 0}, {N, Hq, Dr}, stream);
    array q4_v = slice(qkv4_bank, {0, 0, 0, 0}, {1, N, Hq, Dq}, stream);
    array k4_v = slice(qkv4_bank, {0, 0, Hq, 0}, {1, N, Hq + Hkv, Dq}, stream);
    array v4_v = slice(qkv4_bank, {0, 0, Hq + Hkv, 0}, {1, N, Hq + 2 * Hkv, Dq}, stream);
    array r4_v = slice(r4_bank, {0, 0, 0, 0}, {1, N, Hq, Dr}, stream);
    array qs_v = slice(qs_bank, {0, 0}, {Hq, Dq}, stream);
    array rs_v = slice(rs_bank, {0, 0}, {Hq, Dr}, stream);
    array q_c = contiguous(q_v, false, stream);
    array k_c = contiguous(k_v, false, stream);
    array v_c = contiguous(v_v, false, stream);
    array r_c = contiguous(r_v, false, stream);
    array q4_c = contiguous(q4_v, false, stream);
    array k4_c = contiguous(k4_v, false, stream);
    array v4_c = contiguous(v4_v, false, stream);
    array r4_c = contiguous(r4_v, false, stream);
    array qs_c = contiguous(qs_v, false, stream);
    array rs_c = contiguous(rs_v, false, stream);
    eval({q_c, k_c, v_c, r_c, q4_c, k4_c, v4_c, r4_c, qs_c, rs_c});

    for (float tau : {1.0f, 1.35f}) {
      for (bool tqkv : {false, true}) {
        const array& qi = tqkv ? q4_v : q_v;
        const array& ki = tqkv ? k4_v : k_v;
        const array& vi = tqkv ? v4_v : v_v;
        const array& ri = tqkv ? r4_v : r_v;
        const array& qr = tqkv ? q4_c : q_c;
        const array& kr = tqkv ? k4_c : k_c;
        const array& vr = tqkv ? v4_c : v_c;
        const array& rr = tqkv ? r4_c : r_c;
        auto ref = fast::inkling_qkvr_norm(
            qr, qs_c, kr, vr, rr, rs_c, 10.0f, 10.0f, tau, 1e-6f, tqkv, stream);
        eval(ref);
        const uint64_t d0 = dispatches();
        auto got = fast::inkling_qkvr_norm(
            qi, qs_v, ki, vi, ri, rs_v, 10.0f, 10.0f, tau, 1e-6f, tqkv, stream);
        eval(got);
        omarchy::get_command_encoder(stream).synchronize();
        const uint64_t dc = dispatches() - d0;
        for (size_t j = 0; j < 4; ++j) {
          CHECK(max_diff(got[j], ref[j]) == 0.0);
        }
        if (fused_ready) CHECK(dc == 1u);
      }
    }
  }

  // 3. inkling_post_attn_conv_norm / inkling_post_mlp_conv_res with
  //    strided st/x/br(res) — covers base, sg32 and channel-split routes.
  for (int C : {512, 2304}) {
    const int B = 1, L = 4, K = 4, pad = 8;
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(K + 1));
    array st_bank = make_arr({B, K - 1, C + pad}, bfloat16);
    array x_bank = make_arr({B, L, C + pad}, bfloat16);
    array br_bank = make_arr({B, L, C + pad}, bfloat16);
    array rs_bank = make_arr({B, L, C + pad}, float32);
    array w = make_arr({C, K, 1}, bfloat16, 0.5f);
    eval({st_bank, x_bank, br_bank, rs_bank, w});
    array st_v = slice(st_bank, {0, 0, 0}, {B, K - 1, C}, stream);
    array x_v = slice(x_bank, {0, 0, 0}, {B, L, C}, stream);
    array br_v = slice(br_bank, {0, 0, 0}, {B, L, C}, stream);
    array rs_v = slice(rs_bank, {0, 0, 0}, {B, L, C}, stream);
    array st_c = contiguous(st_v, false, stream);
    array x_c = contiguous(x_v, false, stream);
    array br_c = contiguous(br_v, false, stream);
    array rs_c = contiguous(rs_v, false, stream);
    eval({st_c, x_c, br_c, rs_c});

    for (bool add_res : {false, true}) {
      auto ref = fast::inkling_post_attn_conv_norm(
          st_c, x_c, w, br_c, inv_s, 1e-6f, add_res, stream);
      eval(ref);
      const uint64_t d0 = dispatches();
      auto got = fast::inkling_post_attn_conv_norm(
          st_v, x_v, w, br_v, inv_s, 1e-6f, add_res, stream);
      eval(got);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;
      for (size_t j = 0; j < 3; ++j) {
        CHECK(max_diff(got[j], ref[j]) == 0.0);
      }
      if (fused_ready) {
        CHECK(dc == ((convres_split && !convres_apply_fused(B * L)) ? 2u : 1u));
      }
    }

    auto ref = fast::inkling_post_mlp_conv_res(
        st_c, x_c, w, rs_c, inv_s, 1e-6f, stream);
    eval(ref);
    const uint64_t d0 = dispatches();
    auto got = fast::inkling_post_mlp_conv_res(
        st_v, x_v, w, rs_v, inv_s, 1e-6f, stream);
    eval(got);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;
    for (size_t j = 0; j < 3; ++j) {
      CHECK(max_diff(got[j], ref[j]) == 0.0);
    }
    if (fused_ready) {
      CHECK(dc == ((convres_split && !convres_apply_fused(B * L)) ? 2u : 1u));
    }
  }

  // 4. inkling_gated_mul with padded channel-slice operands: x and g ride
  //    in_strides/out_strides under flags bit 1 (non-t0213 strides).
  for (int L : {1, 4}) {
    const int B = 2, C = 9216, pad = 6;
    array x_bank = make_arr({B, L, C + pad}, bfloat16);
    array g_bank = make_arr({B, L, C + pad}, bfloat16, 1.5f);
    eval({x_bank, g_bank});
    array x_v = slice(x_bank, {0, 0, 0}, {B, L, C}, stream);
    array g_v = slice(g_bank, {0, 0, 0}, {B, L, C}, stream);
    array x_c = contiguous(x_v, false, stream);
    array g_c = contiguous(g_v, false, stream);
    eval({x_c, g_c});

    array ref = fast::inkling_gated_mul(x_c, g_c, stream);
    ref.eval();
    const uint64_t d0 = dispatches();
    array got = fast::inkling_gated_mul(x_v, g_v, stream);
    got.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;
    CHECK(max_diff(got, ref) == 0.0);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 5. take: a padded-slice table rides per-dim in_strides + the gathered
  //    axis stride in matrix_m; the dense indices are unchanged.
  {
    const int R = 8, C = 72, pad = 5;
    array tab_bank = make_arr({R, C + pad}, bfloat16);
    tab_bank.eval();
    array tab_v = slice(tab_bank, {0, 0}, {R, C}, stream);
    array tab_c = contiguous(tab_v, false, stream);
    array idx = array({2, 0, 5, 1, 7, 3}, int32);
    eval({tab_c, idx});

    array ref = take(tab_c, idx, 0, stream);
    ref.eval();
    const uint64_t d0 = dispatches();
    array got = take(tab_v, idx, 0, stream);
    got.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;
    CHECK(max_diff(got, ref) == 0.0);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 6. inkling_dyn_short_conv with all four operands as padded slices:
  //    st/x/dw/sw each ride their real strides under flags bit 1.
  for (int L : {1, 4}) {
    const int B = 2, C = 1024, K = 4, H = 8, pad = 6;
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(2 * K + 1));
    array st_bank = make_arr({B, K - 1, C + pad}, bfloat16);
    array x_bank = make_arr({B, L, C + pad}, bfloat16);
    array dw_bank = make_arr({B, L, H * K + pad}, bfloat16, 0.4f);
    array sw_bank = make_arr({K, C + pad}, bfloat16, 0.4f);
    eval({st_bank, x_bank, dw_bank, sw_bank});
    array st_v = slice(st_bank, {0, 0, 0}, {B, K - 1, C}, stream);
    array x_v = slice(x_bank, {0, 0, 0}, {B, L, C}, stream);
    array dw_v = slice(dw_bank, {0, 0, 0}, {B, L, H * K}, stream);
    array sw_v = slice(sw_bank, {0, 0}, {K, C}, stream);
    array st_c = contiguous(st_v, false, stream);
    array x_c = contiguous(x_v, false, stream);
    array dw_c = contiguous(dw_v, false, stream);
    array sw_c = contiguous(sw_v, false, stream);
    eval({st_c, x_c, dw_c, sw_c});

    auto ref = fast::inkling_dyn_short_conv(
        st_c, x_c, dw_c, sw_c, H, inv_s, stream);
    eval(ref);
    const uint64_t d0 = dispatches();
    auto got = fast::inkling_dyn_short_conv(
        st_v, x_v, dw_v, sw_v, H, inv_s, stream);
    eval(got);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;
    CHECK(max_diff(got[0], ref[0]) == 0.0);
    CHECK(max_diff(got[1], ref[1]) == 0.0);
    if (fused_ready) CHECK(dc == 1u);
  }
}

TEST_CASE("InklingMoeRouterTopK handles top_k > E without OOB access") {
  if (!compute_available()) {
    return;
  }
  Stream stream = new_stream(Device::gpu);
  auto bind_arr = [](const array& a) {
    auto* buffer = static_cast<const omarchy::VulkanBuffer*>(a.buffer().ptr());
    return omarchy::ComputeBinding{buffer->buffer, 0, buffer->size};
  };

  constexpr uint32_t N = 2;
  constexpr uint32_t E = 4;
  constexpr uint32_t K = 8; // K > E exercises win_e == 0xffffffffu sentinel
  constexpr float route_scale = 8.0f;
  constexpr float eps = 1e-20f;

  // Row 0: distinct biased scores -> expected order 2, 0, 3, 1.
  // Row 1: all biased scores tied at 1.0 -> lowest-index tie-break 0, 1, 2, 3.
  const std::vector<float> scores_host = {
      0.40f, 0.10f, 0.60f, 0.30f,
      0.50f, 0.50f, 0.50f, 0.50f,
  };
  const std::vector<float> bias_host = {0.20f, 0.05f, 0.30f, 0.10f};
  // Adjust row 1 scores so score + bias is identical (1.0f) across all 4 experts.
  std::vector<float> scores_tied = scores_host;
  for (uint32_t e = 0; e < E; ++e) {
    scores_tied[E + e] = 1.0f - bias_host[e];
  }

  array scores = astype(array(scores_tied.data(), Shape{N, E}, float32), float32, stream);
  array bias = astype(array(bias_host.data(), Shape{E}, float32), float32, stream);
  eval({scores, bias});

  const auto& caps = omarchy::device(0).capabilities();
  constexpr VkSubgroupFeatureFlags need =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  const bool sg32_ok =
      caps.subgroup_size == 32u &&
      (caps.subgroup_operations & need) == need &&
      caps.subgroup_size_32_admitted_max_wg >= 32u;

  std::vector<omarchy::ComputeKernel> kernels = {
      omarchy::ComputeKernel::InklingMoeRouterTopKF32};
  if (sg32_ok) {
    kernels.push_back(omarchy::ComputeKernel::InklingMoeRouterTopKSg32F32);
  }

  const uint32_t exp_idx[2][4] = {{2u, 0u, 3u, 1u}, {0u, 1u, 2u, 3u}};

  for (auto kernel : kernels) {
    // Seed output buffers with sentinel values so unwritten slots fail immediately.
    array idx_out = full({N, K}, 99u, uint32, stream);
    array wt_out = full({N, K}, -1.0f, float32, stream);
    eval({idx_out, wt_out});

    omarchy::ComputeParams p2;
    p2.count = N;
    p2.matrix_m = E;
    p2.matrix_k = K;
    p2.alpha = route_scale;
    p2.beta = eps;
    p2.lhs_offset = 0u;
    p2.rhs_offset = 0u;
    p2.output_offset = 0u;
    p2.aux_size = 0u;

    std::array<omarchy::ComputeBinding, 4> b2{
        bind_arr(scores), bind_arr(bias), bind_arr(idx_out), bind_arr(wt_out)};
    auto& encoder = omarchy::get_command_encoder(stream);
    encoder.dispatch_compute(kernel, b2, p2, N, 1u, 1u);
    encoder.synchronize();

    auto idx_cpu = flat(idx_out, stream);
    auto wt_cpu = flat(wt_out, stream);
    REQUIRE(idx_cpu.size() == N * K);
    REQUIRE(wt_cpu.size() == N * K);

    for (uint32_t row = 0; row < N; ++row) {
      float sum_s = 0.0f;
      for (uint32_t e = 0; e < E; ++e) {
        sum_s += scores_tied[row * E + e];
      }
      const float inv_d = route_scale / (sum_s + eps);
      for (uint32_t k = 0; k < E; ++k) {
        const uint32_t got_e = static_cast<uint32_t>(idx_cpu[row * K + k]);
        CHECK(got_e == exp_idx[row][k]);
        const float exp_w = scores_tied[row * E + exp_idx[row][k]] * inv_d;
        CHECK(std::fabs(wt_cpu[row * K + k] - exp_w) < 1e-5f);
      }
      for (uint32_t k = E; k < K; ++k) {
        CHECK(static_cast<uint32_t>(idx_cpu[row * K + k]) == 0u);
        CHECK(wt_cpu[row * K + k] == 0.0f);
      }
    }
  }
}

TEST_CASE("sdpa decode online q8 mask sinks matches float64 reference") {
  if (!gpu::is_available()) {
    return;
  }
  Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::get_command_encoder(stream).device();
  const auto& caps = dev.capabilities();
  constexpr uint32_t kQ8Threads = 1024u;
  // Mirror of the dispatch gate in primitives.cpp: shader shared usage is
  // s_max[32] + s_sum[32] + s_o[32 * (D + 1)] with S_O_STRIDE = 129 =
  // 4192 floats = 16,768 B.
  constexpr uint32_t kQ8Shared = 16768u;
  constexpr VkSubgroupFeatureFlags kQ8Features =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool q8_ready =
      dev.compute().binding_limit() >= 10u &&
      caps.storage_buffer_16bit_access &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= kQ8Threads) &&
      caps.max_compute_work_group_invocations >= kQ8Threads &&
      caps.max_compute_work_group_size[0] >= kQ8Threads &&
      caps.max_compute_shared_memory_size >= kQ8Shared &&
      (caps.subgroup_operations & kQ8Features) == kQ8Features;

  struct Case {
    int heads;
    int kv_heads;
    int keys;
    int cap;
    int group_size;
    bool use_mask;
    bool broadcast_mask;
    bool use_sinks;
    bool all_masked;
    bool finite_floor = false;
  };
  const std::vector<Case> cases = {
      {24, 8, 1, 0, 64, true, false, true, false},
      {24, 8, 15, 0, 64, true, false, true, false},
      {24, 8, 31, 0, 64, true, false, true, false},
      {24, 8, 32, 0, 64, true, false, true, false},
      {24, 8, 33, 0, 64, true, false, true, false},
      {24, 8, 64, 0, 64, true, false, true, false},
      {24, 8, 73, 128, 64, true, false, true, false},   // sliced preallocated cache
      {24, 8, 256, 0, 64, true, false, true, false},
      {24, 8, 1024, 0, 64, true, false, true, false},
      {24, 8, 73, 128, 32, true, false, true, false},   // group_size=32 + sliced
      {24, 8, 256, 0, 32, true, false, true, false},    // group_size=32
      {24, 8, 65, 0, 64, true, true, true, false},      // broadcast mask
      {24, 8, 65, 0, 64, false, false, true, false},    // sinks only
      {24, 8, 65, 0, 64, true, false, false, false},    // mask only
      {24, 8, 65, 0, 64, false, false, false, false},   // neither mask nor sinks
      {8, 8, 65, 0, 64, true, false, false, false, true}, // finite BF16 floor
      {8, 8, 64, 0, 64, true, false, true, true},       // all -inf masked + sinks
      {8, 8, 64, 0, 64, true, false, false, true},      // all -inf masked without sinks
  };

  constexpr int width = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));

  auto ref_mask_sinks = [](const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v,
                           const std::vector<float>* mask,
                           int mask_heads,
                           const std::vector<float>* sinks,
                           int heads,
                           int kv_heads,
                           int keys,
                           int w,
                           double sc) {
    std::vector<double> out(static_cast<size_t>(heads) * w, 0.0);
    const int group = heads / kv_heads;
    for (int h = 0; h < heads; ++h) {
      const int kvh = h / group;
      const int mh = (mask_heads == 1) ? 0 : h;
      const double origin = attention_bias_origin(mask, sinks, h, mh, keys);
      std::vector<double> scores(keys);
      double mx = -std::numeric_limits<double>::infinity();
      for (int j = 0; j < keys; ++j) {
        double mval = mask ? static_cast<double>((*mask)[static_cast<size_t>(mh) * keys + j]) : 0.0;
        if (std::isinf(mval) && mval < 0.0) {
          scores[j] = -std::numeric_limits<double>::infinity();
          continue;
        }
        double dot = 0.0;
        const float* kr = &k[(static_cast<size_t>(kvh) * keys + j) * w];
        for (int d = 0; d < w; ++d) {
          dot += static_cast<double>(q[static_cast<size_t>(h) * w + d]) * kr[d];
        }
        scores[j] = dot * sc + (mval - origin);
        mx = std::max(mx, scores[j]);
      }
      double sink_val = -std::numeric_limits<double>::infinity();
      if (sinks != nullptr) {
        sink_val = static_cast<double>((*sinks)[h]) - origin;
        mx = std::max(mx, sink_val);
      }
      if (mx == -std::numeric_limits<double>::infinity()) {
        continue;
      }
      double sum = (sinks != nullptr) ? std::exp(sink_val - mx) : 0.0;
      std::vector<double> acc(w, 0.0);
      for (int j = 0; j < keys; ++j) {
        if (std::isinf(scores[j]) && scores[j] < 0.0) {
          continue;
        }
        double p = std::exp(scores[j] - mx);
        sum += p;
        const float* vr = &v[(static_cast<size_t>(kvh) * keys + j) * w];
        for (int d = 0; d < w; ++d) {
          acc[d] += p * static_cast<double>(vr[d]);
        }
      }
      for (int d = 0; d < w; ++d) {
        out[static_cast<size_t>(h) * w + d] = acc[d] / sum;
      }
    }
    return out;
  };

  for (const auto& c : cases) {
    const int alloc_keys = c.cap > c.keys ? c.cap : c.keys;
    Stored q = make_bf16(
        pattern(static_cast<size_t>(c.heads) * width, 13 + c.keys, 0.7f),
        Shape{1, c.heads, 1, width}, stream);
    Stored k_full = make_bf16(
        pattern(static_cast<size_t>(c.kv_heads) * alloc_keys * width, 47 + c.keys, 0.7f),
        Shape{1, c.kv_heads, alloc_keys, width}, stream);
    Stored v_full = make_bf16(
        pattern(static_cast<size_t>(c.kv_heads) * alloc_keys * width, 89 + c.keys, 0.7f),
        Shape{1, c.kv_heads, alloc_keys, width}, stream);

    auto qk_full = quantize(k_full.x, c.group_size, 8, "affine", std::nullopt, stream);
    auto qv_full = quantize(v_full.x, c.group_size, 8, "affine", std::nullopt, stream);
    for (auto& a : qk_full) a.eval();
    for (auto& a : qv_full) a.eval();

    auto slice_k = [&](const array& a) -> array {
      if (alloc_keys == c.keys) {
        return a;
      }
      return slice(a, Shape{0, 0, 0, 0},
                   Shape{a.shape(0), a.shape(1), c.keys, a.shape(3)}, stream);
    };
    array kq = slice_k(qk_full[0]);
    array ks = slice_k(qk_full[1]);
    array kb = slice_k(qk_full[2]);
    array vq = slice_k(qv_full[0]);
    array vs = slice_k(qv_full[1]);
    array vb = slice_k(qv_full[2]);
    kq.eval(); ks.eval(); kb.eval();
    vq.eval(); vs.eval(); vb.eval();

    // Reference uses the exact quantized-then-dequantized K and V values.
    array k_dq = dequantize(kq, ks, kb, c.group_size, 8, "affine", std::nullopt, std::nullopt, stream);
    array v_dq = dequantize(vq, vs, vb, c.group_size, 8, "affine", std::nullopt, std::nullopt, stream);
    std::vector<float> k_dq_vals = flat(k_dq, stream);
    std::vector<float> v_dq_vals = flat(v_dq, stream);

    std::optional<Stored> mask_st;
    int mask_heads = 0;
    if (c.use_mask) {
      mask_heads = c.broadcast_mask ? 1 : c.heads;
      std::vector<float> mv(static_cast<size_t>(mask_heads) * c.keys, 0.0f);
      if (c.all_masked) {
        std::fill(mv.begin(), mv.end(), -std::numeric_limits<float>::infinity());
      } else {
        mv = pattern(mv.size(), 307 + c.keys, 1.5f);
        for (int h = 0; h < mask_heads; ++h) {
          for (int k_i = 0; k_i < c.keys; ++k_i) {
            if (c.keys >= 15 && (k_i % 7 == 5)) {
              mv[static_cast<size_t>(h) * c.keys + k_i] =
                  -std::numeric_limits<float>::infinity();
            }
          }
        }
      }
      if (c.finite_floor) {
        set_finite_floor_mask(mv, c.keys);
      }
      mask_st = make_bf16(mv, Shape{1, mask_heads, 1, c.keys}, stream);
    }
    std::optional<Stored> sinks_st;
    if (c.use_sinks) {
      sinks_st = make_bf16(
          pattern(static_cast<size_t>(c.heads), 509 + c.keys, 2.5f),
          Shape{c.heads}, stream);
    }

    std::vector<double> ref = ref_mask_sinks(
        q.values, k_dq_vals, v_dq_vals,
        mask_st ? &mask_st->values : nullptr, mask_heads,
        sinks_st ? &sinks_st->values : nullptr,
        c.heads, c.kv_heads, c.keys, width, scale);

    auto run_q8 = [&](const char* q8_flag) {
      if (q8_flag != nullptr) {
        setenv("MLX_OMARCHY_Q8_SDPA_DECODE", q8_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_Q8_SDPA_DECODE");
      }
      unsetenv("MLX_OMARCHY_SDPA_ONLINE");
      unsetenv("MLX_OMARCHY_SDPA_DECODE");
      const uint64_t before = dispatches();
      array out = fast::quantized_sdpa_decode(
          q.x, kq, ks, kb, vq, vs, vb,
          scale, c.group_size, 8,
          mask_st ? std::optional<array>(mask_st->x) : std::nullopt,
          sinks_st ? std::optional<array>(sinks_st->x) : std::nullopt,
          stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t launched = dispatches() - before;
      const int64_t kid = omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv("MLX_OMARCHY_Q8_SDPA_DECODE");
      return std::tuple{flat(out, stream), launched, kid};
    };

    auto [base_out, base_disp, base_kid] = run_q8("0");
    auto [fast_out, fast_disp, fast_kid] = run_q8(nullptr);
    (void)base_disp;
    (void)base_kid;

    double rounding = 0.0;
    for (double r : ref) {
      rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
    }
    Errors e_base = error_against(base_out, ref);
    Errors e_fast = error_against(fast_out, ref);
    INFO("q8 keys=" << c.keys << " cap=" << c.cap << " gs=" << c.group_size
         << " mask=" << c.use_mask << " bcast=" << c.broadcast_mask
         << " sinks=" << c.use_sinks << " all_masked=" << c.all_masked);
    for (float x : fast_out) {
      CHECK(std::isfinite(x));
    }
    if (c.all_masked) {
      CHECK(e_fast.max == 0.0);
    } else {
      CHECK(e_fast.max <= e_base.max + 2.0 * rounding + 1e-6);
      CHECK(e_fast.mean <= e_base.mean + 0.25 * rounding + 1e-7);
      CHECK(e_fast.max <= 3.0 * rounding + 1e-5);
    }
    if (q8_ready && c.group_size == 64) {
      // At short k_len the fused online q8 kernel wins; past the Ms window
      // decode splits into the Wave 5D/6C Ms path (P1+P2).
      if (c.keys <= 256) {
        CHECK_EQ(fast_disp, 1u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128));
      } else {
        CHECK_EQ(fast_disp, 2u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeSplitMsP2BF16Hd128));
      }
    }
    if (c.group_size == 32) {
      // gs32 is not routed to the fused kernel: its receipt arm diverged
      // tokens on all three prompts (receipts/2026-12-01-inkling-q8kv-sdpa-online).
      CHECK_NE(fast_kid, static_cast<int64_t>(
          omarchy::ComputeKernel::SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128));
    }
  }
}

TEST_CASE("sdpa decode online q4 mask sinks matches float64 reference") {
  if (!gpu::is_available()) {
    return;
  }
  Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::get_command_encoder(stream).device();
  const auto& caps = dev.capabilities();
  constexpr uint32_t kQ4Threads = 1024u;
  // Mirror of the dispatch gate in primitives.cpp (same shared footprint as
  // the q8 sibling: s_max[32] + s_sum[32] + s_o[32 * 129] = 16,768 B).
  constexpr uint32_t kQ4Shared = 16768u;
  constexpr VkSubgroupFeatureFlags kQ4Features =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool q4_ready =
      dev.compute().binding_limit() >= 10u &&
      caps.storage_buffer_16bit_access &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= kQ4Threads) &&
      caps.max_compute_work_group_invocations >= kQ4Threads &&
      caps.max_compute_work_group_size[0] >= kQ4Threads &&
      caps.max_compute_shared_memory_size >= kQ4Shared &&
      (caps.subgroup_operations & kQ4Features) == kQ4Features;
  // The fused q4 kernel is shift-heavy nibble decode — the class stock Mesa
  // (< 26.2.4) miscompiles (the backend records the warning at init). Gate
  // only the numeric checks on it: finiteness, all-masked and dispatch
  // assertions still run; every assertion runs on >= 26.2.4, the packaged
  // fork, and non-stock drivers.
  bool q4_shift_unsafe = false;
  {
    const auto& info = gpu::device_info(0);
    auto warn = info.find("stock_driver_warning");
    if (warn != info.end()) {
      if (auto* w = std::get_if<std::string>(&warn->second)) {
        q4_shift_unsafe = !w->empty();
      }
    }
  }

  struct Case {
    int heads;
    int kv_heads;
    int keys;
    int cap;
    int group_size;
    bool use_mask;
    bool broadcast_mask;
    bool use_sinks;
    bool all_masked;
    bool finite_floor = false;
  };
  const std::vector<Case> cases = {
      {24, 8, 1, 0, 64, true, false, true, false},
      {24, 8, 15, 0, 64, true, false, true, false},
      {24, 8, 31, 0, 64, true, false, true, false},
      {24, 8, 32, 0, 64, true, false, true, false},
      {24, 8, 33, 0, 64, true, false, true, false},
      {24, 8, 64, 0, 64, true, false, true, false},
      {24, 8, 73, 128, 64, true, false, true, false},   // sliced preallocated cache
      {24, 8, 256, 0, 64, true, false, true, false},
      {24, 8, 1024, 0, 64, true, false, true, false},
      {24, 8, 73, 128, 32, true, false, true, false},   // group_size=32 + sliced
      {24, 8, 256, 0, 32, true, false, true, false},    // group_size=32
      {24, 8, 65, 0, 64, true, true, true, false},      // broadcast mask
      {24, 8, 65, 0, 64, false, false, true, false},    // sinks only
      {24, 8, 65, 0, 64, true, false, false, false},    // mask only
      {24, 8, 65, 0, 64, false, false, false, false},   // neither mask nor sinks
      {8, 8, 65, 0, 64, true, false, false, false, true}, // finite BF16 floor
      {8, 8, 64, 0, 64, true, false, true, true},       // all -inf masked + sinks
      {8, 8, 64, 0, 64, true, false, false, true},      // all -inf masked without sinks
  };

  constexpr int width = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));

  auto ref_mask_sinks = [](const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v,
                           const std::vector<float>* mask,
                           int mask_heads,
                           const std::vector<float>* sinks,
                           int heads,
                           int kv_heads,
                           int keys,
                           int w,
                           double sc) {
    std::vector<double> out(static_cast<size_t>(heads) * w, 0.0);
    const int group = heads / kv_heads;
    for (int h = 0; h < heads; ++h) {
      const int kvh = h / group;
      const int mh = (mask_heads == 1) ? 0 : h;
      const double origin = attention_bias_origin(mask, sinks, h, mh, keys);
      std::vector<double> scores(keys);
      double mx = -std::numeric_limits<double>::infinity();
      for (int j = 0; j < keys; ++j) {
        double mval = mask ? static_cast<double>((*mask)[static_cast<size_t>(mh) * keys + j]) : 0.0;
        if (std::isinf(mval) && mval < 0.0) {
          scores[j] = -std::numeric_limits<double>::infinity();
          continue;
        }
        double dot = 0.0;
        const float* kr = &k[(static_cast<size_t>(kvh) * keys + j) * w];
        for (int d = 0; d < w; ++d) {
          dot += static_cast<double>(q[static_cast<size_t>(h) * w + d]) * kr[d];
        }
        scores[j] = dot * sc + (mval - origin);
        mx = std::max(mx, scores[j]);
      }
      double sink_val = -std::numeric_limits<double>::infinity();
      if (sinks != nullptr) {
        sink_val = static_cast<double>((*sinks)[h]) - origin;
        mx = std::max(mx, sink_val);
      }
      if (mx == -std::numeric_limits<double>::infinity()) {
        continue;
      }
      double sum = (sinks != nullptr) ? std::exp(sink_val - mx) : 0.0;
      std::vector<double> acc(w, 0.0);
      for (int j = 0; j < keys; ++j) {
        if (std::isinf(scores[j]) && scores[j] < 0.0) {
          continue;
        }
        double p = std::exp(scores[j] - mx);
        sum += p;
        const float* vr = &v[(static_cast<size_t>(kvh) * keys + j) * w];
        for (int d = 0; d < w; ++d) {
          acc[d] += p * static_cast<double>(vr[d]);
        }
      }
      for (int d = 0; d < w; ++d) {
        out[static_cast<size_t>(h) * w + d] = acc[d] / sum;
      }
    }
    return out;
  };

  for (const auto& c : cases) {
    const int alloc_keys = c.cap > c.keys ? c.cap : c.keys;
    Stored q = make_bf16(
        pattern(static_cast<size_t>(c.heads) * width, 13 + c.keys, 0.7f),
        Shape{1, c.heads, 1, width}, stream);
    Stored k_full = make_bf16(
        pattern(static_cast<size_t>(c.kv_heads) * alloc_keys * width, 47 + c.keys, 0.7f),
        Shape{1, c.kv_heads, alloc_keys, width}, stream);
    Stored v_full = make_bf16(
        pattern(static_cast<size_t>(c.kv_heads) * alloc_keys * width, 89 + c.keys, 0.7f),
        Shape{1, c.kv_heads, alloc_keys, width}, stream);

    auto qk_full = quantize(k_full.x, c.group_size, 4, "affine", std::nullopt, stream);
    auto qv_full = quantize(v_full.x, c.group_size, 4, "affine", std::nullopt, stream);
    for (auto& a : qk_full) a.eval();
    for (auto& a : qv_full) a.eval();

    auto slice_k = [&](const array& a) -> array {
      if (alloc_keys == c.keys) {
        return a;
      }
      return slice(a, Shape{0, 0, 0, 0},
                   Shape{a.shape(0), a.shape(1), c.keys, a.shape(3)}, stream);
    };
    array kq = slice_k(qk_full[0]);
    array ks = slice_k(qk_full[1]);
    array kb = slice_k(qk_full[2]);
    array vq = slice_k(qv_full[0]);
    array vs = slice_k(qv_full[1]);
    array vb = slice_k(qv_full[2]);
    kq.eval(); ks.eval(); kb.eval();
    vq.eval(); vs.eval(); vb.eval();

    // Reference uses the exact quantized-then-dequantized K and V values.
    array k_dq = dequantize(kq, ks, kb, c.group_size, 4, "affine", std::nullopt, std::nullopt, stream);
    array v_dq = dequantize(vq, vs, vb, c.group_size, 4, "affine", std::nullopt, std::nullopt, stream);
    std::vector<float> k_dq_vals = flat(k_dq, stream);
    std::vector<float> v_dq_vals = flat(v_dq, stream);

    std::optional<Stored> mask_st;
    int mask_heads = 0;
    if (c.use_mask) {
      mask_heads = c.broadcast_mask ? 1 : c.heads;
      std::vector<float> mv(static_cast<size_t>(mask_heads) * c.keys, 0.0f);
      if (c.all_masked) {
        std::fill(mv.begin(), mv.end(), -std::numeric_limits<float>::infinity());
      } else {
        mv = pattern(mv.size(), 307 + c.keys, 1.5f);
        for (int h = 0; h < mask_heads; ++h) {
          for (int k_i = 0; k_i < c.keys; ++k_i) {
            if (c.keys >= 15 && (k_i % 7 == 5)) {
              mv[static_cast<size_t>(h) * c.keys + k_i] =
                  -std::numeric_limits<float>::infinity();
            }
          }
        }
      }
      if (c.finite_floor) {
        set_finite_floor_mask(mv, c.keys);
      }
      mask_st = make_bf16(mv, Shape{1, mask_heads, 1, c.keys}, stream);
    }
    std::optional<Stored> sinks_st;
    if (c.use_sinks) {
      sinks_st = make_bf16(
          pattern(static_cast<size_t>(c.heads), 509 + c.keys, 2.5f),
          Shape{c.heads}, stream);
    }

    std::vector<double> ref = ref_mask_sinks(
        q.values, k_dq_vals, v_dq_vals,
        mask_st ? &mask_st->values : nullptr, mask_heads,
        sinks_st ? &sinks_st->values : nullptr,
        c.heads, c.kv_heads, c.keys, width, scale);

    auto run_q4 = [&](const char* q4_flag) {
      if (q4_flag != nullptr) {
        setenv("MLX_OMARCHY_Q4_SDPA_DECODE", q4_flag, 1);
      } else {
        unsetenv("MLX_OMARCHY_Q4_SDPA_DECODE");
      }
      unsetenv("MLX_OMARCHY_SDPA_ONLINE");
      unsetenv("MLX_OMARCHY_SDPA_DECODE");
      const uint64_t before = dispatches();
      array out = fast::quantized_sdpa_decode(
          q.x, kq, ks, kb, vq, vs, vb,
          scale, c.group_size, 4,
          mask_st ? std::optional<array>(mask_st->x) : std::nullopt,
          sinks_st ? std::optional<array>(sinks_st->x) : std::nullopt,
          stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t launched = dispatches() - before;
      const int64_t kid = omarchy::trace::counters().last_dispatched_kernel.load();
      unsetenv("MLX_OMARCHY_Q4_SDPA_DECODE");
      return std::tuple{flat(out, stream), launched, kid};
    };

    auto [base_out, base_disp, base_kid] = run_q4("0");
    auto [fast_out, fast_disp, fast_kid] = run_q4(nullptr);
    (void)base_disp;
    (void)base_kid;

    double rounding = 0.0;
    for (double r : ref) {
      rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
    }
    Errors e_base = error_against(base_out, ref);
    Errors e_fast = error_against(fast_out, ref);
    INFO("q4 keys=" << c.keys << " cap=" << c.cap << " gs=" << c.group_size
         << " mask=" << c.use_mask << " bcast=" << c.broadcast_mask
         << " sinks=" << c.use_sinks << " all_masked=" << c.all_masked);
    for (float x : fast_out) {
      CHECK(std::isfinite(x));
    }
    if (c.all_masked) {
      CHECK(e_fast.max == 0.0);
    } else if (!q4_shift_unsafe) {
      CHECK(e_fast.max <= e_base.max + 2.0 * rounding + 1e-6);
      CHECK(e_fast.mean <= e_base.mean + 0.25 * rounding + 1e-7);
      CHECK(e_fast.max <= 3.0 * rounding + 1e-5);
    }
    if (q4_ready && c.group_size == 64) {
      const int g = c.heads / c.kv_heads;
      const bool split_q4_group = (g == 1 || g == 2 || g == 3 || g == 4 || g == 8);
      const bool expect_split_q4 = c.keys >= 1024 && split_q4_group &&
          caps.max_compute_shared_memory_size >= 8192u &&
          caps.max_compute_work_group_invocations >= 128u &&
          caps.max_compute_work_group_size[0] >= 128u &&
          split_binding_limit(stream) >= 9u;
      if (expect_split_q4) {
        CHECK_EQ(fast_disp, 2u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeSplitMsP2BF16Hd128));
        // MLX_OMARCHY_SDPA_SPLIT_Q4=0 restores the single-dispatch online q4 kernel.
        setenv("MLX_OMARCHY_SDPA_SPLIT_Q4", "0", 1);
        auto [online_out, online_disp, online_kid] = run_q4(nullptr);
        unsetenv("MLX_OMARCHY_SDPA_SPLIT_Q4");
        CHECK_EQ(online_disp, 1u);
        CHECK_EQ(online_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128));
        (void)online_out;
      } else {
        CHECK_EQ(fast_disp, 1u);
        CHECK_EQ(fast_kid, static_cast<int64_t>(
            omarchy::ComputeKernel::SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128));
      }
      // Env kill switch takes the reference route.
      CHECK_NE(base_kid, static_cast<int64_t>(
          omarchy::ComputeKernel::SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128));
    }
    if (c.group_size == 32) {
      // gs32 is not routed to either quantized kernel.
      CHECK_NE(fast_kid, static_cast<int64_t>(
          omarchy::ComputeKernel::SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128));
    }
  }
}

TEST_CASE("inkling_relative_attention prefill matches the composed float32 reference") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::get_command_encoder(stream).device().capabilities();
  // MLX_OMARCHY_INKLING_REL_ATTN=1 takes the 16x16x16 kernel where the part advertises
  // that shape, else the 8x8x8 kernel where it has bf16 8x8x8 cooperative matrices.
  const bool route_ok = caps.storage_buffer_16bit_access &&
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u &&
      split_binding_limit(stream) >= 6u;
  const bool cm16 = route_ok && caps.cooperative_matrix_bf16 &&
      omarchy::cooperative_matrix_advertises(
          caps.cooperative_matrix_shapes, omarchy::qmm_prefill_coopmat16_bf16_shape());
  const bool fused_capable = cm16 || (route_ok && caps.cooperative_matrix_bf16_8);
  const int64_t fused_kid = static_cast<int64_t>(
      cm16 ? omarchy::ComputeKernel::InklingRelAttentionPrefillCoopmat16BF16
           : omarchy::ComputeKernel::InklingRelAttentionPrefillCoopmat8BF16);

  struct Case { int Hq, Hkv, L, S, R, window, key_start; bool strided_q; };
  const std::vector<Case> cases{
      {24, 8, 40, 40, 32, 0, 0, false},      // causal full attention, bias past R is 0
      {24, 8, 100, 130, 64, 48, 10, true},   // sliding window, cached prefix, first key 10
      {8, 8, 17, 17, 1024, 0, 0, false},     // no GQA, one partial row tile, R > S
      {6, 2, 77, 200, 16, 64, 0, true},      // window shorter than the cached prefix
      {8, 4, 33, 33, 128, 0, 0, false},      // rep 2: two idle subgroups per workgroup
      {16, 4, 48, 80, 256, 32, 5, true},     // rep 4: every subgroup computes
  };
  uint32_t seed = 11u;
  for (const auto& c : cases) {
    CAPTURE(c.L);
    CAPTURE(c.S);
    CAPTURE(c.window);
    const int D = 128;
    array q = c.strided_q
        ? transpose(make_bf16(pattern(size_t(c.L) * c.Hq * D, seed++, 0.3f), {1, c.L, c.Hq, D}, stream).x,
                    {0, 2, 1, 3}, stream)
        : make_bf16(pattern(size_t(c.Hq) * c.L * D, seed++, 0.3f), {1, c.Hq, c.L, D}, stream).x;
    array k = make_bf16(pattern(size_t(c.Hkv) * c.S * D, seed++, 0.3f), {1, c.Hkv, c.S, D}, stream).x;
    array v = make_bf16(pattern(size_t(c.Hkv) * c.S * D, seed++, 1.5f), {1, c.Hkv, c.S, D}, stream).x;
    array rel = make_bf16(pattern(size_t(c.L) * c.Hq * c.R, seed++, 2.0f), {1, c.L, c.Hq, c.R}, stream).x;
    array sinks = make_bf16(pattern(size_t(c.L) * c.Hq, seed++, 2.0f), {1, c.L, c.Hq}, stream).x;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    setenv("MLX_OMARCHY_INKLING_REL_ATTN", "0", 1);
    array ref = fast::inkling_relative_attention(
        q, k, v, rel, sinks, scale, c.window, c.key_start, stream);
    ref.eval();
    setenv("MLX_OMARCHY_INKLING_REL_ATTN", "1", 1);
    array fused = fast::inkling_relative_attention(
        q, k, v, rel, sinks, scale, c.window, c.key_start, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t kid = omarchy::trace::counters().last_dispatched_kernel.load();
    unsetenv("MLX_OMARCHY_INKLING_REL_ATTN");

    REQUIRE(fused.shape() == Shape{1, c.L, c.Hq, D});
    REQUIRE(ref.shape() == Shape{1, c.L, c.Hq, D});
    CHECK_EQ(kid == fused_kid, fused_capable);
    auto vr = flat(ref, stream);
    auto vf = flat(fused, stream);
    REQUIRE(vr.size() == vf.size());
    double num = 0.0, den = 0.0, md = 0.0;
    for (size_t i = 0; i < vr.size(); ++i) {
      const double d = static_cast<double>(vf[i]) - vr[i];
      num += d * d;
      den += static_cast<double>(vr[i]) * vr[i];
      md = std::max(md, std::fabs(d));
    }
    const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    CAPTURE(rel_l2);
    CAPTURE(md);
    if (fused_capable) {
      CHECK(rel_l2 <= 5e-3);
      CHECK(md <= 2e-2);
    } else {
      CHECK(md == 0.0);
    }
  }
}

TEST_CASE("omarchy Inkling decode glue batched loads match unfused reference across chunk/tail/smem boundaries") {
  if (!gpu::is_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::device(0);
  const auto& caps = dev.capabilities();
  const bool fused_ready =
      dev.compute().binding_limit() >= 7u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 16384u;
  const char* sg32_env = std::getenv("MLX_OMARCHY_INKLING_SG32");
  const bool sg32_on =
      !(sg32_env != nullptr && std::strcmp(sg32_env, "0") == 0);
  const char* depth_env = std::getenv("MLX_OMARCHY_INKLING_DEPTH_SPLIT");
  const bool depth_split =
      sg32_on &&
      !(depth_env != nullptr && std::strcmp(depth_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 4u &&
      caps.max_compute_shared_memory_size >= 64u;
  const char* convres_env =
      std::getenv("MLX_OMARCHY_INKLING_CONVRES_SPLIT");
  const bool convres_split =
      sg32_on &&
      !(convres_env != nullptr && std::strcmp(convres_env, "0") == 0) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 8u &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      caps.max_compute_shared_memory_size >= 64u;

  uint32_t seed = 20261203u;
  auto next_val = [&](float amp = 1.2f) -> float {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
  };
  auto make_arr = [&](const Shape& shape, Dtype dt, float amp = 1.2f) -> array {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (float& v : buf) v = next_val(amp);
    array a(buf.data(), shape, float32);
    if (dt != float32) {
      a = astype(a, dt, stream);
    }
    a.eval();
    return a;
  };
  auto max_diff = [&](const array& a, const array& b) -> double {
    auto va = flat(a, stream);
    auto vb = flat(b, stream);
    REQUIRE(va.size() == vb.size());
    double m = 0.0;
    for (size_t i = 0; i < va.size(); ++i) {
      m = std::max(m, std::abs(double(va[i]) - double(vb[i])));
    }
    return m;
  };

  // 1. inkling_rms_norm_cast: tail-only (600), exact CHUNK=8 (2048),
  //    CHUNK+tail Inkling shape (2304), and !use_smem > 3072 (3328).
  for (int D : {600, 2048, 2304, 3328}) {
    array x = make_arr({1, 2, D}, float32);
    array w = make_arr({D}, bfloat16, 1.4f);
    for (bool use_w : {false, true}) {
      std::optional<array> wo = use_w ? std::optional<array>(w) : std::nullopt;
      setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
      array ref = fast::inkling_rms_norm_cast(x, wo, 1e-6f, stream);
      ref.eval();
      unsetenv("MLX_OMARCHY_INKLING_FUSE");

      const uint64_t d0 = dispatches();
      array fused = fast::inkling_rms_norm_cast(x, wo, 1e-6f, stream);
      fused.eval();
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc = dispatches() - d0;

      INFO("rms_norm_cast D=" << D << " use_w=" << use_w);
      CHECK(max_diff(fused, ref) < 2e-2);
      if (fused_ready) CHECK(dc == 1u);
    }
  }

  // 3. depth_attention & depth_attention_norm:
  //    K covers chunk<4 (1, 3), exact chunk==4 / M_CHUNK=4 (4), and M_CHUNK+tail (7, 8).
  //    D covers tail-only (600), exact D_CHUNK=4 (1024), chunk+tail (1900, 2304), !use_smem (3328).
  struct DaCase { int K, D, Q; };
  for (const auto& c : std::vector<DaCase>{
           {1, 600, 1}, {3, 1024, 2}, {4, 1900, 1}, {7, 2304, 2}, {8, 3328, 1}}) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    array blocks = make_arr({c.K, 1, c.D}, float32, 0.8f);
    array partial = make_arr({1, c.D}, float32, 0.8f);
    array queries = make_arr({c.Q, c.D}, float32, 0.4f);
    array nw = make_arr({c.D}, bfloat16, 1.2f);

    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref_da = fast::depth_attention(blocks, partial, queries, scale, stream);
    array ref_dan = fast::depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6f, stream);
    ref_da.eval();
    ref_dan.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array f_da = fast::depth_attention(blocks, partial, queries, scale, stream);
    f_da.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc_da = dispatches() - d0;

    const uint64_t d1 = dispatches();
    array f_dan = fast::depth_attention_norm(blocks, partial, queries, nw, scale, 1e-6f, stream);
    f_dan.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc_dan = dispatches() - d1;

    INFO("depth_attention K=" << c.K << " D=" << c.D << " Q=" << c.Q);
    CHECK(max_diff(f_da, ref_da) < 1e-4);
    CHECK(max_diff(f_dan, ref_dan) < 2e-2);
    if (fused_ready) {
      const char* vec4_env = std::getenv("MLX_OMARCHY_INKLING_DEPTH_VEC4");
      const bool vec4_on =
          !(vec4_env != nullptr && std::strcmp(vec4_env, "0") == 0);
      const bool split_forced =
          depth_env != nullptr && std::strcmp(depth_env, "1") == 0;
      const bool vec4_active = depth_split && vec4_on && !split_forced &&
          c.D <= 3072 && (c.D & 3) == 0 &&
          caps.max_compute_shared_memory_size >= 1152u;
      const bool vec4_norm_active =
          vec4_active && dev.compute().binding_limit() >= 5u;
      const bool split_da =
          !vec4_active && depth_split && c.D > 256 &&
          static_cast<size_t>(partial.shape(0)) * static_cast<size_t>(c.Q) <=
              32u;
      const bool split_dan =
          !vec4_norm_active && depth_split && c.D > 256 &&
          static_cast<size_t>(partial.shape(0)) * static_cast<size_t>(c.Q) <=
              32u;
      CHECK(dc_da == (split_da ? 2u : 1u));
      CHECK(dc_dan == (split_dan ? 3u : 1u));
    }
  }

  // 4. inkling_moe_combine: K covers tail-only (1, 3), exact CHUNK=4 (4),
  //    CHUNK+tail (6, 11), and Inkling-2-Mini top_k (8).
  for (int K : {1, 3, 4, 6, 8, 11}) {
    const int D = 520;
    array ex = make_arr({1, 2, K, D}, bfloat16);
    array wt = make_arr({1, 2, K}, float32, 0.8f);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    array ref = fast::inkling_moe_combine(ex, wt, stream);
    ref.eval();
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    array fused = fast::inkling_moe_combine(ex, wt, stream);
    fused.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    INFO("moe_combine K=" << K);
    CHECK(max_diff(fused, ref) < 3e-2);
    if (fused_ready) CHECK(dc == 1u);
  }

  // 5. inkling_post_mlp_conv_res: K covers tail-only (2), exact K_CHUNK=4 (4),
  //    and K_CHUNK+tail (6); C covers tail-only (600), Inkling (2304), !use_smem (3328).
  struct ConvCase { int C, K; };
  for (const auto& c : std::vector<ConvCase>{{600, 2}, {2304, 4}, {3328, 6}}) {
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(c.K + 1));
    array st = make_arr({1, c.K - 1, c.C}, bfloat16);
    array x = make_arr({1, 1, c.C}, bfloat16);
    array w = make_arr({c.C, c.K, 1}, bfloat16, 0.5f);
    array res = make_arr({1, 1, c.C}, float32);
    setenv("MLX_OMARCHY_INKLING_FUSE", "0", 1);
    auto ref = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_scale, 1e-6f, stream);
    eval(ref);
    unsetenv("MLX_OMARCHY_INKLING_FUSE");

    const uint64_t d0 = dispatches();
    auto fused = fast::inkling_post_mlp_conv_res(st, x, w, res, inv_scale, 1e-6f, stream);
    eval(fused);
    omarchy::get_command_encoder(stream).synchronize();
    const uint64_t dc = dispatches() - d0;

    INFO("post_mlp_conv_res C=" << c.C << " K=" << c.K);
    CHECK(max_diff(fused[0], ref[0]) < 2e-2);
    CHECK(max_diff(fused[1], ref[1]) == 0.0);
    CHECK(max_diff(fused[2], ref[2]) < 2e-2);
    if (fused_ready) CHECK(dc == ((convres_split && !convres_apply_fused(1)) ? 2u : 1u));
  }
}

TEST_CASE("InklingMoeRouterFusedBatch4 matches split Scores+TopK bitwise for N=2..4") {
  if (!compute_available()) {
    return;
  }
  const Stream stream = default_stream(Device::gpu);
  auto& dev = omarchy::device(0);
  const auto& caps = dev.capabilities();
  auto env_on = [](const char* k) {
    const char* v = std::getenv(k);
    return !(v != nullptr && std::strcmp(v, "0") == 0);
  };
  const bool sg32_ok =
      env_on("MLX_OMARCHY_INKLING_SG32") &&
      env_on("MLX_OMARCHY_INKLING_ROUTER_SPLIT") &&
      env_on("MLX_OMARCHY_INKLING_ROUTER_VEC4") &&
      (caps.subgroup_size == 32u || caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      dev.compute().binding_limit() >= 7u &&
      caps.max_compute_work_group_invocations >= 128u &&
      caps.max_compute_work_group_size[0] >= 128u &&
      caps.max_compute_shared_memory_size >= 2560u;
  uint32_t seed = 20261210u;
  auto next_val = [&](float amp) -> float {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>((seed >> 8) & 0xFFFFu) / 32767.5f - 1.0f) * amp;
  };
  auto make_arr = [&](const Shape& shape, Dtype dt, float amp) -> array {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    std::vector<float> buf(n);
    for (float& v : buf) v = next_val(amp);
    array a(buf.data(), shape, float32);
    if (dt != float32) a = astype(a, dt, stream);
    a.eval();
    return a;
  };
  struct Case { int E, D, K; };
  for (const auto& c : std::vector<Case>{{128, 512, 8}, {256, 512, 8}, {42, 600, 6}}) {
    array w = make_arr({c.E, c.D}, float32, 0.25f);
    array b = make_arr({c.E}, float32, 0.2f);
    eval({w, b});
    for (int N : {2, 3, 4}) {
      array x = make_arr({1, N, c.D}, bfloat16, 0.5f);
      x.eval();
      unsetenv("MLX_OMARCHY_INKLING_ROUTER_FUSED");
      setenv("MLX_OMARCHY_MOE_ROUTER_BATCH", "1", 1);
      setenv("MLX_OMARCHY_INKLING_ROUTER_FUSED_BATCH", "1", 1);
      const uint64_t d0 = dispatches();
      auto fused = fast::inkling_moe_router(x, w, b, c.K, 8.0f, 1e-20f, stream);
      eval(fused);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc_fused = dispatches() - d0;

      unsetenv("MLX_OMARCHY_INKLING_ROUTER_FUSED_BATCH");
      const uint64_t d1 = dispatches();
      auto split = fast::inkling_moe_router(x, w, b, c.K, 8.0f, 1e-20f, stream);
      eval(split);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc_split = dispatches() - d1;
      unsetenv("MLX_OMARCHY_MOE_ROUTER_BATCH");

      INFO("E=" << c.E << " D=" << c.D << " K=" << c.K << " N=" << N);
      CHECK(array_equal(fused[0], split[0], stream).item<bool>());
      CHECK(array_equal(fused[1], split[1], stream).item<bool>());
      if (sg32_ok) {
        CHECK(dc_fused == 1u);
        CHECK(dc_split == 2u);
      }
    }
  }
}

// Two-segment K/V (mx.fast.scaled_dot_product_attention_two_segment): a
// read-only shared prefix plus a private tail, each running its own
// pass-1 into disjoint scratch blocks, then one pass-2 merge
// (ddalcu/mlx-serve#1692 port). The pin below forces the plain R4 pass 1
// on the single-segment arm so the SEG build's identical per-block math
// meets it bit for bit; three dispatches (p1 x2 + p2) prove the prefix
// concat never materializes.
TEST_CASE("two-segment decode SDPA: bit-equal to concat, three dispatches") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const bool seg_ready = split_device_ready();
  setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", "1", 1);
  setenv("MLX_OMARCHY_SDPA_SPLIT_P1KV", "0", 1);
  setenv("MLX_OMARCHY_SDPA_SPLIT_PV", "0", 1);
  setenv("MLX_OMARCHY_SDPA_SPLIT_BK64", "0", 1);
  setenv("MLX_OMARCHY_SDPA_SPLIT_MERGE", "0", 1);
  constexpr int heads = 32, kv_heads = 8, width = 128;
  const double scale = 1.0 / std::sqrt(128.0);
  for (int p_len : {1, 127, 128, 300, 2048}) {
    for (int t_len : {1, 17, 129, 500}) {
      auto qv = make_bf16(
          pattern(static_cast<size_t>(heads) * width, 7u, 1.0f),
          Shape{1, heads, 1, width}, stream);
      auto pkv = make_bf16(
          pattern(static_cast<size_t>(kv_heads) * p_len * width, 11u, 1.0f),
          Shape{1, kv_heads, p_len, width}, stream);
      auto pvv = make_bf16(
          pattern(static_cast<size_t>(kv_heads) * p_len * width, 13u, 1.0f),
          Shape{1, kv_heads, p_len, width}, stream);
      auto tkv = make_bf16(
          pattern(static_cast<size_t>(kv_heads) * t_len * width, 17u, 1.0f),
          Shape{1, kv_heads, t_len, width}, stream);
      auto tvv = make_bf16(
          pattern(static_cast<size_t>(kv_heads) * t_len * width, 19u, 1.0f),
          Shape{1, kv_heads, t_len, width}, stream);
      const uint64_t d0 = dispatches();
      auto seg = fast::scaled_dot_product_attention_two_segment(
          qv.x, pkv.x, pvv.x, tkv.x, tvv.x, static_cast<float>(scale), stream);
      eval(seg);
      omarchy::get_command_encoder(stream).synchronize();
      const uint64_t dc_seg = dispatches() - d0;
      auto flat_k = concatenate({pkv.x, tkv.x}, 2, stream);
      auto flat_v = concatenate({pvv.x, tvv.x}, 2, stream);
      auto one = fast::scaled_dot_product_attention(
          qv.x, flat_k, flat_v, static_cast<float>(scale), -1, "", std::nullopt,
          std::nullopt, false, stream);
      eval(one);
      omarchy::get_command_encoder(stream).synchronize();
      INFO("p_len=" << p_len << " t_len=" << t_len);
      // The SEG scratch partition is [ceil(p/128) prefix blocks ; ceil(t/128)
      // tail blocks]. It coincides with the flat 128-row partition exactly
      // when p_len is a multiple of 128 — those legs must be bit-equal to
      // the concat path. On unaligned legs the block boundaries differ, so
      // per-block max groupings differ and the merge can drift by a last-ulp
      // bf16 rounding; those legs take the suite's float64 gate instead.
      if (p_len % 128 == 0) {
        CHECK(array_equal(seg, one, stream).item<bool>());
      } else {
        std::vector<float> kflat(pkv.values.size() + tkv.values.size());
        std::copy(pkv.values.begin(), pkv.values.end(), kflat.begin());
        std::vector<float> vflat(pvv.values.size() + tvv.values.size());
        for (size_t kvh = 0; kvh < kv_heads; ++kvh) {
          std::copy(
              tkv.values.begin() + kvh * t_len * width,
              tkv.values.begin() + (kvh + 1) * t_len * width,
              kflat.begin() + kvh * (p_len + t_len) * width + p_len * width);
          std::copy(
              tvv.values.begin() + kvh * t_len * width,
              tvv.values.begin() + (kvh + 1) * t_len * width,
              vflat.begin() + kvh * (p_len + t_len) * width + p_len * width);
          std::copy(
              pkv.values.begin() + kvh * p_len * width,
              pkv.values.begin() + (kvh + 1) * p_len * width,
              kflat.begin() + kvh * (p_len + t_len) * width);
          std::copy(
              pvv.values.begin() + kvh * p_len * width,
              pvv.values.begin() + (kvh + 1) * p_len * width,
              vflat.begin() + kvh * (p_len + t_len) * width);
        }
        std::vector<double> ref = reference(
            qv.values, kflat, vflat, heads, kv_heads, p_len + t_len,
            p_len + t_len, 0, width, scale);
        Errors e_seg = error_against(flat(seg, stream), ref);
        Errors e_one = error_against(flat(one, stream), ref);
        double rounding = 0.0;
        for (double r : ref) {
          rounding = std::max(rounding, std::fabs(r) * std::ldexp(1.0, -8));
        }
        CHECK(e_seg.max <= e_one.max + 2.0 * rounding + 1e-6);
        CHECK(e_seg.max <= 3.0 * rounding + 1e-5);
        CHECK(e_seg.mean <= e_one.mean + 0.25 * rounding + 1e-7);
      }
      // Without 32-lane subgroups the SEG route declines to the concat
      // fallback inside eval_gpu — the count assertion is the split-route
      // proof, so it only runs where the route can.
      if (seg_ready) {
        CHECK(dc_seg == 3u);
      }
    }
  }
  // A missed gate (group != 4 here) must still answer correctly through
  // the concat fallback, not refuse.
  {
    auto qv = make_bf16(
        pattern(static_cast<size_t>(16) * width, 23u, 1.0f),
        Shape{1, 16, 1, width}, stream);
    auto pkv = make_bf16(
        pattern(static_cast<size_t>(8) * 200 * width, 29u, 1.0f),
        Shape{1, 8, 200, width}, stream);
    auto pvv = make_bf16(
        pattern(static_cast<size_t>(8) * 200 * width, 31u, 1.0f),
        Shape{1, 8, 200, width}, stream);
    auto tkv = make_bf16(
        pattern(static_cast<size_t>(8) * 40 * width, 37u, 1.0f),
        Shape{1, 8, 40, width}, stream);
    auto tvv = make_bf16(
        pattern(static_cast<size_t>(8) * 40 * width, 41u, 1.0f),
        Shape{1, 8, 40, width}, stream);
    auto seg = fast::scaled_dot_product_attention_two_segment(
        qv.x, pkv.x, pvv.x, tkv.x, tvv.x, static_cast<float>(scale), stream);
    auto one = fast::scaled_dot_product_attention(
        qv.x, concatenate({pkv.x, tkv.x}, 2, stream),
        concatenate({pvv.x, tvv.x}, 2, stream), static_cast<float>(scale), -1,
        "", std::nullopt, std::nullopt, false, stream);
    eval({seg, one});
    omarchy::get_command_encoder(stream).synchronize();
    CHECK(array_equal(seg, one, stream).item<bool>());
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_P1KV");
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_PV");
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_BK64");
  unsetenv("MLX_OMARCHY_SDPA_SPLIT_MERGE");
}

TEST_CASE("multi-agent shared prefix: float64 parity and three-dispatch route") {
  if (!compute_available()) {
    REQUIRE(std::getenv("WB386_REQUIRE_GPU") == nullptr);
    REQUIRE(std::getenv("WB386_REQUIRE_COOPMAT") == nullptr);
    return;
  }
  auto stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().capabilities();
  const auto& hw = encoder.device().hardware_capabilities();
  const bool mma_ready = caps.cooperative_matrix_f32_8 &&
      hw.cooperative_matrix_f32_8 && caps.subgroup_size == 32u &&
      hw.subgroup_size == 32u && split_device_ready() &&
      caps.max_compute_shared_memory_size >= 29u * 1024u &&
      split_binding_limit(stream) >= 4u;
  // A hardware invocation can require actual execution instead of passing
  // the portable fallback checks on a device without this matrix shape.
  if (std::getenv("WB386_REQUIRE_COOPMAT")) {
    REQUIRE(mma_ready);
    REQUIRE(caps.storage_buffer_16bit_access);
    REQUIRE(caps.shader_int16);
  }
  const char* flag = "MLX_OMARCHY_SDPA_SHARED_PREFIX";
  const char* old = std::getenv(flag);
  struct Restore {
    const char* name;
    bool was_set;
    std::string value;
    ~Restore() {
      if (was_set) {
        setenv(name, value.c_str(), 1);
      } else {
        unsetenv(name);
      }
      omarchy::env_note_eval();
    }
  } restore{flag, old != nullptr, old ? old : ""};
  auto pin = [&](bool enabled) {
    setenv(flag, enabled ? "1" : "0", 1);
    omarchy::env_note_eval();
  };

  const struct {
    int agents, repeats, width, prefix, tail;
    bool marker;
  } cases[] = {
      {8, 4, 64, 7, 0, false},
      {8, 4, 64, 65, 1, true},
      {16, 3, 128, 137, 129, false},
      {16, 4, 128, 64, 19, false},
  };
  for (auto [agents, repeats, width, prefix, tail, marker] : cases) {
    constexpr int kv_heads = 2;
    const int heads = kv_heads * repeats;
    const float scale = 1.0f / std::sqrt(static_cast<float>(width));
    for (Dtype dtype : {float32, bfloat16, float16}) {
      if (dtype != float32 && !caps.storage_buffer_16bit_access) {
        continue;
      }
      if ((dtype == bfloat16 && !caps.shader_int16) ||
          (dtype == float16 && !caps.shader_float16)) {
        continue;
      }
      // Include f32 as a forced fallback on every device and dtype-specific
      // fast paths on the capable device. Views have a nonzero token offset
      // and padded head/batch strides, as in real preallocated caches.
      auto cache_view = [&](int batch, int h, int len, uint32_t seed) {
        const int capacity = len + 3;
        auto values = pattern(static_cast<size_t>(batch) * h * capacity * width, seed, 1.25f);
        if (marker) {
          std::fill(values.begin(), values.end(), 0.0f);
          if (seed == 997u) {
            for (int g = 0; g < h; ++g) {
              values[(static_cast<size_t>(g) * capacity + len) * width] = 1.0f;
            }
          }
        }
        array base(values.data(), Shape{batch, h, capacity, width}, float32);
        return slice(
            astype(base, dtype, stream),
            Shape{0, 0, 1, 0},
            Shape{batch, h, 1 + len, width},
            stream);
      };
      auto q = cache_view(agents, heads, 1, 113u);
      auto pk = cache_view(1, kv_heads, prefix, 127u);
      auto pv = cache_view(1, kv_heads, prefix, 997u);
      auto tk = cache_view(agents, kv_heads, tail, 757u);
      auto tv = cache_view(agents, kv_heads, tail, 443u);
      eval({q, pk, pv, tk, tv});
      encoder.synchronize();
      auto qhost = flat(contiguous(q, false, stream), stream);
      auto pkhost = flat(contiguous(pk, false, stream), stream);
      auto pvhost = flat(contiguous(pv, false, stream), stream);
      auto tkhost = tail ? flat(contiguous(tk, false, stream), stream) : std::vector<float>{};
      auto tvhost = tail ? flat(contiguous(tv, false, stream), stream) : std::vector<float>{};

      std::vector<double> want;
      for (int a = 0; a < agents; ++a) {
        const size_t q0 = static_cast<size_t>(a) * heads * width;
        std::vector<float> qa(qhost.begin() + q0, qhost.begin() + q0 + heads * width);
        std::vector<float> ka, va;
        for (int g = 0; g < kv_heads; ++g) {
          const size_t p0 = static_cast<size_t>(g) * prefix * width;
          const size_t t0 = (static_cast<size_t>(a) * kv_heads + g) * tail * width;
          ka.insert(ka.end(), pkhost.begin() + p0, pkhost.begin() + p0 + prefix * width);
          va.insert(va.end(), pvhost.begin() + p0, pvhost.begin() + p0 + prefix * width);
          if (tail != 0) {
            ka.insert(ka.end(), tkhost.begin() + t0, tkhost.begin() + t0 + tail * width);
            va.insert(va.end(), tvhost.begin() + t0, tvhost.begin() + t0 + tail * width);
          }
        }
        auto one = reference(qa, ka, va, heads, kv_heads, prefix + tail,
                             prefix + tail, 0, width, scale);
        want.insert(want.end(), one.begin(), one.end());
      }
      for (bool enabled : {false, true}) {
        CAPTURE(agents);
        CAPTURE(width);
        CAPTURE(repeats);
        CAPTURE(prefix);
        CAPTURE(tail);
        CAPTURE(dtype);
        CAPTURE(enabled);
        pin(enabled);
        const auto before = dispatches();
        auto out = fast::scaled_dot_product_attention_two_segment(
            q, pk, pv, tk, tv, scale, stream);
        eval(out);
        encoder.synchronize();
        if (enabled && mma_ready && caps.shader_int16 && dtype != float32) {
          CHECK_EQ(dispatches() - before, tail ? 3u : 2u);
          using K = omarchy::ComputeKernel;
          auto merge = width == 64 ? K::SdpaDecodeSharedMergeHd64
              : dtype == float16 ? K::SdpaDecodeSplitP2F16Hd128
                                 : K::SdpaDecodeSplitP2BF16Hd128;
          CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
                   static_cast<int>(merge));
        }
        auto got = flat(out, stream);
        REQUIRE_EQ(got.size(), want.size());
        const double limit = marker ? 4e-4 : dtype == bfloat16 ? 9e-3 : 2e-3;
        for (size_t i = 0; i < got.size(); ++i) {
          REQUIRE(std::fabs(got[i] - want[i]) <= limit);
        }
      }
    }
  }
}

TEST_CASE("WB386 shared-prefix throughput against independent agents") {
  if (std::getenv("WB386_BENCH") == nullptr) {
    return;
  }
  REQUIRE(compute_available());
  auto stream = gpu_stream();
  auto& encoder = omarchy::get_command_encoder(stream);
  constexpr int heads = 32, kv_heads = 8, width = 128, tail = 64;
  constexpr int warmup = 4, samples = 20;
  const float scale = 1.0f / std::sqrt(static_cast<float>(width));
  using Clock = std::chrono::steady_clock;
  for (int agents : {8, 16}) {
    for (int prefix : {256, 3072, 8192}) {
      CAPTURE(agents);
      CAPTURE(prefix);
      auto make = [&](int batch, int h, int len, uint32_t seed) {
        const Shape shape{batch, h, len, width};
        const auto values = pattern(static_cast<size_t>(batch) * h * len * width, seed, 1.0f);
        return astype(array(values.data(), shape, float32), bfloat16, stream);
      };
      auto q = make(agents, heads, 1, 11u);
      auto pk = make(1, kv_heads, prefix, 13u);
      auto pv = make(1, kv_heads, prefix, 17u);
      auto tk = make(agents, kv_heads, tail, 19u);
      auto tv = make(agents, kv_heads, tail, 23u);
      eval({q, pk, pv, tk, tv});
      auto row = [&](const array& x, int a) {
        auto end = x.shape();
        end[0] = a + 1;
        return slice(x, Shape{a, 0, 0, 0}, end, stream);
      };
      std::vector<array> qs, ks, vs;
      for (int a = 0; a < agents; ++a) {
        qs.push_back(row(q, a));
        ks.push_back(row(tk, a));
        vs.push_back(row(tv, a));
      }
      eval(qs);
      eval(ks);
      eval(vs);
      encoder.synchronize();

      auto launch = [&](bool shared) {
        const auto before = dispatches();
        std::vector<array> out;
        if (shared) {
          out.push_back(fast::scaled_dot_product_attention_two_segment(
              q, pk, pv, tk, tv, scale, stream));
        } else {
          for (int a = 0; a < agents; ++a) {
            out.push_back(fast::scaled_dot_product_attention_two_segment(
                qs[a], pk, pv, ks[a], vs[a], scale, stream));
          }
        }
        eval(out);
        encoder.synchronize();
        const auto expected = shared ? 3u : 3u * agents;
        REQUIRE_EQ(dispatches() - before, expected);
        // Check the shared arm didn't take the batched concat fallback
        // (which could also dispatch three pipelines).
        REQUIRE_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
                   static_cast<int>(omarchy::ComputeKernel::SdpaDecodeSplitP2BF16Hd128));
        return out;
      };
      auto base = flat(concatenate(launch(false), 0, stream), stream);
      auto tiled = flat(launch(true).at(0), stream);
      REQUIRE_EQ(base.size(), tiled.size());
      for (size_t i = 0; i < tiled.size(); ++i) {
        REQUIRE(std::fabs(base[i] - tiled[i]) <= 2e-3f);
      }
      for (int i = 0; i < warmup; ++i) {
        launch(false);
        launch(true);
      }
      std::vector<double> base_times, tile_times;
      for (int i = 0; i < samples; ++i) {
        for (bool shared : {i % 2 != 0, i % 2 == 0}) {
          auto start = Clock::now();
          auto result = launch(shared);
          double seconds = std::chrono::duration<double>(Clock::now() - start).count();
          (shared ? tile_times : base_times).push_back(seconds);
        }
      }
      auto median = [](std::vector<double>& times) {
        std::sort(times.begin(), times.end());
        return (times[samples / 2 - 1] + times[samples / 2]) * 0.5;
      };
      const double baseline = median(base_times);
      const double tiled_time = median(tile_times);
      printf("WB386 agents=%d prefix=%d tail=%d samples=%d baseline_us=%.2f "
             "shared_us=%.2f baseline_rows_s=%.1f shared_rows_s=%.1f speedup=%.3f\n",
             agents, prefix, tail, samples, baseline * 1e6, tiled_time * 1e6,
             agents / baseline, agents / tiled_time, baseline / tiled_time);
    }
  }
}

TEST_CASE("split-K f16 decode SDPA: parity against float64 across R={1,2,4,8} and hd={128,256}") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& caps = omarchy::device(0).capabilities();
  const bool f16_split_ready = split_device_ready() && caps.shader_int16 &&
      caps.storage_buffer_16bit_access;

  auto make_f16 = [&](const std::vector<float>& host, Shape shape) -> Stored {
    array f(host.data(), shape, float32);
    array h = astype(f, float16, stream);
    h.eval();
    array back = astype(h, float32, stream);
    back.eval();
    omarchy::get_command_encoder(stream).synchronize();
    const float* ptr = back.data<float>();
    return {h, std::vector<float>(ptr, ptr + back.size())};
  };

  struct F16Case {
    int heads;
    int kv_heads;
    int keys;
    int width;
  };
  const F16Case cases[] = {
      {16, 16, 300, 128},  // R=1 (Qwen1.5-MoE MHA)
      {8, 4, 260, 128},    // R=2
      {16, 4, 515, 128},   // R=4 (Llama-3 / Qwen3 GQA)
      {16, 2, 200, 128},   // R=8
      {4, 4, 200, 256},    // R=1 hd=256
      {4, 2, 260, 256},    // R=2 hd=256
      {8, 2, 300, 256},    // R=4 hd=256
      {16, 2, 180, 256},   // R=8 hd=256
  };
  for (const auto& c : cases) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(c.width));
    Stored q = make_f16(
        pattern(static_cast<size_t>(c.heads) * c.width, 11u + c.heads, 0.5f),
        Shape{1, c.heads, 1, c.width});
    Stored k = make_f16(
        pattern(static_cast<size_t>(c.kv_heads) * c.keys * c.width, 23u + c.keys, 0.5f),
        Shape{1, c.kv_heads, c.keys, c.width});
    Stored v = make_f16(
        pattern(static_cast<size_t>(c.kv_heads) * c.keys * c.width, 37u + c.width, 0.5f),
        Shape{1, c.kv_heads, c.keys, c.width});
    std::vector<double> ref = reference(
        q.values, k.values, v.values, c.heads, c.kv_heads, c.keys, c.keys, 0, c.width, scale);
    auto run_traced = [&](const char* flag) {
      setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", flag, 1);
      uint64_t before = dispatches();
      array r = fast::scaled_dot_product_attention(
          q.x, k.x, v.x, static_cast<float>(scale), -1, "", {}, std::nullopt, false, stream);
      r.eval();
      omarchy::get_command_encoder(stream).synchronize();
      uint64_t launched = dispatches() - before;
      int64_t kern = omarchy::trace::counters().last_dispatched_kernel.load();
      return std::make_pair(Run{flat(r, stream), launched}, kern);
    };
    auto [split, k_split] = run_traced("1");
    auto [off, k_off] = run_traced("0");
    Errors e_split = error_against(split.out, ref);
    Errors e_off = error_against(off.out, ref);
    const int64_t expect_p2 = static_cast<int64_t>(
        c.width == 256 ? omarchy::ComputeKernel::SdpaDecodeSplitP2F16Hd256
                       : omarchy::ComputeKernel::SdpaDecodeSplitP2F16Hd128);
    INFO("f16 split heads=" << c.heads << " kv=" << c.kv_heads
         << " keys=" << c.keys << " width=" << c.width
         << " launched=" << split.launched << " max=" << e_split.max);
    if (f16_split_ready) {
      CHECK(split.launched == 2u);
      CHECK(k_split == expect_p2);
      CHECK(k_off != expect_p2);
    }
    CHECK(e_split.max <= 2e-3);
    CHECK(e_split.max <= e_off.max + 1e-3);
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
}
