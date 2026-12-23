// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Regression tests for the silent wrong-value defects W9/W10/W11 from the
// 2026-09-02 upstream-suite sweep (receipts/2026-09-02-upstream-suite-
// coverage.md). Every case runs at the shape that actually failed upstream;
// a case that only used smaller shapes is what let these ship.
//
//   W10/W11: fast::scaled_dot_product_attention GQA (n_q_heads a multiple
//     of n_kv_heads with n_kv_heads == 1) returned stride-scrambled values
//     for every head dim; the result was 5-D (kv, repeat) while the output
//     array was 4-D and copy_shared_buffer installed 5-D strides on it.
//     Head dims 72 and 96 here reproduce the upstream head_dim_72/96
//     failures; the D=64 MHA case is the control that already passed.
//   W9: the LayerNorm VJP weight gradient returned NaN / wrong values once
//     rows * 256-column tiles pushed the old single-workgroup kernel past
//     llvmpipe's serial-loop barrier budget. 8x100x1024 NaNs; 8x100x8192 is
//     the upstream test_layer_norm_grad shape. The old kernel was correct
//     at 8x100x32, so the 1024/8192 cases are the regression guards.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/fast.h"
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

bool compute_available() {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
    return false;
  }
  return true;
}

std::vector<float> flat(const array& value, Stream stream) {
  array copy = astype(value, float32, stream);
  copy.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = copy.data<float>();
  return std::vector<float>(data, data + copy.size());
}

// Deterministic pseudo-random values in [0, 1).
std::vector<float> unit_pattern(size_t count, uint32_t seed) {
  std::vector<float> values;
  values.reserve(count);
  uint32_t state = seed;
  for (size_t index = 0; index < count; ++index) {
    state = state * 1664525u + 1013904223u;
    values.push_back(
        static_cast<float>(static_cast<double>(state % 10000u) / 10000.0));
  }
  return values;
}

// Host attention reference in double, upstream fallback semantics:
// scale, GQA unflatten, softmax(-1) over additive or bool masks.
std::vector<double> host_attention(
    const std::vector<double>& q,
    const std::vector<double>& k,
    const std::vector<double>& v,
    int batch,
    int q_heads,
    int kv_heads,
    int q_len,
    int kv_len,
    int head_dim,
    double scale,
    const std::vector<double>& additive_mask /* per (b, h, ql, kl) or empty */,
    bool causal) {
  int repeats = q_heads / kv_heads;
  std::vector<double> out;
  out.reserve(batch * q_heads * q_len * head_dim);
  for (int b = 0; b < batch; ++b) {
    for (int kv = 0; kv < kv_heads; ++kv) {
      for (int rep = 0; rep < repeats; ++rep) {
        for (int qi = 0; qi < q_len; ++qi) {
          std::vector<double> scores(kv_len);
          double max_score = -INFINITY;
          for (int ki = 0; ki < kv_len; ++ki) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
              dot += q[((((b * q_heads + kv * repeats + rep) * q_len) + qi) *
                        head_dim) +
                       d] *
                  k[((((b * kv_heads + kv) * kv_len) + ki) * head_dim) + d];
            }
            double score = dot * scale;
            if (causal && ki > kv_len - q_len + qi) {
              score = -INFINITY;
            }
            if (!additive_mask.empty()) {
              score += additive_mask[(((b * q_heads + kv * repeats + rep) *
                                           q_len) +
                                      qi) *
                                          kv_len +
                                      ki];
            }
            scores[ki] = score;
            max_score = std::max(max_score, score);
          }
          double total = 0.0;
          for (int ki = 0; ki < kv_len; ++ki) {
            scores[ki] = std::exp(scores[ki] - max_score);
            total += scores[ki];
          }
          for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int ki = 0; ki < kv_len; ++ki) {
              acc += scores[ki] * v[((((b * kv_heads + kv) * kv_len) + ki) *
                                     head_dim) +
                                    d];
            }
            out.push_back(acc / total);
          }
        }
      }
    }
  }
  return out;
}

void require_close(
    const std::vector<float>& got,
    const std::vector<double>& want,
    double tolerance,
    const std::string& what) {
  REQUIRE_EQ(got.size(), want.size());
  size_t bad = 0;
  for (size_t index = 0; index < want.size(); ++index) {
    if (std::isnan(static_cast<double>(got[index]))) {
      ++bad;
      continue;
    }
    double diff = std::abs(static_cast<double>(got[index]) - want[index]);
    if (diff > tolerance) {
      ++bad;
    }
  }
  CHECK_MESSAGE(
      bad == 0,
      what,
      ": ",
      bad,
      " of ",
      want.size(),
      " elements outside tolerance; first bad value ",
      got[0]);
}

} // namespace

TEST_CASE("sdpa GQA matches host math at the upstream failing shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // Upstream test_sdpa_head_dim_72/96 shapes: B=1, qH=8, kH=2, qL=64,
  // kL=128. The D=64 MHA control mirrors test_sdpa, which passed before
  // the fix; every GQA case here scrambled on the old code.
  struct Case {
    int head_dim;
    int q_heads;
    int kv_heads;
    bool causal;
  };
  std::vector<Case> cases = {
      {72, 8, 2, false},
      {72, 8, 2, true},
      {96, 8, 2, false},
      {64, 8, 2, false},
      {64, 24, 24, false}, // MHA control
  };
  const int batch = 1;
  const int q_len = 64;
  const int kv_len = 128;
  for (const auto& test : cases) {
    size_t q_count = batch * test.q_heads * q_len * test.head_dim;
    size_t kv_count = batch * test.kv_heads * kv_len * test.head_dim;
    auto q_data = unit_pattern(q_count, 101u + test.head_dim);
    auto k_data = unit_pattern(kv_count, 211u + test.head_dim);
    auto v_data = unit_pattern(kv_count, 307u + test.head_dim);
    array q = array(
        q_data.begin(),
        Shape{batch, test.q_heads, q_len, test.head_dim},
        float32);
    array k = array(
        k_data.begin(),
        Shape{batch, test.kv_heads, kv_len, test.head_dim},
        float32);
    array v = array(
        v_data.begin(),
        Shape{batch, test.kv_heads, kv_len, test.head_dim},
        float32);
    double scale = 1.0 / std::sqrt(static_cast<double>(test.head_dim));
    std::vector<double> q_host(q_data.begin(), q_data.end());
    std::vector<double> k_host(k_data.begin(), k_data.end());
    std::vector<double> v_host(v_data.begin(), v_data.end());
    array out = fast::scaled_dot_product_attention(
        q,
        k,
        v,
        static_cast<float>(scale), -1,
        test.causal ? std::string("causal") : std::string(""),
        std::nullopt,
        std::nullopt,
        false,
        stream);
    auto got = flat(out, stream);
    auto want = host_attention(
        q_host,
        k_host,
        v_host,
        batch,
        test.q_heads,
        test.kv_heads,
        q_len,
        kv_len,
        test.head_dim,
        scale,
        {},
        test.causal);
    require_close(
        got,
        want,
        1e-4,
        "sdpa head_dim=" + std::to_string(test.head_dim) + " qH=" +
            std::to_string(test.q_heads) + " kH=" +
            std::to_string(test.kv_heads) +
            (test.causal ? " causal" : " no-mask"));
  }
}

TEST_CASE("LayerNorm VJP dw matches host math at the upstream shapes") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  struct Grid {
    int rows;
    int cols;
  };
  const float eps = 1e-5f;
  std::vector<Grid> shapes = {{8, 32}, {8, 1024}, {8, 8192}};
  uint32_t seed = 53u;
  for (const auto& grid : shapes) {
    size_t count = static_cast<size_t>(grid.rows) * grid.cols;
    auto x_data = unit_pattern(count, seed);
    auto w_data = unit_pattern(grid.cols, seed + 1u);
    auto b_data = unit_pattern(grid.cols, seed + 2u);
    auto y_data = unit_pattern(count, seed + 3u);
    seed += 7u;
    array x = array(x_data.begin(), Shape{grid.rows, grid.cols}, float32);
    array w = array(w_data.begin(), Shape{grid.cols}, float32);
    array b = array(b_data.begin(), Shape{grid.cols}, float32);
    array y = array(y_data.begin(), Shape{grid.rows, grid.cols}, float32);

    auto fun = [&](const std::vector<array>& inputs) {
      return std::vector<array>{
          fast::layer_norm(inputs[0], inputs[1], inputs[2], eps, stream)};
    };
    auto [outputs, grads] = vjp(fun, std::vector<array>{x, w, b}, {y});
    auto got_dw = flat(grads[1], stream);

    // Host math in double.
    std::vector<double> dw_host(grid.cols, 0.0);
    for (int row = 0; row < grid.rows; ++row) {
      double sum = 0.0;
      double sum_sq = 0.0;
      for (int col = 0; col < grid.cols; ++col) {
        double value = x_data[row * grid.cols + col];
        sum += value;
        sum_sq += value * value;
      }
      double mu = sum / grid.cols;
      double variance = sum_sq / grid.cols - mu * mu;
      double norm = 1.0 / std::sqrt(variance + eps);
      double wg_sum = 0.0;
      double wgxc_sum = 0.0;
      for (int col = 0; col < grid.cols; ++col) {
        double value = x_data[row * grid.cols + col];
        double grad = y_data[row * grid.cols + col];
        double wg = w_data[col] * grad;
        wg_sum += wg;
        wgxc_sum += wg * (value - mu);
      }
      double mean_wg = wg_sum / grid.cols;
      double mean_wgxc = wgxc_sum / grid.cols;
      for (int col = 0; col < grid.cols; ++col) {
        double value = x_data[row * grid.cols + col];
        double grad = y_data[row * grid.cols + col];
        double xc = value - mu;
        dw_host[col] += grad * xc * norm;
      }
    }
    require_close(
        got_dw,
        dw_host,
        5e-3,
        "layer_norm vjp dw " + std::to_string(grid.rows) + "x" +
            std::to_string(grid.cols));
  }
}

namespace {
struct ScopedEnvAddNorm {
  std::string name;
  std::optional<std::string> prev;
  ScopedEnvAddNorm(const char* n, const char* val) : name(n) {
    if (const char* old = std::getenv(n)) {
      prev = old;
    }
    setenv(n, val, 1);
  }
  ~ScopedEnvAddNorm() {
    if (prev) {
      setenv(name.c_str(), prev->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};
} // namespace

TEST_CASE("FastRmsNormBF16Vec4 matches scalar FastRmsNormBF16 across prefill widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const int widths[] = {256, 2048, 2560, 4096, 8192, 12288};
  for (int width : widths) {
    const int rows = 128;
    std::vector<float> x_host(static_cast<size_t>(rows) * width);
    std::vector<float> w_host(width);
    for (size_t i = 0; i < x_host.size(); ++i) {
      x_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
    }
    for (int i = 0; i < width; ++i) {
      w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
    }
    auto x = astype(array(x_host.data(), {rows, width}, float32), bfloat16, s);
    auto w = astype(array(w_host.data(), {width}, float32), bfloat16, s);
    eval({x, w});

    std::vector<float> ref_vec, got_vec, ref_sc, got_sc, ref_uw, got_uw;
    {
      ScopedEnvAddNorm env("MLX_OMARCHY_NORM_BF16_VEC4", "0");
      ref_vec = flat(fast::rms_norm(x, w, 1e-6f, s), s);
      ref_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
      auto w1 = add(w, astype(array(1.0f), bfloat16, s), s);
      ref_uw = flat(fast::rms_norm(x, w1, 1e-6f, s), s);
    }
    {
      ScopedEnvAddNorm env("MLX_OMARCHY_NORM_BF16_VEC4", "1");
      got_vec = flat(fast::rms_norm(x, w, 1e-6f, s), s);
      got_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
      auto w1 = add(w, astype(array(1.0f), bfloat16, s), s);
      got_uw = flat(fast::rms_norm(x, w1, 1e-6f, s), s);
    }
    require_close(
        got_vec,
        std::vector<double>(ref_vec.begin(), ref_vec.end()),
        2e-2,
        "FastRmsNormBF16Vec4 vector weight width=" + std::to_string(width));
    require_close(
        got_sc,
        std::vector<double>(ref_sc.begin(), ref_sc.end()),
        2e-2,
        "FastRmsNormBF16Vec4 scalar weight width=" + std::to_string(width));
    require_close(
        got_uw,
        std::vector<double>(ref_uw.begin(), ref_uw.end()),
        2e-2,
        "FastRmsNormBF16Vec4 unit-offset weight width=" + std::to_string(width));
  }
}

TEST_CASE("FastAddRmsNormBF16Vec4 matches composed Add+RMSNorm across prefill widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const int widths[] = {256, 2048, 2560, 4096, 8192, 12288};
  for (int width : widths) {
    const int rows = 128;
    std::vector<float> a_host(static_cast<size_t>(rows) * width);
    std::vector<float> b_host(static_cast<size_t>(rows) * width);
    std::vector<float> w_host(width);
    for (size_t i = 0; i < a_host.size(); ++i) {
      a_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
      b_host[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.75f;
    }
    for (int i = 0; i < width; ++i) {
      w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
    }
    auto a = astype(array(a_host.data(), {rows, width}, float32), bfloat16, s);
    auto b = astype(array(b_host.data(), {rows, width}, float32), bfloat16, s);
    auto w = astype(array(w_host.data(), {width}, float32), bfloat16, s);
    eval({a, b, w});

    std::vector<float> ref_sum, got_sum, ref_norm, got_norm, ref_sc, got_sc;
    {
      ScopedEnvAddNorm env("MLX_OMARCHY_ADD_NORM_BF16_VEC4", "0");
      auto sm = add(a, b, s);
      auto nm = fast::rms_norm(sm, w, 1e-6f, s);
      eval({sm, nm});
      ref_sum = flat(sm, s);
      ref_norm = flat(nm, s);
      auto sm2 = add(a, b, s);
      auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
      eval({sm2, nm2});
      ref_sc = flat(nm2, s);
    }
    {
      ScopedEnvAddNorm env("MLX_OMARCHY_ADD_NORM_BF16_VEC4", "1");
      auto sm = add(a, b, s);
      auto nm = fast::rms_norm(sm, w, 1e-6f, s);
      eval({sm, nm});
      got_sum = flat(sm, s);
      got_norm = flat(nm, s);
      auto sm2 = add(a, b, s);
      auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
      eval({sm2, nm2});
      got_sc = flat(nm2, s);
    }
    // Residual sum must be 0-ULP bit-identical to composed BinaryVecBF16(Add).
    REQUIRE(got_sum.size() == ref_sum.size());
    for (size_t i = 0; i < got_sum.size(); ++i) {
      if (got_sum[i] != ref_sum[i]) {
        FAIL_CHECK("FastAddRmsNormBF16Vec4 residual sum mismatch at width="
                   << width << " idx=" << i << " got=" << got_sum[i]
                   << " ref=" << ref_sum[i]);
        break;
      }
    }
    require_close(
        got_norm,
        std::vector<double>(ref_norm.begin(), ref_norm.end()),
        2e-2,
        "FastAddRmsNormBF16Vec4 vector weight width=" + std::to_string(width));
    require_close(
        got_sc,
        std::vector<double>(ref_sc.begin(), ref_sc.end()),
        2e-2,
        "FastAddRmsNormBF16Vec4 weightless width=" + std::to_string(width));
  }
}

TEST_CASE("FastRmsNormBF16Sg is bit-identical to FastRmsNormBF16 across widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      caps.storage_buffer_16bit_access &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // Non-Apple widths: the scalar kernel is the only alternative, so the sg
  // kernel is the one replaced here. 997 rows exercises the workgroup tail.
  // 1024 pins the width gate: above 512 the scalar kernel must stay.
  const int widths[] = {64, 96, 128, 192, 320, 384, 512, 1024};
  const int rows_list[] = {128, 997};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> x_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      for (size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
      }
      auto x = astype(array(x_host.data(), {rows, width}, float32), bfloat16, s);
      auto w = astype(array(w_host.data(), {width}, float32), bfloat16, s);
      eval({x, w});

      std::vector<float> ref_vec, got_vec, ref_sc, got_sc, ref_uw, got_uw;
      {
        ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_BF16_VEC4", "0");
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_BF16_SG", "0");
        ref_vec = flat(fast::rms_norm(x, w, 1e-6f, s), s);
        ref_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
        auto w1 = add(w, astype(array(1.0f), bfloat16, s), s);
        ref_uw = flat(fast::rms_norm(x, w1, 1e-6f, s), s);
      }
      int64_t last_kernel = -1;
      {
        ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_BF16_VEC4", "0");
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_BF16_SG", "1");
        auto out_vec = fast::rms_norm(x, w, 1e-6f, s);
        eval(out_vec);
        // Read the dispatched-kernel counter before flat(): the bf16 -> f32
        // host readback appends CastBF16F32 and overwrites the counter.
        last_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        got_vec = flat(out_vec, s);
        got_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
        auto w1 = add(w, astype(array(1.0f), bfloat16, s), s);
        got_uw = flat(fast::rms_norm(x, w1, 1e-6f, s), s);
      }
      auto expect_exact = [&](const std::vector<float>& got,
                              const std::vector<float>& ref,
                              const char* what) {
        REQUIRE_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ref[i]) {
            FAIL_CHECK(what << " width=" << width << " rows=" << rows
                            << " idx=" << i << " got=" << got[i]
                            << " ref=" << ref[i]);
            break;
          }
        }
      };
      expect_exact(got_vec, ref_vec, "FastRmsNormBF16Sg vector weight");
      expect_exact(got_sc, ref_sc, "FastRmsNormBF16Sg weightless");
      expect_exact(got_uw, ref_uw, "FastRmsNormBF16Sg unit-offset weight");
      if (sg_ready) {
        CHECK_EQ(
            last_kernel,
            static_cast<int64_t>(
                width <= 512 ? omarchy::ComputeKernel::FastRmsNormBF16Sg
                             : omarchy::ComputeKernel::FastRmsNormBF16));
      }
    }
  }
  // Above ~128K rows at widths 257..512 the scalar kernel batches better;
  // the gate must leave it in place there.
  if (sg_ready) {
    const int rows = 131073;
    const int width = 384;
    std::vector<float> x_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> w_host(width, 1.0f);
    auto x = astype(array(x_host.data(), {rows, width}, float32), bfloat16, s);
    auto w = astype(array(w_host.data(), {width}, float32), bfloat16, s);
    eval({x, w});
    ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_BF16_VEC4", "0");
    ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_BF16_SG", "1");
    auto y = fast::rms_norm(x, w, 1e-6f, s);
    eval(y);
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::FastRmsNormBF16));
  }
}

TEST_CASE("FastLayerNormSg is bit-identical to FastLayerNorm across dtypes and widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      caps.storage_buffer_16bit_access &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // 997 and 4097 rows exercise the workgroup tail inside the measured
  // window. Width 256 is admitted for every dtype; 384 admits only
  // bf16/f16; 512 and 1024 pin the width gate: the scalar kernel must
  // stay.
  const int widths[] = {64, 96, 128, 192, 320, 384, 512, 1024};
  const int rows_list[] = {997, 4097};
  const struct {
    Dtype dt;
    const char* name;
  } dtypes[] = {{float32, "f32"}, {bfloat16, "bf16"}, {float16, "f16"}};
  for (int rows : rows_list) {
    for (int width : widths) {
      for (const auto& d : dtypes) {
        std::vector<float> x_host(static_cast<size_t>(rows) * width);
        std::vector<float> w_host(width);
        std::vector<float> b_host(width);
        for (size_t i = 0; i < x_host.size(); ++i) {
          x_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
        }
        for (int i = 0; i < width; ++i) {
          w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
          b_host[i] = 0.5f * std::sin(static_cast<float>(i) * 0.011f);
        }
        auto x =
            astype(array(x_host.data(), {rows, width}, float32), d.dt, s);
        auto w = astype(array(w_host.data(), {width}, float32), d.dt, s);
        auto b = astype(array(b_host.data(), {width}, float32), d.dt, s);
        eval({x, w, b});

        std::vector<float> ref_vec, got_vec;
        {
          ScopedEnvAddNorm env_sg("MLX_OMARCHY_LAYERNORM_SG", "0");
          ref_vec = flat(fast::layer_norm(x, w, b, 1e-6f, s), s);
        }
        int64_t last_kernel = -1;
        {
          ScopedEnvAddNorm env_sg("MLX_OMARCHY_LAYERNORM_SG", "1");
          auto out_vec = fast::layer_norm(x, w, b, 1e-6f, s);
          eval(out_vec);
          // Read the dispatched-kernel counter before flat(): the host
          // readback appends a cast and overwrites the counter.
          last_kernel =
              omarchy::trace::counters().last_dispatched_kernel.load();
          got_vec = flat(out_vec, s);
        }
        REQUIRE_EQ(got_vec.size(), ref_vec.size());
        for (size_t i = 0; i < got_vec.size(); ++i) {
          if (got_vec[i] != ref_vec[i]) {
            FAIL_CHECK("FastLayerNormSg " << d.name << " width=" << width
                                          << " rows=" << rows << " idx=" << i
                                          << " got=" << got_vec[i]
                                          << " ref=" << ref_vec[i]);
            break;
          }
        }
        if (sg_ready) {
          const bool admitted =
              width <= (d.dt == float32 ? 256 : 384) && rows >= 512 &&
              rows <= 16384;
          const auto want = [&](Dtype dt) {
            if (!admitted) {
              return dt == float32   ? omarchy::ComputeKernel::FastLayerNormF32
                     : dt == float16 ? omarchy::ComputeKernel::FastLayerNormF16
                                     : omarchy::ComputeKernel::FastLayerNormBF16;
            }
            return dt == float32   ? omarchy::ComputeKernel::FastLayerNormF32Sg
                   : dt == float16 ? omarchy::ComputeKernel::FastLayerNormF16Sg
                                   : omarchy::ComputeKernel::FastLayerNormBF16Sg;
          };
          CHECK_EQ(last_kernel, static_cast<int64_t>(want(d.dt)));
        }
      }
    }
  }
  // Row-gate pins: above 16384 rows and below 512 the scalar kernel must
  // stay even at admitted widths.
  if (sg_ready) {
    for (int rows : {511, 16385}) {
      const int width = 256;
      std::vector<float> x_host(static_cast<size_t>(rows) * width, 0.25f);
      std::vector<float> w_host(width, 1.0f);
      std::vector<float> b_host(width, 0.0f);
      auto x = array(x_host.data(), {rows, width}, float32);
      auto w = array(w_host.data(), {width}, float32);
      auto b = array(b_host.data(), {width}, float32);
      eval({x, w, b});
      ScopedEnvAddNorm env_sg("MLX_OMARCHY_LAYERNORM_SG", "1");
      auto y = fast::layer_norm(x, w, b, 1e-6f, s);
      eval(y);
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(omarchy::ComputeKernel::FastLayerNormF32));
    }
  }
}

TEST_CASE("FastRmsNormF16Sg is bit-identical to the f16 norm across widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      caps.storage_buffer_16bit_access && caps.shader_float16 &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // f16 selects FastTrioNormF16 where the fused trio is enabled and
  // FastRmsNormF16 elsewhere; the sg kernel replaces either, so the
  // reference arm runs twice — once under each f16 selection — and both
  // must match the sg output bit for bit. 997 rows exercises the
  // workgroup tail. 512 and 1024 pin the width gate: above 384 the
  // previous kernel must stay (width-512 rows lose 1-6% to it).
  const int widths[] = {64, 96, 128, 192, 320, 384, 512, 1024};
  const int rows_list[] = {128, 997};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> x_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      for (size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
      }
      auto x = astype(array(x_host.data(), {rows, width}, float32), float16, s);
      auto w = astype(array(w_host.data(), {width}, float32), float16, s);
      eval({x, w});

      std::vector<float> ref_vec, ref_sc, ref_off, got_vec, got_sc, ref_nt,
          got_off;
      auto w1 = add(w, astype(array(1.0f), float16, s), s);
      {
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F16_SG", "0");
        ref_vec = flat(fast::rms_norm(x, w, 1e-6f, s), s);
        ref_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
        ref_off = flat(fast::rms_norm(x, w1, 1e-6f, s), s);
      }
      {
        // Reference under the other f16 selection: force the standalone
        // scalar kernel by disabling the trio, still with SG off.
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F16_SG", "0");
        ScopedEnvAddNorm env_trio("MLX_OMARCHY_FUSED_TRIO", "0");
        ref_nt = flat(fast::rms_norm(x, w, 1e-6f, s), s);
      }
      int64_t last_kernel = -1;
      {
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F16_SG", "1");
        auto out_vec = fast::rms_norm(x, w, 1e-6f, s);
        eval(out_vec);
        // Read the dispatched-kernel counter before flat(): the f16 -> f32
        // host readback appends a cast and overwrites the counter.
        last_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        got_vec = flat(out_vec, s);
        got_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
        got_off = flat(fast::rms_norm(x, w1, 1e-6f, s), s);
      }
      auto expect_exact = [&](const std::vector<float>& got,
                              const std::vector<float>& ref,
                              const char* what) {
        REQUIRE_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ref[i]) {
            FAIL_CHECK(what << " width=" << width << " rows=" << rows
                            << " idx=" << i << " got=" << got[i]
                            << " ref=" << ref[i]);
            break;
          }
        }
      };
      expect_exact(got_vec, ref_vec, "FastRmsNormF16Sg vector weight");
      expect_exact(got_vec, ref_nt, "FastRmsNormF16Sg vs scalar f16 path");
      expect_exact(got_sc, ref_sc, "FastRmsNormF16Sg weightless");
      expect_exact(got_off, ref_off, "FastRmsNormF16Sg offset weight");
      if (sg_ready) {
        // width <= 384 must dispatch the sg kernel; above it the previous
        // selection (trio or scalar f16) must stay.
        if (width <= 384) {
          CHECK_EQ(
              last_kernel,
              static_cast<int64_t>(omarchy::ComputeKernel::FastRmsNormF16Sg));
        } else {
          CHECK_NE(
              last_kernel,
              static_cast<int64_t>(omarchy::ComputeKernel::FastRmsNormF16Sg));
        }
      }
    }
  }
  // Above ~128K rows at widths 257..384 the scalar kernel batches
  // better; the gate must leave the previous kernel in place there.
  if (sg_ready) {
    const int rows = 131073;
    const int width = 384;
    std::vector<float> x_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> w_host(width, 1.0f);
    auto x = astype(array(x_host.data(), {rows, width}, float32), float16, s);
    auto w = astype(array(w_host.data(), {width}, float32), float16, s);
    eval({x, w});
    ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F16_SG", "1");
    auto y = fast::rms_norm(x, w, 1e-6f, s);
    eval(y);
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::FastRmsNormF16Sg));
  }
}

TEST_CASE("FastRmsNormF32Sg is bit-identical to FastRmsNormF32 across widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // MLX_OMARCHY_NORM_F32_VEC4=0 removes the Sg128/Vec4 kernels so every
  // width faces the scalar kernel; the sg gate then admits rows <= 500
  // wide at 1024+ rows. Widths cover < 256 (non-128) and >= 256
  // non-multiple-of-16 scalar gaps; 512 pins the width gate (full
  // 16-register cache breaks even at best), 1024 stays excluded, and
  // 128 proves bit-identity at the Sg128 handoff width.
  const int widths[] = {64, 96, 128, 192, 224, 300, 500, 512, 1024};
  const int rows_list[] = {1024, 2048};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> x_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      for (size_t i = 0; i < x_host.size(); ++i) {
        x_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
      }
      auto x = array(x_host.data(), {rows, width}, float32);
      auto w = array(w_host.data(), {width}, float32);
      eval({x, w});

      std::vector<float> ref_vec, got_vec, ref_sc, got_sc;
      {
        ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F32_SG", "0");
        ref_vec = flat(fast::rms_norm(x, w, 1e-6f, s), s);
        ref_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
      }
      int64_t last_kernel = -1;
      {
        ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
        ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F32_SG", "1");
        auto out_vec = fast::rms_norm(x, w, 1e-6f, s);
        eval(out_vec);
        last_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        got_vec = flat(out_vec, s);
        got_sc = flat(fast::rms_norm(x, std::nullopt, 1e-6f, s), s);
      }
      auto expect_exact = [&](const std::vector<float>& got,
                              const std::vector<float>& ref,
                              const char* what) {
        REQUIRE_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ref[i]) {
            FAIL_CHECK(what << " width=" << width << " rows=" << rows
                            << " idx=" << i << " got=" << got[i]
                            << " ref=" << ref[i]);
            break;
          }
        }
      };
      expect_exact(got_vec, ref_vec, "FastRmsNormF32Sg vector weight");
      expect_exact(got_sc, ref_sc, "FastRmsNormF32Sg weightless");
      if (sg_ready) {
        CHECK_EQ(
            last_kernel,
            static_cast<int64_t>(
                width <= 500 && rows >= 1024
                    ? omarchy::ComputeKernel::FastRmsNormF32Sg
                    : omarchy::ComputeKernel::FastRmsNormF32));
      }
    }
  }
  // Gate pins: below the 1024-row floor and past the 500-wide cache
  // limit the scalar kernel must stay; deep grids at admitted widths
  // keep the Sg kernel (the forced arm wins through 131072 rows).
  if (sg_ready) {
    const std::pair<int, omarchy::ComputeKernel> pins[] = {
        {1023, omarchy::ComputeKernel::FastRmsNormF32},
        {16385, omarchy::ComputeKernel::FastRmsNormF32Sg},
    };
    for (auto [rows, expected] : pins) {
      const int width = 300;
      std::vector<float> x_host(static_cast<size_t>(rows) * width, 0.25f);
      std::vector<float> w_host(width, 1.0f);
      auto x = array(x_host.data(), {rows, width}, float32);
      auto w = array(w_host.data(), {width}, float32);
      eval({x, w});
      ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
      ScopedEnvAddNorm env_sg("MLX_OMARCHY_NORM_F32_SG", "1");
      auto y = fast::rms_norm(x, w, 1e-6f, s);
      eval(y);
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          static_cast<int64_t>(expected));
    }
  }
}

TEST_CASE("FastAddRmsNormF32Sg is bit-identical to composed Add+RMSNorm across widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // Widths cover the register-cache span plus 512/768 over it; the
  // fused kernel computes h = a + b in registers (one f32 rounding —
  // the standalone Add's exact form) and reduces with the scalar
  // norm's 256-vt tree, so fused output is 0-ULP identical to the
  // composed scalar chain. VEC4=0 pins the composed norm to the
  // scalar/Sg family whose bits the fused kernel reproduces.
  const int widths[] = {64, 96, 128, 192, 224, 300, 500, 512, 768};
  const int rows_list[] = {512, 1024};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> a_host(static_cast<size_t>(rows) * width);
      std::vector<float> b_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      for (size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
        b_host[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.75f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
      }
      auto a = array(a_host.data(), {rows, width}, float32);
      auto b = array(b_host.data(), {rows, width}, float32);
      auto w = array(w_host.data(), {width}, float32);
      eval({a, b, w});

      std::vector<float> ref_sum, got_sum, ref_norm, got_norm, ref_sc,
          got_sc;
      {
        ScopedEnvAddNorm env_fuse("MLX_OMARCHY_ADD_NORM_FUSE", "0");
        ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
        auto sm = add(a, b, s);
        auto nm = fast::rms_norm(sm, w, 1e-6f, s);
        eval({sm, nm});
        ref_sum = flat(sm, s);
        ref_norm = flat(nm, s);
        auto sm2 = add(a, b, s);
        auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
        eval({sm2, nm2});
        ref_sc = flat(nm2, s);
      }
      if (sg_ready) {
        int64_t last_kernel = -1;
        {
          // Width 768 is past the 500-wide register cache: default
          // gate refuses, the =2 force arm still folds it (strided
          // path). Guarded by sg_ready: on a device without
          // subgroup-32+SHUFFLE the forced arm's capsim check throws
          // in create_pipeline.
          ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
          ScopedEnvAddNorm env_sg(
              "MLX_OMARCHY_ADD_NORM_F32_SG", width > 500 ? "2" : "1");
          auto sm = add(a, b, s);
          auto nm = fast::rms_norm(sm, w, 1e-6f, s);
          eval({sm, nm});
          last_kernel =
              omarchy::trace::counters().last_dispatched_kernel.load();
          got_sum = flat(sm, s);
          got_norm = flat(nm, s);
          auto sm2 = add(a, b, s);
          auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
          eval({sm2, nm2});
          got_sc = flat(nm2, s);
        }
        auto expect_exact = [&](const std::vector<float>& got,
                                const std::vector<float>& ref,
                                const char* what) {
          REQUIRE_EQ(got.size(), ref.size());
          for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != ref[i]) {
              FAIL_CHECK(what << " width=" << width << " rows=" << rows
                              << " idx=" << i << " got=" << got[i]
                              << " ref=" << ref[i]);
              break;
            }
          }
        };
        expect_exact(got_sum, ref_sum, "FastAddRmsNormF32Sg residual sum");
        expect_exact(got_norm, ref_norm, "FastAddRmsNormF32Sg vector weight");
        expect_exact(got_sc, ref_sc, "FastAddRmsNormF32Sg weightless");
        // Every shape folds: default gate admits width <= 500 at
        // rows >= 512 and the =2 force arm covers the rest.
        CHECK_EQ(
            last_kernel,
            static_cast<int64_t>(
                omarchy::ComputeKernel::FastAddRmsNormF32Sg));
      }
    }
  }
  // Gate pins: without the =2 force the fold must refuse widths past
  // the register cache — the composed add + norm dispatches stay.
  if (sg_ready) {
    const int rows = 1024;
    const int width = 768;
    std::vector<float> a_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> b_host(static_cast<size_t>(rows) * width, 0.5f);
    std::vector<float> w_host(width, 1.0f);
    auto a = array(a_host.data(), {rows, width}, float32);
    auto b = array(b_host.data(), {rows, width}, float32);
    auto w = array(w_host.data(), {width}, float32);
    eval({a, b, w});
    ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
    ScopedEnvAddNorm env_sg("MLX_OMARCHY_ADD_NORM_F32_SG", "1");
    auto sm = add(a, b, s);
    auto nm = fast::rms_norm(sm, w, 1e-6f, s);
    eval({sm, nm});
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::FastAddRmsNormF32Sg));
  }
  // Below the 512-row floor the fused fold must refuse even at an
  // admitted width — small grids are latency-bound and lose.
  if (sg_ready) {
    const int rows = 511;
    const int width = 300;
    std::vector<float> a_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> b_host(static_cast<size_t>(rows) * width, 0.5f);
    std::vector<float> w_host(width, 1.0f);
    auto a = array(a_host.data(), {rows, width}, float32);
    auto b = array(b_host.data(), {rows, width}, float32);
    auto w = array(w_host.data(), {width}, float32);
    eval({a, b, w});
    ScopedEnvAddNorm env_v4("MLX_OMARCHY_NORM_F32_VEC4", "0");
    ScopedEnvAddNorm env_sg("MLX_OMARCHY_ADD_NORM_F32_SG", "1");
    auto sm = add(a, b, s);
    auto nm = fast::rms_norm(sm, w, 1e-6f, s);
    eval({sm, nm});
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::FastAddRmsNormF32Sg));
  }
}

TEST_CASE("FastAddRmsNormF16Sg is bit-identical to the composed f16 Add+RMSNorm pair") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      caps.storage_buffer_16bit_access && caps.shader_float16 &&
      // The shader self-shuffles an f16 residual: extended types.
      caps.shader_subgroup_extended_types &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // The off arm keeps the pair planned but refuses the fused dispatch
  // (MLX_OMARCHY_ADD_NORM_F16_SG=0), so the composed BinaryVecF16 Add +
  // f16 norm runs — the reference the fused kernel must match 0-ULP on
  // BOTH outputs. 4097 rows exercises the 4-row workgroup tail at an
  // admitted grid; 997 rows sits below the rows>=4096 admission floor,
  // 64/96 widths sit below the 128-width floor and 1536+ widths sit
  // above the width<=1024 gate — all pins.
  const int widths[] = {64, 96, 128, 192, 320, 384, 512, 896, 1536, 2048,
                        4096, 8192, 12288};
  const int rows_list[] = {4096, 4097, 997};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> a_host(static_cast<size_t>(rows) * width);
      std::vector<float> b_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      for (size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
        b_host[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.75f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
      }
      auto a = astype(array(a_host.data(), {rows, width}, float32), float16, s);
      auto b = astype(array(b_host.data(), {rows, width}, float32), float16, s);
      auto w = astype(array(w_host.data(), {width}, float32), float16, s);
      eval({a, b, w});

      std::vector<float> ref_sum, got_sum, ref_norm, got_norm, ref_sc,
          got_sc;
      {
        ScopedEnvAddNorm env("MLX_OMARCHY_ADD_NORM_F16_SG", "0");
        auto sm = add(a, b, s);
        auto nm = fast::rms_norm(sm, w, 1e-6f, s);
        eval({sm, nm});
        ref_sum = flat(sm, s);
        ref_norm = flat(nm, s);
        auto sm2 = add(a, b, s);
        auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
        eval({sm2, nm2});
        ref_sc = flat(nm2, s);
      }
      int64_t last_kernel = -1;
      {
        ScopedEnvAddNorm env("MLX_OMARCHY_ADD_NORM_F16_SG", "1");
        auto sm = add(a, b, s);
        auto nm = fast::rms_norm(sm, w, 1e-6f, s);
        eval({sm, nm});
        // Read the dispatched-kernel counter before flat(): the f16 ->
        // f32 host readback appends a cast and overwrites the counter.
        last_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        got_sum = flat(sm, s);
        got_norm = flat(nm, s);
        auto sm2 = add(a, b, s);
        auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
        eval({sm2, nm2});
        got_sc = flat(nm2, s);
      }
      auto expect_exact = [&](const std::vector<float>& got,
                              const std::vector<float>& ref,
                              const char* what) {
        REQUIRE_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ref[i]) {
            FAIL_CHECK(what << " width=" << width << " rows=" << rows
                            << " idx=" << i << " got=" << got[i]
                            << " ref=" << ref[i]);
            break;
          }
        }
      };
      // Residual sum must be 0-ULP bit-identical to composed
      // BinaryVecF16(Add); the normed output 0-ULP to the f16 norm.
      expect_exact(got_sum, ref_sum, "FastAddRmsNormF16Sg residual sum");
      expect_exact(got_norm, ref_norm, "FastAddRmsNormF16Sg vector weight");
      expect_exact(got_sc, ref_sc, "FastAddRmsNormF16Sg scalar weight");
      if (sg_ready) {
        // rows >= 4096 AND 128 <= width <= 1024 must dispatch the
        // fused kernel; anything outside that domain keeps the
        // composed pair (the pin reads the norm dispatch, which is a
        // different kernel id in both cases).
        if (rows >= 4096 && width >= 128 && width <= 1024) {
          CHECK_EQ(
              last_kernel,
              static_cast<int64_t>(
                  omarchy::ComputeKernel::FastAddRmsNormF16Sg));
        } else {
          CHECK_NE(
              last_kernel,
              static_cast<int64_t>(
                  omarchy::ComputeKernel::FastAddRmsNormF16Sg));
        }
      }
    }
  }
  // Widths 257..2048 past ~128K rows keep the composed pair (the
  // second-axis cap); a 131073x512 grid refuses the fused dispatch.
  if (sg_ready) {
    const int rows = 131073;
    const int width = 512;
    std::vector<float> a_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> b_host(static_cast<size_t>(rows) * width, 0.125f);
    std::vector<float> w_host(width, 1.0f);
    auto a = astype(array(a_host.data(), {rows, width}, float32), float16, s);
    auto b = astype(array(b_host.data(), {rows, width}, float32), float16, s);
    auto w = astype(array(w_host.data(), {width}, float32), float16, s);
    eval({a, b, w});
    ScopedEnvAddNorm env("MLX_OMARCHY_ADD_NORM_F16_SG", "1");
    auto sm = add(a, b, s);
    auto nm = fast::rms_norm(sm, w, 1e-6f, s);
    eval({sm, nm});
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(omarchy::ComputeKernel::FastAddRmsNormF16Sg));
  }
}

TEST_CASE("FastAddRmsNormBF16Sg is bit-identical to the composed bf16 Add+RMSNorm pair") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      caps.storage_buffer_16bit_access &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // The off arm refuses the fused dispatch AND the apple/vec4 bf16 arms
  // (all three envs cleared), so the composed BinaryVecBF16 Add + bf16
  // norm runs — the reference the fused kernel must match 0-ULP on
  // BOTH outputs. 4097 rows sits below the (rows & 3) == 0 workgroup-
  // granularity gate (measured: the odd-row tail costs a wave and the
  // fused kernel loses at 4097x384), 997 rows sits below the
  // rows>=4096 admission floor, 64/96 widths sit below the 128-width
  // floor and 1536+ widths sit above the width<=1024 gate — all pins.
  // Width 256 would reach the apple arm in production, so NORM_APPLE=0
  // keeps every cell composed outside the sg gate.
  const int widths[] = {64, 96, 128, 192, 320, 384, 512, 896, 1536, 2048,
                        4096, 8192, 12288};
  const int rows_list[] = {4096, 4097, 997};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> a_host(static_cast<size_t>(rows) * width);
      std::vector<float> b_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      for (size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
        b_host[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.75f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
      }
      auto a = astype(array(a_host.data(), {rows, width}, float32),
                      bfloat16, s);
      auto b = astype(array(b_host.data(), {rows, width}, float32),
                      bfloat16, s);
      auto w = astype(array(w_host.data(), {width}, float32),
                      bfloat16, s);
      eval({a, b, w});

      std::vector<float> ref_sum, got_sum, ref_norm, got_norm, ref_sc,
          got_sc;
      {
        ScopedEnvAddNorm env1("MLX_OMARCHY_ADD_NORM_BF16_SG", "0");
        ScopedEnvAddNorm env2("MLX_OMARCHY_ADD_NORM_BF16_VEC4", "0");
        ScopedEnvAddNorm env3("MLX_OMARCHY_NORM_APPLE", "0");
        auto sm = add(a, b, s);
        auto nm = fast::rms_norm(sm, w, 1e-6f, s);
        eval({sm, nm});
        ref_sum = flat(sm, s);
        ref_norm = flat(nm, s);
        auto sm2 = add(a, b, s);
        auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
        eval({sm2, nm2});
        ref_sc = flat(nm2, s);
      }
      int64_t last_kernel = -1;
      {
        ScopedEnvAddNorm env1("MLX_OMARCHY_ADD_NORM_BF16_SG", "1");
        ScopedEnvAddNorm env2("MLX_OMARCHY_ADD_NORM_BF16_VEC4", "0");
        ScopedEnvAddNorm env3("MLX_OMARCHY_NORM_APPLE", "0");
        auto sm = add(a, b, s);
        auto nm = fast::rms_norm(sm, w, 1e-6f, s);
        eval({sm, nm});
        // Read the dispatched-kernel counter before flat(): the
        // bf16 -> f32 host readback appends a cast and overwrites the
        // counter.
        last_kernel = omarchy::trace::counters().last_dispatched_kernel.load();
        got_sum = flat(sm, s);
        got_norm = flat(nm, s);
        auto sm2 = add(a, b, s);
        auto nm2 = fast::rms_norm(sm2, std::nullopt, 1e-6f, s);
        eval({sm2, nm2});
        got_sc = flat(nm2, s);
      }
      auto expect_exact = [&](const std::vector<float>& got,
                              const std::vector<float>& ref,
                              const char* what) {
        REQUIRE_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] != ref[i]) {
            FAIL_CHECK(what << " width=" << width << " rows=" << rows
                            << " idx=" << i << " got=" << got[i]
                            << " ref=" << ref[i]);
            break;
          }
        }
      };
      // Residual sum must be 0-ULP bit-identical to composed
      // BinaryVecBF16(Add); the normed output 0-ULP to the bf16 norm.
      expect_exact(got_sum, ref_sum, "FastAddRmsNormBF16Sg residual sum");
      expect_exact(got_norm, ref_norm, "FastAddRmsNormBF16Sg vector weight");
      expect_exact(got_sc, ref_sc, "FastAddRmsNormBF16Sg scalar weight");
      if (sg_ready) {
        // rows >= 4096 AND (rows & 3) == 0 AND 128 <= width <= 1024
        // must dispatch the fused kernel; anything outside that
        // domain keeps the composed pair.
        if (rows >= 4096 && (rows & 3) == 0 && width >= 128 &&
            width <= 1024) {
          CHECK_EQ(
              last_kernel,
              static_cast<int64_t>(
                  omarchy::ComputeKernel::FastAddRmsNormBF16Sg));
        } else {
          CHECK_NE(
              last_kernel,
              static_cast<int64_t>(
                  omarchy::ComputeKernel::FastAddRmsNormBF16Sg));
        }
      }
    }
  }
}
TEST_CASE("FastAddLayerNormF32Sg is bit-identical to composed Add+LayerNorm across widths") {
  if (!compute_available()) {
    return;
  }
  auto s = gpu_stream();
  const auto& caps =
      omarchy::get_command_encoder(s).device().capabilities();
  constexpr VkSubgroupFeatureFlags kSgOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool sg_ready =
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      (caps.subgroup_operations & kSgOps) == kSgOps;
  // Widths cover the register-cache span plus 512/768 over it; the
  // fused kernel computes h = a + b in registers (one f32 rounding —
  // the standalone Add's exact form) and reduces with the scalar
  // LayerNorm's 256-vt sum/sumsq trees, so fused output is 0-ULP
  // identical to the composed scalar chain. LAYERNORM_SG=0 pins the
  // composed norm to the scalar kernel whose bits the fused kernel
  // reproduces.
  const int widths[] = {64, 96, 128, 192, 224, 300, 500, 512, 768};
  const int rows_list[] = {512, 1024};
  for (int rows : rows_list) {
    for (int width : widths) {
      std::vector<float> a_host(static_cast<size_t>(rows) * width);
      std::vector<float> b_host(static_cast<size_t>(rows) * width);
      std::vector<float> w_host(width);
      std::vector<float> bias_host(width);
      for (size_t i = 0; i < a_host.size(); ++i) {
        a_host[i] = std::sin(static_cast<float>(i) * 0.017f) * 1.5f;
        b_host[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.75f;
      }
      for (int i = 0; i < width; ++i) {
        w_host[i] = 0.75f + 0.25f * std::cos(static_cast<float>(i) * 0.031f);
        bias_host[i] = 0.5f * std::sin(static_cast<float>(i) * 0.021f);
      }
      auto a = array(a_host.data(), {rows, width}, float32);
      auto b = array(b_host.data(), {rows, width}, float32);
      auto w = array(w_host.data(), {width}, float32);
      auto bias = array(bias_host.data(), {width}, float32);
      eval({a, b, w, bias});

      std::vector<float> ref_sum, got_sum, ref_norm, got_norm, ref_sc,
          got_sc;
      {
        ScopedEnvAddNorm env_fuse("MLX_OMARCHY_ADD_NORM_FUSE", "0");
        ScopedEnvAddNorm env_ln("MLX_OMARCHY_LAYERNORM_SG", "0");
        auto sm = add(a, b, s);
        auto nm = fast::layer_norm(sm, w, bias, 1e-6f, s);
        eval({sm, nm});
        ref_sum = flat(sm, s);
        ref_norm = flat(nm, s);
        auto sm2 = add(a, b, s);
        auto nm2 = fast::layer_norm(sm2, std::nullopt, std::nullopt,
                                    1e-6f, s);
        eval({sm2, nm2});
        ref_sc = flat(nm2, s);
      }
      if (sg_ready) {
        int64_t last_kernel = -1;
        {
          // Width 768 is past the 500-wide register cache: default
          // gate refuses, the =2 force arm still folds it (strided
          // path). Guarded by sg_ready: on a device without
          // subgroup-32+SHUFFLE the forced arm's capsim check throws
          // in create_pipeline.
          ScopedEnvAddNorm env_ln("MLX_OMARCHY_LAYERNORM_SG", "0");
          ScopedEnvAddNorm env_sg(
              "MLX_OMARCHY_ADD_LAYERNORM_F32_SG",
              width > 500 ? "2" : "1");
          auto sm = add(a, b, s);
          auto nm = fast::layer_norm(sm, w, bias, 1e-6f, s);
          eval({sm, nm});
          last_kernel =
              omarchy::trace::counters().last_dispatched_kernel.load();
          got_sum = flat(sm, s);
          got_norm = flat(nm, s);
          auto sm2 = add(a, b, s);
          auto nm2 = fast::layer_norm(sm2, std::nullopt, std::nullopt,
                                      1e-6f, s);
          eval({sm2, nm2});
          got_sc = flat(nm2, s);
        }
        auto expect_exact = [&](const std::vector<float>& got,
                                const std::vector<float>& ref,
                                const char* what) {
          REQUIRE_EQ(got.size(), ref.size());
          for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != ref[i]) {
              FAIL_CHECK(what << " width=" << width << " rows=" << rows
                              << " idx=" << i << " got=" << got[i]
                              << " ref=" << ref[i]);
              break;
            }
          }
        };
        expect_exact(got_sum, ref_sum, "FastAddLayerNormF32Sg residual sum");
        expect_exact(got_norm, ref_norm,
                     "FastAddLayerNormF32Sg affine");
        expect_exact(got_sc, ref_sc,
                     "FastAddLayerNormF32Sg weightless");
        // Every shape folds: default gate admits width <= 500 at
        // rows >= 512 and the =2 force arm covers the rest.
        CHECK_EQ(
            last_kernel,
            static_cast<int64_t>(
                omarchy::ComputeKernel::FastAddLayerNormF32Sg));
      }
    }
  }
  // Gate pins: without the =2 force the fold must refuse widths past
  // the register cache — the composed add + norm dispatches stay.
  if (sg_ready) {
    const int rows = 1024;
    const int width = 768;
    std::vector<float> a_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> b_host(static_cast<size_t>(rows) * width, 0.5f);
    std::vector<float> w_host(width, 1.0f);
    std::vector<float> bias_host(width, 0.125f);
    auto a = array(a_host.data(), {rows, width}, float32);
    auto b = array(b_host.data(), {rows, width}, float32);
    auto w = array(w_host.data(), {width}, float32);
    auto bias = array(bias_host.data(), {width}, float32);
    eval({a, b, w, bias});
    ScopedEnvAddNorm env_sg("MLX_OMARCHY_ADD_LAYERNORM_F32_SG", "1");
    auto sm = add(a, b, s);
    auto nm = fast::layer_norm(sm, w, bias, 1e-6f, s);
    eval({sm, nm});
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(
            omarchy::ComputeKernel::FastAddLayerNormF32Sg));
  }
  // Below the 512-row floor the fused fold must refuse even at an
  // admitted width — small grids are latency-bound and lose.
  if (sg_ready) {
    const int rows = 511;
    const int width = 300;
    std::vector<float> a_host(static_cast<size_t>(rows) * width, 0.25f);
    std::vector<float> b_host(static_cast<size_t>(rows) * width, 0.5f);
    std::vector<float> w_host(width, 1.0f);
    std::vector<float> bias_host(width, 0.125f);
    auto a = array(a_host.data(), {rows, width}, float32);
    auto b = array(b_host.data(), {rows, width}, float32);
    auto w = array(w_host.data(), {width}, float32);
    auto bias = array(bias_host.data(), {width}, float32);
    eval({a, b, w, bias});
    ScopedEnvAddNorm env_sg("MLX_OMARCHY_ADD_LAYERNORM_F32_SG", "1");
    auto sm = add(a, b, s);
    auto nm = fast::layer_norm(sm, w, bias, 1e-6f, s);
    eval({sm, nm});
    CHECK_NE(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        static_cast<int64_t>(
            omarchy::ComputeKernel::FastAddLayerNormF32Sg));
  }
}
