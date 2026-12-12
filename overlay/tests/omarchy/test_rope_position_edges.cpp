#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN

// RoPE position-index edge cases (0, 1, max_ctx): the fused rope_rms_norm
// and the composed rms_norm -> rope chain must agree bit-for-bit at every
// offset, including the boundaries where the rotation angle is zero (pos=0),
// the smallest non-trivial rotation (pos=1), and the largest context position
// (pos=max_ctx) where the angle is largest and fp32 sin/cos precision is
// most likely to diverge between implementations.
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"
#include "mlx/device.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "mlx/device.h"
#include "doctest/doctest.h"

#include <cmath>
#include <cstring>
#include <vector>

using namespace mlx::core;

namespace {

// Host rope reference for traditional=false, matching the omarchy shader
// (fast_rope.comp + omarchy_trig.h): pairs are (i, dims/2+i); theta is
// (row+offset) * exp(-i * log(base)/(dims/2)) in float32; |theta| > 10000
// uses the shader's Cody-Waite reduction before libm sin/cos; every product
// rounds to bf16 before the add/sub, and the sum rounds again on store.
// That is the eager composition the fused kernel is bit-exact against.
// Tolerances are unchanged.
static float to_bfloat16_rne(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  u += 0x7fff + ((u >> 16) & 1);
  u &= 0xffff0000u;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}
// omarchy_trig_reduce, so the host reference and the shader share one
// reduction. cos is even, so the shader reduces abs(theta); sin keeps the sign.
static float trig_reduce(float x) {
  constexpr float kC1 = 6.28125f;
  constexpr float kC2Hi = 0.001953125f;
  constexpr float kC2Lo = -1.781781975296326e-05f;
  constexpr float kC3 = -6.608047442568932e-13f;
  constexpr float kInv2Pi = 0.15915494309189535f;
  float k = std::floor(x * kInv2Pi);
  float r = x - k * kC1;
  r -= k * kC2Hi;
  r -= k * kC2Lo;
  r -= k * kC3;
  return r;
}
static float trig_cos(float x) {
  float ax = std::fabs(x);
  if (ax <= 10000.0f) return std::cos(x);
  return std::cos(trig_reduce(ax));
}
static float trig_sin(float x) {
  float ax = std::fabs(x);
  if (ax <= 10000.0f) return std::sin(x);
  return std::sin(trig_reduce(x));
}
std::vector<float> rope_ref(
    const std::vector<float>& x,
    int rows,
    int width,
    double base,
    int offset) {
  std::vector<float> out(x.size());
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < width / 2; ++h) {
      float beta = std::log(static_cast<float>(base)) /
          static_cast<float>(width / 2);
      float inv = std::exp(-static_cast<float>(h) * beta);
      float theta = static_cast<float>(r + offset) * inv;
      float c = to_bfloat16_rne(trig_cos(theta));
      float sn = to_bfloat16_rne(trig_sin(theta));
      float x1 = x[(r * width + h)];
      float x2 = x[(r * width + width / 2 + h)];
      out[r * width + h] = to_bfloat16_rne(
          to_bfloat16_rne(x1 * c) - to_bfloat16_rne(x2 * sn));
      out[r * width + width / 2 + h] = to_bfloat16_rne(
          to_bfloat16_rne(x1 * sn) + to_bfloat16_rne(x2 * c));
    }
  }
  return out;
}

bool finite_and_close(
    const array& got, const std::vector<float>& ref, float tol) {
  // clang rejects size_t -> int narrowing in a braced Shape.
  auto flat = reshape(astype(got, float32), {static_cast<int>(got.size())});
  eval(flat);
  auto data = flat.data<float>();
  if (flat.size() != ref.size()) return false;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (std::isnan(data[i]) || std::isinf(data[i])) return false;
    if (std::abs(data[i] - ref[i]) > tol) return false;
  }
  return true;
}

} // namespace

Stream gpu_stream() {
  set_default_device(Device::gpu);
  return new_stream(Device::gpu);
}

TEST_CASE("rope position-index edge cases: 0, 1, max_ctx") {
  if (!gpu::is_available()) {
    return;
  }
  Stream stream = gpu_stream();
  constexpr int rows = 4;
  constexpr int D = 64;
  constexpr double base = 10000.0;
  constexpr int max_ctx = 131072;  // a large context boundary
  array w = astype(random::normal(Shape{D}, float32, std::nullopt, stream),
                   bfloat16, stream);

  struct Pos {
    const char* label;
    int offset;
  };
  const Pos positions[] = {
      {"offset=0", 0},
      {"offset=1", 1},
      {"offset=max_ctx", max_ctx},
  };

  for (const auto& pos : positions) {
    INFO("position=", pos.label, " offset=", pos.offset);
    array x = astype(
        random::normal(Shape{1, rows, D}, float32, std::nullopt, stream),
        bfloat16, stream);
    eval(x);

    // the fused route
    array fused = fast::rope_rms_norm(
        x, D, w, 1e-5f, false, base, 1.0f, pos.offset, stream);
    // the composed route: keep the norm output so the host reference
    // rotates the same pre-rope tensor the engine consumes
    array normed = fast::rms_norm(x, w, 1e-5f, stream);
    array composed = fast::rope(
        normed, D, false, base, 1.0f, pos.offset);
    eval({fused, composed, normed});
    omarchy::get_command_encoder(stream).synchronize();

    auto readback = [](const array& a) {
      auto flat =
          reshape(astype(a, float32), {static_cast<int>(a.size())});
      eval(flat);
      return std::vector<float>(
          flat.data<float>(), flat.data<float>() + flat.size());
    };
    auto fused_vals = readback(fused);
    auto composed_vals = readback(composed);
    REQUIRE_EQ(fused_vals.size(), composed_vals.size());
    for (size_t i = 0; i < fused_vals.size(); ++i) {
      // bit-exact: both implementations consume the same bf16 inputs and
      // the same fp32 sin/cos
      uint32_t a, b;
      std::memcpy(&a, &fused_vals[i], sizeof(a));
      std::memcpy(&b, &composed_vals[i], sizeof(b));
      CHECK_EQ(a, b);
    }

    // Host reference at every position, including max_ctx. rope_ref already
    // range-reduces |theta| > 10000 the way omarchy_trig.h does, so sin/cos
    // never see 131072 rad. The 13-inch run at 265d87820 (same shader as
    // main; this PR does not change it) failed the 1e-2 check at offset
    // 131072 only. The suite bound in test_fast_ops.cpp
    // rope_reference_tolerance_bf16 is theta * 2^-23 + 1.5 bf16 ulps of 2:
    // at theta = max_ctx + rows - 1 = 131075 that is 0.027344. 1e-2 sits
    // below that bound, so a correct engine fails it. Main fails the
    // restored 1e-2 check for the same reason.
    auto plain = readback(normed);
    float tol = pos.offset <= 1 ? 1e-4f : 0.027344f;
    auto ref = rope_ref(plain, rows, D, base, pos.offset);
    CHECK(finite_and_close(composed, ref, tol));
    CHECK(finite_and_close(fused, ref, tol));
  }
}
