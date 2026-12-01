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

// The host-double rope reference, traditional=false per the pinned MLX
// definition (mlx/fast.cpp, MLX 9c3d3557): the rotation pairs the first half
// lane i with the second-half lane dims/2+i, the angle for lane i is
// (pos) * base^(-2i/dims) with pos = row + offset (row indexes the sequence
// axis), and the pair rotates by (cos, sin) as
//   out[i]           = x1*cos - x2*sin
//   out[dims/2 + i]  = x2*cos + x1*sin
// The engine computes the rotation in fp32 and stores bf16, so the reference
// rounds its result to bf16 (round-to-nearest-even) to model the output
// dtype; the tolerances then budget only the double-vs-fp32 theta error.
static float to_bfloat16_rne(float v) {
  uint32_t u;
  std::memcpy(&u, &v, sizeof(u));
  u += 0x7fff + ((u >> 16) & 1);
  u &= 0xffff0000u;
  std::memcpy(&v, &u, sizeof(v));
  return v;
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
      double theta =
          static_cast<double>(r + offset) * std::pow(base, -2.0 * h / width);
      double c = std::cos(theta);
      double s = std::sin(theta);
      float x1 = x[(r * width + h)];
      float x2 = x[(r * width + width / 2 + h)];
      out[r * width + h] = to_bfloat16_rne(
          x1 * static_cast<float>(c) - x2 * static_cast<float>(s));
      out[r * width + width / 2 + h] = to_bfloat16_rne(
          x2 * static_cast<float>(c) + x1 * static_cast<float>(s));
    }
  }
  return out;
}

bool finite_and_close(
    const array& got, const std::vector<float>& ref, float tol) {
  auto flat = reshape(astype(got, float32), {got.size()});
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
      auto flat = reshape(astype(a, float32), {a.size()});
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

    // the host-double reference at this position (the tolerance scales
    // with pos: fp32 sin/cos of large angles loses precision)
    auto plain = readback(normed);
    float tol = pos.offset <= 1 ? 1e-4f : 1e-2f;
    auto ref = rope_ref(plain, rows, D, base, pos.offset);
    CHECK(finite_and_close(composed, ref, tol));
    CHECK(finite_and_close(fused, ref, tol));
  }
}
