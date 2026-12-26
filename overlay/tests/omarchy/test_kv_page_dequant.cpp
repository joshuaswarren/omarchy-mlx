// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/device.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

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
    skip("no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1"
         " on a development machine).");
    return false;
  }
  return true;
}

bool bf16_available() {
  const auto& caps = omarchy::device(0).capabilities();
  if (!caps.shader_int16 || !caps.storage_buffer_16bit_access) {
    skip("the device drops the 16-bit path, so no bf16 tensor can be built");
    return false;
  }
  return true;
}

std::vector<float> readback_f32(const Stream& stream, array value) {
  value = astype(value, float32, stream);
  value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = value.data<float>();
  return std::vector<float>(data, data + value.size());
}

} // namespace

TEST_CASE("Q4 Q8 KV page strides match dense BF16 dequantization bit-exactly") {
  if (!compute_available() || !bf16_available()) {
    return;
  }
  // Different batch/head/page extents and distinct typed offsets/pitches
  // expose mistakes in logical->physical row and slab address calculation.
  constexpr int b = 2, h = 3, pages = 5, t = 7, d = 128;
  const auto stream = gpu_stream();
  struct Env {
    const char* key = "MLX_OMARCHY_KV_PAGE_DEQUANT";
    std::optional<std::string> previous;
    Env() {
      if (const char* value = std::getenv(key)) {
        previous = value;
      }
      setenv(key, "1", 1);
    }
    ~Env() {
      if (previous) {
        setenv(key, previous->c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  } enable;
  for (const int bits : {4, 8}) {
    CAPTURE(bits);
    const int width = d * bits / 32;
    const int groups = d / 64;
    const int packed_stride = b * h * t * width + 32;
    const int scale_stride = b * h * t * groups + 12;
    const int bias_stride = b * h * t * groups + 19;
    std::vector<uint32_t> codes(11 + pages * packed_stride);
    std::vector<float> scales(17 + pages * scale_stride);
    std::vector<float> biases(7 + pages * bias_stride);
    for (size_t i = 0; i < codes.size(); ++i) {
      codes[i] = static_cast<uint32_t>(i * 0x9e3779b9u);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
      scales[i] = static_cast<float>(i % 79 + 1) * 0.0078125f;
    }
    for (size_t i = 0; i < biases.size(); ++i) {
      biases[i] = static_cast<float>(static_cast<int>(i % 33) - 16) * 0.125f;
    }
    const auto view = [&](array flat, int cols, int pitch, int offset) {
      return as_strided(
          flat, {b, h, pages, t, cols}, {h * t * cols, t * cols, pitch, cols, 1},
          offset, stream);
    };
    auto w = view(array(codes.begin(), {static_cast<int>(codes.size())}, uint32),
                  width, packed_stride, 11);
    auto s = view(array(scales.begin(), {static_cast<int>(scales.size())}, bfloat16),
                  groups, scale_stride, 17);
    auto v = view(array(biases.begin(), {static_cast<int>(biases.size())}, bfloat16),
                  groups, bias_stride, 7);
    auto got = readback_f32(stream, dequantize(w, s, v, 64, bits, "affine", {}, {}, stream));
    auto expect = readback_f32(
        stream,
        dequantize(contiguous(w, false, stream), contiguous(s, false, stream),
                   contiguous(v, false, stream), 64, bits, "affine", {}, {}, stream));
    REQUIRE(got.size() == static_cast<size_t>(b * h * pages * t * d));
    REQUIRE(got.size() == expect.size());
    CHECK(std::memcmp(got.data(), expect.data(), got.size() * sizeof(float)) == 0);
  }
}
