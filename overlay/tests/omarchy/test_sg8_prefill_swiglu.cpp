// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/transforms.h"

using namespace mlx::core;

TEST_CASE("SG8 Q4 prefill gate-up SwiGLU matches separate dispatches bitwise") {
  REQUIRE(gpu::is_available());
  set_default_device(Device::gpu);
  const auto stream = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(stream);
  const auto& caps = encoder.device().hardware_capabilities();
  REQUIRE_EQ(caps.device_name, "Apple M2 Max (G14C B1)");
  REQUIRE(caps.cooperative_matrix_f32_8);
  REQUIRE_EQ(caps.subgroup_size, 32u);
  std::cout << "Hardware device: " << caps.device_name << '\n';

  constexpr int m = 256, n = 64, k = 128;
  auto weights = [&](uint64_t seed) {
    auto w = multiply(random::normal({n, k}, float32, random::key(seed), stream),
                      array(0.05f), stream);
    auto q = quantize(w, 64, 4, "affine", std::nullopt, stream);
    q[1] = astype(q[1], bfloat16, stream);
    q[2] = astype(q[2], bfloat16, stream);
    eval(q);
    return q;
  };
  auto gate = weights(27);
  auto up = weights(63);
  auto x = astype(random::normal({m, k}, bfloat16, random::key(11), stream), float32, stream);
  auto gate_out = zeros({m, n}, bfloat16, stream);
  auto up_out = zeros({m, n}, bfloat16, stream);
  auto reference = zeros({m, n}, bfloat16, stream);
  auto fused = zeros({m, n}, bfloat16, stream);
  eval({x, gate_out, up_out, reference, fused});
  encoder.synchronize();

  auto binding = [](const array& value) {
    const auto* buffer = static_cast<const omarchy::VulkanBuffer*>(value.buffer().ptr());
    return omarchy::ComputeBinding{buffer->buffer, 0, buffer->size};
  };
  omarchy::ComputeParams qmm{};
  qmm.count = m * n;
  qmm.matrix_m = m;
  qmm.matrix_n = n;
  qmm.matrix_k = k;
  qmm.shape[0] = 1;
  constexpr uint32_t groups = (m / 128) * (n / 32);
  using Kernel = omarchy::ComputeKernel;
  const std::array gate_bindings{binding(x), binding(gate[0]), binding(gate[1]),
                                 binding(gate[2]), binding(gate_out)};
  const std::array up_bindings{binding(x), binding(up[0]), binding(up[1]),
                               binding(up[2]), binding(up_out)};
  encoder.dispatch_compute(Kernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM,
                           gate_bindings, qmm, groups);
  encoder.dispatch_compute(Kernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM,
                           up_bindings, qmm, groups);
  encoder.synchronize();
  omarchy::ComputeParams swiglu{};
  swiglu.count = m * n;
  const std::array epilogue{binding(gate_out), binding(up_out), binding(reference),
                            binding(reference), binding(reference)};
  encoder.dispatch_compute(Kernel::SwigluBF16, epilogue, swiglu, 1);
  const std::array paired{binding(x), binding(gate[0]), binding(gate[1]), binding(gate[2]),
                          binding(fused), binding(up[0]), binding(up[1]), binding(up[2])};
  encoder.dispatch_compute(Kernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu,
                           paired, qmm, groups);
  encoder.synchronize();

  const auto* expected = reference.data<bfloat16_t>();
  CHECK(std::any_of(expected, expected + reference.size(), [](bfloat16_t value) {
    return static_cast<float>(value) != 0.0f;
  }));
  CHECK_EQ(std::memcmp(expected, fused.data<bfloat16_t>(), fused.nbytes()), 0);
}
