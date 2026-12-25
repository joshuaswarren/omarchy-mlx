// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// P15 boundary audit probe, staged for the M1 Max G13C hardware leg.
//
// Two boundary-receipt open items, one probe each:
//
//  1. Memory/L2 policy. The only L2-relevant memory policy this backend
//     sees is the kernel-advertised pure DEVICE_LOCAL (GPU-cached) type:
//     DRM_ASAHI_BIND_CACHED marks PTE leaf cacheability at bind time and
//     is advertised only when the kernel+firmware qualify the request.
//     The selectors in inference_weights.h / device_local_activations.h
//     must (a) route the cached type when advertised, (b) refuse closed
//     to the mapped unified type when it is not, and (c) refuse closed
//     when no non-local-heap staging type exists. The synthetic legs pin
//     all three contracts; the census leg prints the live table so the
//     hardware run records which regime the device is in.
//
//  2. Trig invariance. sin/cos and fused RoPE vs a host float64 oracle
//     across the omarchy_trig.h contract bands (raw built-in |x| <= 1e4,
//     in-shader Cody-Waite reduction to 5e5, NaN above). The oracle is
//     float64, not a pinned macOS fixture: Metal rope.metal uses
//     fast::sin/cos, which collapses above ~1e4 radians, so a macOS
//     fixture in the reduction band would embed the reference's own
//     error. float64 is the superset oracle for both directions — if
//     this backend matches truth, it is at least as accurate as Metal.
//
// Everything prints its measured numbers; a hardware run pastes stdout
// into the receipt.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/device_local_activations.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/inference_weights.h"
#include "mlx/fast.h"
#include "mlx/ops.h"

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
    skip("no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1).");
    return false;
  }
  return true;
}

void sync_gpu() {
  omarchy::get_command_encoder(gpu_stream()).synchronize();
}

// The G13C Borealis memory shape: two HOST_VISIBLE types, one per heap —
// heap 0 the DEVICE_LOCAL carve-out (uncached GPU translations), heap 1
// system memory. No pure device-local type: the cached-bind policy is
// firmware-bound and not advertised on this device generation.
VkPhysicalDeviceMemoryProperties uma_uncached_memory() {
  VkPhysicalDeviceMemoryProperties m{};
  m.memoryHeapCount = 2;
  m.memoryHeaps[0].size = 24ull << 30;
  m.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
  m.memoryHeaps[1].size = 40ull << 30;
  m.memoryTypeCount = 2;
  m.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  m.memoryTypes[0].heapIndex = 0;
  m.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  m.memoryTypes[1].heapIndex = 1;
  return m;
}

} // namespace

TEST_CASE("selector routing: uncached UMA layout refuses closed") {
  auto m = uma_uncached_memory();
  CHECK(omarchy::staging_memory_type(m, UINT32_MAX) == 1);
  CHECK(omarchy::local_device_memory_type(m, UINT32_MAX) == UINT32_MAX);
  CHECK(omarchy::mapped_device_local_memory_type(m));
  CHECK(omarchy::weight_memory_type(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX) ==
        UINT32_MAX);
  CHECK(omarchy::vram_activation_memory_type(
            true, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX) ==
        UINT32_MAX);
  CHECK(omarchy::vram_activation_memory_type(
            false, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX) ==
        UINT32_MAX);
  // Mapped weights still land on the unified device-local type — the
  // uncached regime is a fallback, not a refusal.
  CHECK(omarchy::weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX,
            4ull << 30) == 0);
}

TEST_CASE("selector routing: cached-advertising layout routes it") {
  auto m = uma_uncached_memory();
  // A kernel that qualifies cached binds advertises a pure
  // DEVICE_LOCAL type on the device-local heap.
  m.memoryTypes[2].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  m.memoryTypes[2].heapIndex = 0;
  m.memoryTypeCount = 3;
  uint32_t local = omarchy::local_device_memory_type(m, UINT32_MAX);
  CHECK(local == 2);
  CHECK(omarchy::weight_memory_type(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX) == 2);
  CHECK(omarchy::vram_activation_memory_type(
            true, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX) ==
        2);
  CHECK(omarchy::weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX,
            4ull << 30) == 2);
  // The selector must never call a host-visible type "local".
  CHECK(!(m.memoryTypes[local].propertyFlags &
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
}

TEST_CASE("selector routing: no staging heap is fail-closed") {
  auto m = uma_uncached_memory();
  m.memoryHeapCount = 1;
  m.memoryTypeCount = 1; // only the mapped device-local type
  CHECK(omarchy::staging_memory_type(m, UINT32_MAX) == UINT32_MAX);
  CHECK(omarchy::weight_memory_type(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX) ==
        UINT32_MAX);
  CHECK(omarchy::weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, m, UINT32_MAX,
            4ull << 30) == UINT32_MAX);
  // Non-GPU devices stay refused regardless of the table.
  CHECK(omarchy::weight_memory_type(
            VK_PHYSICAL_DEVICE_TYPE_CPU, m, UINT32_MAX) == UINT32_MAX);
}

TEST_CASE("live memory-type census") {
  if (!omarchy::is_available()) {
    skip("no omarchy Vulkan device");
    return;
  }
  const auto& dev = omarchy::device(0);
  const auto& mem = dev.memory_properties();
  std::cout << "census: physical_type=" << dev.physical_type()
            << " heaps=" << mem.memoryHeapCount
            << " types=" << mem.memoryTypeCount << "\n";
  for (uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
    std::cout << "census: heap[" << i << "] size="
              << (mem.memoryHeaps[i].size >> 20) << "MiB flags=0x"
              << std::hex << mem.memoryHeaps[i].flags << std::dec << "\n";
  }
  for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
    std::cout << "census: type[" << i << "] flags=0x" << std::hex
              << mem.memoryTypes[i].propertyFlags << std::dec << " heap="
              << mem.memoryTypes[i].heapIndex << "\n";
  }
  const uint32_t local =
      omarchy::local_device_memory_type(mem, UINT32_MAX);
  const uint32_t staging =
      omarchy::staging_memory_type(mem, UINT32_MAX);
  const bool mapped = omarchy::mapped_device_local_memory_type(mem);
  const uint32_t weight = omarchy::weight_memory_type(
      dev.physical_type(), mem, UINT32_MAX);
  auto idx = [](uint32_t i) {
    return i == UINT32_MAX ? "none" : std::to_string(i);
  };
  std::cout << "census: staging=" << idx(staging)
            << " mapped_local=" << (int)mapped
            << " pure_local=" << idx(local)
            << " weight_route=" << idx(weight) << "\n";

  if (local != UINT32_MAX) {
    const auto& t = mem.memoryTypes[local];
    CHECK(t.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    CHECK(!(t.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
    CHECK(mem.memoryHeaps[t.heapIndex].flags &
          VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);
  }
  if (staging != UINT32_MAX) {
    const auto& t = mem.memoryTypes[staging];
    CHECK(t.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    CHECK(!(mem.memoryHeaps[t.heapIndex].flags &
            VK_MEMORY_HEAP_DEVICE_LOCAL_BIT));
  }
  // weight_memory_type = staging gate then the pure-local lookup.
  CHECK(weight ==
        (staging == UINT32_MAX ? UINT32_MAX : local));
}

TEST_CASE("sin/cos/tan vs float64 across the contract bands") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  std::vector<float> band_a, band_b;
  for (int i = 0; i <= 128; ++i) {
    band_a.push_back(static_cast<float>(i) * (1e4f / 128.0f));
    band_b.push_back(1e4f + static_cast<float>(i) * (4.9e5f / 128.0f));
  }
  // Odd pi/2 multiples are the worst case: the true value crosses the
  // steep slope exactly where reduction error lands in the output.
  for (int k : {1, 3, 5, 127, 1023, 6365}) {
    band_a.push_back(static_cast<float>(k) * 1.5707963f);
  }
  for (int k : {6367, 63661, 99999, 318307}) {
    band_b.push_back(static_cast<float>(k) * 1.5707963f);
  }

  auto sweep = [&](const std::vector<float>& xs_in, float tol,
                   const char* band) {
    array xs(xs_in.data(), Shape{static_cast<int>(xs_in.size())},
             float32);
    array ys = sin(xs, stream);
    array yc = cos(xs, stream);
    ys.eval();
    yc.eval();
    sync_gpu();
    const float* sd = ys.data<float>();
    const float* cd = yc.data<float>();
    double max_s = 0, max_c = 0;
    int over = 0;
    for (size_t i = 0; i < xs_in.size(); ++i) {
      double es = std::abs(sd[i] - std::sin((double)xs_in[i]));
      double ec = std::abs(cd[i] - std::cos((double)xs_in[i]));
      max_s = std::max(max_s, es);
      max_c = std::max(max_c, ec);
      over += (es > tol) + (ec > tol);
    }
    std::cout << "trig " << band << ": n=" << xs_in.size()
              << " max|sin-f64|=" << max_s << " max|cos-f64|=" << max_c
              << " tol=" << tol << " over=" << over << "\n";
    CHECK(over == 0);
  };

  // Same pins as the W8 full-range contract in test_eq_math.
  sweep(band_a, 1e-2f, "|x|<=1e4 builtin");
  sweep(band_b, 1e-3f, "1e4<|x|<=5e5 cody-waite");

  // Above the envelope the contract is NaN, exactly — non-finite is
  // loud; a finite wrong value is the forbidden outcome.
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> over_lim{500001.f, 1e6f, -2.7e37f, inf, -inf, nan};
  array xs(over_lim.data(), Shape{static_cast<int>(over_lim.size())},
           float32);
  for (const char* name : {"sin", "cos", "tan"}) {
    array y = std::string(name) == "sin"   ? sin(xs, stream)
              : std::string(name) == "cos" ? cos(xs, stream)
                                           : tan(xs, stream);
    y.eval();
    sync_gpu();
    const float* d = y.data<float>();
    for (size_t i = 0; i < over_lim.size(); ++i) {
      INFO(name, " arg=", over_lim[i], " got=", d[i]);
      CHECK(std::isnan(d[i]));
    }
  }
  std::cout << "trig >5e5: sin/cos/tan all NaN at 6 sampled args\n";
}

TEST_CASE("fused rope vs float64 across the envelope boundary") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  constexpr int T = 8, D = 128, dims = 64, half = dims / 2;
  constexpr float base = 10000.0f, scale = 1.0f;
  std::vector<float> xin(T * D);
  for (int i = 0; i < T * D; ++i) {
    xin[i] = std::sin(static_cast<double>(i) * 0.377);
  }
  array x(xin.data(), Shape{1, 1, T, D}, float32);

  const double beta =
      std::log(static_cast<double>(base)) / static_cast<double>(half);

  for (int offset : {0, 20000}) {
    array y =
        fast::rope(x, dims, false, base, scale, offset, std::nullopt,
                   stream);
    y.eval();
    sync_gpu();
    const float* yd = y.data<float>();
    double max_err = 0, max_theta = 0;
    int over = 0;
    for (int t = 0; t < T; ++t) {
      const double pos =
          (static_cast<double>(t) + offset) * scale;
      for (int d = 0; d < dims; ++d) {
        const bool first_lane = d < half;
        const int i = first_lane ? d : d - half;
        const double inv = std::exp(-static_cast<double>(i) * beta);
        const double theta = pos * inv;
        const double c = std::cos(theta), s = std::sin(theta);
        const double x1 = xin[t * D + i], x2 = xin[t * D + i + half];
        const double want =
            first_lane ? x1 * c - x2 * s : x1 * s + x2 * c;
        const double got = yd[t * D + d];
        const double tol = theta * 1.1920929e-7 + 1e-6;
        max_theta = std::max(max_theta, theta);
        max_err = std::max(max_err, std::abs(got - want));
        over += std::abs(got - want) > tol;
      }
      // Passthrough tail is verbatim in both implementations.
      for (int d = dims; d < D; ++d) {
        CHECK(yd[t * D + d] == xin[t * D + d]);
      }
    }
    std::cout << "rope offset=" << offset << " theta_max=" << max_theta
              << " max|err|=" << max_err << " over=" << over << "\n";
    CHECK(over == 0);
  }

  // Above the envelope the host gate refuses instead of dispatching —
  // the kernel would hand NaN to every lane.
  array bad = fast::rope(x, dims, false, base, scale, 600000,
                         std::nullopt, stream);
  bool refused = false;
  try {
    bad.eval();
  } catch (const std::exception& e) {
    refused = true;
    CHECK(std::string(e.what()).find("trig") != std::string::npos);
  }
  CHECK(refused);
}
