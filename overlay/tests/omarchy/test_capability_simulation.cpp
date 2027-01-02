// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Capability-simulation tests (MLX_OMARCHY_CAPS_SIM, capability_sim.h).
//
// One binary, one profile per invocation: main() validates argv[1]
// against the profile registry, exports MLX_OMARCHY_CAPS_SIM, and lets
// doctest run the per-profile cases. The CMake wiring registers one
// ctest entry per profile.
//
// Per profile the cases assert the INTENDED outcome only: a correct
// result through the gate-chosen fallback, or a loud named refusal when
// a simulated axis selects a kernel the runtime hardware cannot
// execute. Nothing here accepts a silently different numeric path.

#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/capability_sim.h"
#include "mlx/backend/omarchy/gather_tile_policy.h"
#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/dep_tracker.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"
#include "mlx/backend/omarchy/sdpa_prefill_select.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/device.h"
#include "mlx/fast.h"
#include "mlx/fast_primitives.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

// The registered profiles, asserted against capsim::profiles() in main.
constexpr const char* kM1Fork = "m1-honeykrisp-fork";
constexpr const char* kM1Stock = "m1-stock-no-coopmat";
constexpr const char* kSubgroup64 = "subgroup-size-64";
constexpr const char* kSmallSmem = "small-shared-memory";
constexpr const char* kSmemPairUnmet = "smem-pair-unmet";
constexpr const char* kNoCoopmat = "no-cooperative-matrix";
constexpr const char* kG13Legacy = "m1-g13-legacy";
constexpr const char* kWorkgroup256 = "workgroup-256";
constexpr const char* kWorkgroup128 = "workgroup-128";
constexpr const char* kNvidiaC16 = "nvidia-c16-coopmat";
constexpr const char* kM3G15G = "m3-g15g";
constexpr const char* kM3ProG15S = "m3-pro-g15s";
constexpr const char* kM3MaxG15C = "m3-max-g15c";
constexpr const char* kRadvPin32 = "radv-rdna-subgroup64-pin32";
constexpr const char* kRdna4Radv = "rdna4-radv-coopmat16";
constexpr const char* kM5G17C = "m5-g17c";
constexpr const char* kNo16Bit = "no-16bit-storage";
constexpr const char* kRangeBelowBin = "storage-range-below-bin";

std::string g_profile;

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

const omarchy::CapabilityReport& caps() {
  return omarchy::device(0).capabilities();
}

const omarchy::CapabilityReport& hw() {
  return omarchy::device(0).hardware_capabilities();
}

bool float16_available() {
  return caps().shader_float16 && caps().storage_buffer_16bit_access;
}

bool profile_is(const char* name) {
  return g_profile == name;
}

// What the production gates decide under this profile, read straight
// off the simulated report with the same expressions as
// primitives.cpp. These are expectations, not dispatch observers: the
// per-op cases prove the outcome the table predicts.
struct GateExpectations {
  bool coopmat_claim;
  bool subgroup32_arithmetic; // qmm vec subgroup gate (32||wide||pin32>=256)
  bool bf16_gemv_gate;        // subgroup32||pin32>=32 + SHUFFLE_RELATIVE
  bool sdpa_native_gate;      // (coopmat or G16S / G15S one-pass)+32||pin32>=1024+wg+smem+ops
};

GateExpectations expectations(uint32_t sdpa_keys = 64u) {
  const auto& c = caps();
  constexpr VkSubgroupFeatureFlags kDecodeOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  GateExpectations e;
  e.coopmat_claim = c.cooperative_matrix_f32_8 && c.subgroup_size == 32u;
  e.subgroup32_arithmetic =
      (c.subgroup_size == 32u || c.subgroup_size_32_wide_admitted ||
       c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  e.bf16_gemv_gate =
      (c.subgroup_size == 32u ||
       c.subgroup_size_32_admitted_max_wg >= 32u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0;
  e.sdpa_native_gate = (c.cooperative_matrix_f32_8 ||
                        omarchy::sdpa_decode_f16_without_coopmat_part(
                            c.device_name, sdpa_keys)) &&
      (c.subgroup_size == 32u ||
       c.subgroup_size_32_admitted_max_wg >= 1024u) &&
      c.max_compute_work_group_invocations >= 1024u &&
      c.max_compute_work_group_size[0] >= 1024u &&
      c.max_compute_shared_memory_size >= (32u * 32u + 2u * 128u + 128u * 32u) *
              sizeof(float) &&
      (c.subgroup_operations & kDecodeOps) == kDecodeOps;
  return e;
}

std::string evaluation_error(array value) {
  try {
    value.eval();
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

std::vector<float> readback_f32(const Stream& stream, array value) {
  value = astype(value, float32, stream);
  value.eval();
  omarchy::get_command_encoder(stream).synchronize();
  const float* data = value.data<float>();
  return std::vector<float>(data, data + value.size());
}

// Round values through a 16-bit dtype on the device so host references
// see what the kernel sees.
std::vector<float> round_trip(
    const Stream& stream,
    const std::vector<float>& values,
    Dtype dtype) {
  array device(values.begin(), Shape{static_cast<int>(values.size())}, float32);
  return readback_f32(
      stream, astype(astype(device, dtype, stream), float32, stream));
}

float host_bf16_round(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u;
  std::memcpy(&value, &bits, 4);
  return value;
}

struct HostQuantizedWeights {
  std::vector<uint32_t> words;
  std::vector<float> scales;
  std::vector<float> biases;
};

// Host affine quantizer matching the upstream affine_quantize kernel
// (same construction as test_matmul_family.cpp).
HostQuantizedWeights host_affine_quantize(
    const std::vector<float>& matrix,
    int rows,
    int cols,
    int group_size,
    int bits) {
  HostQuantizedWeights result;
  int groups = cols / group_size;
  int pack = 32 / bits;
  int words_per_row = cols / pack;
  float n_bins = static_cast<float>((1 << bits) - 1);
  result.words.assign(static_cast<size_t>(rows) * words_per_row, 0);
  result.scales.resize(static_cast<size_t>(rows) * groups);
  result.biases.resize(static_cast<size_t>(rows) * groups);
  for (int row = 0; row < rows; ++row) {
    for (int group = 0; group < groups; ++group) {
      float w_max = -std::numeric_limits<float>::infinity();
      float w_min = std::numeric_limits<float>::infinity();
      for (int i = 0; i < group_size; ++i) {
        float value = matrix[row * cols + group * group_size + i];
        w_max = std::max(w_max, value);
        w_min = std::min(w_min, value);
      }
      bool min_dominant = std::abs(w_min) > std::abs(w_max);
      float scale = std::max((w_max - w_min) / n_bins, 1e-7f);
      if (!min_dominant) {
        scale = -scale;
      }
      float edge = min_dominant ? w_min : w_max;
      float q0 = std::round(edge / scale);
      if (q0 != 0.0f) {
        scale = edge / q0;
      }
      float bias = (q0 == 0.0f) ? 0.0f : edge;
      result.scales[row * groups + group] = scale;
      result.biases[row * groups + group] = bias;
      for (int i = 0; i < group_size; ++i) {
        float value = matrix[row * cols + group * group_size + i];
        float q = std::clamp(std::round((value - bias) / scale), 0.0f, n_bins);
        uint32_t code = static_cast<uint32_t>(q);
        int col = group * group_size + i;
        result.words[row * words_per_row + col / pack] |=
            code << ((col % pack) * bits);
      }
    }
  }
  return result;
}

// Double-precision host dot of one x row against dequantized weight
// rows (transpose layout: w rows are [n][k]).
std::vector<float> host_quantized_matmul(
    const HostQuantizedWeights& w,
    const std::vector<float>& x,
    int m,
    int n,
    int k,
    int group_size,
    int bits) {
  int pack = 32 / bits;
  int words_per_row = k / pack;
  int groups = k / group_size;
  uint32_t mask = (1u << bits) - 1u;
  std::vector<float> out(static_cast<size_t>(m) * n);
  for (int row = 0; row < m; ++row) {
    for (int column = 0; column < n; ++column) {
      double acc = 0.0;
      for (int inner = 0; inner < k; ++inner) {
        uint32_t code =
            (w.words[column * words_per_row + inner / pack] >>
             ((inner % pack) * bits)) &
            mask;
        double dequant = static_cast<double>(code) *
                w.scales[column * groups + inner / group_size] +
            w.biases[column * groups + inner / group_size];
        acc += static_cast<double>(x[row * k + inner]) * dequant;
      }
      out[row * n + column] = static_cast<float>(acc);
    }
  }
  return out;
}

void expect_close(
    const std::vector<float>& device,
    const std::vector<float>& expected,
    double atol,
    double rtol) {
  REQUIRE_EQ(device.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    INFO("index ", index, " got ", device[index], " expected ",
         expected[index]);
    CHECK(std::fabs(device[index] - expected[index]) <=
        atol + rtol * std::fabs(expected[index]));
  }
}

// True when the profile's coopmat claim is backed by the runtime
// hardware (real M1 fork); false means the dispatch must refuse.
bool coopmat_backed() {
  return hw().cooperative_matrix_f32_8;
}

// True when the runtime hardware itself meets the fused decode SDPA gate
// (cooperative matrix, G16S, or G15S in the one-pass range; subgroup32,
// 1024-lane workgroup, shared stream, basic+arithmetic+shuffle).
bool sdpa_native_backed(uint32_t keys) {
  constexpr VkSubgroupFeatureFlags kDecodeOps =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const auto& c = hw();
  return (c.cooperative_matrix_f32_8 ||
          omarchy::sdpa_decode_f16_without_coopmat_part(c.device_name, keys)) &&
      (c.subgroup_size == 32u ||
       c.subgroup_size_32_admitted_max_wg >= 1024u) &&
      c.max_compute_work_group_invocations >= 1024u &&
      c.max_compute_work_group_size[0] >= 1024u &&
      c.max_compute_shared_memory_size >= (32u * 32u + 2u * 128u + 128u * 32u) *
              sizeof(float) &&
      (c.subgroup_operations & kDecodeOps) == kDecodeOps;
}

void expect_simulated_refusal(
    const std::string& message,
    const char* kernel,
    const char* axis = "cooperative_matrix_fp32_8x8x8") {
  INFO("refusal message: ", message);
  REQUIRE(message.find("capability simulation") != std::string::npos);
  REQUIRE(message.find(g_profile) != std::string::npos);
  REQUIRE(message.find(kernel) != std::string::npos);
  REQUIRE(message.find(axis) != std::string::npos);
}

} // namespace

TEST_CASE("capability report is stamped with the active profile") {
  if (!compute_available()) {
    return;
  }
  const auto& c = caps();
  REQUIRE(c.simulated);
  REQUIRE(c.simulation_profile == g_profile);
  REQUIRE_FALSE(c.simulated_driver_variant.empty());

  // Hardware truth stays hardware: unstamped, same physical device.
  const auto& h = hw();
  REQUIRE_FALSE(h.simulated);
  // m1-g13-legacy pins the device_name axis (the G13-legacy kernel
  // selections key on it), and nvidia-c16-coopmat pins the NVIDIA part
  // name its route selection reads; every other profile inherits it.
  if (profile_is(kG13Legacy)) {
    CHECK(c.device_name == std::string("Apple M1 (G13G B1)"));
  } else if (profile_is(kNvidiaC16)) {
    CHECK(c.device_name == std::string("NVIDIA GeForce RTX 5060 Ti"));
  } else if (profile_is(kM3G15G)) {
    CHECK(c.device_name == std::string("Apple M3 (G15G B1)"));
  } else if (profile_is(kM3ProG15S)) {
    CHECK(c.device_name == std::string("Apple M3 Pro (G15S B1)"));
  } else if (profile_is(kM3MaxG15C)) {
    CHECK(c.device_name == std::string("Apple M3 Max (G15C B1)"));
  } else if (profile_is(kRadvPin32)) {
    CHECK(c.device_name == std::string("AMD Radeon RX 9070"));
  } else if (profile_is(kRdna4Radv)) {
    CHECK(c.device_name ==
        std::string("AMD Radeon RX 9070 (RADV GFX1201)"));
  } else if (profile_is(kM5G17C)) {
    CHECK(c.device_name == std::string("Apple M5 Max (G17C B1)"));
  } else {
    CHECK(h.device_name == c.device_name);
  }
  CHECK(h.driver_name == c.driver_name);

  // Axis expectations per profile (docs/compatibility-matrix.md rows).
  if (profile_is(kM1Fork)) {
    CHECK_EQ(c.subgroup_size, 32u);
    CHECK(c.cooperative_matrix_f32_8);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) !=
        0);
  } else if (profile_is(kM1Stock)) {
    CHECK_EQ(c.subgroup_size, 32u);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
  } else if (profile_is(kSubgroup64)) {
    CHECK_EQ(c.subgroup_size, 64u);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
  } else if (profile_is(kSmallSmem)) {
    CHECK_EQ(c.subgroup_size, 32u);
    CHECK(c.cooperative_matrix_f32_8);
    CHECK_EQ(c.max_compute_shared_memory_size, size_t{16384});
  } else if (profile_is(kSmemPairUnmet)) {
    CHECK_EQ(c.subgroup_size, 32u);
    CHECK(c.cooperative_matrix_f32_8);
    CHECK_EQ(c.max_compute_shared_memory_size, size_t{19456});
  } else if (profile_is(kNoCoopmat)) {
    CHECK_EQ(c.subgroup_size, 64u);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) ==
        0);
  } else if (profile_is(kG13Legacy)) {
    CHECK_EQ(c.subgroup_size, h.subgroup_size);
    CHECK(c.cooperative_matrix_f32_8 == h.cooperative_matrix_f32_8);
    CHECK(c.subgroup_operations == h.subgroup_operations);
    CHECK_EQ(c.max_compute_shared_memory_size, h.max_compute_shared_memory_size);
  } else if (profile_is(kWorkgroup256) || profile_is(kWorkgroup128)) {
    const uint32_t limit = profile_is(kWorkgroup256) ? 256u : 128u;
    CHECK_EQ(c.max_compute_work_group_invocations, limit);
    CHECK_EQ(c.max_compute_work_group_size[0], limit);
    CHECK_EQ(c.subgroup_size, h.subgroup_size);
    CHECK(c.cooperative_matrix_f32_8 == h.cooperative_matrix_f32_8);
    CHECK_EQ(c.max_compute_shared_memory_size, h.max_compute_shared_memory_size);
  } else if (profile_is(kNvidiaC16)) {
    // NVIDIA-style coopmat list: no fp32 8x8x8, the fp16-operand
    // 16x16x16 subgroup shape the CMAT16 QMM prefill route emits.
    CHECK_EQ(c.subgroup_size, 32u);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    CHECK(omarchy::cooperative_matrix_advertises(
        c.cooperative_matrix_shapes,
        omarchy::qmm_prefill_coopmat_shape_f16x16()));
    CHECK(omarchy::cooperative_matrix_advertises(
        c.cooperative_matrix_shapes,
        omarchy::matmul_direct_coopmat_shape_c16(
            omarchy::CoopmatType::Float16)));
    // The bf16-operand twin the dense CMAT16 route needs rides the same
    // axis but only where hardware truth enabled the bf16 extension.
    CHECK_EQ(
        omarchy::cooperative_matrix_advertises(
            c.cooperative_matrix_shapes,
            omarchy::matmul_direct_coopmat_shape_c16(
                omarchy::CoopmatType::BFloat16)),
        h.cooperative_matrix_bf16);
    // The cooperative-matrix device feature itself is never simulated:
    // it inherits hardware truth, and require_backed refuses a claimed
    // dispatch the runtime device cannot back.
    CHECK(c.cooperative_matrix_bf16 == h.cooperative_matrix_bf16);
  } else if (profile_is(kM3G15G) || profile_is(kM3ProG15S) ||
             profile_is(kM3MaxG15C)) {
    // M3 family device-name stamps: every capability axis inherits the
    // hardware report; cooperative_matrix_f32_8 is stamped false (the
    // profile's "Borealis parts carry no cooperative matrix" claim).
    CHECK_EQ(c.subgroup_size, h.subgroup_size);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    CHECK(c.subgroup_operations == h.subgroup_operations);
    CHECK_EQ(c.max_compute_shared_memory_size, h.max_compute_shared_memory_size);
  } else if (profile_is(kRadvPin32)) {
    // RADV/RDNA-class part: native subgroup size 64, full op mask, the
    // 16x16x16 fp16 coopmat shape, and a legal requiredSubgroupSize=32
    // pin for workgroups up to 1024 lanes (DEC-45).
    CHECK_EQ(c.subgroup_size, 64u);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    CHECK_EQ(c.subgroup_size_32_admitted_max_wg, 1024u);
    CHECK_EQ(c.device_name, "AMD Radeon RX 9070");
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0);
    CHECK(omarchy::cooperative_matrix_advertises(
        c.cooperative_matrix_shapes,
        omarchy::qmm_prefill_coopmat_shape_f16x16()));
    // The widened DEC-45 gates: 256-lane word/multi kernels, 128-lane
    // batch/rows kernels, and the 64-lane CMAT16 prefill all open on
    // the pin; the bare == 32 arm stays closed.
    CHECK(c.subgroup_size_32_admitted_max_wg >= 256u);
    CHECK(c.subgroup_size_32_admitted_max_wg >= 128u);
    CHECK(c.subgroup_size_32_admitted_max_wg >= 64u);
    CHECK_FALSE(c.subgroup_size == 32u);
  } else if (profile_is(kRdna4Radv)) {
    // RDNA-4-class list: wave64 subgroup, no fp32 8x8x8, the 16x16x16
    // subgroup shapes the wave64 QMM prefill route emits. The bf16
    // twin and the bf16 device feature inherit hardware truth, and
    // require_backed refuses a claimed dispatch the runtime device
    // cannot back.
    CHECK_EQ(c.subgroup_size, 64u);
    CHECK_FALSE(c.cooperative_matrix_f32_8);
    // The wave64 admission clause the dispatch gate reads
    // (subgroup_size == 64 || subgroup_size_64_admitted).
    CHECK_EQ(c.subgroup_size == 64u || c.subgroup_size_64_admitted, true);
    CHECK(omarchy::cooperative_matrix_advertises(
        c.cooperative_matrix_shapes,
        omarchy::qmm_prefill_coopmat_shape_f16x16()));
    CHECK_EQ(
        omarchy::cooperative_matrix_advertises(
            c.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat16_bf16_shape()),
        h.cooperative_matrix_bf16);
    CHECK(c.cooperative_matrix_bf16 == h.cooperative_matrix_bf16);
  } else if (profile_is(kM5G17C)) {
    // AGX3C-class part: native-32 subgroup, full op mask, the G17C B1
    // device name, the fp32 8x8x8 coopmat row the deployed driver
    // advertises without an env opt-in, and the 16x16x16 fp16 coopmat
    // shape with its bf16 twin where the hardware backs the bf16
    // extension.
    CHECK_EQ(c.subgroup_size, 32u);
    CHECK(c.cooperative_matrix_f32_8);
    CHECK_EQ(c.device_name, "Apple M5 Max (G17C B1)");
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) !=
          0);
    CHECK((c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0);
    CHECK((c.subgroup_operations &
           VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0);
    CHECK(omarchy::cooperative_matrix_advertises(
        c.cooperative_matrix_shapes,
        omarchy::qmm_prefill_coopmat_shape_f16x16()));
    CHECK_EQ(
        omarchy::cooperative_matrix_advertises(
            c.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat16_bf16_shape()),
        h.cooperative_matrix_bf16);
    CHECK(c.cooperative_matrix_bf16 == h.cooperative_matrix_bf16);
  } else if (profile_is(kNo16Bit)) {
    // Both 16-bit feature fields drop; every other axis inherits the
    // hardware report.
    CHECK_FALSE(c.shader_int16);
    CHECK_FALSE(c.storage_buffer_16bit_access);
    CHECK_EQ(c.subgroup_size, h.subgroup_size);
    CHECK(c.subgroup_operations == h.subgroup_operations);
  } else if (profile_is(kRangeBelowBin)) {
    // Only the storage-buffer limit is simulated.
    CHECK_EQ(c.max_storage_buffer_range, 134217727u);
    CHECK_EQ(c.subgroup_size, h.subgroup_size);
    CHECK(c.subgroup_operations == h.subgroup_operations);
  } else {
    FAIL("unhandled profile ", g_profile);
  }

  // Provenance output carries the stamp too.
  auto info = gpu::device_info(0);
  auto it = info.find("simulated");
  REQUIRE(it != info.end());
  CHECK(std::get<size_t>(it->second) == size_t{1});
}

TEST_CASE("q4 g64 decode gemv matches the f64 host reference") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto e = expectations();

  constexpr int k = 256; // group 64 x 4; also k % 128 == 0
  constexpr int n = 8;
  std::mt19937 gen(20260911);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  std::vector<float> x_values(k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  for (auto& v : x_values) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(matrix, n, k, 64, 4);
  auto scales_rt = round_trip(stream, host.scales, float16);
  auto biases_rt = round_trip(stream, host.biases, float16);
  HostQuantizedWeights rounded = host;
  rounded.scales = scales_rt;
  rounded.biases = biases_rt;
  auto expected =
      host_quantized_matmul(rounded, x_values, 1, n, k, 64, 4);

  int pack = 8;
  int words_per_row = k / pack;
  int groups_per_row = k / 64;
  array x(x_values.begin(), Shape{1, k}, float16);
  array w_words(host.words.begin(), Shape{n, words_per_row}, uint32);
  array scales(scales_rt.begin(), Shape{n, groups_per_row}, float16);
  array biases(biases_rt.begin(), Shape{n, groups_per_row}, float16);
  array out = quantized_matmul(
      x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
  // The subgroupAdd variant assumes each 32-lane logical slot IS one
  // physical subgroup. When the profile claims 32+ARITHMETIC and the
  // runtime hardware cannot back it, the dispatch must refuse by name
  // - executing it over smaller physical subgroups would silently sum
  // only slices of each slot. On real 32-lane hardware the check
  // below is the production proof; otherwise the fallback must hold
  // the documented GEMV envelope (test_matmul_family derives it).
  std::string gemv_error = evaluation_error(out);
  const auto& h = hw();
  const bool gate_backed =
      (h.subgroup_size == 32u || h.subgroup_size_32_wide_admitted ||
       h.subgroup_size_32_admitted_max_wg >= 256u) &&
      (h.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  if (e.subgroup32_arithmetic && !gate_backed) {
    std::cout << "[capsim q4-gemv] profile=" << g_profile
              << " subgroup_gate=1 -> named refusal (physical subgroup"
              << " size " << hw().subgroup_size << ")\n";
    REQUIRE(gemv_error.find("capability simulation") !=
        std::string::npos);
    REQUIRE(gemv_error.find("QmmVec") != std::string::npos);
    return;
  }
  REQUIRE_MESSAGE(gemv_error.empty(), gemv_error);
  auto got = readback_f32(stream, out);
  // Documented GEMV envelope: (3*K/32 + 32) f32 multiply-adds against
  // the f64 reference, plus f16 storage of the output (2^-11
  // relative), with 1.5x slack for reduction order across the
  // gate-chosen kernel variants.
  float out_max = 0.0f;
  for (const auto v : expected) {
    out_max = std::max(out_max, std::fabs(v));
  }
  const float steps = 3.0f * k / 32.0f + 32.0f;
  const float bound =
      out_max * (steps * 4.5f * 0x1p-23f + 2.0f / 2048.0f) * 1.5f;
  std::cout << "[capsim q4-gemv] profile=" << g_profile
            << " subgroup_gate=" << e.subgroup32_arithmetic
            << " bound=" << bound << "\n";
  expect_close(got, expected, bound, 1e-5);
}

TEST_CASE("mxfp4 word-decode gemv names its kernel under the subgroup gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // mxfp4 group-32 transposed decode GEMV: the word-decode route
  // (QmmVecFp4WordSubgroup*, use_fp4_word in primitives.cpp) claims the
  // same subgroup32+ARITHMETIC axis as the generic fp subgroup column,
  // plus the 32-lane pin admission at wg >= 256. When a profile claims
  // the axis on hardware that cannot back it the dispatch must refuse
  // naming the word kernel - a silent pipeline failure on a real driver
  // would otherwise ship unchecked.
  const auto& c = caps();
  const bool gate_claimed =
      (c.subgroup_size == 32u || c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  const auto& h = hw();
  const bool gate_backed =
      (h.subgroup_size == 32u || h.subgroup_size_32_admitted_max_wg >= 256u) &&
      (h.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  constexpr int n = 9; // not a multiple of 8: exercises the column tail
  constexpr int k = 64; // k % 32 == 0, two e8m0 scale groups
  std::mt19937 gen(20261202);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> w_values(static_cast<size_t>(n) * k);
  for (auto& v : w_values) {
    v = dist(gen);
  }
  array w(w_values.begin(), Shape{n, k}, float32);
  auto packed = quantize(w, 32, 4, "mxfp4", std::nullopt, stream);
  std::vector<float> x_values(k, 0.0f);
  for (int i = 0; i < k; ++i) {
    x_values[i] = dist(gen);
  }
  array x(x_values.begin(), Shape{1, k}, float32);
  array out = quantized_matmul(
      x, packed[0], packed[1], std::nullopt, true, 32, 4, "mxfp4", std::nullopt,
      stream);
  std::string gemv_error = evaluation_error(out);
  if (gate_claimed && !gate_backed) {
    std::cout << "[capsim fp4-word] profile=" << g_profile
              << " subgroup_gate=1 -> named refusal (physical subgroup"
              << " size " << hw().subgroup_size << ")\n";
    REQUIRE(gemv_error.find("capability simulation") !=
        std::string::npos);
    REQUIRE(gemv_error.find("QmmVecFp4WordSubgroup") !=
        std::string::npos);
    return;
  }
  REQUIRE_MESSAGE(gemv_error.empty(), gemv_error);
  // Real hardware: dequantized-weight float reference, same envelope
  // the q4 gemv case uses - the word kernel only changes accumulation
  // order on top of bit-identical products.
  array wd = dequantize(
      packed[0], packed[1], std::nullopt, 32, 4, "mxfp4", std::nullopt,
      float32, stream);
  array ref = matmul(x, transpose(wd, stream), stream);
  auto expected = readback_f32(stream, ref);
  auto got = readback_f32(stream, out);
  float out_max = 0.0f;
  for (const auto v : expected) {
    out_max = std::max(out_max, std::fabs(v));
  }
  const float steps = 3.0f * k / 32.0f + 32.0f;
  const float bound =
      out_max * (steps * 4.5f * 0x1p-23f + 2.0f / 2048.0f) * 1.5f;
  std::cout << "[capsim fp4-word] profile=" << g_profile
            << " subgroup_gate=" << gate_claimed
            << " bound=" << bound << "\n";
  expect_close(got, expected, bound, 1e-5);
}

TEST_CASE("affine q2/q3 word-decode gemv names its kernel under the subgroup gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();

  // Affine 2/3-bit transposed decode GEMV: the word-decode route
  // (QmmVecQ2WordSubgroup*/QmmVecQ3WordSubgroup*, use_q23_word in
  // primitives.cpp) claims the affine m==1 block's subgroup axis:
  // size 32, or the 32-wide admission, or the 32-lane pin at wg >= 256,
  // all with ARITHMETIC. When a profile claims the axis on hardware
  // that cannot back it the dispatch must refuse naming the word
  // kernel - a silent pipeline failure on a real driver would
  // otherwise ship unchecked.
  const auto& c = caps();
  const bool gate_claimed =
      (c.subgroup_size == 32u || c.subgroup_size_32_wide_admitted ||
       c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  const auto& h = hw();
  const bool gate_backed =
      (h.subgroup_size == 32u || h.subgroup_size_32_wide_admitted ||
       h.subgroup_size_32_admitted_max_wg >= 256u) &&
      (h.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  constexpr int n = 9; // not a multiple of 8: exercises the column tail
  constexpr int k = 192; // k % 64 == 0 and k % 32 == 0: 3 scale groups
  for (int bits : {2, 3}) {
    std::mt19937 gen(20261203 + bits);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w_values(static_cast<size_t>(n) * k);
    for (auto& v : w_values) {
      v = dist(gen);
    }
    array w(w_values.begin(), Shape{n, k}, float32);
    auto packed = quantize(w, 64, bits, "affine", std::nullopt, stream);
    std::vector<float> x_values(k, 0.0f);
    for (int i = 0; i < k; ++i) {
      x_values[i] = dist(gen);
    }
    // bf16 where the profile backs 16-bit storage (the packed uvec4
    // x-view the route was built for); f32 under no-16bit-storage,
    // where the F32 word build still exercises the same decode. The
    // sim refuses bf16 tensor ops on a profile that drops the feature,
    // so building x in bf16 unconditionally would fail before dispatch.
    array x(x_values.begin(), Shape{1, k},
        float16_available() ? bfloat16 : float32);
    array out = quantized_matmul(
        x, packed[0], packed[1], packed[2], true, 64, bits, "affine", std::nullopt,
        stream);
    const char* family =
        bits == 2 ? "QmmVecQ2WordSubgroup" : "QmmVecQ3WordSubgroup";
    std::string gemv_error = evaluation_error(out);
    if (gate_claimed && !gate_backed) {
      std::cout << "[capsim q" << bits
                << "-word] profile=" << g_profile
                << " subgroup_gate=1 -> named refusal (physical subgroup"
                << " size " << hw().subgroup_size << ")\n";
      REQUIRE(gemv_error.find("capability simulation") !=
          std::string::npos);
      REQUIRE(gemv_error.find(family) != std::string::npos);
      continue;
    }
    REQUIRE_MESSAGE(gemv_error.empty(), gemv_error);
    // Real hardware: dequantized-weight float reference. The word
    // kernel keeps the scalar path's per-element products for the
    // half dtypes (11/8-bit mantissa against a 2- or 3-bit code), so
    // only accumulation order drifts - the same envelope the q4 gemv
    // case carries, plus one bf16 step of output rounding.
    array wd = dequantize(
        packed[0], packed[1], packed[2], 64, bits, "affine", std::nullopt,
        float32, stream);
    array xf = astype(x, float32, stream);
    array ref = matmul(xf, transpose(wd, stream), stream);
    auto expected = readback_f32(stream, ref);
    auto got = readback_f32(stream, out);
    float out_max = 0.0f;
    for (const auto v : expected) {
      out_max = std::max(out_max, std::fabs(v));
    }
    const float bound = out_max * 0.02f + 0.02f;
    std::cout << "[capsim q" << bits << "-word] profile=" << g_profile
              << " subgroup_gate=" << gate_claimed
              << " bound=" << bound << "\n";
    expect_close(got, expected, bound, 1e-2);
  }
}

TEST_CASE("dense bf16 decode gemv matches the f64 bound") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // the operands are cast to bf16 on the GPU stream
    std::cout << "[capsim bf16-gemv] profile=" << g_profile
              << " no 16-bit storage, composed route only\n";
    return;
  }
  const auto e = expectations();

  // Operands pre-quantized to the bf16 grid; the f64 reference sums
  // exact products (same construction as test_matmul_family).
  std::mt19937 rng(20260911);
  std::uniform_real_distribution<float> frac(-2.0f, 2.0f);
  auto grid = [&](size_t count) {
    std::vector<float> values(count);
    for (auto& v : values) {
      v = host_bf16_round(frac(rng));
    }
    return values;
  };

  // k % 128 == 0 and n % 4 == 0 so the dense BF16 decode GEMV gate is
  // the only deciding condition left.
  constexpr int k = 128;
  constexpr int n = 8;
  auto a_values = grid(k);
  auto w_nt = grid(static_cast<size_t>(k) * n);
  std::vector<float> sums(n, 0.0f);
  float partial_max = 0.0f;
  for (int c = 0; c < n; ++c) {
    double acc = 0.0;
    for (int r = 0; r < k; ++r) {
      acc += static_cast<double>(a_values[r]) *
          w_nt[static_cast<size_t>(c) * k + r];
    }
    sums[c] = static_cast<float>(acc);
    partial_max = std::max(partial_max, std::fabs(sums[c]));
  }
  const float steps = static_cast<float>(k / 8 + 5);
  const float bound =
      partial_max * (steps * 4.5f * 0x1p-23f + 2.0f / 256.0f) +
      2.0f / 256.0f;
  std::string bf16_error;
  array a = astype(
      array(a_values.begin(), Shape{1, k}, float32), bfloat16, stream);
  array b = transpose(
      astype(
          array(w_nt.begin(), Shape{n, k}, float32), bfloat16, stream),
      {1, 0},
      stream);
  auto run_bf16 = [&]() {
    return readback_f32(stream, matmul(a, b, stream));
  };
  if (!e.bf16_gemv_gate) {
    // Gate off: the tile fallback runs and the documented bound holds.
    auto got = run_bf16();
    float max_abs_err = 0.0f;
    for (int i = 0; i < n; ++i) {
      max_abs_err = std::max(max_abs_err, std::fabs(got[i] - sums[i]));
    }
    std::cout << "[capsim bf16-gemv] profile=" << g_profile
              << " gemv_gate=0 max_abs_err=" << max_abs_err
              << " bound=" << bound << "\n";
    CHECK(max_abs_err <= bound);
    return;
  }
  // Gate on: the dense BF16 decode GEMV's shuffle-down reduction is
  // defined only when the PHYSICAL subgroup is the same 32 lanes the
  // kernel's logical layout assumes. When the runtime hardware cannot
  // back that combination, the dispatch refuses by name instead of
  // silently producing wrong numbers (that silent trap is exactly what
  // the simulation exists to keep impossible). On real 32-lane
  // hardware the bound check below is the production proof.
  bool hw_backs =
      (hw().subgroup_size == 32u ||
       hw().subgroup_size_32_admitted_max_wg >= 32u) &&
      (hw().subgroup_operations &
          VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0;
  if (!hw_backs) {
    bf16_error = evaluation_error(matmul(a, b, stream));
    std::cout << "[capsim bf16-gemv] profile=" << g_profile
              << " gemv_gate=1 -> named refusal (physical subgroup"
              << " size " << hw().subgroup_size << ")\n";
    REQUIRE(bf16_error.find("capability simulation") !=
        std::string::npos);
    REQUIRE(bf16_error.find("MatmulVecBF16") != std::string::npos);
    return;
  }
  auto got = run_bf16();
  float max_abs_err = 0.0f;
  for (int i = 0; i < n; ++i) {
    max_abs_err = std::max(max_abs_err, std::fabs(got[i] - sums[i]));
  }
  std::cout << "[capsim bf16-gemv] profile=" << g_profile
            << " gemv_gate=1 hw32=1 max_abs_err=" << max_abs_err
            << " bound=" << bound << "\n";
  CHECK(max_abs_err <= bound);
}

TEST_CASE("coopmat f32 matmul routes per the profile") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto e = expectations();

  // m > 1, k % 8 == 0, alpha 1, no bias: the dense coopmat gate shape.
  constexpr int m = 16;
  constexpr int k = 16;
  constexpr int n = 16;
  std::vector<float> a_values(static_cast<size_t>(m) * k);
  std::vector<float> b_values(static_cast<size_t>(k) * n);
  std::mt19937 gen(7);
  std::uniform_int_distribution<int> small(-4, 4);
  for (auto& v : a_values) {
    v = static_cast<float>(small(gen));
  }
  for (auto& v : b_values) {
    v = static_cast<float>(small(gen));
  }
  std::vector<float> expected(static_cast<size_t>(m) * n, 0.0f);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int inner = 0; inner < k; ++inner) {
        acc += static_cast<double>(a_values[r * k + inner]) *
            b_values[inner * n + c];
      }
      expected[r * n + c] = static_cast<float>(acc);
    }
  }

  array a(a_values.begin(), Shape{m, k}, float32);
  array b(b_values.begin(), Shape{k, n}, float32);
  std::string error = evaluation_error(matmul(a, b, stream));
  if (e.coopmat_claim && !coopmat_backed()) {
    // Simulated matrix unit over hardware without one: loud, named.
    std::cout << "[capsim f32-coopmat] profile=" << g_profile
              << " -> named refusal\n";
    expect_simulated_refusal(error, "MatmulF32Coopmat");
    return;
  }
  REQUIRE(error.empty());
  expect_close(readback_f32(stream, matmul(a, b, stream)),
      expected,
      1e-5,
      1e-6);
  std::cout << "[capsim f32-coopmat] profile=" << g_profile << " -> "
            << (e.coopmat_claim ? "MatmulF32Coopmat" : "16x16 tile")
            << " (backed=" << coopmat_backed() << ")\n";
}

TEST_CASE("cmat16 dense matmul routes per the profile") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The CMAT16 dense direct route claims a dtype when its operand
  // 16x16x16 shape is advertised and either the fp32 8x8x8 route is
  // absent or the part prefers 16x16x16 (G17C NAX) over it (the gate
  // also takes the stored shape's exact subgroup scope and k % 16, both
  // fixed by the cell below).
  const auto& c = caps();
  const auto f16_shape =
      omarchy::matmul_direct_coopmat_shape_c16(omarchy::CoopmatType::Float16);
  const auto bf16_shape =
      omarchy::matmul_direct_coopmat_shape_c16(omarchy::CoopmatType::BFloat16);
  const bool over_8x8x8 = !c.cooperative_matrix_f32_8 ||
      omarchy::matmul_direct_c16_nax_default_part(c.device_name);
  // direct16_legal also needs the 32-lane workgroup axis the 128-lane
  // C16 build assumes: native 32 or an admitted pin32 at wg >= 128.
  const bool c16_subgroup = c.subgroup_size == 32u ||
      c.subgroup_size_32_admitted_max_wg >= 128u;
  const bool f16_claim = over_8x8x8 && c16_subgroup &&
      omarchy::cooperative_matrix_advertises(
          c.cooperative_matrix_shapes, f16_shape);
  const bool bf16_claim = over_8x8x8 && c16_subgroup &&
      c.cooperative_matrix_bf16 &&
      omarchy::cooperative_matrix_advertises(
          c.cooperative_matrix_shapes, bf16_shape);
  if (!f16_claim && !bf16_claim) {
    return;
  }
  // m, n >= 32, k % 16 == 0, all offsets/gaps even: the dense CMAT16
  // gate shape. Integer inputs keep every product and the fp32
  // accumulation exact, so the stored bits equal the f64 reference.
  constexpr int m = 64;
  constexpr int k = 32;
  constexpr int n = 32;
  std::vector<float> a_values(static_cast<size_t>(m) * k);
  std::vector<float> b_values(static_cast<size_t>(k) * n);
  std::mt19937 gen(23);
  std::uniform_int_distribution<int> small(-2, 2);
  for (auto& v : a_values) {
    v = static_cast<float>(small(gen));
  }
  for (auto& v : b_values) {
    v = static_cast<float>(small(gen));
  }
  std::vector<float> expected(static_cast<size_t>(m) * n, 0.0f);
  for (int r = 0; r < m; ++r) {
    for (int col = 0; col < n; ++col) {
      double acc = 0.0;
      for (int inner = 0; inner < k; ++inner) {
        acc += static_cast<double>(a_values[r * k + inner]) *
            b_values[inner * n + col];
      }
      expected[r * n + col] = static_cast<float>(acc);
    }
  }
  for (const bool bf16 : {false, true}) {
    const bool claim = bf16 ? bf16_claim : f16_claim;
    if (!claim) {
      continue;
    }
    const auto shape = bf16 ? bf16_shape : f16_shape;
    array a(a_values.begin(), Shape{m, k}, bf16 ? bfloat16 : float16);
    array b(b_values.begin(), Shape{k, n}, bf16 ? bfloat16 : float16);
    std::string error = evaluation_error(matmul(a, b, stream));
    const bool backed = omarchy::cooperative_matrix_advertises(
        hw().cooperative_matrix_shapes, shape);
    if (!backed) {
      // Simulated 16x16x16 shape over hardware without one: loud, named.
      std::cout << "[capsim cmat16-dense] profile=" << g_profile
                << (bf16 ? " bf16" : " f16") << " -> named refusal\n";
      expect_simulated_refusal(
          error,
          "MatmulDirectC16",
          bf16 ? "cooperative_matrix_bf16_16x16x16"
               : "cooperative_matrix_fp16_16x16x16");
      continue;
    }
    REQUIRE(error.empty());
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t kernel =
        omarchy::trace::counters().last_dispatched_kernel.load();
    expect_close(readback_f32(stream, matmul(a, b, stream)),
        expected,
        1e-5,
        1e-6);
    if (!omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT")) {
      CHECK_EQ(
          kernel,
          static_cast<int64_t>(
              bf16 ? omarchy::ComputeKernel::MatmulDirectBF16C16Nn
                   : omarchy::ComputeKernel::MatmulDirectF16C16Nn));
    }
    std::cout << "[capsim cmat16-dense] profile=" << g_profile
              << (bf16 ? " bf16" : " f16") << " -> MatmulDirectC16\n";
  }
}

TEST_CASE("f16 q4 g64 prefill routes per the profile") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto e = expectations();
  // The fp16 qmm prefill coopmat kernel is reachable only where the shape it
  // emits (qmm_prefill_coopmat_shape) is advertised.
  const bool f16_coopmat_claim = e.coopmat_claim &&
      omarchy::cooperative_matrix_advertises(
          caps().cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape());
  constexpr int m = 64;
  constexpr int k = 128;
  constexpr int n = 32;
  std::mt19937 gen(11);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  std::vector<float> x_values(static_cast<size_t>(m) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  for (auto& v : x_values) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(matrix, n, k, 64, 4);
  auto scales_rt = round_trip(stream, host.scales, float16);
  auto biases_rt = round_trip(stream, host.biases, float16);
  HostQuantizedWeights rounded = host;
  rounded.scales = scales_rt;
  rounded.biases = biases_rt;
  auto expected = host_quantized_matmul(rounded, x_values, m, n, k, 64, 4);

  array x(x_values.begin(), Shape{m, k}, float16);
  array w_words(host.words.begin(), Shape{n, k / 8}, uint32);
  array scales(scales_rt.begin(), Shape{n, k / 64}, float16);
  array biases(biases_rt.begin(), Shape{n, k / 64}, float16);
  array out = quantized_matmul(
      x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
  std::string error = evaluation_error(out);
  // Capability-gated NAX f16 admission: qmm_prefill_nax_f16_default_part
  // returns true for every device name when the env is unset, so profiles
  // outside the historical {G17C, RADV GFX1201} allowlist newly reach
  // use_qmm_nax_f16 and hit its require_backed refusal on software
  // Vulkan. Historically-admitted profiles keep the expectations below
  // because their dispatch is unchanged. Mirrors the arm's
  // capability-variable clauses; the fixed-input clauses (f16 affine
  // q4 g64, m=64, k=128, transposed, rb on) hold for every profile in
  // this case, as does the binding-limit floor.
  const auto& c = caps();
  const bool nax_f16_newly_admitted =
      c.device_name.find("G17C") == std::string::npos &&
      c.device_name.find("RADV GFX1201") == std::string::npos;
  const auto& nax_f16_hw = hw();
  const bool nax_f16_backed =
      nax_f16_hw.storage_buffer_16bit_access &&
      nax_f16_hw.shader_float16 && nax_f16_hw.vulkan_memory_model &&
      omarchy::cooperative_matrix_advertises(
          nax_f16_hw.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
      (nax_f16_hw.subgroup_size == 32u ||
       nax_f16_hw.subgroup_size_32_admitted_max_wg >= 128u) &&
      nax_f16_hw.max_compute_work_group_invocations >= 128u &&
      nax_f16_hw.max_compute_work_group_size[0] >= 128u &&
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u <=
          nax_f16_hw.max_compute_shared_memory_size;
  if (nax_f16_newly_admitted && c.storage_buffer_16bit_access &&
      c.shader_float16 && c.vulkan_memory_model &&
      omarchy::cooperative_matrix_advertises(
          c.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
      (c.subgroup_size == 32u ||
       c.subgroup_size_32_admitted_max_wg >= 128u) &&
      c.max_compute_work_group_invocations >= 128u &&
      c.max_compute_work_group_size[0] >= 128u &&
      (64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u <=
          c.max_compute_shared_memory_size &&
      !nax_f16_backed) {
    expect_simulated_refusal(
        error, "QmmPrefillCoopmat16NaxF16",
        "cooperative_matrix_fp16_16x16x16+subgroup_size==32||pin32_wg>=128");
    return;
  }
  if (f16_coopmat_claim && !coopmat_backed()) {
    std::cout << "[capsim q4-prefill] profile=" << g_profile
              << " -> named refusal\n";
    expect_simulated_refusal(error, "QmmPrefillCoopmatF16");
    return;
  }
  REQUIRE(error.empty());
  // f32 accumulation of f16-storage operands against an f64 host
  // reference: the shared qmm envelope (small operands, k=128).
  expect_close(readback_f32(stream, out), expected, 5e-2, 1e-3);
  std::cout << "[capsim q4-prefill] profile=" << g_profile << " -> "
            << (f16_coopmat_claim ? "QmmPrefillCoopmatF16" : "QmmTileRbF16")
            << " (backed=" << coopmat_backed() << ")\n";
}

// bf16 4-bit group-64 prefill under the profile: a cooperative-matrix
// kernel where that route is reachable (fp32 8x8x8 claim, subgroup 32,
// 4 KiB staging shared memory), otherwise the bf16 scalar-FMA build, a
// device with the matrix extension but another subgroup size included;
// with MLX_OMARCHY_QMM_TILE_RB=0 the original tile kernel. Every arm against the f64 host reference in the shared
// qmm envelope.
TEST_CASE("bf16 q4 g64 prefill routes per the profile") {
  if (!compute_available()) {
    return;
  }
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // no-16bit-storage: no bf16 tensor can be built or dispatched.
    std::cout << "[capsim bf16-q4-prefill] profile=" << g_profile
              << " drops the 16-bit path; not runnable\n";
    return;
  }
  Stream stream = gpu_stream();
  const bool coopmat_reachable = c.cooperative_matrix_f32_8 &&
      c.subgroup_size == 32u &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          c.max_compute_shared_memory_size;
  constexpr int m = 64;
  constexpr int k = 128;
  constexpr int n = 32;
  std::mt19937 gen(12);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  std::vector<float> x_values(static_cast<size_t>(m) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  for (auto& v : x_values) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(matrix, n, k, 64, 4);
  HostQuantizedWeights rounded = host;
  rounded.scales = round_trip(stream, host.scales, bfloat16);
  rounded.biases = round_trip(stream, host.biases, bfloat16);
  auto x_rt = round_trip(stream, x_values, bfloat16);
  auto expected = host_quantized_matmul(rounded, x_rt, m, n, k, 64, 4);
  array x(x_rt.begin(), Shape{m, k}, bfloat16);
  array w_words(host.words.begin(), Shape{n, k / 8}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / 64}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / 64}, bfloat16);
  for (const char* rb : {static_cast<const char*>(nullptr), "0"}) {
    if (rb) {
      setenv("MLX_OMARCHY_QMM_TILE_RB", rb, 1);
      omarchy::env_note_eval();
    } else {
      unsetenv("MLX_OMARCHY_QMM_TILE_RB");
      omarchy::env_note_eval();
    }
    array out = quantized_matmul(
        x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
    std::string error = evaluation_error(out);
    // NAX 16x16x16 bf16 arm (dispatch's use_qmm_nax_bf16 mirror —
    // primitives.cpp dispatches it ahead of BOTH the fp32 coopmat route
    // and the CMAT16 twins, so on a capability-admitted 32-lane part it
    // is the pick even where coopmat_reachable also holds): bf16
    // operands end to end, native-32 subgroup or a >=128-lane pin-32
    // admission, the bf16 16x16x16 subgroup shape advertised, m above
    // the device's NAX floor (qmm_prefill_nax_min_m), k % 32 and
    // k % group_size, the 12,288 B staging budget, 16-bit storage
    // access, and the per-part switch (qmm_prefill_nax_bf16_default_part
    // — a capability gate, not a name list). The m=64/k=128/gs=64 cell
    // clears every clause it does not discriminate on.
    const char* nax_env = omarchy::env_str("MLX_OMARCHY_QMM_NAX_BF16");
    const bool nax_bf16_arm = !rb &&
        !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
        ((nax_env == nullptr &&
          omarchy::qmm_prefill_nax_bf16_default_part(c.device_name)) ||
         (nax_env != nullptr && nax_env[0] != '\0' &&
          nax_env[0] != '0')) &&
        c.storage_buffer_16bit_access &&
        c.cooperative_matrix_bf16 &&
        omarchy::cooperative_matrix_advertises(
            c.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
        (c.subgroup_size == 32u ||
         c.subgroup_size_32_admitted_max_wg >= 128u) &&
        ((64u * 32u + 32u * 64u) * 2u + 4u * 16u * 16u * 4u) <=
            c.max_compute_shared_memory_size &&
        m >= omarchy::qmm_prefill_nax_min_m_requested(c.device_name) &&
        k % 32 == 0 && k % 64 == 0;
    const bool coopmat_arm = coopmat_reachable && !rb && !nax_bf16_arm;
    if (coopmat_arm && !coopmat_backed()) {
      expect_simulated_refusal(error, "QmmPrefillCoopmatBF16");
      continue;
    }
    // 16x16x16 fp16-operand twin (dispatch's coopmat16_f16x_reachable
    // mirror plus the arm's matrix_m >= cmat16_min_m clause): the q4 g64
    // transposed cell here is exactly that route's shape, so on a device
    // advertising it - and above its per-device floor - the claim lands
    // ahead of BOTH the wave64 bf16 arm and the FMA arm (the arm order
    // measured ahead on RX 9070, see
    // receipts/2026-12-10-w9d-cmat16-min-m-radv-gfx1201.md). The tile
    // builds stage through 32-lane subgroups: native-32 runs unpinned,
    // native-64 gets the requiredSubgroupSize=32 pin, other parts need
    // the pin admitted for the 128-lane tile at minimum.
    const uint32_t cmat16_min_m =
        omarchy::qmm_cmat16_min_m_requested(c.device_name);
    const bool cmat16_subgroup_ok =
        c.subgroup_size == 32u || c.subgroup_size == 64u ||
        c.subgroup_size_32_admitted_max_wg >= 128u;
    // This route stages BF16 inputs as FP16; it needs the FP16 shape, not native BF16.
    const bool coopmat16_arm = !rb && !coopmat_reachable && !nax_bf16_arm &&
        !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
        omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16") == nullptr &&
        omarchy::cooperative_matrix_advertises(
            c.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
        cmat16_subgroup_ok &&
        (16u * 32u * 2u + 16u * 16u * 4u) <=
            c.max_compute_shared_memory_size &&
        m >= static_cast<int>(cmat16_min_m);
    if (coopmat16_arm &&
        !(omarchy::cooperative_matrix_advertises(
              hw().cooperative_matrix_shapes,
              omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
          (hw().subgroup_size == 32u ||
              hw().subgroup_size_32_admitted_max_wg >= 64u))) {
      expect_simulated_refusal(
          error, "QmmPrefillCoopmat16BF16",
          "cooperative_matrix_fp16_16x16x16+subgroup_size==32||pin32_wg>=64");
      continue;
    }
    // 16x16x16 bf16-operand twin, wave64 (dispatch's RADV-route mirror,
    // which sits BEHIND the f16x arm since the RX 9070 measurements):
    // subgroup_size == 64 or an admitted pin-64, the bf16 16x16x16
    // subgroup shape advertised, and whole-tile alignment
    // (matrix_m % 16 == 0 && matrix_k % 64 == 0). The m=64/k=128 cell
    // satisfies the %16/%64 alignment, so only the capability clauses
    // discriminate.
    const bool coopmat16_wave64_arm = !rb && !coopmat_reachable &&
        !nax_bf16_arm && !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
        omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16") == nullptr &&
        (m % 16 == 0) && (k % 64 == 0) &&
        (c.subgroup_size == 64u || c.subgroup_size_64_admitted) &&
        omarchy::cooperative_matrix_advertises(
            c.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
        (16u * 32u * 2u + 16u * 16u * 4u) <=
            c.max_compute_shared_memory_size;
    if (coopmat16_wave64_arm &&
        !(omarchy::cooperative_matrix_advertises(
              hw().cooperative_matrix_shapes,
              omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
          (hw().subgroup_size == 64u ||
              hw().subgroup_size_64_admitted))) {
      expect_simulated_refusal(
          error, "QmmPrefillCoopmatBF16x16",
          "cooperative_matrix_bf16_16x16x16_wave64");
      continue;
    }
    // V2 build pick (use_qmm_v2 mirror): enabled unless
    // MLX_OMARCHY_NAX_V2=0, a 256-lane workgroup budget, 26,624 B of
    // staging, and buffer alignment this cell satisfies by construction.
    const char* nax_v2_env = omarchy::env_str("MLX_OMARCHY_NAX_V2");
    const bool nax_v2_arm =
        (nax_v2_env == nullptr || nax_v2_env[0] != '0') &&
        (c.subgroup_size == 32u ||
         c.subgroup_size_32_admitted_max_wg >= 256u) &&
        c.max_compute_work_group_invocations >= 256u &&
        c.max_compute_work_group_size[0] >= 256u &&
        c.max_compute_shared_memory_size >= 26624u;
    if (nax_bf16_arm &&
        !(hw().cooperative_matrix_bf16 &&
          omarchy::cooperative_matrix_advertises(
              hw().cooperative_matrix_shapes,
              omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
          (hw().subgroup_size == 32u ||
              hw().subgroup_size_32_admitted_max_wg >= 128u))) {
      expect_simulated_refusal(
          error, "QmmPrefillCoopmat16NaxBF16",
          "cooperative_matrix_bf16_16x16x16+subgroup_size==32||pin32_wg>=128");
      continue;
    }
    if (nax_bf16_arm && nax_v2_arm &&
        !(hw().cooperative_matrix_bf16 &&
          omarchy::cooperative_matrix_advertises(
              hw().cooperative_matrix_shapes,
              omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
          (hw().subgroup_size == 32u ||
              hw().subgroup_size_32_admitted_max_wg >= 256u) &&
          hw().max_compute_work_group_invocations >= 256u &&
          hw().max_compute_work_group_size[0] >= 256u &&
          hw().max_compute_shared_memory_size >= 26624u)) {
      expect_simulated_refusal(
          error, "QmmPrefillCoopmat16NaxV2BF16",
          "cooperative_matrix_bf16_16x16x16+subgroup_size==32||pin32_wg>=256+max_wg>=256");
      continue;
    }
    REQUIRE_MESSAGE(error.empty(), error);
    omarchy::get_command_encoder(stream).synchronize();
    const int64_t kernel =
        omarchy::trace::counters().last_dispatched_kernel.load();
    INFO("rb=", rb ? rb : "unset", " coopmat_reachable=", coopmat_reachable);
    const auto id = [](omarchy::ComputeKernel k) {
      return static_cast<int64_t>(k);
    };
    if (rb) {
      CHECK_EQ(kernel, id(omarchy::ComputeKernel::QmmTileBF16));
    } else if (nax_bf16_arm) {
      // The NAX arm precedes the fp32 coopmat arm in dispatch order, so
      // it wins even where coopmat_reachable also holds (m5-g17c). The
      // K64/PIPE builds are env opt-ins and RADV is part-gated, so under
      // a clean env the pick reduces to M64 vs M128 by the device's
      // qmm_prefill_q4_tile_m64_part crossover.
      CHECK_EQ(
          kernel,
          id(!nax_v2_arm
                 ? omarchy::ComputeKernel::QmmPrefillCoopmat16NaxBF16
             : omarchy::qmm_prefill_q4_tile_m64_part(
                   c.device_name, static_cast<size_t>(m))
                 ? omarchy::ComputeKernel::
                       QmmPrefillQ4Coopmat16NaxV2M64K32BF16
             : c.shader_int16 &&
                     omarchy::qmm_prefill_q4_nax_v2_radv_default_part(
                         c.device_name)
                 ? omarchy::ComputeKernel::
                       QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16
                 : omarchy::ComputeKernel::
                       QmmPrefillQ4Coopmat16NaxV2M128K32BF16));
    } else if (coopmat_reachable) {
      // One of the cooperative-matrix bf16 prefill kernels (the tile-row
      // and direct-load variants are picked by shape); never the FMA or
      // tile arm.
      CHECK_NE(kernel, id(omarchy::ComputeKernel::QmmPrefillFmaBF16));
      CHECK_NE(kernel, id(omarchy::ComputeKernel::QmmPrefillFmaPreciseBF16));
      CHECK_NE(kernel, id(omarchy::ComputeKernel::QmmTileBF16));
    } else {
      CHECK_EQ(
          kernel,
          id(coopmat16_arm
                 ? omarchy::ComputeKernel::QmmPrefillCoopmat16BF16
             : coopmat16_wave64_arm
                 ? omarchy::ComputeKernel::QmmPrefillCoopmatBF16x16
                 : omarchy::ComputeKernel::QmmPrefillFmaBF16));
    }
    // The tile kernel's derived bound (matmul family qmm tile case): k-step
    // f32 rounding plus one bf16 storage rounding of the output.
    auto got = readback_f32(stream, out);
    REQUIRE_EQ(got.size(), expected.size());
    double out_max = 0.0;
    double max_diff = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      REQUIRE(std::isfinite(got[i]));
      out_max = std::max(out_max, std::fabs(static_cast<double>(got[i])));
      max_diff = std::max(
          max_diff, std::fabs(static_cast<double>(got[i]) - expected[i]));
    }
    const double m_bound = std::max(out_max * 2.0, 1.0);
    const double bound = (3.0 * k + 1.0) * m_bound * std::ldexp(1.0, -23) +
        m_bound * std::ldexp(1.0, -8);
    CHECK(max_diff <= bound);
    std::cout << "[capsim bf16-q4-prefill] profile=" << g_profile
              << " rb=" << (rb ? rb : "unset") << " kernel=" << kernel
              << " max_diff=" << max_diff << " bound=" << bound << "\n";
  }
  unsetenv("MLX_OMARCHY_QMM_TILE_RB");
  omarchy::env_note_eval();
}

// Small-m arm of the scalar-FMA bf16 prefill (qmm_fma.comp -DROWS=8,
// MLX_OMARCHY_QMM_FMA_R8_MAX_M): where the FMA route is the profile's pick
// a matrix_m <= 32 dispatches the 32-row workgroup build instead of the
// 64-row one, the env off-switch restores the shipped pick, and both
// builds return bit-identical outputs (the per-output ascending-k chain
// does not depend on ROWS). The J616s receipt shape behind G401's audit
// is m=23, where the 64-row tile pays 41 dead rows per workgroup.
TEST_CASE("bf16 q4 g64 small-m prefill takes the 32-row FMA arm") {
  if (!compute_available()) {
    return;
  }
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // no-16bit-storage: no bf16 tensor can be built or dispatched.
    std::cout << "[capsim fma-smallm] profile=" << g_profile
              << " drops the 16-bit path; not runnable\n";
    return;
  }
  Stream stream = gpu_stream();
  const bool coopmat_reachable = c.cooperative_matrix_f32_8 &&
      c.subgroup_size == 32u &&
      (32u * 16u + 16u * 32u) * sizeof(float) <=
          c.max_compute_shared_memory_size;
  // Both dispatched cells (m=23, m=33) sit below every cmat16_min_m
  // floor and are not 16-row aligned, so neither coopmat16 arm can take
  // them; the gates mirror the dispatch arms for completeness.
  const uint32_t cmat16_min_m =
      omarchy::qmm_cmat16_min_m_requested(c.device_name);
  const bool cmat16_subgroup_ok =
      c.subgroup_size == 32u || c.subgroup_size == 64u ||
      c.subgroup_size_32_admitted_max_wg >= 128u;
  const bool coopmat16_arm = !coopmat_reachable &&
      !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16") == nullptr &&
      omarchy::cooperative_matrix_advertises(
          c.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat_shape_f16x16()) &&
      cmat16_subgroup_ok &&
      (16u * 32u * 2u + 16u * 16u * 4u) <=
          c.max_compute_shared_memory_size &&
      (23 >= static_cast<int>(cmat16_min_m) ||
       33 >= static_cast<int>(cmat16_min_m));
  const bool coopmat16_wave64_arm = !coopmat_reachable &&
      !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      omarchy::env_str("MLX_OMARCHY_NO_COOPMAT16") == nullptr &&
      ((23 % 16 == 0) || (33 % 16 == 0)) &&
      (c.subgroup_size == 64u || c.subgroup_size_64_admitted) &&
      omarchy::cooperative_matrix_advertises(
          c.cooperative_matrix_shapes,
          omarchy::qmm_prefill_coopmat16_bf16_shape()) &&
      (16u * 32u * 2u + 16u * 16u * 4u) <=
          c.max_compute_shared_memory_size;
  if (coopmat_reachable || coopmat16_arm || coopmat16_wave64_arm) {
    skip("profile reaches a cooperative-matrix prefill arm; FMA not picked");
    return;
  }
  constexpr int k = 128;
  constexpr int n = 32;
  std::mt19937 gen(12);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(static_cast<size_t>(n) * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(matrix, n, k, 64, 4);
  HostQuantizedWeights rounded = host;
  rounded.scales = round_trip(stream, host.scales, bfloat16);
  rounded.biases = round_trip(stream, host.biases, bfloat16);
  array w_words(host.words.begin(), Shape{n, k / 8}, uint32);
  array scales(rounded.scales.begin(), Shape{n, k / 64}, bfloat16);
  array biases(rounded.biases.begin(), Shape{n, k / 64}, bfloat16);
  const auto id = [](omarchy::ComputeKernel k_) {
    return static_cast<int64_t>(k_);
  };
  // m=23 (the J616s receipt prompt): default cap takes the 32-row build.
  {
    constexpr int m = 23;
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    auto x_rt = round_trip(stream, x_values, bfloat16);
    array x(x_rt.begin(), Shape{m, k}, bfloat16);
    unsetenv("MLX_OMARCHY_QMM_FMA_R8_MAX_M");
    omarchy::env_note_eval();
    unsetenv("MLX_OMARCHY_QMM_FMA_R4_MAX_M");
    omarchy::env_note_eval();
    // RADV GFX1201's shipped small-m pick is the 16-row Rows4 build
    // (receipts/2026-12-10-w7y-prefill-rows4-radv-gfx1201.md); other
    // profiles keep Rows8.
    const bool radv_smallm =
        c.device_name.find("RADV GFX1201") != std::string::npos;
    array out_small = quantized_matmul(
        x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
    std::string error = evaluation_error(out_small);
    REQUIRE_MESSAGE(error.empty(), error);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        id(radv_smallm ? omarchy::ComputeKernel::QmmPrefillFmaRows4BF16
                       : omarchy::ComputeKernel::QmmPrefillFmaRows8BF16));
    if (radv_smallm) {
      // R4 off-switch restores the Rows8 pick.
      setenv("MLX_OMARCHY_QMM_FMA_R4_MAX_M", "0", 1);
      omarchy::env_note_eval();
      array out_rows8 = quantized_matmul(
          x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
      error = evaluation_error(out_rows8);
      REQUIRE_MESSAGE(error.empty(), error);
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_EQ(
          omarchy::trace::counters().last_dispatched_kernel.load(),
          id(omarchy::ComputeKernel::QmmPrefillFmaRows8BF16));
    }
    // Env off-switch restores the shipped 64-row pick.
    setenv("MLX_OMARCHY_QMM_FMA_R4_MAX_M", "0", 1);
    omarchy::env_note_eval();
    setenv("MLX_OMARCHY_QMM_FMA_R8_MAX_M", "0", 1);
    omarchy::env_note_eval();
    array out_shipped = quantized_matmul(
        x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
    error = evaluation_error(out_shipped);
    REQUIRE_MESSAGE(error.empty(), error);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        id(omarchy::ComputeKernel::QmmPrefillFmaBF16));
    unsetenv("MLX_OMARCHY_QMM_FMA_R4_MAX_M");
    omarchy::env_note_eval();
    unsetenv("MLX_OMARCHY_QMM_FMA_R8_MAX_M");
    omarchy::env_note_eval();
    // bf16 values widen to f32 exactly, so element equality here is the
    // two builds' outputs bit for bit.
    auto got_small = readback_f32(stream, out_small);
    auto got_shipped = readback_f32(stream, out_shipped);
    REQUIRE_EQ(got_small.size(), got_shipped.size());
    for (size_t i = 0; i < got_small.size(); ++i) {
      CHECK_EQ(got_small[i], got_shipped[i]);
    }
  }
  // m=33 sits past the default cap: the shipped 64-row pick stays.
  {
    constexpr int m = 33;
    std::vector<float> x_values(static_cast<size_t>(m) * k);
    for (auto& v : x_values) {
      v = dist(gen);
    }
    auto x_rt = round_trip(stream, x_values, bfloat16);
    array x(x_rt.begin(), Shape{m, k}, bfloat16);
    array out = quantized_matmul(
        x, w_words, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
    std::string error = evaluation_error(out);
    REQUIRE_MESSAGE(error.empty(), error);
    omarchy::get_command_encoder(stream).synchronize();
    CHECK_EQ(
        omarchy::trace::counters().last_dispatched_kernel.load(),
        id(omarchy::ComputeKernel::QmmPrefillFmaBF16));
  }
  unsetenv("MLX_OMARCHY_QMM_FMA_R4_MAX_M");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_QMM_FMA_R8_MAX_M");
  omarchy::env_note_eval();
}

TEST_CASE("sdpa decode routes per the profile") {
  if (!compute_available() || !float16_available()) {
    return;
  }
  Stream stream = gpu_stream();

  constexpr int heads = 2;
  constexpr int kv_heads = 2;
  constexpr int keys = 64;
  constexpr int width = 64;
  const auto e = expectations(static_cast<uint32_t>(keys));
  std::mt19937 gen(13);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> q_values(heads * width);
  std::vector<float> k_values(kv_heads * keys * width);
  std::vector<float> v_values(kv_heads * keys * width);
  for (auto& v : q_values) {
    v = dist(gen);
  }
  for (auto& v : k_values) {
    v = dist(gen);
  }
  for (auto& v : v_values) {
    v = dist(gen);
  }
  array q = astype(
      array(q_values.begin(), Shape{1, heads, 1, width}, float32),
      float16,
      stream);
  array k = astype(
      array(k_values.begin(), Shape{1, kv_heads, keys, width}, float32),
      float16,
      stream);
  array v = astype(
      array(v_values.begin(), Shape{1, kv_heads, keys, width}, float32),
      float16,
      stream);

  // f64 host reference over the f16-rounded inputs.
  auto q_rt = round_trip(stream, q_values, float16);
  auto k_rt = round_trip(stream, k_values, float16);
  auto v_rt = round_trip(stream, v_values, float16);
  const double scale = 1.0 / std::sqrt(static_cast<double>(width));
  std::vector<float> expected(static_cast<size_t>(heads) * width, 0.0f);
  for (int h = 0; h < heads; ++h) {
    int kvh = h / (heads / kv_heads);
    std::vector<double> scores(keys);
    double max_score = -1e30;
    for (int t = 0; t < keys; ++t) {
      double acc = 0.0;
      for (int d = 0; d < width; ++d) {
        acc += static_cast<double>(q_rt[h * width + d]) *
            static_cast<double>(
                k_rt[((size_t)kvh * keys + t) * width + d]);
      }
      scores[t] = acc * scale;
      max_score = std::max(max_score, scores[t]);
    }
    double denom = 0.0;
    for (int t = 0; t < keys; ++t) {
      scores[t] = std::exp(scores[t] - max_score);
      denom += scores[t];
    }
    for (int d = 0; d < width; ++d) {
      double acc = 0.0;
      for (int t = 0; t < keys; ++t) {
        acc += scores[t] *
            static_cast<double>(v_rt[((size_t)kvh * keys + t) * width + d]);
      }
      expected[h * width + d] = static_cast<float>(acc / denom);
    }
  }

  setenv("MLX_OMARCHY_SDPA_DECODE_NATIVE", "1", 1);
  omarchy::env_note_eval();
  array output = fast::scaled_dot_product_attention(
      q, k, v, 1.0f / std::sqrt(float(width)), -1, "", {}, std::nullopt, false,
      stream);
  std::string error = evaluation_error(output);
  const bool backed = sdpa_native_backed(static_cast<uint32_t>(keys));
  if (e.sdpa_native_gate && !backed) {
    unsetenv("MLX_OMARCHY_SDPA_DECODE_NATIVE");
    omarchy::env_note_eval();
    std::cout << "[capsim sdpa] profile=" << g_profile
              << " -> named refusal\n";
    expect_simulated_refusal(
        error, "SdpaDecodeNativeF16", "subgroup32_basic_arithmetic_shuffle");
    return;
  }
  REQUIRE(error.empty());
  // f16 storage end to end against an f64 reference: generous
  // envelope, tuned by the score f16 rounding (2^-8 relative).
  expect_close(readback_f32(stream, output), expected, 0.08, 0.02);
  unsetenv("MLX_OMARCHY_SDPA_DECODE_NATIVE");
  omarchy::env_note_eval();
  std::cout << "[capsim sdpa] profile=" << g_profile << " -> "
            << (e.sdpa_native_gate ? "SdpaDecodeNativeF16"
                                   : "composed f16 SDPA")
            << " (backed=" << backed << ")\n";
}

// The composition-exact bf16 decode SDPA arm (sdpa_decode_native.comp
// -DBF16_IO, 256 lanes) is admitted on a device whose workgroup limits
// reach 256 invocations and 256 in x and whose shared memory holds the
// arm's (width + 7168 + 256)-float stream; anything less composes. Under
// every profile, each leg (one query token; batch 2; four causal query
// rows; a 7100-key cache near the 7168-key stream limit) must dispatch
// the arm exactly when that gate holds and store the composition's bits
// either way. The split-K route is held off so the leg sees this gate
// alone; f16 keeps its own case above.
TEST_CASE("bf16 decode sdpa arm routes per the workgroup and shared-memory gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // the legs cast f32 activations to bf16 on the GPU stream
    std::cout << "[capsim bf16-sdpa] profile=" << g_profile
              << " no 16-bit storage, composed route only\n";
    return;
  }
  if (expectations().coopmat_claim && !coopmat_backed()) {
    // The composition this case compares against runs its score matmuls on
    // the cooperative matrix the profile claims; without it in the runtime
    // hardware that arm refuses by contract (the named refusals above), so
    // the bit comparison has no second side on this device.
    std::cout << "[capsim bf16-sdpa] profile=" << g_profile
              << " claims a cooperative matrix the hardware lacks; the"
              << " composed comparison arm refuses by contract\n";
    return;
  }
  constexpr int width = 128;
  const size_t shared_needed = (width + 7168 + 256) * sizeof(float);
  const bool arm_ready = c.max_compute_work_group_invocations >= 256u &&
      c.max_compute_work_group_size[0] >= 256u &&
      c.max_compute_shared_memory_size >= shared_needed &&
      omarchy::sdpa_decode_bf16_fused_part(c.device_name);
  // The rows arm engages only where the composed q_len>1 route picks the
  // f32-score chain (the MatmulF32CoopmatQk/PvBF16 attention builds);
  // where cooperative_matrix_f32_8 is absent or SDPA_BF16_FAST is set the
  // composed route keeps bf16 intermediates and the arm stays off.
  const bool rows_arm_ready =
      arm_ready && c.cooperative_matrix_f32_8 && c.subgroup_size == 32u &&
      !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT") &&
      !omarchy::sdpa_bf16_fast_enabled(
          omarchy::env_str("MLX_OMARCHY_SDPA_BF16_FAST"),
          c.cooperative_matrix_f32_8 && c.subgroup_size == 32u &&
              !omarchy::env_flag("MLX_OMARCHY_NO_COOPMAT"),
          true);
  setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", "0", 1);
  omarchy::env_note_eval();
  // The online-sg32 route must be held off the same way: it preempts the
  // native arm on any part whose sdpa_online_max_keys covers the leg
  // (G13C/G13G 2304, G14C 8448, G16G/G18G), and SDPA_DECODE_NATIVE=1 does
  // not veto it (only "0" does). On a device that can execute both arms
  // the leg otherwise dispatches the online kernel and the composed side
  // falls to a different association - wFK's real-hardware run measured
  // kernel 764 in place of 484 with a 1-word differ.
  setenv("MLX_OMARCHY_SDPA_ONLINE", "0", 1);
  omarchy::env_note_eval();
  struct Leg {
    const char* label;
    int batch, q_len, keys;
    bool causal;
    omarchy::ComputeKernel kernel;
  };
  const Leg legs[] = {
      {"decode", 1, 1, 300, false,
       omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd128},
      {"batch2", 2, 1, 300, false,
       omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd128},
      {"rows4", 1, 4, 300, true,
       omarchy::ComputeKernel::SdpaDecodeRowsBF16Hd128},
      {"keys7100", 1, 1, 7100, false,
       omarchy::ComputeKernel::SdpaDecodeNativeBF16Hd128},
  };
  for (const auto& leg : legs) {
    INFO("leg=", leg.label, " profile=", g_profile);
    constexpr int heads = 4;
    constexpr int kv_heads = 2;
    array q = astype(
        random::normal(Shape{leg.batch, heads, leg.q_len, width}, float32,
                       std::nullopt, stream),
        bfloat16, stream);
    array k = astype(
        random::normal(Shape{leg.batch, kv_heads, leg.keys, width}, float32,
                       std::nullopt, stream),
        bfloat16, stream);
    array v = astype(
        random::normal(Shape{leg.batch, kv_heads, leg.keys, width}, float32,
                       std::nullopt, stream),
        bfloat16, stream);
    eval({q, k, v});
    omarchy::get_command_encoder(stream).synchronize();
    auto attend = [&](const char* native) {
      setenv("MLX_OMARCHY_SDPA_DECODE_NATIVE", native, 1);
      omarchy::env_note_eval();
      array out = fast::scaled_dot_product_attention(
          q, k, v, 1.0f / std::sqrt(float(width)), -1, leg.causal ? "causal" : "",
          {}, std::nullopt, false, stream);
      std::string error = evaluation_error(out);
      REQUIRE_MESSAGE(error.empty(), error);
      omarchy::get_command_encoder(stream).synchronize();
      return std::make_pair(
          out, omarchy::trace::counters().last_dispatched_kernel.load());
    };
    auto [routed, kernel] = attend("1");
    auto [composed, composed_kernel] = attend("0");
    unsetenv("MLX_OMARCHY_SDPA_DECODE_NATIVE");
    omarchy::env_note_eval();
    const bool leg_arm_ready =
        leg.kernel == omarchy::ComputeKernel::SdpaDecodeRowsBF16Hd128
            ? rows_arm_ready
            : arm_ready;
    std::cout << "[capsim bf16-sdpa] profile=" << g_profile
              << " leg=" << leg.label << " arm_ready=" << leg_arm_ready
              << " kernel=" << kernel << "\n";
    if (leg_arm_ready) {
      CHECK_EQ(kernel, static_cast<int64_t>(leg.kernel));
    } else {
      CHECK_NE(kernel, static_cast<int64_t>(leg.kernel));
    }
    CHECK_NE(composed_kernel, static_cast<int64_t>(leg.kernel));
    auto a = readback_f32(stream, routed);
    auto b = readback_f32(stream, composed);
    REQUIRE_EQ(a.size(), b.size());
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t ab, bb;
      std::memcpy(&ab, &a[i], sizeof(ab));
      std::memcpy(&bb, &b[i], sizeof(bb));
      differ += ab != bb ? 1 : 0;
    }
    CHECK_EQ(differ, size_t{0});
  }
  unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_SDPA_ONLINE");
  omarchy::env_note_eval();
}


// One-dispatch subgroup decode SDPA (issue omarchy-mlx#985): the
// kernel's SPIR-V declares Int16 and StorageBuffer16BitAccess, so the
// host gate refuses on a part whose features drop either field - the
// no-16bit-storage profile drops both - and selects exactly the kernel
// where every clause holds. Forced on (MLX_OMARCHY_SDPA_ONEDISP=1) the
// call either dispatches SdpaDecodeOnedispBF16Hd128 or falls through to
// whatever the routes below pick; the kernel enum is the witness. An
// end-to-end decline run is unreachable by construction under
// no-16bit-storage: every bf16 op (input astype included) needs the same
// feature, so there the stamp assertions above carry the contract and
// this case verifies the engage side wherever the path exists.
TEST_CASE("one-dispatch decode sdpa follows the 16-bit storage gate") {
  if (!compute_available()) {
    return;
  }
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // See the header: no bf16 tensor can be built or dispatched here.
    std::cout << "[capsim onedisp] profile=" << g_profile
              << " drops the 16-bit path; engage leg not runnable\n";
    return;
  }
  Stream stream = gpu_stream();
  constexpr VkSubgroupFeatureFlags need =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  const bool gate_ready = c.subgroup_size == 32u &&
      c.max_compute_work_group_invocations >= 32u &&
      c.max_compute_work_group_size[0] >= 32u &&
      (c.subgroup_operations & need) == need;
  constexpr int heads = 32;
  constexpr int kv_heads = 8;
  constexpr int keys = 560;
  constexpr int width = 128;
  array q = astype(
      random::normal(Shape{1, heads, 1, width}, float32, std::nullopt,
                     stream),
      bfloat16, stream);
  array k = astype(
      random::normal(Shape{1, kv_heads, keys, width}, float32,
                     std::nullopt, stream),
      bfloat16, stream);
  array v = astype(
      random::normal(Shape{1, kv_heads, keys, width}, float32,
                     std::nullopt, stream),
      bfloat16, stream);
  eval({q, k, v});
  omarchy::get_command_encoder(stream).synchronize();
  setenv("MLX_OMARCHY_SDPA_ONEDISP", "1", 1);
  omarchy::env_note_eval();
  array out = fast::scaled_dot_product_attention(
      q, k, v, 1.0f / std::sqrt(float(width)), -1, "", {}, std::nullopt,
      false, stream);
  std::string error = evaluation_error(out);
  unsetenv("MLX_OMARCHY_SDPA_ONEDISP");
  omarchy::env_note_eval();
  REQUIRE_MESSAGE(error.empty(), error);
  omarchy::get_command_encoder(stream).synchronize();
  const int64_t kernel =
      omarchy::trace::counters().last_dispatched_kernel.load();
  std::cout << "[capsim onedisp] profile=" << g_profile
            << " gate_ready=" << gate_ready << " kernel=" << kernel
            << "\n";
  if (gate_ready) {
    CHECK_EQ(kernel,
             static_cast<int64_t>(
                 omarchy::ComputeKernel::SdpaDecodeOnedispBF16Hd128));
  } else {
    CHECK_NE(kernel,
             static_cast<int64_t>(
                 omarchy::ComputeKernel::SdpaDecodeOnedispBF16Hd128));
  }
}

// Split-p2 dynamic fold (issue DEC-26): the reduction tail folded exactly
// 8 subgroup partials, so 32/64-lane parts (4 or 2 subgroups) folded
// uninitialized shared partials into the denominator and the output. Under
// every profile the split route must match the composed route bit-for-bit
// - the fold is dynamic in gl_NumSubgroups now, so 16/32/64-lane parts
// cannot diverge.
TEST_CASE("split-p2 dynamic fold matches the composed route per profile") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // the legs cast f32 activations to bf16 on the GPU stream
    std::cout << "[capsim split-p2] profile=" << g_profile
              << " no 16-bit storage, composed route only\n";
    return;
  }
  const bool split_ready = c.subgroup_size >= 16u &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0 &&
      c.max_compute_work_group_size[0] >= 128u;
  constexpr int width = 128;
  constexpr int heads = 4;
  constexpr int kv_heads = 2;
  struct Leg {
    const char* label;
    int keys;
    bool causal;
  };
  const Leg legs[] = {
      {"ctx512", 512, false},
      {"ctx2048", 2048, true},
  };
  // The split kernels run one 32-lane subgroup per 128-lane workgroup
  // (kernel_subgroup32_workgroup), so a runtime device reporting a
  // different subgroup_size reaches them only through a legal
  // requiredSubgroupSize = 32 pin. On profiles whose selection never
  // engages the split arm the forced leg silently composes instead.
  const bool hw_split_backed = hw().subgroup_size == 32u ||
      hw().subgroup_size_32_admitted_max_wg >= 128u;
  for (const auto& leg : legs) {
    INFO("leg=", leg.label, " profile=", g_profile);
    array q = astype(
        random::normal(Shape{1, heads, 1, width}, float32, std::nullopt,
                       stream),
        bfloat16, stream);
    array k = astype(
        random::normal(Shape{1, kv_heads, leg.keys, width}, float32,
                       std::nullopt, stream),
        bfloat16, stream);
    array v = astype(
        random::normal(Shape{1, kv_heads, leg.keys, width}, float32,
                       std::nullopt, stream),
        bfloat16, stream);
    eval({q, k, v});
    omarchy::get_command_encoder(stream).synchronize();
    auto attend = [&](const char* split, std::string* error) {
      // The split="0" side is meant to read the composed route, but an
      // unset online pin lets the single-dispatch online arm preempt it
      // on every part whose sdpa_online_max_keys covers the leg (G13G
      // class: k_len <= 2304) - split="1" already counts as the explicit
      // split override that keeps the online arm off.
      setenv("MLX_OMARCHY_SDPA_ONLINE", "0", 1);
      omarchy::env_note_eval();
      setenv("MLX_OMARCHY_SDPA_DECODE_SPLIT", split, 1);
      omarchy::env_note_eval();
      array out = fast::scaled_dot_product_attention(
          q, k, v, 1.0f / std::sqrt(float(width)), -1, leg.causal ? "causal" : "",
          {}, std::nullopt, false, stream);
      *error = evaluation_error(out);
      omarchy::get_command_encoder(stream).synchronize();
      unsetenv("MLX_OMARCHY_SDPA_DECODE_SPLIT");
      omarchy::env_note_eval();
      unsetenv("MLX_OMARCHY_SDPA_ONLINE");
      omarchy::env_note_eval();
      return out;
    };
    std::string split_error;
    array split_out = attend("1", &split_error);
    if (!split_error.empty()) {
      // The only legal refusal is the unpinable subgroupSize = 32 in a
      // 128-lane workgroup on a runtime device that cannot back it; a
      // refusal on backing hardware, or any other error, is a bug.
      REQUIRE_MESSAGE(
          split_error.find("subgroupSize = 32") != std::string::npos,
          split_error);
      REQUIRE_MESSAGE(!hw_split_backed, split_error);
      std::cout << "[capsim split-p2] profile=" << g_profile
                << " leg=" << leg.label << " split pin unbacked (hw"
                << " subgroup_size " << hw().subgroup_size << ")\n";
      continue;
    }
    std::string composed_error;
    array composed_out = attend("0", &composed_error);
    REQUIRE_MESSAGE(composed_error.empty(), composed_error);
    auto a = readback_f32(stream, split_out);
    auto b = readback_f32(stream, composed_out);
    REQUIRE_EQ(a.size(), b.size());
    if (!split_ready) {
      // the profile cannot back the split route: the composed result is
      // what the split arm would defer to
      std::cout << "[capsim split-p2] profile=" << g_profile
                << " leg=" << leg.label << " split route not ready\n";
      continue;
    }
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t ab, bb;
      std::memcpy(&ab, &a[i], sizeof(ab));
      std::memcpy(&bb, &b[i], sizeof(bb));
      differ += ab != bb ? 1 : 0;
    }
    CHECK_EQ(differ, size_t{0});
  }
}

// The int8 routes stage tiles in shared memory above the 16 KiB Vulkan
// minimum: f32 coopmat 32,768 B, direct f32 coopmat 31,232 B, f32 FMA
// 19,584 B, gather f32 coopmat 31,360 B, gather 16x16x16 s8 coopmat
// 18,560 B, fused RHT quantizer 17,408 B. A profile that reports less must
// not get those pipelines; the RHT quantizer has no other route, so it
// refuses.
TEST_CASE("w8a8 int8 routes follow the shared-memory gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  if (expectations().coopmat_claim && !coopmat_backed()) {
    // the dense arm dispatches a cooperative-matrix pipeline the runtime
    // hardware lacks; it refuses by contract before any smem gate reads
    std::cout << "[capsim w8a8] profile=" << g_profile
              << " claims a cooperative matrix the hardware lacks; the"
              << " dense arm refuses by contract\n";
    return;
  }
  const uint32_t smem = caps().max_compute_shared_memory_size;
  auto last_kernel = [] {
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  constexpr int rows = 32, n = 64, k = 256, group = 128;
  std::vector<int8_t> x(rows * k, 3), w(4 * n * k, -2);
  std::vector<float> xs(rows * (k / group), 0.01f), ws(4 * n, 0.02f),
      bias(n, 0.0f);
  std::vector<uint32_t> idx(rows);
  for (int i = 0; i < rows; ++i) {
    idx[i] = static_cast<uint32_t>(i / 8);
  }

  array dense = fast::int8_matmul(
      array(x.data(), {rows, k}, int8),
      array(xs.data(), {rows, k / group}, float32),
      array(w.data(), {n, k}, int8),
      array(ws.data(), {n}, float32),
      array(bias.data(), {n}, float32), group, false, stream);
  REQUIRE(evaluation_error(dense).empty());
  const int64_t dense_kernel = last_kernel();
  std::cout << "[capsim w8a8] profile=" << g_profile << " smem=" << smem
            << " dense=" << dense_kernel;
  struct Gate {
    uint32_t bytes;
    omarchy::ComputeKernel kernel;
  };
  for (const Gate& g : {Gate{31232u, omarchy::ComputeKernel::Int8MatmulF32CoopDirectOp},
                        Gate{32768u, omarchy::ComputeKernel::Int8MatmulF32CoopOp},
                        Gate{19584u, omarchy::ComputeKernel::Int8MatmulF32FmaOp}}) {
    if (smem < g.bytes) {
      CHECK(dense_kernel != static_cast<int64_t>(g.kernel));
    }
  }

  array gathered = fast::gather_int8_matmul(
      array(x.data(), {rows, 1, k}, int8),
      array(xs.data(), {rows, 1, k / group}, float32),
      array(w.data(), {4, n, k}, int8),
      array(ws.data(), {4, n}, float32),
      array(idx.data(), {rows}, uint32), group, true, stream);
  REQUIRE(evaluation_error(gathered).empty());
  const int64_t gather_kernel = last_kernel();
  std::cout << " gather=" << gather_kernel;
  if (smem < 31360u) {
    CHECK(gather_kernel !=
          static_cast<int64_t>(omarchy::ComputeKernel::GatherInt8MatmulF32CoopOp));
  }
  if (smem < 18560u) {
    CHECK(gather_kernel !=
          static_cast<int64_t>(omarchy::ComputeKernel::GatherInt8MatmulS8Coop16Op));
  }

  // B=512 exercises the shared-memory RHT route (17,408 B s_buf + s_max).
  std::vector<float> act512(2 * 512, 0.5f);
  auto rht512 = fast::quantize_int8_act(
      array(act512.data(), {2, 512}, float32), 64, 512, true, stream);
  const std::string rht512_error = evaluation_error(rht512[0]);
  std::cout << " rht512_error=" << !rht512_error.empty();
  CHECK_EQ(rht512_error.empty(), smem >= 17408u);

  // B=64 routes to zero-shmem QuantizeInt8ActSgF32Op whenever the profile
  // claims subgroup32/pin32>=256 + basic/arith/shuffle + wg>=256, refusing
  // via capsim::require_backed when physical hardware cannot back it; profiles
  // without subgroup32 fall back to the 17,408 B shared-memory RHT route.
  const auto& c = caps();
  const auto& hw = omarchy::device().hardware_capabilities();
  constexpr uint32_t kQsgOps = VK_SUBGROUP_FEATURE_BASIC_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
  const bool qsg_claim =
      (omarchy::is_apple_driver_id(c.driver_id) ||
       c.vendor_id == omarchy::kAppleVendorId ||
       c.device_name.find("Apple ") != std::string::npos ||
       c.device_name.find("RADV") != std::string::npos) &&
      (c.subgroup_size == 32u || c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & kQsgOps) == kQsgOps &&
      c.max_compute_work_group_invocations >= 256u &&
      c.max_compute_work_group_size[0] >= 256u;
  const bool qsg_backed =
      (hw.subgroup_size == 32u ||
       hw.subgroup_size_32_admitted_max_wg >= 256u) &&
      (hw.subgroup_operations & kQsgOps) == kQsgOps &&
      hw.max_compute_work_group_invocations >= 256u &&
      hw.max_compute_work_group_size[0] >= 256u;
  std::vector<float> act(2 * 256, 0.5f);
  auto rht = fast::quantize_int8_act(
      array(act.data(), {2, 256}, float32), 64, 64, true, stream);
  const std::string rht_error = evaluation_error(rht[0]);
  std::cout << " rht64_qsg=" << qsg_claim << " backed=" << qsg_backed
            << " rht64_error=" << !rht_error.empty() << "\n";
  if (qsg_claim) {
    if (qsg_backed) {
      CHECK(rht_error.empty());
      CHECK_EQ(last_kernel(),
               static_cast<int64_t>(omarchy::ComputeKernel::QuantizeInt8ActSgF32Op));
    } else {
      CHECK(!rht_error.empty());
      CHECK(rht_error.find("QuantizeInt8ActSgOp") != std::string::npos);
    }
  } else {
    CHECK_EQ(rht_error.empty(), smem >= 17408u);
  }
}

// NormApple: the Apple row-reduction kernels may be selected only under
// subgroup_size == 32 + subgroup ARITHMETIC, and only at the measured
// (width, rows) shapes. Under every profile the result must be the
// composed chain bit-for-bit (shared reduction order), and a simulated
// gate claim the hardware cannot back refuses loudly at dispatch — that
// is the gate refusing on a non-Apple GPU by construction.
TEST_CASE("apple norm selection follows the subgroup gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // the norm weight and activations are cast to bf16 on the GPU stream
    std::cout << "[capsim apple-norm] profile=" << g_profile
              << " no 16-bit storage, composed route only\n";
    return;
  }
  const auto& h = hw();
  const bool claimed_ready =
      (c.subgroup_size == 32u || c.subgroup_size_32_wide_admitted ||
       c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  const bool hw_ready =
      (h.subgroup_size == 32u || h.subgroup_size_32_wide_admitted ||
       h.subgroup_size_32_admitted_max_wg >= 256u) &&
      (h.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

  auto lattice = [](size_t count, uint32_t seed) {
    std::vector<float> v(count);
    uint32_t s = seed;
    for (size_t i = 0; i < count; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = static_cast<float>(static_cast<double>(s % 20000u) / 10000.0) -
          1.0f;
    }
    return v;
  };

  if (claimed_ready && !hw_ready) {
    // Non-Apple device leg: the profile claims 32+ARITHMETIC the runtime
    // hardware cannot back; the dispatch site must refuse by name.
    auto x_data = lattice(9 * 2048, 71);
    array x = astype(
        array(x_data.data(), Shape{9, 2048}, float32), bfloat16, stream);
    array w = astype(
        array(lattice(2048, 72).data(), Shape{2048}, float32),
        bfloat16,
        stream);
    bool threw = false;
    try {
      array y = fast::rms_norm(x, w, 1e-6f, stream);
      eval(y);
    } catch (const std::exception& e) {
      threw = true;
      CHECK_MESSAGE(
          strstr(e.what(), "subgroup") != nullptr,
          "refusal names the axis: ",
          e.what());
    }
    REQUIRE(threw);
    return;
  }

  // Gate closed (subgroup-size-64, no-cooperative-matrix) or open
  // (m1 profiles on backed hardware): width 128 leaves the shared shape
  // guard (measured shape predicate; the rope-site gate does not reach
  // this standalone rms_norm dispatch), width 2048 rows 9 is selected
  // only when the gate is open. Either way the kill switch keeps the
  // same bits.
  for (int width : {128, 2048}) {
    auto x_data = lattice(9 * width, 73);
    auto w_data = lattice(width, 74);
    array x = astype(
        array(x_data.data(), Shape{9, width}, float32), bfloat16, stream);
    array w = astype(
        array(w_data.data(), Shape{width}, float32), bfloat16, stream);
    array on = fast::rms_norm(x, w, 1e-6f, stream);
    eval(on);
    setenv("MLX_OMARCHY_NORM_APPLE", "0", 1);
    omarchy::env_note_eval();
    array off = fast::rms_norm(x, w, 1e-6f, stream);
    eval(off);
    unsetenv("MLX_OMARCHY_NORM_APPLE");
    omarchy::env_note_eval();
    array on32 = astype(on, float32, stream);
    array off32 = astype(off, float32, stream);
    eval(on32);
    eval(off32);
    REQUIRE(on32.shape() == off32.shape());
    const float* po = on32.data<float>();
    const float* pf = off32.data<float>();
    double worst_bits = 0.0;
    double worst_val = 0.0;
    for (int r = 0; r < 9; ++r) {
      double sum = 0.0;
      for (int col = 0; col < width; ++col) {
        double xv = x_data[r * width + col];
        sum += xv * xv;
      }
      double invrs = 1.0 / std::sqrt(sum / width + 1e-6);
      for (int col = 0; col < width; ++col) {
        size_t i = size_t(r) * width + col;
        double want = x_data[i] * invrs * w_data[col];
        worst_bits = std::max(
            worst_bits,
            std::abs(static_cast<double>(po[i]) - static_cast<double>(pf[i])));
        worst_val = std::max(
            worst_val,
            std::abs(static_cast<double>(po[i]) - want));
      }
    }
    INFO("width ", width, " worst default-vs-off ", worst_bits);
    CHECK_EQ(worst_bits, 0.0);
    CHECK_MESSAGE(
        worst_val <= 5e-2,
        "width ",
        width,
        " worst vs host math ",
        worst_val);
  }
}

// Width 2560 (Qwen3-4B hidden size): forced on, the Apple register path serves
// decode row counts (<= 64) and the deployed kernel serves 65 rows; the
// width-2560 kill switch restores the deployed kernel; and the fused scaled and
// gated norms stay bit-identical to the composed chain at 2560, which holds
// only while every norm kernel reads the row in the same order.
TEST_CASE("apple norm width 2560 selection and fused-vs-composed bits") {
  if (!compute_available()) {
    return;
  }
  // A failing REQUIRE throws; the destructor restores the caller's value for later cases.
  struct ResetSwitch {
    const char* const kName = "MLX_OMARCHY_NORM_APPLE_2560";
    std::optional<std::string> saved;
    ResetSwitch() {
      if (const char* v = std::getenv(kName)) {
        saved = v;
      }
    }
    ~ResetSwitch() {
      if (saved) {
        setenv(kName, saved->c_str(), 1);
        omarchy::env_note_eval();
      } else {
        unsetenv(kName);
        omarchy::env_note_eval();
      }
    }
  } reset_switch;
  Stream stream = gpu_stream();
  const auto& c = caps();
  const auto& h = hw();
  const auto gate_open = [](const auto& p) {
    return p.subgroup_size == 32u &&
        (p.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  };
  if (!gate_open(c) || !gate_open(h)) {
    return;
  }
  const int width = 2560;
  const auto lattice = [](size_t count, uint32_t seed) {
    std::vector<float> v(count);
    uint32_t s = seed;
    for (size_t i = 0; i < count; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = static_cast<float>(static_cast<double>(s % 20000u) / 10000.0) -
          1.0f;
    }
    return v;
  };
  const auto bf16_of = [&](const std::vector<float>& data, Shape shape) {
    return astype(array(data.data(), shape, float32), bfloat16, stream);
  };
  const auto dispatched = [&](const array& y) {
    eval(y);
    omarchy::get_command_encoder(stream).synchronize();
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  const auto id = [](omarchy::ComputeKernel k) {
    return static_cast<int64_t>(k);
  };
  const auto worst_diff = [&](const array& a, const array& b) {
    array a32 = astype(a, float32, stream);
    array b32 = astype(b, float32, stream);
    eval(a32);
    eval(b32);
    REQUIRE(a32.shape() == b32.shape());
    double worst = 0.0;
    for (size_t i = 0; i < a32.size(); ++i) {
      worst = std::max(
          worst,
          std::abs(
              static_cast<double>(a32.data<float>()[i]) -
              static_cast<double>(b32.data<float>()[i])));
    }
    return worst;
  };
  const auto w_data = lattice(width, 82);
  array w = bf16_of(w_data, Shape{width});
  eval(w);

  setenv("MLX_OMARCHY_NORM_APPLE_2560", "1", 1);
  omarchy::env_note_eval();
  for (int rows : {1, 9, 64, 65}) {
    auto x_data = lattice(size_t(rows) * width, 81 + rows);
    array x = bf16_of(x_data, Shape{rows, width});
    array y = fast::rms_norm(x, w, 1e-6f, stream);
    const bool apple = rows <= 64;
    INFO("rows ", rows);
    CHECK_EQ(
        dispatched(y),
        id(apple ? omarchy::ComputeKernel::FastRmsNormAppleBF16
                 : omarchy::ComputeKernel::FastRmsNormBF16));
    array y32 = astype(y, float32, stream);
    eval(y32);
    double worst_val = 0.0;
    for (int r = 0; r < rows; ++r) {
      double sum = 0.0;
      for (int col = 0; col < width; ++col) {
        double xv = x_data[size_t(r) * width + col];
        sum += xv * xv;
      }
      double invrs = 1.0 / std::sqrt(sum / width + 1e-6);
      for (int col = 0; col < width; ++col) {
        size_t i = size_t(r) * width + col;
        worst_val = std::max(
            worst_val,
            std::abs(
                static_cast<double>(y32.data<float>()[i]) -
                x_data[i] * invrs * w_data[col]));
      }
    }
    CHECK_MESSAGE(
        worst_val <= 5e-2, "rows ", rows, " worst vs host math ", worst_val);
  }

  // Fused gated and scaled norms against the composed chain at 64 rows.
  const int rows = 64;
  array x = bf16_of(lattice(size_t(rows) * width, 91), Shape{rows, width});
  array z = bf16_of(lattice(size_t(rows) * width, 92), Shape{rows, width});
  array normed = fast::rms_norm(x, w, 1e-6f, stream);
  const float scale = 0.0883883f;
  array scaled_ref = multiply(
      normed, astype(array(scale), bfloat16, stream), stream);
  array scaled = fast::rms_norm_scaled(x, w, scale, 1e-6f, stream);
  CHECK_EQ(
      dispatched(scaled), id(omarchy::ComputeKernel::FastNormGatedAppleBF16));
  CHECK_EQ(worst_diff(scaled, scaled_ref), 0.0);
  array zf = astype(z, float32, stream);
  array gated_ref = astype(
      multiply(
          multiply(zf, sigmoid(zf, stream), stream),
          astype(normed, float32, stream),
          stream),
      bfloat16,
      stream);
  array gated = fast::rms_norm_gated(x, z, w, 1e-6f, stream);
  CHECK_EQ(
      dispatched(gated), id(omarchy::ComputeKernel::FastNormGatedOnlyAppleBF16));
  CHECK_EQ(worst_diff(gated, gated_ref), 0.0);

  // The width-2560 kill switch restores the deployed kernel everywhere.
  setenv("MLX_OMARCHY_NORM_APPLE_2560", "0", 1);
  omarchy::env_note_eval();
  array off = fast::rms_norm(x, w, 1e-6f, stream);
  CHECK_EQ(dispatched(off), id(omarchy::ComputeKernel::FastRmsNormBF16));
}

// Width 4096 (Qwen3-8B hidden size; measured on G16S): forced on, the Apple register path (sixteen values per lane) serves
// decode row counts (<= 64) and the deployed kernel serves 65 rows; the
// width-4096 kill switch restores the deployed kernel; and the fused scaled and
// gated norms stay bit-identical to the composed chain at 4096, which holds
// only while every norm kernel reads the row in the same order.
TEST_CASE("apple norm width 4096 selection and fused-vs-composed bits") {
  if (!compute_available()) {
    return;
  }
  // A failing REQUIRE throws; the destructor restores the caller's value for later cases.
  struct ResetSwitch {
    const char* const kName = "MLX_OMARCHY_NORM_APPLE_4096";
    std::optional<std::string> saved;
    ResetSwitch() {
      if (const char* v = std::getenv(kName)) {
        saved = v;
      }
    }
    ~ResetSwitch() {
      if (saved) {
        setenv(kName, saved->c_str(), 1);
        omarchy::env_note_eval();
      } else {
        unsetenv(kName);
        omarchy::env_note_eval();
      }
    }
  } reset_switch;
  Stream stream = gpu_stream();
  const auto& c = caps();
  const auto& h = hw();
  const auto gate_open = [](const auto& p) {
    return p.subgroup_size == 32u &&
        (p.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
  };
  if (!gate_open(c) || !gate_open(h)) {
    return;
  }
  const int width = 4096;
  const auto lattice = [](size_t count, uint32_t seed) {
    std::vector<float> v(count);
    uint32_t s = seed;
    for (size_t i = 0; i < count; ++i) {
      s = s * 1664525u + 1013904223u;
      v[i] = static_cast<float>(static_cast<double>(s % 20000u) / 10000.0) -
          1.0f;
    }
    return v;
  };
  const auto bf16_of = [&](const std::vector<float>& data, Shape shape) {
    return astype(array(data.data(), shape, float32), bfloat16, stream);
  };
  const auto dispatched = [&](const array& y) {
    eval(y);
    omarchy::get_command_encoder(stream).synchronize();
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  const auto id = [](omarchy::ComputeKernel k) {
    return static_cast<int64_t>(k);
  };
  const auto worst_diff = [&](const array& a, const array& b) {
    array a32 = astype(a, float32, stream);
    array b32 = astype(b, float32, stream);
    eval(a32);
    eval(b32);
    REQUIRE(a32.shape() == b32.shape());
    double worst = 0.0;
    for (size_t i = 0; i < a32.size(); ++i) {
      worst = std::max(
          worst,
          std::abs(
              static_cast<double>(a32.data<float>()[i]) -
              static_cast<double>(b32.data<float>()[i])));
    }
    return worst;
  };
  const auto w_data = lattice(width, 82);
  array w = bf16_of(w_data, Shape{width});
  eval(w);

  setenv("MLX_OMARCHY_NORM_APPLE_4096", "1", 1);
  omarchy::env_note_eval();
  for (int rows : {1, 9, 64, 65}) {
    auto x_data = lattice(size_t(rows) * width, 81 + rows);
    array x = bf16_of(x_data, Shape{rows, width});
    array y = fast::rms_norm(x, w, 1e-6f, stream);
    const bool apple = rows <= 64;
    INFO("rows ", rows);
    CHECK_EQ(
        dispatched(y),
        id(apple ? omarchy::ComputeKernel::FastRmsNormAppleBF16
                 : omarchy::ComputeKernel::FastRmsNormBF16));
    array y32 = astype(y, float32, stream);
    eval(y32);
    double worst_val = 0.0;
    for (int r = 0; r < rows; ++r) {
      double sum = 0.0;
      for (int col = 0; col < width; ++col) {
        double xv = x_data[size_t(r) * width + col];
        sum += xv * xv;
      }
      double invrs = 1.0 / std::sqrt(sum / width + 1e-6);
      for (int col = 0; col < width; ++col) {
        size_t i = size_t(r) * width + col;
        worst_val = std::max(
            worst_val,
            std::abs(
                static_cast<double>(y32.data<float>()[i]) -
                x_data[i] * invrs * w_data[col]));
      }
    }
    CHECK_MESSAGE(
        worst_val <= 5e-2, "rows ", rows, " worst vs host math ", worst_val);
  }

  // Fused gated and scaled norms against the composed chain at 64 rows.
  const int rows = 64;
  array x = bf16_of(lattice(size_t(rows) * width, 91), Shape{rows, width});
  array z = bf16_of(lattice(size_t(rows) * width, 92), Shape{rows, width});
  array normed = fast::rms_norm(x, w, 1e-6f, stream);
  const float scale = 0.0883883f;
  array scaled_ref = multiply(
      normed, astype(array(scale), bfloat16, stream), stream);
  array scaled = fast::rms_norm_scaled(x, w, scale, 1e-6f, stream);
  CHECK_EQ(
      dispatched(scaled), id(omarchy::ComputeKernel::FastNormGatedAppleBF16));
  CHECK_EQ(worst_diff(scaled, scaled_ref), 0.0);
  array zf = astype(z, float32, stream);
  array gated_ref = astype(
      multiply(
          multiply(zf, sigmoid(zf, stream), stream),
          astype(normed, float32, stream),
          stream),
      bfloat16,
      stream);
  array gated = fast::rms_norm_gated(x, z, w, 1e-6f, stream);
  CHECK_EQ(
      dispatched(gated), id(omarchy::ComputeKernel::FastNormGatedOnlyAppleBF16));
  CHECK_EQ(worst_diff(gated, gated_ref), 0.0);

  // The width-4096 kill switch restores the deployed kernel everywhere.
  setenv("MLX_OMARCHY_NORM_APPLE_4096", "0", 1);
  omarchy::env_note_eval();
  array off = fast::rms_norm(x, w, 1e-6f, stream);
  CHECK_EQ(dispatched(off), id(omarchy::ComputeKernel::FastRmsNormBF16));
}

// The fused KVarN K4V2 decode SDPA ships SUBGROUPS=8/16/32 builds
// (256/512/1024 lanes) selected by kvarn_sdpa_sg: the same fit
// predicate (kvarn_sdpa_sg_fit_part) backs the env pick and the
// use_fallback gate. The shader pins requiredSubgroupSize = 32, so a
// non-native-32 device admits a variant only inside the driver's
// pin32 workgroup bound. This case pins the admitted set under each
// profile so a variant the pipeline would refuse is never the pick.
TEST_CASE("kvarn k4v2 decode sdpa admits workgroup variants per the device bounds") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& c = caps();
  auto admits = [&](uint32_t sg) {
    return omarchy::kvarn_sdpa_sg_fit_part(c, sg);
  };
  const bool gated = fast::KvarnSdpaDecode::use_fallback(stream);
  std::cout << "[capsim kvarn-sdpa] profile=" << g_profile
            << " sg8=" << admits(8) << " sg16=" << admits(16)
            << " sg32=" << admits(32) << " use_fallback=" << gated
            << "\n";
  // Admission is order-closed downward: every variant costs strictly
  // more lanes and shared bytes than the previous one, so no profile
  // may admit a larger variant while refusing a smaller one.
  const bool closed_down = (admits(32) == 0u || admits(16) != 0u) &&
      (admits(16) == 0u || admits(8) != 0u);
  CHECK(closed_down);
  // Nothing admitted -> use_fallback must refuse, and a device with no
  // 16-bit storage can never route regardless of workgroup admission.
  if (admits(8) == 0) {
    CHECK(gated);
  }
  if (!c.storage_buffer_16bit_access) {
    CHECK(gated);
  }
  if (profile_is(kRadvPin32)) {
    // Native 64 with a 1024-lane pin32 bound: all three variants fit.
    CHECK_EQ(admits(8), 8u);
    CHECK_EQ(admits(16), 16u);
    CHECK_EQ(admits(32), 32u);
  }
  if (profile_is(kSubgroup64)) {
    // Native 64 without a pin32 bound: the pin is illegal, nothing
    // is admitted and the primitive must fall back.
    CHECK_EQ(admits(8), 0u);
    CHECK_EQ(admits(16), 0u);
    CHECK_EQ(admits(32), 0u);
    CHECK(gated);
  }
  if (profile_is(kWorkgroup256)) {
    // 256-lane ceiling: Sg16 and Sg32 refuse on the workgroup bound
    // alone. Sg8 fits it, so its admission follows the subgroup bound
    // this profile leaves at hardware truth: native 32 lanes, or a
    // pin32 admission covering 256 threads.
    const bool sub8 = c.subgroup_size == 32u ||
        c.subgroup_size_32_admitted_max_wg >= 256u;
    CHECK_EQ(admits(8), sub8 ? 8u : 0u);
    CHECK_EQ(admits(16), 0u);
    CHECK_EQ(admits(32), 0u);
  }
  if (profile_is(kWorkgroup128)) {
    CHECK_EQ(admits(8), 0u);
    CHECK(gated);
  }
  if (profile_is(kSmallSmem)) {
    // 16384 shared bytes: Sg8 (4192) and Sg16 (8384) fit, Sg32
    // (16768) does not.
    CHECK_EQ(admits(8), 8u);
    CHECK_EQ(admits(16), 16u);
    CHECK_EQ(admits(32), 0u);
  }
  if (profile_is(kNo16Bit)) {
    CHECK(gated);
  }
}

// The allocator rounds sizes above 1 MiB up. An array whose own bytes fit
// maxStorageBufferRange must work when only the rounded size does not, and
// every byte of it must be reachable: a range cut too short drops writes
// without an error on a driver that checks them.
TEST_CASE("arrays that fit maxStorageBufferRange bind when their allocation does not") {
  if (g_profile != kRangeBelowBin) {
    return;
  }
  if (!compute_available()) {
    return;
  }
  Stream s = gpu_stream();
  const size_t limit =
      omarchy::device().capabilities().max_storage_buffer_range;
  // The largest array that is bound: whole 16-byte units (storage_bind_size).
  const int n = static_cast<int>(limit / 16 * 4);
  REQUIRE(n * sizeof(int32_t) <= limit);
  REQUIRE(omarchy::round_size(n * sizeof(int32_t)) > limit);
  // The first item that is not first + its index, or -1.
  auto first_wrong = [&](const array& a, int32_t first) {
    omarchy::get_command_encoder(s).synchronize();
    const int32_t* items = a.data<int32_t>();
    for (int i = 0; i < static_cast<int>(a.size()); ++i) {
      if (items[i] != first + i) {
        return i;
      }
    }
    return -1;
  };

  SUBCASE("elementwise") {
    array x = arange(0.0, static_cast<double>(n), 1.0, int32, s);
    array y = add(x, array(1, int32), s);
    eval(y);
    CHECK(first_wrong(y, 1) == -1);
  }

  // Each copy binds a view of one part of the output and writes that part.
  // Binding only the view lost the second part (#711).
  SUBCASE("concatenate") {
    const int half = n / 2;
    array lo = arange(0.0, static_cast<double>(half), 1.0, int32, s);
    array hi = arange(
        static_cast<double>(half), static_cast<double>(n), 1.0, int32, s);
    array whole = concatenate({lo, hi}, 0, s);
    eval(whole);
    CHECK(first_wrong(whole, 0) == -1);
  }

  // A recycled block must not keep the size of the array it held before.
  auto recycled = [&](size_t before, int items) {
    clear_cache();
    const void* held = nullptr;
    {
      const allocator::Data block = allocator::malloc(before);
      held = block.buffer().ptr();
    }
    array x = arange(0.0, static_cast<double>(items), 1.0, int32, s);
    eval(x);
    REQUIRE(x.buffer().ptr() == held);
    CHECK(first_wrong(x, 0) == -1);
  };
  SUBCASE("block that held a smaller array") {
    const size_t smaller = limit / 16 * 15 + 4096;
    REQUIRE(
        omarchy::round_size(smaller) ==
        omarchy::round_size(n * sizeof(int32_t)));
    recycled(smaller, n);
  }
  // With no closer block in the cache, a small array gets a large one.
  SUBCASE("small array in a block over the limit") {
    recycled(limit + limit / 4, n / 8);
  }

  SUBCASE("an array over the limit is still refused") {
    std::string message;
    try {
      eval(sum(zeros({n + 1}, int32, s), s));
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    CHECK(message.find("maxStorageBufferRange") != std::string::npos);
    CHECK(sum(array({1, 2, 3}, int32), s).item<int32_t>() == 6);
  }
}

TEST_CASE("lmhead q2 screen matches the f64 host bound on every profile") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  // The kernel takes no subgroup, shared-memory, or extension path, so
  // EVERY simulated profile must produce the same correct scores. A
  // profile that could break it would falsify the port claim directly.
  constexpr int V = 4;
  constexpr int K = 256; // two 128-code groups
  std::mt19937 gen(20261216);
  std::uniform_real_distribution<float> wdist(-1.5f, 1.5f);
  std::uniform_real_distribution<float> sdist(0.01f, 0.5f);
  std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
  // Host-side Lloyd-Max-style 2-bit pack: nearest level of
  // {-1.5,-0.5,0.5,1.5} * scale per 128-code group.
  std::vector<uint32_t> words(V * (K / 16), 0u);
  std::vector<float> scales(V * (K / 128));
  std::vector<float> x_values(K);
  std::vector<double> expected(V, 0.0);
  for (int v = 0; v < V; ++v) {
    for (int g = 0; g < K / 128; ++g) {
      float s = sdist(gen);
      scales[v * (K / 128) + g] = s;
      for (int k = 0; k < 128; ++k) {
        float w = wdist(gen);
        float u = w / s + 1.5f;
        uint32_t c = static_cast<uint32_t>(std::clamp(
            static_cast<int>(std::lround(u)), 0, 3));
        words[v * (K / 16) + (g * 128 + k) / 16] |=
            c << (((g * 128 + k) % 16) * 2);
      }
    }
  }
  for (auto& v : x_values) {
    v = xdist(gen);
  }
  // The reference scores use the packed codes, not the source w - the
  // screen contract includes the quantization error.
  for (int v = 0; v < V; ++v) {
    for (int k = 0; k < K; ++k) {
      uint32_t c =
          (words[v * (K / 16) + k / 16] >> ((k % 16) * 2)) & 3u;
      expected[v] += (static_cast<double>(c) - 1.5) *
          scales[v * (K / 128) + k / 128] * x_values[k];
    }
  }
  array x(x_values.begin(), Shape{1, K}, float32);
  array w(words.begin(), Shape{V, K / 16}, uint32);
  array sc(scales.begin(), Shape{V, K / 128}, float32);
  array out = fast::lmhead_q2_screen(x, w, sc, stream);
  std::string err = evaluation_error(out);
  CHECK_MESSAGE(
      err.empty(),
      "lmhead_q2_screen refused under a caps-free kernel: " << err);
  if (!err.empty()) {
    return;
  }
  auto outv = readback_f32(stream, out);
  REQUIRE_EQ(outv.size(), static_cast<size_t>(V));
  for (int v = 0; v < V; ++v) {
    CHECK(outv[v] == doctest::Approx(expected[v]).epsilon(1e-4));
  }
}

int main(int argc, char** argv) {
  // --- Unit checks that need no device, run before any backend init.
  {
    // Unknown profile: loud, names the value and every known profile.
    setenv("MLX_OMARCHY_CAPS_SIM", "no-such-profile", 1);
    omarchy::env_note_eval();
    bool threw = false;
    std::string message;
    try {
      omarchy::capsim::requested_profile();
    } catch (const std::exception& ex) {
      threw = true;
      message = ex.what();
    }
    if (!threw || message.find("no-such-profile") == std::string::npos ||
        message.find(kM1Fork) == std::string::npos ||
        message.find(kNoCoopmat) == std::string::npos) {
      std::cerr << "unit: unknown-profile refusal failed: " << message
                << "\n";
      return 1;
    }
    unsetenv("MLX_OMARCHY_CAPS_SIM");
    omarchy::env_note_eval();

    // Registry sanity: every entry carries the metadata apply() stamps.
    // A null const char* field is a load-time crash, so this runs before
    // any find() (its name compare would fault first).
    for (const auto* prof : omarchy::capsim::profiles()) {
      if (prof == nullptr || prof->name == nullptr ||
          prof->represents_driver_variant == nullptr) {
        std::cerr << "unit: registry entry missing a metadata field\n";
        return 1;
      }
    }
    // Registry sanity: the documented profiles exist.
    for (const char* name : {kM1Fork, kM1Stock, kSubgroup64, kSmallSmem,
                             kSmemPairUnmet, kNoCoopmat, kG13Legacy,
                             kWorkgroup256, kWorkgroup128, kM3G15G,
                             kM3ProG15S, kM3MaxG15C, kNvidiaC16, kRadvPin32,
                             kRdna4Radv, kM5G17C, kRangeBelowBin}) {
      if (omarchy::capsim::find(name) == nullptr) {
        std::cerr << "unit: profile missing from registry: " << name
                  << "\n";
        return 1;
      }
    }

    // apply() maps the audit axes onto a report without a device.
    omarchy::CapabilityReport hw_report;
    hw_report.device_name = "probe";
    hw_report.subgroup_size = 64;
    hw_report.subgroup_operations = VK_SUBGROUP_FEATURE_BASIC_BIT;
    hw_report.cooperative_matrix_f32_8 = false;
    hw_report.max_compute_shared_memory_size = 65536;
    for (const char* name :
         {kM1Fork, kM1Stock, kSubgroup64, kSmallSmem, kNoCoopmat,
          kRdna4Radv}) {
      const auto* prof = omarchy::capsim::find(name);
      auto out = omarchy::capsim::apply(hw_report, *prof);
      const char* want_name =
          prof->device_name ? prof->device_name : "probe";
      if (!out.simulated || out.simulation_profile != name ||
          out.device_name != want_name) {
        std::cerr << "unit: apply() did not stamp " << name << "\n";
        return 1;
      }
    }
    auto fork = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kM1Fork));
    if (fork.subgroup_size != 32 || !fork.cooperative_matrix_f32_8 ||
        fork.max_compute_shared_memory_size != 65536) {
      std::cerr << "unit: m1-fork delta wrong\n";
      return 1;
    }
    // DEC-18: a profile that sets the reported subgroup size clears the
    // 32-lane pin admission (the simulated device makes no
    // requiredSubgroupSize claim); a profile that inherits the axis keeps
    // hardware truth.
    hw_report.subgroup_size_32_wide_admitted = true;
    for (const char* name :
         {kM1Fork, kSubgroup64, kSmallSmem, kNoCoopmat}) {
      auto out = omarchy::capsim::apply(
          hw_report, *omarchy::capsim::find(name));
      if (out.subgroup_size_32_wide_admitted) {
        std::cerr << "unit: " << name
                  << " kept the wide-32 pin bit under a simulated "
                     "subgroup size\n";
        return 1;
      }
    }
    for (const char* name : {kG13Legacy, kWorkgroup256, kWorkgroup128}) {
      auto out = omarchy::capsim::apply(
          hw_report, *omarchy::capsim::find(name));
      if (!out.subgroup_size_32_wide_admitted) {
        std::cerr << "unit: " << name
                  << " dropped the wide-32 pin bit on an inherited "
                     "subgroup size\n";
        return 1;
      }
    }
    hw_report.subgroup_size_32_wide_admitted = false;
    auto small = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kSmallSmem));
    if (small.max_compute_shared_memory_size != 16384 ||
        !small.cooperative_matrix_f32_8 || small.subgroup_size != 32) {
      std::cerr << "unit: small-shared-memory delta wrong\n";
      return 1;
    }
    hw_report.shader_int16 = true;
    hw_report.storage_buffer_16bit_access = true;
    auto no16 = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kNo16Bit));
    if (no16.shader_int16 || no16.storage_buffer_16bit_access ||
        no16.subgroup_size != hw_report.subgroup_size) {
      std::cerr << "unit: no-16bit-storage delta wrong\n";
      return 1;
    }
    hw_report.shader_int16 = false;
    hw_report.storage_buffer_16bit_access = false;
    auto pair_unmet = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kSmemPairUnmet));
    if (pair_unmet.max_compute_shared_memory_size != 19456 ||
        !pair_unmet.cooperative_matrix_f32_8 ||
        pair_unmet.subgroup_size != 32) {
      std::cerr << "unit: smem-pair-unmet delta wrong\n";
      return 1;
    }
    auto none = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kNoCoopmat));
    if (none.cooperative_matrix_f32_8 || none.subgroup_size != 64 ||
        (none.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0) {
      std::cerr << "unit: no-cooperative-matrix delta wrong\n";
      return 1;
    }
    auto legacy = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kG13Legacy));
    if (legacy.device_name != "Apple M1 (G13G B1)" ||
        legacy.subgroup_size != 64 || legacy.cooperative_matrix_f32_8 ||
        legacy.max_compute_shared_memory_size != 65536 ||
        legacy.subgroup_operations != VK_SUBGROUP_FEATURE_BASIC_BIT) {
      std::cerr << "unit: m1-g13-legacy delta wrong\n";
      return 1;
    }
    auto rdna4 = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kRdna4Radv));
    if (rdna4.subgroup_size != 64 || rdna4.cooperative_matrix_f32_8 ||
        rdna4.device_name != "AMD Radeon RX 9070 (RADV GFX1201)" ||
        !omarchy::cooperative_matrix_advertises(
            rdna4.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat_shape_f16x16()) ||
        omarchy::cooperative_matrix_advertises(
            rdna4.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
        rdna4.subgroup_size_64_admitted) {
      std::cerr << "unit: rdna4-radv-coopmat16 delta wrong\n";
      return 1;
    }
    // The bf16 16x16x16 twin appears only where hardware truth enabled
    // the bf16 extension - the wave64 QMM prefill gate's shape axis.
    hw_report.cooperative_matrix_bf16 = true;
    auto radv_bf16 = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kRdna4Radv));
    if (!omarchy::cooperative_matrix_advertises(
            radv_bf16.cooperative_matrix_shapes,
            omarchy::qmm_prefill_coopmat16_bf16_shape()) ||
        !radv_bf16.cooperative_matrix_bf16) {
      std::cerr << "unit: rdna4-radv bf16-twin delta wrong\n";
      return 1;
    }
    hw_report.cooperative_matrix_bf16 = false;
    // The admitted-64 axis covers a wave32-native part that admits
    // pinning requiredSubgroupSize 64: the gate's wave64_capable
    // clause reads subgroup_size == 64 || subgroup_size_64_admitted.
    omarchy::capsim::SimulationProfile pin64{
        "wave32-pin64", "unit", "wave32 device admitting pin-64", 32, 0u,
        0xffffffffu, -1, 0, 0, 0, -1, nullptr, -1, 0ull, -1, 1};
    auto pin = omarchy::capsim::apply(hw_report, pin64);
    if (pin.subgroup_size != 32 || !pin.subgroup_size_64_admitted) {
      std::cerr << "unit: subgroup_size_64_admitted axis wrong\n";
      return 1;
    }
    for (const char* name : {kWorkgroup256, kWorkgroup128}) {
      hw_report.max_compute_work_group_invocations = 1024;
      hw_report.max_compute_work_group_size[0] = 1024;
      auto wg = omarchy::capsim::apply(
          hw_report, *omarchy::capsim::find(name));
      const uint32_t limit = std::string(name) == kWorkgroup256 ? 256u : 128u;
      if (wg.max_compute_work_group_invocations != limit ||
          wg.max_compute_work_group_size[0] != limit ||
          wg.subgroup_size != 64 ||
          wg.max_compute_shared_memory_size != 65536) {
        std::cerr << "unit: " << name << " delta wrong\n";
        return 1;
      }
    }
    auto radv = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kRadvPin32));
    if (radv.subgroup_size != 64 || radv.subgroup_size_32_admitted_max_wg != 1024 ||
        radv.device_name != "AMD Radeon RX 9070" || !radv.simulated) {
      std::cerr << "unit: radv-rdna-subgroup64-pin32 delta wrong\n";
      return 1;
    }
    // Inherit sentinel: a profile leaving the axis unset keeps hardware
    // truth instead of zeroing the admission bound.
    auto inherit = omarchy::capsim::apply(
        hw_report, *omarchy::capsim::find(kSubgroup64));
    if (inherit.subgroup_size_32_admitted_max_wg !=
        hw_report.subgroup_size_32_admitted_max_wg) {
      std::cerr << "unit: subgroup_pin32_max_wg inherit sentinel wrong\n";
      return 1;
    }
    std::cout << "unit: profile registry + apply() deltas OK\n";
  }

  // --- Profile selection for the GPU legs.
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <profile-name>\nprofiles:";
    for (const auto* p : omarchy::capsim::profiles()) {
      std::cerr << " " << p->name;
    }
    std::cerr << "\n";
    return 2;
  }
  g_profile = argv[1];
  if (omarchy::capsim::find(g_profile) == nullptr) {
    std::cerr << "unknown profile '" << g_profile << "'\n";
    return 2;
  }
  setenv("MLX_OMARCHY_CAPS_SIM", g_profile.c_str(), 1);
  omarchy::env_note_eval();

  doctest::Context ctx;
  ctx.applyCommandLine(argc, argv);
  int status = ctx.run();

  unsetenv("MLX_OMARCHY_CAPS_SIM");
  omarchy::env_note_eval();
  return status;
}

TEST_CASE("apple_gpu_cores covers the M3 family and leaves other parts unchanged") {
  using omarchy::apple_gpu_cores;
  // M3 entries: top-bin counts per the chip-id table (t8122/t6030/t6031+t6034).
  CHECK(apple_gpu_cores("Apple M3 (G15G B1)") == 10u);
  CHECK(apple_gpu_cores("Apple M3 Pro (G15S B1)") == 18u);
  CHECK(apple_gpu_cores("Apple M3 Max (G15C B1)") == 40u);
  // Every revision/binned letter still matches its family token.
  CHECK(apple_gpu_cores("Apple M3 (G15G A0)") == 10u);
  CHECK(apple_gpu_cores("Apple M3 Pro (G15S C0)") == 18u);
  CHECK(apple_gpu_cores("Apple M3 Max (G15C C0)") == 40u);
  // Unlisted parts keep 0 (the occupancy floor stays ungated).
  CHECK(apple_gpu_cores("Apple M3 Ultra (G15U B1)") == 0u);
  CHECK(apple_gpu_cores("some other device") == 0u);
  // Existing entries unchanged.
  CHECK(apple_gpu_cores("Apple M1 (G13G B1)") == 8u);
  CHECK(apple_gpu_cores("Apple M1 Max (G13C C0)") == 32u);
  CHECK(apple_gpu_cores("Apple M1 Ultra (G13D C0)") == 64u);
  CHECK(apple_gpu_cores("Apple M2 Max (G14C B1)") == 38u);
  CHECK(apple_gpu_cores("Apple M4 Pro (G16S B1)") == 20u);
  CHECK(apple_gpu_cores("Apple M4 Max (G16C B1)") == 40u);
  CHECK(apple_gpu_cores("Apple M5 Max (G17C B1)") == 38u);
}

// G17S (Apple M5 Pro, t6050) measured exception: the capability-admitted
// 128-row SG8 K64 coopmat prefill tile loses to the 32-row Xbf16 FullN
// pick on this part (pf512 587.3 vs 558.1 tok/s on Qwen3-4B-4bit, 4-pair
// ABBA, identical greedy ids; receipts/2026-12-11-w80-g17s-qmm-prefill-rows.md),
// so all three requested() gates exclude it and the fallback shapes take
// the 32-row tile.
TEST_CASE("G17S declines the coopmat rows128/rows64/SG4 capability fallback") {
  using omarchy::qmm_coopmat_rows128_requested;
  using omarchy::qmm_coopmat_rows64_requested;
  using omarchy::qmm_coopmat_sg4_requested;
  omarchy::CapabilityReport caps{};
  caps.device_name = "Apple M5 Pro (G17S B1)";
  caps.cooperative_matrix_f32_8 = true;
  caps.subgroup_size = 32u;
  caps.max_compute_work_group_invocations = 1024u;
  caps.max_compute_work_group_size = {1024u, 1024u, 64u};
  caps.max_compute_shared_memory_size = 96u * 1024u;
  CHECK(!qmm_coopmat_rows128_requested(caps));
  CHECK(!qmm_coopmat_rows64_requested(caps));
  CHECK(!qmm_coopmat_sg4_requested(caps));
  // A part without a measured exception still takes the capability
  // default under the same simulated caps.
  caps.device_name = "some other device";
  CHECK(qmm_coopmat_rows128_requested(caps));
  CHECK(qmm_coopmat_rows64_requested(caps));
  CHECK(qmm_coopmat_sg4_requested(caps));
}

// M3-04 audit: every chip-gated predicate keeps a designed fallback on the
// M3 parts (G15G/G15C are unlisted and take the newest-class default; G15S
// has measured rows in the SDPA split tables) and every lever stays
// runtime-overridable on them. Overrides read in the dispatch callers
// (primitives.cpp, fused_chain.cpp) are unconditional
// `env set ? env : default_fn(name)`; the in-body and resolver-level
// overrides are exercised here directly. Call-site override names, for
// the rows this case cannot drive without an encoder:
//   gdn_recur32_default_mode          -> MLX_OMARCHY_GDN_RECUR32
//   gdn_conv_coalesced(_f32a)         -> MLX_OMARCHY_GDN_COALESCED
//   gdn_conv_sg32_fast_default        -> MLX_OMARCHY_GDN_SG32_FAST
//   gdn_decode_coalesced_default      -> MLX_OMARCHY_GDN_DECODE_COALESCED
//   qmm_swiglu_r1/r1s4_default        -> MLX_OMARCHY_SWIGLU_R1/R1S4
//   qmm_word_r2s4_default             -> MLX_OMARCHY_WORD_R2S4
//   qmm_resnorm_vec4/r2s32_default    -> MLX_OMARCHY_RESNORM_VEC4/R2S32
//   qmm_lm_r2s32_default              -> MLX_OMARCHY_LM_R2S32
//   qmm_multi_upfront_default         -> MLX_OMARCHY_Q4_UPFRONT
//   qmv_small_t_default_part          -> MLX_OMARCHY_QMV_SMALL_T
//   sdpa_online_rope_split_default    -> MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT
//   sdpa_outgate_default              -> MLX_OMARCHY_SDPA_OUTGATE
//   fused_gemv_off_default_part       -> MLX_OMARCHY_FUSED_GEMV
//   gemv_balanced_qkv_part            -> MLX_OMARCHY_GEMV_BALANCED_QKV
//   norm_apple_128_default_part       -> MLX_OMARCHY_NORM_APPLE_128
//   select_qmm_wide_2x16/apple_2x8w2  -> MLX_OMARCHY_QMM_GEOM (primitives.cpp)
//   kBatchWorkCalibration (encoder.h) -> MLX_OMARCHY_BATCH_WORK
//   kDirectMatmulRows (matmul_direct) -> MLX_OMARCHY_DIRECT_MATMUL
// Restores the caller's value for later cases even when a REQUIRE throws.
struct EnvScope {
  const char* const name;
  std::optional<std::string> saved;
  explicit EnvScope(const char* n) : name(n) {
    if (const char* v = std::getenv(n)) {
      saved = v;
    }
  }
  ~EnvScope() {
    if (saved) {
      setenv(name, saved->c_str(), 1);
      omarchy::env_note_eval();
    } else {
      unsetenv(name);
      omarchy::env_note_eval();
    }
  }
};

TEST_CASE("G18G short Q4 prefill uses one 16-row band unless overridden") {
  EnvScope r4("MLX_OMARCHY_QMM_FMA_R4_MAX_M");
  const std::string m6 = "Apple M6 (G18G B1)";
  auto cap = [&](const std::string& device) {
    omarchy::env_note_eval();
    return omarchy::qmm_fma_rows4_max_m(device);
  };
  unsetenv(r4.name);
  CHECK_EQ(cap(m6), 16u);
  CHECK_EQ(cap("Apple M5 (G17G B1)"), 0u);
  CHECK_EQ(cap("AMD Radeon RX 9070 (RADV GFX1201)"), 32u);
  setenv(r4.name, "invalid", 1);
  CHECK_EQ(cap(m6), 16u);
  setenv(r4.name, "0", 1);
  CHECK_EQ(cap(m6), 0u);
  setenv(r4.name, "12", 1);
  CHECK_EQ(cap(m6), 12u);
}

TEST_CASE("G18G short Q4 prefill matches the 32-row FMA kernel byte for byte") {
  if (!profile_is("m6-g18g") || !compute_available()) {
    return;
  }
  REQUIRE(caps().device_name.find("G18G") != std::string::npos);
  using K = omarchy::ComputeKernel;
  EnvScope r4("MLX_OMARCHY_QMM_FMA_R4_MAX_M");
  EnvScope r8("MLX_OMARCHY_QMM_FMA_R8_MAX_M");
  unsetenv(r8.name);
  const auto stream = gpu_stream();
  // Three K groups and a partial final column tile exercise staging and drain.
  constexpr int k = 192, n = 130;
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> matrix(n * k);
  for (auto& v : matrix) {
    v = dist(gen);
  }
  auto host = host_affine_quantize(matrix, n, k, 64, 4);
  array w(host.words.begin(), Shape{n, k / 8}, uint32);
  array scales(host.scales.begin(), Shape{n, k / 64}, bfloat16);
  array biases(host.biases.begin(), Shape{n, k / 64}, bfloat16);
  for (int m : {9, 13, 16, 17}) {
    CAPTURE(m);
    std::vector<float> values(m * k);
    for (auto& v : values) {
      v = dist(gen);
    }
    array x(values.begin(), Shape{m, k}, bfloat16);
    auto run = [&](K expected) {
      omarchy::env_note_eval();
      auto out = quantized_matmul(
          x, w, scales, biases, true, 64, 4, "affine", std::nullopt, stream);
      out.eval();
      omarchy::get_command_encoder(stream).synchronize();
      CHECK_EQ(omarchy::trace::counters().last_dispatched_kernel.load(),
               static_cast<int64_t>(expected));
      return out;
    };
    unsetenv(r4.name);
    auto actual = run(m <= 16 ? K::QmmPrefillFmaRows4BF16
                              : K::QmmPrefillFmaRows8BF16);
    setenv(r4.name, "0", 1);
    auto baseline = run(K::QmmPrefillFmaRows8BF16);
    REQUIRE_EQ(actual.nbytes(), baseline.nbytes());
    CHECK_EQ(std::memcmp(actual.data<bfloat16_t>(), baseline.data<bfloat16_t>(),
                         actual.nbytes()), 0);
  }
}

TEST_CASE("M3 parts keep designed fallbacks and every lever stays env-overridable") {
  using namespace omarchy;
  const std::string g15g = "Apple M3 (G15G B1)";
  const std::string g15s = "Apple M3 Pro (G15S B1)";
  const std::string g15c = "Apple M3 Max (G15C B1)";

  // -- Designed fallbacks, unlisted on every M3 part ----------------------
  // The fused conv+delta+norm op defaults on for unlisted parts
  // (no-gating default, device.h gdn_conv_delta_norm_default_part).
  CHECK(gdn_conv_delta_norm_default_part(g15g));
  CHECK(gdn_conv_delta_norm_default_part(g15s));
  CHECK(gdn_conv_delta_norm_default_part(g15c));
  CHECK(gdn_conv_delta_resolved_mode(g15g) == 2);
  // Coalesced/fast GDN routes are measured-winner rows: off on M3.
  CHECK(!gdn_conv_coalesced_default(g15g, 8, 8));
  CHECK(!gdn_conv_coalesced_f32a_default(g15g));
  CHECK(!gdn_conv_sg32_fast_default(g15g));
  CHECK(!gdn_decode_coalesced_default(g15g, 8, 8));
  CHECK(!gdn_decode_coalesced_default(g15g, 8, 4));
  // Qmm decode rows: all measured-winner tables, off on M3.
  CHECK(!qmm_swiglu_r1_default(g15g));
  CHECK(!qmm_swiglu_r1s4_default(g15g));
  CHECK(!qmm_word_r2s4_default(g15g));
  CHECK(!qmm_resnorm_vec4_default(g15g, 2048u));
  CHECK(!qmm_resnorm_r2s32_default(g15g, 2048u));
  CHECK(!qmm_multi_upfront_default(g15g));
  CHECK(!qmm_lm_r2s32_default(g15g));
  // Rows already carrying an in-body override still default off on M3.
  CHECK(!qmm_resnorm_d4096_midsb_default_part(g15g));
  CHECK(!qmm_resnorm_d2560_r2s10_default_part(g15g));
  CHECK(!qmm_resnorm_d2560_r2s19_up_default_part(g15g));
  CHECK(!qmm_g14c_multi_3m_r2s31_default_part(g15g, 6144u));
  CHECK(!qmm_g14c_resnorm_d4096_r2s31_t512_default_part(g15g));
  CHECK(!qmm_resnorm_d2560_r2s20_up_default_part(g15g));
  CHECK(!qmm_g13c_multi_3m_r2s32_default_part(g15g, 6144u));
  CHECK(!qmm_g13c_multi_4m_r2s15_default_part(g15g));
  CHECK(!qmm_swiglu_r2s16_default_part(g15g, 1024u));
  CHECK(!qmm_swiglu_r2s19_default_part(g15g, 1216u));
  CHECK(!qmm_swiglu_r1_default_part(g15g, 1216u));
  CHECK(!qmm_lm_r2s16_midsb_default_part(g15g));
  CHECK(!resnorm_vec_default_part(g15g));
  CHECK(!qmm_fast_only_default_part(g15g));
  CHECK(!qmm_g14c_fast_only_default_part(g15g));
  CHECK(!qmm_g14c_multi_r2s16_default_part(g15g));
  CHECK(!sdpa_g13c_fast_default_part(g15g));
  CHECK(!sdpa_g14c_hd256_fast_default_part(g15g));
  CHECK(!prologue_norm_default_part(g15g));
  CHECK(!sdpa_kv_coherent_part(g15g));
  CHECK(!sdpa_outgate_default(g15g));
  CHECK(!fused_gemv_off_default_part(g15g));
  CHECK(!gemv_balanced_qkv_part(g15g));
  CHECK(!norm_apple_128_default_part(g15g, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU));
  CHECK(!greedy_word_over_staged_part(g15g));
  CHECK(!matmul_bf16_fma_over_coopmat_part(g15g));
  CHECK(!gdn_g18g_composed_default(g15g));
  // MessageGatePreDown pair/token builds: measured win only on G13G,
  // row kernel stays default elsewhere (pair regressed ~27% on G17C).
  CHECK(!inkling_mg_predown_fast_part(g15g));
  CHECK(!inkling_mg_predown_fast_part("Apple M5 Max (G17C B1)"));
  CHECK(inkling_mg_predown_fast_part("Apple M1 (G13G B1)"));
  // BMG keeps the plain vec4 pre-down build by default (the R2 twin
  // measured -2.5% decode on the B60); every other part keeps R2.
  // Env reads are cached per eval boundary (device.h
  // env_str/env_note_eval): cross the boundary after each setenv/unsetenv,
  // and once more after the final unsetenv, so a stale cached value from an
  // earlier test case cannot leak into these rows.
  {
    unsetenv("MLX_OMARCHY_INKLING_MG_PREDOWN_R2");
    omarchy::env_note_eval();
    CHECK(!inkling_mg_predown_r2_default_part(
        "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
    CHECK(inkling_mg_predown_r2_default_part(g15g));
    CHECK(inkling_mg_predown_r2_default_part("Apple M1 (G13G B1)"));
    setenv("MLX_OMARCHY_INKLING_MG_PREDOWN_R2", "1", 1);
    omarchy::env_note_eval();
    CHECK(inkling_mg_predown_r2_default_part(
        "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
    setenv("MLX_OMARCHY_INKLING_MG_PREDOWN_R2", "0", 1);
    omarchy::env_note_eval();
    CHECK(!inkling_mg_predown_r2_default_part(g15g));
    // Empty string keeps the part default (old "only 0 disables" rule):
    // BMG still off, every other part still on.
    setenv("MLX_OMARCHY_INKLING_MG_PREDOWN_R2", "", 1);
    omarchy::env_note_eval();
    CHECK(!inkling_mg_predown_r2_default_part(
        "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"));
    CHECK(inkling_mg_predown_r2_default_part(g15g));
    unsetenv("MLX_OMARCHY_INKLING_MG_PREDOWN_R2");
    omarchy::env_note_eval();
  }
  // Catch-all-true rows: unlisted parts take the enabled default.
  CHECK(vocab_tail_chunked_default(g15g));
  CHECK(argreduce_chunked_default(g15g, 32000));
  CHECK_FALSE(lse_lanes_default(g15g, 32000));
  CHECK(wave_sched_default_part(g15g));
  CHECK(sdpa_decode_f16_without_coopmat_part(g15g, 512u));
  CHECK(gather_qmm_sub_default_part(g15g, ""));
  CHECK(rope_half_split_default_part(g15g));
  CHECK(qmv_small_t_default_part(g15g) == 8);
  CHECK(sdpa_online_rope_split_default(g15g, 8u, 512u) == 1u);
  CHECK(sdpa_online_rope_split_default(g15g, 16u, 512u) == 1u);
  // SDPA split / online tables: G15S measured, G15G/G15C newest-class.
  CHECK(sdpa_split_min_keys(g15g) == 320u);
  CHECK(sdpa_split_min_keys(g15s) == 192u);
  CHECK(sdpa_split_min_keys(g15c) == 320u);
  CHECK(sdpa_split_wide_min_keys(g15g) == 320u);
  CHECK(sdpa_split_wide_min_keys(g15s) == 1408u);
  CHECK(sdpa_split_wide_min_keys(g15c) == 320u);
  CHECK(sdpa_split_rows_max_q(g15g) == 16u);
  CHECK(sdpa_split_pv_max_keys(g15g) == 2048u);
  CHECK(sdpa_split_pv_max_keys(g15s) == 1280u);
  CHECK(sdpa_split_bk64_max_keys(g15g) == 512u);
  CHECK(sdpa_split_bk64_max_keys(g15s) == 640u);
  CHECK(sdpa_split_merge_max_keys(g15g) == 0u);
  CHECK(sdpa_online_max_keys(g15g, 128) == 0u);
  CHECK(sdpa_online_rope_max_keys(g15g, 128) == 0u);
  CHECK(sdpa_split_pv_wide_max_workgroups(g15g) == 68u);
  CHECK(sdpa_split_pv_wide_max_workgroups(g15s) == 36u);
  CHECK(sdpa_split_pv_wide_max_workgroups(g15c) == 68u);
  CHECK(sdpa_g13c_blk_setting() == 0u);
  // The 2x8w2 select table lists no M3 part except G15S, which joined the
  // Apple list on its own measured decode A/B (+3.8%, ids identical;
  // receipts/2026-12-12-w9d-g15s-qmm-geom-2x8w2.md). QMM_GEOM overrides
  // upstream of the selects.
  CHECK(!select_qmm_apple_2x8w2(g15g));
  CHECK(select_qmm_apple_2x8w2(g15s));
  CHECK(!select_qmm_apple_2x8w2(g15c));
  // COMPUTE_BARRIER resolves the setting arg upstream; -1 is unset.
  CHECK(!select_compute_barrier(g15g, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, -1));
  CHECK(select_compute_barrier(g15g, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 1));
  // G14C joined the compute-scoped route on its own m2-host ABBA
  // (receipts/2026-12-18-g14c-compute-barrier, +0.44% mean, ids identical).
  CHECK(select_compute_barrier("Apple M2 Max (G14C B1)", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, -1));

  // -- In-body env overrides toggle on the M3 names -----------------------
  auto env_bool = [](const char* name, auto pred, bool unset_value) {
    EnvScope scope(name);
    unsetenv(name);
    omarchy::env_note_eval();
    CHECK(pred() == unset_value);
    setenv(name, "1", 1);
    omarchy::env_note_eval();
    CHECK(pred());
    setenv(name, "0", 1);
    omarchy::env_note_eval();
    CHECK(!pred());
  };
  env_bool("MLX_OMARCHY_RESNORM_D4096_MIDSB",
      [&] { return qmm_resnorm_d4096_midsb_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_RESNORM_D2560_R2S10",
      [&] { return qmm_resnorm_d2560_r2s10_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_RESNORM_D2560_R2S19",
      [&] { return qmm_resnorm_d2560_r2s19_up_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_RESNORM_D2560_R2S20",
      [&] { return qmm_resnorm_d2560_r2s20_up_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_MULTI_3M_R2S31",
      [&] { return qmm_g14c_multi_3m_r2s31_default_part(g15g, 6144u); }, false);
  env_bool("MLX_OMARCHY_RESNORM_D4096_R2S31",
      [&] { return qmm_g14c_resnorm_d4096_r2s31_t512_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_MULTI_3M_R2S32",
      [&] { return qmm_g13c_multi_3m_r2s32_default_part(g15g, 6144u); }, false);
  env_bool("MLX_OMARCHY_MULTI_4M_R2S15",
      [&] { return qmm_g13c_multi_4m_r2s15_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_SWIGLU_R2S16",
      [&] { return qmm_swiglu_r2s16_default_part(g15g, 1024u); }, false);
  env_bool("MLX_OMARCHY_SWIGLU_R2S19",
      [&] { return qmm_swiglu_r2s19_default_part(g15g, 1216u); }, false);
  env_bool("MLX_OMARCHY_LM_R2S16_MIDSB",
      [&] { return qmm_lm_r2s16_midsb_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_RESNORM_VEC",
      [&] { return resnorm_vec_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_QMM_FAST_ONLY",
      [&] { return qmm_fast_only_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_G14C_FAST_ONLY",
      [&] { return qmm_g14c_fast_only_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_MULTI_R2S16",
      [&] { return qmm_g14c_multi_r2s16_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_SDPA_G13C_FAST",
      [&] { return sdpa_g13c_fast_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_SDPA_HD256_FAST",
      [&] { return sdpa_g14c_hd256_fast_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_PROLOGUE_NORM",
      [&] { return prologue_norm_default_part(g15g); }, false);
  env_bool("MLX_OMARCHY_VOCAB_TAIL_CHUNKED",
      [&] { return vocab_tail_chunked_default(g15g); }, true);
  env_bool("MLX_OMARCHY_VOCAB_TAIL_CHUNKED",
      [&] { return argreduce_chunked_default(g15g, 32000); }, true);
  env_bool("MLX_OMARCHY_LSE_LANES",
      [&] { return lse_lanes_default(g15g, 32000); }, false);
  env_bool("MLX_OMARCHY_WAVE_SCHED",
      [&] { return wave_sched_default_part(g15g); }, true);
  env_bool("MLX_OMARCHY_GATHER_QMM_SUB",
      [&] { return gather_qmm_sub_default_part(g15g, ""); }, true);
  env_bool("MLX_OMARCHY_SDPA_KV_COHERENT",
      [&] { return sdpa_kv_coherent_part(g15g); }, false);
  env_bool("MLX_OMARCHY_MATMUL_BF16_FMA_OVER_COOPMAT",
      [&] { return matmul_bf16_fma_over_coopmat_part(g15g); }, false);
  env_bool("MLX_OMARCHY_SDPA_F16_NO_COOPMAT",
      [&] { return sdpa_decode_f16_without_coopmat_part(g15g, 512u); }, true);
  env_bool("MLX_OMARCHY_SUBMIT_TIMESTAMPS",
      [&] { return submission_timestamps_supported(g15g); }, true);
  {
    EnvScope scope("MLX_OMARCHY_SUBMIT_TIMESTAMPS");
    // G18G is the one listed board: default off, =1 opts back in.
    CHECK(!submission_timestamps_supported("Apple M6 (G18G B1)"));
    setenv("MLX_OMARCHY_SUBMIT_TIMESTAMPS", "1", 1);
    omarchy::env_note_eval();
    CHECK(submission_timestamps_supported("Apple M6 (G18G B1)"));
  }
  env_bool("MLX_OMARCHY_HEAD_BARRIER",
      [&] { return boundary_head_barrier_part(g15g); }, false);
  {
    EnvScope scope("MLX_OMARCHY_HEAD_BARRIER");
    // G18G restores the wave-0 head barrier by default; =0 opts out.
    CHECK(boundary_head_barrier_part("Apple M6 (G18G B1)"));
    setenv("MLX_OMARCHY_HEAD_BARRIER", "0", 1);
    omarchy::env_note_eval();
    CHECK(!boundary_head_barrier_part("Apple M6 (G18G B1)"));
  }
  {
    // Deferred commits: default on for G18G only. The M5/G17 Max-class
    // family stays opt-in (the eval-boundary submits measured neutral on
    // 2B decode there), as does every unlisted part — including GFX1201,
    // whose 48-leg ABBA measured a direction but not an established win
    // (receipts/2026-12-15-w7p-gfx1201-defer-commit.md). The test
    // override atomic is the in-process lever; env is process-cached.
    CHECK(defer_commits_enabled("Apple M6 (G18G B1)"));
    CHECK(!defer_commits_enabled("AMD Radeon RX 9070 (RADV GFX1201)"));
    CHECK(!defer_commits_enabled("AMD Radeon RX 7800 XT (RADV GFX1101)"));
    CHECK(!defer_commits_enabled("AMD Radeon RX 9070 XT (RADV GFX1200)"));
    CHECK(!defer_commits_enabled("Apple M5 Max (G17C B1)"));
    CHECK(!defer_commits_enabled("Apple M5 Pro (G17S B1)"));
    CHECK(!defer_commits_enabled("Apple M5 Ultra (G17D B1)"));
    CHECK(!defer_commits_enabled("Apple A18 Pro (G17P B1)"));
    CHECK(!defer_commits_enabled(g15g));
    defer_commits_test_override().store(0);
    CHECK(!defer_commits_enabled("Apple M6 (G18G B1)"));
    defer_commits_test_override().store(1);
    CHECK(defer_commits_enabled("Apple M5 Max (G17C B1)"));
    CHECK(defer_commits_enabled(g15g));
    defer_commits_test_override().store(-1);
  }

  // Numeric-table overrides: an explicit value wins on any part.
  auto env_num = [](const char* name, auto pred) {
    EnvScope scope(name);
    setenv(name, "777", 1);
    omarchy::env_note_eval();
    CHECK(pred() == 777u);
  };
  env_num("MLX_OMARCHY_SDPA_SPLIT_MIN_KEYS",
      [&] { return sdpa_split_min_keys(g15g); });
  env_num("MLX_OMARCHY_SDPA_SPLIT_WIDE_MIN_KEYS",
      [&] { return sdpa_split_wide_min_keys(g15g); });
  env_num("MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q",
      [&] { return sdpa_split_rows_max_q(g15g); });
  env_num("MLX_OMARCHY_SDPA_SPLIT_PV_MAX_KEYS",
      [&] { return sdpa_split_pv_max_keys(g15g); });
  env_num("MLX_OMARCHY_SDPA_SPLIT_BK64_MAX_KEYS",
      [&] { return sdpa_split_bk64_max_keys(g15g); });
  env_num("MLX_OMARCHY_SDPA_SPLIT_MERGE_MAX_KEYS",
      [&] { return sdpa_split_merge_max_keys(g15g); });
  env_num("MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS",
      [&] { return sdpa_online_max_keys(g15g, 128); });
  env_num("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS",
      [&] { return sdpa_online_rope_max_keys(g15g, 128); });
  env_num("MLX_OMARCHY_SDPA_HD256_PV_LIMIT",
      [&] { return sdpa_split_pv_wide_max_workgroups(g15g); });
  {
    EnvScope scope("MLX_OMARCHY_SDPA_G13C_BLK");
    setenv("MLX_OMARCHY_SDPA_G13C_BLK", "4", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_g13c_blk_setting() == 4u);
    setenv("MLX_OMARCHY_SDPA_G13C_BLK", "3", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_g13c_blk_setting() == 0u);
  }

  // Resolver-level overrides cover the whole mode on every part.
  {
    EnvScope scope("MLX_OMARCHY_GDN_CONV_DELTA");
    setenv("MLX_OMARCHY_GDN_CONV_DELTA", "1", 1);
    omarchy::env_note_eval();
    CHECK(gdn_conv_delta_resolved_mode(g15g) == 1);
    setenv("MLX_OMARCHY_GDN_CONV_DELTA", "0", 1);
    omarchy::env_note_eval();
    CHECK(gdn_conv_delta_resolved_mode(g15g) == 0);
    setenv("MLX_OMARCHY_GDN_CONV_DELTA", "2", 1);
    omarchy::env_note_eval();
    CHECK(gdn_conv_delta_resolved_mode(g15g) == 2);
  }
  env_bool("MLX_OMARCHY_GREEDY_WORD",
      [&] { return greedy_word_preferred(g15g); }, false);
}

// G17C (Apple M5 Max) admission table: the part inherits the measured-winner
// GDN/SDPA fold family and the 2304 QMM residual-norm width (w7C
// verification set, G2 dispatch) while the net-negative OUTGATE fold stays
// off — it previously fired by exclusion and ran FUSED_CHAIN 8% slower on
// Inkling-2-Mini-4bit (21.72 vs 23.63 tok/s).
TEST_CASE("G17C takes the measured-winner fold admissions, outgate fold off") {
  using namespace omarchy;
  const std::string g17c = "Apple M5 Max (G17C B1)";

  // GDN coalesced family: same shape rules as the admitted parts.
  CHECK(gdn_conv_coalesced_default(g17c, 8, 8));
  CHECK(!gdn_conv_coalesced_default(g17c, 8, 4));
  CHECK(gdn_conv_coalesced_f32a_default(g17c));
  CHECK(gdn_conv_sg32_fast_default(g17c));
  CHECK(gdn_conv_dvsplit_default(g17c));
  CHECK(gdn_decode_coalesced_default(g17c, 8, 4));
  CHECK(!gdn_decode_coalesced_default(g17c, 8, 8));

  // SDPA: online-rope at the G13C/G18G shape rule, outgate epilogue on.
  CHECK(sdpa_online_rope_max_keys(g17c, 128) == 2304u);
  CHECK(sdpa_online_rope_max_keys(g17c, 256, true) == 4096u);
  CHECK(sdpa_online_rope_max_keys(g17c, 256, false) == 0u);
  CHECK(sdpa_online_rope_default(g17c, 512u));
  CHECK(!sdpa_online_rope_default(g17c, 4096u));
  CHECK(sdpa_outgate_default(g17c));

  // Env levers still reach the new rows.
  {
    EnvScope scope("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS");
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS", "777", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_online_rope_max_keys(g17c, 128) == 777u);
  }
}

// G17S (Apple M5 Pro) admission: the equal-head GDN conv+delta+norm
// coalesced kernel measured +5.4% decode on Qwen3.8-2B-mlx-4Bit with
// identical 64-token greedy ids (4-pair ABBA,
// receipts/2026-12-11-w80-g17s-gdn-coalesced.md). Only the measured
// gates move: the GQA coalesced sibling, the Sg32Fast variant, and the
// Dv-split pair stay off on this part; the f32a coalesced gate moved on
// receipts/2026-12-12-w7w-g17s-gdn-coalesced-f32a.md (+3.0% on
// Qwen3.5-9B-MLX-4bit, ids identical, zero arm overlap).
TEST_CASE("G17S takes the equal-head GDN coalesced admission") {
  using namespace omarchy;
  const std::string g17s = "Apple M5 Pro (G17S B1)";

  CHECK(gdn_conv_coalesced_default(g17s, 8, 8));
  CHECK(!gdn_conv_coalesced_default(g17s, 8, 4));
  CHECK(gdn_conv_coalesced_f32a_default(g17s));
  CHECK(!gdn_conv_sg32_fast_default(g17s));
  CHECK(!gdn_conv_dvsplit_default(g17s));
  CHECK(!gdn_decode_coalesced_default(g17s, 8, 4));
  CHECK(!gdn_decode_coalesced_default(g17s, 8, 8));
}

TEST_CASE("G13G prefers two-row recur8 unless staged was requested") {
  using omarchy::gdn_recur8_r2_default;
  const std::string m1 = "Apple M1 (G13G B1)";
  CHECK(gdn_recur8_r2_default(m1, false));
  CHECK(!gdn_recur8_r2_default(m1, true));
  CHECK(!gdn_recur8_r2_default("unknown", false));
  CHECK(gdn_recur8_r2_default("Apple M4 Pro (G16S B1)", false));
  CHECK(gdn_recur8_r2_default("Apple M4 Pro (G16S B1)", true));
}

// receipts/2026-12-23-g14c-recur8-r2: bit-identical to recur8 and staged on three models.
TEST_CASE("G14C prefers two-row recur8 unless staged was requested") {
  using omarchy::gdn_recur8_r2_default;
  const std::string m2_max = "Apple M2 Max (G14C B1)";
  CHECK(gdn_recur8_r2_default(m2_max, false));
  CHECK(!gdn_recur8_r2_default(m2_max, true));
  // Not measured: the base M2 keeps recur8.
  CHECK(!gdn_recur8_r2_default("Apple M2 (G14G B1)", false));
}

TEST_CASE("G13C prefers two-row recur8 unless staged was requested") {
  using omarchy::gdn_recur8_r2_default;
  const std::string m1_max = "Apple M1 Max (G13C C0)";
  CHECK(gdn_recur8_r2_default(m1_max, false));
  CHECK(!gdn_recur8_r2_default(m1_max, true));
  // Not measured: M1 Pro and M1 Ultra keep recur8.
  CHECK(!gdn_recur8_r2_default("Apple M1 Pro (G13S C0)", false));
  CHECK(!gdn_recur8_r2_default("Apple M1 Ultra (G13D C0)", false));
}

// G16C (Apple M4 Max) admission: maskless GDN prefill takes recur32
// mode 2 — Qwen3.8-2B-4bit pf512 1651.5 vs 1588.4 tok/s (+3.97%, 3-pair
// interleaved ABBA, identical greedy ids), pf2048 +2.9%; masked prefill
// stays 0 (unmeasured). receipts/2026-12-11-w80-g16c-gdn-recur32.md
TEST_CASE("G16C takes recur32 mode 2 on maskless GDN prefill") {
  using namespace omarchy;
  const std::string g16c = "Apple M4 Max (G16C B1)";

  CHECK(gdn_recur32_default_mode(g16c, false, false) == 2);
  CHECK(gdn_recur32_default_mode(g16c, true, false) == 0);
  CHECK(gdn_recur32_default_mode(g16c, false, true) == 0);
  CHECK(gdn_recur32_default_mode(g16c, true, true) == 0);
  // Sibling parts keep their measured modes.
  CHECK(gdn_recur32_default_mode("Apple M4 Pro (G16S B1)", false, false) == 2);
  CHECK(gdn_recur32_default_mode("Apple M4 Pro (G16S B1)", true, false) == 2);
}

// G17S (Apple M5 Pro) admission: maskless GDN prefill takes recur32
// mode 2 — Qwen3.8-2B-4bit pf512 +1.93% and pf2048 +3.08%, both 4-pair
// interleaved ABBA with identical greedy ids on every leg; masked
// prefill stays 0 (unmeasured).
// receipts/2026-12-12-w7x-g17s-gdn-recur32.md
TEST_CASE("G17S takes recur32 mode 2 on maskless GDN prefill") {
  using namespace omarchy;
  const std::string g17s = "Apple M5 Pro (G17S B1)";

  CHECK(gdn_recur32_default_mode(g17s, false, false) == 2);
  CHECK(gdn_recur32_default_mode(g17s, true, false) == 0);
  CHECK(gdn_recur32_default_mode(g17s, false, true) == 0);
  CHECK(gdn_recur32_default_mode(g17s, true, true) == 0);
}

// G15S (Apple M3 Pro) admission: maskless GDN prefill takes recur32
// mode 1 — Qwen3.8-2B-4bit pf480 1321.3 vs 1246.0 tok/s (+6.04%, 4-pair
// interleaved ABBA, token-id digest identical on every leg), pf2048
// 1072.6 vs 987.3 tok/s (+8.64%, 3/3 pairs, digest identical); decode
// -0.03% (flat, same digests); masked prefill stays 0 (unmeasured).
// receipts/2026-12-12-wFW-g15s-gdn-recur32.md
TEST_CASE("G15S takes recur32 mode 1 on maskless GDN prefill") {
  using namespace omarchy;
  const std::string g15s = "Apple M3 Pro (G15S B1)";

  CHECK(gdn_recur32_default_mode(g15s, false, false) == 1);
  CHECK(gdn_recur32_default_mode(g15s, true, false) == 0);
  CHECK(gdn_recur32_default_mode(g15s, false, true) == 0);
  CHECK(gdn_recur32_default_mode(g15s, true, true) == 0);
}

// G17S (Apple M5 Pro) admission: the 3-dispatch QmmVecGreedyWordBF16
// route measured +11.38% decode on Qwen3.8-2B-mlx-4Bit with identical
// greedy ids on every leg (4-pair interleaved ABBA, min-B leg above
// max-A leg, receipts/2026-12-12-w99-g17s-greedy-word.md).
TEST_CASE("G17S takes the greedy-word QMM route") {
  using namespace omarchy;
  const std::string g17s = "Apple M5 Pro (G17S B1)";

  CHECK(greedy_word_over_staged_part(g17s));
  CHECK(greedy_word_preferred(g17s));
}

// G16C (Apple M4 Max) admission: the f32-A_log fused GDN conv+delta+norm
// coalesced kernel measured +3.1% decode on
// nvythong/Qwen3.8-9B-Distill-mlx-4Bit (native-GQA, 16 k-heads/32
// v-heads, ctx~1100) with identical 64-token greedy ids (4-pair ABBA,
// receipts/2026-12-12-w85-g16c-gdn-coalesced-f32a.md). The equal-head
// and Sg32Fast siblings were already admitted; the standalone GQA
// decode coalesced and Dv-split gates stay off on this part.
TEST_CASE("G16C takes the f32-A_log GDN coalesced admission") {
  using namespace omarchy;
  const std::string g16c = "Apple M4 Max (G16C B1)";

  CHECK(gdn_conv_coalesced_f32a_default(g16c));
  CHECK(gdn_conv_coalesced_default(g16c, 8, 8));
  CHECK(!gdn_conv_coalesced_default(g16c, 8, 4));
  CHECK(gdn_conv_sg32_fast_default(g16c));
  CHECK(!gdn_conv_dvsplit_default(g16c));
  CHECK(!gdn_decode_coalesced_default(g16c, 8, 4));
  CHECK(!gdn_decode_coalesced_default(g16c, 8, 8));
}

// G16G (Apple M4) greedy-word de-admission: on wheel +f7c556d /
// Borealis 78d870ebcc the 8-stage staged path beats the word route —
// env-forced 0 vs default 4-pair ABBA on Qwen3.8-2B-4bit: +3.8% decode
// pf512/gen64 and +3.3% pf256/gen128, ids_sha identical on every leg.
// receipts/2026-12-12-w95-g16g-rsi1/
TEST_CASE("G16G stays off the greedy-word QMM route") {
  using namespace omarchy;
  const std::string g16g = "Apple M4 (G16G B0)";

  CHECK(!greedy_word_over_staged_part(g16g));
  CHECK(!greedy_word_preferred(g16g));
  // Sibling M4-class parts keep their measured word-route defaults.
  CHECK(greedy_word_over_staged_part("Apple M4 Pro (G16S B1)"));
  CHECK(greedy_word_over_staged_part("Apple M5 Pro (G17S B1)"));
  // The env lever still reaches the row in both directions.
  {
    EnvScope scope("MLX_OMARCHY_GREEDY_WORD");
    setenv("MLX_OMARCHY_GREEDY_WORD", "1", 1);
    omarchy::env_note_eval();
    CHECK(greedy_word_preferred(g16g));
    setenv("MLX_OMARCHY_GREEDY_WORD", "0", 1);
    omarchy::env_note_eval();
    CHECK(!greedy_word_preferred("Apple M4 Pro (G16S B1)"));
  }
}

// NVIDIA GeForce RTX 5060 Ti greedy-word admission: the 3-dispatch word
// route (GEMV + chunk partials + merge) beats the 8-stage bounds-prune
// chain on the Thunderbolt-bound host-emit path — env-forced
// MLX_OMARCHY_GREEDY_WORD 1 vs 0, 4-pair interleaved ABBA on
// Qwen3.8-2B-4bit (pf19/gen64): ~226.9 vs ~209.2 tok/s med (+8.4%),
// ids_sha256_16 a1650247475eb967 identical on every leg.
TEST_CASE("RTX 5060 Ti takes the greedy-word QMM route") {
  using namespace omarchy;
  const std::string rtx = "NVIDIA GeForce RTX 5060 Ti";

  CHECK(greedy_word_over_staged_part(rtx));
  CHECK(greedy_word_preferred(rtx));
  // Unmeasured NVIDIA siblings keep the staged default.
  CHECK(!greedy_word_over_staged_part("NVIDIA GeForce RTX 4090"));
  // The env lever still overrides in both directions.
  {
    EnvScope scope("MLX_OMARCHY_GREEDY_WORD");
    setenv("MLX_OMARCHY_GREEDY_WORD", "0", 1);
    omarchy::env_note_eval();
    CHECK(!greedy_word_preferred(rtx));
    setenv("MLX_OMARCHY_GREEDY_WORD", "1", 1);
    omarchy::env_note_eval();
    CHECK(greedy_word_preferred("NVIDIA GeForce RTX 4090"));
  }
}

// G16G (Apple M4) admission: maskless GDN prefill takes recur32 mode 1
// — Qwen3.8-2B-4bit pf512 +4.6% (8/8 interleaved legs, ids identical),
// pf2048 +6.6% ids identical; masked stays 0 (unmeasured).
// receipts/2026-12-11-w80-g16g-gdn-recur32.md
TEST_CASE("G16G takes recur32 mode 1 on maskless GDN prefill") {
  using namespace omarchy;
  const std::string g16g = "Apple M4 (G16G B0)";

  CHECK(gdn_recur32_default_mode(g16g, false, false) == 1);
  CHECK(gdn_recur32_default_mode(g16g, true, false) == 0);
  CHECK(gdn_recur32_default_mode(g16g, false, true) == 0);
  CHECK(gdn_recur32_default_mode(g16g, true, true) == 0);
  // Sibling parts keep their measured modes.
  CHECK(gdn_recur32_default_mode("Apple M2 Max (G14C B1)", false, false) == 2);
  CHECK(gdn_recur32_default_mode("Apple M3 Pro (G15S B1)", false, false) == 1);
  CHECK(gdn_recur32_default_mode("Apple M3 (G15G B1)", false, false) == 0);
}

// G13S (Apple M1 Pro) admission: maskless GDN prefill takes recur32 mode 1
// — Qwen3.8-2B-4bit pf512 +2.0% (8/8 interleaved legs, ids identical);
// Qwen3-4B pf-neutral with identical ids; the H392-caveat model
// Qwen3.5-9B +1.2% pf with identical ids (no flip). Masked G13 prefill
// keeps its existing mode 2.
// receipts/2026-12-11-w8a-g13s-part-pass.md
TEST_CASE("G13S takes recur32 mode 1 on maskless GDN prefill") {
  using namespace omarchy;
  const std::string g13s = "Apple M1 Pro (G13S C0)";

  CHECK(gdn_recur32_default_mode(g13s, false, false) == 1);
  CHECK(gdn_recur32_default_mode(g13s, true, false) == 2);
  CHECK(gdn_recur32_default_mode(g13s, false, true) == 0);
  CHECK(gdn_recur32_default_mode(g13s, true, true) == 0);
  // Sibling parts keep their measured modes.
  CHECK(gdn_recur32_default_mode("Apple M1 Max (G13C C0)", false, false) == 1);
  CHECK(gdn_recur32_default_mode("Apple M1 (G13G B0)", false, false) == 1);
  CHECK(gdn_recur32_default_mode("Apple M1 Ultra (G13D B0)", false, false) == 0);
}

// G14G (Apple M2) admission: maskless GDN prefill takes recur32 mode 1
// — Qwen3.8-2B-4bit pf512 +4.3% (8/8 interleaved legs, ids identical),
// pf2048 +6.0% ids identical; masked stays 0 (unmeasured).
// receipts/2026-12-12-w95-g14g-capability-sweep/RECEIPT.md
TEST_CASE("G14G takes recur32 mode 1 on maskless GDN prefill") {
  using namespace omarchy;
  const std::string g14g = "Apple M2 (G14G B0)";

  CHECK(gdn_recur32_default_mode(g14g, false, false) == 1);
  CHECK(gdn_recur32_default_mode(g14g, true, false) == 0);
  CHECK(gdn_recur32_default_mode(g14g, false, true) == 0);
  CHECK(gdn_recur32_default_mode(g14g, true, true) == 0);
  // Sibling parts keep their measured modes.
  CHECK(gdn_recur32_default_mode("Apple M2 Max (G14C B1)", false, false) == 2);
  CHECK(gdn_recur32_default_mode("Apple M3 Pro (G15S B1)", false, false) == 1);
  CHECK(gdn_recur32_default_mode("Apple M3 (G15G B1)", false, false) == 0);
}

// RADV NAVI33 (RX 7600 eGPU) admissions: equal-head GDN decode takes
// the coalesced conv+delta+norm kernel (+3.7% decode, identical greedy
// ids, 4-pair ABBA) and maskless GDN prefill takes recur32 mode 2
// (+6.6% pf512 / +8.4% pf2048, ids identical at both lengths).
// receipts/2026-12-12-w80-radv-navi33-*.md
TEST_CASE("RADV NAVI33 takes eqhead coalesced and recur32 mode 2") {
  using namespace omarchy;
  const std::string navi33 = "AMD Radeon RX 7600 (RADV NAVI33)";

  CHECK(gdn_conv_coalesced_default(navi33, 16, 16));
  CHECK(!gdn_conv_coalesced_default(navi33, 16, 32));
  CHECK(gdn_recur32_default_mode(navi33, false, false) == 2);
  CHECK(gdn_recur32_default_mode(navi33, true, false) == 0);
  CHECK(gdn_recur32_default_mode(navi33, false, true) == 0);
  CHECK(gdn_recur32_default_mode(navi33, true, true) == 0);
  // Sibling discrete parts keep their measured rows.
  CHECK(gdn_conv_coalesced_default("AMD Radeon RX 9070 (RADV GFX1201)", 16, 32));
  CHECK(gdn_recur32_default_mode("AMD Radeon RX 9070 (RADV GFX1201)", false, false) == 2);
  CHECK(gdn_recur32_default_mode("AMD Radeon RX 9070 (RADV GFX1201)", true, false) == 0);
  CHECK(gdn_recur32_default_mode("AMD Radeon RX 9070 (RADV GFX1201)", false, true) == 0);
  CHECK(gdn_recur32_default_mode("AMD Radeon RX 9070 (RADV GFX1201)", true, true) == 0);
  // Unmeasured RADV siblings stay at mode 0.
  CHECK(gdn_recur32_default_mode("AMD Radeon RX 7900 XTX (RADV NAVI31)", false, false) == 0);
}

// G18G (Apple M6, Honeykrisp sg32) admission: the 608-thread SwiGLU
// R2S19W2Fast tile is default-on for N % 1216 == 0 (receipts/
// 2026-12-11-g18g-swiglu-r2s19: +1.24% e2e decode, identical greedy ids).
// The R2S16/R2S32 siblings and the wider multi-GEMV slot variants stay off
// on this part (measured neutral or negative).
TEST_CASE("capsim g18g swiglu r2s19 default") {
  using namespace omarchy;
  const std::string g18g = "Apple M6 (G18G B1)";

  CHECK(qmm_swiglu_r2s19_default_part(g18g, 9728u));
  CHECK(qmm_swiglu_r2s19_default_part(g18g, 1216u));
  CHECK(!qmm_swiglu_r2s19_default_part(g18g, 12288u));
  CHECK(!qmm_swiglu_r2s16_default_part(g18g, 12288u));
  CHECK(!qmm_swiglu_r2s32_default_part(g18g, 12288u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(g18g));

  // The env lever still reaches the row in both directions.
  {
    EnvScope scope("MLX_OMARCHY_SWIGLU_R2S19");
    setenv("MLX_OMARCHY_SWIGLU_R2S19", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_swiglu_r2s19_default_part(g18g, 9728u));
    setenv("MLX_OMARCHY_SWIGLU_R2S19", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_swiglu_r2s19_default_part(g18g, 12288u));
  }
}

// BEY-05: on G13C the dedicated-swiglu dispatch now resolves R2S19W2Fast
// before the R1 arm at N % 1216 == 0 (Qwen3-4B N=9728 measured +3.7%
// decode, token-exact; receipts/2026-12-13-g13c-swiglu-r2s19-over-r1).
// qmm_swiglu_r2s19_want is the resolver the dispatch consults: a forced
// MLX_OMARCHY_SWIGLU_R1 keeps R1, an explicit MLX_OMARCHY_SWIGLU_R2S19
// wins either way, and the part+N table covers G13C/G13D/G18G only.
TEST_CASE("capsim g13c swiglu r2s19 prefers over r1") {
  using namespace omarchy;
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g13d = "Apple M1 Max (G13D C0)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g18g = "Apple M6 (G18G B1)";
  const char* off = "0";
  const char* on = "1";

  EnvScope r1("MLX_OMARCHY_SWIGLU_R1");
  EnvScope r19("MLX_OMARCHY_SWIGLU_R2S19");
  unsetenv("MLX_OMARCHY_SWIGLU_R1");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_SWIGLU_R2S19");
  omarchy::env_note_eval();

  // Default route: R2S19 wins on G13C/G13D/G18G at N % 1216 == 0
  // (4B N=9728), not on the non-matching N (9B 12288) or a
  // non-listed part (G14C).
  CHECK(qmm_swiglu_r2s19_want(g13c, 9728u, nullptr, nullptr));
  CHECK(qmm_swiglu_r2s19_want(g13d, 9728u, nullptr, nullptr));
  CHECK(qmm_swiglu_r2s19_want(g18g, 9728u, nullptr, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g13c, 12288u, nullptr, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g14c, 9728u, nullptr, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g13c, 1200u, nullptr, nullptr));

  // SWIGLU_R1=1 forces R1 even at the winning shape and part.
  CHECK(!qmm_swiglu_r2s19_want(g13c, 9728u, on, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g13c, 9728u, on, on));

  // SWIGLU_R2S19=0 opts out back to the R1 arm; =1 forces the pick on
  // a non-listed part/N combination too (env override contract).
  CHECK(!qmm_swiglu_r2s19_want(g13c, 9728u, nullptr, off));
  CHECK(qmm_swiglu_r2s19_want(g14c, 12288u, nullptr, on));

  // The real env reaches the default-part row the resolver falls to.
  // Env reads are cached per eval boundary (device.h
  // env_str/env_note_eval): cross the boundary after each setenv, and
  // once more after the scope restores, so the override cannot leak.
  {
    EnvScope live("MLX_OMARCHY_SWIGLU_R2S19");
    setenv("MLX_OMARCHY_SWIGLU_R2S19", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_swiglu_r2s19_want(g13c, 9728u, nullptr,
                               omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S19")));
    setenv("MLX_OMARCHY_SWIGLU_R2S19", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_swiglu_r2s19_want(g13c, 12288u, nullptr,
                                omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S19")));
  }
  omarchy::env_note_eval();
}

// G13G (Apple M1) at the R2S19 shapes: the 256-thread R1S8W2 was
// measured +1.49% median per-pair decode delta over R2S19W2Fast on
// jwm1 (20 ABBA pairs, 14/20 wins, identical greedy ids) but the
// 95% CI of the median includes 0 (p=0.058) and the pre-registered
// 40-pair settle run never landed, so per the pre-registered rule
// qmm_swiglu_r1_default_part admits nothing — R1 is opt-in only via
// SWIGLU_R1=1 (receipts/2026-12-23-w12-g13g-swiglu-r1-4b.md). R2S19
// keeps the slot by default.
TEST_CASE("capsim g13g swiglu r1 opt-in over r2s19") {
  using namespace omarchy;
  const std::string g13g = "Apple M1 (G13G B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const char* off = "0";
  const char* on = "1";

  EnvScope r1("MLX_OMARCHY_SWIGLU_R1");
  EnvScope r19("MLX_OMARCHY_SWIGLU_R2S19");
  unsetenv("MLX_OMARCHY_SWIGLU_R1");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_SWIGLU_R2S19");
  omarchy::env_note_eval();

  // The part table admits nothing: no default R1 at any width.
  CHECK(!qmm_swiglu_r1_default_part(g13g, 9728u));
  CHECK(!qmm_swiglu_r1_default_part(g13g, 1216u));
  CHECK(!qmm_swiglu_r1_default_part(g13g, 3072u));
  CHECK(!qmm_swiglu_r1_default_part(g13g, 12288u));
  CHECK(!qmm_swiglu_r1_default_part(g13c, 9728u));
  CHECK(!qmm_swiglu_r1_default_part(g14c, 9728u));
  CHECK(!qmm_swiglu_r1_default(g13g));

  // The R2S19 row stays in the part table.
  CHECK(qmm_swiglu_r2s19_default_part(g13g, 9728u));

  // Default route: R2S19 keeps the slot at the R2S19 widths and the
  // non-matching widths never had the row.
  CHECK(qmm_swiglu_r2s19_want(g13g, 9728u, nullptr, nullptr));
  CHECK(qmm_swiglu_r2s19_want(g13g, 1216u, nullptr, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g13g, 3072u, nullptr, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g13g, 12288u, nullptr, nullptr));

  // SWIGLU_R1=0 keeps R2S19; =1 forces R1 (the opt-in);
  // SWIGLU_R2S19=1/0 still overrides.
  CHECK(qmm_swiglu_r2s19_want(g13g, 9728u, off, nullptr));
  CHECK(!qmm_swiglu_r2s19_want(g13g, 9728u, on, nullptr));
  CHECK(qmm_swiglu_r2s19_want(g13g, 9728u, nullptr, on));
  CHECK(!qmm_swiglu_r2s19_want(g13g, 9728u, nullptr, off));

  // G13C/G18G rows are untouched.
  CHECK(qmm_swiglu_r2s19_want(g13c, 9728u, nullptr, nullptr));
  omarchy::env_note_eval();
}

// G18G (Apple M6) non-upfront 608-thread S19 slot-scaled siblings: the
// qkv 3-member multi (QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w) and the
// resnorm mirror (QmmVecQ4ResNormBF16R2S19W2Vec) — same code paths as
// their 256-thread bases, 0-ULP bit-identical by construction, G18G
// default with env overrides.
TEST_CASE("capsim g18g s19 non-upfront siblings") {
  using namespace omarchy;
  const std::string g18g = "Apple M6 (G18G B1)";
  const std::string g14c = "Apple M4 Pro (G14C B1)";

  CHECK(qmm_multi_3w_r2s19_default_part(g18g, 6144u));
  CHECK(!qmm_multi_3w_r2s19_default_part(g14c, 6144u));
  {
    EnvScope scope("MLX_OMARCHY_MULTI_3W_R2S19");
    setenv("MLX_OMARCHY_MULTI_3W_R2S19", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_multi_3w_r2s19_default_part(g18g, 6144u));
    setenv("MLX_OMARCHY_MULTI_3W_R2S19", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_multi_3w_r2s19_default_part(g14c, 6144u));
  }

  // Measured neutral on M6 G18G — env-opt-in only, no default flip.
  CHECK(!qmm_resnorm_d2560_r2s19_vec_default_part(g18g, 2560u));
  CHECK(!qmm_resnorm_d2560_r2s19_vec_default_part(g14c, 2560u));
  {
    EnvScope scope("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC");
    setenv("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_resnorm_d2560_r2s19_vec_default_part(g18g, 2560u));
    setenv("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_resnorm_d2560_r2s19_vec_default_part(g18g, 2560u));
    CHECK(qmm_resnorm_d2560_r2s19_vec_default_part(g18g, 4096u));
  }
}

// RADV GFX1201 (AMD Radeon RX 9070, RDNA4): the four rows admitted by
// receipts/2026-12-10-radv-gfx1201-fast-decode. The board name without
// the RADV token must NOT match (AMDVLK/proprietary are unmeasured).
TEST_CASE("capsim radv gfx1201 fast-path defaults") {
  using namespace omarchy;
  const std::string rx9070 = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string rx9070_no_drv = "AMD Radeon RX 9070";

  CHECK(qmm_fast_only_default_part(rx9070));
  CHECK(!qmm_fast_only_default_part(rx9070_no_drv));
  CHECK(resnorm_vec_default_part(rx9070));
  CHECK(!resnorm_vec_default_part(rx9070_no_drv));
  CHECK(sdpa_g14c_hd256_fast_default_part(rx9070));
  CHECK(!sdpa_g14c_hd256_fast_default_part(rx9070_no_drv));
  // G13C HD=128 on GFX1201: off without k_len / short ctx; on at k_len>=1024.
  CHECK_FALSE(sdpa_g13c_fast_default_part(rx9070));
  CHECK_FALSE(sdpa_g13c_fast_default_part(rx9070_no_drv));
  CHECK(sdpa_g13c_fast_default_part(rx9070, 1341u));
  CHECK_FALSE(sdpa_g13c_fast_default_part(rx9070, 512u));
  CHECK_FALSE(sdpa_g13c_fast_default_part(rx9070, 1023u));
  CHECK(sdpa_g13c_fast_default_part(rx9070, 1024u));
  CHECK(qmm_word_r2s4_default(rx9070));
  CHECK(!qmm_word_r2s4_default(rx9070_no_drv));
  CHECK(gdn_decode_coalesced_default(rx9070, 8, 4));
  CHECK(!gdn_decode_coalesced_default(rx9070, 8, 8));
  CHECK(!gdn_decode_coalesced_default(rx9070_no_drv, 8, 4));

  // Dedicated SwiGLU R2S16: admitted for N % 1024 == 0 (receipts/
  // 2026-12-10-radv-gfx1201-swiglu-r2s16); the R2S19 sibling stays off
  // (native sg32 required, RADV is wave64).
  CHECK(qmm_swiglu_r2s16_default_part(rx9070, 12288u));
  CHECK(!qmm_swiglu_r2s16_default_part(rx9070, 9728u));
  CHECK(!qmm_swiglu_r2s16_default_part(rx9070_no_drv, 12288u));
  CHECK(!qmm_swiglu_r2s19_default_part(rx9070, 9728u));

  // The in-body env lever still reaches the row.
  {
    EnvScope scope("MLX_OMARCHY_SWIGLU_R2S16");
    setenv("MLX_OMARCHY_SWIGLU_R2S16", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_swiglu_r2s16_default_part(rx9070, 12288u));
    setenv("MLX_OMARCHY_SWIGLU_R2S16", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_swiglu_r2s16_default_part(rx9070, 9728u));
  }

  // Dedicated SwiGLU R2S32W2Fast (1024 lanes = 16 wave64s exact):
  // admitted for N % 64 == 0 on RADV GFX1201 (receipts/
  // 2026-12-10-radv-gfx1201-swiglu-r2s32: paired -13.4% kernel).
  CHECK(qmm_swiglu_r2s32_default_part(rx9070, 12288u));
  CHECK(qmm_swiglu_r2s32_default_part(rx9070, 9728u));
  CHECK(!qmm_swiglu_r2s32_default_part(rx9070, 9736u));
  CHECK(!qmm_swiglu_r2s32_default_part(rx9070_no_drv, 12288u));
  {
    EnvScope scope("MLX_OMARCHY_SWIGLU_R2S32");
    setenv("MLX_OMARCHY_SWIGLU_R2S32", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_swiglu_r2s32_default_part(rx9070, 12288u));
    setenv("MLX_OMARCHY_SWIGLU_R2S32", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_swiglu_r2s32_default_part(rx9070, 9736u));
  }

  // Fused GDN conv+delta+norm Sg32: RADV admits the GQA (hk != hv)
  // route only - equal heads stay off (unmeasured), as does the f32
  // A_log variant and the Dv-split pair (measured slower: split kernel
  // + NormApply costs more than the single 1024-thread dispatch).
  // SG32_FAST is admitted outright; per-dispatch eligibility
  // (B==1, pow2 GQA strides) is checked at eval.
  // (receipts/2026-12-10-radv-gfx1201-gdn-sg32.md)
  CHECK(gdn_conv_coalesced_default(rx9070, 16, 32));
  CHECK(gdn_conv_coalesced_default(rx9070, 8, 4));
  CHECK(gdn_conv_coalesced_default(rx9070, 8, 8));
  CHECK(!gdn_conv_coalesced_default(rx9070_no_drv, 16, 32));
  CHECK(!gdn_conv_coalesced_f32a_default(rx9070));
  CHECK(gdn_conv_sg32_fast_default(rx9070));
  CHECK(!gdn_conv_sg32_fast_default(rx9070_no_drv));
  CHECK(!gdn_conv_dvsplit_default(rx9070));

  // ResNormVec4 D=4096 fast-tile route (receipts/
  // 2026-12-10-radv-gfx1201-resnorm-d4096): vec4 admitted at
  // row_length == 4096 only, the fast-only branch via the dedicated
  // RADV predicate (qmm_g14c_fast_only stays off - its other call
  // sites are unmeasured on this part), and the D4096 spec opt-in
  // selects ...R2S32W2FastD4096 under the requiredSubgroupSize=32 pin
  // (receipts/2026-12-10-radv-gfx1201-sg32-pin-decode.md).
  CHECK(qmm_resnorm_vec4_default(rx9070, 4096u));
  CHECK(!qmm_resnorm_vec4_default(rx9070, 2048u));
  CHECK(!qmm_resnorm_vec4_default(rx9070_no_drv, 4096u));
  CHECK(qmm_resnorm_r2s16_spec_default(rx9070));
  CHECK(!qmm_resnorm_r2s16_spec_default(rx9070_no_drv));
  CHECK(qmm_radv_resnorm_d4096_fast_default_part(rx9070, 4096u));
  CHECK(!qmm_radv_resnorm_d4096_fast_default_part(rx9070, 2048u));
  CHECK(!qmm_radv_resnorm_d4096_fast_default_part(rx9070_no_drv, 4096u));
  {
    // The fast-branch call site ORs this predicate with
    // qmm_g14c_fast_only_default_part; an explicit
    // MLX_OMARCHY_G14C_FAST_ONLY=0 must still veto the branch.
    EnvScope g14c("MLX_OMARCHY_G14C_FAST_ONLY");
    unsetenv("MLX_OMARCHY_G14C_FAST_ONLY");
    omarchy::env_note_eval();
    CHECK(qmm_radv_resnorm_d4096_fast_default_part(rx9070, 4096u));
    setenv("MLX_OMARCHY_G14C_FAST_ONLY", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_radv_resnorm_d4096_fast_default_part(rx9070, 4096u));
    setenv("MLX_OMARCHY_G14C_FAST_ONLY", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_radv_resnorm_d4096_fast_default_part(rx9070, 4096u));
    CHECK(!qmm_g14c_fast_only_default_part(rx9070));
  }
  CHECK(qmm_g14c_fast_only_default_part(rx9070));
  CHECK(!qmm_g14c_fast_only_default_part(rx9070_no_drv));
  CHECK(qmm_resnorm_r2s32_default(rx9070, 4096u));
  CHECK(!qmm_resnorm_r2s32_default(rx9070, 2048u));
  CHECK(!qmm_resnorm_r2s32_default(rx9070_no_drv, 4096u));

  // Sg32-pin decode picks (receipts/
  // 2026-12-10-radv-gfx1201-sg32-pin-decode.md): the 512-lane
  // R2S16 upfront multi tile is on (admitting the nested 3-member
  // trim), and the trim selects R2S32W2UpfrontFast3M strictly at
  // total_n == 10240 (the measured Qwen3.8-9B QKV shape) -
  // R2S31/R4S8 stay opt-in (measured equal or slower). The vocab
  // head moves to R2S32W2FastB1: paired same-process ABBA on
  // Qwen3.8-9B-4bit decode +1.35% wall, positive in 7/8 then 8/8
  // interleaved pairs, identical greedy digests - supersedes the
  // earlier process-per-leg ABBA (neutral under clock banding).
  CHECK(qmm_lm_r2s32_default(rx9070));
  CHECK(qmm_g14c_multi_r2s16_default_part(rx9070));
  CHECK(!qmm_g14c_multi_r2s16_default_part(rx9070_no_drv));
  CHECK(qmm_g13c_multi_3m_r2s32_default_part(rx9070, 10240u));
  CHECK(!qmm_g13c_multi_3m_r2s32_default_part(rx9070, 6144u));
  CHECK(!qmm_g13c_multi_3m_r2s32_default_part(rx9070_no_drv, 10240u));
  CHECK(!qmm_g14c_multi_3m_r2s31_default_part(rx9070, 10240u));
  CHECK(!qmm_g13c_multi_3m_r4s8_default_part(rx9070, 10240u));

  // Fused online-RoPE + outgate Sg32 decode SDPA (receipts/
  // 2026-12-10-radv-gfx1201-sdpa-online-rope-outgate): the part admits
  // the outgate epilogue, scoped to the measured HD=256 decode route -
  // sdpa_outgate_head_dim_ok keeps HD=128 tails on their old routes
  // (GEMV fold included) unless an explicit MLX_OMARCHY_SDPA_OUTGATE
  // request bypasses the scope. The online-rope cap admits HD=256 only
  // with the outgate epilogue, capped at 7168 keys while the
  // composition-exact SdpaDecodeNativeRopeOutgateBF16Hd256 arm is
  // selected; split-K needs a native 32-lane subgroup (unreachable on
  // wave64), so longer contexts fall to the native one-pass arm which
  // keeps the outgate epilogue. The outgate-less HD=256 shape stays
  // off (unmeasured), while HD=128 without outgate is admitted at 1792 keys
  // (receipts/2026-12-10-radv-gfx1201-sdpa-online-rope-hd128: greedy
  // toksha identical through k_len ~1824, diverged by ~1920); HD=128
  // with outgate stays off (unmeasured).
  CHECK(sdpa_outgate_default(rx9070));
  CHECK(!sdpa_outgate_default(rx9070_no_drv));
  CHECK(sdpa_outgate_head_dim_ok(rx9070, 256));
  CHECK(!sdpa_outgate_head_dim_ok(rx9070, 128));
  CHECK(!sdpa_outgate_head_dim_ok(rx9070, -1));
  CHECK(sdpa_outgate_head_dim_ok(rx9070_no_drv, 128));
  // kSdpaNativeRopeHd256MaxKeys is the kernel's own dispatch bound
  // (matrix_k = k_len, primitives.cpp); the cap never exceeds it.
  CHECK(sdpa_online_rope_max_keys(rx9070, 256, true) ==
        kSdpaNativeRopeHd256MaxKeys);
  CHECK(sdpa_online_rope_max_keys(rx9070, 256, true) <= 7168u);

  // The 7168-key HD=256+outgate cap follows the kernel selection:
  // opting the native rope arm out restores the online-softmax
  // regime's 319-key bound, and forcing it on keeps 7168.
  {
    EnvScope scope("MLX_OMARCHY_SDPA_NATIVE_ROPE");
    setenv("MLX_OMARCHY_SDPA_NATIVE_ROPE", "0", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_online_rope_max_keys(rx9070, 256, true) == 319u);
    setenv("MLX_OMARCHY_SDPA_NATIVE_ROPE", "1", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_online_rope_max_keys(rx9070, 256, true) ==
          kSdpaNativeRopeHd256MaxKeys);
  }
  CHECK(sdpa_online_rope_max_keys(rx9070, 256, false) == 0u);
  CHECK(sdpa_online_rope_max_keys(rx9070, 128, false) == 1792u);
  CHECK(sdpa_online_rope_max_keys(rx9070, 128, true) == 0u);
  CHECK(sdpa_online_rope_default(rx9070, 1792u));
  CHECK(!sdpa_online_rope_default(rx9070, 1793u));
  CHECK(sdpa_online_rope_max_keys(rx9070_no_drv, 256, true) == 0u);
  CHECK(sdpa_online_rope_max_keys(rx9070_no_drv, 128, false) == 0u);
  CHECK(!sdpa_online_rope_default(rx9070_no_drv, 512u));

  // Opt-out kill switch reaches the new HD=128 row: _MAX_KEYS=0 turns
  // the route off, and an explicit cap still overrides the default.
  {
    EnvScope scope("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS");
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS", "0", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_online_rope_max_keys(rx9070, 128, false) == 0u);
    CHECK(!sdpa_online_rope_default(rx9070, 512u));
    setenv("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS", "4096", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_online_rope_max_keys(rx9070, 128, false) == 4096u);
    CHECK(sdpa_online_rope_default(rx9070, 2048u));
  }
}

TEST_CASE("capsim bmg g21 coalesced gdn decode default") {
  using namespace omarchy;
  const std::string b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)";

  // f32-A_log GQA (hk != hv) is the admitted route; bf16 A_log and
  // equal-head shapes stay off (BMG admission is f32-only, matching
  // the G13G scoping; receipts comment in device.h).
  CHECK(gdn_decode_coalesced_default(b60, 8, 4));
  CHECK(gdn_decode_coalesced_default(b60, 8, 4, true));
  CHECK(!gdn_decode_coalesced_default(b60, 8, 4, false));
  CHECK(!gdn_decode_coalesced_default(b60, 8, 8));

  // The fused conv+delta+norm Sg32 route and its fast variant stack on
  // the same f32-A_log admission (BMG rows in gdn_conv_coalesced_f32a_
  // default and gdn_conv_sg32_fast_default; +6.7% measured ABBA).
  CHECK(gdn_conv_coalesced_f32a_default(b60));
  CHECK(gdn_conv_sg32_fast_default(b60));
}

// SDPA_SHUFFLE_P twins of the single-ms decode kernels (PR #2473): the
// value phase reads p via subgroupShuffle(p, kk & 31), which needs warp ==
// 32-lane subgroup, so llvmpipe and any subgroup_size != 32 are refused
// outright - even with the env opt-in. Default-on on BMG (B60) only;
// MLX_OMARCHY_SDPA_SHUFFLE_P=0 kills, =1 opts an unmeasured part in.
TEST_CASE("capsim sdpa shuffle p part resolver") {
  using namespace omarchy;
  const std::string b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)";
  const std::string llvmpipe = "llvmpipe (LLVM 19.1.7, 256 bits)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";

  unsetenv("MLX_OMARCHY_SDPA_SHUFFLE_P");
  omarchy::env_note_eval();
  CHECK(sdpa_shuffle_p_default_part(b60, 32u));
  CHECK(!sdpa_shuffle_p_default_part(g14c, 32u));
  CHECK(!sdpa_shuffle_p_default_part(radv, 32u));
  CHECK(!sdpa_shuffle_p_default_part(b60, 64u));
  CHECK(!sdpa_shuffle_p_default_part(llvmpipe, 32u));
  {
    EnvScope scope("MLX_OMARCHY_SDPA_SHUFFLE_P");
    setenv("MLX_OMARCHY_SDPA_SHUFFLE_P", "1", 1);
    omarchy::env_note_eval();
    CHECK(sdpa_shuffle_p_default_part(g14c, 32u));
    CHECK(sdpa_shuffle_p_default_part(b60, 32u));
    // The llvmpipe / subgroup_size != 32 refusal is absolute.
    CHECK(!sdpa_shuffle_p_default_part(llvmpipe, 32u));
    CHECK(!sdpa_shuffle_p_default_part(g14c, 16u));
    setenv("MLX_OMARCHY_SDPA_SHUFFLE_P", "0", 1);
    omarchy::env_note_eval();
    CHECK(!sdpa_shuffle_p_default_part(b60, 32u));
    CHECK(!sdpa_shuffle_p_default_part(g14c, 32u));
  }
  unsetenv("MLX_OMARCHY_SDPA_SHUFFLE_P");
  omarchy::env_note_eval();
}

// RTX 5060 Ti (NVIDIA, driver 620.73.04): the five decode fast paths
// measured bit-exact +3.7% e2e on Qwen3.8-9B-4bit (receipts/
// 2026-12-11-rtx-5060ti-decode-combo.md). ResNorm Vec4 stays scoped to
// the measured D=4096 width; SwiGLU keeps its N % 1024 gate.
TEST_CASE("capsim rtx 5060 ti decode fast-path defaults") {
  using namespace omarchy;
  const std::string nv = "NVIDIA GeForce RTX 5060 Ti";
  const std::string nv_other = "NVIDIA GeForce RTX 4090";

  CHECK(qmm_g14c_multi_r2s16_default_part(nv));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv_other));
  CHECK(qmm_resnorm_vec4_default(nv, 4096u));
  CHECK(!qmm_resnorm_vec4_default(nv, 2048u));
  CHECK(!qmm_resnorm_vec4_default(nv_other, 4096u));
  CHECK(qmm_swiglu_r2s16_default_part(nv, 12288u));
  CHECK(!qmm_swiglu_r2s16_default_part(nv, 9728u));
  CHECK(!qmm_swiglu_r2s16_default_part(nv_other, 12288u));
  CHECK(qmm_fast_only_default_part(nv));
  CHECK(!qmm_fast_only_default_part(nv_other));
  CHECK(qmm_g14c_fast_only_default_part(nv));
  CHECK(!qmm_g14c_fast_only_default_part(nv_other));

  // Every row stays env-vetoable.
  {
    EnvScope scope("MLX_OMARCHY_MULTI_R2S16");
    setenv("MLX_OMARCHY_MULTI_R2S16", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_g14c_multi_r2s16_default_part(nv));
  }
  {
    EnvScope scope("MLX_OMARCHY_RESNORM_VEC4");
    setenv("MLX_OMARCHY_RESNORM_VEC4", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_resnorm_vec4_default(nv, 4096u));
  }
  {
    EnvScope scope("MLX_OMARCHY_SWIGLU_R2S16");
    setenv("MLX_OMARCHY_SWIGLU_R2S16", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_swiglu_r2s16_default_part(nv, 12288u));
  }
  {
    EnvScope scope("MLX_OMARCHY_QMM_FAST_ONLY");
    setenv("MLX_OMARCHY_QMM_FAST_ONLY", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_fast_only_default_part(nv));
  }
  {
    EnvScope scope("MLX_OMARCHY_G14C_FAST_ONLY");
    setenv("MLX_OMARCHY_G14C_FAST_ONLY", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_g14c_fast_only_default_part(nv));
  }
}

// RTX 5060 Ti QKV multi-weight R2S16: width-scoped (receipts/
// 2026-12-18-rtx5060ti-multi-r2s16-k-gate). Isolated on one binary, the
// generic R2S8W2 3w tile wins at K=2048 and K=2560 and R2S16 wins at K=4096,
// all with identical logprobs. Only the two measured widths move; unmeasured
// widths and an unknown width keep R2S16, and no other part reads k.
TEST_CASE("capsim rtx 5060 ti multi r2s16 width gate") {
  using namespace omarchy;
  const std::string nv = "NVIDIA GeForce RTX 5060 Ti";
  const std::string nv_other = "NVIDIA GeForce RTX 4090";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g15g = "Apple M2 (G15G)";
  const std::string rdna4 = "AMD Radeon RX 9070 (RADV GFX1201)";

  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 2048u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 2560u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 4096u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 3072u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 1024u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv, 0u));
  CHECK(qmm_g14c_multi_r2s16_default_part(nv));

  // Nothing outside the 5060 Ti reads the width.
  CHECK(qmm_g14c_multi_r2s16_default_part(g14c, 2560u));
  CHECK(qmm_g14c_multi_r2s16_default_part(g14c, 2048u));
  CHECK(qmm_g14c_multi_r2s16_default_part(g13c, 2560u));
  CHECK(qmm_g14c_multi_r2s16_default_part(rdna4, 2560u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(g15g, 4096u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv_other, 4096u));
  CHECK(!qmm_g14c_multi_r2s16_default_part(nv_other, 2560u));

  // The env override wins over the width rule in both directions.
  {
    EnvScope scope("MLX_OMARCHY_MULTI_R2S16");
    setenv("MLX_OMARCHY_MULTI_R2S16", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_g14c_multi_r2s16_default_part(nv, 2560u));
    CHECK(qmm_g14c_multi_r2s16_default_part(nv, 2048u));
    CHECK(qmm_g14c_multi_r2s16_default_part(nv_other, 2560u));
    setenv("MLX_OMARCHY_MULTI_R2S16", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 4096u));
    CHECK(!qmm_g14c_multi_r2s16_default_part(nv, 0u));
    CHECK(!qmm_g14c_multi_r2s16_default_part(g14c, 2560u));
  }
  omarchy::env_note_eval();
}

// Paired rope+RMSNorm decode-row default: on only on the part where the
// ABBA landed (RTX 5060 Ti, ~209.2 vs ~207.2 med decode_tps, bit-exact),
// off on a non-verified NVIDIA sibling and on every Apple part.
TEST_CASE("capsim rope-norm pair decode default") {
  using namespace omarchy;
  CHECK(rope_norm_pair_decode_default_part("NVIDIA GeForce RTX 5060 Ti"));
  CHECK(!rope_norm_pair_decode_default_part("NVIDIA GeForce RTX 4090"));
  CHECK(!rope_norm_pair_decode_default_part("Apple M1 Max (G13C B1)"));
}

// CMAT16 qmm prefill m floors (receipts/
// 2026-12-11-rtx-5060ti-cmat16-min-m.md): RADV GFX120 keeps 64, the
// RTX 5060 Ti's measured crossover is 80 (CMAT16 loses at m=64, wins
// from 80 up), and every other part keeps the RDNA3 fallback 1024.
// The env override still wins on all three.
TEST_CASE("capsim cmat16 min_m per-device floors") {
  CHECK(omarchy::qmm_cmat16_min_m_requested(
            "AMD Radeon RX 9070 (RADV GFX1201)") == 64u);
  CHECK(omarchy::qmm_cmat16_min_m_requested(
            "NVIDIA GeForce RTX 5060 Ti") == 80u);
  CHECK(omarchy::qmm_cmat16_min_m_requested("Apple M1 Max (G13C B1)") ==
        1024u);
  {
    EnvScope scope("MLX_OMARCHY_QMM_CMAT16_MIN_M");
    // Env reads are cached per eval boundary (device.h env_str/env_note_eval):
    // the default checks above populated this epoch's entry for the variable,
    // so a bare setenv() here is invisible and both arms would read the
    // default back. Cross the boundary after each change, and once more after
    // the scope restores, so the override cannot leak into later cases.
    setenv("MLX_OMARCHY_QMM_CMAT16_MIN_M", "1", 1);
    omarchy::env_note_eval();
    CHECK(omarchy::qmm_cmat16_min_m_requested(
              "NVIDIA GeForce RTX 5060 Ti") == 1u);
    setenv("MLX_OMARCHY_QMM_CMAT16_MIN_M", "99999", 1);
    omarchy::env_note_eval();
    CHECK(omarchy::qmm_cmat16_min_m_requested(
              "AMD Radeon RX 9070 (RADV GFX1201)") == 99999u);
  }
  omarchy::env_note_eval();
}

// RTX 5060 Ti NAX prefill admissions (receipts/
// 2026-12-11-rtx-5060ti-nax-prefill.md): the fused bf16 16x16x16
// coopmat qmm and GDN prefill arms, measured +31.7%/+43% e2e prefill
// bit-exact vs the CMAT16 arm at pp=1024/1537. The qmm default is now
// capability-gated (Main directive 2026-12-20): unset returns true for
// every device name and the dispatch caps decide; the GDN arm keeps its
// measured-parts name list.
TEST_CASE("capsim rtx 5060 ti nax prefill defaults") {
  using namespace omarchy;
  const std::string nv = "NVIDIA GeForce RTX 5060 Ti";
  const std::string nv_other = "NVIDIA GeForce RTX 4090";

  CHECK(qmm_prefill_nax_bf16_default_part(nv));
  CHECK(qmm_prefill_nax_bf16_default_part(nv_other));
  CHECK(gdn_prefill_coopmat16_nax_default_part(nv));
  CHECK(!gdn_prefill_coopmat16_nax_default_part(nv_other));

  // Both rows stay env-vetoable.
  {
    EnvScope scope("MLX_OMARCHY_QMM_NAX_BF16");
    setenv("MLX_OMARCHY_QMM_NAX_BF16", "0", 1);
    omarchy::env_note_eval();
    CHECK(!qmm_prefill_nax_bf16_default_part(nv));
    CHECK(!qmm_prefill_nax_bf16_default_part(nv_other));
    setenv("MLX_OMARCHY_QMM_NAX_BF16", "1", 1);
    omarchy::env_note_eval();
    CHECK(qmm_prefill_nax_bf16_default_part(nv_other));
  }
  {
    EnvScope scope("MLX_OMARCHY_GDN_PREFILL_NAX_BF16");
    setenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16", "0", 1);
    omarchy::env_note_eval();
    CHECK(!gdn_prefill_coopmat16_nax_default_part(nv));
    setenv("MLX_OMARCHY_GDN_PREFILL_NAX_BF16", "1", 1);
    omarchy::env_note_eval();
    CHECK(gdn_prefill_coopmat16_nax_default_part(nv_other));
  }
}

// G17C (M5 Max) hybrid NAX selector floor (Workbook #136 / Joshua
// #14830, live op-level ABBA 2026-12-21): simdgroup batch kernels win
// the decode/verify band M<=8 while the NAX 64x64 tile wins M=9..15 by
// 10..36% on every affine projection tested, so the bf16/f16 QMM
// prefill floor is 9 on G17C and 16 everywhere else.
TEST_CASE("capsim qmm nax min_m per-device floors") {
  using namespace omarchy;
  CHECK(qmm_prefill_nax_min_m_part("Apple M5 Max (G17C B1)") == 9);
  CHECK(qmm_prefill_nax_min_m_part("Apple M1 Max (G13C B1)") == 16);
  CHECK(qmm_prefill_nax_min_m_part(
            "AMD Radeon RX 9070 (RADV GFX1201)") == 16);
  CHECK(qmm_prefill_nax_min_m_part(
            "NVIDIA GeForce RTX 5060 Ti") == 16);
  CHECK(qmm_prefill_nax_min_m_requested("Apple M5 Max (G17C B1)") == 9);
  {
    EnvScope scope("MLX_OMARCHY_QMM_NAX_MIN_M");
    // Env reads are cached per eval boundary (see the cmat16 floor
    // case above); cross the boundary after each change.
    setenv("MLX_OMARCHY_QMM_NAX_MIN_M", "16", 1);
    omarchy::env_note_eval();
    CHECK(qmm_prefill_nax_min_m_requested("Apple M5 Max (G17C B1)") ==
          16);
    setenv("MLX_OMARCHY_QMM_NAX_MIN_M", "4", 1);
    omarchy::env_note_eval();
    CHECK(qmm_prefill_nax_min_m_requested(
              "Apple M1 Max (G13C B1)") == 4);
  }
  omarchy::env_note_eval();
}

// MessageGatePreDown kernel select (primitives.cpp eval_gpu):
// MLX_OMARCHY_MG_PREDOWN pins row|token|tile|pair; unset picks pair when
// the R/D/shared-memory floors are met, then token, then the row kernel;
// a pinned-but-ineligible or unknown value falls back to row. At the
// fixed test shapes the shared-memory axis the profile supplies is the
// only mover between profiles.
TEST_CASE("inkling message_gate_pre_down selector routes per the profile") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const auto& c = caps();
  if (!c.shader_int16 || !c.storage_buffer_16bit_access) {
    // down_w is bf16: the fused kernels and the dtype cast need 16-bit
    // storage
    std::cout << "[capsim mg-predown] profile=" << g_profile
              << " no 16-bit storage, composed route only\n";
    return;
  }
  if (c.max_compute_work_group_invocations < 256u ||
      c.max_compute_work_group_size[0] < 256u ||
      c.max_compute_shared_memory_size < 2048u) {
    // use_fallback composes the op below these floors; no custom kernel
    // stamps.
    std::cout << "[capsim mg-predown] profile=" << g_profile
              << " fused kernels unbacked, composed route\n";
    return;
  }
  const bool tile_ok = c.max_compute_shared_memory_size >= 18944u;
  const bool token_ok = c.max_compute_shared_memory_size >= 18432u;
  const bool pair_ok = c.max_compute_shared_memory_size >= 20496u;
  const bool fast_part =
      omarchy::inkling_mg_predown_fast_part(c.device_name);
  // BMG keeps the plain vec4 build by default; the selector mirror must
  // apply the same R2 part default as eval_gpu.
  const bool r2_part =
      omarchy::inkling_mg_predown_r2_default_part(c.device_name);
  // Wave 9A: on non-fast parts at N >= 3, subgroup-32 batch_sg32 preempts
  // legacy batch when the profile claims sg32 + SHUFFLE_RELATIVE + wg>=256 +
  // smem>=8256 (throwing a named capsim refusal if hardware cannot back it);
  // legacy batch takes N=2..8 only when !batch_sg32_ok. Both now stand behind
  // the row-invariant route: with D <= 3072, N=2..8 run the N=1 vec4 kernels
  // once per token when claimed (MLX_OMARCHY_INKLING_MG_ROWINV unset). Every
  // unset-selector cell below uses N=8 (plus an explicit N=2 check).
  const auto& h_caps = hw();
  constexpr uint32_t kMgPreDownBatchSg32SharedBytes = (8u * 256u + 16u) * 4u;
  const bool batch_sg32_claimed =
      (c.subgroup_size == 32u || c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0u &&
      c.max_compute_work_group_invocations >= 256u &&
      c.max_compute_work_group_size[0] >= 256u &&
      c.max_compute_shared_memory_size >= kMgPreDownBatchSg32SharedBytes;
  const bool batch_sg32_backed =
      (h_caps.subgroup_size == 32u ||
       h_caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (h_caps.subgroup_operations &
       VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) != 0u &&
      h_caps.max_compute_work_group_invocations >= 256u &&
      h_caps.max_compute_work_group_size[0] >= 256u &&
      h_caps.max_compute_shared_memory_size >= kMgPreDownBatchSg32SharedBytes;
  const bool batch_sg32_picks = batch_sg32_claimed && !fast_part;
  const bool batch_picks = !fast_part && !batch_sg32_picks;
  const int64_t row_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownBF16);
  const int64_t tok_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownTokenBF16);
  const int64_t tile_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownTileBF16);
  const int64_t pair_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownPairBF16);
  const int64_t batch_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownBatchBF16);
  const int64_t batch_sg32_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownBatchSg32BF16);
  const int64_t vec4_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownVec4Sg32BF16);
  const int64_t batch4_vec4_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownBatch4Vec4Sg32BF16);
  const int64_t vec4_r2_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownR2Vec4Sg32BF16);
  const int64_t batch4_vec4_r2_id = static_cast<int64_t>(
      omarchy::ComputeKernel::InklingMessageGatePreDownBatch4R2Vec4Sg32BF16);
  constexpr uint32_t kMgPreDownVec4SharedBytes = 384u;
  constexpr uint32_t kMgPreDownVec4R2SharedBytes = 512u;
  const bool vec4_claimed =
      (c.subgroup_size == 32u || c.subgroup_size_32_admitted_max_wg >= 256u) &&
      (c.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      c.max_compute_work_group_invocations >= 256u &&
      c.max_compute_work_group_size[0] >= 256u &&
      c.max_compute_shared_memory_size >= kMgPreDownVec4SharedBytes;
  const bool vec4_backed =
      (h_caps.subgroup_size == 32u ||
       h_caps.subgroup_size_32_admitted_max_wg >= 256u) &&
      (h_caps.subgroup_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u &&
      h_caps.max_compute_work_group_invocations >= 256u &&
      h_caps.max_compute_work_group_size[0] >= 256u &&
      h_caps.max_compute_shared_memory_size >= kMgPreDownVec4SharedBytes;
  const bool vec4_r2_claimed =
      vec4_claimed &&
      c.max_compute_shared_memory_size >= kMgPreDownVec4R2SharedBytes;
  const bool vec4_r2_backed =
      vec4_backed &&
      h_caps.max_compute_shared_memory_size >= kMgPreDownVec4R2SharedBytes;
  const bool vec4_picks = vec4_claimed && !fast_part;
  const bool vec4_r2_picks = vec4_r2_claimed && !fast_part && r2_part;

  auto run = [&](const char* sel,
                 const array& h,
                 const array& m,
                 const array& w) {
    if (sel != nullptr) {
      setenv("MLX_OMARCHY_MG_PREDOWN", sel, 1);
      omarchy::env_note_eval();
    } else {
      unsetenv("MLX_OMARCHY_MG_PREDOWN");
      omarchy::env_note_eval();
    }
    array out = fast::inkling_message_gate_pre_down(
        h, m, w, 1e-6f, stream);
    std::string error = evaluation_error(out);
    unsetenv("MLX_OMARCHY_MG_PREDOWN");
    omarchy::env_note_eval();
    REQUIRE_MESSAGE(error.empty(), error);
    omarchy::get_command_encoder(stream).synchronize();
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };

  auto check_sg32_refusal = [&](const char* sel,
                                const array& h,
                                const array& m,
                                const array& w) {
    if (sel != nullptr) {
      setenv("MLX_OMARCHY_MG_PREDOWN", sel, 1);
      omarchy::env_note_eval();
    } else {
      unsetenv("MLX_OMARCHY_MG_PREDOWN");
      omarchy::env_note_eval();
    }
    array out = fast::inkling_message_gate_pre_down(
        h, m, w, 1e-6f, stream);
    std::string error = evaluation_error(out);
    unsetenv("MLX_OMARCHY_MG_PREDOWN");
    omarchy::env_note_eval();
    REQUIRE(error.find("capability simulation") != std::string::npos);
    REQUIRE(error.find("InklingMessageGatePreDownBatchSg32BF16") !=
        std::string::npos);
  };

  auto check_vec4_refusal = [&](const char* sel,
                                const char* kname,
                                const array& h,
                                const array& m,
                                const array& w) {
    if (sel != nullptr) {
      setenv("MLX_OMARCHY_MG_PREDOWN", sel, 1);
      omarchy::env_note_eval();
    } else {
      unsetenv("MLX_OMARCHY_MG_PREDOWN");
      omarchy::env_note_eval();
    }
    array out = fast::inkling_message_gate_pre_down(
        h, m, w, 1e-6f, stream);
    std::string error = evaluation_error(out);
    unsetenv("MLX_OMARCHY_MG_PREDOWN");
    omarchy::env_note_eval();
    REQUIRE(error.find("capability simulation") != std::string::npos);
    REQUIRE(error.find(kname) != std::string::npos);
  };

  // Unset selector with N > 1: the N=1 vec4 kernels once per token when
  // claimed and D <= 3072, else the pre-change chain the caller passes.
  auto check_rows = [&](const array& h,
                        const array& m,
                        const array& w,
                        bool d_ok,
                        int64_t fallback_id) {
    const bool r2 = d_ok && vec4_r2_picks;
    const bool v4 = d_ok && !vec4_r2_picks && vec4_picks;
    if (r2 && !vec4_r2_backed) {
      check_vec4_refusal(
          nullptr, "InklingMessageGatePreDownR2Vec4Sg32BF16", h, m, w);
    } else if (v4 && !vec4_backed) {
      check_vec4_refusal(
          nullptr, "InklingMessageGatePreDownVec4Sg32BF16", h, m, w);
    } else if (!r2 && !v4 && batch_sg32_picks && !batch_sg32_backed) {
      check_sg32_refusal(nullptr, h, m, w);
    } else {
      CHECK_EQ(
          run(nullptr, h, m, w), r2 ? vec4_r2_id : (v4 ? vec4_id : fallback_id));
    }
  };

  // R=64, D=2304: the Inkling-2-Mini dims; eligibility reduces to the
  // shared-memory floors.
  array h = random::normal(Shape{8, 2304}, float32, std::nullopt, stream);
  array m = random::normal(Shape{8, 2304}, float32, std::nullopt, stream);
  array w = astype(
      random::normal(Shape{64, 2 * 2304}, float32, std::nullopt, stream),
      bfloat16, stream);
  eval({h, m, w});
  omarchy::get_command_encoder(stream).synchronize();
  check_rows(
      h,
      m,
      w,
      true,
      batch_sg32_picks
          ? batch_sg32_id
          : (batch_picks ? batch_id
                         : (pair_ok && fast_part
                                ? pair_id
                                : (token_ok && fast_part ? tok_id : row_id))));
  if (batch_sg32_claimed && !batch_sg32_backed) {
    check_sg32_refusal("batch_sg32", h, m, w);
  } else {
    CHECK_EQ(run("batch_sg32", h, m, w), batch_sg32_claimed ? batch_sg32_id : row_id);
  }
  CHECK_EQ(run("pair", h, m, w), pair_ok ? pair_id : row_id);
  CHECK_EQ(run("token", h, m, w), token_ok ? tok_id : row_id);
  CHECK_EQ(run("tile", h, m, w), tile_ok ? tile_id : row_id);
  CHECK_EQ(run("batch", h, m, w), batch_id);
  CHECK_EQ(run("row", h, m, w), row_id);
  CHECK_EQ(run("bogus", h, m, w), row_id);

  // N=2 takes the same per-token vec4 route; the batch4 vec4 kernels stay
  // reachable through the selector, and legacy batch stands behind both.
  array h2 = random::normal(Shape{2, 2304}, float32, std::nullopt, stream);
  array m2 = random::normal(Shape{2, 2304}, float32, std::nullopt, stream);
  eval({h2, m2});
  omarchy::get_command_encoder(stream).synchronize();
  check_rows(
      h2,
      m2,
      w,
      true,
      !fast_part ? batch_id
                 : (pair_ok && fast_part
                        ? pair_id
                        : (token_ok && fast_part ? tok_id : row_id)));
  if (vec4_claimed && !vec4_backed) {
    check_vec4_refusal(
        "batch4_vec4",
        "InklingMessageGatePreDownBatch4Vec4Sg32BF16",
        h2,
        m2,
        w);
  } else {
    CHECK_EQ(
        run("batch4_vec4", h2, m2, w),
        vec4_claimed ? batch4_vec4_id : row_id);
  }
  // N=1 uses vec4_r2 (when R>=2 and smem>=512) or vec4 on non-fast parts.
  array h1 = random::normal(Shape{1, 2304}, float32, std::nullopt, stream);
  array m1 = random::normal(Shape{1, 2304}, float32, std::nullopt, stream);
  eval({h1, m1});
  omarchy::get_command_encoder(stream).synchronize();
  if (vec4_r2_picks && !vec4_r2_backed) {
    check_vec4_refusal(
        nullptr, "InklingMessageGatePreDownR2Vec4Sg32BF16", h1, m1, w);
  } else if (!vec4_r2_picks && vec4_picks && !vec4_backed) {
    check_vec4_refusal(
        nullptr, "InklingMessageGatePreDownVec4Sg32BF16", h1, m1, w);
  } else {
    CHECK_EQ(
        run(nullptr, h1, m1, w),
        vec4_r2_picks
            ? vec4_r2_id
            : (vec4_picks
                   ? vec4_id
                   : (pair_ok && fast_part
                          ? pair_id
                          : (token_ok && fast_part ? tok_id : row_id))));
  }
  if (vec4_claimed && !vec4_backed) {
    check_vec4_refusal(
        "vec4", "InklingMessageGatePreDownVec4Sg32BF16", h1, m1, w);
  } else {
    CHECK_EQ(run("vec4", h1, m1, w), vec4_claimed ? vec4_id : row_id);
  }

  // D=4096 drops pair regardless of the shared-memory budget, and the vec4
  // kernels (D <= 3072); unset then picks token when its floor is met, else
  // row (batch_sg32/batch still preempt both on non-fast parts).
  array h4 = random::normal(Shape{8, 4096}, float32, std::nullopt, stream);
  array m4 = random::normal(Shape{8, 4096}, float32, std::nullopt, stream);
  array w4 = astype(
      random::normal(Shape{64, 2 * 4096}, float32, std::nullopt, stream),
      bfloat16, stream);
  eval({h4, m4, w4});
  omarchy::get_command_encoder(stream).synchronize();
  check_rows(
      h4,
      m4,
      w4,
      false,
      batch_sg32_picks
          ? batch_sg32_id
          : (batch_picks ? batch_id
                         : (token_ok && fast_part ? tok_id : row_id)));
  CHECK_EQ(run("pair", h4, m4, w4), row_id);

  // R=128 drops the pair/token/tile variants: the row kernel stands on the
  // measured-fast part, and the per-token vec4 kernels (no R bound), then
  // batch_sg32/batch, preempt elsewhere.
  array w128 = astype(
      random::normal(Shape{128, 2 * 2304}, float32, std::nullopt, stream),
      bfloat16, stream);
  eval(w128);
  omarchy::get_command_encoder(stream).synchronize();
  check_rows(
      h,
      m,
      w128,
      true,
      batch_sg32_picks ? batch_sg32_id : (batch_picks ? batch_id : row_id));

  std::cout << "[capsim mg-predown] profile=" << g_profile
            << " smem=" << c.max_compute_shared_memory_size << " -> "
            << (vec4_r2_picks
                    ? (vec4_r2_backed ? "vec4_r2" : "vec4_r2(refused)")
                    : vec4_picks
                    ? (vec4_backed ? "vec4" : "vec4(refused)")
                    : batch_sg32_picks
                    ? (batch_sg32_backed ? "batch_sg32" : "batch_sg32(refused)")
                    : (batch_picks ? "batch"
                                   : (pair_ok && fast_part
                                          ? "pair"
                                          : (token_ok && fast_part ? "token"
                                                                   : "row"))))
            << "\n";
}

// BEY-05 (Main 2026-12-02): the G13C lm_head probe cells need env force-on
// for the ResNormVec4 R2S16/R2S32 routes that the device tables exclude on
// G13C. The in-body overrides (the D4096_MIDSB pattern) must win over the
// device tables in both directions and restore cleanly via EnvScope.
TEST_CASE("BEY-05 G13C resnorm env force-on overrides") {
  using namespace omarchy;
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g14c = "Apple M2 Max (G14C B1)";

  EnvScope vec4("MLX_OMARCHY_RESNORM_VEC4");
  EnvScope r2s32("MLX_OMARCHY_RESNORM_R2S32");

  // Unset: the device tables rule - 2048 off on G13C; the 4096 carve-outs on,
  // and R2S32W2 stays G14C-only (2048 and 4096 alike).
  unsetenv("MLX_OMARCHY_RESNORM_VEC4");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_RESNORM_R2S32");
  omarchy::env_note_eval();
  CHECK(!qmm_resnorm_vec4_default(g13c));
  CHECK(!qmm_resnorm_r2s32_default(g13c, 2048u));
  // The pre-existing G13C@4096 default-on carve-outs stay on under unset
  // env (R2S32W2 and Vec4 at the 4096 width); only 2048 is off on G13C.
  CHECK(qmm_resnorm_r2s32_default(g13c, 4096u));
  CHECK(qmm_resnorm_vec4_default(g13c, 4096u));
  CHECK(qmm_resnorm_r2s32_default(g14c, 2048u));

  // =0 force-disables everywhere, winning over the device tables - both
  // overload shapes, including the two-arg vec4 route at the G13C 4096
  // width that the device-table path would otherwise allow.
  setenv("MLX_OMARCHY_RESNORM_VEC4", "0", 1);
  omarchy::env_note_eval();
  setenv("MLX_OMARCHY_RESNORM_R2S32", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_resnorm_vec4_default(g14c));
  CHECK(!qmm_resnorm_r2s32_default(g14c, 2048u));
  CHECK(!qmm_resnorm_r2s32_default(g13c, 2048u));
  // =0 also kills the pre-existing G13C@4096 default-on carve-outs.
  CHECK(!qmm_resnorm_vec4_default(g13c, 4096u));

  // =1 force-enables on any device: the BEY-05 G13C lm_head probe cells
  // (Vec4 alone, and R2S32W2 at the 2048 lm_head width with or without
  // Vec4 paired).
  setenv("MLX_OMARCHY_RESNORM_VEC4", "1", 1);
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_RESNORM_R2S32");
  omarchy::env_note_eval();
  CHECK(qmm_resnorm_vec4_default(g13c));
  unsetenv("MLX_OMARCHY_RESNORM_VEC4");
  omarchy::env_note_eval();
  setenv("MLX_OMARCHY_RESNORM_R2S32", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_resnorm_r2s32_default(g13c, 2048u));
  CHECK(qmm_resnorm_r2s32_default(g13c, 4096u));
  setenv("MLX_OMARCHY_RESNORM_VEC4", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_resnorm_r2s32_default(g13c, 2048u));
}

// QMM_W2_PIPE twins of the plain-W2 G13C hot tiles (swiglu R2S19W2FastP2,
// resnorm D2560 R2S10W2VecFastP2): env-opt-in only — the 16-inch M1 Max G13C ABBA
// falsified the default (resnorm-P2 -7.5%, swiglu-P2 neutral), so no
// device takes the pipelined tiles unless the env asks for them.
TEST_CASE("BEY-05 G13C w2 pipelined tile picks") {
  using namespace omarchy;
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g14c = "Apple M2 Max (G14C B1)";

  EnvScope sw_p2("MLX_OMARCHY_SWIGLU_R2S19_P2");
  EnvScope rn_p2("MLX_OMARCHY_RESNORM_D2560_P2");
  unsetenv("MLX_OMARCHY_SWIGLU_R2S19_P2");
  omarchy::env_note_eval();
  unsetenv("MLX_OMARCHY_RESNORM_D2560_P2");
  omarchy::env_note_eval();

  // Unset: every part keeps the serial tiles.
  CHECK(!qmm_swiglu_r2s19_p2_want(g13c));
  CHECK(!qmm_resnorm_d2560_p2_want(g13c));
  CHECK(!qmm_swiglu_r2s19_p2_want(g14c));
  CHECK(!qmm_resnorm_d2560_p2_want(g14c));

  // =1 opts any part in; =0 and the empty string behave as unset.
  setenv("MLX_OMARCHY_SWIGLU_R2S19_P2", "1", 1);
  omarchy::env_note_eval();
  setenv("MLX_OMARCHY_RESNORM_D2560_P2", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_swiglu_r2s19_p2_want(g13c));
  CHECK(qmm_resnorm_d2560_p2_want(g13c));
  CHECK(qmm_swiglu_r2s19_p2_want(g14c));
  CHECK(qmm_resnorm_d2560_p2_want(g14c));
  setenv("MLX_OMARCHY_SWIGLU_R2S19_P2", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_swiglu_r2s19_p2_want(g13c));
  setenv("MLX_OMARCHY_SWIGLU_R2S19_P2", "", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_swiglu_r2s19_p2_want(g13c));
}

// QMM_W2_PIPE twin of the 256-lane R2S8 resnorm fast tile
// (QmmVecQ4ResNormBF16R2S8W2VecFastP2), the fallback for every
// non-2560 resnorm-fold width: default ON for RADV GFX1201 (the
// measured RX 9070 ABBA part); the env veto/opt-in overrides.
TEST_CASE("resnorm r2s8 pipelined p2 default part") {
  using namespace omarchy;
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string llp = "llvmpipe (LLVM 15.0.6, 256 bits)";

  EnvScope p2("MLX_OMARCHY_RESNORM_R2S8_P2");
  unsetenv("MLX_OMARCHY_RESNORM_R2S8_P2");
  omarchy::env_note_eval();

  // Unset: RADV GFX1201 takes the pipelined tile; other parts keep the
  // serial-load variant.
  CHECK(qmm_resnorm_r2s8_p2_default_part(radv));
  CHECK(!qmm_resnorm_r2s8_p2_default_part(g14c));
  CHECK(!qmm_resnorm_r2s8_p2_default_part(llp));

  // =1 opts any part in; =0 and the empty string behave as a veto /
  // unset respectively (=0 vetoes even the RADV default).
  setenv("MLX_OMARCHY_RESNORM_R2S8_P2", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_resnorm_r2s8_p2_default_part(g14c));
  CHECK(qmm_resnorm_r2s8_p2_default_part(llp));
  setenv("MLX_OMARCHY_RESNORM_R2S8_P2", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_resnorm_r2s8_p2_default_part(radv));
}

// QMM_W2_PIPE twin of the 1024-lane R2S32W2 fast swiglu tile
// (QmmVecQ4SwigluBF16R2S32W2FastP2): default ON for RADV GFX1201 (RX 9070,
// -5.7% swiglu kernel ticks, receipts/2026-12-16-vibe-rx9070-swiglu-r2s32-p2);
// every other part keeps the serial-load variant. The env is tri-state:
// =1 opts any part in, =0 vetoes even the RADV default, and an empty string
// behaves as unset (part default).
TEST_CASE("swiglu r2s32 pipelined p2 default part") {
  using namespace omarchy;
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string radv_no_drv = "AMD Radeon RX 9070";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)";
  const std::string llp = "llvmpipe (LLVM 15.0.6, 256 bits)";

  EnvScope p2("MLX_OMARCHY_SWIGLU_R2S32_P2");
  unsetenv("MLX_OMARCHY_SWIGLU_R2S32_P2");
  omarchy::env_note_eval();

  // Unset: only RADV GFX1201 (driver string present) takes the pipelined
  // tile; every other part keeps the serial-load variant.
  CHECK(qmm_swiglu_r2s32_p2_want(radv));
  CHECK(!qmm_swiglu_r2s32_p2_want(radv_no_drv));
  CHECK(!qmm_swiglu_r2s32_p2_want(g14c));
  CHECK(!qmm_swiglu_r2s32_p2_want(b60));
  CHECK(!qmm_swiglu_r2s32_p2_want(llp));

  // =1 opts any part in; =0 vetoes even the RADV default; empty behaves as
  // unset (part default).
  setenv("MLX_OMARCHY_SWIGLU_R2S32_P2", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_swiglu_r2s32_p2_want(g14c));
  CHECK(qmm_swiglu_r2s32_p2_want(b60));
  CHECK(qmm_swiglu_r2s32_p2_want(llp));
  setenv("MLX_OMARCHY_SWIGLU_R2S32_P2", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_swiglu_r2s32_p2_want(radv));
  setenv("MLX_OMARCHY_SWIGLU_R2S32_P2", "", 1);
  omarchy::env_note_eval();
  CHECK(qmm_swiglu_r2s32_p2_want(radv));
  CHECK(!qmm_swiglu_r2s32_p2_want(g14c));
}

// 512-lane RMSNorm-epilogue twin of the pipelined D4096 ResNormVec4 tile
// (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3): same QMM_W2_PIPE dot loop as
// the P2 tile, QMM_RESNORM_D4096_512T epilogue. Its 8-term/16-partial
// reduction tree is a different f32 association order than P2's
// 16-term/8-partial, so it is
// not bit-exact, and llvmpipe executes compute at 16 lanes wide so no
// parity gate can run it - env opt-in only, no device default. The env is
// tri-state: =1 opts any part in, =0 or unset keeps the P2 epilogue, and
// an empty string behaves as unset.
TEST_CASE("resnorm d4096 512-lane epilogue p3 opt-in") {
  using namespace omarchy;
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string radv_no_drv = "AMD Radeon RX 9070";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)";
  const std::string llp = "llvmpipe (LLVM 15.0.6, 256 bits)";

  EnvScope p3("MLX_OMARCHY_RESNORM_D4096_P3");
  unsetenv("MLX_OMARCHY_RESNORM_D4096_P3");
  omarchy::env_note_eval();

  // Unset or empty: no part takes the 512-lane epilogue, RADV included -
  // every part keeps the 256-lane P2 epilogue.
  CHECK(!qmm_resnorm_d4096_p3_want(radv));
  CHECK(!qmm_resnorm_d4096_p3_want(radv_no_drv));
  CHECK(!qmm_resnorm_d4096_p3_want(g14c));
  CHECK(!qmm_resnorm_d4096_p3_want(b60));
  CHECK(!qmm_resnorm_d4096_p3_want(llp));

  // =1 opts any part in; =0 vetoes even an opted-in part.
  setenv("MLX_OMARCHY_RESNORM_D4096_P3", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_resnorm_d4096_p3_want(radv));
  CHECK(qmm_resnorm_d4096_p3_want(g14c));
  CHECK(qmm_resnorm_d4096_p3_want(b60));
  CHECK(qmm_resnorm_d4096_p3_want(llp));
  setenv("MLX_OMARCHY_RESNORM_D4096_P3", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_resnorm_d4096_p3_want(radv));
  setenv("MLX_OMARCHY_RESNORM_D4096_P3", "", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_resnorm_d4096_p3_want(radv));
  CHECK(!qmm_resnorm_d4096_p3_want(g14c));
}

// QMM_W2_PIPE twin of the plain-W2 R2S8W2 fast word tile
// (QmmVecQ4WordSubgroupBF16R2S8W2FastP2): env opt-in on every part. The
// BMG default was falsified by the jw16mbp1-linux Arc Pro B60 matched
// ABBA (-1.1% decode tok/s, bit-exact), matching the swiglu/resnorm P2
// twins. MLX_OMARCHY_WORD_R2S8W2_P2=1 opts in, =0 vetoes.
TEST_CASE("BMG word r2s8w2 pipelined tile pick") {
  using namespace omarchy;
  const std::string b60 = "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";

  EnvScope p2("MLX_OMARCHY_WORD_R2S8W2_P2");
  unsetenv("MLX_OMARCHY_WORD_R2S8W2_P2");
  omarchy::env_note_eval();

  // Unset: every part stays serial (the BMG default was falsified).
  CHECK(!qmm_word_r2s8w2_p2_want(b60));
  CHECK(!qmm_word_r2s8w2_p2_want(g14c));
  CHECK(!qmm_word_r2s8w2_p2_want(radv));

  // =1 opts any part in; =0 vetoes; empty behaves as unset.
  setenv("MLX_OMARCHY_WORD_R2S8W2_P2", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_word_r2s8w2_p2_want(b60));
  CHECK(qmm_word_r2s8w2_p2_want(g14c));
  CHECK(qmm_word_r2s8w2_p2_want(radv));
  setenv("MLX_OMARCHY_WORD_R2S8W2_P2", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_word_r2s8w2_p2_want(b60));
  CHECK(!qmm_word_r2s8w2_p2_want(g14c));
  setenv("MLX_OMARCHY_WORD_R2S8W2_P2", "", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_word_r2s8w2_p2_want(b60));
  CHECK(!qmm_word_r2s8w2_p2_want(g14c));
}

// BEY-05 wire: the lm_head R2S32W2 arm won the matched 16-inch M1 Max ABBA against
// R2S16W2FastMidsbB1 on G13C's measured greedy decode, so G13C is in the
// shared R2S32 default list both lm_head sites consult, while the midsb
// default stays armed on G13C/G13D as the fallback whenever R2S32's
// 1024-lane workgroup is not admitted. G13D keeps its shipped default.
TEST_CASE("BEY-05 G13C lm_head R2S32 default, midsb fallback") {
  using namespace omarchy;
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string g13d = "Apple M1 Max (G13D C0)";
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string llp = "llvmpipe (LLVM 15.0.6, 256 bits)";

  EnvScope midsb("MLX_OMARCHY_LM_R2S16_MIDSB");
  unsetenv("MLX_OMARCHY_LM_R2S16_MIDSB");
  omarchy::env_note_eval();

  CHECK(qmm_lm_r2s32_default(g13c));
  CHECK(!qmm_lm_r2s32_default(g13d));
  CHECK(qmm_lm_r2s32_default(g14c));
  CHECK(!qmm_lm_r2s32_default(llp));

  // The midsb default stays armed on G13C/G13D so a part that cannot
  // admit R2S32's workgroup keeps R2S16, not geometry.word.
  CHECK(qmm_lm_r2s16_midsb_default_part(g13c));
  CHECK(qmm_lm_r2s16_midsb_default_part(g13d));
  CHECK(!qmm_lm_r2s16_midsb_default_part(g14c));

  // The effective R2S32 preference resolves before the midsb default:
  // explicit LM_R2S32=0 on a fully admitted G13C falls back to R2S16,
  // not geometry.word; only a wanted-and-admitted R2S32 pick suppresses
  // the midsb default, and a forced R2S32 suppresses it either way.
  const char* off = "0";
  const char* on = "1";
  CHECK(qmm_lm_r2s32_want(g13c, nullptr));
  CHECK(qmm_lm_r2s32_want(g13c, on));
  CHECK(!qmm_lm_r2s32_want(g13c, off));
  CHECK(!qmm_lm_r2s32_want(g13d, nullptr));
  CHECK(qmm_lm_r2s16_midsb_want(g13c, nullptr, off, true));
  CHECK(qmm_lm_r2s16_midsb_want(g13c, nullptr, nullptr, false));
  CHECK(!qmm_lm_r2s16_midsb_want(g13c, nullptr, nullptr, true));
  CHECK(!qmm_lm_r2s16_midsb_want(g13c, nullptr, on, true));
  CHECK(!qmm_lm_r2s16_midsb_want(g13c, nullptr, on, false));
  CHECK(qmm_lm_r2s16_midsb_want(g13c, on, on, true));
  CHECK(!qmm_lm_r2s16_midsb_want(g13c, off, nullptr, false));
  CHECK(qmm_lm_r2s16_midsb_want(g13d, nullptr, nullptr, false));

  // Workgroup admission boundaries: 512 lanes arms midsb, 1024 arms
  // R2S32W2 — both axes of the bound checked at each boundary.
  CHECK(qmm_lm_wg_fits(512u, 512u, 512u));
  CHECK(!qmm_lm_wg_fits(512u, 511u, 512u));
  CHECK(!qmm_lm_wg_fits(512u, 512u, 511u));
  CHECK(qmm_lm_wg_fits(1024u, 1024u, 1024u));
  CHECK(!qmm_lm_wg_fits(1024u, 512u, 1024u));
  CHECK(!qmm_lm_wg_fits(1024u, 1024u, 512u));

  setenv("MLX_OMARCHY_LM_R2S16_MIDSB", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_lm_r2s16_midsb_default_part(g14c));
  setenv("MLX_OMARCHY_LM_R2S16_MIDSB", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_lm_r2s16_midsb_default_part(g13c));
}

// BEY-02: the 1024-thread lowreg R2S32 lm_head build with mid-loop
// scale/bias issue (QmmVecQ4WordSubgroupBF16R2S32W2FastMidsbB1) is an
// env-only screen arm — the matched G13G ABBA read out bit-exact and
// perf-neutral, so no device default. =1 arms, =0 or unset keeps the
// plain R2S32W2FastB1
// pick; an empty string behaves as unset.
TEST_CASE("BEY-02 lm_head r2s32 midsb screen arm") {
  using namespace omarchy;

  EnvScope midsb("MLX_OMARCHY_LM_R2S32_MIDSB");
  unsetenv("MLX_OMARCHY_LM_R2S32_MIDSB");
  omarchy::env_note_eval();

  const char* unset_env = omarchy::env_str("MLX_OMARCHY_LM_R2S32_MIDSB");
  CHECK(!qmm_lm_r2s32_midsb_want(unset_env));

  setenv("MLX_OMARCHY_LM_R2S32_MIDSB", "1", 1);
  omarchy::env_note_eval();
  CHECK(qmm_lm_r2s32_midsb_want(omarchy::env_str("MLX_OMARCHY_LM_R2S32_MIDSB")));
  setenv("MLX_OMARCHY_LM_R2S32_MIDSB", "0", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_lm_r2s32_midsb_want(omarchy::env_str("MLX_OMARCHY_LM_R2S32_MIDSB")));
  setenv("MLX_OMARCHY_LM_R2S32_MIDSB", "", 1);
  omarchy::env_note_eval();
  CHECK(!qmm_lm_r2s32_midsb_want(omarchy::env_str("MLX_OMARCHY_LM_R2S32_MIDSB")));
}

TEST_CASE("exl3 gemv mr follows the subgroup32 admission gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int in_f = 256;
  const int out_f = 128;
  const int bits = 4;
  const int window = 15;
  const int rows = 2;
  const size_t tlen =
      static_cast<size_t>(in_f / 128) * (out_f / 128) * 64 * bits * 16;
  std::vector<uint16_t> tv(tlen);
  uint32_t s = 99;
  for (auto& v : tv) {
    s = s * 1664525u + 1013904223u;
    v = static_cast<uint16_t>(s >> 16);
  }
  std::vector<uint16_t> scales(in_f > out_f ? in_f : out_f, 0x3C00u);
  array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
  array suh(scales.data(), Shape{in_f}, uint16);
  array svh(scales.data(), Shape{out_f}, uint16);
  std::vector<float> xv(static_cast<size_t>(rows) * in_f, 0.25f);
  array x(xv.data(), Shape{rows, in_f}, float32);

  // The 8x32-lane workgroup needs native subgroupSize == 32 or an
  // admitted pin32 for a 256-lane workgroup. Two refusal arms: the gate
  // itself closed (simulated caps do not claim the axis), or the claim
  // not backed by the runtime hardware (require_backed throws).
  const auto& c = caps();
  const auto& h = hw();
  const bool claimed = c.subgroup_size == 32u ||
      c.subgroup_size_32_admitted_max_wg >= 256u;
  const bool backed = h.subgroup_size == 32u ||
      h.subgroup_size_32_admitted_max_wg >= 256u;
  if (!claimed || !backed) {
    bool threw = false;
    try {
      array y = fast::exl3_gemv_mr(
          x, trellis, suh, svh, in_f, out_f, bits, window, stream);
      eval(y);
    } catch (const std::exception& e) {
      threw = true;
      CHECK_MESSAGE(
          strstr(e.what(), "subgroup") != nullptr,
          "refusal names the axis: ",
          e.what());
    }
    REQUIRE(threw);
    return;
  }

  // Claimed and hardware-backed: the fused kernel dispatches.
  array y = fast::exl3_gemv_mr(
      x, trellis, suh, svh, in_f, out_f, bits, window, stream);
  eval(y);
  CHECK_EQ(y.shape(0), rows);
  CHECK_EQ(y.shape(1), out_f);
}

TEST_CASE("exl3 gemv mr ksplit names its kernels under the subgroup gate") {
  if (!compute_available()) {
    return;
  }
  Stream stream = gpu_stream();
  const int in_f = 256; // in_blocks = 2 -> KSPLIT=2 exercises both kernels
  const int out_f = 128;
  const int bits = 4;
  const int window = 15;
  const int rows = 2;
  const size_t tlen =
      static_cast<size_t>(in_f / 128) * (out_f / 128) * 64 * bits * 16;
  std::vector<uint16_t> tv(tlen);
  uint32_t s = 77;
  for (auto& v : tv) {
    s = s * 1664525u + 1013904223u;
    v = static_cast<uint16_t>(s >> 16);
  }
  std::vector<uint16_t> scales(in_f > out_f ? in_f : out_f, 0x3C00u);
  array trellis(tv.data(), Shape{static_cast<int>(tlen)}, uint16);
  array suh(scales.data(), Shape{in_f}, uint16);
  array svh(scales.data(), Shape{out_f}, uint16);
  std::vector<float> xv(static_cast<size_t>(rows) * in_f, 0.25f);
  array x(xv.data(), Shape{rows, in_f}, float32);

  const auto& c = caps();
  const auto& h = hw();
  const bool claimed = c.subgroup_size == 32u ||
      c.subgroup_size_32_admitted_max_wg >= 256u;
  const bool backed = h.subgroup_size == 32u ||
      h.subgroup_size_32_admitted_max_wg >= 256u;
  auto last_kernel = [] {
    return omarchy::trace::counters().last_dispatched_kernel.load();
  };
  auto n_dispatches = [] {
    return omarchy::trace::counters().vk_compute_dispatches.load();
  };

  REQUIRE(setenv("MLX_OMARCHY_EXL3_MR_KSPLIT", "2", 1) == 0);
  omarchy::env_note_eval();
  const uint64_t before = n_dispatches();

  if (!claimed || !backed) {
    bool threw = false;
    try {
      array y = fast::exl3_gemv_mr(
          x, trellis, suh, svh, in_f, out_f, bits, window, stream);
      eval(y);
    } catch (const std::exception& e) {
      threw = true;
      CHECK_MESSAGE(
          strstr(e.what(), "subgroup") != nullptr,
          "refusal names the axis: ",
          e.what());
      if (claimed) {
        // Claimed-but-unbacked: require_backed names the split partial
        // kernel, not the dormant single-pass one.
        CHECK_MESSAGE(
            strstr(e.what(), "Exl3GemvMrKsplitF32") != nullptr,
            "refusal names the ksplit partial kernel: ",
            e.what());
      }
    }
    REQUIRE(threw);
    REQUIRE(unsetenv("MLX_OMARCHY_EXL3_MR_KSPLIT") == 0);
    omarchy::env_note_eval();
    return;
  }

  // Claimed and backed: the split dispatches partial then reduce. The
  // dispatch-count pin requires the partial kernel to run and the
  // last-kernel pin identifies the reduce.
  array y = fast::exl3_gemv_mr(
      x, trellis, suh, svh, in_f, out_f, bits, window, stream);
  eval(y);
  CHECK_EQ(y.shape(0), rows);
  CHECK_EQ(y.shape(1), out_f);
  CHECK_EQ(n_dispatches() - before, static_cast<uint64_t>(2));
  CHECK_EQ(
      last_kernel(),
      static_cast<int64_t>(
          omarchy::ComputeKernel::Exl3GemvMrKsplitReduceF32));

  // Default arm back on the single-pass kernel.
  REQUIRE(unsetenv("MLX_OMARCHY_EXL3_MR_KSPLIT") == 0);
  omarchy::env_note_eval();
  array y2 = fast::exl3_gemv_mr(
      x, trellis, suh, svh, in_f, out_f, bits, window, stream);
  eval(y2);
  CHECK_EQ(
      last_kernel(),
      static_cast<int64_t>(omarchy::ComputeKernel::Exl3GemvMrF32));
}

TEST_CASE("G14C GQA GDN coalesced and G14C/RADV norm_gated_sg128 row thresholds") {
  using namespace omarchy;
  const std::string g14c = "Apple M2 Max (G14C B1)";
  const std::string radv = "AMD Radeon RX 9070 (RADV GFX1201)";
  const std::string g16s = "Apple M4 Pro (G16S B1)";
  const std::string g13c = "Apple M1 Max (G13C C0)";
  const std::string navi31 = "AMD Radeon RX 7900 XTX (RADV NAVI31)";

  CHECK(gdn_conv_coalesced_default(g14c, 16, 16));
  CHECK(gdn_conv_coalesced_default(g14c, 16, 32));
  CHECK(!gdn_conv_coalesced_default(g13c, 16, 32));

  CHECK(norm_gated_sg128_default(g16s, 32u));
  CHECK(!norm_gated_sg128_default(g14c, 1024u));
  CHECK(norm_gated_sg128_default(g14c, 2048u));
  CHECK(!norm_gated_sg128_default(radv, 2048u));
  CHECK(norm_gated_sg128_default(radv, 4096u));
  CHECK(!norm_gated_sg128_default(g13c, 65536u));
  CHECK(!norm_gated_sg128_default(navi31, 65536u));
}

TEST_CASE("RADV GFX1201 Q4 NAX V2 prefill default part policy") {
  using namespace omarchy;
  CHECK(qmm_prefill_q4_nax_v2_radv_default_part(
      "AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK(!qmm_prefill_q4_nax_v2_radv_default_part(
      "Apple M5 Max (G17C B0)"));
  CHECK(!qmm_prefill_q4_nax_v2_radv_default_part(
      "NVIDIA GeForce RTX 5060 Ti"));
  CHECK(!qmm_prefill_q4_nax_v2_radv_default_part(
      "Intel(R) Arc(TM) Pro B60 Graphics (BMG G21)"));
  CHECK(!qmm_prefill_q4_nax_v2_radv_default_part(
      "AMD Radeon RX 7600 (RADV NAVI33)"));
}

TEST_CASE("RADV GFX1201 Q4 affine gather_qmm V2 default part and min_rpe policy") {
  using namespace omarchy;
  CHECK(gather_qmm_tile_affine_q4_v2_radv_default_part(
      "AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK(!gather_qmm_tile_affine_q4_v2_radv_default_part(
      "Apple M5 Max (G17C B0)"));
  CHECK(!gather_qmm_tile_affine_q4_v2_radv_default_part(
      "NVIDIA GeForce RTX 5060 Ti"));
  CHECK(!gather_qmm_tile_affine_q4_v2_radv_default_part(
      "Intel(R) Arc(TM) Pro B60 Graphics (BMG G21)"));
  CHECK(!gather_qmm_tile_affine_q4_v2_radv_default_part(
      "AMD Radeon RX 7600 (RADV NAVI33)"));

  CHECK(gather_qmm_tile_coopmat16_affine_min_rows_per_expert(
      "AMD Radeon RX 9070 (RADV GFX1201)") == 6u);
  CHECK(gather_qmm_tile_coopmat16_affine_min_rows_per_expert(
      "Apple M5 Max (G17C B0)") == 8u);
  CHECK(gather_qmm_tile_coopmat16_affine_min_rows_per_expert(
      "NVIDIA GeForce RTX 5060 Ti") == 8u);
  CHECK(gather_qmm_tile_coopmat16_affine_min_rows_per_expert(
      "AMD Radeon RX 7600 (RADV NAVI33)") == 8u);
}
