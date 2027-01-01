// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/capability_sim.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace mlx::core::omarchy::capsim {
namespace {

constexpr uint32_t kAllSubgroupOps = 0xffffffffu;

// The registry. Each entry is a delta over the discovered hardware
// report; sentinels (-1 / 0 / 0xffffffff) inherit the hardware value so
// a profile pins exactly the axes it represents.
//
// The first two profiles are the two M1 driver builds of record:
//   - honeykrisp_fork, the installed fork with the matrix unit
//     (receipts/hk/2026-09-08-honeykrisp-omarchy-integration.json);
//   - stock_mesa_honeykrisp, Omarchy's Mesa 26.1.7 without
//     VK_KHR_cooperative_matrix.
// The remaining profiles are capability axes on generic silicon: the
// M5/M6 class is unknown until it arrives, so nothing here names a
// future chip; a bring-up adds a row per docs/new-chip-bringup.md.
const SimulationProfile kProfiles[] = {
    {
        "m1-honeykrisp-fork",
        "honeykrisp_fork",
        "Apple M1 reference: the installed Honeykrisp fork with the "
        "8x8x8 fp32 cooperative matrix, subgroup size 32 with "
        "ARITHMETIC/SHUFFLE/SHUFFLE_RELATIVE",
        32,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        1,
        0,
        0,
        0,
        -1,
    },
    {
        "m1-stock-no-coopmat",
        "stock_mesa_honeykrisp",
        "Apple M1 on stock Mesa Honeykrisp: subgroup size 32 with the "
        "full op mask, no cooperative matrix",
        32,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
    },
    {
        "subgroup-size-64",
        "other",
        "Wide-subgroup device: subgroup size 64 with the full op mask, "
        "no cooperative matrix; exercises every == 32 gate falling back",
        64,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
    },
    {
        "small-shared-memory",
        "honeykrisp_fork",
        "M1-fork capability set with shared_memory_limit_bytes cut to "
        "16384: only the 21504-byte SdpaDecodeNative staging gate "
        "flips; the 4096-byte coopmat staging gates stay satisfied",
        32,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        1,
        16384,
        0,
        0,
        -1,
    },
    {
        "smem-pair-unmet",
        "honeykrisp_fork",
        "M1-fork capability set with shared_memory_limit_bytes cut to "
        "19456: the InklingMessageGatePreDown pair budget (20496) is "
        "unmet so the default falls to the token kernel while tile "
        "(18944) and token (18432) stay admitted",
        32,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        1,
        19456,
        0,
        0,
        -1,
    },
    {
        "no-cooperative-matrix",
        "other",
        "Minimal generic device: no cooperative matrix, subgroup size "
        "64, op mask reduced to BASIC|ARITHMETIC; the dense BF16 decode "
        "GEMV SHUFFLE_RELATIVE gate and the subgroup qmm gate both fall "
        "back on op bits alone",
        64,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,
        0xffffffffu ^
            (VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT),
        0,
        0,
        0,
        0,
        -1,
    },
    {
        "workgroup-256",
        "other",
        "Runtime capability set with the compute workgroup limits cut to "
        "256 invocations and 256 in x: the 1024-lane f16 decode SDPA arm "
        "refuses, the 256-lane composition-exact bf16 arm is admitted",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        256,
        256,
        -1,
    },
    {
        "workgroup-128",
        "other",
        "Runtime capability set with the compute workgroup limits cut to "
        "128 invocations and 128 in x: both decode SDPA arms refuse and "
        "decode attention composes",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        128,
        128,
        -1,
    },
    {
        "m1-g13-legacy",
        "honeykrisp_fork",
        "Base-M1 (G13G) device name over the runtime capability set: "
        "every G13-legacy kernel selection (GDN perrow decode, walk "
        "prefetch off) takes its legacy arm; no capability axis changes",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        0,
        0,
        -1,
        "Apple M1 (G13G B1)",
    },
    {
        "m6-g18g",
        "honeykrisp_fork",
        "Apple M6 (G18G) device name over the runtime capability set: "
        "the GDN forward/prefill fused routes compose on the part "
        "(gdn_g18g_composed_default) while raw-gates decode follows the "
        "driver whitelist (gdn_g18g_decode_fused_default_part); no "
        "capability axis changes",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        0,
        0,
        -1,
        "Apple M6 (G18G B1)",
    },
    {
        "m3-g15g",
        "honeykrisp_fork",
        "Apple M3 (G15G) device name over the runtime capability set: "
        "the qmm prefill core-count table reads 10 (apple_gpu_cores); "
        "Borealis parts carry no cooperative matrix",
        -1,
        0,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
        "Apple M3 (G15G B1)",
    },
    {
        "m3-pro-g15s",
        "honeykrisp_fork",
        "Apple M3 Pro (G15S) device name over the runtime capability "
        "set: apple_gpu_cores reads the 18-core top bin; no cooperative "
        "matrix on Borealis",
        -1,
        0,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
        "Apple M3 Pro (G15S B1)",
    },
    {
        "m3-max-g15c",
        "honeykrisp_fork",
        "Apple M3 Max (G15C) device name over the runtime capability "
        "set: apple_gpu_cores reads the 40-core top bin; no cooperative "
        "matrix on Borealis",
        -1,
        0,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
        "Apple M3 Max (G15C B1)",
    },
    {
        "nvidia-c16-coopmat",
        "nvidia_proprietary",
        "NVIDIA-proprietary coopmat list: no same-operand 8x8x8 shapes, "
        "the 16x16x16 fp16-operand subgroup shape present (the CMAT16 "
        "QMM prefill route's axis), subgroup size 32, full op mask",
        32,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
        "NVIDIA GeForce RTX 5060 Ti",
        1,
    },
    {
        // RDNA 4 RADV (RX 9070, GFX1201): native wave64 subgroup, no
        // same-operand 8x8x8 shapes, the 16x16x16 subgroup shapes the
        // wave64 QMM prefill coopmat16 route emits (fp16 operand plus
        // the bf16-operand twin where hardware truth enabled the bf16
        // extension). subgroup_size 64 satisfies the gate's
        // wave64_capable clause directly; a wave32-native part that
        // admits pinning 64 would use the subgroup_size_64_admitted
        // axis instead (DEC-15).
        "rdna4-radv-coopmat16",
        "radeonsi-radv",
        "RDNA 4 RADV (GFX1201/RX 9070): wave64 subgroup, no fp32 8x8x8 "
        "coopmat, the 16x16x16 fp16/bf16-operand subgroup shapes the "
        "wave64 QmmPrefillCoopmatBF16x16 route requires, full op mask",
        64,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
        "AMD Radeon RX 9070 (RADV GFX1201)",
        1,
    },
    {
        "min-storage-buffer-range",
        "other",
        "Vulkan-minimum storage-buffer binding: maxStorageBufferRange "
        "pinned to the 128 MiB spec floor — vocab-scale greedy-head and "
        "lm_head bindings that fit on Apple parts compose instead",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        0,
        0,
        -1,
        nullptr,
        -1,
        134217728ull,
    },
    {
        "storage-range-below-bin",
        "other",
        "maxStorageBufferRange 2^27 - 1, one byte below an allocator size "
        "bin, as 2^31 - 1 is on Honeykrisp: arrays that fit the limit "
        "while their rounded allocation does not",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        0,
        0,
        -1,
        nullptr,
        -1,
        134217727ull,
    },
    {
        "radv-rdna-subgroup64-pin32",
        "radv",
        "RADV/RDNA-class discrete GPU: native subgroup size 64 with the "
        "full op mask, the 16x16x16 fp16 coopmat shape advertised, and a "
        "legal requiredSubgroupSize = 32 pin for workgroups up to 1024 "
        "lanes (maxComputeWorkgroupSubgroups = 32). DEC-45 admission "
        "set: the 32-lane QMV/ResNorm/SwiGLU/*NormApple/Coopmat16 "
        "routes open under the pin",
        64,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        0,
        0,
        0,
        0,
        -1,
        "AMD Radeon RX 9070",
        1,
        0,
        1024,
    },
    {
        "m5-g17c",
        "honeykrisp_fork",
        "Apple M5 Max (G17C B1) device name over a native-32 subgroup "
        "with the fp32 8x8x8 and bf16/fp16 16x16x16 coopmat rows the "
        "deployed M5 driver advertises by default (fGeMM on AGX3C)",
        32,
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        kAllSubgroupOps,
        1,
        0,
        0,
        0,
        -1,
        "Apple M5 Max (G17C B1)",
        1,
        0,
        -1,
        0,
    },
    {
        // A part whose device features drop the 16-bit shader path the
        // one-dispatch subgroup decode SDPA's SPIR-V declares (issue
        // omarchy-mlx#985): the route's gate declines while every other
        // axis inherits the runtime report.
        "no-16bit-storage",
        "other",
        "Generic part without shaderInt16/storageBuffer16BitAccess: "
        "the one-dispatch subgroup decode SDPA (issue #985) refuses "
        "on its feature gate; every other axis inherits the runtime "
        "report",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        0,
        0,
        -1,
        nullptr,
        -1,
        0,
        -1,
        -1,
        0,
    },
    {
        // A part with storageBuffer16BitAccess + shaderFloat16 intact but
        // without shaderInt16: kernels declaring OpCapability Int16 (such as
        // MatmulVecBatch{1..8}F16) must decline and fall back to MatmulF16.
        "no-shader-int16",
        "other",
        "Generic part without shaderInt16 (storageBuffer16BitAccess kept): "
        "exercises Int16-gated FP16 routes falling back to MatmulF16",
        -1,
        0,
        kAllSubgroupOps,
        -1,
        0,
        0,
        0,
        -1,
        nullptr,
        -1,
        0,
        -1,
        -1,
        -1,
        0,
    },
};

std::string lowered(const char* v) {
  std::string s = v ? v : "";
  for (auto& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  // Profile names are lowercase; compare case-insensitively so
  // MLX_OMARCHY_CAPS_SIM=M1-Honeykrisp-Fork still resolves explicitly.
  return s;
}

} // namespace

const std::vector<const SimulationProfile*>& profiles() {
  static std::vector<const SimulationProfile*> table = [] {
    std::vector<const SimulationProfile*> v;
    for (const auto& p : kProfiles) {
      v.push_back(&p);
    }
    return v;
  }();
  return table;
}

const SimulationProfile* find(const std::string& name) {
  const std::string key = lowered(name.c_str());
  for (const auto* p : profiles()) {
    if (key == p->name) {
      return p;
    }
  }
  return nullptr;
}

std::string requested_profile() {
  const char* v = omarchy::env_str("MLX_OMARCHY_CAPS_SIM");
  if (!v || !*v) {
    return {};
  }
  const SimulationProfile* profile = find(v);
  if (!profile) {
    std::string known;
    for (const auto* p : profiles()) {
      known += known.empty() ? p->name : std::string(", ") + p->name;
    }
    throw std::runtime_error(
        "[omarchy] MLX_OMARCHY_CAPS_SIM='" + std::string(v) +
        "' names no registered capability-simulation profile."
        " Known profiles: " +
        known +
        ". Refusing to continue on the real capability set:"
        " unset the variable or fix the name.");
  }
  return profile->name;
}

CapabilityReport apply(const CapabilityReport& hw, const SimulationProfile& profile) {
  CapabilityReport caps = hw;
  if (profile.subgroup_size >= 0) {
    caps.subgroup_size = static_cast<uint32_t>(profile.subgroup_size);
    // The simulated device makes no requiredSubgroupSize claim, so the
    // 32-lane pin admission cannot carry over from hardware truth: a
    // profile that changes the reported subgroup size clears the bit and
    // the QMV/norm gates fall back deterministically instead of depending
    // on what the host hardware could pin.
    caps.subgroup_size_32_wide_admitted = false;
    // DEC-45: same carry-over rule for the workgroup-general pin bound —
    // a profile sets it explicitly through subgroup_pin32_max_wg.
    caps.subgroup_size_32_admitted_max_wg = 0;
    caps.subgroup_size_fixed_32 =
        (caps.subgroup_size == 32u && hw.subgroup_size_fixed_32);
  }
  if (profile.subgroup_size_64_admitted >= 0) {
    caps.subgroup_size_64_admitted =
        profile.subgroup_size_64_admitted != 0;
  }
  caps.subgroup_operations =
      (caps.subgroup_operations | profile.subgroup_ops_mask_or) &
      profile.subgroup_ops_mask_and;
  // One axis covers the extension: a simulated cooperative-matrix driver
  // lists the fp32 and fp16 shapes, as Honeykrisp does. The bf16 shape
  // needs a second extension that device creation enables only from
  // hardware truth, so the axis can clear it but never grant it.
  if (profile.cooperative_matrix >= 0) {
    caps.cooperative_matrix_f32_8 = profile.cooperative_matrix != 0;
    if (profile.cooperative_matrix == 0) { caps.cooperative_matrix_s8_16 = false; }
    caps.cooperative_matrix_f16_8 = profile.cooperative_matrix != 0;
    caps.cooperative_matrix_bf16_8 =
        caps.cooperative_matrix_bf16_8 && profile.cooperative_matrix != 0;
    // Mirror the advertised-shape list the booleans summarize so the
    // exact-shape kernel gates see the simulated device the same way real
    // detection would. A simulated coopmat driver lists the same-operand
    // fp32 and fp16 8x8x8 shapes, as a device advertising only same-operand
    // shapes does.
    caps.cooperative_matrix_shapes.clear();
    if (profile.cooperative_matrix != 0) {
      auto same_operand_8x8x8 = [](CoopmatType t) {
        return CoopmatShape{8u, 8u, 8u, t, t, CoopmatType::Float32,
            CoopmatType::Float32, CoopmatScope::Subgroup, false};
      };
      caps.cooperative_matrix_shapes.push_back(
          same_operand_8x8x8(CoopmatType::Float32));
      caps.cooperative_matrix_shapes.push_back(
          same_operand_8x8x8(CoopmatType::Float16));
    }
  }
  // The 16x16x16 fp16-operand axis (NVIDIA-style shape lists): insert or
  // drop exactly the shape the CMAT16 QMM prefill build emits. The
  // cooperative-matrix device feature is not simulated by this axis -
  // a profile can select the route only where hardware truth already
  // enabled the feature (cooperative_matrix_bf16), and require_backed
  // refuses a claimed dispatch the runtime device cannot run.
  if (profile.cooperative_matrix_f16_16 >= 0) {
    auto& shapes = caps.cooperative_matrix_shapes;
    shapes.erase(
        std::remove_if(
            shapes.begin(),
            shapes.end(),
            [](const CoopmatShape& s) {
              return s.m == 16u && s.n == 16u && s.k == 16u &&
                  s.a == CoopmatType::Float16 &&
                  s.b == CoopmatType::Float16 &&
                  s.c == CoopmatType::Float32 &&
                  s.result == CoopmatType::Float32 &&
                  s.scope == CoopmatScope::Subgroup && !s.saturating;
            }),
        shapes.end());
    if (profile.cooperative_matrix_f16_16 != 0) {
      shapes.push_back(CoopmatShape{
          16u, 16u, 16u, CoopmatType::Float16, CoopmatType::Float16,
          CoopmatType::Float32, CoopmatType::Float32,
          CoopmatScope::Subgroup, false});
    }
    // The bf16-operand twin for the CMAT16 dense matmul route rides the
    // same axis but only where the hardware truth enabled the bf16
    // extension: a driver whose list carries 16-wide operand entries
    // lists the bf16 one only when it also shipped the
    // VK_KHR_shader_bfloat16 cooperative-matrix gate the device chained
    // the feature on.
    shapes.erase(
        std::remove_if(
            shapes.begin(),
            shapes.end(),
            [](const CoopmatShape& s) {
              return s.m == 16u && s.n == 16u && s.k == 16u &&
                  s.a == CoopmatType::BFloat16 &&
                  s.b == CoopmatType::BFloat16 &&
                  s.c == CoopmatType::Float32 &&
                  s.result == CoopmatType::Float32 &&
                  s.scope == CoopmatScope::Subgroup && !s.saturating;
            }),
        shapes.end());
    if (profile.cooperative_matrix_f16_16 != 0 &&
        caps.cooperative_matrix_bf16) {
      shapes.push_back(CoopmatShape{
          16u, 16u, 16u, CoopmatType::BFloat16, CoopmatType::BFloat16,
          CoopmatType::Float32, CoopmatType::Float32,
          CoopmatScope::Subgroup, false});
    }
  }
  if (profile.shared_memory_limit_bytes != 0) {
    caps.max_compute_shared_memory_size = profile.shared_memory_limit_bytes;
  }
  if (profile.workgroup_invocations != 0) {
    caps.max_compute_work_group_invocations = profile.workgroup_invocations;
  }
  if (profile.workgroup_size_x != 0) {
    caps.max_compute_work_group_size[0] = profile.workgroup_size_x;
  }
  if (profile.atomic_float_add >= 0) {
    caps.shader_atomic_float_add = profile.atomic_float_add != 0;
  }
  if (profile.device_name != nullptr) {
    caps.device_name = profile.device_name;
  }
  if (profile.max_storage_buffer_range != 0) {
    caps.max_storage_buffer_range = profile.max_storage_buffer_range;
  }
  if (profile.subgroup_pin32_max_wg >= 0) {
    caps.subgroup_size_32_admitted_max_wg =
        static_cast<uint32_t>(profile.subgroup_pin32_max_wg);
  }
  if (profile.storage_16bit >= 0) {
    caps.shader_int16 = profile.storage_16bit != 0;
    caps.storage_buffer_16bit_access = profile.storage_16bit != 0;
  }
  if (profile.shader_int16 >= 0) {
    caps.shader_int16 = profile.shader_int16 != 0;
  }
  caps.simulated = true;
  caps.simulation_profile = profile.name;
  if (profile.represents_driver_variant != nullptr) {
    caps.simulated_driver_variant = profile.represents_driver_variant;
  }
  return caps;
}

void require_backed(
    const Device& device,
    const CapabilityReport& caps,
    bool claimed,
    const char* kernel,
    const char* axis,
    bool hardware_provides) {
  if (!caps.simulated || !claimed || hardware_provides) {
    return;
  }
  throw std::runtime_error(
      "[omarchy] capability simulation '" + caps.simulation_profile +
      "' (driver_variant " + caps.simulated_driver_variant +
      ") dispatches " + kernel + ", which requires axis " + axis +
      " on the runtime device, but the hardware ('" + device.hardware_capabilities().device_name +
      "', " + device.hardware_capabilities().driver_name +
      ") does not provide it. Refusing: run this profile on hardware"
      " that provides the axis, or use a profile without it. No"
      " simulated result was produced.");
}

} // namespace mlx::core::omarchy::capsim
