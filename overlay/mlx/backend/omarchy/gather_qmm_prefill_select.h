// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "mlx/backend/omarchy/device.h"

namespace mlx::core::omarchy {

// Sorted-expert MoE prefill admission for Apple M1 Max (G13C).
// Unmeasured parts (including G13D, G13G, and non-BF16 G14C) stay opt-in via env.
inline bool gather_qmm_is_g13c(const std::string& device_name) {
  return device_name.find("G13C") != std::string::npos;
}

inline bool gather_qmm_q4_rows_part_enabled(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_Q4_ROWS")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_q4_rows_enabled(device_name);
}

inline size_t gather_qmm_tile_coopmat8_part_min_rpe(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_MIN_RPE")) {
    if (env[0] != '\0') {
      return static_cast<size_t>(std::strtoul(env, nullptr, 10));
    }
  }
  if (gather_qmm_is_g13c(device_name)) {
    return 24u;
  }
  return gather_qmm_tile_coopmat8_min_rows_per_expert(device_name);
}

inline bool gather_qmm_tile_coopmat8_part_default(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_tile_coopmat8_default_part(device_name);
}

inline bool gather_qmm_tile_coopmat8_f16_part_default(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_tile_coopmat8_f16_default_part(device_name);
}

inline bool gather_qmm_tile_coopmat8_part_expert(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_tile_coopmat8_expert_part(device_name);
}

inline bool gather_qmm_tile_coopmat8_bf16_as_f16_bridge_enabled(
    const CapabilityReport& caps) {
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.shader_int16 || !caps.cooperative_matrix_f16_8) {
    return false;
  }
  if (const char* env =
          omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  // Measured default on Apple M1 Max (G13C): fp16 8x8x8 coopmat runs at full
  // hardware rate whereas bf16 8x8x8 is slower/emulated (or absent). Unmeasured
  // parts (G13D, G13G, and non-BF16 G14C) stay opt-in via env.
  return gather_qmm_is_g13c(caps.device_name);
}

inline bool gather_qmm_tile_coopmat8_f16_admitted(
    const CapabilityReport& caps) {
  return gather_qmm_tile_coopmat8_f16_part_default(caps.device_name) &&
      caps.storage_buffer_16bit_access && caps.shader_float16 &&
      caps.cooperative_matrix_f16_8;
}

inline bool gather_qmm_tile_coopmat8_native_bf16_admitted(
    const CapabilityReport& caps) {
  return gather_qmm_tile_coopmat8_part_default(caps.device_name) &&
      caps.storage_buffer_16bit_access && caps.cooperative_matrix_bf16_8;
}

inline bool gather_qmm_tile_coopmat8_bf16_as_f16_admitted(
    const CapabilityReport& caps) {
  return gather_qmm_tile_coopmat8_part_default(caps.device_name) &&
      gather_qmm_tile_coopmat8_bf16_as_f16_bridge_enabled(caps);
}

// Shared dtype + capability + part admission predicate used by both
// EagerFusionScope (fused_chain.cpp, to skip folding into decode SwiGLU)
// and dispatch_gather_qmm (primitives.cpp).
inline bool gather_qmm_tile_coopmat8_admitted(
    const CapabilityReport& caps,
    bool is_float16,
    bool is_bfloat16,
    bool native_bf16_compiled) {
  if (is_float16) {
    return gather_qmm_tile_coopmat8_f16_admitted(caps);
  }
  if (is_bfloat16) {
    return (native_bf16_compiled &&
            gather_qmm_tile_coopmat8_native_bf16_admitted(caps)) ||
        gather_qmm_tile_coopmat8_bf16_as_f16_admitted(caps);
  }
  return false;
}

// Complete sorted-expert prefill fold-yield decision shared with
// EagerFusionScope::EagerFusionScope in fused_chain.cpp.
inline bool gather_qmm_tile_coopmat8_fold_yields(
    const CapabilityReport& caps,
    bool is_float16,
    bool is_bfloat16,
    bool native_bf16_compiled,
    size_t index_count,
    size_t tile_experts,
    int64_t n_dim,
    bool direct_ok,
    bool tile_disabled) {
  if (!direct_ok || (n_dim % 64) != 0 ||
      !gather_qmm_tile_coopmat8_admitted(
          caps, is_float16, is_bfloat16, native_bf16_compiled)) {
    return false;
  }
  const char* cm8_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
  const bool cm8_forced =
      cm8_env != nullptr && cm8_env[0] != '\0' && cm8_env[0] != '0';
  const bool cm8_rows = cm8_forced
      ? (index_count >= 16)
      : (index_count >= 64 &&
         index_count >=
             gather_qmm_tile_coopmat8_part_min_rpe(caps.device_name) *
                 tile_experts);
  constexpr uint32_t kTileCm8SharedBytes =
      (32u * 5u + 128u * 5u) * 16u + 4u * 64u * 4u + 32u * 8u;
  return cm8_rows && (cm8_forced || !tile_disabled) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      caps.max_compute_shared_memory_size >= kTileCm8SharedBytes;
}

} // namespace mlx::core::omarchy
