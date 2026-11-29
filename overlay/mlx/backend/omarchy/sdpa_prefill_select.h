// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Selection for the bf16 composed-scores prefill route in
// ScaledDotProductAttention::eval_gpu. The route stores the score matrix
// in bf16 instead of f32 (no q/k/v upcasts, bf16 softmax, bf16 matmuls).
// MLX_OMARCHY_SDPA_BF16_FAST pins the choice either way; unset it now
// follows the coopmat composed capability: a device without the 8x8x8
// f32 cooperative-matrix shape has no faster composed route anyway, so
// the bf16 scores path is strictly better than the f32 fallback there.

#pragma once

#include <cstdint>
#include <cstring>

namespace mlx::core::omarchy {

// |coopmat_composed_capable| is the device-capability half of
// composed_ready in eval_gpu: cooperative_matrix_f32_8 with a subgroup
// of 32 and MLX_OMARCHY_NO_COOPMAT unset. |prefill_shaped| distinguishes
// multi-query calls from single-query decode: the automatic default is
// prefill-only because a decode call with bf16_fast on vetoes the fused
// masked decode route, which is the faster arm there. Shape and dtype
// terms stay at the call site; this predicate sees only what the flag
// needs.
inline bool sdpa_bf16_fast_enabled(
    const char* env,
    bool coopmat_composed_capable,
    bool prefill_shaped) {
  if (env != nullptr) {
    return std::strcmp(env, "0") != 0;
  }
  return prefill_shaped && !coopmat_composed_capable;
}

// Default for the ragged-K tail twins of the causal cooperative-matrix
// flash prefill route (the -DTAIL_K=1 builds of
// sdpa_prefill_flash_causal_coopmat*.comp). The tail epilogue computes
// the final 1..7 keys of a k_len % 8 != 0 sequence through a zero-padded
// block; without it the whole route is refused and the shape takes the
// composed path. mlx-lm prefills prompt[:-1], so real prompt lengths
// (ctx 512 -> 511, 2048 -> 2047, 4096 -> 4095) are always ragged. The
// twins measured +74% 4B ctx-512 prefill on G13C (#1298, where the
// default landed) and the ABBA receipt covering G14C is
// receipts/2026-11-29-bey06-m2max-causal-flash. Unset env defaults on
// for the measured parts (G13C, G14C); MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL
// =1 forces it on anywhere, =0 keeps the aligned-only gate.
inline bool sdpa_causal_flash_tail_default(
    const char* env,
    const char* device_name) {
  if (env != nullptr) {
    return env[0] == '1';
  }
  return device_name != nullptr &&
      (std::strstr(device_name, "G13C") != nullptr ||
       std::strstr(device_name, "G14C") != nullptr);
}

// Dispatch decision for the KV_HEADS=2 K/V amortization of the same
// route (the sdpa_prefill_flash_causal_coopmat*_qchunk8_heads2 twins):
// one workgroup serves two query heads that share a KV head, so K and V
// stage once per tile instead of per head. A workgroup pair (head0,
// head0+1) must sit inside one KV group, which needs an even repeat
// count of at least 2 and an even query-head count (checked here);
// q_len and k_len terms stay at the call site.
// MLX_OMARCHY_SDPA_FLASH_KV semantics: "heads2" forces the twin wherever
// the pair is legal (the old env-only behavior), any other set value
// kills it, and unset defaults it on for the measured parts (G13C,
// G14C, per the same BEY-06 receipt); the Q_CHUNK=8 twin it stacks on is
// required, so the caller ands !qchunk_off.
inline bool sdpa_causal_flash_heads2_requested(
    const char* env,
    const char* device_name,
    uint32_t repeats,
    uint32_t heads) {
  const bool eligible = repeats >= 2u && (repeats % 2u) == 0u &&
      (heads % 2u) == 0u;
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "heads2") == 0 && eligible;
  }
  return eligible && device_name != nullptr &&
      (std::strstr(device_name, "G13C") != nullptr ||
       std::strstr(device_name, "G14C") != nullptr);
}

} // namespace mlx::core::omarchy
