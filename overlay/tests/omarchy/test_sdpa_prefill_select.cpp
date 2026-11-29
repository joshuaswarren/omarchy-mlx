#include "sdpa_prefill_select.h"

using namespace mlx::core::omarchy;

int main() {
  // Env pins the route either way, coopmat device or not, either shape.
  if (!sdpa_bf16_fast_enabled("1", true, true) ||
      !sdpa_bf16_fast_enabled("1", true, false) ||
      !sdpa_bf16_fast_enabled("1", false, true) ||
      !sdpa_bf16_fast_enabled("1", false, false) ||
      !sdpa_bf16_fast_enabled("", false, false) ||
      sdpa_bf16_fast_enabled("0", true, true) ||
      sdpa_bf16_fast_enabled("0", false, false)) {
    return 1;
  }
  // Unset: coopmat-capable devices keep the f32 composed route.
  if (sdpa_bf16_fast_enabled(nullptr, true, true) ||
      sdpa_bf16_fast_enabled(nullptr, true, false)) {
    return 2;
  }
  // Unset on a device without the coopmat composed route defaults to
  // bf16 scores on prefill-shaped calls; the f32 fallback it replaces
  // is strictly slower.
  if (!sdpa_bf16_fast_enabled(nullptr, false, true)) {
    return 3;
  }
  // Unset on the same device keeps bf16_fast off for single-query
  // decode: turning it on there would veto the masked fused decode
  // route, which requires !bf16_fast.
  if (sdpa_bf16_fast_enabled(nullptr, false, false)) {
    return 4;
  }

  // --- sdpa_causal_flash_tail_default ---
  // Env pins the tail gate either way on any part.
  if (!sdpa_causal_flash_tail_default("1", "Apple M1 (G13G B1)") ||
      sdpa_causal_flash_tail_default("0", "Apple M1 Max (G13C C0)") ||
      sdpa_causal_flash_tail_default("0", "Apple M2 Max (G14C B1)")) {
    return 5;
  }
  // Unset defaults the tail twins on only for the measured parts:
  // G13C (landed, #1298) and G14C (BEY-06). Every other part keeps the
  // aligned-only gate.
  if (!sdpa_causal_flash_tail_default(nullptr, "Apple M1 Max (G13C C0)") ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)") ||
      sdpa_causal_flash_tail_default(nullptr, "Apple M1 (G13G B1)") ||
      sdpa_causal_flash_tail_default(nullptr, "Apple M4 Pro (G16S B1)") ||
      sdpa_causal_flash_tail_default(nullptr, nullptr) ||
      sdpa_causal_flash_tail_default(nullptr, "NVIDIA")) {
    return 6;
  }
  // An empty env value behaves like any non-"1" set value: off.
  if (sdpa_causal_flash_tail_default("", "Apple M2 Max (G14C B1)")) {
    return 7;
  }

  // --- sdpa_causal_flash_heads2_requested ---
  // GQA eligibility: repeats >= 2 even and heads even. (4, 32) is the
  // Qwen3 GQA shape; (1, 32) is MHA - never eligible; (3, 30) is an odd
  // repeat count, which would straddle a KV group boundary.
  if (!sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M1 Max (G13C C0)", 4u, 32u) ||
      !sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M2 Max (G14C B1)", 4u, 32u) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M2 Max (G14C B1)", 1u, 32u) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M2 Max (G14C B1)", 3u, 30u) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M2 Max (G14C B1)", 4u, 31u) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M2 Max (G14C B1)", 0u, 32u)) {
    return 8;
  }
  // Unset stays off the twin on unmeasured parts, eligible or not.
  if (sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M1 (G13G B1)", 4u, 32u) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 4u, 32u) ||
      sdpa_causal_flash_heads2_requested(nullptr, nullptr, 4u, 32u)) {
    return 9;
  }
  // "heads2" still forces the twin on any part where the pair is legal;
  // every other set value kills it, including on the measured parts.
  if (!sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 4u, 32u) ||
      sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 1u, 32u) ||
      sdpa_causal_flash_heads2_requested(
          "0", "Apple M2 Max (G14C B1)", 4u, 32u) ||
      sdpa_causal_flash_heads2_requested(
          "off", "Apple M1 Max (G13C C0)", 4u, 32u)) {
    return 10;
  }
  // An empty env value behaves like unset.
  if (!sdpa_causal_flash_heads2_requested(
          "", "Apple M2 Max (G14C B1)", 4u, 32u)) {
    return 11;
  }
  return 0;
}
