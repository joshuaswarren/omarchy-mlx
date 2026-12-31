#include "sdpa_prefill_select.h"

using namespace mlx::core::omarchy;

// maxComputeSharedMemorySize the Apple parts report.
constexpr uint32_t kAppleSmem = 32768u;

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
  // Env pins the tail gate either way on any part at any k_len.
  if (!sdpa_causal_flash_tail_default("1", "Apple M1 (G13G B1)", 511u) ||
      !sdpa_causal_flash_tail_default("1", "Apple M1 (G13G B1)", 8191u) ||
      sdpa_causal_flash_tail_default("0", "Apple M1 Max (G13C C0)", 511u) ||
      sdpa_causal_flash_tail_default("0", "Apple M2 Max (G14C B1)", 511u)) {
    return 5;
  }
  // Unset defaults the tail twins on for the measured parts: G13C, G13G
  // and G16S at any k_len; G14C up to k_len <= 4096 (the verified
  // range). The BEY-06 G14C k_len <= 1024 bound (+4.2% ctx 512, -2.8%
  // at 2048 under Honeykrisp) is superseded by the 2026-12-13 Borealis
  // re-measurement (Qwen3-4B-4bit ctx2048 ragged k_len 2047 interleaved
  // ABBA: +21% whole-run tok/s, toksha identical; ctx4096 ragged
  // k_len 4095: +27% median composite, toksha identical; receipts/
  // 2026-12-13-g14c-sdpa-flash-tail-2048). The BEY-06 -3.0% G13C
  // ctx-2048 bound is superseded by the 2026-12-05 G13C re-measurement
  // (interleaved ABBA: wash at k_len ~1039, +7.5% at ~1974, +15.5% at
  // ~4040, digests identical). Every other part keeps the aligned-only
  // gate.
  if (!sdpa_causal_flash_tail_default(nullptr, "Apple M1 Max (G13C C0)", 511u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 511u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 1024u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M1 Max (G13C C0)", 1024u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M1 Max (G13C C0)", 2047u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M1 Max (G13C C0)", 4095u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M1 (G13G B1)", 511u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M1 (G13G B1)", 4095u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 2047u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 2048u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 4095u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 4096u) ||
      sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 4097u) ||
      sdpa_causal_flash_tail_default(nullptr, "Apple M2 Max (G14C B1)", 8191u) ||
      sdpa_causal_flash_tail_default("0", "Apple M1 (G13G B1)", 511u) ||
      sdpa_causal_flash_tail_default(nullptr, nullptr, 511u) ||
      sdpa_causal_flash_tail_default(nullptr, "NVIDIA", 511u)) {
    return 6;
  }
  if (!sdpa_causal_flash_tail_default(nullptr, "Apple M4 Pro (G16S B1)", 511u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M4 Pro (G16S B1)", 1023u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M4 Pro (G16S B1)", 2047u) ||
      !sdpa_causal_flash_tail_default(nullptr, "Apple M4 Pro (G16S B1)", 4095u) ||
      sdpa_causal_flash_tail_default("0", "Apple M4 Pro (G16S B1)", 1023u)) {
    return 12;
  }
  // An empty env value behaves like any non-"1" set value: off.
  if (sdpa_causal_flash_tail_default("", "Apple M2 Max (G14C B1)", 511u)) {
    return 7;
  }

  // --- sdpa_causal_flash_heads2_requested ---
  // Unset defaults on only for G16S (the part with the measured win;
  // receipts/2026-11-15-m4-pro-g16s-sdpa-flash-kvamort-heads2). The
  // BEY-06 ABBA measured a wash-to-loss on the Max parts (-6.1% ctx 4096
  // on G13C), so unset elsewhere leaves the twin off, eligible pair or
  // not. (4, 32) is the Qwen3 GQA shape; (1, 32) is MHA - never
  // eligible; (3, 30) straddles a KV group boundary.
  if (sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M1 Max (G13C C0)", 4u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M2 Max (G14C B1)", 4u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 1u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 3u, 30u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 4u, 31u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 0u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M1 (G13G B1)", 4u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(nullptr, nullptr, 4u, 32u, kAppleSmem)) {
    return 8;
  }
  // Unset selects the twin on G16S wherever the pair is legal.
  if (!sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 4u, 32u, kAppleSmem) ||
      !sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 2u, 8u, kAppleSmem)) {
    return 9;
  }
  // "heads2" forces the twin on any part where the pair is legal;
  // every other set value kills it.
  if (!sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 4u, 32u, kAppleSmem) ||
      !sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 Max (G13C C0)", 4u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 1u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 3u, 30u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          "0", "Apple M2 Max (G14C B1)", 4u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          "off", "Apple M1 Max (G13C C0)", 4u, 32u, kAppleSmem) ||
      sdpa_causal_flash_heads2_requested(
          "", "Apple M2 Max (G14C B1)", 4u, 32u, kAppleSmem)) {
    return 10;
  }
  // The twin holds both heads' score/P tiles in shared memory (18,432 B,
  // twice the single-head 9,216 B the route checks). A device below that
  // never gets it, forced or by the G16S default.
  if (sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 4u, 32u, 16384u) ||
      sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 4u, 32u, 18431u) ||
      sdpa_causal_flash_heads2_requested(
          nullptr, "Apple M4 Pro (G16S B1)", 4u, 32u, 16384u) ||
      !sdpa_causal_flash_heads2_requested(
          "heads2", "Apple M1 (G13G B1)", 4u, 32u, 18432u)) {
    return 11;
  }

  // --- sdpa_causal_flash_regsm_requested ---
  // Unset selects the register-softmax twins on G16S and G13G only, and
  // only with the f32 8x8 cooperative-matrix shape.
  if (!sdpa_causal_flash_regsm_requested(nullptr, "Apple M4 Pro (G16S B1)", true) ||
      !sdpa_causal_flash_regsm_requested(nullptr, "Apple M1 (G13G B1)", true) ||
      sdpa_causal_flash_regsm_requested(nullptr, "Apple M4 Pro (G16S B1)", false) ||
      sdpa_causal_flash_regsm_requested(nullptr, "Apple M1 (G13G B1)", false) ||
      sdpa_causal_flash_regsm_requested(nullptr, "Apple M1 Max (G13C C0)", true) ||
      sdpa_causal_flash_regsm_requested(nullptr, nullptr, true)) {
    return 12;
  }
  // "1" forces them on Apple parts with the f32 shape; any other set
  // value kills them, and non-Apple devices never take them.
  if (!sdpa_causal_flash_regsm_requested("1", "Apple M1 Max (G13C C0)", true) ||
      sdpa_causal_flash_regsm_requested("1", "Apple M1 Max (G13C C0)", false) ||
      sdpa_causal_flash_regsm_requested("1", "NVIDIA GeForce", true) ||
      sdpa_causal_flash_regsm_requested("0", "Apple M4 Pro (G16S B1)", true) ||
      sdpa_causal_flash_regsm_requested("", "Apple M4 Pro (G16S B1)", true)) {
    return 13;
  }

  // --- sdpa_causal_flash_plain_kv_requested ---
  // Unset selects the plain-indexing twins on the measured part only; "1"
  // forces them, any other set value kills them.
  if (!sdpa_causal_flash_plain_kv_requested(nullptr, "Apple M1 (G13G B1)") ||
      sdpa_causal_flash_plain_kv_requested(nullptr, "Apple M1 Max (G13C C0)") ||
      sdpa_causal_flash_plain_kv_requested(nullptr, "Apple M2 Max (G14C B1)") ||
      sdpa_causal_flash_plain_kv_requested(nullptr, "Apple M4 Pro (G16S B1)") ||
      sdpa_causal_flash_plain_kv_requested(nullptr, nullptr) ||
      !sdpa_causal_flash_plain_kv_requested("1", "Apple M1 Max (G13C C0)") ||
      sdpa_causal_flash_plain_kv_requested("0", "Apple M1 (G13G B1)") ||
      sdpa_causal_flash_plain_kv_requested("", "Apple M1 (G13G B1)")) {
    return 31;
  }

  // --- sdpa_mask_flash_requested ---
  // "1" forces the boolean-mask flash route on and "0" off, whatever the
  // part, the causal-flash kill switch or the Steel selection.
  if (!sdpa_mask_flash_requested("1", "Apple M1 Max (G13C C0)", false, false) ||
      sdpa_mask_flash_requested("0", "Apple M4 Pro (G16S B1)", true, true) ||
      sdpa_mask_flash_requested("0", "Apple M5 Max (G17C B1)", true, false)) {
    return 14;
  }
  // Unset, or any other value, it follows the Steel selection (G16S)
  // behind the causal-flash kill switch.
  if (!sdpa_mask_flash_requested(nullptr, "Apple M4 Pro (G16S B1)", true, true) ||
      !sdpa_mask_flash_requested("", "Apple M4 Pro (G16S B1)", true, true) ||
      sdpa_mask_flash_requested(nullptr, "Apple M4 Pro (G16S B1)", false, true) ||
      sdpa_mask_flash_requested(nullptr, "Apple M1 Max (G13C C0)", true, false) ||
      sdpa_mask_flash_requested("", "Apple M1 Max (G13C C0)", true, false)) {
    return 15;
  }
  // G17C (M5 Max) takes it unset without the Steel selection: every
  // masked head_dim 256 shape measured there ran faster than composed,
  // and composed cannot bind Qwen4's prefill scores past 15,360 keys
  // (receipts/2026-12-14-w7C-g17c-sdpa-mask-flash/). The kill switch
  // still wins; unmeasured parts (G17S) keep the Steel rule.
  if (!sdpa_mask_flash_requested(nullptr, "Apple M5 Max (G17C B1)", true, false) ||
      sdpa_mask_flash_requested(nullptr, "Apple M5 Max (G17C B1)", false, false) ||
      sdpa_mask_flash_requested(nullptr, "Apple M5 Pro (G17S B1)", true, false) ||
      sdpa_mask_flash_requested(nullptr, nullptr, true, false)) {
    return 16;
  }
  // Tile reuse refines the packed noncausal kernel only on B60 / Mesa
  // ANV. Neither the opt-in nor the PCI id alone admits a different GPU.
  constexpr uint32_t intel = 0x8086u;
  constexpr uint32_t b60 = 0xe211u;
  if (!sdpa_prefill_tile_reuse_requested("1", intel, b60, true, 64, 32) ||
      !sdpa_prefill_tile_reuse_requested("1", intel, b60, true, 81, 65) ||
      sdpa_prefill_tile_reuse_requested(nullptr, intel, b60, true, 64, 32) ||
      sdpa_prefill_tile_reuse_requested("0", intel, b60, true, 64, 32) ||
      sdpa_prefill_tile_reuse_requested("10", intel, b60, true, 64, 32) ||
      sdpa_prefill_tile_reuse_requested("1", 0x106bu, b60, true, 64, 32) ||
      sdpa_prefill_tile_reuse_requested("1", intel, 0u, true, 64, 32) ||
      sdpa_prefill_tile_reuse_requested("1", intel, b60, false, 64, 32) ||
      sdpa_prefill_tile_reuse_requested("1", intel, b60, true, 1, 32) ||
      sdpa_prefill_tile_reuse_requested("1", intel, b60, true, 63, 32) ||
      sdpa_prefill_tile_reuse_requested("1", intel, b60, true, 64, 31)) {
    return 17;
  }
  return 0;
}
