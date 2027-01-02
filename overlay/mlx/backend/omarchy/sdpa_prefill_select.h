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

// Only refines an already admitted noncausal bf16 hd128 flash dispatch.
// Restrict the two-row register footprint to B60/ANV and prefill with
// at least two full query tiles and one full key tile. No subgroup ABI.
inline bool sdpa_prefill_tile_reuse_requested(
    const char* env,
    uint32_t vendor_id,
    uint32_t device_id,
    bool mesa_anv,
    uint32_t q_len,
    uint32_t k_len) {
  return env != nullptr && std::strcmp(env, "1") == 0 &&
      vendor_id == 0x8086u && device_id == 0xe211u && mesa_anv &&
      q_len >= 64u && k_len >= 32u;
}

// Default for the ragged-K tail twins of the causal cooperative-matrix
// flash prefill route (the -DTAIL_K=1 builds of
// sdpa_prefill_flash_causal_coopmat*.comp). The tail epilogue computes
// the final 1..7 keys of a k_len % 8 != 0 sequence through a zero-padded
// block; without it the whole route is refused and the shape takes the
// composed path. mlx-lm prefills prompt[:-1], so real prompt lengths
// (ctx 512 -> 511, 2048 -> 2047, 4096 -> 4095) are always ragged. The
// twins measured +74% 4B ctx-512 prefill on G13C (#1298, where the
// default landed) and the BEY-06 ABBA re-measured the tail on both Max
// parts: +4.2% at ctx 512 on G14C (wash on G13C) but -2.8% at ctx 2048
// (-3.0% on G13C), ids bit-exact. A 2026-12-05 G13C re-measurement on
// the current kernel set supersedes the -3.0% bound: Qwen3-4B-4bit
// interleaved ABBA at ragged k_len ~1039 is a wash (684.6 vs 684.7
// tok/s) and the twin's lead grows with K — +7.5% at ~1974 (685.5 vs
// 637.4) and +15.5% at ~4040 (598.4 vs 518.1), digests identical in
// every arm — so G13C takes the twins at any k_len like G16S. G14C
// re-measured 2026-12-13 under Borealis: the BEY-06 -2.8% bound no
// longer holds — Qwen3-4B-4bit ctx2048 (ragged k_len 2047)
// interleaved ABBA +21% whole-run tok/s, toksha identical, and a matched
// ctx4096 (ragged k_len 4095) pair measured +27% median composite with
// identical toksha on every arm (receipts/
// 2026-12-13-g14c-sdpa-flash-tail-2048), so it takes the
// twins up to the verified range, k_len <= 4096. G13D keeps the <=1024
// bound pending its own re-measurement.
// Unset env applies that
// default on the measured parts (G13C, G14C). On G16S (Apple M4 Pro) the
// twins win at every measured length, so unset turns them on there at
// any k_len: isolated causal SDPA (32 query / 8 KV heads, hd 128) drops
// from 6.29 / 21.44 / 81.3 ms to 2.77 / 10.30 / 40.9 ms at k_len 1023 /
// 2047 / 4095, and Qwen3-8B-4bit prefill of a 1024-token prompt (one
// 1023-token chunk) gains +5.3% (receipts/2026-12-04-m4-pro-g16s-
// sdpa-flash-tail). G13G (13-inch M1) also takes them at any k_len:
// Qwen3-4B-4bit prefill +1.7 / +5.3 / +4.8 / +2.6% at 512 / 1024 / 2048 /
// 4096 prompt tokens, ids identical (receipts/2026-12-08-g13g-sdpa-flash-
// tail.json). MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=1 forces it on
// anywhere at any k_len, =0 keeps the aligned-only gate.
inline bool sdpa_causal_flash_tail_default(
    const char* env,
    const char* device_name,
    uint32_t k_len) {
  if (env != nullptr) {
    return env[0] == '1';
  }
  if (device_name == nullptr) {
    return false;
  }
  // G14C (Apple M2 Max, Borealis) re-measured 2026-12-13: the BEY-06
  // -2.8% ctx-2048 bound predates the Borealis driver. Interleaved ABBA
  // on Qwen3-4B-4bit ctx2048 (ragged k_len 2047): tail twins +21%
  // whole-run tok/s, greedy toksha identical; ctx4096 (ragged k_len
  // 4095) matched ABBA: +27% median composite tok/s, toksha identical
  // every arm (receipts/2026-12-13-g14c-sdpa-flash-tail-2048).
  // Admission capped at the verified range, k_len <= 4096. G13D keeps
  // the <=1024 bound pending its own re-measurement.
  if (std::strstr(device_name, "G16S") != nullptr ||
      std::strstr(device_name, "G13C") != nullptr ||
      std::strstr(device_name, "G13G") != nullptr) {
    return true;
  }
  if (std::strstr(device_name, "G14C") != nullptr) {
    return k_len <= 4096u;
  }
  return std::strstr(device_name, "G13D") != nullptr && k_len <= 1024u;
}

// Dispatch decision for the KV_HEADS=2 K/V amortization of the same
// route (the sdpa_prefill_flash_causal_coopmat*_qchunk8_heads2 twins):
// one workgroup serves two query heads that share a KV head, so K and V
// stage once per tile instead of per head. A workgroup pair (head0,
// head0+1) must sit inside one KV group, which needs an even repeat
// count of at least 2 and an even query-head count, and the twin's
// doubled score/P tiles need 18,432 B of shared memory (both checked
// here); q_len and k_len terms stay at the call site.
// MLX_OMARCHY_SDPA_FLASH_KV semantics: "heads2" forces the twin wherever
// the pair is legal, any other set value kills it, and unset follows the
// part default. On G16S (Apple M4 Pro) unset selects the twin: the
// 2026-11-15 receipt measured -5.9..-8.3% isolated flash at L 2048-16384
// and +1.26/+2.78% prefill tok/s at pf8010/pf16004, token ids identical
// (receipts/2026-11-15-m4-pro-g16s-sdpa-flash-kvamort-heads2). The
// BEY-06 ABBA measured a wash at ctx 512/2048 and -6.1% at ctx 4096 on
// G13C (wash on G14C), so the Max parts and unmeasured parts stay off.
// The Q_CHUNK=8 twin it stacks on is required, so the caller ands
// !qchunk_off.
inline bool sdpa_causal_flash_heads2_requested(
    const char* env,
    const char* device_name,
    uint32_t repeats,
    uint32_t heads,
    uint32_t max_shared_bytes) {
  const bool eligible = repeats >= 2u && (repeats % 2u) == 0u &&
      (heads % 2u) == 0u && max_shared_bytes >= 18432u;
  if (env == nullptr) {
    return eligible && device_name != nullptr &&
        std::strstr(device_name, "G16S") != nullptr;
  }
  return std::strcmp(env, "heads2") == 0 && eligible;
}

// Dispatch decision for the register-resident softmax twins of the
// Q_CHUNK=8 causal flash kernels (-DREGSM=1, the *_rs builds): the scores,
// running max and sum and P stay in the cooperative-matrix registers (row
// reductions are two xor shuffles in the Apple 8x8 register layout) and P
// feeds PV as an f32 A operand, so the shared-memory score round trip and
// the bf16 hi/lo P split go away. On G16S (Apple M4 Pro) unset selects
// them: isolated KV_HEADS=2 flash -24% at L 2048 / 4096 (-21% at 1023,
// -26% at 8192) and Qwen3-8B-4bit prefill +1.5 / +4.1% at 2048 / 4096
// prompt tokens, ranges disjoint
// (receipts/2026-12-04-m4-pro-g16s-sdpa-flash-regsm). On G13G (13-inch M1)
// unset selects them too: Qwen3-4B-4bit prefill +3.0 / +3.0 / +3.9% at
// 1024 / 2048 / 4096 prompt tokens over the tail twins, ids identical
// (receipts/2026-12-08-g13g-sdpa-flash-tail.json). The element layout
// they rely on is the Honeykrisp driver's, so "1" forces them only on Apple
// parts with the f32 8x8 cooperative-matrix shape; any other set value
// kills them. The caller also requires the Q_CHUNK=8 route.
inline bool sdpa_causal_flash_regsm_requested(
    const char* env,
    const char* device_name,
    bool f32_coopmat_8) {
  if (!f32_coopmat_8 || device_name == nullptr) {
    return false;
  }
  if (env == nullptr) {
    return std::strstr(device_name, "G16S") != nullptr ||
        std::strstr(device_name, "G13G") != nullptr;
  }
  return std::strcmp(env, "1") == 0 &&
      std::strstr(device_name, "Apple") != nullptr;
}

// Dispatch decision for the PLAIN_KV twins of the KV_HEADS=1 Q_CHUNK=8 causal
// flash kernels (K and V read with plain indexing instead of coopMatLoad,
// bit-identical). Unset selects them on G13G, the part they are measured on;
// "1" forces them on any part, any other value disables them. Pure.
inline bool sdpa_causal_flash_plain_kv_requested(
    const char* env,
    const char* device_name) {
  if (env != nullptr) {
    return std::strcmp(env, "1") == 0;
  }
  return device_name != nullptr &&
      std::strstr(device_name, "G13G") != nullptr;
}

// Dispatch decision for the shared-KV 256-thread causal flash prefill kernel
// (SdpaCausalFlashCoopmatBF16Steel, shaders/sdpa_prefill_flash_steel.comp):
// 8 subgroups cover 64 query rows per workgroup, cooperatively staging 24-key
// bf16 K and V tiles into 13,056 B of padded shared memory, keeping Q and
// online softmax (exp2) in registers and running bf16 P*V on the 8x8x8 matrix
// unit. Handles both aligned and ragged k_len in one kernel with zero register
// spills on G16S. Unset selects it on G16S (when no legacy twin override is
// explicitly set); "1" forces it on Apple parts meeting the capability bounds,
// and "0" (or any other value) disables it. Pure.
inline bool sdpa_causal_flash_steel_requested(
    const char* env,
    const char* device_name,
    bool f32_coopmat_8,
    uint32_t max_wg_invocations,
    uint32_t max_wg_size_x,
    uint32_t max_shared_bytes) {
  const bool eligible = f32_coopmat_8 && device_name != nullptr &&
      max_wg_invocations >= 256u && max_wg_size_x >= 256u &&
      max_shared_bytes >= 13056u;
  if (!eligible) {
    return false;
  }
  if (env == nullptr) {
    return std::strstr(device_name, "G16S") != nullptr;
  }
  return std::strcmp(env, "1") == 0 &&
      std::strstr(device_name, "Apple") != nullptr;
}

// Default for the boolean-mask head_dim 256 flash prefill route
// (SdpaMaskFlashCoopmatBF16SteelHd256, shaders/
// sdpa_prefill_flash_steel_hd256_mask.comp). It never materializes
// scores, so it also takes masked shapes whose composed f32 score
// buffer cannot bind. |env| is MLX_OMARCHY_SDPA_FLASH_STEEL_MASK: "1"
// forces it on and "0" off on any part the call site admits. Unset, or
// any other value: on wherever the Steel route is selected
// (|steel_selected|, G16S) and on G17C, behind the causal-flash kill
// switch |causal_flash_on| (MLX_OMARCHY_SDPA_CAUSAL_FLASH=0). G17C (M5
// Max) ran every masked head_dim 256 shape measured 1.40x-11.5x faster
// than composed, and Qwen4-35B-A3B prefill past 15,360 keys per
// 2048-row chunk only runs here (receipts/
// 2026-12-14-w7C-g17c-sdpa-mask-flash/). Pure.
inline bool sdpa_mask_flash_requested(
    const char* env,
    const char* device_name,
    bool causal_flash_on,
    bool steel_selected) {
  if (env != nullptr && env[0] == '0') {
    return false;
  }
  if (env != nullptr && env[0] == '1') {
    return true;
  }
  const bool g17c =
      device_name != nullptr && std::strstr(device_name, "G17C") != nullptr;
  return causal_flash_on && (steel_selected || g17c);
}

// Staged k/v row count for the padded coopmat16 causal flash route in
// ScaledDotProductAttention::eval_gpu. The shader derives the causal
// offset as matrix_n - matrix_m, so the staging buffer carries k_len
// plus the q pad rows; a 16-key tile load whose block starts at or
// before the last real key touches at most
// 16*floor((K-1)/16)+15 = K+14 rows, so staging needs >= staged_K+15.
// Aligning staged_K up to a full 16-row tile and adding one full spare
// tile leaves 16..31 safe tail rows for every staged K % 16. Shared by
// the dispatch site and the bounds regression test so the test pins the
// production formula rather than a local copy of it.
inline int sdpa_causal_flash_pad_stage_rows(int k_len, int q_len) {
  const int q_len_pad = (q_len + 15) & ~15;
  return ((k_len + (q_len_pad - q_len) + 15) & ~15) + 16;
}

// Length contract of the causal flash prefill route
// (shaders/sdpa_prefill_flash_causal_coopmat.comp and its twins). The
// shader computes the key offset as k_len - q_len and shifts a subgroup
// whose eight rows run past the end back to q_len - 8, both in unsigned
// arithmetic, and a workgroup covers 32 query rows. So an empty or short
// prompt (q_len < 64) and k_len < q_len keep the composed route. A k_len
// that is not a multiple of 8 needs the TAIL_K twins (|tail_ok|) or the
// Steel kernel (|steel_selected|), which stage the partial key block
// themselves. Batch and head counts do not enter: they are the Z and Y
// extents of the dispatch grid. Pure.
inline bool sdpa_causal_flash_lengths_admitted(
    int q_len,
    int k_len,
    bool tail_ok,
    bool steel_selected) {
  return q_len >= 64 && k_len >= q_len &&
      (k_len % 8 == 0 || tail_ok || steel_selected);
}

// The causal flash kernels index the output with 32-bit element offsets:
// output_offset + (batch * heads + head) * q_len * head_dim. The whole
// output must stay below 2^31 elements, so a large batch falls back to the
// composed route instead of wrapping. Pure.
inline bool sdpa_causal_flash_out_extent_admitted(
    int batch,
    int heads,
    int q_len,
    int head_dim) {
  if (batch < 0 || heads < 0 || q_len < 0 || head_dim < 0) {
    return false;
  }
  return static_cast<uint64_t>(batch) * static_cast<uint64_t>(heads) *
          static_cast<uint64_t>(q_len) * static_cast<uint64_t>(head_dim) <
      (1ull << 31);
}

// Workgroups along X for |q_len| query rows at |wg_rows| rows per workgroup
// (32 for the 128-thread kernels, 64 for Steel): every row gets a workgroup,
// and the last one is partial when q_len is not a multiple of |wg_rows|.
// Pure.
inline uint32_t sdpa_causal_flash_grid_x(uint32_t q_len, uint32_t wg_rows) {
  return (q_len + wg_rows - 1u) / wg_rows;
}

} // namespace mlx::core::omarchy
