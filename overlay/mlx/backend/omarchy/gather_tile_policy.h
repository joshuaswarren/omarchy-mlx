// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Per-part policy for the Inkling prefill kernels (sorted-expert gather tiles,
// MessageGate pre-down). Kept out of device.h so a threshold change does not
// invalidate the G14C kvarn parity receipt, which pins device.h's digest.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>

#include "env.h"

namespace mlx::core::omarchy {
// Split sparse decode work into more groups without changing the four rows per subgroup.
inline constexpr size_t gather_qmm_q4_w2_cols_per_group(
    size_t assignments, bool r4s4_enabled) {
  return r4s4_enabled && assignments > 0 && assignments <= 8 ? 16u : 32u;
}


// Experimental direct W2 gather geometry for the measured single-token down projection.
inline bool gather_nvfp4_direct_r8(
    const std::string& device_name, int k, int n, size_t index_count) {
  if (k != 1152 || n != 2304 || index_count != 8 ||
      device_name.find("G17C") == std::string::npos) {
    return false;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_FP4_DOWN_R8");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

// Minimum average rows per expert (index_count over the leading weight batch)
// for the unforced coopmat16 route on the fp (nvfp4/mxfp4/mxfp8) gathers. The
// tile's cost barely moves with rows (the grid is 18 x rows/128 workgroups,
// occupancy bound), so the per-row W2R4S8 route wins while rows per expert
// are few. Inkling-2-Mini on G17C (M5 Max), 2048-token prefill, 4 legs per
// arm: at 8 rows per expert (step 128) MLX_OMARCHY_GATHER_QMM_COOPMAT16=0
// ran 274.71 vs 227.85 tok/s (1.206x, haiku decode ids unchanged); at 16
// rows per expert (step 256) the tile is faster by dispatch time (gate_up
// 5354 us vs 7151 us per-row). The crossover sits between: 12. Every other
// part keeps 8. Pure.
inline size_t gather_qmm_tile_coopmat16_fp_min_rows_per_expert(
    const std::string& device_name) {
  return device_name.find("G17C") != std::string::npos ? 12u : 8u;
}

// Whether a prefill step (N >= 64 rows) keeps the fused MessageGate pre-down op
// (token kernel) instead of the decomposed pre + GEMM. Inkling-2-Mini on G17C
// (M5 Max), 2048-token prefill, 2048-prompt ids unchanged: the token kernel
// measured 1.095x at step 256 and 1.184x at step 64 against pre + GEMM, which
// is one workgroup walking a 144-iteration K loop per 64-row tile and costs
// about 1.55 ms per dispatch at any step. Decode (N == 1) is untouched. Default
// on for G17C only; MLX_OMARCHY_INKLING_PREDOWN_PREFILL=gemm restores
// pre + GEMM and =token forces the fused op on any part. Pure.
inline bool inkling_predown_prefill_fused_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_INKLING_PREDOWN_PREFILL");
      env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "gemm") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}

// Whether the nvfp4 V2 gather tile uses the 64-row build instead of the 128-row
// build. The 128-row build needs 239 registers per thread (one 256-lane
// workgroup per core, 78.7 percent ALU); the 64-row build halves the
// accumulators: 175 registers, two workgroups per core. Output is bit-identical
// (0 of 4,718,592 elements differ on the 2048-row gate_up micro) and its cost
// is 4213 us vs 5172 us (0.815x). Inkling-2-Mini 2048-token prefill on G17C,
// A B B A x2, one wheel: step 256 370.48 -> 418.75 tok/s (1.130), step 512
// 557.03 -> 597.39 (1.072), 2048-prompt ids unchanged, haiku decode ids
// unchanged. Default on for G17C only; MLX_OMARCHY_GATHER_QMM_FP_TILE_M=64
// forces it on and =128 off on any part. Pure.
inline bool gather_qmm_fp_tile_m64_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_FP_TILE_M");
      env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "64") == 0;
  }
  return device_name.find("G17C") != std::string::npos;
}

// Whether the 64-row nvfp4 V2 gather tile uses the K=64 build (half the
// barriers per K tile, uvec4 weight loads) instead of K=32. AGX shaderdb:
// 175 GPRs and 576 threads per core in both, so the 32000 B of shared memory
// costs no occupancy. gate_up micro at 2048 sorted rows: 4130.6 us (K32) vs
// 3490.5 us (K64), 0.845x, output bitwise identical (0 of 4,718,592 differ).
// Default on for G17C only; MLX_OMARCHY_GATHER_QMM_FP_TILE_K=64/32 pins it on
// or off on any part. The caller still requires K % 64 == 0 and 32 KiB of
// shared memory. Pure.
inline bool gather_qmm_fp_tile_k64_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_FP_TILE_K");
      env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "64") == 0;
  }
  return device_name.find("G17C") != std::string::npos;
}

// Minimum token rows for the Inkling MoE router's prefill scores GEMM
// (cast + MatmulDirectF32Nt) in place of the scalar ScoresTile kernel. Inkling-
// 2-Mini on G17C (M5 Max), 2048-token prefill profile: at step 64 ScoresTile
// is 10.4 percent of prefill GPU time (about 0.68 ms per dispatch) while the
// GEMM route at step 128 costs about 0.13 ms per dispatch. Other parts keep
// 128. MLX_OMARCHY_INKLING_ROUTER_COOPMAT_MIN_ROWS=<n> pins it on any part. Pure.
inline size_t inkling_router_coopmat_min_rows(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_INKLING_ROUTER_COOPMAT_MIN_ROWS");
      env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const unsigned long long v = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0' && v > 0) {
      return static_cast<size_t>(v);
    }
  }
  return device_name.find("G17C") != std::string::npos ? 64u : 128u;
}

// Whether the dense Q4 V2 NAX prefill qmm uses the 64-row build instead of
// the 128-row build for a dispatch of `rows` rows. AGX shaderdb: the 128-row
// build needs 239 registers per thread (384 threads per core: one workgroup,
// 4:4 spills) and computes 128 rows even when fewer exist; the 64-row build is
// 199 registers, 512 threads per core (two workgroups), no spills. Output is
// bitwise identical (same K order per cell). Micro, median of 20 calls, four
// shapes: 64-row / 128-row time 0.89-0.92 at M=64, 0.83-0.86 at M=128,
// 0.83-0.98 at M=256, 0.81-1.24 at M=512 (loses on the K=3072 shape). Prefill
// on G17C, A B B A x2 on one wheel: step 128 1.037x, step 256 1.008x (noise).
// MLX_OMARCHY_QMM_PREFILL_TILE_M=64/128 pins it on/off on any part; otherwise
// G17C only, at rows <= kQmmPrefillM64MaxRows. Pure.
inline constexpr size_t kQmmPrefillM64MaxRows = 128u;
inline bool qmm_prefill_q4_tile_m64_part(
    const std::string& device_name,
    size_t rows) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_PREFILL_TILE_M");
      env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "64") == 0;
  }
  return device_name.find("G17C") != std::string::npos &&
      rows <= kQmmPrefillM64MaxRows;
}

// RADV GFX1201 (RDNA4, RX 9070, Mesa 26.3.1) specialized Q4 128x128x32
// cooperative-matrix prefill kernels (QmmPrefillQ4Coopmat16NaxV2M128K32Radv{F16,BF16}):
// 20,480 B LDS (3 workgroups/CU vs 2 WGs/CU on 64 KiB CU LDS; 2-way
// bank-conflict-free stride 36), packed uint32 sX/sW staging with ubyte0..3 Q4
// extraction, unbranched WMMA loop, and 64-K scale/bias reuse. Default ON for
// RADV GFX1201 with zero opt-in flags; 0-ULP bit-exact to
// QmmPrefillQ4Coopmat16NaxV2M128K32{F16,BF16}. Pure.
inline bool qmm_prefill_q4_nax_v2_radv_default_part(
    const std::string& device_name) {
  return device_name.find("RADV GFX1201") != std::string::npos;
}

// RADV GFX1201 (RDNA4, RX 9070, Mesa 26.3.1) specialized expert-aligned Q4
// 16x16x16 cooperative-matrix affine MoE prefill kernels
// (GatherQmmTileAffineQ4Coopmat16V2M{64,128}K32Radv{F16,BF16}):
// expert-aligned chunk partitioning (WIN = TILE_M / 2 windows, eliminating
// fixed-tile boundary splits across experts), 15,872 B LDS for TM=64 and 20,480 B LDS for
// TM=128 with 2-way bank-conflict-free stride 36, packed uint32 sX/sW staging,
// ubyte0..3 Q4 extraction, 1x8 (TM=64) / interleaved 2x4 (TM=128) subgroup
// layouts, and branchless clamped-X 64-K scale/bias reuse. Default ON for RADV
// GFX1201 with zero opt-in flags; 0-ULP bit-exact to
// GatherQmmTileAffineQ4Coopmat16V2M{64,128}K32{F16,BF16}. Pure.
inline bool gather_qmm_tile_affine_q4_v2_radv_default_part(
    const std::string& device_name) {
  return device_name.find("RADV GFX1201") != std::string::npos;
}

// Minimum average rows per expert (index_count / tile_experts) for unforced
// affine 16x16x16 cooperative-matrix MoE prefill (used identically in both
// GatherQMM dispatch and fused GatherQMM+SwiGLU prefill yield). RADV GFX1201's
// expert-aligned 1x8 TM=64 RADV tile activates all 8 subgroups even at
// run_len <= 16 and eliminates fixed-tile boundary splits, beating the
// per-row decode GEMV fallback down to 6 rows/expert (+20% at 6 r/e, +235%
// on real 115-token 7.7 r/e MoE tail chunks). Every other part keeps 8. Pure.
inline size_t gather_qmm_tile_coopmat16_affine_min_rows_per_expert(
    const std::string& device_name) {
  return device_name.find("RADV GFX1201") != std::string::npos ? 6u : 8u;
}

// Largest average rows per expert (index_count over the leading weight batch)
// at which sorted nvfp4 prefill gathers run the grouped W2 route instead of the
// per-row W2R4S8 route or a tile: groups of up to 4 rows of one expert read and
// dequantize the weights once, in the same FMA order (0-ULP to W2R4S8), in
// slices of 128 rows through the existing two-pass grouping kernels. The
// per-row route re-reads each expert's weights once per row and the tiles
// serialize expert runs; both sit near 120 GB/s of weights (spec peak 573 GB/s). Inkling-2-Mini on
// G17C (M5 Max), 512 sorted rows over 128 experts, K = N = 2304: gate_up 1299
// us vs 1927 us per-row (0.674x), down 912 us vs 1282 us (0.711x), outputs
// bitwise identical. 2048-token prefill, A B B A x2, one wheel: step 64
// (4 rows per expert) 219.98 -> 272.26 tok/s (1.238x, ids unchanged); step 128
// (8 rows per expert) 318.87 -> 346.91 (1.088x vs the coopmat8 tile; ids shift
// to the per-row route's). At 16 rows per expert the V2 tile keeps the rows.
// 0 turns it off. MLX_OMARCHY_GATHER_QMM_FP4_GROUP4_PREFILL_RPE=<n> pins it on
// any part. Pure.
inline size_t gather_qmm_fp4_group4_prefill_max_rows_per_expert(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_FP4_GROUP4_PREFILL_RPE");
      env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const unsigned long long v = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0') {
      return static_cast<size_t>(v);
    }
  }
  return device_name.find("G17C") != std::string::npos ? 8u : 0u;
}

// Widths the Apple row reduction serves, and the row count it serves them at:
// 256 at every row count, 2048/2560/4096 only up to 64 rows unless `all_rows`
// (the cutoff exists because the 2048-wide kernel loses from 128 rows up on
// G13C; G18G lifts it, see norm_apple_all_rows_part). Pure.
inline bool norm_apple_shape_selected(
    size_t row_length,
    size_t rows,
    bool all_rows) {
  if (row_length != 256u && row_length != 2048u && row_length != 2560u &&
      row_length != 4096u) {
    return false;
  }
  return row_length < 2048u || rows <= 64u || all_rows;
}

// Whether the 4096-, 2560- and 2048-wide Apple norms keep their row reduction
// past 64 rows. The reduction order differs between the Apple kernel and the
// standard norm, so without this a prefill changes its bits when the chunk grows
// from 64 to 128 rows. Qwen3-8B (hidden 4096): 61,467 of 151,936 first-token
// logprobs differ, largest 0.5; Qwen3-4B (hidden 2560): 151,235 differ, largest
// 0.75; in both, forcing MLX_OMARCHY_NORM_APPLE_<width>=0 at step 64 reproduces
// the step-256 bits exactly (receipts/2026-12-17-g18g-norm-order.md). Qwen3.8-2B
// (hidden 2048): 38,319 of 248,320 differ, largest 0.125; there the Apple norm
// on at every row count makes step 256 reproduce the step-64 bits exactly
// (receipts/2026-12-17-g18g-norm-order-2048.md). G18G (Apple M6) takes the Apple
// order at every row count so a larger prefill chunk reduces like a 64-row chunk
// and like decode. Only the measured widths are admitted.
// MLX_OMARCHY_NORM_APPLE_ALL_ROWS=1/0 pins it on or off on any part (width-blind;
// norm_apple_shape_selected still refuses widths the Apple norm does not serve).
// Pure.
inline bool norm_apple_all_rows_part(
    const std::string& device_name,
    size_t row_length) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_NORM_APPLE_ALL_ROWS");
      env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return (row_length == 4096u || row_length == 2560u || row_length == 2048u) &&
      device_name.find("G18G") != std::string::npos;
}

} // namespace mlx::core::omarchy
