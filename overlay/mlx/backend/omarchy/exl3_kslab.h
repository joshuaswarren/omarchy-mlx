// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// K-slab plan for the fused EXL3 GEMV (exl3_gemv_mr.comp).
//
// The packed trellis is laid out [in/16, out/16, words], so it is contiguous
// along the input dimension K. Every workgroup of the single-pass kernel
// walks all of K, which keeps the whole matrix live at once. ROCm on RDNA4
// loses bandwidth to L2 TLB misses once that is more than 600 MiB. A K-slab
// dispatch covers a contiguous range of 128-wide input blocks, so only that
// slab is live.
//
// Method: turboderp-org/exllamav3#813 (Scorpoon, MIT). Upstream carries the
// reduced column partial between slabs, which regroups the sum. Here each
// lane's own accumulators are carried, so the addition order, and therefore
// every output bit, matches the single-pass kernel.

#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace mlx::core::omarchy {

constexpr size_t kExl3KslabTriggerBytes = size_t{600} << 20;
constexpr size_t kExl3KslabTargetBytes = size_t{512} << 20;

struct Exl3KslabPlan {
  uint32_t slabs{1};
  // Input blocks (128 rows each) per slab; the last slab may be shorter.
  uint32_t blocks_per_slab{0};
};

// Slab only matrices strictly above trigger_bytes; no slab exceeds
// slab_bytes unless a single input block already does.
inline Exl3KslabPlan exl3_kslab_plan(
    size_t trellis_bytes,
    uint32_t in_blocks,
    size_t trigger_bytes,
    size_t slab_bytes) {
  Exl3KslabPlan plan{1, in_blocks};
  if (in_blocks < 2 || slab_bytes == 0 || trellis_bytes <= trigger_bytes) {
    return plan;
  }
  const size_t block_bytes = (trellis_bytes + in_blocks - 1) / in_blocks;
  size_t max_blocks = slab_bytes / block_bytes;
  if (max_blocks < 1) {
    max_blocks = 1;
  }
  if (max_blocks >= in_blocks) {
    return plan;
  }
  plan.slabs = static_cast<uint32_t>((in_blocks + max_blocks - 1) / max_blocks);
  // Even slabs: ceil(in_blocks / slabs) never exceeds max_blocks.
  plan.blocks_per_slab = (in_blocks + plan.slabs - 1) / plan.slabs;
  return plan;
}

// MLX_OMARCHY_EXL3_KSLAB_MB: unset, 0 or malformed = single pass;
// auto = above 600 MiB, slabs of at most 512 MiB; N > 0 = N MiB as both the
// trigger and the slab size.
inline Exl3KslabPlan exl3_kslab_plan_from_env(
    const char* env,
    size_t trellis_bytes,
    uint32_t in_blocks) {
  if (env != nullptr && std::strcmp(env, "auto") == 0) {
    return exl3_kslab_plan(
        trellis_bytes,
        in_blocks,
        kExl3KslabTriggerBytes,
        kExl3KslabTargetBytes);
  }
  if (env != nullptr && env[0] >= '1' && env[0] <= '9') {
    char* end = nullptr;
    const unsigned long mb = std::strtoul(env, &end, 10);
    if (*end == '\0' && mb <= (1ul << 20)) {
      const size_t bytes = static_cast<size_t>(mb) << 20;
      return exl3_kslab_plan(trellis_bytes, in_blocks, bytes, bytes);
    }
  }
  return Exl3KslabPlan{1, in_blocks};
}

// Only a valid split count can override K-slabbing. atoi accepted junk
// after a number and had undefined behavior on overflow.
inline uint32_t exl3_ksplit_from_env(const char* env, uint32_t in_blocks) {
  if (env == nullptr || in_blocks < 2) {
    return 1u;
  }
  const char* last = env + std::strlen(env);
  uint32_t n = 0;
  const auto [end, ec] = std::from_chars(env, last, n);
  return ec == std::errc{} && end == last && n > 1
      ? std::min(n, in_blocks) : 1u;
}

} // namespace mlx::core::omarchy
