// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstdint>

namespace mlx::core::omarchy {

constexpr uint32_t kQuantizedSdpaLegacyRows = 8;
constexpr uint64_t kQuantizedSdpaWideScratchBytes = 32ull * 1024 * 1024;

// Each row has H * ceil(K/128) partials of D + 4 float words. Pass 1
// addresses the row with WorkGroupID.z and pass 2 with WorkGroupID.y;
// widening that grid does not change any reduction or shader ABI.
// Keep the legacy allocation when it already exceeds the widening budget.
// Called only after the quantized Split-K gate admits positive dimensions.
constexpr uint32_t quantized_sdpa_verify_rows(
    uint32_t queries,
    uint32_t heads,
    uint32_t blocks,
    uint32_t head_dim,
    uint64_t storage_range,
    bool wide) {
  const uint32_t legacy = std::min(queries, kQuantizedSdpaLegacyRows);
  if (!wide || queries == legacy) {
    return legacy;
  }
  const uint64_t row_bytes = uint64_t{heads} * blocks * (head_dim + 4u) * sizeof(float);
  const uint64_t budget = std::min(kQuantizedSdpaWideScratchBytes, storage_range);
  const auto capacity =
      static_cast<uint32_t>(std::clamp<uint64_t>(budget / row_bytes, legacy, queries));
  const uint32_t batches = (queries + capacity - 1u) / capacity;
  if (batches == (queries + legacy - 1u) / legacy) {
    return legacy;
  }
  // Use the smallest tile that achieves the dispatch count. Equal work for
  // the queue does not justify keeping the entire capacity live in scratch.
  return (queries + batches - 1u) / batches;
}

} // namespace mlx::core::omarchy
