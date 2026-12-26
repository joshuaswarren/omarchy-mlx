// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include "mlx/backend/omarchy/compute.h"

namespace mlx::core::omarchy {

struct GatherQ4MoeTile {
  ComputeKernel kernel;
  uint32_t columns_per_group;

  constexpr uint64_t groups_per_item(uint32_t columns) const {
    return (uint64_t{columns} + columns_per_group - 1u) / columns_per_group;
  }
};

// Match ROWS_PER_SG * SUBGROUPS in the corresponding shader specialization.
constexpr GatherQ4MoeTile gather_q4_swiglu_tile(bool f16, bool rows4) {
  if (rows4) {
    return {f16 ? ComputeKernel::GatherQmmQ4W2R4S8SwigluF16
                : ComputeKernel::GatherQmmQ4W2R4S8SwigluBF16,
            32u};
  }
  return {f16 ? ComputeKernel::GatherQmmQ4W2R2S8SwigluF16
              : ComputeKernel::GatherQmmQ4W2R2S8SwigluBF16,
          8u};
}

constexpr GatherQ4MoeTile gather_q4_wsum_tile(
    bool f16, bool rows4, bool use_moe_epi) {
  if (use_moe_epi) {
    return {ComputeKernel::GatherQmmQ4W2R2S4MoeEpiBF16, 8u};
  }
  if (rows4) {
    return {f16 ? ComputeKernel::GatherQmmQ4W2R4S8WsumF16
                : ComputeKernel::GatherQmmQ4W2R4S8WsumBF16,
            32u};
  }
  return {f16 ? ComputeKernel::GatherQmmQ4W2R2S8WsumF16
              : ComputeKernel::GatherQmmQ4W2R2S8WsumBF16,
          16u};
}

}  // namespace mlx::core::omarchy
