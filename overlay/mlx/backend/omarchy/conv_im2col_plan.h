// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Row-block plan for the Convolution im2col scratch budget. The gather
// keeps a compact [block, K] patch matrix; the direct-Nt and bf16-FMA
// GEMMs additionally need K padded to a multiple of 8, which costs a
// second live row block [block, k_eff] plus a padded [O, k_eff] weights
// copy. The MLX_OMARCHY_CONV_IM2COL_MAX_SCRATCH_BYTES cap covers every
// live temporary, so the row block must be priced on compact + padded
// bytes together — compact-K sizing alone under-counts the live set by
// the padded share (wB4 finding on PR #1939). When even one row cannot
// carry the padded set the plan drops the padded route and the caller
// stays compact. When even one COMPACT row exceeds the cap no scratch
// route can honor the budget: block_rows 0 tells the caller to take the
// non-scratch path rather than breach the cap.

#pragma once

#include <algorithm>
#include <cstdint>

namespace mlx::core::omarchy {

struct ConvIm2colPlan {
  uint32_t block_rows;
  bool padded;
};

constexpr ConvIm2colPlan conv_im2col_row_plan(
    uint32_t rows,
    uint32_t kernel_products,
    uint32_t k_eff,
    uint32_t out_cols,
    int64_t itemsize,
    bool padded_eligible,
    int64_t cap) {
  const int64_t compact_row = static_cast<int64_t>(kernel_products) * itemsize;
  if (compact_row == 0) {
    // Zero-extent filter or zero itemsize: no gather work, and the
    // row-block division below would be undefined. The caller takes the
    // direct route.
    return ConvIm2colPlan{0u, false};
  }
  ConvIm2colPlan plan{1u, padded_eligible};
  int64_t row_bytes = compact_row;
  int64_t fixed_bytes = 0;
  if (plan.padded) {
    row_bytes += static_cast<int64_t>(k_eff) * itemsize;
    fixed_bytes = static_cast<int64_t>(out_cols) * k_eff * itemsize;
    if (fixed_bytes + row_bytes > cap) {
      plan.padded = false;
      row_bytes = compact_row;
      fixed_bytes = 0;
    }
  }
  const int64_t avail = cap - fixed_bytes;
  if (avail < compact_row) {
    // One compact row already breaches the cap — no scratch route can
    // honor it, so the caller must take the non-scratch path.
    plan.block_rows = 0u;
    plan.padded = false;
    return plan;
  }
  plan.block_rows = static_cast<uint32_t>(std::min<int64_t>(
      static_cast<int64_t>(rows), avail / row_bytes));
  return plan;
}

} // namespace mlx::core::omarchy
