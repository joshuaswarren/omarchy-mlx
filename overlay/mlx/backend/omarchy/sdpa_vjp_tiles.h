// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

namespace mlx::core::omarchy {
// local_size_y in sdpa_vjp_reduce.comp, including the ungrouped KV case.
inline constexpr int kSdpaVjpReduceRowsPerGroup = 4;


// Sliding-window attention geometry, shared by the SDPA fallback gate, the
// training forward and the tiled backward. Queries are aligned to the end of
// the keys: query i sits at key position r = i + (kL - qL). Key c is visible
// to it when |r - c| < window, and also c <= r under a causal mask.

// True when the window hides at least one key that the causal mask (if any)
// leaves visible. A window that hides nothing is plain attention.
constexpr bool sdpa_window_active(int window, int qL, int kL, bool causal) {
  return window > 0 && (window < kL || (!causal && window < qL));
}

// True when no element of the score tile rows [i0, i0 + bq) x columns
// [j0, j0 + bk) is visible, so the tile adds exactly zero to every gradient.
constexpr bool sdpa_vjp_tile_hidden(
    int i0,
    int bq,
    int j0,
    int bk,
    int diag_off,
    int window,
    bool causal) {
  const int r_first = i0 + diag_off;
  const int r_last = r_first + bq - 1;
  const int c_last = j0 + bk - 1;
  if (causal && j0 > r_last) {
    return true;
  }
  return window > 0 &&
      (r_first - c_last >= window || (!causal && j0 - r_last >= window));
}

// Score tile extents (rows, columns) of the backward. Without a window the
// default is one tile over the whole score plane. With one, tiles of about
// half the window (256 to 1024) let most of the plane be skipped. block, bq
// and bk are the MLX_SDPA_VJP_BLOCK / _BQ / _BK overrides; 0 means unset.
constexpr std::pair<int, int>
sdpa_vjp_blocks(int qL, int kL, int window, int block, int bq, int bk) {
  if (block <= 0) {
    block = std::max(qL, kL);
    if (window > 0) {
      block = 256;
      while (block < 1024 && block * 2 <= window / 2) {
        block *= 2;
      }
    }
  }
  return {
      std::max(1, std::min(bq > 0 ? bq : block, qL)),
      std::max(1, std::min(bk > 0 ? bk : block, kL))};
}

// Rows of the lse and delta passes that go into one dispatch. Those kernels
// give every score row its own workgroup and never read the grid size, so a
// dispatch holds at most max_groups rows. A chunk is a whole number of heads:
// the lse kernel takes the query from row % qL. A head longer than max_groups
// is not cut; the encoder refuses it by name.
constexpr uint32_t sdpa_vjp_row_chunk(int qL, uint32_t max_groups) {
  const uint32_t rows = static_cast<uint32_t>(std::max(qL, 1));
  return std::max(max_groups / rows, 1u) * rows;
}

} // namespace mlx::core::omarchy
