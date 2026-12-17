// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Per-part policy for the sorted-expert gather tiles. Kept out of device.h so a
// threshold change does not invalidate the G14C kvarn parity receipt, which pins
// device.h's digest.
#pragma once

#include <cstddef>
#include <string>

namespace mlx::core::omarchy {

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

} // namespace mlx::core::omarchy
