// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone check of the RTX 5060 Ti kBatchWorkCalibration row against the production header (encoder.h), no GPU needed:
//   1. the row's four fields, through the table lookups and through the batch_work_budget() entry the evaluator calls, for each
//      batch class (dense, prefill, nvfp4 MoE gather, affine-Q4 MoE gather);
//   2. that no other board's row moved and an unlisted board keeps the fallback.
// Build (headers only, nothing links):
//   g++ -std=c++20 -I "$OMARCHY_OVERLAY_HEADERS" -I "$MLX_INCLUDE" -o prefill_budget_row_check prefill_budget_row_check.cpp
// Run with MLX_OMARCHY_BATCH_WORK unset: it overrides the table for the whole process.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "mlx/backend/omarchy/encoder.h"

namespace om = mlx::core::omarchy;

static int g_fail = 0;
#define CHECK(cond)                           \
  do {                                        \
    if (cond) {                               \
      std::printf("ok   %s\n", #cond);        \
    } else {                                  \
      std::printf("FAIL %s\n", #cond);        \
      ++g_fail;                               \
    }                                         \
  } while (0)

int main() {
  if (std::getenv("MLX_OMARCHY_BATCH_WORK") != nullptr) {
    std::printf("FAIL MLX_OMARCHY_BATCH_WORK is set; unset it, it overrides the table\n");
    return 2;
  }
  const std::string card = "NVIDIA GeForce RTX 5060 Ti";

  // 1. The row: dense decode, prefill, nvfp4 MoE decode, affine-Q4 MoE decode.
  CHECK(om::calibrated_batch_work(card) == 30000);
  CHECK(om::calibrated_prefill_batch_work(card) == 3000);
  CHECK(om::calibrated_moe_decode_batch_work(card) == 80000);
  CHECK(om::calibrated_moe_q4_decode_batch_work(card) == 20000);
  CHECK(om::batch_work_budget(card) == 30000);
  CHECK(om::batch_work_budget(card, /*has_prefill=*/true) == 3000);
  CHECK(om::batch_work_budget(card, false, /*has_moe_gather=*/true) == 80000);
  CHECK(om::batch_work_budget(card, false, false, /*has_moe_gather_q4=*/true) == 20000);

  // 2. Neighbouring boards keep their rows, prefill fields included; an unlisted board keeps the fallback.
  CHECK(om::calibrated_batch_work("Apple GPU (G18G)") == UINT64_MAX);
  CHECK(om::calibrated_batch_work("Apple M5 Max (G17C B1)") == 100000);
  CHECK(om::calibrated_prefill_batch_work("Apple M5 Max (G17C B1)") == 60000);
  CHECK(om::calibrated_batch_work("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)") == 120000);
  CHECK(om::calibrated_prefill_batch_work("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)") == 120000);
  CHECK(om::calibrated_batch_work("AMD Radeon RX 9070 (RADV GFX1201)") == 40000);
  CHECK(om::calibrated_prefill_batch_work("AMD Radeon RX 9070 (RADV GFX1201)") == 10000);
  CHECK(om::calibrated_batch_work("NVIDIA GeForce RTX 4090") == 0);
  CHECK(om::batch_work_budget("NVIDIA GeForce RTX 4090", true) == om::kBatchWorkFallback);

  std::printf(g_fail == 0 ? "ALL OK\n" : "%d FAILED\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
