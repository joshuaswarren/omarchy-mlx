// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone check of the RTX 5060 Ti kBatchWorkCalibration row against the production header (encoder.h), no GPU needed.
//   1. the row's four fields, through both the table lookups and the batch_work_budget() entry the evaluator calls;
//   2. that no other board's row moved;
//   3. how many submissions one real Qwen3-4B decode token (224 dispatches) is cut into at each budget, using the
//      production batch_over_budget() predicate.
// Build (headers only, nothing links):
//   g++ -std=c++20 -I "$OMARCHY_OVERLAY_HEADERS" -I "$MLX_INCLUDE" -o batch_work_row_check batch_work_row_check.cpp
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

// Work-group count (gx*gy*gz) of every dispatch of one Qwen3-4B-4bit decode token, in dispatch order, read from a
// MLX_OMARCHY_GPU_PROFILE trace of the card (224 dispatches, 53083 work-groups; identical at ctx512 and ctx2048).
static const uint64_t kTokenGroups[] = {
    2, 1, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40,
    32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160,
    192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160,
    608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40,
    32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160,
    192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160,
    608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40,
    32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160,
    192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160,
    608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40,
    32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160,
    192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160,
    608, 160, 192, 40, 32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 192, 40,
    32, 160, 608, 160, 192, 40, 32, 160, 608, 160, 9496, 38, 1, 594, 38, 1,
};

// One eval node per dispatch (the decode graph is fully fused), flushed by the production predicate after each node,
// plus the finalize flush at the end of the token.
static int submissions_per_token(uint64_t work_budget) {
  int nodes = 0;
  uint64_t work = 0;
  int submissions = 0;
  for (uint64_t groups : kTokenGroups) {
    work += groups;
    ++nodes;
    if (om::batch_over_budget(nodes, work, om::batch_node_budget(), work_budget)) {
      ++submissions;
      nodes = 0;
      work = 0;
    }
  }
  if (nodes > 0) {
    ++submissions;
  }
  return submissions;
}

int main() {
  if (std::getenv("MLX_OMARCHY_BATCH_WORK") != nullptr) {
    std::printf("FAIL MLX_OMARCHY_BATCH_WORK is set; unset it, it overrides the table\n");
    return 2;
  }
  const std::string card = "NVIDIA GeForce RTX 5060 Ti";

  // 1. The row: dense decode, prefill, nvfp4 MoE decode, affine-Q4 MoE decode.
  CHECK(om::calibrated_batch_work(card) == 30000);
  CHECK(om::calibrated_prefill_batch_work(card) == 10000);
  CHECK(om::calibrated_moe_decode_batch_work(card) == 80000);
  CHECK(om::calibrated_moe_q4_decode_batch_work(card) == 20000);
  CHECK(om::batch_work_budget(card) == 30000);
  CHECK(om::batch_work_budget(card, /*has_prefill=*/true) == 10000);
  CHECK(om::batch_work_budget(card, false, /*has_moe_gather=*/true) == 80000);
  CHECK(om::batch_work_budget(card, false, false, /*has_moe_gather_q4=*/true) == 20000);

  // 2. Neighbouring boards keep their rows; an unlisted board keeps the fallback.
  CHECK(om::calibrated_batch_work("Apple GPU (G18G)") == UINT64_MAX);
  CHECK(om::calibrated_batch_work("Apple M5 Max (G17C B1)") == 100000);
  CHECK(om::calibrated_batch_work("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)") == 120000);
  CHECK(om::calibrated_batch_work("AMD Radeon RX 9070 (RADV GFX1201)") == 40000);
  CHECK(om::calibrated_batch_work("NVIDIA GeForce RTX 4090") == 0);
  CHECK(om::batch_work_budget("NVIDIA GeForce RTX 4090") == om::kBatchWorkFallback);

  // 3. What the budget does to one real token.
  std::printf("dispatches=%zu\n", sizeof(kTokenGroups) / sizeof(kTokenGroups[0]));
  uint64_t total = 0;
  for (uint64_t g : kTokenGroups) {
    total += g;
  }
  std::printf("work-groups per token=%llu\n", static_cast<unsigned long long>(total));
  for (uint64_t budget : {10000ull, 15000ull, 20000ull, 30000ull, 35000ull, 40000ull, 60000ull}) {
    std::printf("budget %6llu -> %d submissions per token\n", static_cast<unsigned long long>(budget), submissions_per_token(budget));
  }
  CHECK(total == 53083);
  CHECK(submissions_per_token(15000) == 4);  // the trace of the shipped row reports 4.0 vkQueueSubmit per token
  CHECK(submissions_per_token(30000) == 2);
  std::printf(g_fail == 0 ? "ALL OK\n" : "%d FAILED\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
