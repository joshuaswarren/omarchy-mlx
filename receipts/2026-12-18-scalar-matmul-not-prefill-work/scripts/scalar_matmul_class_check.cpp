// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone check of the prefill-kernel classifier against the production header (encoder.h), no GPU needed:
//   1. the three un-tiled fallback matmuls (MatmulF32/F16/BF16, which run inside 1-token MLA decode) are not prefill work;
//   2. tiled, direct and Coopmat matmuls and every other prefill family still are, and decode kernels still are not;
//   3. through batch_work_budget(), a batch holding only fallback matmuls budgets as dense decode on a board whose prefill budget
//      differs (RTX 5060 Ti: 30000 dense, 3000 prefill), while a batch with a tiled kernel budgets as prefill.
// Build (headers only, nothing links):
//   g++ -std=c++20 -I "$OMARCHY_OVERLAY_HEADERS" -I "$MLX_INCLUDE" -o scalar_matmul_class_check scalar_matmul_class_check.cpp
// Run with MLX_OMARCHY_BATCH_WORK unset: it overrides the table for the whole process.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

#include "mlx/backend/omarchy/encoder.h"

namespace om = mlx::core::omarchy;

static int g_fail = 0;
#define CHECK(cond)                    \
  do {                                 \
    if (cond) {                        \
      std::printf("ok   %s\n", #cond); \
    } else {                           \
      std::printf("FAIL %s\n", #cond); \
      ++g_fail;                        \
    }                                  \
  } while (0)

// What the encoder does per dispatch: a batch is a prefill batch when any recorded kernel is prefill work.
static bool batch_is_prefill(std::initializer_list<std::string_view> kernels) {
  for (auto k : kernels) {
    if (om::is_prefill_work_kernel_name(k)) {
      return true;
    }
  }
  return false;
}

int main() {
  if (std::getenv("MLX_OMARCHY_BATCH_WORK") != nullptr) {
    std::printf("FAIL MLX_OMARCHY_BATCH_WORK is set; unset it, it overrides the table\n");
    return 2;
  }
  // 1. Fallbacks are decode-capable.
  CHECK(!om::is_prefill_work_kernel_name("MatmulF32"));
  CHECK(!om::is_prefill_work_kernel_name("MatmulF16"));
  CHECK(!om::is_prefill_work_kernel_name("MatmulBF16"));
  CHECK(!om::is_prefill_work_kernel_name("MatmulVecBF16"));

  // 2. Everything that was prefill work stays prefill work; decode kernels stay out.
  CHECK(om::is_prefill_work_kernel_name("MatmulBF16CoopmatXe16T256"));
  CHECK(om::is_prefill_work_kernel_name("MatmulF16Coopmat16Nax"));
  CHECK(om::is_prefill_work_kernel_name("MatmulDirectF16Nn"));
  CHECK(om::is_prefill_work_kernel_name("QmmPrefillIntelBF16T256"));
  CHECK(om::is_prefill_work_kernel_name("QmmBF16"));
  CHECK(om::is_prefill_work_kernel_name("SdpaCausalFlashCoopmatBF16"));
  CHECK(om::is_prefill_work_kernel_name("GatedDeltaPrefillCoopmatBF16"));
  CHECK(om::is_prefill_work_kernel_name("GatherQmmTileBF16"));
  CHECK(!om::is_prefill_work_kernel_name("QmmVecQ4WordSubgroupBF16"));
  CHECK(!om::is_prefill_work_kernel_name("FastRmsNormBF16"));

  // 3. Budget a DeepSeek-style decode batch (fallback matmuls plus dense decode kernels) and a prefill batch.
  const std::string card = "NVIDIA GeForce RTX 5060 Ti";
  const bool decode_batch = batch_is_prefill({"MatmulF16", "QmmVecQ4WordSubgroupBF16", "FastRmsNormBF16"});
  const bool prefill_batch = batch_is_prefill({"MatmulF16", "QmmPrefillCoopmatBF16X32FullN"});
  CHECK(!decode_batch);
  CHECK(prefill_batch);
  CHECK(om::batch_work_budget(card, decode_batch) == 30000);
  CHECK(om::batch_work_budget(card, prefill_batch) == 3000);

  std::printf(g_fail == 0 ? "ALL OK\n" : "%d FAILED\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
