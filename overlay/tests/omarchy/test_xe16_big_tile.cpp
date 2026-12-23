// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Pure selection test for xe16_dense_tile() (qmm_prefill_select.h): which build of
// the Xe16 dense bf16 matmul a call takes. The 128x128 and 256x128 builds are
// bit-identical to the 32x32 one per output element, so the pick is speed and
// alignment safety only: the 16-byte staged loads need aligned operand rows.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdlib>

#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"

using mlx::core::omarchy::Xe16DenseTile;
using mlx::core::omarchy::xe16_dense_tile;

namespace {

struct EnvGuard {
  EnvGuard() { unsetenv("MLX_OMARCHY_NO_MATMUL_XE16_BIG"); }
  ~EnvGuard() { unsetenv("MLX_OMARCHY_NO_MATMUL_XE16_BIG"); }
};

constexpr uint32_t kLanes = 1024u;
constexpr uint32_t kShared = 49152u;

Xe16DenseTile pick(uint32_t m, uint32_t n, uint32_t k, uint32_t flags = 1u, bool aligned = true) {
  return xe16_dense_tile(m, n, k, flags, aligned, kLanes, kShared);
}

} // namespace

TEST_CASE("attention score and prob products take the big tiles") {
  EnvGuard guard;
  // The shapes the Qwen3.8 prefill dispatches (chunk 1024 and its 1008-row tail chunk).
  CHECK(pick(1024, 1024, 256, 1u) == Xe16DenseTile::T256);
  CHECK(pick(1008, 2032, 256, 1u) == Xe16DenseTile::T256);
  CHECK(pick(1024, 256, 1024, 0u) == Xe16DenseTile::T256);
  CHECK(pick(1008, 256, 2032, 0u) == Xe16DenseTile::T256);
}

TEST_CASE("row count picks the tile height") {
  EnvGuard guard;
  CHECK(pick(192, 256, 256) == Xe16DenseTile::T256);
  CHECK(pick(191, 256, 256) == Xe16DenseTile::T128);
  CHECK(pick(64, 256, 256) == Xe16DenseTile::T128);
  CHECK(pick(63, 256, 256) == Xe16DenseTile::M32);
}

TEST_CASE("shape and alignment gates keep the 32x32 build") {
  EnvGuard guard;
  CHECK(pick(1024, 256, 250) == Xe16DenseTile::M32);           // K not a multiple of 16
  CHECK(pick(1024, 252, 256) == Xe16DenseTile::M32);           // N not a multiple of 8
  CHECK(pick(1024, 32, 256) == Xe16DenseTile::M32);            // narrow N
  CHECK(pick(1024, 256, 256, 4u) == Xe16DenseTile::M32);       // column-major lhs
  CHECK(pick(1024, 256, 256, 1u, false) == Xe16DenseTile::M32); // unaligned offsets or strides
  CHECK(pick(1024, 256, 256, 5u) == Xe16DenseTile::M32);
}

TEST_CASE("device limits gate each tile") {
  EnvGuard guard;
  CHECK(xe16_dense_tile(1024, 256, 256, 1u, true, 512u, kShared) == Xe16DenseTile::T128);
  CHECK(xe16_dense_tile(1024, 256, 256, 1u, true, 256u, kShared) == Xe16DenseTile::M32);
  CHECK(xe16_dense_tile(1024, 256, 256, 1u, true, kLanes, 49151u) == Xe16DenseTile::T128);
  CHECK(xe16_dense_tile(1024, 256, 256, 1u, true, kLanes, 32767u) == Xe16DenseTile::M32);
}

TEST_CASE("MLX_OMARCHY_NO_MATMUL_XE16_BIG=1 restores the 32x32 build") {
  EnvGuard guard;
  setenv("MLX_OMARCHY_NO_MATMUL_XE16_BIG", "1", 1);
  CHECK(pick(1024, 256, 256) == Xe16DenseTile::M32);
  setenv("MLX_OMARCHY_NO_MATMUL_XE16_BIG", "0", 1);
  CHECK(pick(1024, 256, 256) == Xe16DenseTile::T256);
}
