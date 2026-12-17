// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Pure selection test for intel_qmm_tile() (qmm_prefill_select.h): which of the
// 32x32, 128x128 and 256x128 builds of the Intel bf16 q4 qmm prefill tile a call
// takes (by row count). All three are bit-identical, so the pick is speed only; the
// cases pin the measured Arc Pro B60 crossovers, the device-limit fallbacks and the
// kill switch.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdlib>

#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"

using mlx::core::omarchy::IntelQmmTile;
using mlx::core::omarchy::intel_qmm_ragged_tile;
using mlx::core::omarchy::intel_qmm_tile;
using mlx::core::omarchy::kIntelQmmS16Shared;
using mlx::core::omarchy::kIntelQmmT128Shared;
using mlx::core::omarchy::kIntelQmmT256Shared;

namespace {

struct EnvGuard {
  EnvGuard() {
    unsetenv("MLX_OMARCHY_QMM_INTEL_BIG");
    unsetenv("MLX_OMARCHY_QMM_INTEL_RAGGED");
  }
  ~EnvGuard() {
    unsetenv("MLX_OMARCHY_QMM_INTEL_BIG");
    unsetenv("MLX_OMARCHY_QMM_INTEL_RAGGED");
  }
};

constexpr uint32_t kInvocations = 1024u;
constexpr uint32_t kShared = 49152u; // what the B60 advertises

constexpr uint32_t kN = 4096u;

IntelQmmTile pick(uint32_t m, uint32_t n = kN) {
  return intel_qmm_tile(m, n, kInvocations, kShared);
}

} // namespace

TEST_CASE("192 rows and up take the 256x128 tile") {
  EnvGuard guard;
  // 512 and 1024 row chunks (cap-1024 prefill), the 256-row chunk, and the 240-row aligned tail.
  CHECK(pick(1024) == IntelQmmTile::T256);
  CHECK(pick(512) == IntelQmmTile::T256);
  CHECK(pick(256) == IntelQmmTile::T256);
  CHECK(pick(240) == IntelQmmTile::T256);
  CHECK(pick(192) == IntelQmmTile::T256);
}

TEST_CASE("64 to 191 rows take 128x128, shorter calls keep the 32x32 tile") {
  EnvGuard guard;
  CHECK(pick(176) == IntelQmmTile::T128);
  CHECK(pick(128) == IntelQmmTile::T128);
  CHECK(pick(64) == IntelQmmTile::T128);
  CHECK(pick(48) == IntelQmmTile::M32);
  CHECK(pick(32) == IntelQmmTile::M32);
  CHECK(pick(16) == IntelQmmTile::M32);
}

TEST_CASE("narrow outputs keep the 32x32 tile") {
  EnvGuard guard;
  // 512 x 32 and 512 x 128 are latency-bound: the large tiles lose 4 to 19%.
  CHECK(pick(512, 32) == IntelQmmTile::M32);
  CHECK(pick(1024, 128) == IntelQmmTile::M32);
  CHECK(pick(512, 255) == IntelQmmTile::M32);
  CHECK(pick(512, 256) == IntelQmmTile::T256);
  CHECK(pick(512, 1024) == IntelQmmTile::T256);
}

TEST_CASE("device limits gate each tile") {
  EnvGuard guard;
  // No 1024-lane workgroups: the 128x128 build still runs.
  CHECK(intel_qmm_tile(512, kN, 512u, kShared) == IntelQmmTile::T128);
  CHECK(intel_qmm_tile(512, kN, 256u, kShared) == IntelQmmTile::M32);
  // Shared memory between the two static footprints (the B60 advertises exactly the 256x128 one).
  CHECK(kIntelQmmT256Shared == 49152u);
  CHECK(intel_qmm_tile(512, kN, kInvocations, kIntelQmmT256Shared - 1u) == IntelQmmTile::T128);
  CHECK(intel_qmm_tile(512, kN, kInvocations, kIntelQmmT128Shared - 1u) == IntelQmmTile::M32);
  CHECK(kIntelQmmT128Shared < kIntelQmmT256Shared);
}

TEST_CASE("MLX_OMARCHY_QMM_INTEL_BIG=0 restores the 32x32 build") {
  EnvGuard guard;
  setenv("MLX_OMARCHY_QMM_INTEL_BIG", "0", 1);
  CHECK(pick(512) == IntelQmmTile::M32);
  CHECK(pick(128) == IntelQmmTile::M32);
  setenv("MLX_OMARCHY_QMM_INTEL_BIG", "1", 1);
  CHECK(pick(512) == IntelQmmTile::T256);
}

TEST_CASE("ragged row counts take the small or large tiles, never the 32x32 build") {
  EnvGuard guard;
  const auto ragged = [](uint32_t m, uint32_t n = kN) {
    return intel_qmm_ragged_tile(m, n, kInvocations, kShared);
  };
  // The 15-row tail chunk of a 16-aligned prompt, and its neighbours.
  CHECK(ragged(15) == IntelQmmTile::S16);
  CHECK(ragged(7) == IntelQmmTile::S16);
  CHECK(ragged(47) == IntelQmmTile::S16);
  CHECK(ragged(63) == IntelQmmTile::S16);
  // Large ragged chunks follow the aligned pick.
  CHECK(ragged(100) == IntelQmmTile::T128);
  CHECK(ragged(1023) == IntelQmmTile::T256);
  // Narrow outputs (the 32-column GDN gate projections) take S16 at any row count.
  CHECK(ragged(15, 32) == IntelQmmTile::S16);
  CHECK(ragged(1023, 32) == IntelQmmTile::S16);
}

TEST_CASE("ragged pick respects device limits and its kill switch") {
  EnvGuard guard;
  CHECK(kIntelQmmS16Shared == 10240u);
  // No room for the small build: the caller keeps the previous route.
  CHECK(intel_qmm_ragged_tile(15, kN, 64u, kShared) == IntelQmmTile::M32);
  CHECK(intel_qmm_ragged_tile(15, kN, kInvocations, kIntelQmmS16Shared - 1u) == IntelQmmTile::M32);
  CHECK(intel_qmm_ragged_tile(15, kN, 128u, kIntelQmmS16Shared) == IntelQmmTile::S16);
  setenv("MLX_OMARCHY_QMM_INTEL_RAGGED", "0", 1);
  CHECK(intel_qmm_ragged_tile(15, kN, kInvocations, kShared) == IntelQmmTile::M32);
  CHECK(intel_qmm_ragged_tile(1023, kN, kInvocations, kShared) == IntelQmmTile::M32);
  setenv("MLX_OMARCHY_QMM_INTEL_RAGGED", "1", 1);
  CHECK(intel_qmm_ragged_tile(15, kN, kInvocations, kShared) == IntelQmmTile::S16);
}
