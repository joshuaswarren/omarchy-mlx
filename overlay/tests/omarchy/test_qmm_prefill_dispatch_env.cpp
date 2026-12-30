// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Host tests for the pure dispatch helpers of qmm_prefill_select.h that no
// other suite pins: the tile-family capability probe, the CMAT16 device
// defaults, the prefer-64 and rows128 M floors, the cheap-dequant env read
// and the workgroups-per-core occupancy floor.
//
// No GPU, no Vulkan, no shader compilation: every function under test is a
// pure selector over a CapabilityReport, a device name or an environment
// variable. The helpers that read the environment run in a forked child, so
// each case starts from a clean process: coopmat_workgroups_per_core() memoizes
// its parse in a function-local static, and env_str() caches per eval epoch.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <string>

#include "mlx/backend/omarchy/compute.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/qmm_prefill_select.h"

namespace omarchy = mlx::core::omarchy;

namespace {

// Runs `body` in a forked child and returns the long it wrote. A child that
// dies without writing returns -1, which no case below expects.
template <typename Body>
long in_child(Body&& body) {
  int fds[2];
  if (pipe(fds) != 0) {
    return -1;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(fds[0]);
    close(fds[1]);
    return -1;
  }
  if (pid == 0) {
    close(fds[0]);
    const long value = static_cast<long>(body());
    const ssize_t written = write(fds[1], &value, sizeof(value));
    (void)written;
    _exit(0);
  }
  close(fds[1]);
  long out = -1;
  const ssize_t got = read(fds[0], &out, sizeof(out));
  (void)got;
  close(fds[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  return out;
}

omarchy::CapabilityReport caps(
    const std::string& device_name,
    bool f32_8,
    uint32_t subgroup_size) {
  omarchy::CapabilityReport report;
  report.device_name = device_name;
  report.cooperative_matrix_f32_8 = f32_8;
  report.subgroup_size = subgroup_size;
  return report;
}

constexpr uint32_t kClamp32 = 0xffffffffu;

} // namespace

TEST_CASE("the tile family needs the fp32 8x8x8 shape and a 32-lane subgroup") {
  CHECK(omarchy::qmm_coopmat_tile_family_capable(caps("Apple M1 Max (G13C C0)", true, 32u)));
  // RADV-class parts advertise wave64 and stay off the 32-lane family.
  CHECK_FALSE(omarchy::qmm_coopmat_tile_family_capable(caps("AMD Radeon RX 7600 (GFX1102)", true, 64u)));
  // ANV and NVIDIA-class parts advertise no fp32 8x8x8 shape at all.
  CHECK_FALSE(omarchy::qmm_coopmat_tile_family_capable(caps("Intel Arc B580", false, 32u)));
  CHECK_FALSE(omarchy::qmm_coopmat_tile_family_capable(caps("NVIDIA RTX 5060 Ti", false, 32u)));
  // A device that reports no subgroup size never enters the family.
  CHECK_FALSE(omarchy::qmm_coopmat_tile_family_capable(caps("llvmpipe", true, 0u)));
}

TEST_CASE("the CMAT16 column tile is 64 wide on RDNA4 and 32 elsewhere") {
  CHECK(omarchy::qmm_cmat16_tilen_default("AMD Radeon RX 9070 (GFX1201)") == 64u);
  CHECK(omarchy::qmm_cmat16_tilen_default("AMD Radeon RX 9060 XT (GFX1200)") == 64u);
  CHECK(omarchy::qmm_cmat16_tilen_default("AMD Radeon RX 7600 (GFX1102)") == 32u);
  CHECK(omarchy::qmm_cmat16_tilen_default("NVIDIA RTX 5060 Ti") == 32u);
  CHECK(omarchy::qmm_cmat16_tilen_default("Apple M1 Max (G13C C0)") == 32u);
}

TEST_CASE("the CMAT16 m floor is the measured one of each part") {
  CHECK(omarchy::qmm_cmat16_min_m_default("AMD Radeon RX 9070 (GFX1201)") == 64u);
  CHECK(omarchy::qmm_cmat16_min_m_default("NVIDIA RTX 5060 Ti") == 80u);
  // RDNA3 keeps the measured 1024 floor.
  CHECK(omarchy::qmm_cmat16_min_m_default("AMD Radeon RX 7600 (GFX1102)") == 1024u);
  CHECK(omarchy::qmm_cmat16_min_m_default("Apple M1 Max (G13C C0)") == 1024u);
}

TEST_CASE("the CMAT16 staged-K step follows the env only for a built step") {
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_CMAT16_STEPK");
          return omarchy::qmm_cmat16_stepk_requested();
        }) == 32);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CMAT16_STEPK", "64", 1);
          return omarchy::qmm_cmat16_stepk_requested();
        }) == 64);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CMAT16_STEPK", "32", 1);
          return omarchy::qmm_cmat16_stepk_requested();
        }) == 32);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CMAT16_STEPK", "16", 1);
          return omarchy::qmm_cmat16_stepk_requested();
        }) == 16);
  // A step no build exists for keeps the default, as does an empty value.
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CMAT16_STEPK", "48", 1);
          return omarchy::qmm_cmat16_stepk_requested();
        }) == 32);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CMAT16_STEPK", "", 1);
          return omarchy::qmm_cmat16_stepk_requested();
        }) == 32);
}

TEST_CASE("the prefer-64 threshold lives on the measured parts only") {
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          return omarchy::qmm_coopmat_pref64_m("Apple M1 Max (G13C C0)");
        }) == 1024);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          return omarchy::qmm_coopmat_pref64_m("Apple M1 Ultra (G13D)");
        }) == 1024);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          return omarchy::qmm_coopmat_pref64_m("Apple M2 Max (G14C B1)");
        }) == 1024);
  // G13G measured the opposite direction and G16S defaults to 64 outright.
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          return omarchy::qmm_coopmat_pref64_m("Apple M1 (G13G B1)");
        }) == 0);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          return omarchy::qmm_coopmat_pref64_m("Apple M4 Pro (G16S B1)");
        }) == 0);
  // The override applies to the gated parts only.
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "512", 1);
          return omarchy::qmm_coopmat_pref64_m("Apple M1 Max (G13C C0)");
        }) == 512);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_P64_M", "512", 1);
          return omarchy::qmm_coopmat_pref64_m("Apple M1 (G13G B1)");
        }) == 0);
}

TEST_CASE("the 128-row tile takes short ragged M on G13G only") {
  // 13-inch M1: 128 <= M < 256 that is not a whole number of 64-row tiles.
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_ROWS128_MIN_M");
          return omarchy::qmm_rows128_min_m("Apple M1 (G13G B1)", 129u);
        }) == 128);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_ROWS128_MIN_M");
          return omarchy::qmm_rows128_min_m("Apple M1 (G13G B1)", 255u);
        }) == 128);
  // An exact 64-row grid wins there, so the floor stays at the shipped 256.
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_ROWS128_MIN_M");
          return omarchy::qmm_rows128_min_m("Apple M1 (G13G B1)", 192u);
        }) == 256);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_ROWS128_MIN_M");
          return omarchy::qmm_rows128_min_m("Apple M1 Max (G13C C0)", 129u);
        }) == 256);
  // The override applies on every part, but never below one whole row tile.
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_ROWS128_MIN_M", "512", 1);
          return omarchy::qmm_rows128_min_m("Apple M1 Max (G13C C0)", 129u);
        }) == 512);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_ROWS128_MIN_M", "64", 1);
          return omarchy::qmm_rows128_min_m("Apple M1 Max (G13C C0)", 129u);
        }) == 128);
}

TEST_CASE("the cheap-dequant twin is off unless the env says 1") {
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_CHEAP_DEQ");
          return omarchy::qmm_cheap_deq_env() ? 1 : 0;
        }) == 0);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CHEAP_DEQ", "1", 1);
          return omarchy::qmm_cheap_deq_env() ? 1 : 0;
        }) == 1);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CHEAP_DEQ", "0", 1);
          return omarchy::qmm_cheap_deq_env() ? 1 : 0;
        }) == 0);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_CHEAP_DEQ", "", 1);
          return omarchy::qmm_cheap_deq_env() ? 1 : 0;
        }) == 0);
}

TEST_CASE("the occupancy floor keeps the compiled value unless the env names one") {
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE");
          return omarchy::coopmat_workgroups_per_core();
        }) == 6);
  // 0 disables the step-down and restores the shipped pick exactly.
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "0", 1);
          return omarchy::coopmat_workgroups_per_core();
        }) == 0);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "12", 1);
          return omarchy::coopmat_workgroups_per_core();
        }) == 12);
  // A malformed value keeps the compiled-in floor.
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "abc", 1);
          return omarchy::coopmat_workgroups_per_core();
        }) == 6);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "12x", 1);
          return omarchy::coopmat_workgroups_per_core();
        }) == 6);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "", 1);
          return omarchy::coopmat_workgroups_per_core();
        }) == 6);
  // A huge value is clamped, not reinterpreted as the default.
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE", "99999999999", 1);
          return omarchy::coopmat_workgroups_per_core();
        }) == static_cast<long>(kClamp32));
}
