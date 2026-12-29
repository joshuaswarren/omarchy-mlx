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
#include "mlx/backend/omarchy/gather_qmm_prefill_select.h"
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

TEST_CASE("qmm_cmat8_f16_enabled, hw backing, and f16c8 row/kernel selection on measured G13C") {
  auto f16_caps = [](const char* name, bool has_f16_8, bool has_bf16_8, uint32_t sg = 32u) {
    auto c = caps(name, true, sg);
    c.cooperative_matrix_f16_8 = has_f16_8;
    c.cooperative_matrix_bf16_8 = has_bf16_8;
    c.shader_float16 = true;
    c.storage_buffer_16bit_access = true;
    c.shader_int16 = true;
    c.max_compute_work_group_invocations = 1024u;
    c.max_compute_work_group_size[0] = 1024u;
    c.max_compute_shared_memory_size = 32768u;
    return c;
  };
  for (bool native_bf16 : {false, true}) {
    CHECK(in_child([&] {
            unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
            return omarchy::qmm_cmat8_f16_enabled(
                f16_caps("Apple M1 Max (G13C C0)", true, native_bf16));
          }) == 0);
    CHECK(in_child([&] {
            setenv("MLX_OMARCHY_QMM_CMAT8_F16", "1", 1);
            return omarchy::qmm_cmat8_f16_enabled(
                f16_caps("Apple M1 Max (G13C C0)", true, native_bf16));
          }) == 1);
  }
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_QMM_CMAT8_F16", "0", 1);
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M1 Max (G13C C0)", true, true))
              ? 1 : 0;
        }) == 0);
  // Unmeasured parts stay off by default even when bf16 8x8x8 is absent
  // (G14C already defaults to SG4/K64 and must not opt into lower precision).
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M2 Max (G14C B1)", true, true))
              ? 1 : 0;
        }) == 0);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M2 Max (G14C B1)", true, false))
              ? 1 : 0;
        }) == 0);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M1 (G13G B1)", true, false))
              ? 1 : 0;
        }) == 0);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_QMM_CMAT8_F16");
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M1 Ultra (G13D)", true, false))
              ? 1 : 0;
        }) == 0);
  // Explicit opt-in (=1) works on any capable part, but missing features fail closed.
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_QMM_CMAT8_F16", "1", 1);
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M2 Max (G14C B1)", true, false))
              ? 1 : 0;
        }) == 1);
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_QMM_CMAT8_F16", "1", 1);
          return omarchy::qmm_cmat8_f16_enabled(
                     f16_caps("Apple M1 Max (G13C C0)", false, true))
              ? 1 : 0;
        }) == 0);
  // Physical hardware backing guard (capsim fail-closed on F32-only or limited hosts).
  constexpr uint32_t kF16C8Shared = 64u * 40u * 2u + 8u * 64u * 4u + 64u * 2u;
  {
    auto hw = f16_caps("Apple M1 Max (G13C C0)", true, false);
    CHECK(omarchy::qmm_cmat8_f16_hw_backed(hw, 64u, kF16C8Shared));
    CHECK(omarchy::qmm_cmat8_f16_hw_backed(hw, 128u, kF16C8Shared));

    auto f32_only = hw;
    f32_only.cooperative_matrix_f16_8 = false;
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(f32_only, 64u, kF16C8Shared));
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(f32_only, 128u, kF16C8Shared));

    auto no_f16 = hw;
    no_f16.shader_float16 = false;
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(no_f16, 64u, kF16C8Shared));

    auto no_16b = hw;
    no_16b.storage_buffer_16bit_access = false;
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(no_16b, 64u, kF16C8Shared));

    auto no_i16 = hw;
    no_i16.shader_int16 = false;
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(no_i16, 64u, kF16C8Shared));

    auto sg64 = hw;
    sg64.subgroup_size = 64u;
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(sg64, 64u, kF16C8Shared));

    auto wg128 = hw;
    wg128.max_compute_work_group_invocations = 128u;
    wg128.max_compute_work_group_size[0] = 128u;
    CHECK(omarchy::qmm_cmat8_f16_hw_backed(wg128, 64u, kF16C8Shared));
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(wg128, 128u, kF16C8Shared));

    auto tiny_smem = hw;
    tiny_smem.max_compute_shared_memory_size = kF16C8Shared - 1u;
    CHECK_FALSE(omarchy::qmm_cmat8_f16_hw_backed(tiny_smem, 64u, kF16C8Shared));
  }
  // Under cmat8_f16_active, G13C admits 128-row SG8 at M=512 (7 KiB LDS, 4 WG/core)
  // while the default FP32 path keeps 64-row SG4 below M=1024.
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          auto c = f16_caps("Apple M1 Max (G13C C0)", true, true);
          return static_cast<long>(omarchy::coopmat_tile_rows(512u, 32u, c, true, true, false));
        }) == 64);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_QMM_COOPMAT_P64_M");
          auto c = f16_caps("Apple M1 Max (G13C C0)", true, true);
          return static_cast<long>(omarchy::coopmat_tile_rows(512u, 32u, c, true, true, true));
        }) == 128);
  CHECK(omarchy::qmm_g4_pad_f16c8_kernel(128u, true, false, false) ==
        omarchy::ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM);
  CHECK(omarchy::qmm_g4_pad_f16c8_kernel(128u, true, true, true) ==
        omarchy::ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftMN1);
  CHECK(omarchy::qmm_g4_pad_f16c8_kernel(64u, true, false, false) ==
        omarchy::ComputeKernel::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64FullM);
}

TEST_CASE("gather_qmm G13C prefill selectors admit measured M1 Max only and honor combined predicates") {
  auto make_cm8_caps = [](const char* name, bool has_bf16_8, bool has_f16_8 = true) {
    auto c = caps(name, true, 32u);
    c.storage_buffer_16bit_access = true;
    c.shader_float16 = true;
    c.shader_int16 = true;
    c.cooperative_matrix_f16_8 = has_f16_8;
    c.cooperative_matrix_bf16_8 = has_bf16_8;
    c.max_compute_shared_memory_size = 32768u;
    return c;
  };
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_Q4_ROWS");
          return omarchy::gather_qmm_q4_rows_part_enabled("Apple M1 Max (G13C C0)") ? 1 : 0;
        }) == 1);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_Q4_ROWS");
          return omarchy::gather_qmm_q4_rows_part_enabled("Apple M1 Ultra (G13D)") ? 1 : 0;
        }) == 0);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_Q4_ROWS");
          return omarchy::gather_qmm_q4_rows_part_enabled("Apple M4 Pro (G16S B0)") ? 1 : 0;
        }) == 0);
  CHECK(in_child([] {
          setenv("MLX_OMARCHY_GATHER_Q4_ROWS", "0", 1);
          return omarchy::gather_qmm_q4_rows_part_enabled("Apple M1 Max (G13C C0)") ? 1 : 0;
        }) == 0);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_MIN_RPE");
          return static_cast<long>(
              omarchy::gather_qmm_tile_coopmat8_part_min_rpe("Apple M1 Max (G13C C0)"));
        }) == 24);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          return omarchy::gather_qmm_tile_coopmat8_part_default("Apple M1 Max (G13C C0)") ? 1 : 0;
        }) == 1);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          return omarchy::gather_qmm_tile_coopmat8_f16_part_default("Apple M1 Max (G13C C0)") ? 1 : 0;
        }) == 1);
  CHECK(in_child([] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT");
          return omarchy::gather_qmm_tile_coopmat8_part_expert("Apple M1 Max (G13C C0)") ? 1 : 0;
        }) == 1);
  // Combined BF16-as-F16 bridge admission + fold-yield on measured G13C
  // (works both when native BF16 8x8x8 is absent and when Borealis advertises
  // slower emulated BF16 8x8x8, and without MLX_OMARCHY_BF16_DIRECT).
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/false);
          return (omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) &&
                  omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, false) &&
                  omarchy::gather_qmm_tile_coopmat8_fold_yields(
                      c, false, true, false, 128u, 4u, 128, true, false))
              ? 1 : 0;
        }) == 1);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/true);
          return omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) ? 1 : 0;
        }) == 1);
  // Eligible sorted BF16 pair with native BF16 off: F16 bridge disabled -> fold DOES NOT yield.
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "0", 1);
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/false);
          return (omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) ||
                  omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, true) ||
                  omarchy::gather_qmm_tile_coopmat8_fold_yields(
                      c, false, true, true, 128u, 4u, 128, true, false))
              ? 1 : 0;
        }) == 0);
  // Same pair with native BF16 off and F16 bridge explicitly enabled -> fold yields.
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/false);
          return omarchy::gather_qmm_tile_coopmat8_fold_yields(
              c, false, true, false, 128u, 4u, 128, true, false) ? 1 : 0;
        }) == 1);
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "0", 1);
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/false);
          return omarchy::gather_qmm_tile_coopmat8_fold_yields(
              c, false, true, false, 128u, 4u, 128, true, false) ? 1 : 0;
        }) == 0);
  // Unmeasured parts stay off by default even when native BF16 8x8x8 is absent:
  // G14C (already in part_default), G13G, and G13D must NOT silently take reduced precision.
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M2 Max (G14C C0)", /*has_bf16_8=*/false);
          return (omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) ||
                  omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, true) ||
                  omarchy::gather_qmm_tile_coopmat8_fold_yields(
                      c, false, true, true, 128u, 4u, 128, true, false))
              ? 1 : 0;
        }) == 0);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M2 Max (G14C C0)", /*has_bf16_8=*/true);
          return (!omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) &&
                  omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, true) &&
                  !omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, false))
              ? 1 : 0;
        }) == 1);
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M1 (G13G B1)", /*has_bf16_8=*/false);
          return (omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_bridge_enabled(c) ||
                  omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) ||
                  omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, true))
              ? 1 : 0;
        }) == 0);
  // G13G with only F16_BF16=1 still fails combined admission without COOPMAT8=1.
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
          auto c = make_cm8_caps("Apple M1 (G13G B1)", /*has_bf16_8=*/false);
          return omarchy::gather_qmm_tile_coopmat8_bf16_as_f16_admitted(c) ? 1 : 0;
        }) == 0);
  // G13G with both COOPMAT8=1 and F16_BF16=1 passes combined admission.
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "1", 1);
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
          auto c = make_cm8_caps("Apple M1 (G13G B1)", /*has_bf16_8=*/false);
          return omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, false) ? 1 : 0;
        }) == 1);
  // Unmeasured G13D stays off by default.
  CHECK(in_child([&] {
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
          unsetenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16");
          auto c = make_cm8_caps("Apple M1 Ultra (G13D)", /*has_bf16_8=*/false);
          return omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, false) ? 1 : 0;
        }) == 0);
  // Missing required hardware features fail closed even when env-forced.
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "1", 1);
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/false);
          c.shader_int16 = false;
          return omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, false) ? 1 : 0;
        }) == 0);
  CHECK(in_child([&] {
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8", "1", 1);
          setenv("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16", "1", 1);
          auto c = make_cm8_caps("Apple M1 Max (G13C C0)", /*has_bf16_8=*/false, /*has_f16_8=*/false);
          return omarchy::gather_qmm_tile_coopmat8_admitted(c, false, true, false) ? 1 : 0;
        }) == 0);
}
