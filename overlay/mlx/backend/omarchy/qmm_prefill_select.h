// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Pure row-tile and kernel-variant selection for the cooperative-matrix qmm
// prefill (shaders/qmm_prefill_coopmat.comp and its 16/32/64-row builds).
// Moved here from primitives.cpp so tests can pin the 64-row gate: the
// 64-row default is a 4-bit group-64 transposed FullN route only
// (review of #508); every other format and non-FullN shape keeps the
// 32-row tile. G16S defaults to 64-row G4+LdsPad; G13C, G14C and G13G
// default to 128-row SG8 K=64 where the grid fills the part, stepping
// down to 64-row SG4 (G13G at STEP_K=32). Unlisted parts follow the
// capability probe (DEC-17): the measured-good tile defaults apply
// where the fp32 8x8x8 shape, 32-lane subgroup, workgroup size and
// shared-memory floor all admit them, so a part that can legally
// dispatch the family takes the same picks the measured parts do.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include "mlx/backend/omarchy/device.h"

namespace mlx::core::omarchy {

// qmm_fma.comp: four warps x ROWS=4 cover 16 rows. On G18G keep one
// M band: versus ROWS=8 this halves staged X and accumulator work with
// the same weight stream and ascending-K chain. At 17 rows a second
// band would reread W. RADV keeps its measured two-band limit (receipt
// 2026-12-10-w7y-prefill-rows4-radv-gfx1201.md).
inline uint32_t qmm_fma_rows4_max_m(const std::string& device_name) {
  const char* v = omarchy::env_str("MLX_OMARCHY_QMM_FMA_R4_MAX_M");
  if (v != nullptr && *v != '\0') {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end != v && *end == '\0') {
      return static_cast<uint32_t>(std::min<unsigned long>(parsed, 32u));
    }
  }
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    return 32u;
  }
  return device_name.find("G18G") != std::string::npos ? 16u : 0u;
}

// GPU core count for the parts this backend has measured. Vulkan
// reports no core count, Device::capabilities() carries none and
// mx.device_info() exposes none, so the width has to come from the
// device name the driver reports. Only names this project has run a
// per-shape occupancy census on are listed; anything else returns 0,
// which keeps every dispatch on the shape it has today. Match is
// exact, because the name does not distinguish a 24-core M1 Max from a
// 32-core one and guessing high would step tiles down on a part that
// never showed it needs them.
// The G15/G17 entries are the exception G17C started: they match the
// chip id as a substring, so any binned revision of the part takes the
// row. Those rows state the top bin and a smaller real part only clears
// the per-core floor sooner — the same conservative direction the
// exact-match G14C/G16S rows already accept.
// The M2 Max name ("Apple M2 Max (G14C B1)") does not distinguish the
// 30-core from the 38-core part either; our fleet M2 is 38-core
// (device_info.cpp maps apple,t6021 -> 38 from the device tree). If a
// 30-core G14C appears it will also match this entry: the occupancy
// step-down is conservative on a smaller part (fewer cores means the
// grid clears the per-core floor sooner, so the wider tile wins), which
// is the safe direction.
inline uint32_t apple_gpu_cores(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GPU_CORES")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if (device_name == "Apple M1 (G13G B1)") {
    return 8u;
  }
  if (device_name == "Apple M1 Max (G13C C0)") {
    return 32u;
  }
  if (device_name.find("G13D") != std::string::npos) {
    // Apple M1 Ultra (t6002): 64-core GPU (dual fused G13C; binned 48-core
    // clears the floor sooner, conservative direction same as G16S/G14C).
    return 64u;
  }
  if (device_name == "Apple M2 Max (G14C B1)") {
    return 38u;
  }
  if (device_name == "Apple M4 Pro (G16S B1)") {
    // M4 Pro J616s/T6040, 20-core GPU (docs/m4-linux.md; the G401 audit
    // names its small-M prefill arm). The name does not distinguish the
    // binned 16-core part; a smaller real part clears the floor sooner
    // than a 20-core guess assumes, so the step-down fires less often
    // than ideal, never more - the conservative direction this table
    // already accepts for G14C. Without a count here the G16S grid
    // never compares against the floor at all: the small-M arm of the
    // route was unreachable and the 64-row fill gate was vacuous.
    return 20u;
  }
  if (device_name.find("G15G") != std::string::npos) {
    // Apple M3 (t8122): 10-core GPU per the ane-soc records. The binned
    // 8-core part clears the per-core floor sooner, the conservative
    // direction this table already accepts for G14C and G16S.
    return 10u;
  }
  if (device_name.find("G15S") != std::string::npos) {
    // Apple M3 Pro (t6030): 18-core top bin; a 14-core part clears the
    // floor sooner, same conservative direction.
    return 18u;
  }
  if (device_name.find("G15C") != std::string::npos) {
    // Apple M3 Max (t6031/t6034): 40-core top bin; the 30-core variant
    // clears the floor sooner, same conservative direction.
    return 40u;
  }
  if (device_name.find("G16C") != std::string::npos) {
    // Apple M4 Max (t6041): 40-core top bin; the 32-core part clears the
    // floor sooner, same conservative direction.
    return 40u;
  }
  if (device_name.find("G17C") != std::string::npos) {
    // M5 Max: initial value matching G14C (same Max class) pending calibration on M5
    return 38u;
  }
  return 0u;
}

// Occupancy floor for the coopmat prefill tile, in workgroups per GPU
// core: below it the 16-row twin is dispatched instead of the shipped
// 32-row one. Both sides of this number are measured on the M1 Max at
// m=1053, k=896, 32-rows against 16-rows per shape
// (receipts/2026-09-14-qmm-occupancy-tilem/):
//
//   n    workgroups  wg/core   32 rows   16 rows
//   128         132      4.1   213.6us   165.7us   -22.4%
//   256         264      8.2   225.7us   300.7us   +33.3%
//   384         396     12.4   249.7us   434.8us   +74.1%
//   896         924     28.9   509.2us   759.5us   +49.2%
//
// So the trade turns over between 4.1 and 8.2, and 6 is the midpoint
// that separates the two measured grids (6 x 32 = 192, strictly between
// 132 and 264). It is deliberately not larger: halving the rows halves
// how many outputs share one staged 16x32 weight tile, and past the
// crossover that reuse loss dominates by tens of percent. On the base
// M1 the same floor is 48 workgroups, which every real prefill grid
// clears, so the base M1 keeps the shipped tile untouched.
// MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE overrides it for A/B; 0 disables
// the step-down and restores the shipped pick exactly.
constexpr uint32_t kCoopmatWorkgroupsPerCore = 6u;

inline uint32_t coopmat_workgroups_per_core() {
  static const uint32_t value = [] {
    const char* env = omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_WG_PER_CORE");
    if (env == nullptr) {
      return kCoopmatWorkgroupsPerCore;
    }
    char* end = nullptr;
    unsigned long parsed = std::strtoul(env, &end, 10);
    // A malformed value keeps the compiled-in floor; a huge one is
    // clamped rather than quietly reinterpreted as the default, because
    // "as small a tile as possible" is a thing an A/B run asks for.
    if (end == env || *end != '\0') {
      return kCoopmatWorkgroupsPerCore;
    }
    return static_cast<uint32_t>(
        std::min<unsigned long>(parsed, 0xfffffffful));
  }();
  return value;
}

// Output rows per coopmat workgroup: the shipped 32, or the 16-row twin
// when the shape-derived grid cannot fill the part. Halving the rows
// doubles the grid and halves weight-tile reuse; 16 is the floor
// because an 8-row, 32-lane variant was built and measured and lost
// even at 4.1 workgroups per core (58% slower than 32 rows), so there
// is nothing below 16 worth dispatching. Both row counts keep one
// output's k chain identical, so the pick does not move generated ids.
//
// A prompt of at most 16 rows fills one 16-row tile: the 32-row tile
// would pad it to 32 (a 13-token prompt runs 19 dead rows through
// every mma and A load) while the grid stays one m-group either way,
// so nothing is traded for the halved per-step work. Contract prompts
// are 11-18 tokens; on T8103 the 13-token prefill GEMMs at 32 rows
// cost 400-950 us each, 133 of them per first token.
// Cooperative-matrix capability probe for the qmm tile family (DEC-17):
// every kernel the row/variant selectors below pick emits the fp32 8x8x8
// subgroup shape, so a part has to advertise that shape and report the
// 32-lane subgroup the shaders are built for before any tile default can
// apply to it. A part that meets the probe takes the measured-good
// defaults of the parts the family was measured on (no-gating: a
// measured loss is a named exception, not another entry condition).
// RADV-class parts advertise subgroup_size 64 and stay off until a
// wave64 build exists; ANV (bf16 XMX only) and NVIDIA (f16 16x16x16
// only) parts advertise no fp32 8x8x8 shape and take their own routes.
inline bool qmm_coopmat_tile_family_capable(const CapabilityReport& caps) {
  return caps.cooperative_matrix_f32_8 && caps.subgroup_size == 32u;
}

// Staged-tile shared-memory floors, matching need_ratio at the dispatch
// site: STEP_K=64 doubles the B tile to 64x36 f32 and adds the 64-word
// coalesced-W run (kSg8K64SharedBytes); STEP_K=32 halves it.
constexpr uint32_t kQmmCoopmatTileSharedK64 = (64u * 36u + 64u) * 4u;
constexpr uint32_t kQmmCoopmatTileSharedK32 = 32u * 36u * 4u;

inline bool qmm_coopmat_rows128_requested(const CapabilityReport& caps) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  if (env != nullptr && env[0] != '\0') {
    const std::string v(env);
    if (v == "128sg8" || v == "128") {
      return true;
    }
    if (v == "64" || v == "64sg4" || v == "32" || v == "0" || v == "16") {
      return false;
    }
  }
  // Measured table: G13C (M1 Max), G14C (M2 Max) and G13G (13-inch M1)
  // default to 128-row SG8 coalesced-W K=64 where the grid fills the
  // part, stepping down to 64-row SG4 K=64 for smaller M/N. G13G
  // measured: prefill512 2.05-2.15x vs the 64-row SG4 default (9B 101.6
  // vs 49.5 tok/s, 4B 210.3 vs 98.0, ids identical, 5-pair ABBA on main
  // 1f854b9b85).
  const std::string& device_name = caps.device_name;
  if (device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G14C") != std::string::npos) {
    return true;
  }
  // Measured exception: G17S (Apple M5 Pro, t6050) stays on the 32-row
  // Xbf16 FullN pick -- the capability-admitted 128-row SG8 K64 tile
  // loses 5.2% prefill on Qwen3-4B-4bit pf512 (587.3 vs 558.1 tok/s,
  // 4-pair ABBA, identical greedy ids) and 5.8% on Qwen3.8-2B pf512
  // (receipts/2026-12-11-w80-g17s-qmm-prefill-rows.md).
  if (device_name.find("G17S") != std::string::npos) {
    return false;
  }
  // Capability default for unlisted parts: the 128-row SG8 build needs a
  // 256-lane workgroup and its K=64 staged tile in shared memory.
  // G17P (A18 Pro) reaches the 128-row pick through this ladder and it is
  // the measured best on the part: rows64 +0.1%, rows32 -11.3%,
  // rows64-sg4 -1.8%, staged-x -12%, N1 raster -7.6% pf2048, cheap-deq
  // -7%, occupancy step-down +1.5%/-1.4% (all digest-identical;
  // receipts/2026-12-12-g17p-prefill-profile.md).
  return qmm_coopmat_tile_family_capable(caps) &&
      caps.max_compute_work_group_invocations >= 256u &&
      caps.max_compute_work_group_size[0] >= 256u &&
      kQmmCoopmatTileSharedK64 <= caps.max_compute_shared_memory_size;
}

inline bool qmm_coopmat_rows64_requested(const CapabilityReport& caps) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  if (env != nullptr && env[0] != '\0') {
    const std::string v(env);
    if (v == "32" || v == "0" || v == "16") {
      return false;
    }
    if (v == "64" || v == "64sg4" || v == "128sg8" || v == "128") {
      return true;
    }
  }
  // Measured table: G16S defaults on (64-row G4+LdsPad); G13G defaults
  // on (64-row SG4+LdsPad+STEPK=32); G13C and G14C use 64-row SG4+K=64
  // as their step-down from 128-row SG8.
  const std::string& device_name = caps.device_name;
  if (device_name.find("G16S") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G14C") != std::string::npos) {
    return true;
  }
  // Measured exception: G17S stays on the 32-row pick (see the
  // rows128 clause above for the measurement).
  if (device_name.find("G17S") != std::string::npos) {
    return false;
  }
  // Capability default for unlisted parts: the 64-row variants are
  // 128-lane workgroups; the K=64 staged tile is the largest they ask
  // shared memory for.
  return qmm_coopmat_tile_family_capable(caps) &&
      caps.max_compute_work_group_invocations >= 128u &&
      caps.max_compute_work_group_size[0] >= 128u &&
      kQmmCoopmatTileSharedK64 <= caps.max_compute_shared_memory_size;
}

inline bool qmm_coopmat_sg4_requested(const CapabilityReport& caps) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_ROWS");
  if (env != nullptr && env[0] != '\0') {
    const std::string v(env);
    if (v == "64sg4" || v == "128sg8" || v == "128") {
      return true;
    }
    if (v == "64" || v == "32" || v == "0" || v == "16") {
      return false;
    }
  }
  const std::string& device_name = caps.device_name;
  if (device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G14C") != std::string::npos) {
    return true;
  }
  // Measured exception: G16S defaults to the M64 non-SG4 kernel, so the
  // SG4 flag stays off for it even though the capability probe admits
  // the family (the probe below would otherwise reroute its measured
  // pick to the SG4 build).
  if (device_name.find("G16S") != std::string::npos) {
    return false;
  }
  // Measured exception: G17S takes the non-SG4 32-row pick with the
  // 128/64-row exclusions above (same measured arm).
  if (device_name.find("G17S") != std::string::npos) {
    return false;
  }
  // Capability default: SG4 variants are 128-lane workgroups.
  return qmm_coopmat_tile_family_capable(caps) &&
      caps.max_compute_work_group_invocations >= 128u &&
      caps.max_compute_work_group_size[0] >= 128u;
}

inline uint32_t qmm_coopmat_stepk_requested(
    const CapabilityReport& caps, uint32_t rows, bool sg4) {
  if (rows == 128u) {
    return 64u;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_STEPK");
  if (env != nullptr && env[0] != '\0') {
    const std::string v(env);
    if (v == "64" && rows == 64u && sg4) {
      return 64u;
    }
    if (v == "32") {
      return 32u;
    }
    if (v == "16") {
      return 16u;
    }
  }
  const std::string& device_name = caps.device_name;
  if (rows == 64u && sg4 &&
      ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
       device_name.find("G14C") != std::string::npos)) {
    return 64u;
  }
  // Only 64-row SG4 on G13G defaults to STEP_K=32; standalone 32-row
  // STEP_K=32 regressed on G13G, so fallback 32-row grids keep 16.
  if (rows == 64u && sg4 &&
      device_name.find("G13G") != std::string::npos) {
    return 32u;
  }
  // M4 Pro (G16S): 64-row non-SG4 STEP_K=32 beats STEP_K=16 on M=128..256
  // across dense and MoE models (Gemma3-4B c256 +7.3%, Qwen3-8B c256 +5.5%,
  // c128 +3.6%, bit-exact SHA1, 0 new kernels).
  if (rows == 64u && !sg4 &&
      device_name.find("G16S") != std::string::npos) {
    return 32u;
  }
  // Capability ladder for unlisted parts on 64-row SG4: the largest
  // staged tile the shared-memory budget admits, matching the Max-class
  // measured pick (K=64) down to the base-part pick (K=32).
  if (rows == 64u && sg4 && qmm_coopmat_tile_family_capable(caps)) {
    if (kQmmCoopmatTileSharedK64 <= caps.max_compute_shared_memory_size) {
      return 64u;
    }
    if (kQmmCoopmatTileSharedK32 <= caps.max_compute_shared_memory_size) {
      return 32u;
    }
  }
  return 16u;
}

inline bool qmm_cheap_deq_env() {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_CHEAP_DEQ");
  return env != nullptr && env[0] == '1';
}

// Ragged-M eligibility for the shift-back K64 FullM twins: a prompt whose row
// count is at least one tile but not a multiple of it (mlx-lm prefills
// prompt[:-1], so ctx 512 -> M 511 and ctx 2048 -> M 2047) takes the tail-free
// 103-GPR build with the final row tile shifted back to matrix_m - rows,
// instead of the a_tail-staged build. Same per-output k chain: bit-exact.
// MLX_OMARCHY_QMM_SHIFT_FM=0 restores the staged tail build for A/B. Pure.
inline bool qmm_shift_m_eligible(uint32_t matrix_m, uint32_t rows) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_SHIFT_FM");
  if (env != nullptr && env[0] == '0') {
    return false;
  }
  return rows != 0u && matrix_m >= rows && (matrix_m % rows) != 0u;
}

// Landed G4+LdsPad default, or an env-gated dequant-ratio twin of it.
// The per-output k chain is unchanged; only staging granularity, the
// number of rows sharing one W tile, or the nibble->f32 conversion
// changes. full_m selects the compile-time tail-free build when
// matrix_m % rows == 0 (keeps GPRs at 103 / 1024 threads per core).
//
// shift_m selects the ragged-M twin of the K64 FullM builds (see
// qmm_shift_m_eligible); it is ignored where no such twin exists.
// Pure n-fastest (RASTER_GM=1) twin of the SG8 K64 builds for deep-K
// prefill GEMMs: the shipped GM=4 raster keeps four row bands of A live
// per workgroup wave (4 * TILE_M * matrix_k * 4 bytes); at matrix_k
// 9728 that is ~20 MB and the streamed A panel thrashes, costing the
// down-projection ~25% vs its siblings. GM=1 confines a wave to ~1.6
// bands. Bit-identical per-output ascending-k chain. On by default at
// matrix_k >= 8192 on G13C and G13G (13-inch M1: Qwen3-4B prefill +6.5% at
// 2048 tokens, receipts/2026-12-08-g13g-qmm-n1.json); shallower K and
// other parts keep GM=4.
// MLX_OMARCHY_QMM_N1=1/0 overrides. Pure.
inline bool qmm_k64_n1_requested(
    const std::string& device_name,
    uint32_t matrix_k) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_N1")) {
    return env[0] == '1';
  }
  return matrix_k >= 8192u &&
      (device_name.find("G13C") != std::string::npos ||
       device_name.find("G13G") != std::string::npos);
}

// BF16 values outside the FP16 range can become zero or infinity on this path.
inline bool qmm_cmat8_f16_enabled(const CapabilityReport& caps) {
  if (!caps.cooperative_matrix_f16_8 || !caps.shader_float16 ||
      !caps.storage_buffer_16bit_access || !caps.shader_int16 ||
      caps.subgroup_size != 32u ||
      caps.max_compute_work_group_invocations < 128u ||
      caps.max_compute_work_group_size[0] < 128u) {
    return false;
  }
  const char* flag = omarchy::env_str("MLX_OMARCHY_QMM_CMAT8_F16");
  return flag && std::strcmp(flag, "1") == 0;
}

// Physical-hardware backing predicate for capsim::require_backed before
// CastBF16F16 and qmm_coopmat_f16c8 dispatch: requires the physical device to
// support the F16 8x8x8 shape, 16-bit shader/storage features, subgroup size
// 32, shared-memory footprint, and the selected SG4 (128) or SG8 (256)
// workgroup limits so a simulated F16 profile fails closed on F32-only hosts.
inline bool qmm_cmat8_f16_hw_backed(
    const CapabilityReport& hw,
    uint32_t coopmat_rows,
    uint32_t shared_bytes) {
  const uint32_t needed_wg = coopmat_rows == 128u ? 256u : 128u;
  return hw.cooperative_matrix_f16_8 && hw.shader_float16 &&
      hw.storage_buffer_16bit_access && hw.shader_int16 &&
      hw.subgroup_size == 32u &&
      hw.max_compute_work_group_invocations >= needed_wg &&
      hw.max_compute_work_group_size[0] >= needed_wg &&
      hw.max_compute_shared_memory_size >= shared_bytes;
}

inline omarchy::ComputeKernel qmm_g4_pad_f16c8_kernel(
    uint32_t rows,
    bool full_m = false,
    bool shift_m = false,
    bool n1 = false) {
  using K = omarchy::ComputeKernel;
  if (rows == 128u) {
    if (n1 && (full_m || shift_m)) {
      return shift_m
          ? K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftMN1
          : K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullMN1;
    }
    if (shift_m) {
      return K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftM;
    }
    return full_m ? K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM
                  : K::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64;
  }
  if (shift_m) {
    return K::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64ShiftM;
  }
  return full_m ? K::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64FullM
                : K::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64;
}

inline omarchy::ComputeKernel qmm_g4_pad_ratio_kernel(
    uint32_t rows,
    bool sg4,
    uint32_t step_k,
    bool cheap,
    bool full_m = false,
    bool shift_m = false,
    bool n1 = false) {
  using K = omarchy::ComputeKernel;
  if (rows == 128u) {
    // N1 twins exist only in FullM/ShiftM builds; a ragged M with the
    // shift path disabled has no N1 tile and keeps the staged-tail
    // K64 build (a FullM pick there would read past the activation).
    if (n1 && (full_m || shift_m)) {
      return shift_m
          ? K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1
          : K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1;
    }
    if (shift_m) {
      return K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM;
    }
    return full_m ? K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM
                  : K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64;
  }
  if (rows == 64u && sg4) {
    if (step_k == 64u) {
      if (shift_m) {
        return K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM;
      }
      return full_m ? K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM
                    : K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64;
    }
    if (step_k == 32u) {
      return cheap ? K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32Cheap
                   : K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32;
    }
    return cheap ? K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadCheap
                 : K::QmmPrefillCoopmatSG4BF16X32FullNLdsPad;
  }
  if (rows == 64u) {
    if (step_k == 32u) {
      return cheap ? K::QmmPrefillCoopmatM64BF16X32FullNLdsPadK32Cheap
                   : K::QmmPrefillCoopmatM64BF16X32FullNLdsPadK32;
    }
    return cheap ? K::QmmPrefillCoopmatM64BF16X32FullNLdsPadCheap
                 : K::QmmPrefillCoopmatM64BF16X32FullNLdsPad;
  }
  if (step_k == 32u) {
    return cheap ? K::QmmPrefillCoopmatBF16X32FullNLdsPadK32Cheap
                 : K::QmmPrefillCoopmatBF16X32FullNLdsPadK32;
  }
  return cheap ? K::QmmPrefillCoopmatBF16X32FullNLdsPadCheap
               : K::QmmPrefillCoopmatBF16X32FullNLdsPad;
}

// Load-ahead twin of a K64 FullM/ShiftM tile, where one exists: reads the
// activation with plain indexing, one 8x8 block before use (the fused SwiGLU
// tile: at the point of use). Bit-identical.
// On by default only where it is measured: the GM=4 tiles on G14C, all but the
// 64-row tile on G13G (which runs STEP_K=32 at 64 rows), every tile on G13C
// (receipts/2026-12-23-g14c-qmm-load-ahead, 2026-12-24-g13-qmm-load-ahead).
// MLX_OMARCHY_QMM_LOAD_AHEAD=1/0 overrides. Pure.
inline omarchy::ComputeKernel qmm_load_ahead_kernel(
    const std::string& device_name,
    omarchy::ComputeKernel kernel) {
  using K = omarchy::ComputeKernel;
  K ahead;
  bool rows64 = false, n1 = false, swiglu = false;
  switch (kernel) {
    case K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM:
      ahead = K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMAhead;
      break;
    case K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM:
      ahead = K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMAhead;
      break;
    case K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM:
      ahead = K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullMAhead;
      rows64 = true;
      break;
    case K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM:
      ahead = K::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftMAhead;
      rows64 = true;
      break;
    case K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1:
      ahead = K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1Ahead;
      n1 = true;
      break;
    case K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1:
      ahead = K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1Ahead;
      n1 = true;
      break;
    case K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu:
      ahead = K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluAhead;
      swiglu = true;
      break;
    case K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM:
      ahead = K::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftMAhead;
      swiglu = true;
      break;
    default:
      return kernel;
  }
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_LOAD_AHEAD")) {
    return env[0] == '1' ? ahead : kernel;
  }
  if (device_name.find("G14C") != std::string::npos) {
    return n1 || swiglu ? kernel : ahead;
  }
  if (device_name.find("G13G") != std::string::npos) {
    return rows64 ? kernel : ahead;
  }
  return device_name.find("G13C") != std::string::npos ? ahead : kernel;
}

// Staged-x (Xbf16) twin of the 64/128-row picks above: the staged
// x_s tile zero-fills rows past matrix_m, so the FULL_M/SHIFT_M tail
// variants and the CHEAP/N1 twins collapse into one canonical staged
// build per (sg4, step_k) pick. rows128 maps to the SG8 STEP_K=32
// build - a 128x64 f32 x_s alone would fill the 32 KiB shared budget,
// so no K64 staged twin exists (the host keeps the X_F32 K64 route
// there by default; the pick only fires under an explicit
// MLX_OMARCHY_QMM_XBF16 until the shape measures out). Bit-identical
// per-output ascending-k chain to the X_F32 twins by construction.
inline omarchy::ComputeKernel qmm_g4_pad_staged_kernel(
    uint32_t rows,
    bool sg4,
    uint32_t step_k) {
  using K = omarchy::ComputeKernel;
  if (rows == 128u) {
    return K::QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32;
  }
  if (sg4) {
    return step_k == 64u
        ? K::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK64
        : step_k == 32u
        ? K::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK32
        : K::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPad;
  }
  return step_k == 32u
      ? K::QmmPrefillCoopmatM64BF16Xbf16FullNLdsPadK32
      : K::QmmPrefillCoopmatM64BF16Xbf16FullNLdsPad;
}

// Prefer-64 threshold on the Max parts (BEY-06): below this matrix_m the
// 64-row SG4 K=64 tile beats the 128-row SG8 grid even when the 128-row
// launch still clears the fill floor — halved per-step work pays while
// the grid has parallelism to spare. Measured 3-pair ABBA on jw16 (G13C)
// and m2 (G14C), 4B/9B x ctx 512/2048/4096: +3.1..+9.7% wall prefill at
// ctx 512 on every host x model, losses of -0.4..-8.0% at 2048/4096, ids
// bit-exact; the crossover sits between M 511 and 2047, so the gate is
// M < 1024. The gate lives on the measured parts only (G13G's 128-row
// receipt measured the opposite direction at prefill512, G16S defaults
// to 64 outright). MLX_OMARCHY_QMM_COOPMAT_P64_M overrides the
// threshold on those parts only; 0 restores the shipped pick exactly.
inline uint32_t qmm_coopmat_pref64_m(const std::string& device_name) {
  if (device_name.find("G13C") != std::string::npos ||
      device_name.find("G13D") != std::string::npos ||
      device_name.find("G14C") != std::string::npos) {
    if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_P64_M")) {
      return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
    }
    return 1024u;
  }
  return 0u;
}

// Smallest M the 128-row SG8 tile takes; 256 is the shipped value. On the
// 13-inch M1 (G13G) it takes 128 <= M < 256 too, except where M is a whole
// number of 64-row tiles (the exact 64-row FullM grid wins there): the Q4
// GEMM at M 129-255 runs 10-34% faster and M 192 16% slower with the 128-row
// tile, outputs bit-identical (receipts/2026-12-08-g13g-rows128-short-m.md).
// MLX_OMARCHY_QMM_ROWS128_MIN_M (at least 128: a smaller M has no whole row
// tile) overrides on every part.
inline uint32_t qmm_rows128_min_m(
    const std::string& device_name,
    uint32_t matrix_m) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_ROWS128_MIN_M")) {
    return std::max(128u, static_cast<uint32_t>(std::strtoul(env, nullptr, 10)));
  }
  if (device_name.find("G13G") != std::string::npos && matrix_m % 64u != 0u) {
    return 128u;
  }
  return 256u;
}

inline uint32_t coopmat_tile_rows(
    uint32_t matrix_m,
    uint32_t n_groups,
    const CapabilityReport& caps,
    bool allow_rows64 = false,
    bool allow_rows128 = true,
    bool cmat8_f16_active = false) {
  if (matrix_m <= 16u) {
    return 16u;
  }
  const std::string& device_name = caps.device_name;
  uint32_t cores = apple_gpu_cores(device_name);
  uint32_t per_core = coopmat_workgroups_per_core();
  // Under CMAT8_F16 on measured M1 Max (G13C), 128-row SG8 uses 7 KiB LDS
  // (4 WGs/core) and beats 64-row SG4 starting at M=256 unless the user set
  // MLX_OMARCHY_QMM_COOPMAT_P64_M explicitly.
  const uint32_t pref64_m =
      (cmat8_f16_active &&
       omarchy::env_str("MLX_OMARCHY_QMM_COOPMAT_P64_M") == nullptr &&
       device_name.find("G13C") != std::string::npos)
          ? 0u
          : qmm_coopmat_pref64_m(device_name);
  // 128-row SG8 K=64 (256 threads/WG): take it when M reaches
  // qmm_rows128_min_m and the 128-row grid provides at least 4 workgroups
  // per core (1024 threads/core). The prefer-64 gate skips it entirely
  // below the measured crossover.
  if (allow_rows64 && allow_rows128 &&
      qmm_coopmat_rows128_requested(caps) &&
      matrix_m >= qmm_rows128_min_m(device_name, matrix_m) &&
      matrix_m >= pref64_m) {
    uint32_t m_groups_128 = (matrix_m + 127u) / 128u;
    uint32_t sg8_per_core = per_core == 0u ? 0u : std::min(per_core, 4u);
    if (cores == 0u || sg8_per_core == 0u ||
        static_cast<uint64_t>(m_groups_128) * n_groups >=
            static_cast<uint64_t>(cores) * sg8_per_core) {
      return 128u;
    }
  }
  // 64-row tile: take it only when M is large enough that the 64-row grid
  // still fills the part (m_groups_64 * n_groups against the part's core
  // count; G16S carries 20). On G13C/G14C (SG4 128-lane), 4 WG/core (512
  // threads/core) suffices.
  if (allow_rows64 && qmm_coopmat_rows64_requested(caps) &&
      matrix_m >= 128u) {
    const uint32_t rows64_threads =
        qmm_coopmat_sg4_requested(caps) ? 128u : 64u;
    uint32_t m_groups_64 = (matrix_m + 63u) / 64u;
    const bool max_class_sg4 =
        (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
        device_name.find("G14C") != std::string::npos;
    uint32_t r64_per_core = (per_core != 0u && max_class_sg4)
        ? std::min(per_core, 4u)
        : per_core;
    if (caps.max_compute_work_group_invocations >= rows64_threads &&
        caps.max_compute_work_group_size[0] >= rows64_threads &&
        (cores == 0u || r64_per_core == 0u ||
         static_cast<uint64_t>(m_groups_64) * n_groups >=
             static_cast<uint64_t>(cores) * r64_per_core)) {
      return 64u;
    }
  }
  if (cores == 0u || per_core == 0u) {
    return 32u;
  }
  uint64_t target = static_cast<uint64_t>(cores) * per_core;
  uint32_t m_groups_32 = (matrix_m + 31u) / 32u;
  return static_cast<uint64_t>(m_groups_32) * n_groups < target ? 16u : 32u;
}

// The 64-row tile needs both the format that measured it (4-bit
// group-64 transposed) and a FullN shape; anything else reaching the
// route table with 64 rows would fall through to the 32-row X32FullN
// build with half the m-groups.
inline bool qmm_prefill_allow_rows64(bool q4_g64_transpose, bool full_n) {
  return q4_g64_transpose && full_n;
}

// CMAT16 (16x16x16 fp16-operand) staging variants, DEC-20. The
// NVIDIA-class route (devices whose coopmat list carries the 16x16x16
// fp16-operand shape and not the fp32 8x8x8 one) defaults to the
// measured winner, PR #1313 on an RTX 5060 Ti: the 128-row SG8
// (256-lane) tile with STEP_K=32 dequant staging, 2.04 ms vs 2.72 ms
// for the shipped 32-row K16 kernel (about 1.25-1.33x, ~244k vs
// ~190k tok/s on the q4/g64 BABA), output memcmp-exact to the shipped
// kernel and greedy argmax0 unchanged in 20 interleaved legs. Every
// build keeps the same per-output ascending-k f32 chain and the same
// fp16 staged values, so the pick never moves output bits. The
// dispatcher falls back to the shipped 32-row K16 kernel wherever the
// device cannot back the wide tile (workgroup lanes, shared-memory
// floor).
inline constexpr uint32_t qmm_cmat16_rows_default() {
  return 128u;
}

inline constexpr uint32_t qmm_cmat16_stepk_default() {
  return 32u;
}

// Per-device STEP_K override for the fp16-x CMAT16 arm:
// MLX_OMARCHY_QMM_CMAT16_STEPK=16|32|64 forces the staged-K step the
// K64-vs-K32 experiment needs; anything else keeps the default.
inline uint32_t qmm_cmat16_stepk_requested() {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_CMAT16_STEPK");
  if (env != nullptr && env[0] != '\0') {
    const std::string v(env);
    if (v == "64") {
      return 64u;
    }
    if (v == "32") {
      return 32u;
    }
    if (v == "16") {
      return 16u;
    }
  }
  return qmm_cmat16_stepk_default();
}

// Column-tile default for the fp16-x CMAT16 arm. RDNA4 RADV
// (GFX1200/1201 — Navi 44/48) measured the 64-wide strip at 1.187x
// pp2048 on RX 9070 (receipt 2026-12-06-w92-cmat16-tilen64-abba), so
// it defaults on there; RDNA3 and the NVIDIA-class parts keep the
// tuned 32 until they are measured.
inline uint32_t qmm_cmat16_tilen_default(const std::string& device_name) {
  return device_name.find("GFX120") != std::string::npos ? 64u : 32u;
}

// Matrix-m admission floor for the fp16-x CMAT16 arm. The 1024 floor
// was measured on RX 7600 (RDNA3): a wash against FMA near m ~530 and
// 2.17x at ~2060 (receipts/2026-12-06-radv-coopmat-gate-map). RDNA4
// RADV (GFX1200/1201) measured the arm ahead of QmmPrefillFmaBF16 at
// every probed m from 127 up (2.2-2.9x kernel time, RX 9070 receipt
// 2026-12-10-w9d-cmat16-min-m-radv-gfx1201.md); below ~64 the vec and
// rows8 routes own the call anyway, so its floor drops to 64.
// NVIDIA RTX 5060 Ti (driver 620.73.04, f16 16x16x16 subgroup shape):
// the M128K32 arm beats QmmPrefillFmaBF16 at every probed m from 80 to
// 4096 (1.2-1.9x e2e prefill tok/s, ids identical per leg) and loses at
// m=64 (0.95x), so its floor is the measured 80, not the RDNA4 64;
// below 80 the plain FMA rows keep the call (rows8 caps at 32 on this
// part, rows4 default off). Receipt
// 2026-12-11-rtx-5060ti-cmat16-min-m.md.
inline uint32_t qmm_cmat16_min_m_default(const std::string& device_name) {
  if (device_name.find("GFX120") != std::string::npos) {
    return 64u;
  }
  if (device_name.find("RTX 5060 Ti") != std::string::npos) {
    return 80u;
  }
  return 1024u;
}

// Per-device m floor override for the fp16-x CMAT16 arm:
// MLX_OMARCHY_QMM_CMAT16_MIN_M forces the crossover the sweep needs;
// anything else keeps the device's measured floor.
inline uint32_t qmm_cmat16_min_m_requested(const std::string& device_name) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_CMAT16_MIN_M");
  if (env != nullptr && env[0] != '\0') {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  return qmm_cmat16_min_m_default(device_name);
}

// Per-device TILE_N override for the fp16-x CMAT16 arm:
// MLX_OMARCHY_QMM_CMAT16_TILEN=32|64 forces the column tile the
// N64-vs-N32 experiment needs; anything else keeps the device's
// default. The wider column strip amortizes each staged x pass and
// halves the n-group dispatch count; the k chain is unchanged, so
// output is bit-identical.
inline uint32_t qmm_cmat16_tilen_requested(const std::string& device_name) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_CMAT16_TILEN");
  if (env != nullptr && env[0] != '\0') {
    const std::string v(env);
    if (v == "64") {
      return 64u;
    }
    if (v == "32") {
      return 32u;
    }
  }
  return qmm_cmat16_tilen_default(device_name);
}

// Workgroup lanes the CMAT16 row tile needs (SG4 = 128, SG8 = 256).
inline uint32_t qmm_cmat16_lanes(uint32_t rows) {
  return rows == 128u ? 256u : rows == 64u ? 128u : 64u;
}

// Shared-memory bytes a CMAT16 build stages: x_s rows*step_k fp16, w_s
// step_k*tile_n fp16, and the tile_n/16 x 16 x 16 fp32 drain tile. The
// shipped 32-row K16 build is 4096 bytes (kQmmCoopmat16SharedBytes);
// the 128-row K32 N32 default is 12288, N64 16384.
inline uint32_t qmm_cmat16_shared_bytes(
    uint32_t rows,
    uint32_t step_k,
    uint32_t tile_n = 32u) {
  return (rows * step_k + step_k * tile_n) * 2u +
      (tile_n / 16u) * 16u * 16u * 4u;
}

// The CMAT16 build a (rows, step_k, tile_n) request maps to; the shader
// guards 64 rows to SG4 and 128 to SG8, so the lane count is implied.
// TILE_N=64 is compiled only for the M128K32 SG8 arm; any other
// combination falls back to the N32 twin of that (rows, step_k).
inline omarchy::ComputeKernel qmm_cmat16_kernel(
    uint32_t rows,
    uint32_t step_k,
    uint32_t tile_n = 32u) {
  using K = omarchy::ComputeKernel;
  if (rows == 128u) {
    if (tile_n == 64u && step_k == 32u) {
      return K::QmmPrefillCoopmat16BF16M128K32N64;
    }
    return step_k == 64u ? K::QmmPrefillCoopmat16BF16M128K64
        : step_k == 32u  ? K::QmmPrefillCoopmat16BF16M128K32
                         : K::QmmPrefillCoopmat16BF16M128;
  }
  if (rows == 64u) {
    return step_k == 64u ? K::QmmPrefillCoopmat16BF16M64K64
        : step_k == 32u  ? K::QmmPrefillCoopmat16BF16M64K32
                         : K::QmmPrefillCoopmat16BF16M64;
  }
  return step_k == 64u ? K::QmmPrefillCoopmat16BF16K64
      : step_k == 32u  ? K::QmmPrefillCoopmat16BF16K32
                       : K::QmmPrefillCoopmat16BF16;
}

constexpr uint32_t kSg8SwigluTileRows = 128;
constexpr uint32_t kSg8SwigluTileCols = 32;
constexpr uint32_t kSg8SwigluSharedBytes = 2 * 64 * 36 * sizeof(float);
constexpr char kSg8SwigluFlag[] = "MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU";
constexpr char kSg8SwigluM2Max[] = "Apple M2 Max (G14C B1)";
constexpr char kSg8SwigluM1[] = "Apple M1 (G13G B1)";

// The tile needs whole 32-column tiles (FULL_N) and whole 64-deep K steps (STEP_K 64, Q4 group 64).
// Defaults are the measured ones: the M2 Max at every eligible ragged row count from 1023 through
// 4096 except 4095 of the Qwen3-4B FFN (K 2560, N 9728), the M1 at every eligible row count and
// shape. "=1" admits any eligible rows and shape on both devices, "=0" (or any other value) turns
// the fold off.
inline bool sg8_swiglu_enabled(const std::string& device_name, int rows, int n, int k) {
  const bool m2_max = device_name == kSg8SwigluM2Max;
  if ((!m2_max && device_name != kSg8SwigluM1) || rows < static_cast<int>(kSg8SwigluTileRows) ||
      n <= 0 || k <= 0 || n % static_cast<int>(kSg8SwigluTileCols) != 0 || k % 64 != 0) {
    return false;
  }
  const char* flag = omarchy::env_str(kSg8SwigluFlag);
  if (flag != nullptr) {
    return std::strcmp(flag, "1") == 0;
  }
  // G14C ragged default widened on matched TTFT evidence (5 ABBA pairs x 3
  // samples, 16 identical greedy IDs, wheel diag.3dc5056): 1023 rows +5.94%
  // and +5.41% on an independent repeat, 2047 rows +2.96%, all wins positive.
  // The lower bound is 1023, not 1024: generate_step forwards prompt_len - 1
  // tokens, so a 1K prompt's FFN M is 1023. Ragged 4095 stays opt-in: median
  // +3.30% but one pair regressed 4.46%, so the band has no stable win yet.
  // Exact 4096 stays default-on from #1948.
  return !m2_max ||
         ((rows >= 1023 && rows <= 4096 && rows != 4095) && n == 9728 &&
          k == 2560);
}

// Large-tile pick for the Intel bf16 q4 qmm prefill route (shaders/qmm_intel_bf16_big.comp). All three builds
// (QmmPrefillIntelBF16M32, T128, T256) are bit-identical per output element, so the pick is pure speed. Measured on
// the Arc Pro B60 (BMG G21), us for the 32x32 / 128x128 / 256x128 build: 512 x 12288 x 4096 4901 / 1666 / 1547,
// 1024 x 12288 x 4096 9748 / 3206 / 3027, 256 x 12288 x 4096 2480 / 904 / 835, 192 x 12288 x 4096 1884 / 925 / 831,
// 512 x 4096 x 12288 5423 / 1969 / 1991, 128 x 12288 x 4096 1290 / 539 / 840, 96 x 12288 x 4096 994 / 542 / 853,
// 64 x 12288 x 4096 718 / 553 / 857, 64 x 4096 x 4096 258 / 261 / 345. So: 192 rows and up take the 256-row tile
// (the 128-row tile is within 1% when the grid is thin), 64 to 191 rows the 128-row tile, below that the 32x32 build
// (a 64-row call wastes half of a 128-row tile once N is small). Calls under 256 columns stay on the 32x32 build
// too: 512 x 32 x 4096 takes 180 / 174 / 206 us and 512 x 128 x 4096 185 / 185 / 222 us (latency-bound), while
// 512 x 1024 x 4096 takes 397 / 255 / 231 us. The shared-memory and lane counts are each
// shader's static footprint (the drain reuses the activation tile).
enum class IntelQmmTile { M32, T128, T256, S16 };

constexpr uint32_t kIntelQmmT128Shared = 16384u + 128u * 32u * 4u; // weight tile + activation tile
constexpr uint32_t kIntelQmmT256Shared = 16384u + 256u * 32u * 4u; // the B60 advertises exactly 49152

inline IntelQmmTile intel_qmm_tile(
    uint32_t m,
    uint32_t n,
    uint32_t max_invocations,
    uint32_t max_shared_bytes) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_INTEL_BIG");
  if (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") == 0) {
    return IntelQmmTile::M32;
  }
  if (n < 256u) {
    return IntelQmmTile::M32;
  }
  if (m >= 192u && max_invocations >= 1024u && max_shared_bytes >= kIntelQmmT256Shared) {
    return IntelQmmTile::T256;
  }
  if (m >= 64u && max_invocations >= 512u && max_shared_bytes >= kIntelQmmT128Shared) {
    return IntelQmmTile::T128;
  }
  return IntelQmmTile::M32;
}

// Tile pick for the Xe16 dense bf16 matmul (shaders/matmul_coopmat_xe16_big.comp). The 128x128 and 256x128 builds
// keep the 32x32 build's ordered 8x16x16 matmad chain over K per output element, so the output bits are identical
// (verified over every element by tests/omarchy/matmul_tile_bench, including M, N and K tails, both rhs
// orientations, alpha and the persistent-loop path). Arc Pro B60 (BMG G21), us for the 32x32 / 128x128 / 256x128
// build, batch 16: 1024 x 2048 x 256 (rhs column-major) 4254 / 1221 / 975, 1024 x 256 x 2048 (rhs row-major)
// 4702 / 1111 / 839. The staged operands use 16-byte loads, so the lhs must be row-major, K a multiple of 16, N a
// multiple of 8, and every element offset, row gap and batch stride a multiple of 8 (the caller passes that as
// `aligned`). The row thresholds and device limits mirror intel_qmm_tile().
enum class Xe16DenseTile { M32, T128, T256 };

inline Xe16DenseTile xe16_dense_tile(
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t flags,
    bool aligned,
    uint32_t max_invocations,
    uint32_t max_shared_bytes) {
  const char* env = omarchy::env_str("MLX_OMARCHY_NO_MATMUL_XE16_BIG");
  if (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
    return Xe16DenseTile::M32;
  }
  if (!aligned || (flags & 4u) != 0u || k == 0u || k % 16u != 0u || n % 8u != 0u || n < 64u) {
    return Xe16DenseTile::M32;
  }
  if (m >= 192u && max_invocations >= 1024u && max_shared_bytes >= 49152u) {
    return Xe16DenseTile::T256;
  }
  if (m >= 64u && max_invocations >= 512u && max_shared_bytes >= 32768u) {
    return Xe16DenseTile::T128;
  }
  return Xe16DenseTile::M32;
}

// Ragged-row pick for the same Intel bf16 q4 route: calls whose matrix_m is not a multiple of 16 (the 1..15-row
// tail chunk of a prompt) used to take QmmPrefillCoopmat16XeBF16, a 16x32 tile with scalar-load staging. The large-tile
// shader stages activations with 16-byte loads, clamps rows past matrix_m and masks their stores, so it serves any
// row count; every build is bit-identical to that kernel per output element (qmm_tile_bench over M = 7, 15, 31, 47,
// 100, 1023). The extra S16 build is the same shader at SG_M=1, SG_N=4, BPS=2, NB=1: a 16x64 tile, 128 lanes.
// Arc Pro B60 (BMG G21), us for the Xe kernel / S16 (K = 4096 unless noted): 15 x 4096 261 / 120, 15 x 12288 411 / 288,
// 15 x 8192 342 / 177, 15 x 32 241 / 101, 15 x 4096 (K 12288) 844 / 360, 47 x 4096 389 / 279, 100 x 4096 970 / 530
// (128x128 265), 1023 x 4096 6766 / 4258 (256x128 1094). So the tile height follows intel_qmm_tile() (T256 from 192
// rows, T128 from 64 rows, both for N >= 256) and everything smaller takes S16. Returns M32 when the route is
// disabled (MLX_OMARCHY_QMM_INTEL_RAGGED=0) or the device cannot run S16; the caller then keeps the Xe route.
constexpr uint32_t kIntelQmmS16Shared = 64u * 64u * 2u + 16u * 32u * 4u;
constexpr uint32_t kIntelQmmS16Lanes = 128u;

inline IntelQmmTile intel_qmm_ragged_tile(
    uint32_t m,
    uint32_t n,
    uint32_t max_invocations,
    uint32_t max_shared_bytes) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_INTEL_RAGGED");
  if (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") == 0) {
    return IntelQmmTile::M32;
  }
  const IntelQmmTile big = intel_qmm_tile(m, n, max_invocations, max_shared_bytes);
  if (big != IntelQmmTile::M32) {
    return big;
  }
  if (max_invocations >= kIntelQmmS16Lanes && max_shared_bytes >= kIntelQmmS16Shared) {
    return IntelQmmTile::S16;
  }
  return IntelQmmTile::M32;
}

// Sorted-expert MoE prefill admission for Apple M1 Max (G13C).
// Kept alongside the other prefill selectors in qmm_prefill_select.h so
// device.h's existing G14C helpers and pinned parity receipts stay unchanged.
// Unmeasured parts (including G13D, G13G, and non-BF16 G14C) stay opt-in via env.
inline bool gather_qmm_is_g13c(const std::string& device_name) {
  return device_name.find("G13C") != std::string::npos;
}

inline bool gather_qmm_q4_rows_part_enabled(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_Q4_ROWS")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_q4_rows_enabled(device_name);
}

inline size_t gather_qmm_tile_coopmat8_part_min_rpe(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_MIN_RPE")) {
    if (env[0] != '\0') {
      return static_cast<size_t>(std::strtoul(env, nullptr, 10));
    }
  }
  if (gather_qmm_is_g13c(device_name)) {
    return 24u;
  }
  return gather_qmm_tile_coopmat8_min_rows_per_expert(device_name);
}

inline bool gather_qmm_tile_coopmat8_part_default(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_tile_coopmat8_default_part(device_name);
}

inline bool gather_qmm_tile_coopmat8_f16_part_default(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_tile_coopmat8_f16_default_part(device_name);
}

inline bool gather_qmm_tile_coopmat8_part_expert(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return gather_qmm_is_g13c(device_name) ||
      gather_qmm_tile_coopmat8_expert_part(device_name);
}

inline bool gather_qmm_tile_coopmat8_bf16_as_f16_bridge_enabled(
    const CapabilityReport& caps) {
  if (!caps.storage_buffer_16bit_access || !caps.shader_float16 ||
      !caps.shader_int16 || !caps.cooperative_matrix_f16_8) {
    return false;
  }
  if (const char* env =
          omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_F16_BF16")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  // Measured default on Apple M1 Max (G13C): fp16 8x8x8 coopmat runs at full
  // hardware rate whereas bf16 8x8x8 is slower/emulated (or absent). Unmeasured
  // parts (G13D, G13G, and non-BF16 G14C) stay opt-in via env.
  return gather_qmm_is_g13c(caps.device_name);
}

inline bool gather_qmm_tile_coopmat8_f16_admitted(
    const CapabilityReport& caps) {
  return gather_qmm_tile_coopmat8_f16_part_default(caps.device_name) &&
      caps.storage_buffer_16bit_access && caps.shader_float16 &&
      caps.cooperative_matrix_f16_8;
}

inline bool gather_qmm_tile_coopmat8_native_bf16_admitted(
    const CapabilityReport& caps) {
  return gather_qmm_tile_coopmat8_part_default(caps.device_name) &&
      caps.storage_buffer_16bit_access && caps.cooperative_matrix_bf16_8;
}

inline bool gather_qmm_tile_coopmat8_bf16_as_f16_admitted(
    const CapabilityReport& caps) {
  return gather_qmm_tile_coopmat8_part_default(caps.device_name) &&
      gather_qmm_tile_coopmat8_bf16_as_f16_bridge_enabled(caps);
}

// Shared dtype + capability + part admission predicate used by both
// EagerFusionScope (fused_chain.cpp, to skip folding into decode SwiGLU)
// and dispatch_gather_qmm (primitives.cpp).
inline bool gather_qmm_tile_coopmat8_admitted(
    const CapabilityReport& caps,
    bool is_float16,
    bool is_bfloat16,
    bool native_bf16_compiled) {
  if (is_float16) {
    return gather_qmm_tile_coopmat8_f16_admitted(caps);
  }
  if (is_bfloat16) {
    return (native_bf16_compiled &&
            gather_qmm_tile_coopmat8_native_bf16_admitted(caps)) ||
        gather_qmm_tile_coopmat8_bf16_as_f16_admitted(caps);
  }
  return false;
}

// Complete sorted-expert prefill fold-yield decision shared with
// EagerFusionScope::EagerFusionScope in fused_chain.cpp.
inline bool gather_qmm_tile_coopmat8_fold_yields(
    const CapabilityReport& caps,
    bool is_float16,
    bool is_bfloat16,
    bool native_bf16_compiled,
    size_t index_count,
    size_t tile_experts,
    int64_t n_dim,
    bool direct_ok,
    bool tile_disabled) {
  if (!direct_ok || (n_dim % 64) != 0 ||
      !gather_qmm_tile_coopmat8_admitted(
          caps, is_float16, is_bfloat16, native_bf16_compiled)) {
    return false;
  }
  const char* cm8_env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8");
  const bool cm8_forced =
      cm8_env != nullptr && cm8_env[0] != '\0' && cm8_env[0] != '0';
  const bool cm8_rows = cm8_forced
      ? (index_count >= 16)
      : (index_count >= 64 &&
         index_count >=
             gather_qmm_tile_coopmat8_part_min_rpe(caps.device_name) *
                 tile_experts);
  constexpr uint32_t kTileCm8SharedBytes =
      (32u * 5u + 128u * 5u) * 16u + 4u * 64u * 4u + 32u * 8u;
  return cm8_rows && (cm8_forced || !tile_disabled) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= 128u) &&
      caps.max_compute_shared_memory_size >= kTileCm8SharedBytes;
}

} // namespace mlx::core::omarchy
