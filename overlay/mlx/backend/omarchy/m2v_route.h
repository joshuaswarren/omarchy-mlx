// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

// Routing policy and module resolution for running selected
// fast::CustomKernel kernels through metal2vk (clspv-produced SPIR-V)
// instead of the MSL-to-GLSL translator. See docs/custom-kernel-metal2vk.md
// for the environment variables, the route order, and the rollback table.
//
// Everything here is free of Vulkan and MLX array dependencies so the
// policy, reflection parsing, cache layout, and the m2v-compile subprocess
// contract are unit-testable on a box with no GPU.

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "coopmat_select.h"

namespace mlx::core::omarchy::m2v {

// The route a kernel takes for its next dispatch.
enum class Route {
  Translator,
  M2v,
  Refuse,
};

// One entry of the gate table: how much the metal2vk parity run trusts a
// kernel. `verified` routes through metal2vk in the auto mode, `unverified`
// only in the m2v mode, `failed` never does.
struct GateEntry {
  std::string state;  // "verified" | "unverified" | "failed"
  std::string evidence;
};

using GateTable = std::map<std::string, GateEntry>;

// The embedded gate table shipped with the binary (between the
// M2V_GATE_TABLE markers in m2v_route.cpp). Throws std::runtime_error on a
// malformed override file named by MLX_OMARCHY_M2V_POLICY_FILE.
const GateTable& gate_table();

// Parses one gate-table JSON document from disk; the override-file path of
// gate_table(). Throws when the file is unreadable or malformed.
GateTable parse_gate_table_file(const std::string& path);

// "custom_kernel_omlx_a__bfloat16_t_8_16" -> "omlx_a".
// A plain (non-template) kernel keeps its whole name after the prefix:
// "custom_kernel_omlx_probe_float_float" -> "omlx_probe_float_float".
std::string kernel_base_name(const std::string& full_name);

// The entry name m2v-compile must be asked for: the [[host_name("...")]]
// instantiation when the MSL has one, else the single [[kernel]] function
// name. Empty when neither is present.
std::string kernel_entry_name(const std::string& msl_source);

// Full route decision for one dispatch, in order: the per-kernel
// MLX_OMARCHY_M2V_KERNEL_<BASE> override, the whole-feature
// MLX_OMARCHY_METAL_KERNEL_BACKEND mode, the gate table, the default
// (translator). Both environment variables are read on every call so a
// caller can flip them between dispatches in one process. An unknown value
// of either variable throws std::runtime_error naming it.
Route decide_route(const std::string& base_name, const GateTable& table);

// Counters behind the process route summary.
struct RouteCounters {
  uint64_t m2v_dispatches{0};
  uint64_t translator_dispatches{0};
  uint64_t fallbacks{0};
  uint64_t refusals{0};
  std::map<std::string, RouteCounters> per_kernel;
};

void record_route(const std::string& base_name, Route route);
void record_fallback(const std::string& full_name, const std::string& reason);
RouteCounters route_counters();
// One line per kernel that did not take a silent route, plus totals.
std::string route_summary();
// Log once per (kernel, reason): the fallback is visible exactly once even
// when the dispatch runs per token.
void log_fallback_once(const std::string& full_name, const std::string& reason);

// A resolved metal2vk module: SPIR-V words plus the parsed reflection.
struct M2vArgument {
  int ordinal{-1};
  std::string kind;
  int set{-1};
  int binding{-1};
  int offset{-1};
  int size{-1};
  int spec_id{-1};
  std::string metal_name;
};

struct M2vPushRegion {
  std::string name;
  int offset{0};
  int size{0};
};

struct M2vReflection {
  std::string name;  // the entry point name inside the module
  bool uses_cooperative_matrix{false};
  // The OpCapability names the module declares; every capability that
  // requires a device feature must map onto M2vDeviceFeatures.
  std::vector<std::string> capabilities;
  // Fixed workgroup size when the module declares one.
  std::optional<std::array<int, 3>> workgroup_size;
  // The three spec constant ids for x, y, z when the size is
  // spec-constant driven (what MSL-derived modules use).
  std::optional<std::array<int, 3>> workgroup_size_spec_constant_ids;
  std::vector<M2vArgument> args;
  std::vector<M2vPushRegion> push_constant_regions;
};

// Facts extracted directly from a module's SPIR-V instructions for checks
// that the JSON reflection does not carry (#2763): storage-buffer element
// widths (VUID-RuntimeSpirv-storageBuffer8BitAccess-06328), Device-scope
// barriers/atomics under VulkanMemoryModel
// (VUID-RuntimeSpirv-vulkanMemoryModel-06265), extended subgroup operand
// widths (VUID-RuntimeSpirv-None-06275), and exact cooperative-matrix
// MulAdd operand shapes (VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060).
struct M2vSpirvFacts {
  bool valid{false};
  bool uses_storage_buffer_8bit{false};
  bool uses_storage_buffer_16bit{false};
  bool uses_device_memory_scope{false};
  bool uses_subgroup_extended_types{false};
  bool has_unresolvable_coopmat{false};
  std::vector<CoopmatShape> cooperative_matrix_shapes;
};

// Inspects a SPIR-V module in memory. Never throws: truncated or malformed
// input returns valid == false so validate_dispatch refuses it fail-closed.
M2vSpirvFacts inspect_spirv(const std::vector<uint32_t>& spv);

struct M2vModule {
  std::string key;  // the content key in the AOT cache
  std::vector<uint32_t> spv;
  M2vReflection reflection;
  M2vSpirvFacts spirv_facts;
};

// The cache key of the ahead-of-time index: sha256 over the exact MSL text
// and the entry name, so a kernel's module is found by what mlx assembles.
std::string aot_cache_key(const std::string& msl, const std::string& name);

// The AOT directory: MLX_OMARCHY_M2V_AOT_DIR, else "m2v_aot" next to the
// loaded mlx library. Empty when neither resolves.
std::string aot_dir();

// Reflection contract of the m2v-compile <name>.json output. Throws
// std::runtime_error naming the field on a malformed document.
M2vReflection parse_reflection(const std::string& json);

// The device features a module's declared SPIR-V capabilities can
// require (SPIR-V for Vulkan maps each capability onto a feature or
// extension): the logical device enables exactly these fields, so a
// module that needs one the device lacks must be refused (#2763).
struct M2vDeviceFeatures {
  bool shader_int8{false};
  bool shader_int16{false};
  bool shader_int64{false};
  bool shader_float16{false};
  bool shader_float64{false};
  bool storage_buffer_8bit_access{false};
  bool storage_buffer_16bit_access{false};
  bool variable_pointers{false};
  bool variable_pointers_storage_buffer{false};
  bool vulkan_memory_model{false};
  bool vulkan_memory_model_device_scope{false};
  bool cooperative_matrix{false};
  // Subgroup properties and extended types (#2763): each GroupNonUniform*
  // capability maps onto its VkSubgroupFeatureFlagBits bit and requires
  // VK_SHADER_STAGE_COMPUTE_BIT in supportedStages
  // (VUID-RuntimeSpirv-None-06343); 8/16/64-bit integer or 16-bit float
  // subgroup operands require shaderSubgroupExtendedTypes
  // (VUID-RuntimeSpirv-None-06275).
  bool subgroup_compute_stage{false};
  bool subgroup_basic{false};
  bool subgroup_vote{false};
  bool subgroup_arithmetic{false};
  bool subgroup_ballot{false};
  bool subgroup_shuffle{false};
  bool subgroup_shuffle_relative{false};
  bool subgroup_clustered{false};
  bool subgroup_quad{false};
  bool shader_subgroup_extended_types{false};
  // Sparse textures (#2763). VkPhysicalDeviceFeatures::sparseBinding (page
  // binding) has no SPIR-V capability; CapabilityReport::sparse_binding
  // reports that enable pair. The shader-visible capabilities are
  // SparseResidency and MinLod, and the logical device enables none of
  // their features (sparse residency is audited off in device.cpp), so
  // these stay false and a module declaring either capability is refused
  // rather than handed to the driver.
  bool sparse_residency{false};
  bool shader_resource_residency{false};
  bool shader_resource_min_lod{false};
  // Metal atomic parity (#2763): atomic<float> lowers to
  // AtomicFloat32AddEXT and atomic_ulong to Int64Atomics. The reflection
  // records the declared capability but not each atomic's storage class,
  // so validate_dispatch requires the storage-buffer and workgroup bits
  // together: a module using either class is legal only when its bit is
  // enabled, and one bit the device lacks refuses the dispatch.
  bool shader_buffer_float32_atomic_add{false};
  bool shader_shared_float32_atomic_add{false};
  bool shader_buffer_int64_atomics{false};
  bool shader_shared_int64_atomics{false};
  // Advertised VK_KHR_cooperative_matrix shapes for exact MulAdd matching
  // (VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060).
  std::vector<CoopmatShape> cooperative_matrix_shapes;
};

// Dispatch-time check of a resolved module against what the encoder will
// bind: every argument a storage buffer at its own position, a push
// constant block inside the shared pipeline layout whose regions
// fill_push_constants knows, and a workgroup size story.
// |cooperative_matrix_f32_8| is the device fact from CapabilityReport: an
// 8x8x8 all-fp32 subgroup-scope cooperative-matrix shape is advertised.
// When |spirv| is non-null, validate_dispatch also enforces instruction-level
// Vulkan contracts that the reflection JSON omits: 8/16-bit storage buffers,
// Device memory scope under VulkanMemoryModel, extended subgroup operand
// widths, and exact cooperative-matrix MulAdd shapes against
// |features.cooperative_matrix_shapes|.
// |features| is the set the logical device enables; a declared OpCapability
// needing one that is off, or one the route does not know, refuses the
// dispatch so the kernel falls back to the translator.
// Returns an empty string when the dispatch is safe, else the reason the
// metal2vk route must not run this module.
std::string validate_dispatch(
    const M2vReflection& reflection,
    size_t binding_count,
    const std::array<uint32_t, 3>& threadgroup,
    bool cooperative_matrix_f32_8,
    M2vDeviceFeatures features = {},
    const M2vSpirvFacts* spirv = nullptr);

// Writes the push-constant words a clspv module reads into |data| (|size|
// bytes, zeroed by the caller). The offset regions stay zero because the
// dispatch starts at the origin; PushConstantNumWorkgroups receives the
// dispatch's group counts, which MSL reads as threadgroups_per_grid. A
// region this function does not know is refused by validate_dispatch.
void fill_push_constants(
    const M2vReflection& reflection,
    const std::array<uint32_t, 3>& groups,
    unsigned char* data,
    size_t size);

// Runs `m2v-compile --msl <path> --out <dir> --name <name> --json` as a
// direct child (no shell), with a wall-clock cap that kills the child's
// whole process group.
struct M2vCompileRun {
  int exit_code{-1};  // 0 ok, 2 usage, 3 refused, 4 compile error or
                      // timeout, 5 spirv-val failure, -1 no result
  std::string json_line;
  std::string diagnostics;
};

M2vCompileRun run_m2v_compile(
    const std::string& tool,
    const std::string& msl_path,
    const std::string& out_dir,
    const std::string& name,
    int stage_timeout_s = 120,
    int wall_cap_s = 600);

// Resolves the module for one kernel: the shipped AOT directory first,
// then a JIT compile through m2v-compile (whose own M2V_CACHE_DIR the child
// consults), writing the result back into the AOT directory when it is
// writable. Throws std::runtime_error with a one-line reason on every
// failure path (no tool, refusal, compile error, validator failure).
M2vModule resolve_module(
    const std::string& msl,
    const std::string& entry_name);

// Process-wide memo over resolve_module, keyed by the entry name and the
// exact MSL text. The first call per kernel resolves (and may compile); every
// later call returns the same module, or rethrows the same failure without
// running the tool again. Entries are never evicted, so the reference stays
// valid for the life of the process.
const M2vModule& cached_module(
    const std::string& msl,
    const std::string& entry_name);

// True when any routing variable is set in the process environment at the
// first call (MLX_OMARCHY_METAL_KERNEL_BACKEND, or a per-kernel
// MLX_OMARCHY_M2V_KERNEL_<BASE>). Cached for the life of the process so the
// silent default costs one load per dispatch. Set the variables before the
// first custom-kernel dispatch.
bool route_env_active();

} // namespace mlx::core::omarchy::m2v
