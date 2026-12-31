// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <deque>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "mlx/api.h"
#include "mlx/backend/omarchy/coopmat_select.h"
#include "mlx/backend/omarchy/device_local_activations.h"
#include "mlx/backend/omarchy/env.h"
#include "mlx/backend/omarchy/rdna_fa_select.h"

namespace mlx::core::io {
class Reader;
}

namespace mlx::core::omarchy {

// Vendor ID for Apple Silicon GPUs on Omarchy Linux. Honeykrisp is the Mesa
// Vulkan driver that serves these GPUs.
constexpr uint32_t kAppleVendorId = 0x106b;

// VK_DRIVER_ID_MESA_HONEYKRISP spelled out for Vulkan 1.3 headers, which
// predate the enum entry (value verified against the 1.4 registry). Keep in
// sync with vk.xml; the runtime Vulkan >= 1.3 requirement is unchanged.
constexpr int32_t kMesaHoneykrispDriverId = 26;

// VK_DRIVER_ID_AURORA_BOREALIS (Khronos registry value 35): Aurora Silicon's
// Honeykrisp-derived driver (aurora-silicon/mesa), the only Vulkan driver that
// admits the M4 (G16G) and newer GPUs. Its deviceName ("Apple M4 (G16G ..)")
// names no driver and its vendorID is Mesa's, so the driver id is the signal.
constexpr int32_t kAuroraBorealisDriverId = 35;

// True for either accepted Apple-driver id: the Khronos enum entry that keeps
// its Honeykrisp name (26), or Aurora's own Borealis entry (35). Aurora
// renames the driver to Borealis (driverName, ICD and library file names) and
// keeps HK_ environment names as fallbacks for a time, so both spellings must
// keep working (Ryan 2026-11-20).
inline bool is_apple_driver_id(int32_t driver_id) {
  return driver_id == kMesaHoneykrispDriverId ||
      driver_id == kAuroraBorealisDriverId;
}

// Result of the discovery policy applied to one physical device. The logic is
// pure so tests can exercise it without a Vulkan loader or GPU.
struct DeviceSupport {
  bool supported{false};
  // Set when the device was accepted only through the explicit
  // MLX_OMARCHY_ALLOW_NON_APPLE development override.
  bool non_apple_dev{false};
  // Human-readable refusal reason. Empty when supported.
  std::string reason;
  std::string device_name;
  uint32_t vendor_id{0};
  uint32_t device_id{0};
  uint32_t api_version{0};
  int32_t driver_id{-1};
};

// Classify one physical device against the Omarchy support policy:
//   1. Vulkan 1.3 is required (timeline semaphores, sync2).
//   2. Driver identity is authoritative: a Mesa Honeykrisp driverID accepts
//      the device (the M1 target reports vendor 0x10005, name "Apple M1").
//   3. A "honeykrisp" device name or Apple vendor 0x106b are alternate
//      signals.
//   4. Anything else is refused unless allow_non_apple is set, which accepts
//      any Vulkan 1.3 device for software development on non-Omarchy machines.
DeviceSupport classify_physical_device(
    const VkPhysicalDeviceProperties& props,
    int32_t driver_id,
    bool allow_non_apple);

// The subgroup size every pipeline requests, or 0 to leave it to the
// driver. Vulkan 1.3 lets a driver vary it per pipeline within
// [min_size, max_size] (Intel runs small workgroups at 16 of 8-32 lanes),
// and every subgroup shader here assumes |subgroup_size| lanes.
uint32_t required_subgroup_size(
    bool size_control,
    VkShaderStageFlags required_stages,
    uint32_t min_size,
    uint32_t max_size,
    uint32_t subgroup_size);

// True when a compute pipeline may legally pin |target| as its
// requiredSubgroupSize for a workgroup of |workgroup_size| lanes: size
// control enabled, the compute stage covered by
// requiredSubgroupSizeStages, |target| inside [min_size, max_size]
// (VUID-02761/02762), and enough workgroup subgroups
// (VUID-VkPipelineShaderStageCreateInfo-pNext-02757:
// workgroup_size <= target * max_workgroup_subgroups).
bool subgroup_size_admitted(
    bool size_control,
    VkShaderStageFlags required_stages,
    uint32_t min_size,
    uint32_t max_size,
    uint32_t max_workgroup_subgroups,
    uint32_t target,
    uint32_t workgroup_size);

// Device indices for |types| in discovery order: discrete GPUs first, so
// device 0 is the dGPU where an iGPU enumerates ahead of it. Stable.
std::vector<size_t> device_order(const std::vector<VkPhysicalDeviceType>& types);

// Physical-device capability facts collected at discovery time. Reported by
// mlx-omarchy-info and stored in hardware receipts.
struct CapabilityReport {
  std::string device_name;
  // Same PCI address as mlx-omarchy-info --list-devices, when exposed.
  std::string pci_bus;
  std::string driver_name;
  std::string driver_info;
  std::string driver_sha;
  std::string icd_path;
  // ICD selection origin: "packaged", "override", or "search".
  std::string icd_source;
  // The packaged ICD that enumerated no supported device before the
  // system ICD served the retry; empty when no fallback ran.
  std::string icd_fallback_from;
  // Expected Mesa git SHA and where it came from: "env", "packaged file",
  // or empty when identity is recorded without enforcement.
  std::string expected_sha;
  std::string expected_sha_source;
  uint32_t vendor_id{0};
  uint32_t device_id{0};
  uint32_t driver_version{0};
  uint32_t api_version{0};
  int32_t driver_id{-1};
  std::array<uint8_t, VK_UUID_SIZE> pipeline_cache_uuid{};
  uint32_t queue_family_index{0};
  uint32_t queue_count{0};
  bool unified_memory{false};
  bool timeline_semaphore{false};
  // VkPhysicalDeviceVulkan12Features::vulkanMemoryModel support. The
  // 16x16x16 coopmat shaders emit OpCapability VulkanMemoryModel, so the
  // route requires both the supported bit and the device enable.
  bool vulkan_memory_model{false};
  bool shader_float16{false};
  // VkPhysicalDeviceVulkan12Features::shaderSubgroupExtendedTypes:
  // subgroup ops on float16_t need it. The FastAddRmsNormF16Sg kernel
  // self-shuffles the rounded residual to defeat the backend's
  // f2f32(f2f16(x)) -> x fold.
  bool shader_subgroup_extended_types{false};
  bool shader_int8{false};
  bool shader_int16{false};
  bool shader_int64{false};
  // VkPhysicalDeviceVulkan12Features int64-atomic pair (Vulkan 1.2 core,
  // no extension): Metal's atomic_ulong lowers to SPIR-V Int64Atomics,
  // whose storage-buffer and workgroup uses each need their own bit.
  bool shader_buffer_int64_atomics{false};
  bool shader_shared_int64_atomics{false};
  bool storage_buffer_16bit_access{false};
  // VkPhysicalDeviceVulkan12Features::storageBuffer8BitAccess and the
  // Vulkan 1.1 variable-pointer pair: shipped m2v AOT modules declare
  // Int8/VariablePointers capabilities and bind 8-bit storage buffers,
  // so the route's modules are only legal where these are enabled.
  bool storage_buffer_8bit_access{false};
  bool variable_pointers{false};
  bool variable_pointers_storage_buffer{false};
  // VkPhysicalDeviceFeatures::sparseBinding together with the
  // sparse-capable queue family the texture pages bind on (sparse_bind.h):
  // the logical device enables sparseBinding only when both hold, so this
  // reports the enable pair, not the raw feature bit (#2763). Page binding
  // has no SPIR-V capability; the shader-visible sparse texture rows in
  // m2v_route.cpp are SparseResidency and MinLod.
  bool sparse_binding{false};
  // True when the device exposes VK_EXT_shader_atomic_float with the
  // shaderBufferFloat32AtomicAdd feature: measured true on llvmpipe;
  // the M1 G13G B1 Honeykrisp does not advertise the extension at all
  // (an earlier "measured on both" note had read llvmpipe's feature
  // list on a box exposing both devices). Selects between the float
  // scatter Sum hardware-atomicAdd kernels and the FCAS
  // compare-exchange twins.
  bool shader_atomic_float_add{false};
  // Same extension, shaderSharedFloat32AtomicAdd: Metal's threadgroup
  // atomic<float> lowers to a workgroup-storage atomic needing this bit.
  bool shader_shared_float32_atomic_add{false};
  // True when VK_KHR_cooperative_matrix is present, the cooperativeMatrix
  // feature is on, and the device lists an 8x8x8 all-fp32 subgroup shape.
  // Honeykrisp advertises this behind AGX_SIMDMAT; llvmpipe does not.
  bool cooperative_matrix_f32_8{false};
  // Same extension and feature, plus an 8x8x8 subgroup shape with fp16
  // A/B and an fp32 accumulator. The extension is enabled whenever the
  // shape list is non-empty, so users gate on this bit.
  bool cooperative_matrix_f16_8{false};
  // VK_KHR_shader_bfloat16 with shaderBFloat16Type and
  // shaderBFloat16CooperativeMatrix on, plus an 8x8x8 subgroup shape with
  // bf16 A/B and an fp32 accumulator. Implies cooperative_matrix_f32_8.
  bool cooperative_matrix_bf16_8{false};
  // VK_KHR_shader_bfloat16 with both features on, plus ANY bf16 A/B
  // subgroup non-saturating shape with an fp32 accumulator (e.g. ANV's
  // 8x16x16 XMX shape on BMG, which advertises no f32 8x8x8 shape).
  // Unlike cooperative_matrix_bf16_8 this does not imply the fp32
  // shape; kernel selection still confirms the exact shape in
  // cooperative_matrix_shapes.
  bool cooperative_matrix_bf16{false};
  // True when VK_KHR_cooperative_matrix + shaderInt8 are present and the
  // device advertises a 16x16x16 SINT8xSINT8->SINT32 subgroup non-saturating
  // shape (e.g. Apple M5 G17C NAX AGX3_MN_iGeMM16x16x16).
  bool cooperative_matrix_s8_16{false};
  // True when the device advertises an 8x16x32 SINT8xSINT8->SINT32 subgroup
  // non-saturating shape (Intel Battlemage DPAS via ANV).
  bool cooperative_matrix_s8_m8n16k32{false};
  // Every cooperative-matrix shape the device advertised, recorded verbatim
  // (including mixed-operand shapes where AType != BType, which the booleans
  // above cannot express). Kernel selection confirms the exact shape a
  // coopmat kernel emits is listed here before taking the route; the booleans
  // remain as convenience summaries of the common same-operand 8x8x8 shapes.
  std::vector<CoopmatShape> cooperative_matrix_shapes;
  // True when the device lists VK_EXT_global_priority. Lets the backend
  // request a lower-than-default queue priority so MLX submissions yield
  // queue arbitration to the desktop compositor between submissions
  // (issue #19). Device creation additionally checks the compute queue
  // family's reported priorities and silently keeps the default when the
  // requested one is absent.
  bool queue_global_priority{false};
  // VK_EXT_memory_priority with the memoryPriority feature and
  // VK_EXT_pageable_device_local_memory with pageableDeviceLocalMemory:
  // enabled only as a pair (pageable memory is what the priority hint
  // acts on), matching lily's device init on Honeykrisp-M5. Lets a later
  // change pin weight allocations resident under memory pressure.
  bool memory_priority{false};
  bool pageable_device_local_memory{false};
  // VK_EXT_external_memory_host advertised. Probe only: the extension is
  // not enabled until the change that imports host weight memory.
  bool external_memory_host{false};
  // VK_EXT_calibrated_timestamps advertised. Enabled only under
  // MLX_OMARCHY_TRACE_DISPATCH, as lily gates it on trace::on().
  bool calibrated_timestamps{false};
  // VK_KHR_push_descriptor advertised. Lets a dispatch push its
  // descriptors into the command buffer instead of allocating a pool
  // set, calling vkUpdateDescriptorSets and binding it.
  bool push_descriptor{false};
  // Active shader core / compute unit count reported by the Vulkan driver via
  // VK_AMD_shader_core_properties2::activeComputeUnitCount (0 when the
  // extension is absent). Borealis populates this from agx_get_num_cores(),
  // reflecting the real fused core_masks on binned Apple Silicon dies (e.g.
  // 32 on a binned M4 Max J616c vs 40 on the full die).
  uint32_t shader_core_count{0};
  size_t total_memory{0};
  // Largest heap carrying VK_MEMORY_HEAP_DEVICE_LOCAL_BIT — the card's
  // real VRAM on discrete GPUs. total_memory alone is the largest
  // HOST_VISIBLE heap, which on discrete devices can include the
  // host-mapped BAR window and so over-reports what device-local
  // allocations can use. On Apple-UMA drivers it reports the whole
  // memory pool (33.4 GB on Borealis/G13C, same as total_memory);
  // readers must key on unified_memory, not this value.
  size_t device_local_memory{0};
  VkDeviceSize max_allocation_size{0};
  VkDeviceSize max_buffer_size{0};
  VkDeviceSize max_storage_buffer_range{0};
  // Storage buffers bind at offsets aligned to at least this many
  // bytes; windowed bindings align their starts down to it and correct
  // the kernel's element offset by the moved bytes.
  uint32_t min_storage_buffer_offset_alignment{0};
  bool host_visible_coherent{false};
  // Storage-buffer descriptor limits reported by the physical device. These
  // bound the compute binding budget (compute.h kComputeBindingBudget).
  uint32_t max_per_stage_descriptor_storage_buffers{0};
  uint32_t max_descriptor_set_storage_buffers{0};
  uint32_t max_compute_work_group_invocations{0};
  uint32_t max_compute_shared_memory_size{0};
  std::array<uint32_t, 3> max_compute_work_group_size{0, 0, 0};
  float timestamp_period{0.0f};
  // Timestamp valid bits of the compute queue family; 0 when the queue
  // reports no timestamp query support. Read by the GPU profiling harness.
  uint32_t queue_timestamp_valid_bits{0};
  // Whether a per-submission timestamp compute submit can reach the device
  // on this board. False on boards whose admission check refuses such a
  // submit: the G18G (M6) check answers -EINVAL for a timestamp-bearing
  // compute submit, which the driver surfaces as VK_ERROR_DEVICE_LOST
  // (issue #526). The queue still advertises timestamp support there, so
  // the advertisement is not the gate. The GPU profiling harness reads
  // this and runs host-costs-only when it is false.
  bool submission_timestamps{true};
  // Subgroup properties from VkPhysicalDeviceSubgroupProperties (Vulkan
  // 1.1+, queried at init via GetPhysicalDeviceProperties2 pNext chain).
  // Used by primitives.cpp to gate subgroup-reduction variants; see
  // DecodeGemvSubgroup. subgroup_size of 32 with ARITHMETIC bit set is
  // the load-bearing combination for the qmm_vec subgroup path.
  uint32_t subgroup_size{0};
  uint32_t subgroup_operations{0};
  // Nonzero: pipelines pin this subgroup size (required_subgroup_size()).
  uint32_t required_subgroup_size{0};
  // Smallest requiredSubgroupSize the driver accepts for compute, or 0
  // when size control is unavailable (per-kernel pins stay off then).
  uint32_t subgroup_size_min{0};
  // True: this hardware can pin requiredSubgroupSize = 16 for a 256-lane
  // compute workgroup (the 16-lane KCONTS16 build). Derived from the
  // hardware report only; gate on hardware_capabilities(), never the
  // simulated profile.
  bool subgroup_size_16_admitted{false};
  // True: this hardware can pin requiredSubgroupSize = 32 for a 128-lane
  // compute workgroup (the CMAT16 dense matmul builds, whose geometry
  // assumes 32-lane subgroups). Lets drivers with a native 16- or
  // 64-lane subgroup (ANV, RADV) run the same route NVIDIA runs
  // natively. Derived from the hardware report only.
  bool subgroup_size_32_admitted{false};
  // True: this hardware can pin requiredSubgroupSize = 32 for a 512-lane
  // compute workgroup — the largest workgroup in the QMV decode and
  // Apple-norm kernel family (DEC-18). Same derivation rule as
  // subgroup_size_32_admitted, at the wider VUID-02757 bound.
  bool subgroup_size_32_wide_admitted{false};
  // Largest compute workgroup lane-count this hardware can run pinned
  // at requiredSubgroupSize = 32: 32 * maxComputeWorkgroupSubgroups
  // capped by maxComputeWorkGroupInvocations when size control is on,
  // the compute stage is covered and 32 sits in [min, max]; 0
  // otherwise. Same enable rule as the per-size admitted bits; a value
  // >= 128 implies subgroup_size_32_admitted (probed at a 128-lane
  // workgroup), >= 512 implies subgroup_size_32_wide_admitted. The
  // 32-lane kernels whose workgroup is not the DEC-18 512 bound gate
  // on it so RADV (native 64) and ANV-class parts run the NVIDIA
  // 32-lane routes under a requiredSubgroupSize = 32 pipeline pin.
  uint32_t subgroup_size_32_admitted_max_wg{0};
  // True when hardware guarantees fixed 32-lane compute subgroups
  // (subgroup_size == 32 && minSubgroupSize == 32 && maxSubgroupSize == 32),
  // so SPIR-V 1.6 shaders cannot run at another width even unpinned.
  bool subgroup_size_fixed_32{false};
  // True: this hardware can pin requiredSubgroupSize = 64 for a 64-lane
  // compute workgroup (the one-subgroup 16x16x16 coopmat builds). Same
  // derivation rule as subgroup_size_16_admitted.
  bool subgroup_size_64_admitted{false};
  // Capability simulation (MLX_OMARCHY_CAPS_SIM): set on a report that
  // is a named simulated profile, never on hardware discovery. The
  // profile name and the driver_variant axis it stands in for ride
  // alongside, so provenance output can stamp simulated runs. See
  // capability_sim.h for the axis vocabulary and gating contract.
  bool simulated{false};
  std::string simulation_profile;
  std::string simulated_driver_variant;
};

// Per-eval-cached environment reads are declared in env.h (included
// above), so early selectors can use them without this header's
// mlx/api.h dependency; definitions are at the env_flag block below.

// Boards whose compute submits cannot carry a per-submission timestamp.
// G18G (M6): the 7.1.12-aurora-m6usb-ARCH G18 compute admission check
// refuses a timestamp-bearing submit ("check d value 0", then "invalid
// resource metadata"), so the submit fails with -EINVAL and the driver
// reports VK_ERROR_DEVICE_LOST (issue #526). This board has no
// per-submission timestamp wheel at all
// (receipts/2026-11-13-g18g-batch-work).
inline constexpr std::string_view kBoardsWithoutSubmissionTimestamps[] = {
    "G18G",
};

// Pure board lookup: whether a per-submission timestamp compute submit can
// reach the device on the board with this device name.
// MLX_OMARCHY_SUBMIT_TIMESTAMPS=0 screens the no-timestamp path on any
// board; =1 opts a listed board back in (unqualified: the G18G refusal is a
// driver admission check, not a measured route).
inline bool submission_timestamps_supported(std::string_view device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SUBMIT_TIMESTAMPS")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  for (const auto board : kBoardsWithoutSubmissionTimestamps) {
    if (device_name.find(board) != std::string_view::npos) {
      return false;
    }
  }
  return true;
}

// Exact NUL-delimited token check against Linux /proc/device-tree/compatible.
// Pure.
inline bool compatible_has_token(
    std::string_view dt_compatible,
    std::string_view token) {
  if (token.empty()) {
    return false;
  }
  size_t pos = 0;
  while (pos < dt_compatible.size()) {
    size_t end = dt_compatible.find('\0', pos);
    if (end == std::string_view::npos) {
      end = dt_compatible.size();
    }
    if (dt_compatible.substr(pos, end - pos) == token) {
      return true;
    }
    pos = end + 1;
  }
  return false;
}

// Whether Runtime::init_impl() should default AGX_HOIST_LOADS=1 before
// vkCreateInstance so Mesa Honeykrisp enables AGX compiler load hoisting in
// both pipeline cache UUIDs (hk_physical_device_compiler_flags) and NIR
// compilation (hk_compile_nir).
// Strictly gated to Apple M2 Max (apple,t6021 / G14C); respects any explicit
// AGX_HOIST_LOADS setting (including "0"). Pure.
inline bool should_auto_enable_agx_hoist_loads(
    std::string_view dt_compatible,
    const char* agx_hoist_env) {
  if (agx_hoist_env != nullptr) {
    return false;
  }
  return compatible_has_token(dt_compatible, "apple,t6021");
}

// A pending wait fails after 10 seconds with neither completion progress nor
// a submission that reached device execution. Recorded submissions set a
// VkEvent after their semaphore waits; vkGetEventStatus checks it without
// blocking. Vulkan has no portable intra-dispatch progress query, so started
// work remains subject to the 30-minute wall bound. Tests can override both
// limits with MLX_OMARCHY_HANG_NO_PROGRESS_NS and MLX_OMARCHY_MAX_WALL_NS.
inline constexpr uint64_t kSubmitHangNoProgressNsDefault =
    10ull * 1000 * 1000 * 1000;
inline constexpr uint64_t kSubmitMaxWallNsDefault =
    30ull * 60 * 1000 * 1000 * 1000;
// Bounded watchdog/transfer poll cadence (100 ms): 100 samples per default
// 10 s no-progress window. Shared by timeline progress waits and staging
// transfer fence waits.
inline constexpr uint64_t kHangWatchPollNs = 100ull * 1000 * 1000;

// Parsed overrides. Resolved lazily on first call so unit tests can
// override the env before the process reads it.
uint64_t submit_hang_no_progress_ns();
uint64_t submit_max_wall_ns();
// Seconds without counter motion before the stuck-submit warning line
// fires (MLX_OMARCHY_SUBMIT_STUCK_S; 0 disables, default 300).
uint64_t submit_stuck_s();

class CompletionDispatcher;
class Device;

// Wait for a timeline value with bounded, nonblocking progress observation.
// The callback returns the latest completion generation known to satisfy the
// waited value. Zero means no matching producer has been published.
// |recovery| (optional) enables the dropped-submission recovery ladder: on a
// no-progress interval with no evidence of execution, the device resubmits
// the stalled batches instead of throwing (Honeykrisp swallows submissions).
void wait_for_timeline_progress(
    VkDevice device,
    VkSemaphore semaphore,
    uint64_t target_value,
    CompletionDispatcher* progress = nullptr,
    std::function<uint64_t()> progress_generation = {},
    Device* recovery = nullptr);

class CommandEncoder;
class ComputeRuntime;

// Completion tracking for async submissions on the single Honeykrisp queue.
// Every encoder submission signals one strictly increasing value on a
// device-wide timeline semaphore; a dispatcher thread waits that timeline
// and runs each submission's completion handlers. Buffer temporaries and
// queued-semaphore ownership release one completion generation later,
// because Mesa signals a submission's semaphores before its submit-final
// cleanup retires the submission's timeline points. Submitters never
// block on the queue.
class CompletionDispatcher {
 public:
  explicit CompletionDispatcher(VkDevice device, Device* owner = nullptr);
  ~CompletionDispatcher();

  CompletionDispatcher(const CompletionDispatcher&) = delete;
  CompletionDispatcher& operator=(const CompletionDispatcher&) = delete;

  VkSemaphore semaphore() const {
    return semaphore_;
  }

  struct Completion {
    uint64_t value;
    std::vector<std::shared_ptr<void>> temporaries;
    std::vector<std::function<void()>> handlers;
    VkEvent started;
  };

  uint64_t reserve();
  // Newest value handed out by reserve() (0 when none): everything
  // reserved up to here is already submitted or submitting.
  uint64_t last_reserved();
  void enqueue(
      uint64_t value,
      std::vector<std::shared_ptr<void>> temporaries,
      std::vector<std::function<void()>> handlers,
      VkEvent started = VK_NULL_HANDLE);
  void wait(uint64_t value);
  uint64_t drained_value();
  void reset_progress_event(VkEvent event);
  bool has_active_submission(uint64_t through_value);
  void shutdown(bool destroy_vulkan_handles = true);

  // Everything a submission put on the queue, retained so the watchdog's
  // recovery ladder can resubmit it when Honeykrisp drops the batch (the
  // completion timeline never advances and the batch never started
  // executing). Retained under the dispatcher mutex, erased when the
  // completion drains.
  struct ResubmitBatch {
    uint64_t value{0};
    VkCommandBuffer cmd{VK_NULL_HANDLE};
    std::vector<VkSemaphore> wait_sems;
    std::vector<uint64_t> wait_values;
    std::vector<VkSemaphore> signal_sems;
    std::vector<uint64_t> signal_values;
    // The batch's buffer write set, carried so a resubmission at a fresh
    // completion value can re-note it for scoped invalidation.
    std::vector<VkBuffer> writes;
  };
  void retain_for_resubmit(uint64_t value, ResubmitBatch batch);
  std::vector<ResubmitBatch> take_resubmit_batches(uint64_t through_value);

  // Per-completion write ledger for scoped cache invalidation. Each
  // submitted batch records the VkBuffer handles it wrote so
  // completion-time invalidation touches only the written set instead of
  // walking the allocator's whole noncoherent population (the global
  // pass cost ~1.25 ms on Borealis M5 Max decode steady state and ran
  // several times per generated token).
  void note_batch_writes(uint64_t value, std::vector<VkBuffer> writes);
  // Invalidate every still-live noncoherent buffer written by a
  // completion at or before |value|. The gather and the driver call are
  // serialized under one mutex so a concurrent caller can never pass a
  // completion whose write set another caller claimed but has not yet
  // invalidated.
  void invalidate_batch_writes_through(VkDevice device, uint64_t value);

  // Blocks until generation |value| can release under the one-generation
  // contract: the drain covers |value| and either a later generation
  // has also drained (submits drain in value order, so observing
  // |value + 1| proves cleanup for |value|) or the queue is idle and
  // the drain has been quiet for one poll interval - the idle tick's
  // rule for the newest generation. True when settled; false after
  // |budget| elapses (no later drain and no idle window) or on
  // shutdown.
  bool wait_settled(
      uint64_t value,
      std::chrono::steady_clock::duration budget);

 private:
  void run();
  void drain_through(uint64_t max_value);

  VkDevice device_;
  Device* owner_{nullptr};
  VkSemaphore semaphore_{VK_NULL_HANDLE};
  std::deque<Completion> pending_;
  // Completion value -> the batch that carries it, retained until the
  // completion drains so a dropped submission can be resubmitted.
  std::map<uint64_t, ResubmitBatch> resubmitable_;
  // Payloads of already-drained completions, released one completion
  // later. Mesa signals a submission's semaphores before its submit-final
  // cleanup releases timeline points, so a completion value on this
  // timeline does not prove the driver finished that submission.
  std::vector<std::shared_ptr<void>> retired_temporaries_;
  uint64_t next_value_{0};
  uint64_t drained_value_{0};
  // When drained_value_ last advanced. The idle tick releases the newest
  // drained generation only after this has settled for one poll interval:
  // while submissions are draining steadily (decode) the tick stays
  // strictly behind, and once the queue goes quiet the final generation
  // still recycles well inside the release contract.
  std::chrono::steady_clock::time_point last_drain_at_{
      std::chrono::steady_clock::time_point{}};
  std::mutex mutex_;
  std::mutex drain_mutex_;
  // Completion value -> VkBuffer handles that batch wrote (device-local
  // and host-visible alike; the allocator filters to noncoherent at
  // invalidate time). Entries are erased when a caller invalidates
  // through their value.
  std::mutex nc_writes_mu_;
  std::map<uint64_t, std::vector<VkBuffer>> nc_writes_;
  std::condition_variable cv_;
  std::thread thread_;
  bool stop_{false};
};

// A live Vulkan device. Created lazily per supported physical device index.
class Device {
 public:
  explicit Device(uint32_t physical_device_index);
  ~Device();

  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  VkDevice handle() const {
    return device_;
  }

  VkQueue queue() const {
    return queue_;
  }

  uint32_t queue_family() const {
    return caps_.queue_family_index;
  }

  const VkPhysicalDeviceMemoryProperties& memory_properties() const {
    return mem_props_;
  }

  VkPhysicalDeviceType physical_type() const {
    return physical_type_;
  }

  void upload_weights(
      CommandEncoder& encoder,
      VkBuffer destination,
      size_t bytes,
      io::Reader& reader,
      size_t file_offset);

  // Chunked staging transfers (<= 4 MiB host-visible staging buffer) for
  // opt-in device-local activation buffers on discrete GPUs. Runs on a
  // private transfer command buffer + fence serialized through queue_mutex_,
  // so callers never disturb any CommandEncoder's open command buffer.
  void upload_host_to_device(
      VkBuffer destination,
      const void* src,
      size_t bytes);
  void download_device_to_host(
      VkBuffer source,
      void* dst,
      size_t bytes);

  size_t device_local_heap_bytes() const;

  const CapabilityReport& capabilities() const {
    return caps_;
  }

  // Hardware truth even when capabilities() is a simulated profile:
  // VkDevice creation and the simulation backing checks read this.
  // Without MLX_OMARCHY_CAPS_SIM the two reports are identical.
  const CapabilityReport& hardware_capabilities() const {
    return hardware_caps_;
  }

  std::mutex& queue_mutex() {
    return queue_mutex_;
  }

  // Dropped-submission recovery ladder, invoked by the watchdog when a
  // waited completion value stops advancing. Honeykrisp provably swallows
  // submissions (the in-tree empty signal-only QueueSubmit fix documents
  // the deterministic shape; burst observations add real command buffers
  // whose started event never fires). The ladder resubmits every retained
  // batch through |target_value| - legal because the single queue is
  // in-order, so no later completion can have signaled while an earlier
  // one is still stalled, and the started event proves the batch never
  // began executing.
  enum class RecoveryResult : int {
    // Ladder ran (rung 1 resubmit or rung 2 host-signal); the wait
    // should restart its no-progress clock and keep waiting.
    kRecovered = 1,
    // Nothing to recover right now: no retained batch exists at or
    // below last_reserved (another waiter's recovery already took the
    // batches, or the producing stream has not submitted yet). The wait
    // must NOT throw - it should keep waiting for the owner's recovery
    // or the wall deadline.
    kNotRecoverable = 0,
    // Attempt budget spent: a genuinely wedged device. The wait throws.
    kExhausted = -1,
  };
  RecoveryResult recover_stalled_submissions(
      uint64_t target_value,
      uint32_t round);

  void join_completed_handlers();

  CompletionDispatcher& completions() {
    return *completions_;
  }

  ComputeRuntime& compute() {
    return *compute_;
  }

  void probe_float_power(CommandEncoder& encoder);
  bool float_power_needs_lowering() const {
    return float_power_needs_lowering_;
  }

  uint64_t signal_timeline(VkSemaphore semaphore, uint64_t value);

  void ensure_transfer_resources_locked();
  void check_prior_transfer_locked(const char* direction);
  void wait_transfer_fence_locked(
      VkBuffer target_buffer,
      const char* direction);

  struct TeardownOutcome {
    bool device_destroyed{true};
    bool completion_handles_destroyed{true};
    bool compute_handles_destroyed{true};
  };
  // Retire or preserve this device's Vulkan handles coherently. Idempotent;
  // called by Runtime::teardown() before deciding whether VkInstance may be
  // destroyed, and again as a no-op from ~Device().
  TeardownOutcome teardown_vulkan();

  CapabilityReport caps_;
  CapabilityReport hardware_caps_{};
  VkPhysicalDeviceMemoryProperties mem_props_{};
  VkPhysicalDeviceType physical_type_{VK_PHYSICAL_DEVICE_TYPE_OTHER};
  std::mutex weight_upload_mutex_;
  // Two staging slots let the host fill one while the device copies out of
  // the other (upload_weights ping-pong). Allocated lazily per slot.
  VkBuffer weight_staging_[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkDeviceMemory weight_staging_memory_[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
  void* weight_staging_data_[2]{nullptr, nullptr};
  bool weight_staging_coherent_[2]{false, false};
  bool weight_staging_in_flight_{false};
  std::mutex transfer_mutex_;
  VkBuffer transfer_staging_{VK_NULL_HANDLE};
  VkDeviceMemory transfer_staging_memory_{VK_NULL_HANDLE};
  void* transfer_staging_data_{nullptr};
  bool transfer_staging_coherent_{false};
  VkCommandPool transfer_pool_{VK_NULL_HANDLE};
  VkCommandBuffer transfer_cmd_{VK_NULL_HANDLE};
  VkFence transfer_fence_{VK_NULL_HANDLE};
  StagingTransferState transfer_state_{};
  VkBuffer transfer_in_flight_buffer_{VK_NULL_HANDLE};
  VkDevice device_{VK_NULL_HANDLE};
  VkQueue queue_{VK_NULL_HANDLE};
  std::mutex queue_mutex_;
  std::unique_ptr<ComputeRuntime> compute_;
  std::unique_ptr<CompletionDispatcher> completions_;

 private:
  std::once_flag float_power_probe_;
  bool float_power_needs_lowering_{false};
  bool teardown_done_{false};
  TeardownOutcome teardown_outcome_{};
};

// --- Process-wide runtime -------------------------------------------------

// Discover devices and prepare the runtime. Idempotent; never throws. On
// failure the reason is recorded and available through init_error().
bool init();

MLX_API bool is_available();
MLX_API const std::string& init_error();

// Number of devices that pass the support policy.
int device_count();

// Access the live device for a supported index. Initializes on first use and
// throws std::runtime_error with the discovery reason when unavailable.
MLX_API Device& device(uint32_t index = 0);
// False once the process-wide Vulkan runtime has been destroyed; callers
// that may run during static teardown (allocator::free) must not touch
// the device after this.
MLX_API bool runtime_alive();

// Capability facts for a supported index without creating a VkDevice.
// Throws std::runtime_error when the index is out of range or discovery
// failed.
MLX_API const CapabilityReport& capability_report(uint32_t index);
// Hardware-truth report for a supported index even when
// capability_report() is serving a simulated profile. Throws
// std::runtime_error when the index is out of range or discovery
// failed.
MLX_API const CapabilityReport& hardware_capability_report(uint32_t index);

// Per-eval-cached environment reads (env_flag, env_set, env_str,
// env_epoch, env_note_eval) are declared in env.h, included at the top
// of this header; definitions live in device.cpp.

// Scoped diagnostic switches for the compiled-tape defect hunt
// (docs/install-omarchy.md, "Compiled-tape debug switches"). Between
// construction and destruction, tape_full_barriers() and tape_no_reuse()
// report the values given here so the encoder and the allocator can make
// the tape's dispatches heavier or its resources fresher. Out of scope
// both always read false, so no other work on the device changes shape.
// The tape runner is the only intended constructor; there is exactly one
// scope at a time by design.
class MLX_API TapeDebugScope {
 public:
  TapeDebugScope(bool full_barriers, bool no_reuse);
  ~TapeDebugScope();

  TapeDebugScope(const TapeDebugScope&) = delete;
  TapeDebugScope& operator=(const TapeDebugScope&) = delete;

 private:
  bool full_barriers_;
  bool no_reuse_;
};

// Current scoped diagnostic state. False outside a TapeDebugScope.
bool tape_full_barriers();
bool tape_no_reuse();
// True when MLX_OMARCHY_NO_BUFFER_CACHE was set at runtime init
// (diagnostic, docs/install-omarchy.md): the allocator destroys every
// freed buffer instead of recycling it, for the whole process.
bool buffer_cache_disabled();

// Honeykrisp GPU-memory heap default for an MLX process (HK_SYSMEM):
// max(50% of |mem_total_bytes|, |mem_total_bytes| - 16 GiB), rounded down
// to 1 MiB like mesa, clamped to 62 GiB (the per-process user VA window
// is ~64 GiB, so a larger heap cannot map). Nullopt when the formula
// would not beat mesa's 50%-of-MemTotal DRIR default (MemTotal
// <= 32 GiB), which leaves 16 GB-class hosts byte-for-byte unchanged.
// Pure; the runtime applies it in configure_honeykrisp_icd().
std::optional<uint64_t> default_hk_sysmem_bytes(uint64_t mem_total_bytes);

// The per-client GPU memory limit of the kernel in bytes, from the
// `client_limit` line of a gpu_memory sysfs file. |parse_kernel_client_limit|
// reads the file text (pure); |kernel_client_limit_bytes| reads the first
// render node that has the file. Nullopt when the file, the key or a nonzero
// value is missing (0 means no limit), which is every kernel without the file.
std::optional<uint64_t> parse_kernel_client_limit(std::string_view gpu_memory_text);
std::optional<uint64_t> kernel_client_limit_bytes();

// The heap (|heap|, or mesa's stock MemTotal/2 when nullopt) never above
// |kernel_client_limit|, rounded down to 1 MiB; nullopt keeps the stock
// heap. A limit at or above the heap, no limit, or a limit under 1 MiB
// returns |heap| unchanged. Pure; the runtime applies it in
// configure_honeykrisp_icd() after default_hk_sysmem_bytes().
std::optional<uint64_t> cap_hk_sysmem_to_kernel_limit(
    std::optional<uint64_t> heap,
    uint64_t mem_total_bytes,
    std::optional<uint64_t> kernel_client_limit);

// One line, without prefix or newline, saying that |heap_bytes| is above
// |kernel_client_limit| and naming both numbers. Empty when the heap fits,
// when the kernel sets no limit or when the heap is unknown. An explicit
// HK_SYSMEM or drirc heap_memory_percent wins over the cap above, so this
// line is what explains the allocation failure that follows. Pure; the
// runtime prints it once per process at device creation.
std::string kernel_limit_heap_warning(
    uint64_t heap_bytes,
    std::optional<uint64_t> kernel_client_limit);

// Resolve the GPU core count reported by device_info(): prefer the live active
// compute-unit count reported by the Vulkan driver
// (VK_AMD_shader_core_properties2::activeComputeUnitCount) so binned Apple
// Silicon dies report their true core count instead of the static chip-id
// table's top bin; fall back to |table_gpu_cores| when the driver reports 0
// (older Mesa without the extension, or simulated profiles). Pure.
inline size_t resolve_gpu_cores(
    uint32_t driver_shader_cores,
    size_t table_gpu_cores) {
  return driver_shader_cores > 0
      ? static_cast<size_t>(driver_shader_cores)
      : table_gpu_cores;
}

// Default GDN prefill recurrence mode (MLX_OMARCHY_GDN_RECUR32 unset): 0 keeps the chunked coopmat/hoist routes, 1 runs the per-token
// subgroup recurrence (GatedDeltaPrefillRecur32BF16) for T >= 64, 2 runs it for every T >= 2. Masked prefill takes mode 2 on every G13
// part. G16S (Apple M4 Pro) takes mode 2 for both maskless and masked prefill (receipts/2026-12-05-m4-pro-g16s-gdn-recur32.md).
// Maskless prefill takes mode 1 on G14C (Apple M2 Max, G14C B1, mesa-1 53ad9af1, 3 interleaved legs each, prefill tokens/s and
// 64-token decode digest equal to the default on every cell): Qwen3.8-2B pp512 +5.83%, pp2048 +7.04%; Qwen3.5-9B pp512 +4.22%.
// Maskless prefill takes mode 1 on G13G too (13-inch Apple M1, 4-pair ABBA on qwen35-0.8b-4bit at pf~1600: med 1032.3 vs
// 936.7 tok/s = +10.2%, identical greedy ids on all 8 legs; receipts/2026-12-11-g13g-gdn-recur32/). H392 caveat: recur32
// flipped Qwen3.5-9B tokens on this part at pf512 — model-dependent, recheck before admitting larger GDN models.
// Maskless prefill takes mode 1 on G17P too (MacBook Neo A18 Pro t8140, Borealis mesa-3f330c9770, 4-pair ABBA on
// qwen38-2b-4bit at pf~640: med 303.0 vs 290.8 tok/s = +4.18%, identical greedy ids on all 8 legs, dispatch swap
// kernel 458 -> 461 verified; receipts/2026-12-11-g17p-gdn-recur32/). Same H392 model-dependent caveat applies.
// Maskless prefill takes mode 1 on G13C too (Apple M1 Max, 4-pair
// ABBA pf482 on Qwen3.8-9B-4bit: med 345.0 vs 337.9 tok/s = +2.1%, every
// recur32 leg above every default leg, identical 32-token decode digest;
// Qwen3.5-9B digest-equal; receipts/2026-12-11-g13c-gdn-recur32/).
// The 24-core 14-inch M1 Max (m1max14) keeps mode 1: mode 2 measured +0.4%
// pf512 and +0.6% pf2048 against it on Qwen3.8-2B-4bit, ids identical in
// modes 0, 1 and 2 (receipts/2026-12-12-wFY-g13c-24core-batch-work-recur32.md).
// Maskless prefill takes mode 1 on G13S too (Apple M1 Pro 14-inch, MacLab
// m1-pro, j314s, Borealis 78d870ebcc3, kernel 7.3.0-11: 4-pair ABBA on
// Qwen3.8-2B-4bit pf512 med 559.4 vs 548.2 tok/s = +2.0%, every recur32 leg
// above every default leg, ids identical on all 8 legs and equal to the
// platform default digest; Qwen3-4B pf-neutral with identical ids; the
// H392-caveat model Qwen3.5-9B +1.2% pf with identical ids — no flip;
// receipts/2026-12-11-w8a-g13s-part-pass/).
// G13D is not admitted: unmeasured there.
// G15G is not admitted: recur32 is about 4% faster in prefill there but is not token-safe.
// Mode 2 on Qwen3.8-2B-4bit (Apple M3, m3air, wheel against wheel, 8/8 legs): pf512 +4.15%, pf2048
// +3.93%, digest equal on both prompts and on two generated ~2000-token arithmetic drills. But on
// Qwen3.5-2B-4bit mode 2 changes the 64-token digest at pf512 (0f8e3e5f -> 0c7fa036; equal at
// pf2048), and mode 1 changes the Qwen3.8-2B digest at pf512 (4efca91c -> b466b749; equal at pf2048
// and on both drills). Token parity ranks above prefill, so both modes stay opt-in. The
// arithmetic-prompt divergence of receipts/2026-12-11-g15g-m3air-audit.md did not reproduce on main
// a439cf4f8 with those drills; the audit's own prompt text was not available to rerun
// (receipts/2026-12-11-wFY-g15g-gdn-recur32.md).
// G15S mode 2 stays opt-in: maskless mode 2 measured +4.2% pf512 and +4.1% pf2048 on Qwen3.8-2B (Apple M3 Pro, 18-core),
// ids identical at pf512 (8/8 interleaved legs) but the pp2048 32-token digest diverged, so it stays opt-in under
// the same parity rule (receipts/2026-12-11-w80-g15s-m3pro-audit.md).
// G15S maskless MODE 1 is admitted (below): pf480 +6.04% (4-pair), pf2048 +8.64% (3-pair), and a
// pf512 single-leg check with the token-id digest identical to mode 0
// (receipts/2026-12-12-wFW-g15s-gdn-recur32.md).
// G16G joins the maskless mode-1 parts: Apple M4 (10-core) measured +4.6% pf512 (8/8 interleaved legs,
// ids identical) and +6.6% pf2048 on Qwen3.8-2B-4bit, digests identical at both lengths
// (receipts/2026-12-11-w80-g16g-gdn-recur32.md). Masked stays 0 (unmeasured).
// Not bit-identical to the chunked scan (subgroup reduction trees). Pure.
inline int gdn_recur32_default_mode(
    const std::string& device_name,
    bool has_mask,
    bool coopmat_gdn_disabled) {
  if (coopmat_gdn_disabled) {
    return 0;
  }
  if (device_name.find("G16S") != std::string::npos) {
    return 2;
  }
  if (has_mask && device_name.find("G13") != std::string::npos) {
    return 2;
  }
  // G16C (Apple M4 Max, m4-max-16): maskless prefill takes mode 2 —
  // Qwen3.8-2B-4bit pf512 1651.5 vs 1588.4 tok/s (+3.97%, 3-pair
  // interleaved ABBA, identical greedy ids), pf2048 +2.9%; masked
  // prefill stays 0 (unmeasured).
  // receipts/2026-12-11-w80-g16c-gdn-recur32.md
  if (!has_mask && device_name.find("G16C") != std::string::npos) {
    return 2;
  }
  // RADV NAVI33 (RX 7600, eGPU on M6): maskless prefill takes mode 2 —
  // Qwen3.8-2B-4bit pf512 725.5 vs 680.5 tok/s (+6.6%, 4-pair
  // interleaved ABBA, identical greedy ids), pf2048 +8.4% ids
  // identical; masked prefill stays 0 (unmeasured).
  // receipts/2026-12-12-w80-radv-navi33-gdn-recur32.md
  if (!has_mask && device_name.find("RADV NAVI33") != std::string::npos) {
    return 2;
  }
  // G17S (Apple M5 Pro, m5pro14): maskless prefill takes mode 2 —
  // Qwen3.8-2B-4bit pf512 724.3 vs 710.6 tok/s (+1.93%, 4-pair
  // interleaved ABBA, 16/16 ids identical), pf2048 1154.2 vs 1119.7
  // (+3.08%, 16/16 ids identical); masked prefill stays 0 (unmeasured).
  // receipts/2026-12-12-w7x-g17s-gdn-recur32.md
  if (!has_mask && device_name.find("G17S") != std::string::npos) {
    return 2;
  }
  // G15S (Apple M3 Pro): maskless prefill takes mode 1 —
  // Qwen3.8-2B-4bit pf480 1321.3 vs 1246.0 tok/s (+6.04%, 4-pair
  // interleaved ABBA, token-id digest identical on every leg),
  // pf2048 1072.6 vs 987.3 tok/s (+8.64%, 3/3 pairs, digest
  // identical); decode -0.03% (flat, same digests); masked prefill
  // stays 0 (unmeasured).
  // receipts/2026-12-12-wFW-g15s-gdn-recur32.md
  if (!has_mask && device_name.find("G15S") != std::string::npos) {
    return 1;
  }
  // RADV GFX1201 (AMD Radeon RX 9070, Mesa 26.3.1): maskless prefill takes
  // mode 1 — Qwen3.8-9B-mlx-4Bit pf2048 2095.84 vs 1932.28 tok/s median
  // (+8.46%, 4/4 interleaved ABBA pairs, min-B 2064.10 > max-A 1965.14),
  // pf512 1100.76 vs 1049.19 tok/s (+4.91%, 3/4 pairs), pf4096 2249.87 vs
  // 1990.42 (+13.03%), greedy SHA256 token digests identical across 3 prompts
  // x {pf512, pf2048} and pf4096; masked prefill stays 0 (unmeasured).
  // receipts/2026-12-13-wFW-radv-gfx1201-gdn-recur32.md
  if (!has_mask &&
      (device_name.find("RADV GFX1201") != std::string::npos ||
       device_name.find("G14C") != std::string::npos)) {
    return 2;
  }
  if (!has_mask &&
      (device_name.find("G14G") != std::string::npos ||
       device_name.find("G16G") != std::string::npos ||
       device_name.find("G13G") != std::string::npos ||
       device_name.find("G13C") != std::string::npos ||
       device_name.find("G13S") != std::string::npos ||
       device_name.find("G17P") != std::string::npos)) {
    return 1;
  }
  return 0;
}

// Preserve G16S priority and the explicit staged path on G13G, G13C and G14C.
// receipts/2026-12-21-g13g-recur8-r2/results.json, receipts/2026-12-23-g14c-recur8-r2,
// receipts/2026-12-23-g13c-recur8-r2
inline bool gdn_recur8_r2_default(
    const std::string& device_name,
    bool staged_requested) {
  return device_name.find("G16S") != std::string::npos ||
      (!staged_requested &&
       (device_name.find("G13G") != std::string::npos ||
        device_name.find("G13C") != std::string::npos ||
        device_name.find("G14C") != std::string::npos));
}

// GatedDeltaUpdate decode on the f32 A_log raw route (Qwen3.5-9B) with Hk != Hv: the parts whose
// default is the untiled prefetch kernel with native GQA (ComputeKernel::GatedDeltaDecodeBF16PfComposedGqa),
// because that route was measured bit-equal to the tiled one and faster on them (G14C and G13C:
// receipts/2026-10-18-gdn-pf-gqa; G16S, the M4 Pro: Qwen3.5-4B-MLX-4bit decode 55.27 -> 60.89 tok/s,
// identical tokens, receipts/2026-11-15-m4-pro-g16s-decode-defaults).
// Pure.
inline bool gdn_pf_gqa_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GDN_PF_GQA")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  // No-gating default (2026-11-25): the untiled prefetch kernel was
  // measured faster everywhere it ran and is bit-equal to the tiled
  // one, so every part takes it; no part measured a loss.
  return true;
}

// GatedDeltaUpdate decode on the bf16 A_log raw route: the (part, head ratio) pairs whose default is the untiled prefetch
// kernel (ComputeKernel::GatedDeltaDecodeBF16Pf); at Hk != Hv with the expansion copies. Measured faster in decode and not worse in teacher-forced NLL
// by the 2 SE rule, but not bit-equal to the tiled kernel:
//   G13C (M1 Max): ratio 2 (Qwen3.6-35B-A3B, 16 and 32 heads, about 8 percent), ratio 3 (Qwen3.8-27B, 16 and 48 heads, 5.8 percent),
//     receipts/2026-10-19-gdn-bf16a-untiled and receipts/2026-10-20-gdn-bf16a-ratio3, and equal head counts, ratio 1
//     (Qwen3.8-2B: 16 and 16 heads, about 3.3 percent with the plain prefetch kernel and 4.0 percent with the wide one), receipts/2026-10-22-gdn-wide-g13c;
//   G14C (M2 Max): ratio 3 (about 6 percent), receipts/2026-10-20-gdn-bf16a-g14c-ratio3, and equal head counts, ratio 1
//     (Qwen3.8-2B: 16 and 16 heads, about 2.8 percent with the plain prefetch kernel and 3.7 percent with the wide one, which is the default there),
//     receipts/2026-10-21-gdn-bf16a-g14c-ratio1; ratio 2 was not measured there.
// Pure.
inline bool gdn_bf16a_untiled_default(const std::string& device_name, int hk, int hv) {
  if (hk <= 0) return false;
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GDN_BF16A_UNTILED")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  // No-gating default (2026-11-25): the union of every measured
  // (part, ratio) win; no (part, ratio) pair measured a loss.
  return hv == hk || hv == 2 * hk || hv == 3 * hk;
}

// Where the default untiled prefetch kernel of gdn_bf16a_untiled_default is the wide one (ComputeKernel::GatedDeltaDecodeBF16PfWide, 32 state
// words in flight per round trip, bit-equal to the plain one): the (part, head ratio) pairs where the wide kernel was measured faster than the plain one:
//   G14C at equal head counts (Qwen3.8-2B: +3.7 percent against the tiled kernel, +2.8 with the plain one), receipts/2026-10-21-gdn-bf16a-g14c-ratio1;
//   G13C at equal head counts (Qwen3.8-2B: +4.0 percent against the tiled kernel, +3.3 with the plain one), receipts/2026-10-22-gdn-wide-g13c.
// Every other pair that takes the untiled kernel keeps the plain one. Pure.
inline bool gdn_pf_wide_default(const std::string& device_name, int hk, int hv) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GDN_PF_WIDE")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (!gdn_bf16a_untiled_default(device_name, hk, hv)) return false;
  return hv == hk;
}
// Where the fused conv + delta + norm decode step for unequal head counts and a bf16 A_log
// (GatedDeltaDecodeConvNormBF16PfGqa: Qwen3.8-9B, 27B) loads its conv taps in one burst
// (GatedDeltaDecodeConvNormBF16PfGqaBurst). In the tap loop every value load sits behind the
// `tap < km1` branch, so each load waits for the one before it. The burst build is bit-identical.
// Measured on Apple M1 Max (G13C C0): kernel -20 percent at 16 and 32 heads, -15 percent at 16 and
// 48; Qwen3.8-9B decode +1.4 percent, 24 of 24 pairs, identical tokens
// (receipts/2026-12-23-g13c-gdn-gqa-conv-burst). Other parts are not measured and keep the loop.
// Mode 2 adds the 32-word state walks (GatedDeltaDecodeConvNormBF16PfGqaBurstWide), also
// bit-identical. The step runs one workgroup per value head, so the wide walks help while every
// workgroup has a GPU core to itself and cost time once cores are shared. Measured on a 32-core
// M1 Max against mode 1: 9.7 to 13.7 percent faster at 16, 24 and 32 value heads, 9.7 to 12.4 percent
// slower at 40, 48 and 64 (receipts/2026-12-23-g13c-gdn-gqa-burst-wide).
// 0 = tap loop, 1 = burst, 2 = burst and wide walks. MLX_OMARCHY_GDN_CONV_BURST=0/1/2 overrides.
inline int gdn_conv_burst_mode(
    const std::string& device_name, uint32_t gpu_cores, uint32_t value_heads) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GDN_CONV_BURST")) {
    if (env[0] >= '0' && env[0] <= '2' && env[1] == '\0') {
      return env[0] - '0';
    }
  }
  if (device_name.find("G13C") == std::string::npos) {
    return 0;
  }
  return value_heads <= gpu_cores ? 2 : 1;  // gpu_cores is 0 when the driver does not report it
}


// The fused GatedDelta conv + delta + gated norm op (fast::gdn_conv_delta_update with the gated norm folded in, the MLX_OMARCHY_GDN_CONV_DELTA value 2)
// runs by default on the 13-inch (Apple M1, G13G) and the 14-inch (Apple M2 Max, G14C). The 13-inch 2B decode measured +0.51 percent (5 of 5 pairs faster,
// identical tokens, dispatches per token 251 to 215, 5 pairs x 128 tokens at ctx 512).
// The 14-inch (receipts/2026-11-14-g14c-gdn-conv-delta, ABBA, 128 tokens, identical tokens in every pair): Qwen3.8-2B +2.00 percent at ctx 512 and +1.22 at
// ctx 2048; Qwen3.8-9B -0.08 (flat) and -0.14 (0.03 ms per token; both flag arms slower than both default arms: a small steady loss, not noise). The 2B gain is
// larger and one rule covers both models. Re-measured 2026-11-25 (5-pair ABBA, identical ids): Qwen3.8-2B +4.35 percent at ctx 512 and +6.59 at
// ctx 2048, 5813 to 5489 dispatches over 8 decode steps on the same wheel.
// An explicit MLX_OMARCHY_GDN_CONV_DELTA value overrides this everywhere.
inline bool gdn_conv_delta_norm_default_part(const std::string& device_name) {
  // Correctness exclusion (not measured-perf): G18G's fused
  // gated-delta kernels miscompute (gdn_g18g_composed_default,
  // mesa#737), and this op dispatches one of them, so the part keeps
  // the composed route until the kernels match.
  if (device_name.find("G18G") != std::string::npos) {
    return false;
  }
  // No-gating default (2026-11-25): measured +2% on G13G/G14C 2B and
  // flat on G14C 9B; no part measured a loss, so every other part
  // defaults to the fused op.
  return true;
}

// The one resolver for the fused GatedDelta conv + delta op's mode: 0 = the stock route (the op is not called), 1 = conv + delta fused, 2 = conv + delta + gated
// norm fused. An explicit MLX_OMARCHY_GDN_CONV_DELTA value ("0", "1", "2"; anything else reads as 0) overrides the per-chip default. The C ABI
// (mlx_omarchy_gdn_conv_delta_default, eval.cpp) wraps this for the mlx-lm patch, and the op's dispatch consults it directly: both sides see the same answer.
inline int gdn_conv_delta_resolved_mode(const std::string& device_name) {
  const char* env = omarchy::env_str("MLX_OMARCHY_GDN_CONV_DELTA");
  if (env != nullptr && env[0] != '\0') {
    if (env[0] == '1' && env[1] == '\0') {
      return 1;
    }
    if (env[0] == '2' && env[1] == '\0') {
      return 2;
    }
    return 0;
  }
  return gdn_conv_delta_norm_default_part(device_name) ? 2 : 0;
}

// Coalesced-state fused GDN decode conv + delta + gated-RMSNorm kernel
// (GatedDeltaDecodeConvNormBF16Sg32: 1024 threads, 32 subgroups x 32 lanes,
// 4 Dv rows/SG via coalesced 512-byte vec4 state loads/stores).
// Measured on Apple M2 Max (G14C B1) Qwen3.8-2B (5-pair ABBA, DEFER_TOKENS=0,
// identical greedy token IDs): +11.34% solo at ctx=512 (151.32 -> 168.49 tok/s,
// 5/5 wins) and +11.38% at ctx=2048 stacked (144.17 -> 160.57 tok/s, 5/5 wins).
// Measured on Apple M1 (G13G B1) Qwen3.8-2B (DEFER_TOKENS=0, bit-exact IDs
// 4784df039da0): +3.31% solo at ctx=512 (42.13 -> 43.52 tok/s, 3/3 rounds).
// Measured on Apple M5 Pro (G17S B1) Qwen3.8-2B-mlx-4Bit (4-pair interleaved
// ABBA, DEFER_TOKENS=0, greedy): +5.4% solo at ctx=512 (163.97 -> 172.74
// tok/s medians, 4/4 pairs, identical 64-token ids 821893a2 in every pair).
// Longer-run parity: 128-token greedy ids identical on 3 of 4 prompts; the
// chess prompt flips at step ~32-77 on a max|dlogit|=0.156 near-tie (the
// same numeric class as the shipped RADV equal-head admission below,
// ~0.19): the fused kernel is bit-equal in state math but an occasional
// greedy near-tie still picks the other token, as on RADV.
// Default on G14C, G13G, G13C, G16G, G16S, G16C, G17C, and G17S equal-head (hk == hv);
// MLX_OMARCHY_GDN_COALESCED=0 disables. G17C (Apple M5 Max) is admitted
// ahead of its ABBA for the w7C verification pass (G2 dispatch).
// G16C (Apple M4 Max, MacLab V2 m4-max-16): env-forced sweep on
// Qwen3.8-2B-4bit (hk = hv = 16) gives 218.5 vs 199.2 tok/s decode
// (+9.7%), identical greedy ids (receipts/2026-12-11-g16c-gdn-coalesced.md).
// G16S (Apple M4 Pro, MacLab V2 m4pro): same env-forced sweep gives
// 204.2 vs 192.1 tok/s decode (+6.4%), identical greedy ids; GDN_DVSPLIT
// and SDPA_TRANSPOSE measured flat, SDPA_ONLINE_ROPE HD=128 regressive
// (receipts/2026-12-11-g16s-gdn-coalesced.md).
// RADV GFX1201 (RX 9070, Mesa 26.3.1) is admitted for the GQA (hk != hv)
// route: paired same-process GPU dispatch trace on Qwen3.8-9B-4bit
// (hk=16, hv=32, bf16 A_log) shows the fused conv+delta+norm family at
// 30.1 ms/96-tok gen on PfGqa -> 16.8 ms on Sg32 (-44%, 4/4 clean reps,
// identical greedy digest); +GDN_SG32_FAST stacks to 11.3 ms (-62%).
// e2e is ~+0.5% (noise-level; GPU is ~13% of wall on this CPU-bound
// hybrid under the patched mlx-lm harness this fused route requires).
// Equal-head RADV (hk == hv): measured on Qwen3.8-2B-4bit (hk = hv = 16)
// with the same paired GPU-dispatch harness: GatedDeltaDecodeConvNorm
// 116.0 us/dispatch on PfWide -> 37.8 us on Sg32Fast (-67%, GPU-busy
// 44.8 -> 34.0 ms per 6 decode steps), 128-token greedy clean on
// the history prompt; the essay prompt flips a 17.5-vs-17.5 near-tie at
// step 17 (same numeric class as the shipped GQA admission - max
// |dlogit| ~0.19, and the eager conv fold already dispatched this
// kernel unconditionally on the unpatched mlx-lm route).
// (receipts/2026-12-10-radv-gfx1201-gdn-sg32.md,
//  receipts/2026-12-11-w9s-radv-gdn-eqhead-sg32.md).
// RADV NAVI33 (RX 7600 eGPU, Mesa RADV on M6): equal-head (hk == hv)
// admitted — Qwen3.8-2B-4bit decode 60.8 vs 58.6 tok/s (+3.7%, 4-pair
// interleaved ABBA, identical greedy ids on all 8 legs); the hk != hv
// route is unmeasured there and stays gated off.
// (receipts/2026-12-12-w80-radv-navi33-gdn-coalesced.md).
inline bool gdn_conv_coalesced_default(
    const std::string& device_name, int hk, int hv) {
  return device_name.find("G14C") != std::string::npos ||
         (device_name.find("G13G") != std::string::npos ||
          (device_name.find("G13C") != std::string::npos ||
           device_name.find("G13D") != std::string::npos) ||
          device_name.find("G16G") != std::string::npos ||
          device_name.find("G16S") != std::string::npos ||
          device_name.find("G16C") != std::string::npos ||
          device_name.find("G17C") != std::string::npos ||
          device_name.find("G17S") != std::string::npos) &&
             hk == hv ||
         (device_name.find("RADV NAVI33") != std::string::npos &&
          hk == hv) ||
         device_name.find("RADV GFX1201") != std::string::npos;
}

// Coalesced-state fused GDN decode conv + delta + gated-RMSNorm for f32 A_log
// models (Qwen3.5-9B, GatedDeltaDecodeConvNormBF16Sg32). Replaces 3 dispatches
// (GdnConvDecode + GatedDeltaDecodeBF16Sg32 + RmsNormGated) with 1 dispatch
// (-48 dispatches and -48 barriers/tok on 9B).
// Default on G14C, G13G, G13C, G16G, G16S, G16C, G17C, G17S, and BMG;
// MLX_OMARCHY_GDN_COALESCED=0 disables. G17C (Apple M5 Max) is admitted
// ahead of its ABBA for the w7C verification pass (G2 dispatch).
// BMG (Arc Pro B60, ANV): measured with the Sg32Fast variant on
// Qwen3.5-9B-MLX-4bit (4-pair interleaved ABBA, identical greedy ids sha
// 394624c59cb39633 on all 8 legs): 44.97 -> 48.00 tok/s (+6.7%, 4/4 pairs).
// G16C (Apple M4 Max): measured on nvythong/Qwen3.8-9B-Distill-mlx-4Bit
// (native-GQA GDN hybrid, 16 k-heads/32 v-heads, f32 A_log, ctx~1100)
// 4-pair interleaved ABBA, identical greedy ids sha c6b125695a910261 on
// all 8 legs: 63.57 -> 65.54 tok/s (+3.1%, 4/4 pairs);
// receipts/2026-12-12-w85-g16c-gdn-coalesced-f32a.md.
// G17S (Apple M5 Pro): measured on mlx-community/Qwen3.5-9B-MLX-4bit
// (f32 A_log, ctx~512) flock-serialized 5-cycle env-forced ABBA,
// identical ids_sha256_16 71fae1dc070d91b3 on all 20 legs, zero arm
// overlap (min-B 52.45 > max-A 51.39): 51.31 -> 52.83 tok/s (+3.0%);
// receipts/2026-12-12-w7w-g17s-gdn-coalesced-f32a.md.
inline bool gdn_conv_coalesced_f32a_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G16C") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("G17S") != std::string::npos ||
      device_name.find("BMG") != std::string::npos;
}

// Fast Sg32 coalesced GDN conv + delta + gated-RMSNorm variant
// (GatedDeltaDecodeConvNormBF16Sg32Fast: hardware subgroupAdd in tree_reduce32,
// 4x vec4 s_in state burst hoisted across Q/K norm after barrier 1, and
// deferred lane-0 shared writes after all 4 s_out stores).
// Measured on Apple M2 Max (G14C B1, DEFER_TOKENS=0, identical greedy token IDs):
// Qwen3.8-2B ctx=512 +0.85% (190.79 -> 192.17 tok/s, -37.5 us/tok, 4/5 pairs),
// Qwen3.5-9B ctx=512 +0.08% (62.31 -> 62.47 tok/s, -42 us/tok, 2/3 pairs).
// Default on G14C, G13G, G13C, G16G, G16S, G16C, and G17C;
// MLX_OMARCHY_GDN_SG32_FAST=0/1 overrides. G17C (Apple M5 Max) is
// admitted ahead of its ABBA for the w7C verification pass. Pure.
// G16C: stacks +0.2% on the same 2B sweep (218.9 vs 218.5 tok/s),
// identical greedy ids (receipts/2026-12-11-g16c-gdn-coalesced.md).
// RADV GFX1201 (RX 9070): paired same-process trace with COALESCED on
// shows Sg32Fast at 11.3 ms/96-tok gen vs Sg32 15.9 ms (-29%, 4/4 clean
// reps, identical greedy digest) - stacks on the Sg32 admission above
// (receipts/2026-12-10-radv-gfx1201-gdn-sg32.md).
// BMG (Arc Pro B60, ANV): Sg32Fast runs 50.7 us/dispatch vs 74.3 us plain
// Sg32 vs 103 us for the composed conv+delta+norm chain it replaces
// (Qwen3.5-9B-4bit, n=1776; e2e +6.7% ABBA above).
inline bool gdn_conv_sg32_fast_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G16C") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos ||
      device_name.find("BMG") != std::string::npos;
}

// 4-way Dv-split GDN decode conv+delta+norm pair
// (GatedDeltaDecodeConvNormSplit4BF16Sg32Fast + GatedDeltaNormApplyBF16Sg32):
// splits each head's 128 Dv rows across 4 workgroups of 256 threads so all
// cores stay occupied at small B*Hv, where one 1024-thread workgroup per head
// idles half the GPU inside the dispatch (~126 us -> ~60 us at Hv=16 on
// G13C). Bit-identical to the fused epilogue (the norm-apply kernel replays
// the exact stride-64..1 reduction order). MLX_OMARCHY_GDN_DVSPLIT=0/1
// overrides. G17C (Apple M5 Max) is admitted ahead of its ABBA for the
// w7C verification pass — the wider part needs the split more, not less.
// G16C (Apple M4 Max) is measured regressive on Qwen3.8-2B (215.2 vs
// 218.9 tok/s stacked on coalesced+sg32fast) and is not admitted.
inline bool gdn_conv_dvsplit_default(const std::string& device_name) {
  return device_name.find("G13C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G17C") != std::string::npos;
}

// Coalesced-state standalone GDN decode kernel (GatedDeltaDecodeBF16Sg32:
// 1024 threads, 32 subgroups x 32 lanes, 4 Dv rows/SG via coalesced 512-byte
// vec4 state loads/stores, native GQA key-head indexing, f32 A_log).
// Measured on Apple M2 Max (G14C B1) Qwen3.5-9B-MLX-4bit ctx=512 (3-pair ABBA,
// DEFER_TOKENS=0, identical greedy token IDs): +5.12% (53.71 -> 56.50 tok/s,
// -0.919 ms/tok, 3/3 wins).
// Measured on Apple M1 (G13G B1) Qwen3.5-9B-MLX-4bit ctx=512 (3-pair mirrored
// ABBA): neutral on its own (~+0.7%, within pair noise); Sg32 vs Pf state
// differs <=3e-8 f32 but greedy token IDs are identical over 65-token runs.
// Enabling here is the prerequisite for gdn_conv_coalesced_f32a_default: the
// fused conv+delta+norm Sg32 kernel is bit-exact against this Sg32 delta, not
// against PfComposedGqa. G13G admission is f32-A_log only: the bf16 A_log
// raw-gates route keeps its measured kernel until separately validated.
// Default on G14C, G13G (f32 A_log), G13C, G13D, G16G, G16S, and G17C for
// native GQA decode (hk != hv); MLX_OMARCHY_GDN_DECODE_COALESCED=0
// disables. G17C (Apple M5 Max) is admitted ahead of its ABBA for the
// w7C verification pass (G2 dispatch).
// BMG G21 (Intel Arc Pro B60 eGPU, ANV/xe): Qwen3.5-9B-MLX-4bit ctx~110
// decode, 5-pair interleaved ABBA with ambient-contention leg drop
// (identical greedy token IDs on all 10 legs): +3.5% e2e (42.39 -> 43.87
// tok/s); GPU-busy profile shows GatedDeltaDecodeBF16Sg32 at 53.6us vs
// PfComposedGqa at ~72us plus the two q/k CopyGeneral dispatches skipped
// per layer. BMG admission is f32-A_log only, matching G13G scoping.
// RADV GFX1201 (RX 9070, Mesa 26.3.1): the coalesced Sg32 decode stacks
// with word_r2s4 on the same run — +6.4% over word-only (42.38 -> 45.11
// tok/s, 16-leg interleaved round-robin), identical greedy tokens
// (receipts/2026-12-10-radv-gfx1201-fast-decode).
inline bool gdn_decode_coalesced_default(
    const std::string& device_name, int hk, int hv, bool a_log_f32 = true) {
  return (device_name.find("G14C") != std::string::npos ||
          (a_log_f32 && device_name.find("G13G") != std::string::npos) ||
          (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
          device_name.find("G16G") != std::string::npos ||
          device_name.find("G16S") != std::string::npos ||
          device_name.find("G17C") != std::string::npos ||
          (a_log_f32 && device_name.find("BMG") != std::string::npos) ||
          device_name.find("RADV GFX1201") != std::string::npos) &&
      hk != hv;
}

// Low-register dedicated SwiGLU (QmmVecQ4SwigluBF16R1S8W2: ROWS_PER_SLOT=1,
// 8 subgroups, uvec2 weight loads — 2 live rows/SG across gate+up instead of 4,
// bit-identical to R2S8W2). Default on G14C, G13C, G16G, and G16S (Apple
// M1 Max 16-inch: +1.61% median on 4B ctx512, 5/5 pairs, identical
// tokens; Apple M4 Pro G16S: paired with R1S4W2Fast below).
// G13G retracted 2026-12-12: the original +0.37% 4B measurement does not
// reproduce on current main — R2S8W2 beats R1S8W2 by +2.89% decode on
// Qwen3.8-2B-4bit ctx512, 4/4 warm ABBA pairs (50.14 vs 48.74 tok/s,
// min-arm > max-base), identical greedy ids
// (receipts/2026-12-12-w99-g13g-swiglu-r1-retract.md).
// MLX_OMARCHY_SWIGLU_R1=0 disables.
inline bool qmm_swiglu_r1_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos;
}

// Shape-scoped R1 admission for G13G (Apple M1): at the R2S19 shapes
// (n % 1216 == 0, the wave-exact widths that gate the 38-col tile) the
// plain 256-thread R1S8W2 was measured ahead — Qwen3-4B-4bit ctx2048
// decode on jwm1, 20 interleaved ABBA pairs: +1.19% between arm
// medians (22.41 -> 22.67 tok/s), median per-pair delta +1.49% (14/20
// pair wins) — but the 95% CI of that median is -0.20%..+2.68% and
// includes 0 (sign test p=0.058); identical greedy ids on all 40 legs.
// The pre-registered 40-pair settle run never landed (both guard
// attempts ended SETTLE-TIMEOUT, then the bench host left the
// network), so the shape admission reverts to opt-in per the
// pre-registered rule: this part table admits nothing by default and
// MLX_OMARCHY_SWIGLU_R1=1 opts in at any wide shape
// (receipts/2026-12-23-w12-g13g-swiglu-r1-4b.md). The 2026-12-12
// device-wide retraction stands: at N=3072 G13G keeps R2S32W2Fast and
// every other width keeps its chain. Pure.
inline bool qmm_swiglu_r1_default_part(
    const std::string& /*device_name*/,
    uint32_t /*n*/) {
  return false;
}

// 128-thread (4 subgroups, 4 cols/WG) dedicated SwiGLU
// (QmmVecQ4SwigluBF16R1S4W2 / R1S4W2Fast: higher warp scheduling headroom on
// G14C and G16S than 256-thread R1S8W2/R2S8W2, bit-identical). Default on G14C
// and G16S; MLX_OMARCHY_SWIGLU_R1S4=0 restores R1S8W2 and
// MLX_OMARCHY_SWIGLU_R1=0 disables R1. Pure.
inline bool qmm_swiglu_r1s4_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G16S") != std::string::npos;
}

// 128-thread (4 subgroups, 8 cols/WG) Q4 word subgroup decode GEMV for
// single-output projections with N >= 2048 (QmmVecQ4WordSubgroupBF16R2S4W2,
// bit-identical to R2S8W2). Default on G14C, G13G, G13C, G16G, G16S and RADV
// GFX1201; MLX_OMARCHY_WORD_R2S4=0 restores geometry.word. G13C (16-inch M1 Max):
// Inkling-2-Mini-4bit decode 0.98x per token with the vocabulary head on
// R2S32W2 (qmm_lm_r2s32_default); left on R2S4W2, that head runs 25128
// workgroups and splits the token into two submissions.
// RADV GFX1201 (RX 9070, Mesa 26.3.1): Qwen3.8-9B-4bit decode ctx~110,
// 3-way interleaved round-robin (16 legs/arm) on top of the
// QMM_FAST_ONLY+SDPA_HD256_FAST stack: 40.89 -> 42.38 tok/s (+3.6%),
// identical greedy tokens (receipts/2026-12-10-radv-gfx1201-fast-decode).
// The 4-subgroup geometry beats 8 on RADV's wave64 scheduler for the
// vocab-head GEMV (~150k N). Pure.
inline bool qmm_word_r2s4_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G13C") != std::string::npos ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// Coalesced 128-bit uvec4 ResNorm epilogue with 512-thread workgroups
// (QmmVecQ4ResNormVec4BF16R2S16W2: 32 cols/WG halving ticket.done atomic
// contention + single-pass coherent sum0_v4 load held in registers across the
// RMSNorm barriers, bit-identical to fast_norm_apple.comp for 2048 and 4096).
// Default on G14C, G13G and G16G (R2S32 stays G14C-only; G13G keeps R2S16W2, which
// wins +0.30% on 4B and stacks in +8.19%/+8.23% 5/5 ABBA on 2B);
// MLX_OMARCHY_RESNORM_VEC4=0 disables; =1 opts any device (e.g. G13C for the
// BEY-05 lm_head probe) into the coalesced uvec4 ResNorm route.
inline bool qmm_resnorm_vec4_default(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_VEC4")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G16G") != std::string::npos;
}

// Width-aware overload: G14C enables ResNormVec4 R2S32W2 strictly at
// row_length == 2048 or 4096 (where the specialized D2048/D4096 kernels run
// 32/64 WGs cleanly on 38 cores), keeping D=2560 (Qwen3-4B, which would
// otherwise launch 40 WGs = 38+2 tail wave on the generic kernel) on
// geom.resnorm (QmmVecQ4ResNormBF16R2S8W2, 160 WGs: +10.01% at ctx=512, +8.34%
// at ctx=2048, bit-exact). G13C enables ResNormVec4 R2S32W2 strictly at
// row_length == 4096 (64 WGs = 2.00 full waves on 32 cores), keeping D=2560
// and D=2048 on R2S8W2VecFast. Pure.
inline bool qmm_resnorm_vec4_default(
    const std::string& device_name,
    uint32_t row_length) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_VEC4")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (device_name.find("G14C") != std::string::npos) {
    return row_length == 2048u || row_length == 4096u;
  }
  return qmm_resnorm_vec4_default(device_name) ||
      ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) && row_length == 4096u) ||
      (device_name.find("G16S") != std::string::npos &&
       (row_length == 2048u || row_length == 4096u)) ||
      (device_name.find("RADV GFX1201") != std::string::npos &&
       row_length == 4096u) ||
      (device_name.find("RTX 5060 Ti") != std::string::npos &&
       row_length == 4096u);
}

// Compile-time D2048/D4096 specialization of the 512-thread ResNormVec4
// fast-only kernel (QmmVecQ4ResNormVec4BF16R2S16W2FastD2048/D4096).
// Default on G16S; MLX_OMARCHY_RESNORM_SPEC=0/1 overrides on any part. Pure.
// RADV GFX1201 (RX 9070): admitted for the D=4096 fast-tile route - the
// only width its fast-only branch fires at (see
// qmm_radv_resnorm_d4096_fast_default_part). Paired same-process trace,
// Qwen3.8-9B-4bit: QmmVecQ4ResNormVec4BF16R2S16W2FastD4096 at 52.2 vs
// QmmVecQ4ResNormBF16R2S8W2 at 65.1 ms/96-tok gen (-20% ResNorm-family
// GPU, 4/4 clean reps, identical greedy digest). The plain R2S16W2
// tile measured -4% on the same harness - the fast tile is the win
// (receipts/2026-12-10-radv-gfx1201-resnorm-d4096.md).
inline bool qmm_resnorm_r2s16_spec_default(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_SPEC")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return device_name.find("G16S") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// RADV GFX1201 (RX 9070): fast-tile upgrade for the D=4096 ResNormVec4
// row. The 512-lane R2S16W2 fast tile is pin32-legal on RADV (the
// 1024-lane R2S32 tile is not, so the R2S32 family stays native-32 only
// per the call-site comment). Scoped to a dedicated predicate rather
// than qmm_g14c_fast_only_default_part, whose other call sites select
// fast tiles for kernels unmeasured on this part. An explicit
// MLX_OMARCHY_G14C_FAST_ONLY=0 still vetoes the fast branch here, since
// the call site ORs this predicate with that gate.
inline bool qmm_radv_resnorm_d4096_fast_default_part(
    const std::string& device_name,
    uint32_t row_length) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_G14C_FAST_ONLY")) {
    if (std::strcmp(env, "0") == 0) {
      return false;
    }
  }
  return device_name.find("RADV GFX1201") != std::string::npos &&
      row_length == 4096u;
}

// 1024-thread (32 subgroups, 64 cols/WG) coalesced uvec4 ResNormVec4
// (QmmVecQ4ResNormVec4BF16R2S32W2). Cuts N=2048 from 64 WGs (2 waves on 38
// cores) to 32 WGs (1 wave) and halves ticket.done atomic contention again.
// Default on G14C; MLX_OMARCHY_RESNORM_R2S32=0 restores R2S16W2,
// MLX_OMARCHY_RESNORM_VEC4=0 disables Vec4. =1 opts any device (the BEY-05
// G13C@2048 lm_head probe) into R2S32W2. Pure.
inline bool qmm_resnorm_r2s32_default(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_R2S32")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos;
}

// Width-aware overload: G14C pairs R2S32W2 strictly with row_length == 2048 or
// 4096; G13C pairs R2S32W2 strictly with row_length == 4096 (64 WGs = 2.00
// full waves on 32 cores). RADV GFX1201 pairs it with row_length == 4096
// under the requiredSubgroupSize=32 pin (1024 lanes <= the 32-pin bound):
// Qwen3.8-9B-4bit decode, ResNormVec4BF16R2S32W2FastD4096 162.4 vs
// R2S16W2FastD4096 ~204 ms per 4 legs, 0-ULP bit-identical
// (receipts/2026-12-10-radv-gfx1201-sg32-pin-decode.md). G13G (13-inch M1)
// pairs R2S32W2 strictly with row_length == 2560 (Qwen3-4B resnorm: 40 WGs
// replacing 80, +1.54% decode on a 20-pair interleaved ABBA, 15/20 legs up,
// identical greedy digests; the 2048 arm on Qwen3.8-2B measured neutral
// +0.13% so it stays on R2S16W2) — receipts/2026-12-15-w7y-g13g-resnorm-r2s32.md.
// Pure.
inline bool qmm_resnorm_r2s32_default(
    const std::string& device_name,
    uint32_t row_length) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_R2S32")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (device_name.find("G14C") != std::string::npos) {
    return row_length == 2048u || row_length == 4096u;
  }
  return qmm_resnorm_r2s32_default(device_name) ||
      ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) && row_length == 4096u) ||
      (device_name.find("G13G") != std::string::npos && row_length == 2560u) ||
      (device_name.find("RADV GFX1201") != std::string::npos && row_length == 4096u);
}

// G13C-gated D=4096 ResNormVec4 R2S32W2 fast-only mid-loop scale/bias variant
// (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb): uses QMM_Q4_MIDSB instead of
// QMM_W2_UPFRONT so 64-WG D=4096 wins on both qualified Mesa (53ad9af1) and
// stock shipped Mesa (1650fc1a33) without FIFO stalls. 0-ULP bit-identical.
// Default on G13C; MLX_OMARCHY_RESNORM_D4096_MIDSB=0/1 overrides. Pure.
inline bool qmm_resnorm_d4096_midsb_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D4096_MIDSB")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos);
}

// G13C-gated D=2560 ResNormVec R2S10W2 fast-only mid-loop scale/bias variant
// (QmmVecQ4ResNormBF16R2S10W2VecFast): 320 threads (10 subgroups, 20 cols/WG)
// yields 128 WGs (4.00 exact waves on 32 cores, -20% x reads & ticket atomics)
// and an exact 1-uvec4/thread zero-shmem RMSNorm epilogue for D=2560 (n_v4=320)
// with zero sv1/wv1 tail registers.
// Default on G13C, G13G, G14C, and G16S; MLX_OMARCHY_RESNORM_D2560_R2S10=0/1
// overrides. G13G (13-inch M1) measured on Qwen3-4B 4-bit decode
// DEFER_TOKENS=0 ctx=512, 5-pair interleaved ABBA on one wheel with the
// env pair (MLX_OMARCHY_RESNORM_VEC=1 + MLX_OMARCHY_RESNORM_D2560_R2S10=1)
// vs both unset: +0.32% median-of-medians (3/3 clean pairs +0.46..+1.08%
// before passive-cooling throttle cut the window; 2x8w2 vs 2x16 +1.09% on
// Qwen3.8-2B, +0.00% on Qwen3-4B), identical greedy token digests on every
// arm; receipts/2026-11-28-g13g-resnorm.md. G18G excluded: its standalone
// 2560 norm is FastRmsNormAppleBF16 (256-thread x10 tree), which the
// 320-thread x8 S10 epilogue does not reproduce bit-for-bit (1-ulp logit
// diffs at boundary elements); G18G keeps the R2S8W2Vec mirror. Pure.
inline bool qmm_resnorm_d2560_r2s10_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D2560_R2S10")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G14C") != std::string::npos ||
      device_name.find("G16S") != std::string::npos;
}

// G14C-gated 608-thread (19 subgroups, 38 cols/WG) upfront 8-load D=2560
// ResNormVec kernel (QmmVecQ4ResNormBF16R2S19W2VecUpFast): yields 68 WGs
// (fitting G14C's exact 2-wave ceiling of 68 WGs while trimming critical-path
// per-wave row work from 40 to 38 cols/WG vs R2S20; 0-ULP bit-identical).
// Default on G14C; MLX_OMARCHY_RESNORM_D2560_R2S19=0/1 overrides. Pure.
inline bool qmm_resnorm_d2560_r2s19_up_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D2560_R2S19")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos;
}

inline constexpr uint32_t qmm_resnorm_d2560_r2s19_groups(uint32_t width) {
  return (width + 37u) / 38u;
}

// G14C-gated 992-thread (31 subgroups, 62 cols/WG) 3-member plain Multi GEMV
// (QmmVecQ4MultiSubgroupBF16R2S31W2UpfrontFast3M): yields 101 WGs on Qwen3-4B
// QKV (4096+1024+1024=6144), staying inside G14C's 3-wave ceiling (<=102 WGs)
// while trimming per-wave work vs R2S32 (96 WGs x 64 cols). 0-ULP bit-identical.
// Default on G14C for total_n == 6144; MLX_OMARCHY_MULTI_3M_R2S31=0/1 overrides. Pure.
inline bool qmm_g14c_multi_3m_r2s31_default_part(
    const std::string& device_name,
    uint64_t total_n = 6144u) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3M_R2S31")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos && total_n == 6144u;
}

// G14C-gated 992-thread (31 subgroups, 62 cols/WG) D=4096 ResNormVec4 kernel
// with 512-thread 1-uvec4/thread RMSNorm epilogue (QmmVecQ4ResNormVec4BF16R2S31W2FastD4096T512):
// yields 67 WGs (fitting G14C's 2-wave ceiling <=68 WGs) and doubles epilogue
// parallelism vs the 256-thread R2S32 D=4096 path. 0-ULP bit-identical.
// Default on G14C; MLX_OMARCHY_RESNORM_D4096_R2S31=0/1 overrides. Pure.
inline bool qmm_g14c_resnorm_d4096_r2s31_t512_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D4096_R2S31")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos;
}

// Pipelined-load ResNormVec4 R2S32W2FastD4096 variant
// (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2): identical geometry and fma
// order (0-ULP by construction). RADV GFX1201 (RX 9070, Mesa 26.3.1)
// default ON: paired 16-round same-process ABBA on Qwen3.8-9B-4bit decode
// measured +2.45% wall, 8/8 interleaved pairs, identical greedy digests.
// MLX_OMARCHY_RESNORM_D4096_P2=0 restores the serial-load variant, =1 opts
// other devices in.
inline bool qmm_resnorm_d4096_p2_want(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D4096_P2")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return device_name.find("RADV GFX1201") != std::string::npos;
}

// 512-lane RMSNorm-epilogue twin of the pipelined D4096 ResNormVec4 tile
// (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3): identical QMM_W2_PIPE dot
// loop to ...D4096P2, but the QMM_RESNORM_D4096_512T epilogue reduces the
// last workgroup's RMSNorm on 512 lanes (8-term chain / 16 partials)
// instead of P2's 256 lanes (16-term chain / 8 partials), a different f32
// association order, so outputs can differ from P2 by ~1 bf16 ULP on a
// small fraction of rows (w71 review). llvmpipe executes compute at most
// 16 lanes wide, so the epilogue misexecutes there and no parity gate can
// run it; it stays on the fused_parity unverified list. Env opt-in only:
// MLX_OMARCHY_RESNORM_D4096_P3=1 opts any device in, =0 or unset keeps
// the P2 epilogue. Pure.
inline bool qmm_resnorm_d4096_p3_want(const std::string& device_name) {
  (void)device_name;
  const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D4096_P3");
  return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

// QMM_W2_PIPE twin of the 1024-lane R2S32W2 fast swiglu tile
// (QmmVecQ4SwigluBF16R2S32W2FastP2): identical geometry and fma order,
// double-buffered weight/scale/bias/x loads on the serial fast-tile loop.
// Default ON for RADV GFX1201 (RX 9070): -5.7% swiglu kernel ticks and +2.0%
// median 9B decode tok/s in the matched ABBA
// (receipts/2026-12-16-vibe-rx9070-swiglu-r2s32-p2.md).
// Falsified on G13G (13-inch Apple M1): -21.7% median 0.6B decode tok/s,
// 0/10 interleaved pairs (receipts/2026-12-23-w12-g13g-swiglu-p2-falsify.md).
// MLX_OMARCHY_SWIGLU_R2S32_P2=0 restores the serial tile, =1 opts any
// device in; unset or empty takes the part default. Pure.
inline bool qmm_swiglu_r2s32_p2_want(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S32_P2")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return device_name.find("RADV GFX1201") != std::string::npos;
}

// Pipelined-load twins of the plain-W2 (non-upfront) G13C hot tiles —
// QmmVecQ4SwigluBF16R2S19W2FastP2 and
// QmmVecQ4ResNormBF16R2S10W2VecFastP2 (QMM_W2_PIPE on the low-register
// serial fast-tile loop). Identical geometry and accumulation order;
// the fused-parity differential cases compare them array-level. Env-opt-
// in only: the 16-inch M1 Max
// G13C ABBA measured resnorm-P2 -7.5% and swiglu-P2 neutral (double-
// buffered loads cost more than the latency they hide on the low-register
// tiles), so no device takes these by default. G13G (13-inch M1)
// confirmed the swiglu-P2 loss at -1.16% median Qwen3-4B decode tok/s
// (receipts/2026-12-23-w12-g13g-swiglu-p2-falsify.md). =1 opts in,
// =0 vetoes.
inline bool qmm_swiglu_r2s19_p2_want(const std::string& device_name) {
  (void)device_name;
  const char* env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S19_P2");
  return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

inline bool qmm_resnorm_d2560_p2_want(const std::string& device_name) {
  (void)device_name;
  const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D2560_P2");
  return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

// QMM_W2_PIPE twin of the plain-W2 R2S8W2 fast word tile
// (QmmVecQ4WordSubgroupBF16R2S8W2FastP2): identical geometry and fma
// order, double-buffered weight/scale/bias/x loads on the serial
// fast-tile loop. On BMG (Arc Pro B60, ANV/xe) the decode word GEMV
// stays on the plain R2S8W2 build because qmm_fast_only_default_part
// does not list the part; the pipelined build is the only PIPE variant
// that serves those shapes. Env-opt-in only: the jw16mbp1-linux Arc Pro
// B60 matched ABBA measured the pipelined tile -1.1% decode tok/s vs
// the serial build (bit-exact), so no device takes it by default.
// MLX_OMARCHY_WORD_R2S8W2_P2=1 opts in, =0 vetoes.
inline bool qmm_word_r2s8w2_p2_want(const std::string& device_name) {
  (void)device_name;
  const char* env = omarchy::env_str("MLX_OMARCHY_WORD_R2S8W2_P2");
  return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

// QMM_W2_PIPE twin of the 256-lane serial fast tile
// (QmmVecQ4ResNormBF16R2S8W2VecFastP2): identical geometry and fma order;
// only load issue timing moves. Default ON for RADV GFX1201;
// MLX_OMARCHY_RESNORM_R2S8_P2=0 restores the serial-load variant, =1
// opts in elsewhere. Pure.
inline bool qmm_resnorm_r2s8_p2_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_R2S8_P2")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("RADV GFX1201") != std::string::npos;
}

inline constexpr uint32_t qmm_r2s31_groups(uint32_t width) {
  return (width + 61u) / 62u;
}

// G14C-gated 640-thread (20 subgroups, 40 cols/WG) upfront 8-load D=2560
// ResNormVec kernel (QmmVecQ4ResNormBF16R2S20W2VecUpFast): yields 64 WGs
// (halving x reads and ticket atomics vs R2S10 while preserving 1-wave 8-load
// coalescing and the exact 1-uvec4/thread zero-shmem RMSNorm epilogue on lanes
// 0..319). 0-ULP bit-identical. Default on G14C;
// MLX_OMARCHY_RESNORM_D2560_R2S20=0/1 overrides. Pure.
inline bool qmm_resnorm_d2560_r2s20_up_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D2560_R2S20")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos;
}

// G13C/G14C-gated 1024-thread (64 cols/WG) 3-member plain Multi GEMV
// (QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M): enabled strictly when every
// member has N % 64 == 0 and total_n % 2048 == 0 (e.g. Qwen3-4B QKV
// 4096+1024+1024=6144 at 96 WGs, halving X L1 reads vs R2S16W2 while keeping
// 4-member GDN on R2S16W2). On G14C (38 cores), restricted to total_n == 6144
// because 10240 (160 WGs = 4.21 waves on Qwen3.5-9B) regressed -0.25%.
// Default on G13C (total_n % 2048 == 0) and G14C (total_n == 6144);
// MLX_OMARCHY_MULTI_3M_R2S32=0/1 overrides. Pure.
inline bool qmm_g13c_multi_3m_r2s32_default_part(
    const std::string& device_name,
    uint64_t total_n = 6144u) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3M_R2S32")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos)) {
    // G13C 3-member default moved to R2S16W2UpfrontFast3M: clean 5-pair
    // ABBA at the 4B QKV shape has R2S16 over R2S32 10/10 pairs (tok/s
    // med 68.86 vs 67.04 ctx512, 63.21 vs 61.60 ctx2048; receipts/
    // 2026-12-04-wAQ-dec05-qkv-r4s8.md). =1 opts back in.
    return false;
  }
  if (device_name.find("G14C") != std::string::npos) {
    return total_n == 6144u;
  }
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    // RADV (RX 9070): measured on the Qwen3.8-9B-4bit full-attention
    // QKV shape (8192+1024+1024): R2S32W2UpfrontFast3M 29.7 vs
    // R2S8W2Fast3w 41.4 ms per 4 legs under the 32-pin, 0-ULP
    // (receipts/2026-12-10-radv-gfx1201-sg32-pin-decode.md).
    return total_n == 10240u;
  }
  return false;
}

// G13C-gated 256-thread (32 cols/WG) 3-member plain Multi decode kernel
// (QmmVecQ4MultiSubgroupBF16R4S8W2UpfrontFast3M): four rows per 32-lane slot
// quadruple the independent weight loads in flight per thread over the R2
// arms, which is the single-wave QKV shape's limiter (four qmm_vec.comp
// k-walk schedule, bit-exact per-row order). Screened at the 4B QKV shape
// (k=2560, 4096+1024+1024): wall 0.82-0.96x of R2S8W2Fast3w, decode profile
// receipts/2026-12-04-wAQ-dec05-qkv-r4s8.md. Opt-in only (MLX_OMARCHY_
// MULTI_3M_R4S8=1): the clean 5-pair ABBA has R2S16W2UpfrontFast3M over
// R4S8 10/10 pairs (-0.76/-0.99% tok/s), so the G13C 3-member default is
// R2S16. Pure.
inline bool qmm_g13c_multi_3m_r4s8_default_part(
    const std::string& device_name,
    uint64_t total_n = 6144u) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3M_R4S8")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name, (void)total_n;
  return false;
}

// G13C-gated 480-thread (30 cols/WG) 17-binding 4-member plain Multi decode
// kernel (QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M): strips unused
// addend/sum/outgate/view bindings and CFG for 4-member plain groups whose
// 30-col wave-column cost beats 32-col R2S16W2 on 32 cores (e.g. Qwen3.5-9B
// GDN [8192,4096,32,32]: 415 WGs = 13 waves x 30 cols = 390 vs 386 WGs = 13
// waves x 32 cols = 416, eliminating the 2-WG / 30-idle-core tail wave).
// 0-ULP bit-identical. Default on G13C; MLX_OMARCHY_MULTI_4M_R2S15=0/1 overrides.
// RADV GFX1201 (AMD Radeon RX 9070, Mesa 26.3.1, RDNA4 eGPU on aarch64):
// Qwen3.8-9B-4bit decode, 8 interleaved same-binary pairs (env =1 vs =0),
// 128-token generations: 70.43 vs 67.62 tok/s (+4.2%, 8/8 pairs), all 16
// legs the identical greedy sha (receipts/2026-12-11-radv-gfx1201-multi4m-r2s15).
// Pure.
inline bool qmm_g13c_multi_4m_r2s15_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_4M_R2S15")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// G13C-gated 512-thread (32 cols/WG) dedicated SwiGLU decode kernel
// (QmmVecQ4SwigluBF16R2S16W2Fast): enabled strictly when N is a multiple of
// 1024 (32 cols/WG x 32 cores = exact full waves with zero tail-wave cliff,
// matching Qwen3.5-9B N=12288 at 384 WGs = 12.00 waves and halving X L1 reads
// while leaving Qwen3-4B N=9728 on R2S8W2Fast). 0-ULP bit-identical.
// Default on G13C for N % 1024 == 0; MLX_OMARCHY_SWIGLU_R2S16=0/1 overrides.
// RADV GFX1201 (AMD Radeon RX 9070, Mesa 26.3.1, RDNA4 eGPU on aarch64):
// Qwen3.8-9B-4bit decode ctx~110, same-process paired GPU trace on the
// PR build: R2S16 cuts the SwiGLU GEMV ~10% GPU time vs R2S8W2Fast
// (46.0 vs 51.0 ms per 96-token gen, 4/4 clean pairs) and greedy tokens
// are bit-identical; end-to-end delta is within run noise on the stock
// mlx-lm harness (GPU share ~13% of wall)
// (receipts/2026-12-10-radv-gfx1201-swiglu-r2s16). The R2S19 sibling
// stays off: probed under the 32-pin on RADV GFX1201 it ran ~30%
// slower than R2S16 (receipts/2026-12-10-radv-gfx1201-sg32-pin-decode.md).
// Pure.
inline bool qmm_swiglu_r2s16_default_part(
    const std::string& device_name,
    uint32_t n) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos ||
          device_name.find("RADV GFX1201") != std::string::npos ||
          device_name.find("RTX 5060 Ti") != std::string::npos) && (n % 1024u) == 0u;
}

// G13C-gated 608-thread (38 cols/WG) dedicated SwiGLU decode kernel
// (QmmVecQ4SwigluBF16R2S19W2Fast): enabled strictly when N is a multiple of
// 1216 (38 cols/WG x 32 cores = exact full waves, matching Qwen3-4B N=9728 at
// 256 WGs = 8.00 waves and cutting X L1 reads 2.375x vs R2S8W2Fast).
// 0-ULP bit-identical (each column keeps its own subgroup reduction tree;
// only the per-WG column count changes). Default on G13C/G13D for
// N % 1216 == 0;
// MLX_OMARCHY_SWIGLU_R2S19=0/1 overrides.
// G18G (Apple M6, Honeykrisp sg32): admitted for N % 1216 == 0 — bit-exact,
// pooled +0.3% e2e gen tok/s across 19 packaged-ICD ABBA pairs (11/19
// positive, within cross-boot noise, non-regressing; identical greedy ids on
// every arm; receipts/2026-12-11-g18g-swiglu-r2s19).
// G13G (13-inch Apple M1, Honeykrisp sg32): admitted for N % 1216 == 0 --
// Qwen3-4B-4bit (N=9728, 256 WGs) decode, 14 interleaved same-binary
// pairs (env =1 vs =0 on wheel f466fce): median 23.99 vs 23.46 tok/s
// (+2.3%, 12/14 pairs), identical greedy ids on all 28 legs
// (receipts/2026-12-15-w7y-g13g-swiglu-r2s19).
// The wider multi-GEMV slot siblings (MULTI_R2S16, MULTI_3M_R2S31) were
// falsified on this part and stay off. Pure.
inline bool qmm_swiglu_r2s19_default_part(
    const std::string& device_name,
    uint32_t n) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S19")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos ||
          device_name.find("G13G") != std::string::npos ||
          device_name.find("G18G") != std::string::npos) && (n % 1216u) == 0u;
}

// Dedicated-swiglu R2S19W2Fast-vs-R1 preference (BEY-05: R2S19 measured
// +3.7% decode over R1S8W2 on 16-inch M1 Max at N=9728; on G13G the
// R1 default is retracted to opt-in — qmm_swiglu_r1_default_part — so
// R2S19 runs there by default). Resolved before the R1 arm like the
// R2S16 gate: an explicit
// MLX_OMARCHY_SWIGLU_R1 (anything but 0) forces R1 and suppresses
// R2S19, an explicit MLX_OMARCHY_SWIGLU_R2S19 wins otherwise, then a
// shape-scoped R1 default suppresses R2S19 unless SWIGLU_R1=0 said so
// (the G13G part table currently admits nothing — opt-in only per the
// pre-registered settle rule), else the qmm_swiglu_r2s19_default_part
// table. The caller still checks sw_wide_ok and the 608-lane workgroup
// admission. Pure.
inline bool qmm_swiglu_r2s19_want(const std::string& device_name,
                                  uint32_t n,
                                  const char* swiglu_r1_env,
                                  const char* swiglu_r2s19_env) {
  if (swiglu_r1_env != nullptr && swiglu_r1_env[0] != '\0' &&
      std::strcmp(swiglu_r1_env, "0") != 0) {
    return false;
  }
  if (swiglu_r2s19_env != nullptr && swiglu_r2s19_env[0] != '\0') {
    return std::strcmp(swiglu_r2s19_env, "0") != 0;
  }
  if (qmm_swiglu_r1_default_part(device_name, n) &&
      !(swiglu_r1_env != nullptr && swiglu_r1_env[0] != '\0' &&
        std::strcmp(swiglu_r1_env, "0") == 0)) {
    return false;
  }
  return qmm_swiglu_r2s19_default_part(device_name, n);
}

// G18G-opt-in 608-thread (38 cols/WG) sibling of the qkv 3-member multi
// decode kernel (QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w): same UPFIFO +
// MULTI_3W code path as the 256-thread R2S8W2Fast3w base, same in-slot
// per-column reduction tree, so results are 0-ULP bit-identical; only
// the per-WG column count changes (16 -> 38). Default-on for G18G
// (ragged per-member tails are bounds-guarded in the shader). Env
// MLX_OMARCHY_MULTI_3W_R2S19=0/1 overrides. Pure.
inline bool qmm_multi_3w_r2s19_default_part(
    const std::string& device_name,
    uint32_t /*total_n*/) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3W_R2S19")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G18G") != std::string::npos;
}

// 256-thread (8 cols/WG) R1 sibling of the qkv 3-member Fast3w multi
// decode kernel (QmmVecQ4MultiSubgroupBF16R1S8W2Fast3w): same UPFIFO +
// MULTI_3W code path and in-slot per-column reduction tree as the
// R2S8W2Fast3w base, so results are 0-ULP bit-identical; halves
// per-lane register state and doubles the WG grid (16 -> 8 cols/WG).
// 512-thread (32 cols/WG) software-pipelined twin of the qkv 3-member
// UpfrontFast3M multi decode kernel
// (QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontPipeFast3M): same W2_UPFRONT
// + MULTI_3M_PLAIN code path, same dot/acc fma sequence and input_sum
// order — the QMM_W2_PIPE loop only moves load issue timing so two
// iterations of DRAM requests stay in flight, 0-ULP bit-identical.
// A-b probe: env MLX_OMARCHY_MULTI_3M_PIPE=1 only, never on by
// default. Pure.
inline bool qmm_multi_3m_r2s16_pipe_default_part(
    const std::string& /*device_name*/,
    uint32_t /*total_n*/) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3M_PIPE")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return false;
}

// G14C-stream probe: env MLX_OMARCHY_MULTI_3W_R1S8=1 only, never on by
// default. Pure.
inline bool qmm_multi_3w_r1s8_default_part(
    const std::string& /*device_name*/,
    uint32_t /*total_n*/) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3W_R1S8")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return false;
}

// 128-thread (4 cols/WG) R2 sibling of the qkv 3-member Fast3w multi
// decode kernel (QmmVecQ4MultiSubgroupBF16R2S4W2Fast3w): same UPFIFO +
// MULTI_3W code path and in-slot per-column reduction tree as the
// R2S8W2Fast3w base, so results are 0-ULP bit-identical; keeps R2's
// per-lane work and doubles the WG grid (8 -> 4 cols/WG) — the
// grid-starvation probe.
// G14C-stream probe: env MLX_OMARCHY_MULTI_3W_R2S4=1 only, never on by
// default. Pure.
inline bool qmm_multi_3w_r2s4_default_part(
    const std::string& /*device_name*/,
    uint32_t /*total_n*/) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_3W_R2S4")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return false;
}

// 608-thread (38 cols/WG) sibling of the resnorm mirror epilogue
// decode kernel (QmmVecQ4ResNormBF16R2S19W2Vec): same RESNORM_VEC code
// path as the 256-thread R2S8W2Vec base, same in-slot per-column
// reduction tree, and its epilogue is hardwired lanes<256 /
// sub_lane<8 so the 256x10 norm tree mirrors FastRmsNormAppleBF16
// identically — 0-ULP bit-identical by construction. Measured neutral
// on M6 G18G (+0.2% paired, within noise), so it stays env-opt-in at
// D=2560 for tuning: MLX_OMARCHY_RESNORM_D2560_R2S19_VEC=1 (an enabled
// env value also admits other fold widths so the lavapipe parity gate can
// dispatch the sibling at the universally-admitted 2048). Pure.
inline bool qmm_resnorm_d2560_r2s19_vec_default_part(
    const std::string& /*device_name*/,
    uint32_t /*n*/) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_D2560_R2S19_VEC")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return false;
}

// RADV-wave64-exact 1024-thread (64 cols/WG) dedicated SwiGLU decode kernel
// (QmmVecQ4SwigluBF16R2S32W2Fast): 32 slots x 32 pinned lanes = 16 wave64s
// exactly, no tail-wave waste. Paired in-proc win on RX 9070: -13.4%
// kernel vs R2S16W2Fast, +1.0% e2e (receipts/
// 2026-12-10-radv-gfx1201-swiglu-r2s32). Enabled strictly when N % 64 == 0
// so the 64-col tile covers N exactly. Env MLX_OMARCHY_SWIGLU_R2S32=0/1
// overrides. Pure.
// G13G (Apple M1): admitted at n == 3072 only (Qwen3-0.6B). 16-pair
// interleaved same-binary ABBA on jwm1 (48-token legs, identical
// ids_sha256_16 72109a808ea71e26 all 32 legs): 11/16 pairs B>A,
// median 120.57 -> 122.97 tok/s (+1.99%). Same kernel is a wash on Qwen3.8-2B
// (N=6144: 5/10, ~0%) and regresses qwen35-0.8b (N=3584: 2/8, ~-2.5%),
// and the n % 1216 == 0 R2S19 arm wins earlier in the chain, so the
// G13G row is pinned to the measured shape
// (receipts/2026-12-15-w7y-g13g-swiglu-r2s32.md).
inline bool qmm_swiglu_r2s32_default_part(
    const std::string& device_name,
    uint32_t n) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SWIGLU_R2S32")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("RADV GFX1201") != std::string::npos &&
          (n % 64u) == 0u) ||
      (device_name.find("G13G") != std::string::npos && n == 3072u);
}

// 1024-thread (64 cols/WG) upfront fast-tile-only Multi GEMV probe
// (QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast): the SLOTS_PER_GROUP=32
// wave64-exact tile applied to the fused decode Multi pick.
// FALSIFIED 2026-12-11: on the Qwen3.8-2B-4bit hybrid-GDN decode groups
// (members n=[6144,16,16,2048], k=2048) the kernel writes deterministic
// garbage - layer-0 activations explode to ~3e5 then NaN and greedy
// decode degenerates to token-0 after two steps. Forcing the same
// kernel on Honeykrisp reproduces the identical wrong ids, so the
// defect is in the S32 build itself, not the RADV driver. The
// R2S16W2UpfrontFast fallback verifies clean on the same groups.
// Reachable via MLX_OMARCHY_MULTI_R2S32=1 while the shader is under
// bisect; the 2026-12-10-w7y receipt validated a group shape that does
// not reproduce the defect. G18G (Apple M6) is additionally fail-closed:
// on G18G under the env arm the kernel miscomputes in ordinary decode
// (Qwen3-4B step-1 logits diverge up to 35.3 absolute from the R2S16
// route, which is bit-identical to default), so no env or future
// admission path may arm it there. G13C is fail-closed for the same
// reason: MLX_OMARCHY_MULTI_R2S32=1 on Honeykrisp Qwen3.8-9B-4bit decode
// produces all-zero token ids from the first step. Pure.
inline bool qmm_multi_r2s32_default_part(const std::string& device_name) {
  if (device_name.find("G18G") != std::string::npos ||
      device_name.find("G13C") != std::string::npos) {
    return false;
  }
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_R2S32")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return false;
}

// G13C-gated 512-thread (32 cols/WG) large-vocab lm_head Q4 word decode kernel
// (QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1: QMM_Q4_MIDSB + QMM_WORD_BATCH1,
// dispatched for batch==1, N>=65536, K>=4096 such as Qwen3.5-9B 248320x4096).
// 0-ULP bit-identical. Default on G13C; MLX_OMARCHY_LM_R2S16_MIDSB=0/1
// overrides. Since BEY-05 G13C prefers R2S32W2 at both lm_head sites whenever
// its 1024-lane workgroup is admitted; this default stays armed there as the
// fallback for parts that cannot admit it. Pure.
inline bool qmm_lm_r2s16_midsb_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_LM_R2S16_MIDSB")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos);
}

// Workgroup-lane admission bound shared by the lm_head decode picks and
// their tests: 512 for R2S16W2FastMidsbB1, 1024 for R2S32W2. Pure.
inline bool qmm_lm_wg_fits(uint32_t lanes, uint32_t max_invocations,
                           uint32_t max_wg_x) {
  return max_invocations >= lanes && max_wg_x >= lanes;
}

// 1024-thread (32 subgroups, 64 cols/WG) Q4 word decode GEMV for large
// vocabulary lm_head (n >= 65536), at the GreedyQuantizedArgmax site and the
// non-greedy QuantizedMatmul site. Cuts 248320-vocab workgroup count from
// 15520 (R2S8W2) to 3880 for 4x better x L1 reuse and lower workgroup dispatch
// overhead. Default on G14C, G13G, G16G (+0.56% on 4B ctx512 and stacks to
// +8.19%/+8.23% 5/5 ABBA on 2B), G17C, and G13C (BEY-05: plain R2S32W2 won
// the matched disjoint 16-inch M1 Max ABBA on the greedy head, 4B@2048 +0.4% 4/5 pairs,
// 4B@512 +0.5% 3/3, 9B@2048 +0.4% 3/3, every leg bit-exact; on the non-greedy
// head it keeps Inkling-2-Mini's K=2304 vocabulary off R2S4W2).
// RADV GFX1201 (RX 9070, Mesa 26.3.1): paired same-process ABBA,
// 16 interleaved rounds toggling MLX_OMARCHY_LM_R2S32 on
// Qwen3.8-9B-4bit decode: +1.35% wall, 8/8 interleaved pairs,
// identical greedy digests - supersedes the earlier balanced
// process-per-leg ABBA (-0.7%), which prior receipts mark untrustworthy
// under clock banding.
// MLX_OMARCHY_LM_R2S32=0 restores geometry.word. Pure.
inline bool qmm_lm_r2s32_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("G13C") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// lm_head R2S32 preference, resolved before the midsb default so the midsb
// fallback is suppressed only by an R2S32 pick that is both wanted and
// workgroup-admitted: explicit MLX_OMARCHY_LM_R2S32 wins (anything but 0
// forces), else qmm_lm_r2s32_default. Both lm_head sites consult it. Pure.
inline bool qmm_lm_r2s32_want(const std::string& device_name,
                              const char* lm_r2s32_env) {
  if (lm_r2s32_env != nullptr && lm_r2s32_env[0] != '\0') {
    return std::strcmp(lm_r2s32_env, "0") != 0;
  }
  return qmm_lm_r2s32_default(device_name);
}

// lm_head R2S16W2FastMidsbB1 preference at both lm_head sites: explicit
// MLX_OMARCHY_LM_R2S16 wins; else the midsb part default stays armed
// unless the R2S32 pick is both wanted and workgroup-admitted — so
// MLX_OMARCHY_LM_R2S32=0 or a workgroup-cap-limited part falls back to
// R2S16, not geometry.word. An explicit MLX_OMARCHY_LM_R2S32=1
// suppresses midsb whether or not the workgroup is admitted. Pure.
inline bool qmm_lm_r2s16_midsb_want(const std::string& device_name,
                                    const char* lm_r2s16_env,
                                    const char* lm_r2s32_env,
                                    bool lm_r2s32_admitted) {
  if (lm_r2s16_env != nullptr && lm_r2s16_env[0] != '\0') {
    return std::strcmp(lm_r2s16_env, "0") != 0;
  }
  const bool lm_r2s32_forced = lm_r2s32_env != nullptr &&
      lm_r2s32_env[0] != '\0' && std::strcmp(lm_r2s32_env, "0") != 0;
  return !lm_r2s32_forced &&
      qmm_lm_r2s16_midsb_default_part(device_name) &&
      !(qmm_lm_r2s32_want(device_name, lm_r2s32_env) && lm_r2s32_admitted);
}

// BEY-02 G13G lm_head MIDSB screen arm: the 1024-thread (32 subgroups,
// 64 cols/WG) lowreg-word variant whose MIDSB body issues scale/bias
// loads between the xa and xb quads so xb's FMAs hide their latency
// (QmmVecQ4WordSubgroupBF16R2S32W2FastMidsbB1; 0-ULP vs the plain lowreg
// body by construction). Consulted only where the R2S32 lm_head pick is
// both wanted and workgroup-admitted. The matched G13G ABBA read out
// bit-exact and perf-neutral (+0.7% @512, -0.3% @2048;
// receipts/2026-12-31-g13g-bey02-midsb-abba.md), so it stays env-only:
// MLX_OMARCHY_LM_R2S32_MIDSB=1 arms it, =0 or unset vetoes. Pure.
inline bool qmm_lm_r2s32_midsb_want(const char* lm_r2s32_midsb_env) {
  return lm_r2s32_midsb_env != nullptr && lm_r2s32_midsb_env[0] != '\0' &&
      std::strcmp(lm_r2s32_midsb_env, "0") != 0;
}

// QmmQ4Top1 on one decode row takes the head GEMV the composed QuantizedMatmul
// picks and a top-1 pass over its bf16 logits (QmmVecQ4Top1LogitsBF16) in
// place of the fused top-1 pass 1: explicit MLX_OMARCHY_Q4_TOP1_GEMV wins
// (anything but 0 forces), else G13C: on the 16-inch M1 Max the Inkling-2-Mini
// head call took 1.155-1.169 ms against 1.392-1.414 ms, and greedy decode
// 0.985-0.986x the time per token, same tokens
// (receipts/2026-12-10-g13c-top1-gemv-head). Pure.
inline bool qmm_q4_top1_gemv_want(const std::string& device_name,
                                  const char* gemv_env) {
  if (gemv_env != nullptr && gemv_env[0] != '\0') {
    return std::strcmp(gemv_env, "0") != 0;
  }
  return device_name.find("G13C") != std::string::npos;
}

// Forced key-block size for the G13C HD=128 SdpaOnlineRope fast path
// (MLX_OMARCHY_SDPA_G13C_BLK): 2, 4, 6 or 8 selects that blocked-online-
// softmax build on any k_len; 0/unset/other keeps the default route
// (2-key below 1024 keys, 4-key at 1024+ on G13C/G14C/G18G — the
// earlier G13C BLK=8 BEY-05 pick is superseded by the 2026-12-13
// Borealis re-measurement; G13D keeps 8-key unmeasured). Pure.
inline uint32_t sdpa_g13c_blk_setting() {
  const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_G13C_BLK");
  if (env == nullptr) {
    return 0u;
  }
  const unsigned long v = std::strtoul(env, nullptr, 10);
  return (v == 2ul || v == 4ul || v == 6ul || v == 8ul)
      ? static_cast<uint32_t>(v)
      : 0u;
}

// Upfront 8-load Q4_ROWS Multi GEMV (QmmVecQ4MultiSubgroupBF16R2S8W2Upfront):
// preserves 1-wave load coalescing (2 waits) on G14C and G13G where register
// headroom sits well below the 104 half-reg cliff, while leaving G13C on the
// low-reg split-load variant. Default on G14C, G13G and G16G;
// MLX_OMARCHY_Q4_UPFRONT=0 disables. Pure.
inline bool qmm_multi_upfront_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G16G") != std::string::npos;
}

// Fused GatedDeltaUpdate on G18G (Apple M6): the fused update (non-raw
// prefill and forward) route miscomputes there. On the 2026-11-24 PAR-35
// A/B the fused path diverged from the ops reference from layer 1 prefill
// on, while the composed path was bit-identical at every layer and step;
// the chunked forward still drifts (~3e-8 f32 state) on the post-#1688
// driver, so the part composes until the fused forward matches it. The
// raw-gates decode route is admitted separately through
// gdn_g18g_decode_fused_default_part below.
// MLX_OMARCHY_GDN_G18G_FUSED=1 re-enables the fused route for
// measurement. Pure.
inline bool gdn_g18g_composed_default(const std::string& device_name) {
  if (device_name.find("G18G") == std::string::npos) {
    return false;
  }
  const char* env = omarchy::env_str("MLX_OMARCHY_GDN_G18G_FUSED");
  return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0;
}

// Borealis builds whose GDN raw-gates decode kernels are verified correct
// on G18G (mesa#737 dead for the prefetch decode family): same ten-hex
// prefix protocol as gather_qmm_sub_driver_fixed. Verified on the M6
// (2026-12-14, union+ system driver git-3f330c9770): the
// omarchy_gdn_conv_delta_tests battery passes 17/17 cases, 647
// assertions with the fused decode route engaged
// (MLX_OMARCHY_GDN_G18G_FUSED=1) — fused kernel bytes match the
// production conv + delta + norm sequence, including the f32-A_log GQA
// (16:32) Qwen4-35B geometry. The coalesced Sg32 decode family
// (GatedDeltaDecodeBF16Sg32 and the 3-in-1 Sg32 fused op) still diverges
// on this driver, so gdn_decode_coalesced_default,
// gdn_conv_coalesced_f32a_default and gdn_conv_delta_norm_default_part
// keep G18G closed. Each new driver build re-verifies before its sha
// joins the set — an unlisted or sha-less build keeps the composed
// reference (fails closed to correct output, slower).
inline bool gdn_g18g_decode_fused_driver_fixed(const std::string& driver_sha) {
  return driver_sha.rfind("6f9c4c547a", 0) == 0 ||
      driver_sha.rfind("3f330c9770", 0) == 0;
}
// Non-G18G devices take the fused route unconditionally (same answer the
// composed_default gate gives them). On G18G, MLX_OMARCHY_GDN_G18G_FUSED set
// and nonzero forces fused; set to "" or "0" forces the composed reference
// (the bisection knob, also on whitelisted drivers); unset uses the driver
// whitelist. Pure.
inline bool gdn_g18g_decode_fused_default_part(
    const std::string& device_name,
    const std::string& driver_sha) {
  if (device_name.find("G18G") == std::string::npos) {
    return true;
  }
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GDN_G18G_FUSED")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return gdn_g18g_decode_fused_driver_fixed(driver_sha);
}

// ArgMax, ArgMin and LogSumExp over a long row (8192 to 1048576 columns, the vocabulary row of a decode step): the parts whose default is the chunked
// route of MLX_OMARCHY_ARGREDUCE_CHUNKED and MLX_OMARCHY_LSE_CHUNKED (one workgroup per 4096-column chunk plus a merge dispatch). Measured on G14C
// (M2 Max, Qwen3.5-9B 4-bit decode, both on against both off, same tokens): about 3.9 percent on one boot and 3.2 percent on another,
// receipts/2026-10-23-vocab-tail-g14c. On G13C (M1 Max, Qwen3-4B 4-bit decode, ctx=512, DEFER_TOKENS=0) after online SDPA landed, chunked ArgMax
// (-0.070 ms/tok) and LogSumExp (-0.044 ms/tok) save ~0.11 ms/tok (+1.0% on top of single-submit decode, greedy ids identical;
// receipts/2026-11-26-g13c-batch-work-80000.md); G13G keeps the single-workgroup kernels. Pure.
// Cooperative 128-bit uvec4 coherent-L2 -> shmem load in the last-workgroup
// R2S8W2 ResNorm epilogue (QmmVecQ4ResNormBF16R2S8W2Vec, widths 2048/2560/4096).
// Bit-identical to QmmVecQ4ResNormBF16R2S8W2 with zero extra QMV registers.
// Default on for G13C (Apple M1 Max, Qwen3-4B 4-bit decode, DEFER_TOKENS=0:
// +1.14% / -0.118 ms/tok at ctx=512 5/5 pairs and +1.36% / -0.155 ms/tok at
// ctx=2048 3/3 pairs, 0-ULP parity and identical greedy tokens;
// receipts/2026-11-26-g13c-resnorm-vec.md) and G14C (Apple M2 Max, Qwen3-4B
// D=2560 paired with R2S10W2VecFast: +5.20% at ctx=512 and +4.59% at ctx=2048
// on top of the D=2560 ResNormVec4 skip, bit-exact greedy tokens). G13G
// (13-inch M1) ships it paired with qmm_resnorm_d2560_r2s10_default_part:
// Qwen3-4B ctx=512 +0.32% median-of-medians on a 5-pair interleaved ABBA
// (3/3 clean pairs +0.46..+1.08% before passive-cooling throttle), Qwen3.8-2B
// neutral (-0.16%), identical greedy digests on every arm;
// receipts/2026-11-28-g13g-resnorm.md.
// MLX_OMARCHY_RESNORM_VEC=1/0 overrides on any qualifying 2x8w2 part.
// RADV GFX1201 (RX 9070): at D=2560 (Qwen3-4B hidden) the Vec route
// upgrades via qmm_fast_only_default_part (already admitted) to
// QmmVecQ4ResNormBF16R2S8W2VecFast - 291.1 vs 372.6 ms kernel total and
// 41.2 vs 49.6 us median vs plain R2S8W2 on a 64-tok ctx=512 profile
// (-21.9%), identical greedy digest. The Vec4 alternatives measured
// worse: plain R2S16W2 +16% kernel (matching the -4% e2e noted on the
// D4096 route) and plain R2S32W2 only -5%
// (receipts/2026-12-10-w9d-radv-resnorm-d2560.md). Pure.
inline bool resnorm_vec_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_RESNORM_VEC")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G14C") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G18G") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// Fast-tile-only R2S8W2 Q4 decode variants (K % 512 == 0, N % 8 == 0, even
// w_base): trims unreachable slow-path fallback loops to cut SPIR-V CFG size
// and AGX register pressure (0-ULP bit-identical). Default on for G13C, G13G,
// G16S, G17C, and G18G (receipts/2026-11-29-g18g-fastdecode,
// receipts/2026-12-05-m4-pro-g16s-2x8w2-decode);
// MLX_OMARCHY_QMM_FAST_ONLY=1/0 overrides on any qualifying 2x8w2 part.
// GFX1201 (AMD Radeon RX 9070, RADV/Mesa 26.3.1, RDNA4 eGPU on aarch64):
// Qwen3.8-9B-4bit decode ctx~110, env-forced A/B, identical greedy tokens:
// +5.7% (36.48 -> 38.55 tok/s median, 3-pair interleaved ABBA, every leg
// above base median); the trimmed CFG is worth more under ACO than the
// fallback loop's absence on AGX. The gate matches "RADV GFX1201":
// Mesa RADV embeds the gfx arch token in deviceName
// (VK_DRIVER_ID_MESA_RADV); AMDVLK and the proprietary driver do not,
// so the name token alone scopes the default to the measured driver.
// Pure.
inline bool qmm_fast_only_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_FAST_ONLY")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("G18G") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos ||
      device_name.find("RTX 5060 Ti") != std::string::npos;
}

// Fast-tile-only upfront Q4 decode variants for Apple M2 Max (G14C), Apple
// M1 (G13G), Apple M4 (G16G, #1448), and Apple M6 (G18G,
// receipts/2026-11-29-g18g-fastdecode): trims
// unreachable slow-path fallback loops and uses uniform
// sb_delta across Word R2S4W2, lm_head R2S32W2, Multi R2S8W2Upfront, SwiGLU
// R1S4W2, and ResNormVec4 R2S32W2 (0-ULP bit-identical).
// Measured on Apple M2 Max (G14C B1, DEFER_TOKENS=0, identical greedy digests):
// Qwen3.8-2B ctx=512 +1.50% (191.17 -> 194.14 tok/s, -80.1 us/tok, 5/5),
// Qwen3.5-9B ctx=512 +0.60% (62.34 -> 62.76 tok/s, -106.3 us/tok, 3/3).
// G13C (Apple M1 Max, BEY-05): disjoint 16-inch M1 Max ABBA, wheel 5ec87ad0,
// kernel 7.3.0-2-20261110.1-lab-ARCH, ids bit-exact every leg —
// Qwen3-4B ctx=2048 +0.9% on the bench anchor (98.94/99.08 ->
// 99.82/100.00 tok/s, 2/2 pairs), Qwen3.5-9B ctx=2048 +1.15%
// (52.88 -> 53.49 med, 6/6 legs), Qwen3-4B ctx=512 +0.5% within
// noise (no regression).
// RADV GFX1201 (AMD Radeon RX 9070 eGPU, Borealis/Asahi host):
// receipts/2026-12-21-rx9070-g14c-fast-only — matched ABBA
// (A=env veto, B=env arm, order A B B A B A A B) on Qwen3.8-9B-4Bit
// ctx=2048, 128 decode tokens/leg: B median 15.33 ms/tok vs A 16.85
// (-1.52 ms/tok, ~9% decode), all four B legs below all four A legs,
// greedy toksha ff9d5199fe03c001 identical on every leg.
// Default on G14C, G13G, G13C, G16G, G16S, G17C, G18G, RTX 5060 Ti,
// and RADV GFX1201; MLX_OMARCHY_G14C_FAST_ONLY=0/1 overrides. Pure.
inline bool qmm_g14c_fast_only_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_G14C_FAST_ONLY")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G13C") != std::string::npos ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("G18G") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos ||
      device_name.find("RTX 5060 Ti") != std::string::npos;
}

// 512-thread upfront fast-tile-only Multi GEMV (R2S16W2, 32 cols/WG) for Apple
// M2 Max (G14C): halves QKV preamble launches while keeping 64 half-regs and
// 1024-thread occupancy (0-ULP bit-identical). Measured on Apple M2 Max
// (G14C B1, DEFER_TOKENS=0): Qwen3.8-2B ctx=512 +0.22% (210.14 -> 210.43 tok/s,
// 4/5, identical greedy digest). Measured on Apple M1 Max (G13C C0,
// DEFER_TOKENS=0) vs the R2S8W2Fast3w default: Qwen3-4B ctx=512 +0.80%
// (105.78 -> 106.63 tok/s, 5-pair ABBA, 10/10 leg separation) and ctx=2048
// +0.60% (93.60 -> 94.16 tok/s), all legs greedy-identical. Default on
// G14C and G13C; MLX_OMARCHY_MULTI_R2S16=0/1 overrides. RADV GFX1201:
// the 512-lane R2S16W2UpfrontFast tile needs no pin and the nested
// 3-member trim selects R2S32W2UpfrontFast3M under the 32-pin
// (receipts/2026-12-10-radv-gfx1201-sg32-pin-decode.md). Pure.
inline bool qmm_g14c_multi_r2s16_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MULTI_R2S16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos ||
         (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
         device_name.find("RADV GFX1201") != std::string::npos ||
         device_name.find("RTX 5060 Ti") != std::string::npos;
}

// Width-aware overload for the QKV multi-weight group's reduction width k.
// RTX 5060 Ti: the 2026-12-11 combo admitted R2S16 on a K=4096 model
// (Qwen3.8-9B) without isolating it. Isolated A/B on one binary, 12
// interleaved legs per cell after a warm leg, every pair and every leg
// separated, full float32 logprob vector identical at all 128 decode steps:
//   K=2048 (Qwen3.5-2B)  generic R2S8W2 3w tile ahead by +1.29% ctx512, +0.75% ctx2048
//   K=2560 (Qwen3-4B)    generic tile ahead by +1.61% ctx512, +1.54% ctx2048
//   K=4096 (Qwen3.8-9B)  R2S16 ahead: the generic tile is 1.49% slower ctx512, 4.87% slower ctx2048
// (receipts/2026-12-18-rtx5060ti-multi-r2s16-k-gate). Only the two measured
// widths move to the generic tile; every other width, and an unknown one
// (k == 0), keeps R2S16 as before. The kernel-level time of the QKV launch
// differs by far less than the end-to-end gap, so the mechanism is not
// established; the rule is a measured shape table, not a model. The env
// override wins in both directions and every other part ignores k. Pure.
inline bool qmm_g14c_multi_r2s16_default_part(const std::string& device_name, uint32_t k) {
  if (omarchy::env_str("MLX_OMARCHY_MULTI_R2S16") != nullptr) {
    return qmm_g14c_multi_r2s16_default_part(device_name);
  }
  if (device_name.find("RTX 5060 Ti") != std::string::npos && (k == 2048u || k == 2560u)) {
    return false;
  }
  return qmm_g14c_multi_r2s16_default_part(device_name);
}

// HD=128 SdpaOnlineRope fast path (parallel Phase-A sg 2..3 RoPE
// trig + 2-barrier subgroupShuffleDown K pack via disjoint s_q[128] + preloaded
// epilogue with single 1/denom). Bit-identical (0 ULP) to the default HD=128
// kernel. Default on for G13C (Apple M1 Max, Qwen3-4B 4-bit decode,
// DEFER_TOKENS=0: #1055 +1.27% / -0.132 ms/tok + #1059 +0.39% / -0.039 ms/tok
// 5/5 pairs at ctx=512 and +0.36% / -0.040 ms/tok 3/3 pairs at ctx=2048),
// G18G (Apple M6, receipts/2026-11-29-g18g-fastdecode),
// G14C (Apple M2 Max, Qwen3-4B ctx=512 +1.42% over
// Split-K with sdpa_split_min_keys=768, bit-exact).
// MLX_OMARCHY_SDPA_G13C_FAST=1/0 overrides on any part. Pure.
//
// RADV GFX1201 (RX 9070): default-on only when k_len >= 1024 (matches
// sdpa_g13c_default_blk long-context split; receipts/2026-12-19-rx9070-sdpa-
// g13c-fast-k-len-scope-evidence.md). Qwen3-4B BLK=2 G13C: +4.29%/+0.51%
// prefill/decode at ctx=1341 with
// bit-exact greedy digests, receipts/2026-12-19-rx9070-rdna4-sdpa-g13c-rope-sg128.md).
// Below 1024 keys, default stays off: Qwen3.8-9B ctx~128 e2e ABBA −0.45% with
// the same lever forced on (receipts/2026-12-18-wg3-radv-gfx1201-coreglass-p0.md).
// Dispatch passes live k_len into sdpa_g13c_fast_default_part(name, k_len); the
// single-argument probe keeps GFX1201 false for capsim. RoPE Sg128 default-on
// on GFX1201 is unchanged (same rdna4 receipt).
//
// Excluded on G13G (Apple M1): the 0-ULP claim was falsified there by the
// AN-4 bisect — #1104 (b4765af4) flipped greedy decode output vs its parent
// on a real prompt (vocab-tail near-tie), and MLX_OMARCHY_SDPA_G13C_FAST=0
// alone restores correct tokens on the broken wheel
// (receipts/2026-11-29-an4-g13g-bisect.md).
inline bool sdpa_g13c_fast_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_G13C_FAST")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    return false;
  }
  return (device_name.find("G13C") != std::string::npos ||
          device_name.find("G13D") != std::string::npos) ||
      device_name.find("G14C") != std::string::npos ||
      device_name.find("G18G") != std::string::npos;
}

inline bool sdpa_g13c_fast_default_part(
    const std::string& device_name, uint32_t k_len) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_G13C_FAST")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    return k_len >= 1024u;
  }
  return sdpa_g13c_fast_default_part(device_name);
}

// Default key-unroll block size (2, 4, or 8) for the G13C HD=128
// SdpaOnlineRope kernel when MLX_OMARCHY_SDPA_G13C_BLK is unset.
// - Below 1024 keys, every part uses BLK=2 (SdpaDecodeOnlineRopeSg32BF16Hd128G13C).
// - At k_len >= 1024:
//   - G13D keeps BLK=8 (unmeasured against BEY-05).
//   - RADV GFX1201 (RX 9070, RDNA4) keeps BLK=2: Coreglass xray at ctx=1341
//     shows clock-normalized SDPA time rising monotonically with block size
//     (BLK=2 132.01 ms / 0.610x QmmRes < BLK=4 155.03 ms / 0.681x < BLK=6
//     161.39 ms / 0.725x < BLK=8 164.11 ms / 0.731x < base 169.65 ms / 0.748x),
//     and P-core-pinned interleaved ABBA gives BLK=2 +5.80% decode over base
//     (+6.90% over BLK=4, 4/4 rounds) while matching the unfused greedy digest.
//   - All other sdpa_g13c parts take BLK=4 at k_len >= 1024 (BEY-05).
// Pure.
inline uint32_t sdpa_g13c_default_blk(
    const std::string& device_name, uint32_t k_len) {
  if (k_len < 1024u) {
    return 2u;
  }
  if (device_name.find("G13D") != std::string::npos) {
    return 8u;
  }
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    return 2u;
  }
  return 4u;
}

// G14C-gated HD=256 non-split SdpaOnlineRope fast path (parallel Phase-A
// sg 16..19 RoPE trig + 2-barrier subgroupShuffleDown K pack via disjoint
// s_q[256] + single 1/denom epilogue). Bit-identical (0 ULP) to the default
// HD=256 kernel. Default on for G14C, G16S, and G18G
// (receipts/2026-11-29-g18g-fastdecode,
// receipts/2026-12-05-m4-pro-g16s-d2560-resnorm-hd256-online-rope);
// MLX_OMARCHY_SDPA_HD256_FAST=0/1 overrides on any part.
// GFX1201 (AMD Radeon RX 9070, RADV/Mesa 26.3.1, RDNA4 eGPU on aarch64):
// Qwen3.8-9B-4bit decode ctx~110 measured in combination with
// QMM_FAST_ONLY (identical greedy tokens): 36.48 -> 40.2 tok/s median
// (+10.2%, 3-pair interleaved ABBA) vs +5.7% for QMM_FAST_ONLY alone.
// "RADV GFX1201" scopes the default to the measured RADV driver; see
// qmm_fast_only_default_part.
// Pure.
inline bool sdpa_g14c_hd256_fast_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_HD256_FAST")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G18G") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// Composition-exact fused rope+SDPA HD=256 outgate kernel
// (SdpaDecodeNativeRopeOutgateBF16Hd256): selects the
// fast_rope_norm.comp + sdpa_decode_native.comp arithmetic-matched fused
// variant over the online-softmax one. Default on strictly where the
// bit-exact fused triple is measured; MLX_OMARCHY_SDPA_NATIVE_ROPE=0/1
// overrides. Pure.
// Shared-array bound of SdpaDecodeNativeRopeOutgateBF16Hd256
// (kStreamKeys in sdpa_decode_native_rope.comp): the dispatch admits
// matrix_k = k_len up to this, so the fold cap must never exceed it.
inline constexpr uint32_t kSdpaNativeRopeHd256MaxKeys = 7168u;

inline bool sdpa_native_rope_hd256_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_NATIVE_ROPE")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("RADV GFX1201") != std::string::npos;
}

// G14C-gated fused GatherDequantBF16 + FastRmsNormAppleBF16 prologue (1 WG,
// 256 threads; eliminates 1 serial CDM barrier + 1-WG gather on token 0).
// Bit-identical to the composed sequence. Default on strictly for G14C;
// MLX_OMARCHY_PROLOGUE_NORM=0/1 overrides on any part. Pure.
inline bool prologue_norm_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_PROLOGUE_NORM")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  // G13G added per M1D-2/BEY-03: the 13-inch 5-pair ABBA (Qwen3.8-2B 4-bit
  // decode) measured the fused prologue at +2.66 percent median (5/5 legs
  // above the default arm's median), 4-bit neutral (-0.38 percent), greedy
  // ids bit-identical across all arms.
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G18G") != std::string::npos;
}

inline bool vocab_tail_chunked_default(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_VOCAB_TAIL_CHUNKED")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  // No-gating default (2026-11-26): on everywhere except G13G, which takes
  // the bit-identical lane-split route instead (lse_lanes_default).
  return device_name.find("G13G") == std::string::npos;
}

// Narrowest row whose LogSumExp and ArgMax leave the single-workgroup
// kernel on G13G by default. On short rows the extra dispatches cost more
// than they save: the two routes measured 20 and 37 percent slower at 8192
// columns, 31 and 33 percent faster at 32000
// (receipts/2026-12-23-g13g-vocab-tail-lanes).
inline constexpr size_t kG13GVocabTailMinRow = 32000;

// Chunked ArgMax/ArgMin over a long row. The index equals the
// single-workgroup kernel's for every input, so only speed decides: on for
// every part, on G13G from kG13GVocabTailMinRow columns.
// MLX_OMARCHY_VOCAB_TAIL_CHUNKED=0/1 overrides. Pure.
inline bool argreduce_chunked_default(
    const std::string& device_name, size_t row_length) {
  if (omarchy::env_str("MLX_OMARCHY_VOCAB_TAIL_CHUNKED") != nullptr) {
    return vocab_tail_chunked_default(device_name);
  }
  return device_name.find("G13G") == std::string::npos ||
      row_length >= kG13GVocabTailMinRow;
}

// Lane-split LogSumExp over a long row (logsumexp_lanes.comp): the 256
// float32 chains of the single-workgroup kernel, each in its original
// order, spread over 8 workgroups. Bit-identical to that kernel, unlike
// the chunked route, which re-associates the sum. Default on G13G from
// kG13GVocabTailMinRow columns; MLX_OMARCHY_LSE_LANES=0/1 overrides on any
// part. Pure.
inline bool lse_lanes_default(
    const std::string& device_name, size_t row_length) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_LSE_LANES")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G13G") != std::string::npos &&
      row_length >= kG13GVocabTailMinRow;
}

// Wave scheduling (MLX_OMARCHY_WAVE_SCHED unset): the parts where the
// encoder records each batch in earliest-wave order by default. G16S (Apple
// M4 Pro): with aurora-silicon/mesa#353 and #343, Qwen3-8B decode +1.4%
// (wave) and +2.7% (both), tokens identical
// (receipts/2026-11-15-m4-pro-wave-sched). G14C (Apple M2 Max): Qwen3-4B-4bit
// decode three paired runs, wave off vs on, identical ids every arm; step logprob
// gate (gdn_logits.py, 32 steps) max |dlogprob|=0; Qwen3.8-2B flat decode,
// same logprob gate (receipts/2026-11-18-g14c-wave-sched-default).
// MLX_OMARCHY_WAVE_SCHED=1 or =0 overrides on any part.
inline bool wave_sched_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_WAVE_SCHED")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  // G16S and measured G14C default on; G17C (Apple M5 Max, Borealis):
  // Qwen3.8-2B decode wave off vs on 38.76 -> 40.23 tok/s (+3.8%), ids
  // digest identical (w7C M5-04, receipts/2026-11-23-*).
  (void)device_name;
  // No-gating default (2026-11-25): earliest-wave ordering measured
  // faster on every part it ran on (G16S +1.4%, G14C flat/identical,
  // G17C +3.8%) with identical tokens; no part measured a loss.
  return true;
}

// Two-pass block count for the fused f16 decode SDPA kernel (0 = one pass).
// The schedule native Metal uses on the M1 Max: 64 blocks at 1024 keys, 128 above.
inline uint32_t sdpa_decode_f16_two_pass_blocks(uint32_t keys) {
  return keys > 1024u ? 128u : (keys == 1024u ? 64u : 0u);
}

// Fused KVarN K4V2 decode SDPA (sdpa_decode_kvarn_k4v2.comp) workgroup
// admission for a SUBGROUPS=sg build: sg*32 lanes, sg*131*4 bytes of
// shared memory (s_max + s_sum + s_o floats). The shader pins
// requiredSubgroupSize = 32, so on a device whose native subgroup size
// is not 32 the pin is legal only while the workgroup fits the driver's
// admitted bound (VUID-02757). Returns sg when the variant fits, 0
// otherwise. Pure.
//
// llvmpipe is refused outright: it advertises subgroupSize 32 (under
// LP_NATIVE_VECTOR_WIDTH=1024) but its subgroup reductions cover only
// the aligned 16-lane half of each subgroup - subgroupAdd(float(lane))
// reads 120/376 instead of 496 on Mesa 22.3.6 and 25.2.8 - so the
// per-key dot reductions mix half-scores and the kernel returns
// silently wrong results. The refusal keys on the runtime device's
// own report: a simulated profile stands in for another device, so
// its inherited llvmpipe name must not refuse.
inline uint32_t kvarn_sdpa_sg_fit_part(
    const CapabilityReport& caps,
    uint32_t sg) {
  const uint32_t threads = sg * 32u;
  const bool admitted =
      (caps.simulated ||
       caps.device_name.find("llvmpipe") == std::string::npos) &&
      (caps.subgroup_size == 32u ||
       caps.subgroup_size_32_admitted_max_wg >= threads);
  return admitted && caps.max_compute_work_group_invocations >= threads &&
          caps.max_compute_work_group_size[0] >= threads &&
          caps.max_compute_shared_memory_size >= sg * 131u * 4u
      ? sg
      : 0u;
}

// The fused f16 decode SDPA kernel (sdpa_decode_native*.comp) uses no cooperative matrix, but its gate has always required one,
// and the M1/M2 parts keep that gate until their own numbers exist. On G16S (Apple M4 Pro, Borealis, no cooperative matrix) the
// gate is 32-wide subgroups with basic, arithmetic and shuffle operations, a 1024-lane workgroup and the shared stream; there the
// fused kernel measured 586 -> 177 microseconds per call at 1100 keys and 1872 -> 308 at 4096 keys against the three-dispatch
// composition (16 query / 8 kv heads, width 128). G15S (Apple M3 Pro, Borealis, no cooperative matrix) takes the fused kernel only
// in its one-pass range (below 1024 keys) and stays on the composition from 1024 keys up because two-pass pass 1 packs each block's
// unnormalized weighted value sum in f16 and can overflow to inf on finite inputs.
inline bool sdpa_decode_f16_without_coopmat_part(
    const std::string& device_name,
    uint32_t keys) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_F16_NO_COOPMAT")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  // No-gating default (2026-11-25): the fused kernel is on at every
  // length only on G16S, which measured clean at 4096 keys; every
  // other part keeps the one-pass range because two-pass pass 1
  // packs unnormalized weighted value sums in f16 and can overflow
  // to inf on finite inputs past 1024 keys (first measured on G15S).
  if (device_name.find("G16S") != std::string::npos) {
    return true;
  }
  return sdpa_decode_f16_two_pass_blocks(keys) == 0u;
}

// Fused one-pass bf16 decode SDPA (SdpaDecodeNativeBF16Hd* and the
// rows/batch variants routed through decode_bf16_ready): the parts
// where the arm's bitwise-identity contract with the f32-score
// composition holds. Re-qualified on G17C (Apple M5 Max B1) 2026-12-02:
// the first capsim m5-g17c run's ~1.3e3-word differ traced to two causes
// - the composed q_len>1 route falls back to the bf16-intermediate chain
// where cooperative_matrix_f32_8 is absent (the driver advertised the
// fp32 8x8x8 row meanwhile, so the composed arms match again), and one
// fp-contraction tie the explicit fma() accumulators now pin
// (w7Z/sdpa-bf16-g17c-bisect variant A). The rows route is additionally
// gated on the composed-f32-chain condition in eval_gpu.
// MLX_OMARCHY_SDPA_BF16_FUSED_PART=1 forces the arm on for
// re-qualification; 0 forces the composition.
// Pure.
inline bool sdpa_decode_bf16_fused_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_BF16_FUSED_PART")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return true;
}

// Two-pass bf16 4-bit/group-64 prefill (MLX_OMARCHY_QMM_BF16W unset): the parts where a transposed quantized_matmul with enough
// rows (qmm_bf16w_rows_ok) dequantizes the weight to bf16 once (the affine Dequant kernel) and contracts it with the dense bf16
// matmul, instead of dequantizing to float32 tiles inside the cooperative-matrix qmm kernel. Rounding the weight to bf16 before the
// product is what the Metal backend does (its quantized loader stores T tiles for the MMA).
//   G16S (Apple M4 Pro, cooperative-matrix driver), Qwen3-8B-4bit prefill: receipts/2026-11-15-m4-pro-g16s-qmm-bf16w.
// Pure.
inline bool qmm_bf16w_default_part(const CapabilityReport& caps) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_BF16W")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  // Measured exception table (PAR-92): on G13C (Apple M1 Max), G14C
  // (Apple M2 Max) and G13G (13-inch Apple M1), the single-kernel 128-row
  // SG8 K=64 coalesced-W coopmat route beats the two-pass dequant+matmul
  // path on 4B/9B prefill512 while keeping fp32 weight dequantization and
  // zero temporary dequant buffers. G13G measured: 4B 210.27 vs 98.00
  // tok/s (2.15x), 9B 101.64 vs 49.52 (2.05x), token ids identical
  // (5-pair ABBA on main 1f854b9b85, PR #935). G16S stays on the
  // two-pass route its receipt was produced through.
  const std::string& device_name = caps.device_name;
  if (device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G14C") != std::string::npos) {
    return false;
  }
  if (device_name.find("G16S") != std::string::npos) {
    return true;
  }
  // Capability default for unlisted parts (DEC-17): a part that can
  // dispatch a single-kernel coopmat qmm prefill route prefers it,
  // because that route is the measured winner on every part that has
  // one. A single-kernel route exists for the fp32 8x8x8 shape
  // (QmmPrefillCoopmat*), the bf16 8x16x16 XMX shape Intel ANV parts
  // advertise (QmmPrefillIntelBF16), and the f16 16x16x16 shape NVIDIA
  // advertises (the CMAT16 builds) - the booleans and the verbatim
  // shape list cover all three. A part with none of them gets the
  // two-pass route, which is inert anyway: the bf16w gate above also
  // requires the fp32 coopmat route to be reachable.
  return !(caps.cooperative_matrix_f32_8 || caps.cooperative_matrix_bf16 ||
           omarchy::cooperative_matrix_advertises(
               caps.cooperative_matrix_shapes,
               omarchy::qmm_prefill_coopmat_shape_f16x16()));
}

// Batched-only bf16w admission (batch > 1 calls): parts whose single-kernel
// coopmat route wins at B=1 but loses when the batch folds into the shader
// b loop - each workgroup re-walks the shared weight tile per batch
// (w7W: G16G B=4 ~9.3 ms vs ~0.43 ms per WG, Qwen3.8-2B-4bit). On G16G
// (Apple M4 base) the two-pass route sends the batch through the dense
// bf16 matmul instead: matched ABBA on m4base14 pf2048/gen4 B=4 9.1 s vs
// 11.2 s wall (-19%), B=1 unchanged on the coopmat route, greedy token
// digests identical (receipts/2026-12-12-w99-g16g-bf16w-batch4.md).
// G17S (Apple M5 Pro, m5pro14): same shape, smaller margin - matched
// ABBA on main +2041b25, B=4 pf2048/gen4: bf16w beats the coopmat route
// and B=1 mildly prefers coopmat, so it joins the batched-only table
// (receipts/2026-12-12-w99-g17s-bf16w-batch4.md).
// The unbatched capability default above still governs batch == 1 calls.
inline bool qmm_bf16w_batch_part(const std::string& device_name) {
  return device_name.find("G16G") != std::string::npos ||
         device_name.find("G17S") != std::string::npos;
}

// Intel-shaped bf16 cooperative-matrix prefill (MLX_OMARCHY_QMM_INTEL
// unset): QmmPrefillIntelBF16 (the 8x16x16
// bf16 x bf16 -> f32 subgroup shape) replaces the FMA route by
// default on the Intel Arc parts it was measured on; env=0 switches
// off, env=1 opts an unmeasured part in. Only a device advertising
// that exact shape can dispatch the kernel at all, so a wider
// default cannot reroute anything that lacks it.
//   BMG G21 (Intel Arc Pro B60 eGPU, ANV/xe driver), Qwen3-4B-4bit
//   prefill on the 16-inch M1 Max: kernel time 1649.6 -> ~770 ms (2.10x); quiet-host
//   5-pair ABBA wall +54% pp512, +94% pp2048, 5/5, PRED_SHA identical
//   (PAR-28, PR #836).
//   The same switch also admits QmmPrefillIntelF16, the f16-operand
//   twin serving f16-activation models through the advertised
//   8x16x16 f16 x f16 -> f32 shape (the FMA route otherwise).
// Apple and NVIDIA parts keep the shipped default. Pure.
inline bool qmm_intel_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_INTEL")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  // No-gating default (2026-11-25): any part that advertises the
  // 8x16x16 bf16 cooperative-matrix shape takes the kernel; the
  // shape/subgroup probe at the call site confines dispatch, and no
  // part measured a loss from the route.
  return true;
}

inline uint32_t qmm_intel_f16_tile_rows(
    const CapabilityReport& caps, uint32_t rows) {
  const bool arc_pro_b60_anv = caps.vendor_id == 0x8086u &&
      caps.device_id == 0xe211u &&
      caps.driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
  return arc_pro_b60_anv && rows >= 64u && rows % 32u == 0u ? 32u : 16u;
}

// Streaming int8 GEMV (int8_matmul_gemv_i8.comp) rows==1 default rule.
// BMG G21 (Intel Arc Pro B60 eGPU, ANV/xe driver): kernel-marginal
// ~224 GB/s vs the 16x16 coopmat tile's ~135 GB/s at matrix_m==1 (the
// tile spends 15 of 16 rows on padding), bit-identical bf16 stores -
// each lane's int32 group sums fold into f32 in the same ascending
// group order the tiled and coop kernels emit (k-sweep receipts on
// the Arc Pro B60 eGPU, 2026-12-09).
// MLX_OMARCHY_INT8_GEMV_I8=0 switches off; =1 opts an unmeasured part
// in. The call-site gate still confines dispatch to matrix_m==1,
// group==64, subgroup 32, and 16-byte aligned offsets.
inline bool int8_gemv_i8_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_INT8_GEMV_I8")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("BMG") != std::string::npos;
}

// Short-pass GEMV (MLX_OMARCHY_QMV_SMALL_T) default row cap per part.
// G16S/G13C: 8 (measured ~3x at M=2..4 vs the coopmat tile). G13G: 8 —
// the short-pass GEMV beat the shipped routes at every measured row
// count on jwm1: +15..28% at M=4 vs the small-row chain, +4..20% at M=8
// vs the coopmat tile, each row bit-identical. G14C (M2): 8 — same
// sweep shape: +10..56% at M=8, ~+7% median at M<=4, bit-identical
// (receipts/2026-11-24-qmv-small-t-g13g.md). M=16 keeps the tile;
// M=5..7 ride the same single batch-8 dispatch M=8 wins with.
inline int qmv_small_t_default_part(const std::string& device_name) {
  // No-gating default (2026-11-25): the batch-8 short-pass dispatch
  // measured faster at M=2..8 on every part it ran on (G16S/G13C
  // long-standing, G13G/G14C 2026-11-24) with bit-identical rows; no
  // part measured a loss, so every part gets the same cap.
  (void)device_name;
  return 8;
}

// gather_qmm_sub.comp subgroup routes — affine (bits 4/2, group 64/128)
// and 3-bit (group 64) — share one kernel template: a 256-lane workgroup
// whose subgroup-uniform SSBO reads (SCALE_WORD/BIAS_WORD) returned 0
// from lanes 128-255 under the mesa#737 uniform-load defect. The defect
// is gone on Borealis 26.3.0-devel git-6f9c4c547a (aurora post-#1688):
// measured end-to-end on the M6, Qwen1.5-MoE-A2.7B 4-bit decode —
// ~82 reps x 16 tokens, greedy ids identical to the scalar route
// (tokhash c7861c6921639a4d), tg 1.4 -> ~20 tok/s; elementwise diff vs
// the scalar kernel is reassociation-level (max rel ~6e-2 on |a|~1e2,
// 0.2% of elements >1e-3, no zeros).
// Borealis builds whose subgroup-uniform SSBO read is verified correct
// on G18G (mesa#737 dead): measured on the post-#1688 aurora-wip build
// only. Each new driver build re-verifies before its sha joins the set —
// an unlisted or sha-less build keeps the scalar kernel (fails closed to
// correct output, slower). driverInfo truncates the commit id to ten hex
// chars (git-6f9c4c547a), so the match is a prefix on the reported sha.
//
// git-3f330c9770 (mesa 26.3.0-devel union+, 2026-12-11): re-verified
// on the M6's real system driver via the gather_qmm parity battery —
// "gather qmm subgroup kernel matches scalar at decode shapes",
// "gather qmm 3-bit f16 decode" and the fixed-driver gate case all
// pass with the route engaged (omarchy_matmul_family_tests, 1790
// assertions, sub == scalar == f64 host reference). The end-to-end
// Qwen1.5-MoE-A2.7B 4-bit ABBA (3 pairs, greedy ids identical,
// tokhash 2723557e9d754b9c, tg 1.40 -> 15.72 tok/s, +1019.9% median)
// ran on the packaged driver 6f9c4c547a — evidence for that
// already-listed build; 3f330c9770's evidence is the doctest battery.
inline bool gather_qmm_sub_driver_fixed(const std::string& driver_sha) {
  return driver_sha.rfind("6f9c4c547a", 0) == 0 ||
      driver_sha.rfind("3f330c9770", 0) == 0;
}
// MLX_OMARCHY_GATHER_QMM_SUB=1 forces the route on for bisection;
// =0 forces it off everywhere, as before. Pure.
inline bool gather_qmm_sub_default_part(
    const std::string& device_name,
    const std::string& driver_sha) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SUB")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (device_name.find("G18G") == std::string::npos) {
    return true;
  }
  return gather_qmm_sub_driver_fixed(driver_sha);
}
// mxfp4/nvfp4/mxfp8 fp-mode subgroup gather decode (gather_qmm_sub.comp
// -DFP_MODE): the fp route is the layout mesa#737 measured wrong
// (omarchy-mlx#655: every output ~2^-125 low). The affine evidence does
// not cover the fp window/scale read, so each Borealis build re-verifies
// the fp route end to end before its sha joins the fixed set — an
// unlisted or sha-less build keeps the scalar fp kernels (fails closed
// to correct output, slower). Same ten-hex prefix protocol as the
// affine route above.
// Verified on G18G, both Borealis builds on the M6 (2026-12-11):
// - git-3f330c9770 (mesa 26.3.0-devel union+, system ICD via
//   VK_ICD override): the three gather_qmm fp parity cases pass —
//   "gather_qmm mxfp4 decode", "gather_qmm nvfp4 and mxfp8 decode",
//   "gather_qmm fp_word direct: Inkling-2-Mini shapes"
//   (omarchy_matmul_family_tests, 1790 assertions with the route
//   engaged: subgroup kernel == scalar kernel == f64 host reference).
// - git-6f9c4c547a (packaged honeykrisp ICD, the m6 default): the same
//   battery passes on the packaged driver (1799 assertions, sub route
//   engaged, sub vs scalar parity in all fp grids). An nvfp4
//   microbench on the same driver (E=32, K=1024, N=256, g16, bf16)
//   shows the sub route bit-identical to scalar (the #655 ~2^-125
//   signature absent) and 2.94x faster.
// Receipt: receipts/2026-12-11-g18g-subqmm-union.md.
inline bool gather_qmm_sub_fp_driver_fixed(const std::string& driver_sha) {
  return driver_sha.rfind("6f9c4c547a", 0) == 0 ||
      driver_sha.rfind("3f330c9770", 0) == 0;
}
// MLX_OMARCHY_GATHER_QMM_SUB_FP=1 opts in for bisection; =0 forces off.
// MLX_OMARCHY_GATHER_QMM_SUB=1/0 stays the umbrella override. Pure.
inline bool gather_qmm_sub_fp_default_part(
    const std::string& device_name,
    const std::string& driver_sha) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SUB_FP")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SUB")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (device_name.find("G18G") == std::string::npos) {
    return true;
  }
  return gather_qmm_sub_fp_driver_fixed(driver_sha);
}
// The fp swiglu and combine epilogue sites
// (dispatch_gather_qmm_fp_swiglu / dispatch_gather_qmm_fp_combine) share the
// env bisection switches but stay fail-closed on G18G for every Borealis
// build: the 2026-12-11 doctest batteries verified the decode kernels only,
// so the epilogues keep the pre-admission default until they are measured.
inline bool gather_qmm_sub_fp_epilogue_default_part(
    const std::string& device_name,
    const std::string& /*driver_sha*/) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SUB_FP")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_SUB")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G18G") == std::string::npos;
}
// Direct tiled sorted-expert FP prefill route (gather_qmm_tile_fp.comp):
// measured +45.8% on Apple M5 Max (G17C, long512 prefill, index_count=6216)
// and -35% on Apple M1 Max (G13C, code_250 prefill, #1473) / -2.5% on G13C
// long512 because the 25.2 KB scalar tile under-occupies G13 relative to
// GatherQmmFpWord*. Default on only on Apple G17C (M5 Max) so G13 and all
// unmeasured parts keep GatherQmmFpWord*. MLX_OMARCHY_GATHER_QMM_TILE=1/0
// overrides for tests and bisection. Pure.
inline bool gather_qmm_tile_fp_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_TILE")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// Streamed-pointer 3-bit gather_qmm_word loop (GatherQmmWordQ3Fast*):
// measured +10.0%..+12.0% on Apple M5 Max (G17C) vs the upfront w0/w1/w2 loop,
// and +2.4% slower on Apple M1 (G13G) where 1-wave upfront loading wins.
// Default on only on Apple G17C so G13 and other parts keep the upfront
// GatherQmmWordQ3* loop unchanged. MLX_OMARCHY_GATHER_QMM_Q3_FAST=1/0 overrides
// for tests and bisection. Pure.
inline bool gather_qmm_q3_fast_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_Q3_FAST")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// 2-rows-per-subgroup GatherQmmFp4WordBF16 decode variant
// (gather_qmm_fp4_word.comp -DROWS_PER_SG=2): doubles subgroup count,
// halves per-subgroup row state. Same-wheel env-pinned A/B on Apple M1
// (G13G, E=8 N=2304 K=2304 nvfp4 gather_qmm, bit-identical output):
// ~397us vs ~404us for ROWS_PER_SG=4, ~1.7% faster — the kernel is
// inner-loop latency-bound, so more subgroups hide dependent-load
// latency (ROWS_PER_SG=8 measured ~4% slower). Unmeasured elsewhere, so
// default-on only on Apple G13G.
// MLX_OMARCHY_GATHER_QMM_FP4_ROWS2=1/0 overrides for tests and bisection.
// Pure.
inline bool gather_qmm_fp4word_rows2_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_FP4_ROWS2")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G13G") != std::string::npos;
}
// Zero-shmem 256-thread R4S8 WG-uniform gathered FP4 (nvfp4/mxfp4) matvec
// (gather_qmm_fp4_w2.comp): replaces the 3 KiB shared-memory LUTs with
// interleaved branchless FP4 unpack (h04/h15/h26/h37), single xa/xb unpack
// across 4 rows, upfront uvec2 weight loads, and MIDSB scale hiding; 0-ULP
// bit-exact to GatherQmmFpWordBF16. Measured +31%..+40% GB/s on Apple M5 Max
// (G17C) and +7.1%..+48.1% across Inkling-2/Ergo NVFP4/MXFP4 decode & verify
// on Apple M1 (G13G). Default on for Apple G13G and G17C.
// G16C (Apple M4 Max, Borealis sg32): admitted only at prefill-scale
// gather fan-out (index_count >= 64). Measured on Inkling-2-Mini-4bit
// (NVFP4 MoE, top_k=8): R4S8 vs R2S8 under a 4-pair warm interleaved
// ABBA — prefill +3.56% (188.0 vs 181.5 pf tps, 4/4 pairs) but decode
// -5.98% at index_count=8, greedy ids bit-exact on every leg
// (receipts/2026-12-12-w85-g16c-fp4w2-prefill). Decode (index_count=8)
// and draft-verify (<=32) stay on R2S8; index_count >= 64 (>=16-token
// prefill chunks) takes R4S8, matching the gather_qmm_tile 64-row
// convention. MLX_OMARCHY_GATHER_QMM_FP4_W2=1/0 overrides for tests
// and bisection. Pure.
inline bool gather_qmm_fp4_w2_default_part(
    const std::string& device_name,
    uint64_t index_count = 0u) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_FP4_W2")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      (device_name.find("G16C") != std::string::npos && index_count >= 64u);
}
// Direct 16x16x16 cooperative-matrix sorted-expert MoE prefill routes
// (bf16/f16 affine Q4/Q8 and FP nvfp4/mxfp4/mxfp8; affine 5-bit still requires
// explicit =1). Default on Apple G17C (M5 Max native-32 + fGeMM16x16x16) and
// RADV GFX1201 (RX 9070, Mesa 26.3.1, pin32 wave64 WMMA: 10/10 op-level
// formats win 3.00x-134.36x with float64 max_abs<=0.000811; paired with
// qmm_prefill_nax_f16_default_part wins +20.20% pf512 and +41.23% pf2048 on
// Qwen1.5-MoE-A2.7B-Chat-4bit, 4/4 zero-overlap ABBA, 100% identical greedy
// digests; receipts/2026-12-13-wFW-radv-gfx1201-coopmat16-moe-f16.md).
// MLX_OMARCHY_GATHER_QMM_COOPMAT16=1/0 overrides for tests and bisection. Pure.
inline bool gather_qmm_tile_coopmat16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos ||
         device_name.find("RADV GFX1201") != std::string::npos;
}
// Direct 8x8x8 cooperative-matrix tiled sorted-expert affine prefill
// (gather_qmm_tile_affine_coopmat8.comp, bf16 build): default on for Apple M4 Pro
// (G16S, 8x8x8 bf16 coopmat) and Apple M2 Max (G14C). On G14C the default
// per-row GatherQmmQ4W2R4S8BF16 route wins below ~16 rows per expert and the
// tile wins from 24 (1.10x-1.24x) up to 2.37x-3.61x at 128 rows/expert; see
// gather_qmm_tile_coopmat8_min_rows_per_expert.
// MLX_OMARCHY_GATHER_QMM_COOPMAT8=1/0 overrides for tests and bisection. Pure.
inline bool gather_qmm_tile_coopmat8_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G16S") != std::string::npos ||
      device_name.find("G14C") != std::string::npos;
}
// Minimum average rows per expert (index_count over the leading weight batch)
// for the unforced coopmat8 route. G16S keeps its original 6. G14C (M2 Max,
// Honeykrisp) measured 0.70x-0.90x at 6-12, ~1.0x at 16, and wins from 24
// (receipts/2026-12-14-wFW-g14c-gather-coopmat8.md). Pure.
inline size_t gather_qmm_tile_coopmat8_min_rows_per_expert(
    const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ? 24u : 6u;
}
// f16 build of the same tile (-DUSE_FP16, {F16, F16, F32} 8x8x8 coopmat):
// default on only where measured, Apple M2 Max (G14C), with the same row
// floor. MLX_OMARCHY_GATHER_QMM_COOPMAT8=1/0 overrides both builds. Pure.
inline bool gather_qmm_tile_coopmat8_f16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos;
}
// Row-blocked sorted-expert affine Q4 gather prefill
// (gather_qmm_q4_w2_rows.comp): default on the parts it was measured on
// (Apple M2 Max, G14C). MLX_OMARCHY_GATHER_Q4_ROWS=0 turns it off, any
// other non-empty value turns it on for any part.
inline bool gather_qmm_q4_rows_enabled(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_Q4_ROWS")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return device_name.find("G14C") != std::string::npos;
}
// Expert-aligned blocks for the coopmat8 affine tile (bf16 and f16 builds,
// -DEXPERT_ALIGNED=1): default on where measured, Apple M2 Max (G14C).
// MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT=0 keeps the fixed 32-row blocks;
// any other value forces expert-aligned blocks wherever the tile runs. Pure.
inline bool gather_qmm_tile_coopmat8_expert_part(
    const std::string& device_name) {
  if (const char* env =
          omarchy::env_str("MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G14C") != std::string::npos;
}
// Fused single-pass 16x16x16 bf16 cooperative-matrix dense FP quantized
// prefill (qmm_prefill_fp_coopmat16_nax_bf16.comp): nvfp4, mxfp4, mxfp8.
// Default on Apple G17C (M5 Max NAX fGeMM16x16x16) and RADV GFX1201 (RX 9070,
// Mesa 26.3.1, pin32 wave64 WMMA: 9/9 4-pair ABBA wins 1.32x-5.96x across
// M=64..2048, float64 max_abs<=0.000580; receipts/2026-12-13-wFW-radv-
// gfx1201-fp-nax-gathermm.md).
// Default on for every part whose dispatch caps admit the arm (Main
// directive 2026-12-20: the NAX prefill QMM path is capability-gated, not
// name-listed — subgroup_size==32 or a legal 32-lane pin at the tile width,
// the advertised <dtype> 16x16x16 coopmat shape, and the shared-memory
// floor are all still enforced at the call site). Measured wins remain
// G17C and RADV GFX1201; newly admitted capable parts ride the same shader
// and shape contract and can opt out per part.
// MLX_OMARCHY_QMM_FP_NAX_BF16=0 opts out; =1 is accepted for tests and
// bisection (caps still apply). Pure.
inline bool qmm_prefill_fp_nax_bf16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_FP_NAX_BF16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  return true;
}
// Direct 16x16x16 cooperative-matrix sorted-expert dense GatherMM
// (gather_mm_tile_coopmat16_{bf16,f16}.comp): default on Apple G17C (M5 Max
// NAX fGeMM16x16x16) and RADV GFX1201 (RX 9070, Mesa 26.3.1, pin32 wave64
// WMMA: 4/4 4-pair ABBA wins 5.89x-17.09x across bf16/f16 R=512..2048,
// float64 max_abs<=0.000487; receipts/2026-12-13-wFW-radv-gfx1201-fp-nax-
// gathermm.md). MLX_OMARCHY_GATHER_MM_COOPMAT16=1/0 overrides. Pure.
inline bool gather_mm_tile_coopmat16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GATHER_MM_COOPMAT16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos ||
         device_name.find("RADV GFX1201") != std::string::npos;
}
// Native-32 16x16x16 bf16 cooperative-matrix causal flash attention prefill
// (sdpa_prefill_flash_causal_coopmat16_nax.comp, head_dim=128): default on
// only on Apple G17C (M5 Max NAX fGeMM16x16x16).
// MLX_OMARCHY_SDPA_FLASH_NAX_BF16=1/0 overrides for tests and bisection. Pure.
inline bool sdpa_causal_flash_coopmat16_nax_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_FLASH_NAX_BF16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// Inkling-2 relative-bias prefill attention on the 16x16x16 bf16 cooperative
// matrix (inkling_rel_attention_prefill_coopmat16.comp). Default on Apple
// G17C (M5 Max) and RADV GFX1201 (RX 9070, Mesa 26.3.1, pin32 wave64 WMMA:
// 7/7 Inkling-2-Mini prefill shapes win 3.34x-9.64x across L=256..2048,
// sliding-window, and chunked prefill in 4-pair ABBA with max_abs<=3.91e-3,
// 5/5 test_inkling_rel_attn_coopmat8 PASS;
// receipts/2026-12-13-wFW-radv-gfx1201-inkling-rel-attn.md).
// Every other part keeps the composed float32 route (or coopmat8 on G16S/G14C).
// MLX_OMARCHY_INKLING_REL_ATTN=1/0 overrides for tests and bisection. Pure.
inline bool inkling_rel_attention_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_INKLING_REL_ATTN")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos ||
         device_name.find("RADV GFX1201") != std::string::npos;
}
// Inkling-2 relative-bias prefill attention on the 8x8x8 bf16 cooperative
// matrix (inkling_rel_attention_prefill_coopmat8.comp, 16 KiB shmem, 8 query
// rows x 32 keys). Default on for Apple G16S (M4 Pro) and G14C (M2 Max):
// env-forced 4-pair ABBA on Inkling-2-Mini-4bit pp2048 gives +50%
// end-to-end tok/s median (+42%..+64% per-pair; +6.4% at pp512;
// prefill-dominated wall; steady-state decode unchanged,
// greedy toksha bit-identical on all 8 legs); the driver's coopmat shape
// table routes the admission to the 8x8x8 kernel — coopmat16 is not
// advertised on this Borealis build
// (receipts/2026-12-12-w82-g14c-inkling-rel-attn-coopmat8.md). Shares the
// MLX_OMARCHY_INKLING_REL_ATTN=1/0 override for tests and bisection. Pure.
inline bool inkling_rel_attention_coopmat8_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_INKLING_REL_ATTN")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G16S") != std::string::npos ||
      device_name.find("G14C") != std::string::npos;
}
// Native-32 16x16x16 bf16 cooperative-matrix chunked GDN prefill (C=16,
// gated_delta_prefill_coopmat16_nax.comp, Dk=Dv=128): default on only on
// Apple G17C (M5 Max NAX fGeMM16x16x16), RADV GFX1201 (RX 9070,
// Mesa 26.3.1): Qwen3.8-9B-4bit pp~2400 4-pair ABBA +10.0% prefill
// (1657.3 vs 1506.9 ppts), identical greedy ids in all 16 legs; the
// 32-lane-subgroup WG runs under the requiredSubgroupSize=32 pin
// (receipts/2026-12-11-w8y-radv-gdn-prefill-nax.md), and RTX 5060 Ti
// (NVIDIA driver 620.73.04, Blackwell native-32 + f16 16x16x16 coopmat):
// Qwen3.8-9B-4bit pp=1024/1537 4-pair ABBA, combined NAX admission
// +31.7%/+38% e2e prefill, identical greedy ids in all legs
// (receipts/2026-12-11-rtx-5060ti-nax-prefill.md).
// MLX_OMARCHY_GDN_PREFILL_NAX_BF16=1/0 overrides for tests and bisection. Pure.
inline bool gdn_prefill_coopmat16_nax_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GDN_PREFILL_NAX_BF16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos ||
         device_name.find("RADV GFX1201") != std::string::npos ||
         device_name.find("RTX 5060 Ti") != std::string::npos;
}
// Dense 16x16x16 float16 cooperative-matrix GEMM (matmul_coopmat16_nax_f16.comp):
// default on only on Apple G17C (M5 Max NAX fGeMM16x16x16).
// MLX_OMARCHY_MATMUL_NAX_F16=1/0 overrides for tests and bisection. Pure.
inline bool matmul_f16_nax_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MATMUL_NAX_F16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// Fused single-pass 16x16x16 bf16 cooperative-matrix dense affine prefill
// (qmm_prefill_coopmat16_nax_bf16.comp): default on only on Apple G17C
// (M5 Max, native-32 + fGeMM16x16x16), RADV GFX1201 (RX 9070,
// Mesa 26.3.1): Qwen3.8-9B-4bit pp~2400 4-pair ABBA +29.7% prefill
// (1946.4 vs 1500.3 ppts vs the CMAT16 arm), identical greedy ids in all
// 16 legs (receipts/2026-12-11-w8y-radv-qmm-prefill-nax.md), and
// RTX 5060 Ti (NVIDIA driver 620.73.04, Blackwell native-32 + f16
// 16x16x16 coopmat): Qwen3.8-9B-4bit pp=1024/1537 4-pair ABBA
// +31.7%/+43% e2e prefill vs the CMAT16 arm, identical greedy ids in all
// legs (receipts/2026-12-11-rtx-5060ti-nax-prefill.md).
// Default on for every part whose dispatch caps admit the arm (Main
// directive 2026-12-20: capability-gated, not name-listed — the advertised
// bf16 16x16x16 coopmat shape, subgroup_size==32 or a legal 32-lane pin at
// the tile width, and the shared-memory floor are all still enforced at the
// call site). Measured wins remain G17C, RADV GFX1201 and RTX 5060 Ti;
// newly admitted capable parts ride the same shader and shape contract and
// can opt out per part.
// MLX_OMARCHY_QMM_NAX_BF16=0 opts out; =1 is accepted for tests and A/B
// bisection (caps still apply). Pure.
inline bool qmm_prefill_nax_bf16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_NAX_BF16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  return true;
}
// Phase-aware QMM row-count crossover for the NAX bf16/f16 prefill
// tiles (qmm_prefill_coopmat16_nax_{bf16,f16}.comp): the minimum M at
// which the 64x64 coopmat tile replaces the decode/verify kernels.
// Apple G17C (M5 Max) live op-level palindromic ABBA at the Inkling-2
// projection shapes (q4 g64, bf16 and f16 out, 4 shapes, 3 reps x
// 40 iters, 2026-12-21): the simdgroup batch-8 kernels win M<=8
// (+13..104% over the NAX-M16 verify tile — Joshua #14830 confirmed),
// but the NAX 64x64 tile wins M=9..15 by 10..36% on every affine
// projection tested, so the default floor on G17C is 9. Other parts
// keep 16 until their own crossover ABBA lands; mxfp4 measured mixed
// on G17C (NAX wins N=8600, loses N=2304) so the fp-mode gates stay
// at 16. MLX_OMARCHY_QMM_NAX_{BF16,F16}=1 still forces floor 8 for
// bisection, =0 keeps the tile off entirely. Pure.
inline int qmm_prefill_nax_min_m_part(const std::string& device_name) {
  return device_name.find("G17C") != std::string::npos ? 9 : 16;
}
// Per-device M floor override for the affine NAX QMM arms:
// MLX_OMARCHY_QMM_NAX_MIN_M forces the crossover floor the sweep or
// control arm needs (e.g. 16 reproduces the pre-selector G17C split);
// anything else keeps the device's measured floor. The
// MLX_OMARCHY_QMM_NAX_{BF16,F16}=1 forced arm still uses floor 8 and
// =0 keeps the tile off entirely, so this variable only moves the
// unset-env default.
inline int qmm_prefill_nax_min_m_requested(const std::string& device_name) {
  const char* env = omarchy::env_str("MLX_OMARCHY_QMM_NAX_MIN_M");
  if (env != nullptr && env[0] != '\0') {
    return static_cast<int>(std::strtol(env, nullptr, 10));
  }
  return qmm_prefill_nax_min_m_part(device_name);
}
// 16x16x16 dense direct matmul (matmul_coopmat_direct.comp -DCMAT16) in
// place of both fp32 8x8x8 routes (MatmulBF16Coopmat and the 8x8x8 direct
// builds) for bf16/f16 operands. Default on only on Apple G17C (M5 Max),
// where the 16x16x16 shape is the one the NAX GeMM16x16x16 units implement.
// MLX_OMARCHY_MATMUL_NAX_C16=1/0 overrides for tests and bisection. Pure.
inline bool matmul_direct_c16_nax_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MATMUL_NAX_C16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// Native-32 16x16x16 float16 cooperative-matrix flash attention prefill
// (sdpa_prefill_flash_coopmat16_nax_f16.comp, head_dim=64/128, causal +
// non-causal): default on only on Apple G17C (M5 Max NAX fGeMM16x16x16).
// MLX_OMARCHY_SDPA_FLASH_NAX_F16=1/0 overrides for tests and bisection. Pure.
inline bool sdpa_flash_coopmat16_nax_f16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_FLASH_NAX_F16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// Fused single-pass 16x16x16 float16 cooperative-matrix dense FP quantized
// prefill (nvfp4/mxfp4/mxfp8, qmm_prefill_fp_coopmat16_nax_f16.comp): default
// on Apple G17C (M5 Max NAX fGeMM16x16x16) and RADV GFX1201 (RX 9070, Mesa
// 26.3.1, pin32 wave64 WMMA: 9/9 4-pair ABBA wins 1.44x-6.28x across
// M=64..2048, float64 max_abs<=0.000119; receipts/2026-12-13-wFW-radv-
// gfx1201-fp-nax-gathermm.md).
// Default on for every part whose dispatch caps admit the arm (Main
// directive 2026-12-20: capability-gated, not name-listed — the advertised
// f16 16x16x16 coopmat shape, subgroup_size==32 or a legal 32-lane pin at
// the tile width, and the shared-memory floor are all still enforced at the
// call site). Measured wins remain G17C and RADV GFX1201; newly admitted
// capable parts ride the same shader and shape contract and can opt out
// per part.
// MLX_OMARCHY_QMM_FP_NAX_F16=0 opts out; =1 is accepted for tests and
// bisection (caps still apply). Pure.
inline bool qmm_prefill_fp_nax_f16_default_part(
    const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_FP_NAX_F16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  return true;
}
// Dense 16x16x16 bf16 cooperative-matrix GEMM (matmul_coopmat16_nax_bf16.comp):
// default on only on Apple G17C (M5 Max NAX fGeMM16x16x16).
// MLX_OMARCHY_MATMUL_NAX_BF16=1/0 overrides for tests and bisection. Pure.
inline bool matmul_bf16_nax_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MATMUL_NAX_BF16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G17C") != std::string::npos;
}
// Fused single-pass 16x16x16 float16 cooperative-matrix dense affine QMM
// prefill (qmm_prefill_coopmat16_nax_f16.comp, q4/q8 g32/64/128): default on
// Apple G17C (M5 Max NAX fGeMM16x16x16) and RADV GFX1201 (RX 9070, Mesa
// 26.3.1, pin32 wave64 WMMA: 12/12 op-level q4/q8 g32/64/128 cells win
// 1.58x-8.61x with float64 max_abs<=0.000097; receipts/2026-12-13-wFW-radv-
// gfx1201-coopmat16-moe-f16.md).
// Default on for every part whose dispatch caps admit the arm (Main
// directive 2026-12-20: capability-gated, not name-listed — the advertised
// f16 16x16x16 coopmat shape, subgroup_size==32 or a legal 32-lane pin at
// the tile width, and the shared-memory floor are all still enforced at the
// call site). Measured wins remain G17C and RADV GFX1201; newly admitted
// capable parts ride the same shader and shape contract and can opt out
// per part.
// MLX_OMARCHY_QMM_NAX_F16=0 opts out; =1 is accepted for tests and bisection
// (caps still apply). Pure.
inline bool qmm_prefill_nax_f16_default_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_NAX_F16")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  (void)device_name;
  return true;
}
// Row rule of the two-pass route: the dequantize pass costs one weight read and one bf16 write per call, which enough rows amortize.
// G16S, milliseconds per call, single-kernel against two-pass (best of three runs of six calls):
//   N x K 4096x4096: 256 rows 1.76 against 3.03, 512 rows 3.34 against 3.06, 2048 rows 12.65 against 10.66
//   N x K 12288x4096: 256 rows 4.84 against 8.14, 512 rows 9.42 against 8.60, 2048 rows 36.84 against 31.33
//   N x K 151936x4096 (vocabulary head): 768 rows 170.7 against 200.6, 1024 rows 257.9 against 250.4, 2048 rows 532.1 against 469.8
// so from 1024 rows on any weight, and from 512 rows when the weight has at most 2^26 elements. Pure.
inline bool qmm_bf16w_rows_ok(size_t rows, size_t n, size_t k) {
  if (rows >= 1024) {
    return true;
  }
  if (rows < 512 || k == 0) {
    return false;
  }
  constexpr size_t max_elems = size_t{1} << 26;
  return n <= max_elems / k;
}

// One-pass bf16 4-bit/group-64 prefill inside the two-pass gate (MLX_OMARCHY_QMM_FUSED_Q4, read live): a product that
// qmm_bf16w_rows_ok sends to the two-pass route dequantizes each 64x32 weight panel into shared memory inside a cooperative-matrix
// matmul kernel (shaders/qmm_coopmat_direct_q4.comp, 128x64 tiles) instead of writing the whole bf16 weight first. Each weight
// element is rounded to bf16 as in the two-pass route. Unset or 0: off (superseded on G16S by the K x N two-pass layout,
// receipts/2026-12-04-m4-pro-g16s-qmm-bf16w-kn); any other non-empty value: opt-in at every row count the two-pass gate admits. Pure.
inline bool qmm_fused_q4_use(const std::string&, size_t) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_FUSED_Q4")) {
    if (env[0] != '\0') {
      return std::strcmp(env, "0") != 0;
    }
  }
  return false;
}

// Row padding for the bf16 4-bit/group-64 transposed qmm with a 2D
// weight (MLX_OMARCHY_QMM_PAD_ROWS, read live): the single-kernel routes
// below the two-pass threshold run whole row tiles fast and a partial
// last tile slowly, so 9..255 rows are padded up to the next row count
// that ran fast (16, 32, 64, 96, 128, 192, 256). x is copied into the
// padded rows, the product runs on the padded shape, and the output is
// the leading rows of the padded result (output rows depend only on
// their own x row, so the padding rows never reach them). Returns
// the padded row count, or 0 to keep the shape. Unset: on for G16S;
// 0 off; any other non-empty value on for every part.
//   G16S, one Qwen3-8B layer's four projections (q/k/v/o, gate/up, down),
//   milliseconds, plain against padded: 9 rows 4.61 against 2.97,
//   24 rows 6.42 against 3.86, 48 rows 8.46 against 6.65, 80 rows 10.04
//   against 8.80, 160 rows 17.28 against 14.45, 200 rows 20.05 against
//   18.63; 256 rows and up gain nothing
//   (receipts/2026-12-04-m4-pro-g16s-qmm-pad-rows). Pure.
inline int qmm_pad_rows_for(bool enabled, size_t rows) {
  if (!enabled || rows < 9 || rows > 255) {
    return 0;
  }
  constexpr int kFastRows[] = {16, 32, 64, 96, 128, 192, 256};
  for (int fast : kFastRows) {
    if (rows <= static_cast<size_t>(fast)) {
      return rows == static_cast<size_t>(fast) ? 0 : fast;
    }
  }
  return 0;
}
inline bool qmm_pad_rows_enabled(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_QMM_PAD_ROWS")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G16S") != std::string::npos;
}

// Dense bf16 matmul small-M row padding (MLX_OMARCHY_MATMUL_PAD_ROWS):
// every cooperative-matrix route in dispatch_matmul needs matrix_m >= 32,
// so a 2..31-row product runs the 16x16 scalar tile. Padding the lhs to
// 32 rows, running the same dispatch and aliasing the leading rows back
// costs one copy. G16C: omarchy-mlx#1381 measured pad-to-32 roughly
// halving a @ b (bf16, K=2048, N=6144: M=8 ~2.9 ms and M=24 ~4.9 ms
// against M=32 ~1.5 ms). G13C: pending receipt. 1 row keeps the GEMV
// route; 32 and up already reach a tile. Pure.
inline int matmul_pad_rows_for(bool enabled, size_t rows) {
  if (!enabled || rows < 2 || rows > 31) {
    return 0;
  }
  return 32;
}
inline bool matmul_pad_rows_enabled(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_MATMUL_PAD_ROWS")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G16C") != std::string::npos ||
      device_name.find("G13C") != std::string::npos;
}

// Split-K bf16 decode attention, head width 128 and 256 (MLX_OMARCHY_SDPA_DECODE_SPLIT unset; the thresholds were measured at head width 128; width 256 uses the same rule, receipts/2026-10-28-sdpa-split-hd256, except on the parts with their own sdpa_split_wide_min_keys row): the smallest cache length, in keys, from which the route is the default on a part.
// 0 means the fused kernel stays the default. The route costs 79 to 90 microseconds per call up to 512 keys (two dispatches) and 89 to 113 at 1024 keys, and it wins by more as the cache grows,
// so a short cache keeps the fused kernel. Per part, the smallest length of the measured sweep (128 to 1024 keys, 36-call chains and 36 independent
// calls, default against split on one tree, receipts/2026-10-23-sdpa-split-decode) where the split route is faster in both shapes of work, except G14C, which starts where it is faster in the chain shape of a decode step:
//   G13G (Apple M1): 128 keys (chain 91.5 against 78.6 microseconds; the shortest length measured);
//   G13C (Apple M1 Max): 320 keys (chain 107.3 against 82.5, independent 84.0 against 78.2); the decode default now starts at 256 keys on the 5-pair ABBA win below;
//   G14C (Apple M2 Max): 320 keys with the value-phase pass 1 (chain 89.7 against 64.3; in the independent shape the fused kernel is 2.6 microseconds faster, 55.6 against 58.2, receipts/2026-10-24-sdpa-split-pv); the plain pass 1 first won at 448 keys (chain 127.2 against 86.8, independent 79.4 against 78.6), and at 320 keys it still wins the chain (89.7 against 85.5).
// Qwen3-4B 4-bit decode, 477 prompt tokens and 128 generated: +21.9 percent (G13G), +19.5 percent (G13C), +12.8 percent (G14C).
// The same sweep (receipts/2026-11-13-sdpa-split-g13s-g14g, chain and independent microseconds per call, fused against split):
//   G13S (Apple M1 Pro): 192 keys (128: chain 55.6 against 96.4; 192: chain 114.4 against 91.2, independent 117.2 against 90.6);
//   G14G (Apple M2): 192 keys (128: chain 86.7 against 88.1; 192: chain 154.8 against 89.2, independent 153.7 against 88.3).
// Qwen3-4B 4-bit decode at a 443-token prompt, 128 generated: +28.2 percent (G13S, 32.4 to 41.5 tokens per second), +20.0 percent (G14G, 17.6 to 21.1),
// tokens identical.
//   G16S (Apple M4 Pro): 320 keys with the value-phase pass 1 (288: independent 55.7 against 57.6, chain 56.9 against 56.5; 320: independent 61.9 against 59.7,
//   chain 61.6 against 56.2; two sweeps of 224 to 6144 keys, receipts/2026-11-15-m4-pro-g16s-decode-defaults/split-k); the plain pass 1 first wins at 1024 keys (147.9 against 84.2).
//   Qwen3-8B 4-bit decode, 128 generated, two rounds, default against the route with the value-phase pass 1: 443-token prompt 39.8 and 39.7 to 40.9 and 40.9 tokens
//   per second (+2.9 percent), 2048 tokens 31.5 to 38.2 (+21.6), 4000 tokens 25.2 to 35.5 and 35.0 (+39.6), tokens identical. Head width 256 starts later on this
//   part, sdpa_split_wide_min_keys.
//   BMG G21 (Intel Arc Pro B60 eGPU, xe driver): 512 keys. The fused kernel runs a fixed 32-workgroup grid on this part (one group per query
//   head) and reaches about 2 GB/s of 456 at ctx 512 — an occupancy wall, not bandwidth (EG-1 profile receipt). Qwen3-4B 4-bit decode,
//   128 generated, ABBA env-forced against default on one wheel: 512 keys 104.4 to 42.2 ms per token (+148 percent), 8192 keys 223.4 to 54.0 (+314 percent),
//   tokens identical (EG-2 receipt). The RTX 5060 Ti on the same host dispatches the same fused kernel but holds 112 tok/s against the
//   split route's 114 at 512 keys — parity, so it keeps the fused kernel.
//   G15S (Apple M3 Pro, 14-core GPU): 192 keys with the 64-key block pass 1 (176: independent 38.3 to 38.4 against 38.5 to 38.6, chain 66.0 to 66.1 against 41.2 to 41.3;
//   192: independent 40.2 to 40.3 against 38.6 to 38.8, chain 69.6 to 70.0 against 41.2 to 41.3; the same order in three sweeps spanning 128 to 16384 keys,
//   receipts/2026-11-22-m3-pro-g15s-sdpa-split); the plain pass 1 first wins at 448 keys (chain 136.4 to 137.0 against 79.6 to 83.0). The 64-key blocks need four
//   query heads per key-value head; other groups run the value-phase pass 1 from 192 keys and win the chain shape of a decode step there (192 keys, 8 key-value heads,
//   chain, the fused kernel against the route: one query head per key-value head 41.9 against 26.7, two 41.6 against 35.0) except eight (97.8 against 98.8, faster from
//   256 keys), and the independent shape from 320 keys (one query head per key-value head: from 640). Pure.
inline uint32_t sdpa_split_min_keys(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_MIN_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if (device_name.find("G13G") != std::string::npos) return 128;
  // G13C: 5-pair ABBA Qwen3-4B decode (all three split knobs vs default) wins at ctx 256
  // (+9.32%, 5/5, k_len ~264..328), bit-identical tokens; ctx below 256 unmeasured,
  // so the threshold sits at the measured boundary.
  if (device_name.find("G13C") != std::string::npos) return 256;
  // G14C: with SdpaDecodeOnlineRopeSg32BF16Hd128G13C enabled, non-split beats
  // Split-K on Qwen3-4B through ctx=512 (+1.42%, bit-exact) while Split-K
  // crosses over at ctx=768 (98.86 vs 98.73 tok/s) and dominates ctx=2048.
  if (device_name.find("G14C") != std::string::npos) return 768;
  // G17C: the G14C measured crossover inherited wholesale (same Max class)
  // as the DH-P6-17-lineage calibration hypothesis; the M5 ABBA plan
  // (SUP-488-followup, 5-pair digest-matched per ctx 512..4096) either
  // confirms it or produces the measured values. No M5 number was available
  // when this default was written.
  if (device_name.find("G17C") != std::string::npos) return 768;
  if (device_name.find("G13S") != std::string::npos) return 192;
  if (device_name.find("G14G") != std::string::npos) return 192;
  if (device_name.find("G16S") != std::string::npos) return 320;
  if (device_name.find("BMG") != std::string::npos) return 512;
  if (device_name.find("G15S") != std::string::npos) return 192;
  // NVIDIA RTX 5060 Ti: fused/split measured parity (112 vs 114
  // tok/s at 512 keys), so it keeps the fused kernel.
  if (device_name.find("RTX 5060 Ti") != std::string::npos) return 0;
  // No-gating default (2026-11-25): an unlisted part takes the
  // newest-class measured threshold (the Max-class 320) instead of
  // falling back to the fused kernel.
  return 320;
}

// SDPA_SHUFFLE_P twins of the Wave 9H single-ms decode kernels
// (SdpaDecodeSingleMs{,Outgate,SelfNorm}ShufflePBF16Hd128,
// -DSDPA_SHUFFLE_P=1): the value phase reads each key's exp score with
// subgroupShuffle(p, kk & 31) instead of the s_p shared array + its
// workgroup barrier. That is only correct where each warp IS a 32-lane
// subgroup, so llvmpipe (64-lane llvmpipe software Vulkan, whose
// subgroupShuffle resolves over the aligned 16-lane half only) and any
// device with subgroup_size != 32 are refused outright, env or not.
// MLX_OMARCHY_SDPA_SHUFFLE_P=0 is the kill switch, =1 opts an unmeasured
// part in; unset defaults ON only on BMG (Intel Arc Pro B60), where it
// measured +1.0% e2e / -2.0% kernel time at 0-ULP (PR #2473).
// Pure.
inline bool sdpa_shuffle_p_default_part(
    const std::string& device_name, uint32_t subgroup_size) {
  if (device_name.find("llvmpipe") != std::string::npos || subgroup_size != 32u) {
    return false;
  }
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SHUFFLE_P")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("BMG") != std::string::npos;
}

// Head width 256 (the Qwen3.5 and Qwen3.8 full-attention layers): the smallest cache length from which the route is the default, where a part measured it apart from
// width 128; every other part uses sdpa_split_min_keys.
//   G16S (Apple M4 Pro): 768 keys. Width 256 runs the plain pass 1 there (the width-256 value-phase pass 1 has no default on this part), and Qwen3.5-4B 4-bit decode
//   with the route forced, 128 generated, two rounds: 443-token prompt 64.0 and 64.1 against 64.7 and 65.1 tokens per second; 562 tokens 64.3 and 57.0 against
//   64.4 and 64.9; 749 tokens 64.3 and 64.3 against 63.5 and 64.0; 1038 tokens 64.3 and 64.3 against 61.7 and 62.4; 2048 tokens 63.4 and 63.5 against 58.0 and 57.9; 4000 tokens
//   59.9 and 60.1 against 51.6 and 51.6 (receipts/2026-11-15-m4-pro-g16s-decode-defaults/split-k), tokens identical.
//   G15S (Apple M3 Pro, 14-core GPU): 1408 keys with the width-256 value-phase pass 1 (8 query and 2 key-value heads; 1344: independent 88.7 to 89.1 against 88.6 to 89.3;
//   1408: independent 90.9 to 91.8 against 89.2 to 89.9, chain 253.6 to 254.6 against 97.6 to 99.6; receipts/2026-11-22-m3-pro-g15s-sdpa-split). With 4 or 8 key-value
//   heads the width-256 value-phase limit is passed at 1408 keys and the plain pass 1 runs; it wins both shapes there too (16 query / 4 key-value heads, the fused
//   kernel against the route: independent 170.2 against 136.8, chain 254.9 against 145.7). Pure.
inline uint32_t sdpa_split_wide_min_keys(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_WIDE_MIN_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  // G14C head width 256: with SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast,
  // non-split beats Split-K through ctx=512 (+0.19% 4/5 on Qwen3.8-2B, bit-exact)
  // while Split-K stays active at ctx=2048.
  if (device_name.find("G14C") != std::string::npos) return 768;
  // G17C: G14C's measured inherit (same Max class) — the M5 ABBA sweep in
  // PR #1321's plan confirms it or produces the measured value.
  if (device_name.find("G17C") != std::string::npos) return 768;
  if (device_name.find("G16S") != std::string::npos) return 768;
  if (device_name.find("G15S") != std::string::npos) return 1408;
  // G13C head width 256 is unmeasured, so it keeps the previous effective 320 instead of following min_keys down to 256.
  if (device_name.find("G13C") != std::string::npos) return 320;
  return sdpa_split_min_keys(device_name);
}

inline bool sdpa_split_default(const std::string& device_name, uint32_t k_len, int head_dim = 128) {
  uint32_t min_keys = head_dim == 256 ? sdpa_split_wide_min_keys(device_name) : sdpa_split_min_keys(device_name);
  return min_keys != 0 && k_len >= min_keys;
}

// Verify rows on the split-K route (MLX_OMARCHY_SDPA_SPLIT_ROWS): the
// largest query row count the route admits by default.
// MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q overrides.
//   Uniform 16 on every part. G13G carried an 8-row cap for
//   omarchy-mlx#1365's 9-row verify flip; the w7W forensics closed that
//   report as bf16 kernel-family divergence on a knife-edge trajectory,
//   not a defect, and the w7Y jwm1 re-measurement on this code shows the
//   split-K verify emitting the identical stream (pos46=1887 under both
//   caps, 3 ABBA rounds at k~200 and k~1050) at +5-15% spec-decode over
//   the sdpa_rows arm the cap selects. The protection no longer binds
//   anything measured; the cost does.
inline uint32_t sdpa_split_rows_max_q(const std::string& device_name) {
  if (const char* env =
          omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  (void)device_name;
  return 16u;
}

// Value-phase variant of the split-K pass 1 (MLX_OMARCHY_SDPA_SPLIT_PV unset): the largest cache length, in keys, up to which the variant is the default on a part.
// 0 means the plain pass 1 stays the default. The variant takes about 19 microseconds off the flat 80 to 90 microsecond floor of the split route on short caches and costs more
// than it saves on long ones. Chain microseconds per call, split against split with the variant:
//   G14C (Apple M2 Max): 128 to 1024 keys 86 to 93 against 64 to 75; 2048 keys 103.8 against 89.1; 4096 keys 124.8 against 150.1; so the limit is 2048;
//   G13C (Apple M1 Max): 128 to 2048 keys 80 to 104 against 59 to 85; 4096 keys 155.6 against 149.4 (tie); 8192 keys 299.7 against 313.2; the chain holds through 2048 but decode ABBA turns past 9 blocks, so the default limit is 1152;
//   G13G (Apple M1): 128 and 512 keys 78 and 88 against 57 and 73, but 1024 keys 113 against 130 and 2048 keys 239 against 268, and decode of Qwen3-4B reads -0.5 percent at 477 prompt tokens and -2.4 percent at 1888, so the default stays off.
//   G16S (Apple M4 Pro): the variant is faster at every measured length, 224 to 16384 keys (2048 keys 145.8 against 109.8 independent, 4096 keys 212.4 against 164.5,
//   6144 keys 278.5 against 226.6, 16384 keys 633.4 against 507.8; receipts/2026-11-15-m4-pro-g16s-decode-defaults/split-k), so the limit is the longest length measured.
//   G15S (Apple M3 Pro, 14-core GPU), independent: 1280 keys 84.8 to 85.5 against 72.9 to 73.4, 1281 keys 87.2 to 87.3 against 106.8 to 107.0 (8 key-value heads, 80 workgroups of
//   128-key blocks against 88), so the limit is 1280 (receipts/2026-11-22-m3-pro-g15s-sdpa-split).
// Qwen3-4B 4-bit decode, 477 prompt tokens and 128 generated, one tree, default against the variant: +4.6 percent on G14C (63.1 to 66.0 tokens per second), +2.8 percent at 1888 tokens. An unlisted part takes the newest-class ceiling. Pure.
inline uint32_t sdpa_split_pv_max_keys(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_PV_MAX_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  // G14C 17-block (136 workgroups at 8 KV heads) ceiling: 5-pair ABBA Qwen3-4B decode wins at ctx 2048 (+3.77%, 5/5, k_len 2057..2120) and drops at ctx 2176 (-5.89%, 0/5, 18 blocks); 17 * 128 = 2176 keys, bit-identical tokens.
  if (device_name.find("G14C") != std::string::npos) return 2176;
  // G13C: 5-pair ABBA Qwen3-4B decode (value-phase variant vs default) wins at ctx 512
  // (+5.37%, 5/5) and ctx 1024 (+4.80%, 5/5, k_len ~1032..1096) and loses at ctx 2048
  // (-8.71%, 0/3 screen); 9 * 128 = 1152 keys, bit-identical tokens.
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos)) return 1152;
  // G17C: the exact G14C measured value (same Max class), M5 ABBA pending.
  if (device_name.find("G17C") != std::string::npos) return 2176;
  if (device_name.find("G16S") != std::string::npos) return 16384;
  if (device_name.find("G15S") != std::string::npos) return 1280;
  // G13G keeps the fused pass 1: receipts/2026-10-24-sdpa-split-pv
  // measured the value-phase pass 1 losing above 512 keys and
  // slowing Qwen3-4B decode by 2.4% at the longer prompt.
  if (device_name.find("G13G") != std::string::npos) return 0;
  // No-gating default (2026-11-25): an unlisted part takes the
  // newest-class measured ceiling (the Max-class 2048) instead of
  // keeping the old pass 1 at every length.
  return 2048;
}

inline bool sdpa_split_pv_default(const std::string& device_name, uint32_t k_len) {
  uint32_t max_keys = sdpa_split_pv_max_keys(device_name);
  return max_keys != 0 && k_len <= max_keys;
}

// 64-key block variant of the value-phase split-K pass 1 (MLX_OMARCHY_SDPA_SPLIT_BK64 unset): the largest cache length, in keys, up to which the variant is the default on a part.
// 0 means the 128-key blocks stay the default. Four query heads per key-value head only. Chain microseconds per call, 128-key blocks against 64-key blocks, ten chains each:
//   G14C (Apple M2 Max): 512 keys 82.6 against 69.2; 1024 keys 81.5 against 75.7 (ranges overlap); 2048 keys 102.8 against 120.3; so the limit is 512.
//   G16S (Apple M4 Pro), independent and chain, two sweeps: 320 keys 54.3 to 55.0 against 39.2 to 41.4; 512 keys 55.9 to 58.7 against 43.8 to 44.9;
//   1024 keys 60.8 to 69.3 against 70.4 to 77.0; so the limit is 512 (receipts/2026-11-15-m4-pro-g16s-decode-defaults/split-k). Qwen3-8B 4-bit decode, 128 generated, two rounds, 128-key against 64-key blocks:
//   426-token prompt 41.6 and 41.5 against 41.9 and 42.6 tokens per second; past the limit the 64-key blocks lose (664 tokens 41.3 and 41.3 against 40.8 and 41.2,
//   970 tokens 41.1 and 41.1 against 39.6 and 40.3), tokens identical.
//   G15S (Apple M3 Pro, 14-core GPU), independent, value-phase 128-key blocks against 64-key blocks: 640 keys 59.3 to 59.6 against 49.1 to 50.7, 641 keys 59.2 to 60.2 against
//   67.3 to 67.7 (8 key-value heads, 80 workgroups of 64-key blocks against 88), so the limit is 640 (receipts/2026-11-22-m3-pro-g15s-sdpa-split).
// An unlisted part takes the newest-class ceiling. Pure.
inline uint32_t sdpa_split_bk64_max_keys(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_BK64_MAX_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  // G14C 17-block (136 workgroups at 8 KV heads) ceiling: 5-pair ABBA Qwen3-4B decode wins at ctx 512 (+2.20%), 768 (+1.53%), and 1024 (+0.75%, 5/5) and drops at ctx 1088 (-4.67%, 0/5, 18 blocks); 17 * 64 = 1088 keys, bit-identical tokens.
  if (device_name.find("G14C") != std::string::npos) return 1088;
  // G13C: 5-pair ABBA Qwen3-4B decode (64-key blocks vs default) wins at ctx 512
  // (+3.25%, 5/5, k_len ~520..584) and loses at ctx 1024 (-4.52%, 0/3 screen);
  // 10 * 64 = 640 keys, bit-identical tokens.
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos)) return 640;
  // G17C: the exact G14C measured value (same Max class), M5 ABBA pending.
  if (device_name.find("G17C") != std::string::npos) return 1088;
  if (device_name.find("G16S") != std::string::npos) return 512;
  if (device_name.find("G15S") != std::string::npos) return 640;
  // No-gating default (2026-11-25): an unlisted part takes the
  // newest-class measured ceiling (512).
  return 512;
}

inline bool sdpa_split_bk64_default(const std::string& device_name, uint32_t k_len) {
  uint32_t max_keys = sdpa_split_bk64_max_keys(device_name);
  return max_keys != 0 && k_len <= max_keys;
}

// Single-dispatch split-K (pass 1 with the merge folded into the last block's workgroup, sdpa_decode_split_p1m.comp): the
// largest cache length, in keys, up to which the fused route is the default on a part. 0 keeps the two-dispatch pair.
// Prototype: no part defaults to it until a measured window lands (M1MD-4).
inline uint32_t sdpa_split_merge_max_keys(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_SPLIT_MERGE_MAX_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  return 0;
}

inline bool sdpa_split_merge_default(const std::string& device_name, uint32_t k_len) {
  uint32_t max_keys = sdpa_split_merge_max_keys(device_name);
  return max_keys != 0 && k_len <= max_keys;
}

// Coalesced-K+V split-K pass 1 (shaders/sdpa_decode_split_p1kv_bk*.comp):
// default block width in keys for a part/head-width at a cache length. 0 keeps
// the opt-in route behind MLX_OMARCHY_SDPA_SPLIT_P1KV=32|64|128.
//
// G14C (Apple M2 Max, 38 GPU cores), measured 2026-11-28 on 99d11dc:
// op-level chain bench (36 back-to-back single-query decode SDPAs per call,
// ONLINE=0, median of 24 reps, bf16) makes p1kv64 look strong on HD=256
// (-36%..-45% at keys 1024..4096) and p1kv32/64 look good on HD=128 at
// 512..768 keys — but the whole-model decode ABBA does not reproduce it:
// Qwen3.8-2B 4-bit ctx 2048 with the p1kv64 default on scored -0.68%
// (204.32 vs 205.70 tok/s, 1/5, bit-identical greedy ids) while the same
// wheel with the route forced off ties the baseline wheel (+0.07%, 1/3).
// The chain's hot-KV reuse flatters the coalesced read; model decode reads
// each layer's cache cold. So the measured window is empty and the route
// stays opt-in.
// The single-dispatch merge prototype measured +56%..+61% slower at ctx 512
// and 2048 (70.8/109.4 us vs ~44/70), so sdpa_split_merge_max_keys stays 0.
inline uint32_t sdpa_split_p1kv_default(
    const std::string&,
    int,
    uint32_t) {
  return 0;
}

// Single-dispatch online-softmax bf16 decode SDPA for head width 128 or 256
// (shaders/sdpa_decode_online.comp -DSUBGROUPS=32|16, coalesced uvec2/uvec4
// K+V loads, zero scratch/atomics/pass-2). Largest cache length, in keys, up
// to which the one-dispatch route is the default on a part. 0 keeps the
// existing native/split-K routes.
//
// G13C (Apple M1 Max, 32 GPU cores, 48 MB SLC): Qwen3-4B 4-bit (HD=128) decode
// ABBA against shipped defaults wins +8.53% to +10.91% (-0.93 to -1.30 ms/tok,
// bit-identical greedy ids) at ctx 256, 512, 1024 and 2048 (k_len up to
// ~2112), and turns negative at ctx 4096 (-7.25%) once redundant KV reads
// spill SLC; 2304 covers ctx 2048 + 256 generated tokens cleanly while leaving
// ctx 4096 on split-K. HD=256 on G13C stays 0 until calibrated.
// G13G (Apple M1, 8 GPU cores): Qwen3-4B 4-bit (HD=128) decode interleaved ABBA
// against shipped split-K wins +4.67% at ctx 256 (3/3), +2.88% at ctx 512
// (5/5), +3.12% at ctx 1024 (2/3), and +2.68% at ctx 2048 (3/3) with
// bit-identical greedy token IDs; capped at 2304 keys to leave ctx 4096 on
// split-K. Probed from above: env-forced 8448 at a 4261-key prompt shows
// no gain (5/8 pairs for the cap, pair median -1.97% vs split-K —
// receipts/2026-12-23-w12-g13g-sdpa-maxkeys-4b.md). HD=256 on G13G stays
// 0 until calibrated.
// G14C (Apple M2 Max, 38 GPU cores, 48 MB SLC):
//   HD=128 (Qwen3-4B 4-bit): 1-dispatch online-softmax (with G13CB4) beats
//   split-K from ctx 512 through ctx 8192 (+11.14% at 1024, +9.55% at 2048,
//   +5.69% at 4096, +13.62% at 6144, +5.63% at 8192, all disjoint wins,
//   bit-identical ids); default cap 8448 covers 8K context plus 256-token
//   generation headroom.
//   HD=256 (Qwen3.5-2B 4-bit, 8 query heads): +2.58% at ctx 128 and +3.34%
//   at ctx 512 (5/5 wins, bit-identical ids), turning -1.02% at ctx 2048;
//   default cap 1024 keeps ctx 128..1024 on 1-dispatch and ctx 2048+ on
//   split-K.
//   G16G (Apple M4, #1448): HD=128 and HD=256 default cap 1024; the 2B 4-bit
//   decode row ran these defaults end-to-end, token-identical across 10 runs.
//   Other parts stay 0 until measured.
inline uint32_t sdpa_online_max_keys(
    const std::string& device_name,
    int head_dim = 128) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G13G") != std::string::npos) {
    return head_dim == 128 ? 2304u : 0u;
  }
  // G18G (Apple M6): HD=128 (Qwen3-4B 4-bit) one-dispatch online-softmax
  // beats split-K at every length measured from 1024 through 8192 keys;
  // default cap 8448 covers 8K context plus 256-token generation headroom
  // (receipts/2026-12-21-g18g-sdpa-online-long-context).
  if (device_name.find("G18G") != std::string::npos) {
    if (head_dim == 128) return 8448u;
    if (head_dim == 256) return 1024u;
    return 0u;
  }
  if (device_name.find("G14C") != std::string::npos) {
    if (head_dim == 128) return 8448u;
    if (head_dim == 256) return 1024u;
    return 0u;
  }
  if (device_name.find("G16G") != std::string::npos) {
    return (head_dim == 128 || head_dim == 256) ? 1024u : 0u;
  }
  // G16S (Apple M4 Pro, 20 GPU cores): single-dispatch online-softmax covers
  // cache lengths strictly below the calibrated Split-K handoff
  // (sdpa_split_min_keys=320 for HD=128, sdpa_split_wide_min_keys=768 for
  // HD=256), replacing the slower native decode kernel without displacing
  // Split-K at longer contexts.
  if (device_name.find("G16S") != std::string::npos) {
    if (head_dim == 128) return 319u;
    if (head_dim == 256) return 767u;
    return 0u;
  }
  // BMG (Intel Arc Pro B60, ANV/xe): Qwen3-4B 4-bit decode A/B
  // (receipts/2026-12-08-b60-sdpa-online): online replaces the
  // SdpaDecodeNativeBF16Hd128 route below 512 keys (-47% decode GPU
  // busy at ctx~400) and beats Split-K in the 512..3071 band
  // (-10.0% at ctx~2000, -1.2% at ctx~3000); parity at ~4000 and
  // loss at 8000 cap the entry at the measured boundary 3071.
  // Numerics: not bit-exact vs split - max|dlogit| 1.41, mean KL
  // 3.05e-4, 0/325 argmax flips on the 5-prompt probe; one borderline
  // greedy flip observed at ctx~2000 over 128 tokens.
  // HD=256 (Qwen3.5-4B-4bit decode ABBA on the same B60,
  // omarchy-mplus-private docs/reports/w7Z-jw16-b60-hd256-online):
  // online beats the composed path +5.5% at ctx512 and +7.0% at
  // ctx2048, still beats Split-K +2.4% at ctx~2.4k, +1.9% at ctx~3.9k
  // and +0.9% at ctx~4.9k, parity at ctx~7.8k (48 legs, all greedy
  // token-identical). Cap at the last measured-positive boundary 5023.
  if (device_name.find("BMG") != std::string::npos) {
    if (head_dim == 128) return 3071u;
    if (head_dim == 256) return 5023u;
    return 0u;
  }
  // NVIDIA GeForce RTX 5060 Ti (proprietary driver 620.73.04, Blackwell):
  // without an entry the dense-KV decode SDPA decomposes to scalar
  // MatmulF32 gemv (~87 GB/s, ~40% of decode GPU time at ctx 8192 on
  // Qwen3.8-9B-mlx-4Bit). Forcing the online route end-to-end via
  // MLX_OMARCHY_SDPA_ONLINE=1 wins at every measured depth and grows
  // with k_len: +45.3% at ctx 2048 (78.0 vs 53.7 tok/s), +108% at
  // ctx 8192 (73.8 vs 35.5), ~3x at ctx 16384 (61.3 vs 20.1), all legs
  // greedy token-identical (digests e45271c689f6 / fbb9f471a202 /
  // 53b2749f7239, receipts/2026-12-13-w7x-sdpa-online-rtx5060ti). No
  // crossover observed - cap at 17408 covers 16K context plus 1K
  // generation headroom; extend after measuring longer.
  // HD=256 on the same part (proprietary 620.73.04, Qwen3.5-4B-4bit):
  // ONLINE_MAX_KEYS=0 vs 32768, 24 legs all greedy token-identical
  // (digest ecd8ff220800944a). ctx512 legs were noise-bound (co-tenant
  // window, arms interleaved): outputs identical but the tok/s delta
  // is unmeasured, and admission below ~2k keys is unmeasured on this
  // part - the shallowest clean win is ctx2048 (83.665 vs 58.70 tok/s
  // medians, non-overlapping legs, +42.5%). ctx8000 medians 105.275
  // vs 41.145 (+155.8%); ptok 7831, decode k_len window 7831-7959.
  // The win grows with k_len like HD128. ctx16384 is
  // hardware-infeasible on this 16GB card in both arms (composed hits
  // VK_ERROR_OUT_OF_DEVICE_MEMORY, online trips the host-spill
  // guard at ~17.15GB over the 17.1GB heap; ctx10000+ same), so the
  // measured ctx8000 group is the deep boundary - cap at its max
  // winning k_len 7959 = ptok 7831 + 128 decode tokens
  // (receipt w7Z-jw16-5060ti-hd256-online).
  if (device_name.find("RTX 5060 Ti") != std::string::npos) {
    if (head_dim == 128) return 17408u;
    if (head_dim == 256) return 7959u;
    return 0u;
  }
  // RADV GFX1201 (AMD Radeon RX 9070, Mesa 26.3.1): Qwen3-4B 4-bit
  // model ABBA at ctx 2048 (16 legs, all greedy token-identical,
  // digest 60b67d4bfa8b07e3, last-token logits bit-equal): online
  // beats the split-K default +15.8% decode tok/s (49.54 vs 42.78
  // medians). Kernel-level ABBA vs the part's own default route at
  // each depth (4 pairs, 300 iters/leg): +41.6% med at ctx 512,
  // +17.3% at 1024, +30.3% at 2048, +16.3% at 4096, +19.2% at 8192
  // (min-deltas +13.8%/+10.8% still positive); ctx 16384 is the first
  // crossover (min -15.6%) so the cap covers 8K context plus
  // 256-token generation headroom.
  // HD=256 (Qwen3.8-9B-mlx-4Bit outgate decode on the same part,
  // Mesa 26.3.1; receipts/2026-12-21-rx9070-sdpa-online-hd256):
  // with the rope fold forced off in both arms
  // (MLX_OMARCHY_SDPA_ONLINE_ROPE=0), ONLINE_MAX_KEYS=0 vs 65536
  // switches SdpaDecodeNativeOutgateBF16Hd256 vs
  // SdpaDecodeOnlineOutgateSg32BF16Hd256 (dispatch-census verified).
  // Online wins at every measured depth on real RADV: medians
  // (native -> online ms/tok) 15.78 -> 14.33 at ctx 512 (12 legs),
  // 15.46 -> 14.29 at 1024 (14), 15.64 -> 14.60 at 2048 (8),
  // 15.95 -> 15.13 at 8192 (8) — all legs greedy token-identical
  // (digests 79735d0c05b600fe / e5b8437117152c2e /
  // ff9d5199fe03c001 / 3adfa88bb0500305). The cap sits at the last
  // measured-positive boundary: ptok 8192 + 8 warmup + 128 decode =
  // k_len 8328. (The earlier 648 cap was measured on the host's
  // Apple iGPU through an unpinned Vulkan loader — see the receipt's
  // correction note.)
  // ctx 512 end-to-end is noise-level (-1.3% med) but never negative
  // kernel-level; receipts/2026-12-20-rx9070-sdpa-online.
  if (device_name.find("GFX1201") != std::string::npos) {
    if (head_dim == 128) return 8448u;
    if (head_dim == 256) return 8328u;
    return 0u;
  }
  return 0u;
}

inline bool sdpa_online_default(
    const std::string& device_name,
    uint32_t k_len,
    int head_dim = 128) {
  uint32_t max_keys = sdpa_online_max_keys(device_name, head_dim);
  return max_keys != 0u && k_len <= max_keys;
}

// Single-dispatch fused Q/K RMSNorm + RoPE + KV-cache write + online-softmax
// bf16 decode SDPA (shaders/sdpa_decode_online_rope.comp, HD=128 or HD=256,
// with optional fused output-gate epilogue).
// Largest cache length, in keys, up to which the fused route is the default
// on a part. 0 keeps separate FastRopeNormBF16 + SdpaDecodeOnlineBF16.
//
// G13C (Apple M1 Max, 32 GPU cores): Qwen3-4B 4-bit decode 5-pair ABBA atop
// #997 + #984 wins +1.42% (ctx 256, 5/5), +1.36% (ctx 512, 5/5, 104.68 tok/s),
// +1.63% (ctx 1024, 4/5), and +1.71% (ctx 2048, 5/5) with bit-identical greedy
// token IDs; capped at 2304 keys to match sdpa_online_max_keys(). HD=256 with
// the fused outgate epilogue (Qwen3.8-9B 4-bit, 4-arm ABBA on jw16) never
// loses to Split-K through k_len ~6184; capped at 6144 keys.
//
// G14C (Apple M2 Max, 38 GPU cores): 5-pair ABBA (MLX_OMARCHY_DEFER_TOKENS=0,
// bit-identical greedy token IDs):
// - HD=128 (Qwen3-4B 4-bit): +1.47% at ctx 512, and with G13CB4 wins across
//   ctx 1024..8192 (+11.14% at 1024, +9.55% at 2048, +5.69% at 4096, +13.62%
//   at 6144, +5.63% at 8192); capped at 8448 keys to match
//   sdpa_online_max_keys().
// - HD=256 with fused output-gate epilogue (Qwen3.8-2B 4-bit ctx 512: +1.39%,
//   150.87 -> 152.69 tok/s, 5/5; Qwen3.5-9B 4-bit ctx 512: +0.51%,
//   53.35 -> 53.62 tok/s, 5/5); plain HD=256 without outgate measured -0.34%
//   (1/5) so HD=256 defaults on only when paired with outgate, capped at 4096.
// G16G (Apple M4, #1448): HD=128 cap 1024; HD=256 only with the fused outgate
// epilogue, cap 4096 (the G13C/G14C shape rules).
inline uint32_t sdpa_online_rope_max_keys(
    const std::string& device_name,
    int head_dim = 128,
    bool has_outgate = false) {
  if (const char* env =
          omarchy::env_str("MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos)) {
    if (head_dim == 128) return 2304u;
    // G13C/G13D head width 256 with fused outgate: 4-arm ABBA on Qwen3.8-9B-4Bit
    // (jw16, Apple M1 Max, receipts/2026-12-21-g13c-sdpa-hd256-online-rope)
    // shows the fused route never loses to Split-K through k_len ~6184
    // (prompt 6144 + 40 decode): +2.1% at ~530 keys, +1.5% at ~2068,
    // ~parity from ~4116 up. Cap at the deepest measured prompt depth.
    if (head_dim == 256 && has_outgate) return 6144u;
    return 0u;
  }
  // G13G (13-inch M1) is excluded: the fused kernel's direct k_cache
  // write loses its write->read edge against the same-dispatch attention
  // read there, corrupting sequential decode once the KV offset passes
  // ~166 (issue omarchy-mlx#1365,
  // receipts/2026-12-01-g13g-sdpa-online-rope.md). An explicit
  // MLX_OMARCHY_SDPA_ONLINE_ROPE / _MAX_KEYS override still admits it.
  // G18G (Apple M6): HD=128 capped at 8448 keys to match
  // sdpa_online_max_keys().
  if (device_name.find("G18G") != std::string::npos) {
    if (head_dim == 128) return 8448u;
    if (head_dim == 256 && has_outgate) return 4096u;
  }
  // G17C (Apple M5 Max): admitted at the G13C shape rule ahead of
  // its ABBA for the w7C verification pass (G2 dispatch); sweep with
  // MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS.
  if (device_name.find("G17C") != std::string::npos) {
    if (head_dim == 128) return 2304u;
    if (head_dim == 256 && has_outgate) return 4096u;
    return 0u;
  }
  if (device_name.find("G14C") != std::string::npos) {
    if (head_dim == 128) return 8448u;
    if (head_dim == 256 && has_outgate) return 4096u;
  }
  if (device_name.find("G16G") != std::string::npos) {
    if (head_dim == 128) return 1024u;
    if (head_dim == 256 && has_outgate) return 4096u;
  }
  // G16S (Apple M4 Pro, 20 GPU cores): HD=256 with fused outgate epilogue
  // (split=1) beats the unfused native path below sdpa_split_wide_min_keys
  // (768 keys) on both Qwen3.5-4B (+4.0% at ctx 512) and Qwen3.6-35B-A3B
  // (+5.0% at ctx 512), 0-ULP bit-identical; plain HD=256 without outgate
  // also beats separate RoPE + SdpaDecodeOnline below 768 keys (Gemma-3-4B),
  // while Split-K stays active from 768 keys up and for HD=128.
  if (device_name.find("G16S") != std::string::npos) {
    if (head_dim == 256) return has_outgate ? 768u : 767u;
    return 0u;
  }
  // G16C (Apple M4 Max, 32-core bin, t6041): fused online-RoPE decode
  // beats the native HD=128 path by +4.97% on Qwen3-4B-4bit (103.09 vs
  // 98.20 tok/s, 4-pair interleaved ABBA, identical greedy ids through
  // 913 keys; the win decays to ~flat by ~2100 keys so the cap sits at
  // the measured region). HD=256 (Qwen3.8-2B outgate) measured +1.8% —
  // under the bar, unadmitted.
  // receipts/2026-12-11-w80-g16c-sdpa-online-rope.md
  if (device_name.find("G16C") != std::string::npos) {
    if (head_dim == 128) return 1024u;
    return 0u;
  }
  // RADV GFX1201 (AMD Radeon RX 9070, Mesa 26.3.1, RDNA4 eGPU on
  // aarch64): HD=256 with fused outgate epilogue (cap 7168 keys; 319 when the
  // native kernel is opted out),
  // and HD=128 without outgate (cap 1792 keys). The HD=256 arm
  // dispatches SdpaDecodeNativeRopeOutgateBF16Hd256
  // (sdpa_native_rope_hd256_part) — the composition-exact fused
  // rope+norm+KV-write+SDPA kernel, verified bit-identical to the
  // unfused FastRopeNormAppleBF16 x2 + SdpaDecodeNativeOutgateBF16Hd256
  // triple (zero differing logits over 40 decode steps, greedy
  // toksha identical at ctx 512/1024/1792/2048/4096/6144 and across a
  // mid-run fold disengagement at the 7168 bound, Qwen3.8-2B-4bit).
  // Matched ABBA vs env-forced unfused: ~103 -> ~111 tok/s at ctx 512,
  // ~99 -> ~107 at ctx 1792 (+8%), ~87 -> ~114 at ctx 2048 (+30%),
  // ~39 -> ~47 at ctx 4096 and ~33 -> ~39 at ctx 6144 (+20%). The earlier online-softmax arm it
  // supersedes stayed non-bit-exact past k_len ~540 (~1-2 bf16-ULP
  // reduction deltas flipping near-tie argmax) and was capped at
  // 319 keys. Bit-exactness note: the kernel spells the rope
  // exp2(-(i*log2e*beta)) literally because radv reassociates the
  // standalone's non-precise exp(-i*beta) to that exact form — a
  // semantically identical exp() spelling rounds differently
  // (measured +3 f32-ULP on inv_freq).
  // HD=128 (measured 2026-12-10, Qwen3-4B-4bit decode on the same part):
  // SdpaDecodeOnlineRopeSg32BF16Hd128 replaces SdpaDecodeNativeBF16Hd128
  // + FastRopeNormAppleBF16W128. Greedy toksha identical at ctx 512,
  // 1024, 1536 and 1792 (k_len up to ~1824) in both the plain and
  // coherent (SDPA_KV_COHERENT=1) arms; diverges from the unfused
  // composition by k_len ~1920, so admission caps at 1792. Matched
  // ABBA (env-forced on/off, same build): 10.7 vs 18.5 ms/tok median
  // at ctx 512 (+73% decode tok/s), 12.3 vs 18.2 at ctx 1792; the
  // remaining QmmVecQ4 kernels also profile ~20% lower with the rope
  // dispatches gone. The outgate HD=128 shape stays unmeasured.
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    if (head_dim == 256 && has_outgate)
      // The cap follows the kernel selection and its shared-array
      // bound (matrix_k = k_len <= 7168). With the native kernel opted
      // out (MLX_OMARCHY_SDPA_NATIVE_ROPE=0) the fold would fall back
      // to the non-bit-exact online-softmax arm, so it keeps the prior
      // 319-key bound.
      return sdpa_native_rope_hd256_part(device_name)
          ? kSdpaNativeRopeHd256MaxKeys
          : 319u;
    if (head_dim == 128 && !has_outgate) return 1792u;
    return 0u;
  }
  return 0u;
}

// Q-only rope fold into the 64-key value-phase split-K pass 1
// (sdpa_decode_split_p1v_bk64.comp -DSDPA_QROPE) or the plain 128-key
// pass 1 (sdpa_decode_split_p1.comp -DSDPA_QROPE): the query's
// rope_rms_norm runs inside the attention dispatch, deleting the rope
// dispatch and the Q round-trip once per layer. Measured NEGATIVE on
// G14C (M2D-4, 5-pair ABBA Qwen3-4B, bit-identical ids in all cells):
// -4.24% decode tok/s in the production window (k_len 1025..1088, the
// band between the online ceiling and the bk64 ceiling), -4.69% at
// ctx512 forced onto split+bk64, -5.51% at ctx2048 forced onto bk64 —
// the fold re-ropes the same four query rows in every 64-key block
// workgroup, and that redundant work costs more than the 36 saved rope
// dispatches. The plain-P1 hd128 variants measured NEGATIVE on G13C the
// same way (w85, 5-pair ABBA Qwen3-4B-4bit at ctx ~3.1k, ids identical):
// -2.5% decode tok/s (69.96 vs 71.79 mean) — 25 block workgroups re-rope
// the same query rows. Default off on every part;
// MLX_OMARCHY_SDPA_SPLIT_QROPE=0/1 overrides at plan scan time. Pure.
inline bool sdpa_split_qrope_default(
    const std::string& /*device_name*/,
    uint32_t /*k_len*/) {
  return false;
}

// coherent ValueCache reads for the online-rope decode kernels
// (-DSDPA_COHERENT_KV _coh twins): on G13G (Apple M1) the producer-direct
// KV window store lands through a writeonly Sum binding and this kernel's
// later-submission readonly load never sees it - the aliased
// writeonly/readonly drop fast_rope.comp documents, corrupting sequential
// decode past KV offset ~166 (omarchy-mlx#1365). coherent heals it and is
// free on G13G (+0.01% decode ABBA) but costs ~9% decode on G14C, so the
// twin is selected only where the defect lives;
// MLX_OMARCHY_SDPA_KV_COHERENT=0/1 overrides. Pure.
inline bool sdpa_kv_coherent_part(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_KV_COHERENT")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G13G") != std::string::npos;
}

inline bool sdpa_online_rope_default(
    const std::string& device_name,
    uint32_t k_len,
    int head_dim = 128,
    bool has_outgate = false) {
  uint32_t max_keys =
      sdpa_online_rope_max_keys(device_name, head_dim, has_outgate);
  return max_keys != 0u && k_len <= max_keys;
}

// Split-K factor for single-dispatch SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split.
// Targets ~32 WGs (1 full wave on 38-core G14C): split=4 for <=10 Q-heads
// (Qwen3.8-2B: 8 heads x 4 = 32 WGs) at k_len >= 128, split=2 for 11..20 Q-heads
// (Qwen3.5-9B: 16 heads x 2 = 32 WGs) at k_len >= 64.
// On 8-core G13G (Apple M1): split=2 for <=10 Q-heads (8 heads x 2 = 16 WGs,
// 2 WGs/core) at k_len >= 128 (+1.61% on Qwen3.8-2B; split=4 oversubscribes
// at -0.22%).
// G16G (Apple M4, #1448) follows the G13G/G18G rule: split=2 for <=10 Q-heads
// at k_len >= 128.
// MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT=0/1/2/4/8 overrides. Pure.
inline uint32_t sdpa_online_rope_split_default(
    const std::string& device_name,
    uint32_t heads,
    uint32_t k_len) {
  if (device_name.find("G13G") != std::string::npos ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G18G") != std::string::npos) {
    return (heads <= 10u && k_len >= 128u) ? 2u : 1u;
  }
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos)) {
    return (heads > 10u && heads <= 20u && k_len >= 64u) ? 2u : 1u;
  }
  if (device_name.find("G14C") == std::string::npos) {
    return 1u;
  }
  if (heads <= 10u && k_len >= 128u) {
    return 4u;
  }
  if (heads > 10u && heads <= 20u && k_len >= 64u) {
    return 2u;
  }
  return 1u;
}

// Fused SDPA output-gate epilogue (tail = Reshape(Transpose(SDPA)) *
// Sigmoid(gate), deleting CopyGeneral + Sigmoid + Multiply and 2 CDM barriers
// per gated full-attention layer; MLX_OMARCHY_SDPA_OUTGATE=0/1 overrides).
//
// G14C (Apple M2 Max, 38 GPU cores): 5-pair ABBA (MLX_OMARCHY_DEFER_TOKENS=0,
// bit-identical greedy token IDs): Qwen3.8-2B ctx 512 +0.82% (5/5, online) and
// ctx 2048 +0.38% (4/5, split-K); Qwen3.5-9B ctx 512 +0.50% (5/5) and ctx 2048
// +0.14% (3/5); Qwen3-4B non-gated flat (-0.12%).
// G13G (Apple M1, 8 GPU cores): paired with SDPA_ONLINE_ROPE on Qwen3.8-2B
// ctx 512 +1.48% solo (42.13 -> 42.75 tok/s, 3/3) and +1.61% with split=2.
// G13C (Apple M1 Max, 32 GPU cores): paired with GDN_COALESCED + GDN_SG32_FAST
// + SDPA_ONLINE_ROPE (HD=256, split=2) on Qwen3.5-9B 4-bit decode (exact macOS
// greedy token IDs).
// G16G (Apple M4, #1448): on with the fast-decode default set; the 2B row ran
// the new defaults end-to-end with token-identical output.
// G16S (Apple M4 Pro, 20 GPU cores): 3-pair ABBA paired with coalesced GDN
// decode wins +3.54% (ctx=1024, 80.49 -> 83.34 tok/s) and +3.37% (ctx=4096,
// 77.38 -> 79.99 tok/s) on Qwen3.5-4B-MLX-4bit (disjoint, 63/64 CPU-ref top-1
// agreement vs 61/64 baseline) and +1.45% (ctx=512, 79.26 -> 80.41 tok/s,
// disjoint, 0-ULP bit-identical greedy SHA1) on Qwen3.6-35B-A3B-4bit
// (receipts/2026-12-04-m4-pro-g16s-gdn-outgate).
// Other parts stay off until measured. G17C (Apple M5 Max) is admitted
// ahead of its ABBA for the w7C verification pass (G2 dispatch).
// RADV GFX1201 (RX 9070): on, scoped by sdpa_outgate_head_dim_ok below —
// the fused epilogue is measured only on the HD=256 decode route.
inline bool sdpa_outgate_default(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G16G") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G18G") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// Per-head_dim bound on the outgate default. RADV GFX1201 measured the
// fused epilogue only on the HD=256 fused online-rope decode route
// (+9.0% e2e, receipt
// receipts/2026-12-10-radv-gfx1201-sdpa-online-rope-outgate): on that
// part every outgate consumer (the GEMV-fold suppression and both
// plan scanners in fused_chain.cpp, resolve_sdpa_outgate in
// primitives.cpp) consults this bound, so HD=128 and tails that do not
// unwind to an HD=256 SDPA keep their pre-admission routes — the GEMV
// outgate fold included. An explicit MLX_OMARCHY_SDPA_OUTGATE request
// bypasses the scope (that is how the route was measured).
// Pure.
inline bool sdpa_outgate_head_dim_ok(
    const std::string& device_name,
    int head_dim) {
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    return head_dim == 256;
  }
  return true;
}

// SDPA out-transpose fold (fused_chain.cpp): the rows kernel can store the
// (1,S,H*D) layout directly and skip the transpose-copy dispatch, but each
// firing site keeps its own out buffer allocated and unwritten beside the
// new transpose buffer. On G13G that costs +0.30 GB peak on Qwen3-4B for a
// ~-0.5% prefill ABBA (a5519c0b..0c83dcfb, jwm1, 2026-11-30): off on that
// part until the retention is fixed; every other part keeps the fold.
inline bool sdpa_transpose_default(const std::string& device_name) {
  return device_name.find("G13G") == std::string::npos;
}

// Width-256 value-phase pass 1 (shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=4 -DHD=256): the Qwen3.5 and Qwen3.8 full-attention layers. Four query heads per
// key-value head only (the partial-sum tile for eight would not fit in shared memory), and V element offset, head stride and key stride multiples of 8 (16-byte
// loads). Flag values: unset follows the per-chip default below; "0" keeps the old pass 1 at every length; any other non-empty value selects the variant.
//
// Per-chip default: pass 1 launches one workgroup per key-value head and 128-key block, and the variant wins while that count is at most a per-chip limit and
// loses above it: 16 on G13G and 64 on G13C, two workgroups per GPU core (8 and 32 cores). The limit is the measured rule, not a fit: every op row (random bf16, one
// decode query, forced flag, ABBA blocks) sorts that way at 1, 2, 3, 4 and 8 key-value heads, and it is one block wide (1 key-value head on G13G: +26.68 percent at
// 2048 keys, 16 workgroups, then -6.91 at 2049, 17; on G13C: +22.48 at 8192 keys, 64, then -5.62 at 8193, 65). A decode step at context N attends N + 1 keys, so the
// model's own call crosses a block boundary one token early; measured in that call: Qwen3.8-2B (2 key-value heads) on G13C +28.42 percent at 3073 keys (50
// workgroups) and -7.06 at 4097 (66), Qwen3.8-9B (4 key-value heads) +30.99 at 1537 (52) and -7.78 at 2049 (68), on G13G the 2B +29.57 at 769 (14) and -8.19 at 1025 (18),
// the 9B +30.62 at 385 (16) and -13.95 at 769 (28). Decode rows and the full table are in receipts/2026-11-12-sdpa-hd256-kv-heads-budget. The count assumes 128-key blocks,
// which is what these parts run (the 64-key block route is off by default there).
//   G14C (M2 Max): 68. Op rows on the M2 Max (receipts/2026-11-14-g14c-sdpa-hd256-pv-limit) win +19 to +29 percent from 32 workgroups up to 68 and lose -10 to -16 percent
//   from 69 up. The edge is one block wide at 1 key-value head (+19.03 percent at 8704 keys, 68 workgroups, then -12.79 at 8832, 69); 4 key-value heads win at 64 and 68, 2 key-value
//   heads win at 64 (and 34 and 66 in the model rows) and both lose at 76, the first count tried above 68. The 68 is not two workgroups per core; it is the measured edge. Models: Qwen3.8-2B +3.4 percent at 512 and +4.66 at 2048 context, Qwen3.8-9B +1.57 and +1.47.
//   G15S (M3 Pro, 14-core GPU): 36. Op rows at 2 key-value heads (8 query heads): the variant is faster than the old pass 1 through 2304 keys (18 blocks, 36 workgroups;
//   independent 94.8 to 103.2 against 132.9 to 138.9) and slower from 2305 (19 blocks, 38 workgroups; 156.8 to 160.1 against 132.8 to 139.0) (receipts/2026-11-22-m3-pro-g15s-sdpa-split).
//   Every other part: no default (the width-128 variant's default is measured; the width-256 one is not).
inline uint32_t sdpa_split_pv_wide_max_workgroups(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_SDPA_HD256_PV_LIMIT")) {
    return static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
  }
  if (device_name.find("G13G") != std::string::npos) return 16u;
  if ((device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos)) return 64u;
  if (device_name.find("G14C") != std::string::npos) return 68u;
  if (device_name.find("G17C") != std::string::npos) return 68u;  // initial value matching G14C (same Max class) pending calibration on M5
  if (device_name.find("G15S") != std::string::npos) return 36u;
  // No-gating default (2026-11-25): an unlisted part takes the
  // newest-class measured workgroup limit (the Max-class 68) instead
  // of never selecting the variant.
  return 68u;
}

inline bool sdpa_split_pv_wide(int head_dim, uint32_t group, uint32_t kv_heads, int pv_env, uint32_t k_len, const std::string& device_name,
                               uint32_t v_offset, int64_t v_head_stride, int64_t v_key_stride) {
  if (!(head_dim == 256 && group == 4u && v_offset % 8u == 0u && v_head_stride % 8 == 0 && v_key_stride % 8 == 0)) {
    return false;
  }
  if (pv_env > 0) {
    return true;
  }
  if (pv_env != 0) {  // unset: the per-chip workgroup limit
    uint64_t workgroups = static_cast<uint64_t>(kv_heads) * ((static_cast<uint64_t>(k_len) + 127u) / 128u);
    uint32_t limit = sdpa_split_pv_wide_max_workgroups(device_name);
    return workgroups != 0 && workgroups <= limit;  // no heads or no keys never selects it; a part with limit 0 never does either
  }
  return false;  // "0"
}

// Fused GEMV groups (MLX_OMARCHY_FUSED_GEMV) with the variable unset: the parts where the route defaults off because
// the per-node decode GEMV was measured faster than the fused groups:
//   G16G (Apple M4, Honeykrisp Apple9 port): 2026-11-01 calibration.
//   G14C (14-inch Apple M2 Max): Qwen3.8-2B 4-bit decode (5-pair ABBA, bit-identical tokens, FUSED_GEMV=0 vs unset):
//     ctx128 +3.51% (7.8867 -> 7.6186 ms/tok, 5/5), ctx512 +1.98% (7.9255 -> 7.7665 ms/tok, 5/5), ctx2048 +0.41% (8.1436 -> 8.1300 ms/tok, 5/5).
//   BMG G21 (Intel Arc Pro B60 eGPU, ANV/xe): Qwen3.8-9B 4-bit decode ctx512,
//     FUSED_GEMV=0 vs unset, bit-identical tokens: +53% (44.55 vs 29.15 tok/s).
//     Every fused Q4 dispatch pays the cross-workgroup ticket
//     (memoryBarrierBuffer + single-counter atomicAdd + last-WG serial
//     epilogue), which costs ~150-200us per dispatch on ANV while the same
//     R2S8W2 inner loop unfused streams at ~370 GB/s.
// The trio (MLX_OMARCHY_FUSED_TRIO) keeps its default on every part: on G16G the numerics gate found that the
// standalone trio kernels move Qwen2.5-0.5B perplexity away from the reference.
// Keyed on the device name so an unmeasured part keeps the route on; callers pass the executing device's name
// (fused_route_enabled). An explicit setting wins. Pure.
inline bool fused_gemv_off_default_part(const std::string& device_name) {
  return device_name.find("G16G") != std::string::npos ||
      device_name.find("G14C") != std::string::npos ||
      device_name.find("BMG") != std::string::npos;
}

// Single-member residual-Add epilogue GEMV groups
// (MLX_OMARCHY_QMM_EPILOGUE_GEMV unset): parts where the multi-weight
// fused GEMV fold defaults off. The measured G14C loss on the fused GEMV route is the
// multi-weight x-sharing fold; a single-member group carrying an Add
// epilogue only ever removes dispatches, so those plan on their own
// route. MLX_OMARCHY_QMM_EPILOGUE_GEMV=0/1 overrides. Pure.
// BMG exception: on ANV/xe the residual-norm epilogue's ticket costs
// more than the composed fallback — Qwen3.8-9B ctx512 epilogue-only
// (FUSED_GEMV=0 + QMM_EPILOGUE_GEMV=1) measured 35.3 tok/s vs 44.6
// fully unfused, so BMG keeps epilogue groups off too.
inline bool gemv_epilogue_only_part(const std::string& device_name) {
  return fused_gemv_off_default_part(device_name) &&
      device_name.find("BMG") == std::string::npos;
}

// Balanced multi-member GEMV groups on parts where general
// multi-weight FUSED_GEMV defaults off (G14C): admits 3-member bf16
// groups whose output widths are all >= 512 and within an 8:1 max/min
// ratio (e.g. Qwen3-4B 4096/1024/1024, Qwen3.8-2B 4096/512/512,
// Qwen3.8-9B 8192/1024/1024), and balanced 2-member pairs
// (gemv_balanced_pair_widths_ok). Pure.
inline bool gemv_balanced_qkv_part(const std::string& device_name) {
  return device_name.find("G14C") != std::string::npos;
}

// Paired 128-half-workgroup RMSNorm (RMSNorm + RMSNorm fold into
// FastRmsNormPair128BF16): bit-identical to the two solo dispatches and
// strictly fewer launches (457 -> 439 dispatches/token on the 2B decode
// tape), so the only question is launch-vs-work balance. The G14C
// paired ABBA measured it neutral-to-negative (DEC-29): -0.52%/-0.31%
// on 2B, +0.20%/-0.05% on 4B — the saved launches were not the
// bottleneck, so no part defaults it on. Parts admit it via their own
// ABBA; MLX_OMARCHY_NORM_PAIR128=1/0 overrides on any part. Pure.
inline bool norm_pair128_default_part(const std::string&) {
  return false;
}

// Zero-barrier 64-thread paired bf16 RMSNorm + RoPE (FastRopeNormPairSg128BF16)
// for head_dim == 128: exact subgroupShuffleXor 128-element tree reduction
// (0-ULP bit-identical to FastRopeNormBF16W128). Default on for G16S;
// MLX_OMARCHY_ROPE_NORM_PAIR=0/1 and MLX_OMARCHY_ROPE_NORM_PAIR_SG128=0/1
// override. Pure.
inline bool rope_norm_pair_sg128_default_part(const std::string& device_name) {
  return device_name.find("G16S") != std::string::npos;
}

// Paired bf16 rope+RMSNorm at decode rows (seq_len == 1) — including the
// partial-rotary passthrough (dims < D). On the RTX 5060 Ti the 12 -> 6
// rope-norm dispatch cut lands on the Thunderbolt-bound host-emit path:
// matched 4-pair ABBA MLX_OMARCHY_ROPE_NORM_PAIR=1 vs =0 on
// Qwen3.8-2B-4bit measured ~209.2 vs ~207.2 med decode_tps (+~1%) with
// ids_sha256_16 identical on every leg. Default on only where verified;
// MLX_OMARCHY_ROPE_NORM_PAIR=0/1 overrides on any part. Pure.
inline bool rope_norm_pair_decode_default_part(const std::string& device_name) {
  return device_name.find("NVIDIA GeForce RTX 5060 Ti") != std::string::npos;
}

// Zero-barrier 256-thread (8x subgroup-32) single-input fused bf16 RMSNorm +
// full-width half-split RoPE for head_dim == 128 (FastRopeNormSg128BF16):
// the same subgroupShuffleXor 128-element tree, 0-ULP bit-identical to
// FastRopeNormBF16W128, at 8 rows per workgroup. Default on for the parts
// whose paired ABBA lands positive (G13C, G16S, and RADV GFX1201: RX 9070
// Qwen3-4B prefill -30.0% kernel time 100.73->70.51 ms, +4.16% disjoint
// prefill at ctx=449, +2.11% at ctx=1345, 0-ULP bit-exact);
// MLX_OMARCHY_ROPE_NORM_SG128=0/1 overrides on any part. Pure.
inline bool rope_norm_sg128_default_part(const std::string& device_name) {
  return device_name.find("G13C") != std::string::npos ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("RADV GFX1201") != std::string::npos;
}

// The 128-wide subgroup norm at the fused rope+norm dispatch
// (FastRopeNormAppleBF16) defaults on only where its paired ABBA
// landed. The rope site is the one 128 consumer the shared shape guard
// never serves: the gated/scaled kernels and the GDN epilogue measured
// slower at 128 on G13C (NormApple3, the note at
// apple_norm_shape_selected), so this predicate is consulted only where
// RoPE::eval_gpu fuses the norm. G13C (16-inch M1 Max): measured for
// receipts/20261125T-w7T-m1md5. G13G (13-inch M1): +0.30% on 4B ctx512 and
// stacks in +8.19%/+8.23% 5/5 ABBA on 2B. G18G (Apple M6): the 128-lane
// class sits below the mesa#737 lanes 128-255 uniform-load defect; the G18G
// enablement is guarded by the M6 ABBA in this branch. Discrete GPUs admit
// it by capability (DEC-18): the subgroup probe at the call site still
// gates, and on a subgroup-64 part the pipeline pins requiredSubgroupSize = 32.
// MLX_OMARCHY_NORM_APPLE_128=1/0 overrides on any part. Pure.
inline bool norm_apple_128_default_part(
    const std::string& device_name,
    VkPhysicalDeviceType physical_type =
        VK_PHYSICAL_DEVICE_TYPE_OTHER) {
  return (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G18G") != std::string::npos ||
      physical_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
}

// The *NormApple* subgroup-tree sites selected through
// apple_norm_enabled (standalone FastRmsNormApple, FastAddRmsNormApple,
// gated/scaled norms, non-128 fused rope+norm) with
// MLX_OMARCHY_NORM_APPLE unset: parts where the apple row reduction
// defaults off because the deployed kernels were measured faster:
//   BMG G21 (Intel Arc Pro B60 eGPU, ANV/xe): Qwen3.5-2B-MLX-4bit decode
//     (4-pair interleaved ABBA, NORM_APPLE=1 vs rule default):
//     +7.7% (72.0-72.9 -> 77.0-78.6 tok/s). The D=128 rope+norm site is
//     NOT covered: FastRopeNormAppleBF16W128 beats the composed W128
//     build on ANV (Qwen3-4B-4bit ABBA, +5-9%), so
//     apple_norm_128_allowed keeps its own part rule.
// Env contract: MLX_OMARCHY_NORM_APPLE=1 opts back in, =0 off. Pure.
// Zero-barrier 4-rows/WG subgroup-32 bf16 RMSNormGated / RMSNormScaled
// (shaders/fast_norm_gated_sg128.comp, row_length == 128, 0-ULP bit-identical
// to FastNormGatedOnlyBF16 / FastNormGatedBF16).
// - G16S: all row counts (prior default).
// - G14C (Apple M2 Max): rows >= 2048 (4-pair ABBA wins; rows <= 1024 stay
//   on 1-row/WG to avoid under-filling 38 cores).
// - RADV GFX1201 (AMD RX 9070): rows >= 4096 (4-pair ABBA wins; rows <= 2048
//   stay on 1-row/WG to avoid under-filling 56 CUs).
// MLX_OMARCHY_NORM_GATED_SG128=0/1 overrides on any part/row count. Pure.
inline bool norm_gated_sg128_default(
    const std::string& device_name, size_t rows) {
  if (device_name.find("G16S") != std::string::npos) {
    return true;
  }
  if (device_name.find("G14C") != std::string::npos) {
    return rows >= 2048u;
  }
  if (device_name.find("RADV GFX1201") != std::string::npos) {
    return rows >= 4096u;
  }
  return false;
}

inline bool norm_apple_off_default_part(const std::string& device_name) {
  return device_name.find("BMG") != std::string::npos;
}

inline bool gemv_balanced_qkv_widths_ok(const std::vector<int64_t>& widths) {
  if (widths.size() != 3) {
    return false;
  }
  int64_t min_w = widths[0];
  int64_t max_w = widths[0];
  for (int64_t w : widths) {
    if (w < 512) {
      return false;
    }
    if (w < min_w) {
      min_w = w;
    }
    if (w > max_w) {
      max_w = w;
    }
  }
  return max_w <= min_w * 8;
}

// A consecutive 2-member slice plans as its own GEMV dispatch when its
// output widths sit within a 4:1 ratio: MLP gate/up pairs (equal
// widths) and the two pairs a 4-member GDN in_proj window splits into
// (e.g. [6144, 2048] + [16, 16]). Pure.
inline bool gemv_balanced_pair_widths_ok(int64_t a, int64_t b) {
  if (a <= 0 || b <= 0) {
    return false;
  }
  const int64_t lo = a < b ? a : b;
  const int64_t hi = a < b ? b : a;
  return hi <= lo * 4;
}

// Pruned greedy vocabulary head (MLX_OMARCHY_NO_GREEDY_PRUNE in mlx-lm's _greedy_head):
// historically defaulted off on G14C when K=2048 ran the 8-stage QmmVecGreedyBF16
// kernel; G14C now routes through the 3-dispatch QmmVecGreedyWordBF16 path
// (greedy_word_over_staged_part), which beats the 8-stage K=2048 path by +8.08%
// (5/5 wins) and stacks with balanced-pair SwiGLU for +4.72% at ctx512 and
// +4.48% at ctx2048 over origin/main's composed tail (5/5 wins, bit-identical).
// No part defaults off now. Pure.
inline bool greedy_prune_off_default_part(const std::string& device_name) {
  (void)device_name;
  return false;
}

inline bool greedy_prune_enabled(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_NO_GREEDY_PRUNE")) {
    if (std::strcmp(env, "1") == 0) {
      return false;
    }
    if (std::strcmp(env, "0") == 0) {
      return true;
    }
  }
  return !greedy_prune_off_default_part(device_name);
}

// 3-dispatch QmmVecGreedyWordBF16 over the 8-stage K=2048 QmmVecGreedyBF16 path
// inside GreedyQuantizedArgmax::eval_gpu: on G14C (Apple M2 Max) the 3-dispatch
// word route runs geometry.word (QmmVecQ4WordSubgroupBF16R2S8W2) plus two tiny
// chunk/combine dispatches, beating the 8-stage staged path by +8.08% (5/5 wins)
// and matching/edging the 5-dispatch composed tail with bit-identical token IDs.
// On G13G (Apple M1) Qwen3.8-2B ctx 512 it wins +1.69% solo (42.13 -> 42.84
// tok/s, bit-exact 4784df039da0).
// On G13C (Apple M1 Max, 16-inch) Qwen3.8-2B (5-pair ABBA, DT=0, Mesa
// 53ad9af1, receipts/2026-11-27-g13c-greedy-word-2b-abba.md) it wins +44.38%
// at ctx 512 (116.595 -> 168.342 tok/s, 5/5, power_off 38 -> 0, bit-exact
// 2f4697d06db73dba) and +44.42% at ctx 2048 (111.240 -> 160.651 tok/s, 5/5,
// power_off 55 -> 0, bit-exact 93a61074d50a2788).
// On G18G (Apple M6) enabled with the fast-decode set,
// receipts/2026-11-29-g18g-fastdecode. On G16G (Apple M4, #1448) enabled with
// the same set: the 2B 4-bit decode row ran 82.16 tok/s median,
// token-identical across 10 runs.
// On G16S (Apple M4 Pro, kernel 7.3.0-11, Borealis) Qwen3.8-2B-4bit
// (4-pair interleaved ABBA, warm, decode ctx ~512+64) it wins +14.9%
// (144.0 -> 165.6 tok/s, 4/4 wins, bit-identical decode digest);
// receipts/2026-12-11-g16s-greedy-word.md.
// On G17S (Apple M5 Pro, kernel 7.3.0-17, Borealis 78d870ebcc)
// Qwen3.8-2B-4bit (4-pair interleaved ABBA, warm, decode ctx ~512+64)
// it wins +11.38% (171.671 -> 191.205 tok/s, 4/4 wins, min-B > max-A,
// bit-identical decode digest); receipts/2026-12-12-w99-g17s-greedy-word.md.
// On G13S (Apple M1 Pro, kernel 7.3.0-11, Borealis) Qwen3.8-2B-4bit
// (env-forced interleaved ABBA, 3 cycles x 64 tok decode) it wins +14.7%
// (74.91 -> 85.93 tok/s, bit-identical greedy ids);
// receipts/2026-12-12-w7w-g13s-greedy-word.md.
// G16G de-admitted: on wheel +f7c556d / Borealis 78d870ebcc the staged
// path beats the word route — 4-pair interleaved ABBA, Qwen3.8-2B-4bit,
// env-forced 0 vs default: +3.8% decode at pf512/gen64 (95.68 vs 92.25
// tok/s med, 0/8 leg overlap) and +3.3% at pf256/gen128 (93.93 vs 90.95),
// greedy ids_sha identical on every leg (receipts/2026-12-12-w95-g16g-rsi1/).
// MLX_OMARCHY_GREEDY_WORD=1/0 overrides on any part. Pure.
inline bool greedy_word_over_staged_part(const std::string& device_name) {
  return device_name.find("NVIDIA GeForce RTX 5060 Ti") != std::string::npos ||
      device_name.find("G14C") != std::string::npos ||
      device_name.find("G13G") != std::string::npos ||
      device_name.find("G13S") != std::string::npos ||
      (device_name.find("G13C") != std::string::npos || device_name.find("G13D") != std::string::npos) ||
      device_name.find("G16S") != std::string::npos ||
      device_name.find("G17S") != std::string::npos ||
      device_name.find("G17C") != std::string::npos ||
      device_name.find("G18G") != std::string::npos;
}

inline bool greedy_word_preferred(const std::string& device_name) {
  if (const char* env = omarchy::env_str("MLX_OMARCHY_GREEDY_WORD")) {
    if (std::strcmp(env, "1") == 0) {
      return true;
    }
    if (std::strcmp(env, "0") == 0) {
      return false;
    }
  }
  return greedy_word_over_staged_part(device_name);
}

// Dense f32 cooperative-matrix tile (shaders/matmul_coopmat.comp, 32x32 output
// tile as a 4x4 grid of 8x8 MMA accumulators): every k += 8 step stages a 32x8
// A patch + 8x32 B patch and issues all 16 coopMatMulAdd instructions on one
// 32-lane workgroup. When either M or N is smaller than 16 (e.g. skinny
// decode shapes M=2..8, N=1, K=2304), >75%-99.8% of the 32x32 MMA tile is
// masked out and small-M, N=1 dispatches collapse to grid=(1, 1, 1) on a
// single GPU core (928 us on M1 Max / 1966 us on M5 Max). Require at least
// 16 rows and 16 columns so coopmat keeps square/prefill GEMMs where it wins
// while narrow shapes route to the 16x16 tiled kernel. Pure.
inline constexpr bool matmul_f32_coopmat_admitted(uint32_t m, uint32_t n) {
  return m >= 16u && n >= 16u;
}

// Dense bf16 matmul in the linear-layer orientation (row-major lhs, transposed rhs, alpha 1) where both the scalar-FMA kernel
// (MatmulBf16Fma) and the bf16 cooperative-matrix tile (MatmulBF16Coopmat) qualify: the parts where the FMA kernel is the default,
// because it was measured faster at the linear-layer shapes and in bf16 prefill:
//   G16G (Apple M4, Honeykrisp Apple9 port with VK_KHR_cooperative_matrix): receipts/2026-11-01-m4-cooperative-matrix-default.
// Elsewhere the cooperative matrix keeps the pick (receipts/2026-09-12-prefill-fma-qualify). Attention-shaped matmuls are not affected.
// Keyed on the device name so an unmeasured part keeps the cooperative matrix; dispatch_matmul passes the executing device's name.
// MLX_OMARCHY_MATMUL_BF16_FMA_OVER_COOPMAT=0/1 overrides on any part. Pure.
inline bool matmul_bf16_fma_over_coopmat_part(const std::string& device_name) {
  if (const char* env =
          omarchy::env_str("MLX_OMARCHY_MATMUL_BF16_FMA_OVER_COOPMAT")) {
    return env[0] != '\0' && std::strcmp(env, "0") != 0;
  }
  return device_name.find("G16G") != std::string::npos;
}

// Forward RoPE in the half-split form with MLX_OMARCHY_NO_ROPE_HALF_SPLIT unset: the parts where the half-split builds
// (FastRope{,Freqs}HalfSplit{BF16,F16}) are the default, because the general kernel's code size was measured to dominate
// a decode-sized RoPE dispatch there:
//   G16G (Apple M4, Honeykrisp Apple9 port): receipts/2026-11-01-m4-rope-half-split.
// The output is bit-identical to the general builds on every part; RoPE::eval_gpu passes the executing
// device's name. An explicit setting wins. Pure.
inline bool rope_half_split_default_part(const std::string& device_name) {
  (void)device_name;
  // No-gating default (2026-11-25): the half-split builds are
  // bit-identical to the general ones and measured faster where they
  // ran (G16G); no part measured a loss.
  return true;
}

// The value of MLX_OMARCHY_NO_ROPE_HALF_SPLIT (nullptr when unset) -> 0: general builds on every part, 1: half-split builds
// on every part, -1: follow rope_half_split_default_part. Only 1, on, true and yes (any case) select the general builds, and
// only "0" forces the half-split builds; any other value, including an empty one, false, off and no, counts as unset, so a
// value that reads as "leave it alone" never puts an unmeasured part on the route. Pure.
inline int rope_half_split_setting(const char* value) {
  if (value == nullptr) {
    return -1;
  }
  std::string v(value);
  for (char& c : v) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  if (v == "1" || v == "on" || v == "true" || v == "yes") {
    return 0;
  }
  return v == "0" ? 1 : -1;
}

// MessageGatePreDown pair/token builds (inkling_message_gate_pre_down_*.comp):
// measured faster only on Apple G13G (M1); on G17C (M5 Max) the pair build
// regressed decode ~27% vs the row kernel. Unset MLX_OMARCHY_MG_PREDOWN keeps
// the row kernel off measured parts; row|token|tile|pair pins still apply
// everywhere for re-evaluation. Pure.
inline bool inkling_mg_predown_fast_part(const std::string& device_name) {
  return device_name.find("G13G") != std::string::npos;
}

// One-dispatch decode SDPA gate inputs (omarchy-mlx#985): the values
// ScaledDotProductAttention::eval_gpu checks ahead of the onedisp dispatch,
// lifted so the refusal reason is one pure function the route and its tests
// share. The gate fires only when env_on holds (MLX_OMARCHY_SDPA_ONEDISP is
// an opt-in route); the other fields mirror the call-site clauses in order.
struct SdpaOnedispGate {
  bool env_on;
  bool device_ready;
  bool decode_env_allows;
  bool dtypes_bf16;
  size_t inputs;
  bool has_sinks;
  bool output_logsumexp;
  int batch;
  int q_len;
  int heads;
  int kv_heads;
  int head_dim;
  int v_dim;
  int64_t k_len;
  bool qkv_nonneg_strides;
  bool last_strides_unit;
  bool kv_strides_aligned;
};

// The first clause of the onedisp gate that declines, or nullptr when the
// call may dispatch. Short-circuit order matches the eval_gpu gate so the
// named reason is the condition that actually vetoed the route.
inline const char* sdpa_onedisp_refusal(const SdpaOnedispGate& g) {
  if (!g.env_on) {
    return "env";
  }
  if (!g.device_ready) {
    return "device";
  }
  if (!g.decode_env_allows) {
    return "decode_env";
  }
  if (!g.dtypes_bf16) {
    return "dtype";
  }
  if (g.inputs != 3u) {
    return "inputs";
  }
  if (g.has_sinks) {
    return "sinks";
  }
  if (g.output_logsumexp) {
    return "logsumexp";
  }
  if (g.batch != 1) {
    return "batch";
  }
  if (g.q_len != 1) {
    return "q_len";
  }
  if (g.heads != 32 || g.kv_heads != 8) {
    return "heads";
  }
  if (g.head_dim != 128 || g.v_dim != g.head_dim) {
    return "head_dim";
  }
  if (g.k_len < 512 || g.k_len > 640) {
    return "k_len";
  }
  if (!g.qkv_nonneg_strides) {
    return "strides";
  }
  if (!g.last_strides_unit) {
    return "stride3";
  }
  if (!g.kv_strides_aligned) {
    return "kv_strides4";
  }
  return nullptr;
}

// Whether the R2 (2-rows/lane) vec4 pre-down twin takes the default on a
// part. BMG (Intel Arc Pro B60, ANV/xe) keeps the plain vec4 build: on
// Inkling-2-Mini-4bit decode the R2 twin measured -2.5% tok/s vs plain vec4
// in a matched 8-leg ABBA (16.99 vs 17.42 median, all greedy ids
// identical), so BMG does not take it by default.
// MLX_OMARCHY_INKLING_MG_PREDOWN_R2=1 opts the R2 twin in, =0 forces the
// plain vec4 build, on any part. Pure. Read through omarchy::env_str with
// the old "only 0 disables" rule: an unset or empty value takes the part
// default (an empty string does not turn R2 off).
inline bool inkling_mg_predown_r2_default_part(const std::string& device_name) {
  const char* env = env_str("MLX_OMARCHY_INKLING_MG_PREDOWN_R2");
  if (env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0;
  }
  return device_name.find("BMG") == std::string::npos;
}

} // namespace mlx::core::omarchy
