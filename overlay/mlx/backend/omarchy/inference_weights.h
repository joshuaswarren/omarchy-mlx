// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vulkan/vulkan.h>

namespace mlx::core::omarchy {

inline uint32_t staging_memory_type(
    const VkPhysicalDeviceMemoryProperties& memory,
    uint32_t types) {
  uint32_t fallback = UINT32_MAX;
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto& type = memory.memoryTypes[i];
    if (!(types & (1u << i)) ||
        !(type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
        (memory.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
      continue;
    }
    if (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
      return i;
    }
    fallback = i;
  }
  return fallback;
}

// The largest pure DEVICE_LOCAL memory type (true VRAM: device local and
// not host visible). UINT32_MAX when the device has none. Ties keep the
// first match.
inline uint32_t local_device_memory_type(
    const VkPhysicalDeviceMemoryProperties& memory,
    uint32_t types) {
  uint32_t best = UINT32_MAX;
  VkDeviceSize best_size = 0;
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto& type = memory.memoryTypes[i];
    if (!(types & (1u << i)) ||
        !(type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
        (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
        !(memory.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
      continue;
    }
    const auto& heap = memory.memoryHeaps[type.heapIndex];
    if (best == UINT32_MAX || heap.size > best_size) {
      best = i;
      best_size = heap.size;
    }
  }
  return best;
}

// True when the device exposes any device-local memory type the host can
// map: a resizable-bar aperture or unified memory. A card behind a link
// without one (Thunderbolt dGPU) splits memory into pure VRAM and host-only
// GTT, so mapped weight buffers land in GTT and fail allocation far below
// real VRAM; such a card must take the DMA-upload weight path.
inline bool mapped_device_local_memory_type(
    const VkPhysicalDeviceMemoryProperties& memory) {
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto& type = memory.memoryTypes[i];
    if ((type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
        (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
        (memory.memoryHeaps[type.heapIndex].flags &
         VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
      return true;
    }
  }
  return false;
}

// Where inference weights live on a discrete GPU.
//
// The card memory a driver exposes is not always the card memory a model
// needs: a discrete card behind a link without a large bar aperture shows a
// small device-local heap (a few hundred MiB) while its real memory stays
// unreachable, and a bar-mapped card shows one large host-visible
// device-local heap. Placing a model in the first device-local type that
// matches then fills the small heap and fails the allocation.
//
// So the choice is budget aware: this process's live weight bytes plus the
// request plus a headroom margin must fit in the heap. The largest pure
// device-local heap is preferred when the budget fits it, then the largest
// host-visible device-local heap, and UINT32_MAX when neither can - the
// caller then keeps the weights in host memory and the card still runs the
// compute.
//
// Integrated GPUs never take this path: they keep the mapped weights.
inline constexpr size_t kWeightHeapHeadroomBytes = 64ull * 1024 * 1024;

inline size_t saturating_add(size_t a, size_t b) {
  return a > std::numeric_limits<size_t>::max() - b
      ? std::numeric_limits<size_t>::max()
      : a + b;
}

// Hybrid offload (MLX_OMARCHY_HYBRID_OFFLOAD=1). A discrete card whose
// weights do not all fit VRAM otherwise splits all-or-nothing per load
// gate call: the budget check fills the heap until it refuses, the rest
// of the model lands in host memory, and the KV residency gate then sees
// a full card and routes the KV cache to host too. Hybrid offload turns
// the fill into a planned split instead: each weight takes the card only
// while the card weights so far, this request, the KV reserve, and the
// standard headroom fit the device-local heap; the remainder stays
// host-resident (the GPU still executes every weight, reading the host
// buffers over the bus) so the KV cache and activations keep their room
// and stay device-local.
inline bool hybrid_offload_enabled() {
  const char* v = std::getenv("MLX_OMARCHY_HYBRID_OFFLOAD");
  if (v == nullptr) {
    return false;
  }
  std::string lower;
  for (const char* p = v; *p != '\0'; ++p) {
    lower.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
  }
  return lower == "1" || lower == "on" || lower == "true" || lower == "yes";
}

// Device-local bytes held back from the hybrid weight fill for the KV
// cache and activations (MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES, default
// 1 GiB). Parsed like the allocator's MB knobs: malformed or negative
// values fall back to the default, never to 0 — a zero reserve would let
// the fill strand the KV cache on the host it exists to protect.
inline constexpr size_t kHybridKvReserveDefaultBytes = 1ull << 30;

inline size_t hybrid_kv_reserve_bytes() {
  const char* v = std::getenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES");
  if (v == nullptr || *v == '\0') {
    return kHybridKvReserveDefaultBytes;
  }
  char* end = nullptr;
  errno = 0;
  const long long parsed = std::strtoll(v, &end, 10);
  // ERANGE catches a value that overflowed long long: strtoll returns
  // LLONG_MAX with *end == '\0', which would otherwise become a reserve
  // no heap can satisfy and silently disable the card fill.
  if (errno == ERANGE || end == v || *end != '\0' || parsed <= 0) {
    return kHybridKvReserveDefaultBytes;
  }
  return static_cast<size_t>(parsed);
}

// The live-bytes budget the weight fill charges in hybrid mode: card
// weights so far plus the KV reserve. Non-hybrid callers keep charging
// every weight byte, which is the same number today because every
// inference weight is device-local outside hybrid offload.
inline size_t hybrid_weight_budget_bytes(
    size_t device_local_weight_bytes, size_t kv_reserve_bytes) {
  return saturating_add(device_local_weight_bytes, kv_reserve_bytes);
}

inline uint32_t weight_memory_type_for_size(
    VkPhysicalDeviceType device_type,
    const VkPhysicalDeviceMemoryProperties& memory,
    uint32_t types,
    size_t bytes,
    size_t live_weight_bytes = 0) {
  // UMA (integrated) parts: same staged-upload allowance as
  // weight_memory_type above — heap[1] sysmem is the resident target.
  // CPU and software devices keep the old refusal.
  const bool gpu_family = device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                          device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  if (!gpu_family || staging_memory_type(memory, UINT32_MAX) == UINT32_MAX) {
    return UINT32_MAX;
  }
  // Saturating: a budget this large cannot fit any heap anyway.
  const size_t needed = saturating_add(
      saturating_add(bytes, live_weight_bytes), kWeightHeapHeadroomBytes);
  uint32_t best_local = UINT32_MAX;
  uint32_t best_mapped = UINT32_MAX;
  VkDeviceSize best_local_size = 0;
  VkDeviceSize best_mapped_size = 0;
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto& type = memory.memoryTypes[i];
    if (!(types & (1u << i)) ||
        !(type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
      continue;
    }
    const auto& heap = memory.memoryHeaps[type.heapIndex];
    if (!(heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
      continue;
    }
    if (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      if (heap.size > best_mapped_size) {
        best_mapped_size = heap.size;
        best_mapped = i;
      }
    } else if (heap.size > best_local_size) {
      best_local_size = heap.size;
      best_local = i;
    }
  }
  if (best_local != UINT32_MAX && best_local_size >= needed) {
    return best_local;
  }
  if (best_mapped != UINT32_MAX && best_mapped_size >= needed) {
    return best_mapped;
  }
  return UINT32_MAX;
}

inline uint32_t weight_memory_type(
    VkPhysicalDeviceType device_type,
    const VkPhysicalDeviceMemoryProperties& memory,
    uint32_t types) {
  // UMA (integrated) parts: allow the staged-upload route when a host
  // visible staging type exists. The 23.66 GiB / 46.71 GiB heap pair seen on
  // the 64 GB M1 Max host is its Intel Arc Pro B60 eGPU under ANV, not the
  // Apple GPU (vulkaninfo lists the discrete card first): under Borealis the
  // M1 Max reports one unified DEVICE_LOCAL|HOST_VISIBLE heap (31.14 GiB by
  // default, HK_SYSMEM) and no host-only heap, so staging_memory_type finds
  // nothing and this route returns UINT32_MAX there — every Apple-UMA weight
  // is mapped, and the 2026-12-05 G13C 35B OOM was that single heap capped at
  // HK_SYSMEM=28000000000 (26.1 GiB live against a 26.08 GiB heap), not a
  // 23.66 GiB monolith (receipt 2026-12-30-g25-moe-expert-placement). CPU and
  // software devices keep the old refusal — the staged path was only ever
  // proven on real GPU hardware.
  const bool gpu_family = device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                          device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  if (!gpu_family || staging_memory_type(memory, UINT32_MAX) == UINT32_MAX) {
    return UINT32_MAX;
  }
  return local_device_memory_type(memory, types);
}

// Live device-local bytes for the discrete-eGPU guard below: card weights
// (all device-local on a discrete card outside hybrid offload; the split
// counter excludes host-resident hybrid weights, which hold no VRAM),
// active and quarantined buffers on the device-local route only
// (host-routed buffers never touch VRAM), plus the request. Quarantine
// counts: its buffers still hold device memory and only
// the completion drain frees them, unlike the reuse cache. Saturating — an
// overflowing sum must refuse, never wrap into acceptance.
inline size_t discrete_live_bytes(
    size_t weight_bytes,
    size_t active_local_bytes,
    size_t quarantine_local_bytes,
    size_t request_bytes) {
  return saturating_add(
      saturating_add(weight_bytes, active_local_bytes),
      saturating_add(quarantine_local_bytes, request_bytes));
}

// Discrete-eGPU VRAM fail-fast (RX 7600 over USB4/TB, 2026-12-11): when the
// device-local working set overflows the VRAM heap, amdgpu TTM silently
// migrates BOs to GTT and the GPU reads host memory through the tunneled
// aperture. Sustained faulting of a >VRAM model (17 GiB on an 8 GiB card)
// dropped the marginal link and the next MMIO access panicked the host
// kernel — a whole-machine wedge, not a Vulkan OOM. vkAllocateMemory does
// not report the migration, so the allocator must compare its own live
// accounting against the heap size and refuse before the driver pages
// buffers over the link. `held_bytes` is the cumulative device-local
// footprint including this request; `spill_allowed` is the
// MLX_OMARCHY_DISCRETE_HOST_SPILL=1 opt-out for directly-attached cards
// where host spill is slow but safe.
inline bool discrete_working_set_blocks(
    VkPhysicalDeviceType device_type,
    size_t vram_heap_bytes,
    size_t held_bytes,
    bool spill_allowed) {
  return device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
         !spill_allowed && vram_heap_bytes > 0 &&
         held_bytes > vram_heap_bytes;
}

inline constexpr size_t kWeightStagingBytes = 4 * 1024 * 1024;

// The card-memory upload path moves bytes with DMA copies and cannot run the
// host-side endianness swap that the mapped path applies after reading. A
// big-endian source combined with VRAM weights must fail loudly, not produce
// byte-swapped weights in card memory.
inline void require_card_memory_upload(bool inference_weight, bool swap_endianness) {
  if (inference_weight && swap_endianness) {
    throw std::runtime_error(
        "[omarchy] card-memory inference weights cannot apply the endianness"
        " swap; load big-endian sources without MLX_OMARCHY_VRAM_WEIGHTS");
  }
}

// Sets the flag for its whole scope and clears it on every exit path,
// including an exception mid-upload, so a failed upload cannot poison every
// later one with "previous weight upload did not complete".
class InFlightFlag {
 public:
  explicit InFlightFlag(bool& flag) : flag_(flag) {
    flag_ = true;
  }
  ~InFlightFlag() {
    flag_ = false;
  }
  InFlightFlag(const InFlightFlag&) = delete;
  InFlightFlag& operator=(const InFlightFlag&) = delete;

 private:
  bool& flag_;
};

struct WeightUploadChunk {
  size_t read_bytes;
  size_t copy_bytes;
};

inline WeightUploadChunk weight_upload_chunk(size_t bytes, size_t offset) {
  const size_t read = std::min(bytes - offset, kWeightStagingBytes);
  return {read, (read + 3) & ~size_t{3}};
}

} // namespace mlx::core::omarchy
