// SPDX-License-Identifier: MIT
// Weight placement on a discrete GPU: the card memory a driver exposes is
// not always the card memory a model needs.
//
// A discrete card behind a link without a large bar aperture shows one
// small device-local heap (the B60 over USB4: ~256 MiB) and no other
// device-local heap, so a 2.3 GiB model cannot live there. A bar-mapped
// card shows one large host-visible device-local heap instead. The
// placement must therefore be size aware: a model that does not fit in the
// card's device-local memory stays in host memory and the card still runs
// the compute.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../inference_weights.h"

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
  if (condition) {
    std::printf("ok %s\n", what);
  } else {
    std::printf("FAIL %s\n", what);
    failures++;
  }
}

constexpr VkDeviceSize kMiB = 1024ull * 1024ull;
constexpr VkDeviceSize kGiB = 1024ull * 1024ull * 1024ull;

// A memory layout with one heap per entry, and one memory type per heap.
struct Layout {
  std::vector<VkMemoryHeap> heaps;
  std::vector<VkMemoryType> types;
};

void add_heap(
    Layout& layout,
    VkDeviceSize size,
    VkMemoryHeapFlags flags,
    VkMemoryPropertyFlags properties) {
  VkMemoryHeap heap{};
  heap.size = size;
  heap.flags = flags;
  layout.heaps.push_back(heap);
  VkMemoryType type{};
  type.propertyFlags = properties;
  type.heapIndex = static_cast<uint32_t>(layout.heaps.size() - 1);
  layout.types.push_back(type);
}

VkPhysicalDeviceMemoryProperties properties_of(const Layout& layout) {
  VkPhysicalDeviceMemoryProperties props{};
  props.memoryTypeCount = static_cast<uint32_t>(layout.types.size());
  props.memoryHeapCount = static_cast<uint32_t>(layout.heaps.size());
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    props.memoryTypes[i] = layout.types[i];
  }
  for (uint32_t i = 0; i < props.memoryHeapCount; ++i) {
    props.memoryHeaps[i] = layout.heaps[i];
  }
  return props;
}

}  // namespace

int main() {
  using mlx::core::omarchy::weight_memory_type_for_size;

  // A normal discrete card: one large pure device-local heap.
  {
    Layout layout;
    add_heap(layout, 24 * kGiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    add_heap(layout, 32 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    const uint32_t type = weight_memory_type_for_size(
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, props, UINT32_MAX, 2 * kGiB);
    expect(type != UINT32_MAX, "large-card-weights-fit");
    expect(type < props.memoryTypeCount &&
               (props.memoryTypes[type].propertyFlags &
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
           "large-card-weights-are-device-local");
  }

  // The B60 over USB4: one small pure device-local heap, no other
  // device-local heap. A model does not fit, so the weights stay in host
  // memory instead of failing the allocation.
  {
    Layout layout;
    add_heap(layout, 256 * kMiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    add_heap(layout, 48 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            2 * kGiB) == UINT32_MAX,
        "small-card-heap-refuses-a-model-too-big");
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            64 * kMiB) != UINT32_MAX,
        "small-card-heap-still-takes-a-small-buffer");
  }

  // A bar-mapped card: one large host-visible device-local heap.
  {
    Layout layout;
    add_heap(layout, 24 * kGiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    add_heap(layout, 32 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    const uint32_t type = weight_memory_type_for_size(
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, props, UINT32_MAX, 2 * kGiB);
    expect(type != UINT32_MAX, "bar-mapped-card-takes-the-model");
    expect(type < props.memoryTypeCount &&
               (props.memoryTypes[type].propertyFlags &
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
           "bar-mapped-card-weights-are-device-local");
  }

  // An integrated GPU never takes the card path.
  {
    Layout layout;
    add_heap(layout, 64 * kGiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const auto props = properties_of(layout);
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
            props,
            UINT32_MAX,
            2 * kGiB) == UINT32_MAX,
        "integrated-gpu-keeps-mapped-weights");
  }

  // A card with no device-local heap at all.
  {
    Layout layout;
    add_heap(layout, 32 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            2 * kGiB) == UINT32_MAX,
        "no-device-local-heap-refuses-card-weights");
  }

  // The largest pure device-local heap wins, not the first one: the
  // comment promises the largest and the selector must deliver it.
  {
    Layout layout;
    add_heap(layout, 256 * kMiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    add_heap(layout, 24 * kGiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const auto props = properties_of(layout);
    expect(mlx::core::omarchy::local_device_memory_type(props, UINT32_MAX) == 1,
           "largest-pure-local-heap-wins");
  }

  // Budget: the process's live weight bytes count against the heap, plus
  // a 64 MiB headroom that must survive next to them. A 256 MiB pure-local
  // heap already holding 250 MiB of weights must refuse 12 MiB more and
  // let the weights stay in host memory; an empty budget still takes it.
  {
    Layout layout;
    add_heap(layout, 256 * kMiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    add_heap(layout, 48 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            12 * kMiB,
            250 * kMiB) == UINT32_MAX,
        "live-weight-bytes-exhaust-the-heap");
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            12 * kMiB,
            0) != UINT32_MAX,
        "empty-budget-still-takes-the-request");
  }

  // The bar-mapped arm checks the same budget as the pure-local arm: live
  // weights plus the request plus headroom must fit the mapped heap, not
  // just the request alone.
  {
    Layout layout;
    add_heap(layout, 512 * kMiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    add_heap(layout, 48 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            12 * kMiB,
            450 * kMiB) == UINT32_MAX,
        "bar-mapped-heap-refuses-an-exhausting-budget");
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            12 * kMiB,
            400 * kMiB) != UINT32_MAX,
        "bar-mapped-heap-takes-a-fitting-budget");
    // Saturating: a budget whose sum would overflow size_t must refuse,
    // never wrap into a bogus acceptance.
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            SIZE_MAX / 2 + 1,
            SIZE_MAX / 2 + 1) == UINT32_MAX,
        "budget-overflow-saturates-to-refusal");
  }

  // Fallback order on one card with two device-local heaps: a request that
  // fits the small pure-local heap takes it; one that does not falls
  // through to the larger bar-mapped heap.
  {
    Layout layout;
    add_heap(layout, 256 * kMiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    add_heap(layout, 24 * kGiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    add_heap(layout, 32 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            12 * kMiB,
            0) == 0,
        "multi-heap-small-request-takes-pure-local");
    expect(
        weight_memory_type_for_size(
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            props,
            UINT32_MAX,
            2 * kGiB,
            0) == 1,
        "multi-heap-large-request-falls-to-bar-mapped");
  }

  // Discrete-eGPU working-set guard: a live footprint that would overflow
  // the device-local heap must be refused on a discrete card, allowed on
  // other device types, and allowed on the same card when the host-spill
  // opt-out is set or no device-local heap exists.
  {
    using mlx::core::omarchy::discrete_live_bytes;
    using mlx::core::omarchy::discrete_working_set_blocks;
    constexpr size_t kVram = 8 * kGiB;
    // The guard's live bytes are the device-local share only: weights plus
    // device-local active and quarantined bytes plus the request. Host-
    // routed bytes never enter the sum.
    expect(discrete_live_bytes(4 * kGiB, 3 * kGiB, 512 * kMiB,
                               2 * kGiB) == 9 * kGiB + 512 * kMiB,
           "live-bytes-sum-weights-active-quarantine-request");
    expect(discrete_live_bytes(0, 0, 0, 2 * kGiB) == 2 * kGiB,
           "live-bytes-empty-allocator-is-just-the-request");
    expect(discrete_live_bytes(SIZE_MAX - 8, SIZE_MAX - 8, 0, 0) == SIZE_MAX,
           "live-bytes-overflow-saturates");
    expect(discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
               kVram,
               discrete_live_bytes(4 * kGiB, 3 * kGiB, 512 * kMiB, 2 * kGiB),
               false),
           "guard-composes-with-live-bytes");
    expect(discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, kVram, 9 * kGiB, false),
           "discrete-egpu-refuses-oversubscription");
    expect(!discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, kVram, 7 * kGiB, false),
           "discrete-egpu-takes-a-fitting-working-set");
    expect(!discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, kVram, 9 * kGiB, true),
           "discrete-egpu-spill-opt-out-lets-it-through");
    expect(!discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 0, 9 * kGiB, false),
           "no-local-heap-nothing-to-guard");
    expect(!discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, kVram, 9 * kGiB,
               false),
           "integrated-gpu-not-guarded");
    expect(!discrete_working_set_blocks(
               VK_PHYSICAL_DEVICE_TYPE_CPU, kVram, 9 * kGiB, false),
           "cpu-device-not-guarded");
  }

  // Hybrid offload: the fill charges card weights plus a KV reserve, so a
  // 6 GB-class card stops placing weights while the KV cache still has
  // its room; without the reserve the same state fills the heap and
  // strands the KV cache on the host.
  {
    using mlx::core::omarchy::hybrid_weight_budget_bytes;
    expect(hybrid_weight_budget_bytes(3 * kGiB, 1 * kGiB) == 4 * kGiB,
           "hybrid-budget-adds-the-kv-reserve");
    expect(hybrid_weight_budget_bytes(SIZE_MAX - 4, 1 * kGiB) == SIZE_MAX,
           "hybrid-budget-saturates");

    Layout layout;
    // A 6 GB-class discrete card: ~5.5 GiB pure VRAM, no bar aperture of
    // consequence, one large host heap.
    add_heap(layout, 5632 * kMiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    add_heap(layout, 48 * kGiB, 0,
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const auto props = properties_of(layout);
    constexpr size_t kKvReserve = 1 * kGiB;
    // Card weights so far: 3 GiB. A 2 GiB request would need 3 + 1 + 2 +
    // 64 MiB > 5.5 GiB, so the hybrid fill sends it to host memory and
    // the KV cache keeps its reserved GiB; a 1 GiB request still fits.
    expect(weight_memory_type_for_size(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
               props,
               UINT32_MAX,
               2 * kGiB,
               hybrid_weight_budget_bytes(3 * kGiB, kKvReserve)) ==
               UINT32_MAX,
           "hybrid-fill-leaves-the-kv-room-on-a-6gb-card");
    expect(weight_memory_type_for_size(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
               props,
               UINT32_MAX,
               1 * kGiB,
               hybrid_weight_budget_bytes(3 * kGiB, kKvReserve)) !=
               UINT32_MAX,
           "hybrid-fill-still-takes-a-fitting-weight");
    // The non-hybrid budget charges only the weights: the same 2 GiB
    // request is taken and the KV reserve never exists. This is the
    // behavior hybrid offload replaces, asserted here so the two budgets
    // cannot silently converge.
    expect(weight_memory_type_for_size(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
               props,
               UINT32_MAX,
               2 * kGiB,
               3 * kGiB) != UINT32_MAX,
           "non-hybrid-budget-ignores-the-kv-reserve");
    // The KV residency gate shape: once the fill has placed 4 GiB of
    // weights, the device-local remainder for KV is the 1472 MiB left
    // after weights and the 64 MiB headroom. KV up to that stays
    // device-local; KV past it routes to host instead of overrunning.
    expect(weight_memory_type_for_size(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
               props,
               UINT32_MAX,
               1408 * kMiB,
               hybrid_weight_budget_bytes(4 * kGiB, 0)) != UINT32_MAX,
           "kv-fits-the-hybrid-remainder");
    expect(weight_memory_type_for_size(
               VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
               props,
               UINT32_MAX,
               1536 * kMiB,
               hybrid_weight_budget_bytes(4 * kGiB, 0)) == UINT32_MAX,
           "kv-past-the-hybrid-remainder-routes-host");
  }

  // Hybrid knobs: env parsing for the offload switch and the reserve.
  {
    using mlx::core::omarchy::hybrid_kv_reserve_bytes;
    using mlx::core::omarchy::hybrid_offload_enabled;
    unsetenv("MLX_OMARCHY_HYBRID_OFFLOAD");
    unsetenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES");
    expect(!hybrid_offload_enabled(), "hybrid-offload-default-off");
    expect(hybrid_kv_reserve_bytes() == 1 * kGiB,
           "hybrid-kv-reserve-default-1gib");
    setenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES", "1073741824", 1);
    expect(hybrid_kv_reserve_bytes() == 1 * kGiB,
           "hybrid-kv-reserve-parses-decimal-bytes");
    setenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES", "nope", 1);
    expect(hybrid_kv_reserve_bytes() == 1 * kGiB,
           "hybrid-kv-reserve-garbage-falls-back-to-default");
    setenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES", "0", 1);
    expect(hybrid_kv_reserve_bytes() == 1 * kGiB,
           "hybrid-kv-reserve-zero-falls-back-to-default");
    setenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES",
           "99999999999999999999", 1);
    expect(hybrid_kv_reserve_bytes() == 1 * kGiB,
           "hybrid-kv-reserve-overflow-falls-back-to-default");
    unsetenv("MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES");
    for (const char* on : {"1", "on", "TRUE", "Yes"}) {
      setenv("MLX_OMARCHY_HYBRID_OFFLOAD", on, 1);
      expect(hybrid_offload_enabled(), "hybrid-offload-accepts-truthy");
    }
    for (const char* off : {"0", "off", "no", "banana"}) {
      setenv("MLX_OMARCHY_HYBRID_OFFLOAD", off, 1);
      expect(!hybrid_offload_enabled(), "hybrid-offload-rejects-falsy");
    }
    unsetenv("MLX_OMARCHY_HYBRID_OFFLOAD");
  }

  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("weight-placement tests pass\n");
  return 0;
}
