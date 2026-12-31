// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <span>
#include <vulkan/vulkan.h>

namespace mlx::core::omarchy {

inline uint32_t sparse_queue_family(
    const VkPhysicalDeviceFeatures& features,
    std::span<const VkQueueFamilyProperties> families,
    uint32_t compute) {
  uint32_t family = VK_QUEUE_FAMILY_IGNORED;
  if (!features.sparseBinding) {
    return family;
  }
  for (uint32_t i = 0; i < families.size(); ++i) {
    if (families[i].queueCount &&
        (families[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) {
      if (i == compute) {
        return i;
      }
      if (family == VK_QUEUE_FAMILY_IGNORED) {
        family = i;
      }
    }
  }
  return family;
}

enum class PageResidency : uint8_t {
  Unbound, // No memory attached; the device must not access the image.
  Pending, // A submitted bind, upload or unbind has not retired its fence.
  Bound, // Fully backed; contents undefined.
  Resident, // Fully backed; texels uploaded.
};

// Transfer descriptor, not a sampled-image descriptor. The consumer must
// transition the image out of TRANSFER_DST_OPTIMAL before sampling it.
struct TexturePage {
  TexturePage(VkDevice device, VkExtent2D extent, bool sparse)
      : device(device),
        sparse(sparse),
        extent{extent.width, extent.height, 1},
        imageLayout(sparse ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                           : VK_IMAGE_LAYOUT_GENERAL) {}
  ~TexturePage();
  TexturePage(const TexturePage&) = delete;
  TexturePage& operator=(const TexturePage&) = delete;

  // Enter |state| once no submission can still use the old backing.
  // Entering Unbound frees the memory.
  void settle(PageResidency state);

  VkDevice device;
  const bool sparse;
  const VkExtent3D extent;
  const VkImageLayout imageLayout;
  VkImage image{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  // Written under Device::transfer_mutex_; readable from any thread.
  std::atomic<PageResidency> residency{PageResidency::Unbound};
  // The state a Pending page settles to when its fence retires.
  PageResidency target{PageResidency::Unbound};
};

} // namespace mlx::core::omarchy
