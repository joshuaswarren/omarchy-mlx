// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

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

// Transfer descriptor, not a sampled-image descriptor. The consumer must
// transition the image out of TRANSFER_DST_OPTIMAL before sampling it.
struct TexturePage {
  TexturePage(VkDevice device, VkExtent2D extent, bool sparse)
      : device(device),
        extent{extent.width, extent.height, 1},
        imageLayout(sparse ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                           : VK_IMAGE_LAYOUT_GENERAL) {}
  ~TexturePage();
  TexturePage(const TexturePage&) = delete;
  TexturePage& operator=(const TexturePage&) = delete;

  VkDevice device;
  const VkExtent3D extent;
  const VkImageLayout imageLayout;
  VkImage image{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
};

} // namespace mlx::core::omarchy
