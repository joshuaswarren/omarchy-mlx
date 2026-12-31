// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <vector>

namespace mlx::core::omarchy {

// Sparse texture residency facts, per VkFormat (#2763).
//
// The sparse page path (sparse_bind.h, allocator.cpp) binds texture pages
// when the logical device enables sparseBinding on a sparse-capable queue
// family. Which sparse image features a format carries is a per-format
// driver question, so the device layer queries it instead of assuming it:
//
//  - vkGetPhysicalDeviceImageFormatProperties with the sparse create-flag
//    sets answers what an image creation attempt would accept;
//  - vkGetPhysicalDeviceSparseImageFormatProperties answers whether the
//    driver supports sparse residency for the combination (an empty list
//    means no residency even when the create-flag query succeeds).
//
// The rows report driver truth. The sparse page path additionally requires
// CapabilityReport::sparse_binding (the sparseBinding + sparse-queue enable
// pair); the SPIR-V-side refusal for modules declaring OpCapability
// SparseResidency is unchanged (m2v_route.cpp).

// One enabled sparse format. |usage| is the image usage the sparse path
// creates with and the probe queries with: they must stay the same or the
// reported bits would not describe images the backend actually creates.
struct SparseFormatRow {
  const char* name;    // stable report key, e.g. "r8_uint"
  const char* symbol;  // VkFormat enum symbol, e.g. "VK_FORMAT_R8_UINT"
  VkFormat format;
  VkImageUsageFlags usage;
};

// The image shape every sparse row shares: the texture-page shape
// (allocator.cpp dispatch_texture_upload). 2D, single-sample, optimal
// tiling, mipLevels = arrayLayers = 1.
constexpr VkImageType kSparseImageType = VK_IMAGE_TYPE_2D;
constexpr VkImageTiling kSparseImageTiling = VK_IMAGE_TILING_OPTIMAL;
constexpr VkSampleCountFlagBits kSparseImageSamples = VK_SAMPLE_COUNT_1_BIT;

// Enabled sparse formats. Row 0 is the texture-page format; allocator.cpp
// creates pages from this row so the report and the creator cannot drift.
inline constexpr SparseFormatRow sparse_enabled_formats[] = {
    {"r8_uint", "VK_FORMAT_R8_UINT", VK_FORMAT_R8_UINT,
     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
};

inline constexpr size_t sparse_format_count =
    sizeof(sparse_enabled_formats) / sizeof(sparse_enabled_formats[0]);

// Index of the texture-page format row in sparse_enabled_formats.
inline constexpr size_t kSparseTexturePageRow = 0;

// The driver-accepted support bits for one enabled format. Each bit is
// exactly "the driver accepted image creation with this sparse flag set":
//  - binding: VK_IMAGE_CREATE_SPARSE_BINDING_BIT alone;
//  - residency: plus VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT, and the sparse
//    image format property list is non-empty;
//  - aliased: plus VK_IMAGE_CREATE_SPARSE_ALIASED_BIT, probed without the
//    residency bit so aliasing support stays separate from residency
//    support.
// The row bits are query results, not feature implications: some drivers
// (Mesa 22.3.6 lavapipe was measured) accept sparse create-flag sets while
// VkPhysicalDeviceFeatures::sparseBinding is off — legal, because the
// feature requirement binds vkCreateImage, not the physical-device query.
// Consumers therefore AND a row bit with CapabilityReport::sparse_binding
// (the enable pair) before treating the format as usable; the sparse page
// path has always done exactly that.
struct SparseFormatSupport {
  const char* name{nullptr};
  const char* symbol{nullptr};
  VkFormat format{VK_FORMAT_UNDEFINED};
  VkImageUsageFlags usage{0};
  bool binding{false};
  bool residency{false};
  bool aliased{false};
  // Rows of vkGetPhysicalDeviceSparseImageFormatProperties for the query
  // shape. Nonzero iff residency.
  uint32_t sparse_property_count{0};
  // imageGranularity of the first returned row, valid when
  // sparse_property_count > 0.
  VkExtent3D granularity{0, 0, 0};
};

// Query driver truth for one enabled format through the core 1.0
// physical-device entry points. Either entry point null leaves the row at
// all-false: an unresolvable probe never claims support.
inline SparseFormatSupport probe_sparse_format(
    const SparseFormatRow& row,
    VkPhysicalDevice pd,
    PFN_vkGetPhysicalDeviceImageFormatProperties get_image_format_properties,
    PFN_vkGetPhysicalDeviceSparseImageFormatProperties
        get_sparse_image_format_properties) {
  SparseFormatSupport out;
  out.name = row.name;
  out.symbol = row.symbol;
  out.format = row.format;
  out.usage = row.usage;
  if (pd == VK_NULL_HANDLE || !get_image_format_properties ||
      !get_sparse_image_format_properties) {
    return out;
  }
  VkImageFormatProperties props{};
  auto accepts = [&](VkImageCreateFlags flags) {
    return get_image_format_properties(
               pd,
               row.format,
               kSparseImageType,
               kSparseImageTiling,
               row.usage,
               flags,
               &props) == VK_SUCCESS;
  };
  out.binding = accepts(VK_IMAGE_CREATE_SPARSE_BINDING_BIT);
  if (!out.binding) {
    return out;
  }
  // Residency: the create-flag acceptance and the sparse property list
  // must both agree; the conservative read matches the m2v_route.cpp
  // atomic rows. Aliasing is probed on its own flag set.
  out.residency = accepts(
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT);
  out.aliased = accepts(
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
  // The row keeps the report invariant "sparse_property_count > 0 iff
  // residency" on a broken driver too: a rejected residency flag never
  // fills the property fields, and an empty property list or a failed
  // listing refuses the residency bit the flag query granted.
  if (!out.residency) {
    return out;
  }
  uint32_t count = 0;
  get_sparse_image_format_properties(
      pd,
      row.format,
      kSparseImageType,
      kSparseImageSamples,
      row.usage,
      kSparseImageTiling,
      &count,
      nullptr);
  if (count == 0) {
    // The spec ties an empty property list to "no sparse residency for
    // this combination", so the cross-check outranks the flag query.
    out.residency = false;
    return out;
  }
  // vkGetPhysicalDeviceSparseImageFormatProperties returns void: the
  // listing either fills the rows or leaves the count at zero.
  std::vector<VkSparseImageFormatProperties> rows(count);
  get_sparse_image_format_properties(
      pd,
      row.format,
      kSparseImageType,
      kSparseImageSamples,
      row.usage,
      kSparseImageTiling,
      &count,
      rows.data());
  // A driver that shrinks the listing to zero between the two calls has no
  // residency either.
  if (count == 0) {
    out.residency = false;
    return out;
  }
  // An all-zero granularity row cannot back a partially resident image.
  if (rows[0].imageGranularity.width == 0 ||
      rows[0].imageGranularity.height == 0 ||
      rows[0].imageGranularity.depth == 0) {
    out.residency = false;
    return out;
  }
  out.sparse_property_count = count;
  out.granularity = rows[0].imageGranularity;
  return out;
}

} // namespace mlx::core::omarchy
