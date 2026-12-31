// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

// Lists every VkFormat the device enables with its sparse residency support.
// scripts/ci/sparse_texture_parity.py grades the file this writes.
//
// A format is enabled when the driver reports a linear, optimal or buffer
// feature for it. The candidates are every VkFormat in the Vulkan headers of
// the build; sparse_format_names.cmake lists them.
//
// The residency query describes the image the backend uploads to: 2D, optimal
// tiling, one sample, sampled and transfer-destination usage. Usage bits the
// format does not support are left out.
//
// residency_formats is a second answer to the same question, and the gate
// requires an entry for each format in it. It asks the driver whether an image
// with the residency flag can be created, for every candidate, and does not
// look at the entries.

#include "mlx/backend/omarchy/vulkan.h"
#include "sparse_texture_cases.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sparse_format {

struct Name {
  VkFormat format;
  const char* name;
};

inline constexpr Name kFormats[] = {
#define SPARSE_FORMAT(name) {name, #name},
#include "sparse_format_names.inc"
#undef SPARSE_FORMAT
};

template <typename Fn>
Fn instance_function(VkInstance instance, const char* name) {
  auto fn = reinterpret_cast<Fn>(
      mlx::core::omarchy::vk::GetInstanceProcAddr(instance, name));
  if (!fn) {
    throw std::runtime_error(std::string(name) + " is missing");
  }
  return fn;
}

// Writes <dir>/formats.json. `uploaded` holds the formats of the images the
// parity suite created in this process.
inline void write_report(
    const std::string& dir,
    VkInstance instance,
    VkPhysicalDevice physical,
    const std::string& device,
    const std::string& driver,
    const std::string& source_commit,
    const std::set<VkFormat>& uploaded) {
  const auto get_features = instance_function<PFN_vkGetPhysicalDeviceFeatures2>(
      instance, "vkGetPhysicalDeviceFeatures2");
  const auto get_format =
      instance_function<PFN_vkGetPhysicalDeviceFormatProperties2>(
          instance, "vkGetPhysicalDeviceFormatProperties2");
  const auto get_image =
      instance_function<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
          instance, "vkGetPhysicalDeviceImageFormatProperties2");
  const auto get_sparse =
      instance_function<PFN_vkGetPhysicalDeviceSparseImageFormatProperties2>(
          instance, "vkGetPhysicalDeviceSparseImageFormatProperties2");

  VkPhysicalDeviceFeatures2 features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  get_features(physical, &features);
  const bool residency_2d = features.features.sparseBinding &&
      features.features.sparseResidencyImage2D;

  std::string rows;
  for (const auto& [format, name] : kFormats) {
    VkFormatProperties2 props{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    get_format(physical, format, &props);
    const auto& f = props.formatProperties;
    if (!(f.linearTilingFeatures | f.optimalTilingFeatures |
          f.bufferFeatures)) {
      continue;
    }

    VkPhysicalDeviceSparseImageFormatInfo2 info{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SPARSE_IMAGE_FORMAT_INFO_2};
    info.format = format;
    info.type = VK_IMAGE_TYPE_2D;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    if (f.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
      info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    if (f.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) {
      info.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    std::vector<VkSparseImageFormatProperties2> sparse;
    if (residency_2d && info.usage) {
      uint32_t count = 0;
      get_sparse(physical, &info, &count, nullptr);
      sparse.resize(
          count, {VK_STRUCTURE_TYPE_SPARSE_IMAGE_FORMAT_PROPERTIES_2});
      get_sparse(physical, &info, &count, sparse.data());
      sparse.resize(count);
    }

    char flags[128];
    std::snprintf(
        flags,
        sizeof(flags),
        "\"linear_features\": \"0x%x\", \"optimal_features\": \"0x%x\", "
        "\"buffer_features\": \"0x%x\"",
        f.linearTilingFeatures,
        f.optimalTilingFeatures,
        f.bufferFeatures);
    std::string block = "null";
    if (!sparse.empty()) {
      const auto& g = sparse[0].properties.imageGranularity;
      block = "[" + std::to_string(g.width) + ", " + std::to_string(g.height) +
          ", " + std::to_string(g.depth) + "]";
    }
    rows += std::string(rows.empty() ? "" : ",\n") + "    {\"format\": \"" +
        name + "\", \"value\": " + std::to_string(int(format)) + ", " + flags +
        ", \"sparse_residency\": \"" +
        (sparse.empty() ? "unsupported" : "supported") +
        "\", \"page_texels\": " + block + ", \"parity_tested\": " +
        (uploaded.count(format) ? "true" : "false") + "}";
  }

  using sparse_texture::quoted;
  std::string residency;
  for (const auto& [format, name] : kFormats) {
    VkPhysicalDeviceImageFormatInfo2 info{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
    info.format = format;
    info.type = VK_IMAGE_TYPE_2D;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
        VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
    VkImageFormatProperties2 props{
        VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    const VkResult result = get_image(physical, &info, &props);
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) {
      continue;
    }
    if (result != VK_SUCCESS) {
      throw std::runtime_error(
          std::string("cannot query sparse residency of ") + name);
    }
    if (residency_2d) {
      residency += (residency.empty() ? "" : ", ") + quoted(name);
    }
  }
  const std::string path = dir + "/formats.json";
  std::ofstream out(path);
  out << "{\n  \"schema\": \"sparse-format-report-v1\",\n"
      << "  \"source_commit\": " << quoted(source_commit) << ",\n"
      << "  \"device\": " << quoted(device) << ",\n"
      << "  \"driver\": " << quoted(driver) << ",\n"
      << "  \"vulkan_header_version\": " << VK_HEADER_VERSION << ",\n"
      << "  \"image\": \"2D, optimal tiling, 1 sample, sampled and "
         "transfer-destination usage\",\n"
      << "  \"sparse_residency_image_2d\": "
      << (residency_2d ? "true" : "false") << ",\n"
      << "  \"formats_queried\": " << std::size(kFormats) << ",\n"
      << "  \"residency_formats\": [" << residency << "],\n"
      << "  \"formats\": [\n"
      << rows << "\n  ]\n}\n";
  out.close();
  if (!out) {
    throw std::runtime_error("cannot write " + path);
  }
}

} // namespace sparse_format
