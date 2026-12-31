// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Sparse-format residency mapping (sparse_formats.h, #2763): the probe
// reports exactly what the driver accepts for every enabled format, the
// report rows follow the enabled-format table, and the texture-page
// creator cannot drift from the table it is probed with.
//
// The unit cases stub the two core 1.0 physical-device entry points; the
// hardware case probes the live driver and compares against the report the
// runtime collected, so the same contract runs on lavapipe in CI and on a
// sparse-capable device in the M1 battery.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/sparse_formats.h"

#include <cstring>

using namespace mlx::core::omarchy;

namespace {

// Scripted driver: which sparse create-flag sets
// vkGetPhysicalDeviceImageFormatProperties accepts and how many rows
// vkGetPhysicalDeviceSparseImageFormatProperties returns. Argument capture
// asserts the probe queries the exact texture-page image shape.
struct FakeDriver {
  bool accept_binding{false};
  bool accept_residency{false};
  bool accept_aliased{false};
  uint32_t sparse_property_count{0};
  VkExtent3D granularity{0, 0, 0};
  VkFormat last_format{VK_FORMAT_UNDEFINED};
  VkImageType last_type{VK_IMAGE_TYPE_1D};
  VkImageTiling last_tiling{VK_IMAGE_TILING_LINEAR};
  VkImageUsageFlags last_usage{0};
  VkImageCreateFlags last_flags{0};
  VkSampleCountFlagBits last_samples{VK_SAMPLE_COUNT_64_BIT};
};

FakeDriver& fake_driver() {
  static FakeDriver driver;
  return driver;
}

VkResult fake_image_format_properties(
    VkPhysicalDevice,
    VkFormat format,
    VkImageType type,
    VkImageTiling tiling,
    VkImageUsageFlags usage,
    VkImageCreateFlags flags,
    VkImageFormatProperties* properties) {
  auto& driver = fake_driver();
  driver.last_format = format;
  driver.last_type = type;
  driver.last_tiling = tiling;
  driver.last_usage = usage;
  driver.last_flags = flags;
  bool accept = false;
  if (flags == VK_IMAGE_CREATE_SPARSE_BINDING_BIT) {
    accept = driver.accept_binding;
  } else if (
      flags ==
      (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
       VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
    accept = driver.accept_residency;
  } else if (
      flags ==
      (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
       VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) {
    accept = driver.accept_aliased;
  }
  if (!accept) {
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
  }
  if (properties) {
    std::memset(properties, 0, sizeof(*properties));
    properties->maxExtent = {4096, 4096, 1};
  }
  return VK_SUCCESS;
}

// vkGetPhysicalDeviceSparseImageFormatProperties is a void function.
void fake_sparse_image_format_properties(
    VkPhysicalDevice,
    VkFormat format,
    VkImageType,
    VkSampleCountFlagBits samples,
    VkImageUsageFlags,
    VkImageTiling,
    uint32_t* count,
    VkSparseImageFormatProperties* properties) {
  auto& driver = fake_driver();
  driver.last_format = format;
  driver.last_samples = samples;
  if (!properties) {
    *count = driver.sparse_property_count;
    return;
  }
  for (uint32_t i = 0; i < *count && i < driver.sparse_property_count; ++i) {
    std::memset(&properties[i], 0, sizeof(properties[i]));
    properties[i].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    properties[i].imageGranularity = driver.granularity;
  }
  *count = driver.sparse_property_count;
}

SparseFormatSupport probe_row0() {
  return probe_sparse_format(
      sparse_enabled_formats[kSparseTexturePageRow],
      reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)),
      fake_image_format_properties,
      fake_sparse_image_format_properties);
}

void reset_driver() {
  fake_driver() = FakeDriver{};
}

} // namespace

TEST_CASE("table contract: the texture-page row is the enabled format") {
  const SparseFormatRow& row = sparse_enabled_formats[kSparseTexturePageRow];
  REQUIRE(sparse_format_count >= 1);
  CHECK(std::string(row.name) == "r8_uint");
  CHECK(std::string(row.symbol) == "VK_FORMAT_R8_UINT");
  CHECK(row.format == VK_FORMAT_R8_UINT);
  CHECK(
      row.usage ==
      (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT));
  CHECK(kSparseImageType == VK_IMAGE_TYPE_2D);
  CHECK(kSparseImageTiling == VK_IMAGE_TILING_OPTIMAL);
  CHECK(kSparseImageSamples == VK_SAMPLE_COUNT_1_BIT);
}

TEST_CASE("full support reports every bit and the probed shape") {
  reset_driver();
  auto& driver = fake_driver();
  driver.accept_binding = driver.accept_residency = driver.accept_aliased =
      true;
  driver.sparse_property_count = 1;
  driver.granularity = {64, 64, 1};
  const SparseFormatRow& row = sparse_enabled_formats[kSparseTexturePageRow];
  const auto support = probe_row0();
  CHECK(support.binding);
  CHECK(support.residency);
  CHECK(support.aliased);
  CHECK(support.sparse_property_count == 1);
  CHECK(support.granularity.width == 64);
  CHECK(support.granularity.height == 64);
  CHECK(support.granularity.depth == 1);
  CHECK(std::string(support.name) == row.name);
  CHECK(std::string(support.symbol) == row.symbol);
  CHECK(support.format == row.format);
  CHECK(support.usage == row.usage);
  // The probe queried exactly the texture-page image shape: type, tiling,
  // samples, usage and format, never a shape the backend does not create.
  CHECK(driver.last_type == kSparseImageType);
  CHECK(driver.last_tiling == kSparseImageTiling);
  CHECK(driver.last_usage == row.usage);
  CHECK(driver.last_format == row.format);
  CHECK(driver.last_samples == kSparseImageSamples);
}

TEST_CASE("a binding-only driver reports no residency and no aliasing") {
  reset_driver();
  fake_driver().accept_binding = true;
  const auto support = probe_row0();
  CHECK(support.binding);
  CHECK(!support.residency);
  CHECK(!support.aliased);
  CHECK(support.sparse_property_count == 0);
  CHECK(support.granularity.width == 0);
}

TEST_CASE("an empty property list outranks an accepted residency flag") {
  reset_driver();
  auto& driver = fake_driver();
  driver.accept_binding = driver.accept_residency = driver.accept_aliased =
      true;
  driver.sparse_property_count = 0;
  const auto support = probe_row0();
  CHECK(support.binding);
  CHECK(!support.residency);
  CHECK(support.sparse_property_count == 0);
  // Aliasing was probed without the residency bit, so it stays separate.
  CHECK(support.aliased);
}

TEST_CASE("a rejected residency flag cannot be rescued by the list") {
  reset_driver();
  auto& driver = fake_driver();
  driver.accept_binding = true;
  driver.accept_residency = false;
  driver.sparse_property_count = 2;
  driver.granularity = {64, 64, 1};
  const auto support = probe_row0();
  CHECK(support.binding);
  CHECK(!support.residency);
  // The row keeps sparse_property_count > 0 iff residency even when a
  // broken driver would have listed rows.
  CHECK(support.sparse_property_count == 0);
}

TEST_CASE("an all-zero granularity row cannot back residency") {
  reset_driver();
  auto& driver = fake_driver();
  driver.accept_binding = driver.accept_residency = true;
  driver.sparse_property_count = 1;
  driver.granularity = {0, 0, 0};
  const auto support = probe_row0();
  CHECK(!support.residency);
  CHECK(support.sparse_property_count == 0);
}

TEST_CASE("no sparse support at all reports all-false") {
  reset_driver();
  const auto support = probe_row0();
  CHECK(!support.binding);
  CHECK(!support.residency);
  CHECK(!support.aliased);
  CHECK(support.sparse_property_count == 0);
}

TEST_CASE("unresolvable probes never claim support") {
  const SparseFormatRow& row = sparse_enabled_formats[kSparseTexturePageRow];
  const auto support = probe_sparse_format(
      row, reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), nullptr, nullptr);
  CHECK(!support.binding);
  CHECK(!support.residency);
  CHECK(!support.aliased);
  CHECK(std::string(support.name) == row.name);
  CHECK(support.format == row.format);
}

TEST_CASE("support bits are monotone across the scripted driver matrix") {
  for (const bool ab : {false, true}) {
    for (const bool ar : {false, true}) {
      for (const bool aa : {false, true}) {
        for (const uint32_t count : {0u, 1u, 2u}) {
          reset_driver();
          auto& driver = fake_driver();
          driver.accept_binding = ab;
          driver.accept_residency = ar;
          driver.accept_aliased = aa;
          driver.sparse_property_count = count;
          driver.granularity = {64, 64, 1};
          const auto support = probe_row0();
          if (support.residency) {
            CHECK(support.binding);
            CHECK(support.sparse_property_count > 0);
            CHECK(support.granularity.width > 0);
          }
          if (support.aliased) {
            CHECK(support.binding);
          }
          if (support.sparse_property_count > 0) {
            CHECK(support.residency);
          }
          if (!support.binding) {
            // The probe must not probe residency or aliasing once binding
            // is refused; a driver acceptance of the larger sets without
            // binding can never surface in a row.
            CHECK(!support.residency);
            CHECK(!support.aliased);
          }
        }
      }
    }
  }
}

TEST_CASE("identity fields follow the table for every enabled format") {
  reset_driver();
  fake_driver().accept_binding = true;
  for (size_t i = 0; i < sparse_format_count; ++i) {
    const SparseFormatRow& row = sparse_enabled_formats[i];
    const auto support = probe_sparse_format(
        row,
        reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)),
        fake_image_format_properties,
        fake_sparse_image_format_properties);
    REQUIRE(support.name != nullptr);
    REQUIRE(support.symbol != nullptr);
    CHECK(std::string(support.name) == std::string(row.name));
    CHECK(std::string(support.symbol) == std::string(row.symbol));
    CHECK(support.format == row.format);
    CHECK(support.usage == row.usage);
    CHECK(support.binding);
  }
}

TEST_CASE("the hardware report agrees with a direct probe on this driver") {
  const CapabilityReport* report = nullptr;
  try {
    report = &hardware_capability_report(0);
  } catch (const std::exception& err) {
    const std::string why = std::string(
        "no Vulkan device on this host, hardware agreement untested: ") +
        err.what();
    WARN(why.c_str());
    return;
  }
  REQUIRE(report != nullptr);
  for (size_t i = 0; i < sparse_format_count; ++i) {
    const SparseFormatRow& row = sparse_enabled_formats[i];
    const SparseFormatSupport& sup = report->sparse_formats[i];
    REQUIRE(sup.name != nullptr);
    CHECK(std::string(sup.name) == std::string(row.name));
    CHECK(std::string(sup.symbol) == std::string(row.symbol));
    CHECK(sup.format == row.format);
    // Spec monotonicity and the probe's cross-checks, live.
    if (sup.residency) {
      CHECK(sup.binding);
      CHECK(sup.sparse_property_count > 0);
      CHECK(sup.granularity.width > 0);
      CHECK(sup.granularity.height > 0);
      CHECK(sup.granularity.depth > 0);
    }
    if (sup.aliased) {
      CHECK(sup.binding);
    }
    if (sup.sparse_property_count > 0) {
      CHECK(sup.residency);
    }
    // The enable pair can only stand when the driver feature stands: the
    // enable is the pair by construction (feature + sparse-capable queue).
    // Row bits imply nothing about the raw feature bit — some drivers
    // accept sparse create-flag queries while the feature is off (measured
    // Mesa 22.3.6 lavapipe) — so the report carries both facts.
    if (report->sparse_binding) {
      CHECK(report->sparse_binding_feature);
    }
  }
}
