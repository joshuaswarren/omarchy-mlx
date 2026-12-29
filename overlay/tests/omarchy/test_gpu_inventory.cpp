// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// GPU inventory helpers: pure parsing, memory-heap selection, and source
// merging. No GPU, Vulkan loader, or mlx linkage is required.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <string>
#include <vector>

#include "../../tools/mlx-omarchy-info/gpu_inventory.h"

namespace {

using omarchy_info::InventoryDevice;
using omarchy_info::NvidiaSmiRow;
using omarchy_info::SysfsGpu;

VkPhysicalDeviceMemoryProperties discrete_memory_fixture() {
  VkPhysicalDeviceMemoryProperties memory{};
  memory.memoryHeapCount = 2;
  memory.memoryHeaps[0].size = 16ull << 30;
  memory.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
  memory.memoryHeaps[1].size = 64ull << 30;
  memory.memoryHeaps[1].flags = 0;
  memory.memoryTypeCount = 2;
  memory.memoryTypes[0].heapIndex = 0;
  memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  memory.memoryTypes[1].heapIndex = 1;
  memory.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  return memory;
}

TEST_CASE("normalize_pci_bus accepts kernel and nvidia-smi spellings") {
  CHECK(omarchy_info::normalize_pci_bus("00000001:09:00.0") == "0001:09:00.0");
  CHECK(omarchy_info::normalize_pci_bus("0001:05:00.0") == "0001:05:00.0");
  CHECK(omarchy_info::normalize_pci_bus("01:09:00.0") == "0001:09:00.0");
  CHECK(omarchy_info::normalize_pci_bus("not-a-bus").empty());
}

TEST_CASE("parse_nvidia_smi_csv reads identity, VRAM, and utilization") {
  const std::string csv =
      "00000001:09:00.0, NVIDIA GeForce RTX 5060 Ti, 73, 1132, 16311\n"
      "00000001:05:00.0, NVIDIA GeForce RTX 3090, 0, 120, 24576\n";
  const auto rows = omarchy_info::parse_nvidia_smi_csv(csv);
  REQUIRE(rows.size() == 2);
  CHECK(rows[0].pci_bus == "0001:09:00.0");
  CHECK(rows[0].name == "NVIDIA GeForce RTX 5060 Ti");
  CHECK(rows[0].gpu_busy_percent == doctest::Approx(73.0));
  CHECK(rows[0].vram_used_bytes == 1132ull << 20);
  CHECK(rows[0].vram_capacity_bytes == 16311ull << 20);
  CHECK(rows[1].pci_bus == "0001:05:00.0");
}

TEST_CASE("parse_nvidia_smi_csv skips malformed rows") {
  const auto rows = omarchy_info::parse_nvidia_smi_csv(
      "bad row\n"
      "00000001:09:00.0, NVIDIA GeForce RTX 5060 Ti, N/A, 1132, 16311\n");
  REQUIRE(rows.size() == 1);
  CHECK_FALSE(rows[0].gpu_busy_known);
  CHECK(rows[0].vram_used_bytes == 1132ull << 20);
}

TEST_CASE("select_memory_usage uses device-local VRAM on a discrete GPU") {
  // heapUsage would be per-process even if it were queried, so the Vulkan
  // path must never claim a current-usage number: only sysfs/nvidia-smi do.
  auto memory = discrete_memory_fixture();
  const auto usage = omarchy_info::select_memory_usage(
      memory, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
  CHECK_FALSE(usage.unified_memory);
  CHECK(usage.capacity_bytes == 16ull << 30);
  CHECK_FALSE(usage.used_known);
  CHECK(usage.used_bytes == 0);
}

TEST_CASE("select_memory_usage treats host-visible device-local memory as unified") {
  auto memory = discrete_memory_fixture();
  memory.memoryTypes[0].propertyFlags |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const auto usage = omarchy_info::select_memory_usage(
      memory, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
  CHECK(usage.unified_memory);
  CHECK(usage.capacity_bytes == 64ull << 30);
  CHECK_FALSE(usage.used_known);
}

TEST_CASE("merge_sources combines Vulkan, sysfs, and nvidia-smi rows by PCI bus") {
  InventoryDevice vulkan;
  vulkan.name = "NVIDIA GB206";
  vulkan.pci_bus = "0001:09:00.0";
  vulkan.vendor_id = 0x10de;
  vulkan.device_id = 0x2d04;
  vulkan.vulkan_available = true;
  vulkan.vram_capacity_bytes = 16ull << 30;
  vulkan.sources.push_back("vulkan");

  SysfsGpu sysfs;
  sysfs.pci_bus = "0001:09:00.0";
  sysfs.kernel_driver = "nvidia";
  sysfs.external = true;
  sysfs.external_known = true;

  NvidiaSmiRow smi;
  smi.pci_bus = "0001:09:00.0";
  smi.name = "NVIDIA GeForce RTX 5060 Ti";
  smi.gpu_busy_percent = 42.0;
  smi.gpu_busy_known = true;
  smi.vram_used_bytes = 2ull << 30;
  smi.vram_used_known = true;
  smi.vram_capacity_bytes = 16ull << 30;
  smi.vram_capacity_known = true;

  std::vector<InventoryDevice> devices{vulkan};
  omarchy_info::merge_sysfs_rows(devices, {sysfs});
  omarchy_info::merge_nvidia_rows(devices, {smi});

  REQUIRE(devices.size() == 1);
  CHECK(devices[0].name == "NVIDIA GeForce RTX 5060 Ti");
  CHECK(devices[0].kernel_driver == "nvidia");
  CHECK(devices[0].external_known);
  CHECK(devices[0].external);
  CHECK(devices[0].gpu_busy_percent == doctest::Approx(42.0));
  CHECK(devices[0].vram_used_bytes == 2ull << 30);
  CHECK(devices[0].memory_load_percent == doctest::Approx(12.5));
}

TEST_CASE("parse_nvidia_smi_csv keeps a row whose memory fields are N/A") {
  const auto rows = omarchy_info::parse_nvidia_smi_csv(
      "00000001:09:00.0, NVIDIA GeForce RTX 5060 Ti, 41, N/A, N/A\n");
  REQUIRE(rows.size() == 1);
  CHECK(rows[0].pci_bus == "0001:09:00.0");
  CHECK(rows[0].gpu_busy_known);
  CHECK(rows[0].gpu_busy_percent == doctest::Approx(41.0));
  CHECK_FALSE(rows[0].vram_used_known);
  CHECK_FALSE(rows[0].vram_capacity_known);
}

TEST_CASE("merge_sysfs_rows falls back to a unique vendor/device match") {
  // A Vulkan device without VK_EXT_pci_bus_info has no bus address; PCI
  // vendor/device IDs still identify it when exactly one candidate matches.
  InventoryDevice vulkan;
  vulkan.name = "Intel B60";
  vulkan.vendor_id = 0x8086;
  vulkan.device_id = 0xe211;
  vulkan.vulkan_available = true;
  vulkan.sources.push_back("vulkan");

  SysfsGpu sysfs;
  sysfs.pci_bus = "0001:05:00.0";
  sysfs.name = "Intel Arc Pro B60";
  sysfs.vendor_id = 0x8086;
  sysfs.device_id = 0xe211;
  sysfs.kernel_driver = "xe";
  sysfs.vram_capacity_bytes = 20ull << 30;
  sysfs.external = true;
  sysfs.external_known = true;

  std::vector<InventoryDevice> devices{vulkan};
  omarchy_info::merge_sysfs_rows(devices, {sysfs});
  REQUIRE(devices.size() == 1);
  CHECK(devices[0].pci_bus == "0001:05:00.0");
  CHECK(devices[0].kernel_driver == "xe");
  CHECK(devices[0].vram_capacity_bytes == 20ull << 30);
  CHECK(devices[0].external);
}

TEST_CASE("merge_sysfs_rows does not collapse ambiguous identical devices") {
  // Two identical cards: a bus-less Vulkan device matching both by
  // vendor/device must stay its own row instead of merging into one.
  InventoryDevice vulkan;
  vulkan.name = "Intel B60";
  vulkan.vendor_id = 0x8086;
  vulkan.device_id = 0xe211;
  vulkan.vulkan_available = true;
  vulkan.sources.push_back("vulkan");

  SysfsGpu first;
  first.pci_bus = "0001:05:00.0";
  first.vendor_id = 0x8086;
  first.device_id = 0xe211;
  first.kernel_driver = "xe";
  SysfsGpu second;
  second.pci_bus = "0001:0a:00.0";
  second.vendor_id = 0x8086;
  second.device_id = 0xe211;
  second.kernel_driver = "xe";

  std::vector<InventoryDevice> devices{vulkan};
  omarchy_info::merge_sysfs_rows(devices, {first, second});
  REQUIRE(devices.size() == 3);
  CHECK(devices[0].pci_bus.empty());
  CHECK(devices[1].pci_bus == "0001:05:00.0");
  CHECK(devices[2].pci_bus == "0001:0a:00.0");
}

TEST_CASE("merge_sysfs_rows keeps an unmatched eGPU as its own row") {
  SysfsGpu sysfs;
  sysfs.name = "Intel Arc Pro B60";
  sysfs.pci_bus = "0001:05:00.0";
  sysfs.vendor_id = 0x8086;
  sysfs.device_id = 0xe211;
  sysfs.kernel_driver = "xe";
  sysfs.external = true;
  sysfs.external_known = true;

  std::vector<InventoryDevice> devices;
  omarchy_info::merge_sysfs_rows(devices, {sysfs});
  REQUIRE(devices.size() == 1);
  CHECK(devices[0].name == "Intel Arc Pro B60");
  CHECK(devices[0].pci_bus == "0001:05:00.0");
  CHECK(devices[0].vendor_id == 0x8086);
  CHECK(devices[0].device_id == 0xe211);
  CHECK(devices[0].kernel_driver == "xe");
  CHECK(devices[0].external);
}

} // namespace
