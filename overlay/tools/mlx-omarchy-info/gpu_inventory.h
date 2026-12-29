// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace omarchy_info {

struct MemoryUsage {
  uint64_t capacity_bytes{0};
  uint64_t used_bytes{0};
  bool used_known{false};
  bool unified_memory{false};
};

// Pick the memory pool a pooling scheduler should budget. Discrete GPUs use
// their largest DEVICE_LOCAL heap; unified-memory GPUs use the host-visible
// heap. Current usage is deliberately NOT taken from Vulkan:
// VK_EXT_memory_budget heapUsage is defined per-process, so a one-shot
// inventory process would report a misleading ~0. Only system-wide counters
// (driver sysfs, nvidia-smi) fill vram_used_bytes.
MemoryUsage select_memory_usage(
    const VkPhysicalDeviceMemoryProperties& memory,
    VkPhysicalDeviceType device_type);

struct NvidiaSmiRow {
  std::string pci_bus;
  std::string name;
  uint64_t vram_capacity_bytes{0};
  uint64_t vram_used_bytes{0};
  bool vram_capacity_known{false};
  bool vram_used_known{false};
  double gpu_busy_percent{0.0};
  bool gpu_busy_known{false};
};

struct SysfsGpu {
  std::string name;
  std::string pci_bus;
  std::string kernel_driver;
  uint32_t vendor_id{0};
  uint32_t device_id{0};
  uint64_t vram_capacity_bytes{0};
  uint64_t vram_used_bytes{0};
  bool vram_used_known{false};
  double gpu_busy_percent{0.0};
  bool gpu_busy_known{false};
  bool external{false};
  bool external_known{false};
  std::string agx_stats_path;
  uint64_t agx_busy_ns{0};
  bool agx_busy_known{false};
};

struct InventoryDevice {
  int inventory_index{-1};
  int vulkan_index{-1};
  std::string name;
  std::string device_type;
  std::string pci_bus;
  std::string kernel_driver;
  std::string vulkan_driver_name;
  std::string vulkan_device_uuid;
  std::string vulkan_api_version;
  uint32_t vendor_id{0};
  uint32_t device_id{0};
  uint64_t vram_capacity_bytes{0};
  uint64_t vram_used_bytes{0};
  double memory_load_percent{0.0};
  double gpu_busy_percent{0.0};
  bool vulkan_available{false};
  bool unified_memory{false};
  bool unified_memory_known{false};
  bool vram_used_known{false};
  bool memory_load_known{false};
  bool gpu_busy_known{false};
  bool external{false};
  bool external_known{false};
  std::vector<std::string> sources;
};

struct GpuInventory {
  std::vector<InventoryDevice> devices;
  std::vector<std::string> warnings;
  bool vulkan_enumerated{false};
  bool nvidia_smi_enumerated{false};
};

std::string normalize_pci_bus(const std::string& bus);
std::vector<NvidiaSmiRow> parse_nvidia_smi_csv(const std::string& text);
std::string device_type_name(VkPhysicalDeviceType type);
std::string uuid_string(const uint8_t uuid[VK_UUID_SIZE]);
std::string vulkan_version_string(uint32_t version);

void merge_sysfs_rows(
    std::vector<InventoryDevice>& devices,
    const std::vector<SysfsGpu>& rows);
void merge_nvidia_rows(
    std::vector<InventoryDevice>& devices,
    const std::vector<NvidiaSmiRow>& rows);

// Read the local hardware inventory. Vulkan supplies device identity and
// heap capacity; sysfs and nvidia-smi supply kernel topology and live load
// where the driver exposes it. The scan is read-only. nvidia-smi is run
// under a bounded `timeout` because a torn driver can otherwise wedge it.
GpuInventory collect_gpu_inventory(
    const std::filesystem::path& sysfs_root = "/sys",
    int agx_sample_ms = 100,
    bool use_nvidia_smi = true);

} // namespace omarchy_info
