// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "gpu_inventory.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <regex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace omarchy_info {
namespace {

std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

bool parse_u64(const std::string& text, uint64_t& out) {
  const std::string value = trim(text);
  if (value.empty()) {
    return false;
  }
  uint64_t parsed = 0;
  const auto* end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, parsed, 10);
  if (result.ec != std::errc() || result.ptr != end) {
    return false;
  }
  out = parsed;
  return true;
}

bool parse_double_strict(const std::string& text, double& out) {
  const std::string value = trim(text);
  if (value.empty()) {
    return false;
  }
  char* end = nullptr;
  errno = 0;
  const double parsed = std::strtod(value.c_str(), &end);
  if (errno != 0 || end != value.c_str() + value.size()) {
    return false;
  }
  out = parsed;
  return true;
}

bool parse_hex_u32(const std::string& text, uint32_t& out) {
  std::string value = trim(text);
  if (value.rfind("0x", 0) == 0 || value.rfind("0X", 0) == 0) {
    value.erase(0, 2);
  }
  if (value.empty() || value.size() > 8 ||
      !std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return std::isxdigit(c) != 0;
      })) {
    return false;
  }
  out = static_cast<uint32_t>(std::stoul(value, nullptr, 16));
  return true;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) {
    return {};
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return trim(ss.str());
}

uint64_t read_u64_file(const std::filesystem::path& path) {
  uint64_t value = 0;
  return parse_u64(read_text(path), value) ? value : 0;
}

uint32_t read_hex_file(const std::filesystem::path& path) {
  uint32_t value = 0;
  return parse_hex_u32(read_text(path), value) ? value : 0;
}

void add_source(InventoryDevice& device, const char* source) {
  if (std::find(device.sources.begin(), device.sources.end(), source) ==
      device.sources.end()) {
    device.sources.emplace_back(source);
  }
}

void refresh_memory_load(InventoryDevice& device) {
  device.memory_load_known =
      device.vram_capacity_bytes != 0 && device.vram_used_known;
  device.memory_load_percent = device.memory_load_known
      ? 100.0 * static_cast<double>(device.vram_used_bytes) /
          static_cast<double>(device.vram_capacity_bytes)
      : 0.0;
}

bool is_apple_kernel_driver(const std::string& driver) {
  return driver == "asahi" || driver == "apple" || driver == "aurora";
}

bool is_apple_vulkan_device(const InventoryDevice& device) {
  return device.vendor_id == 0x106b || device.vendor_id == 0x10005 ||
      device.name.find("Apple") != std::string::npos ||
      device.vulkan_driver_name.find("Borealis") != std::string::npos ||
      device.vulkan_driver_name.find("Honeykrisp") != std::string::npos;
}

bool matches_sysfs(const InventoryDevice& device, const SysfsGpu& row) {
  if (!device.pci_bus.empty() && !row.pci_bus.empty()) {
    return normalize_pci_bus(device.pci_bus) == normalize_pci_bus(row.pci_bus);
  }
  return row.pci_bus.empty() && is_apple_kernel_driver(row.kernel_driver) &&
      is_apple_vulkan_device(device);
}

int find_sysfs_match(
    const std::vector<InventoryDevice>& devices,
    const SysfsGpu& row,
    const std::unordered_map<uint64_t, int>& row_id_counts) {
  for (size_t i = 0; i < devices.size(); ++i) {
    if (matches_sysfs(devices[i], row)) {
      return static_cast<int>(i);
    }
  }
  // A Vulkan device without VK_EXT_pci_bus_info carries no bus address, so
  // the PCI match above cannot fire. PCI vendor/device IDs are the same
  // integers on both sides for real hardware; merge only when the pairing is
  // unambiguous: exactly one bus-less candidate device and exactly one sysfs
  // row carry the pair. Twin identical cards then stay separate rows rather
  // than collapsing into one phantom device with guessed topology.
  const uint64_t key =
      (static_cast<uint64_t>(row.vendor_id) << 32) | row.device_id;
  const auto rows_with_id = row_id_counts.find(key);
  if (row.vendor_id == 0 || row.device_id == 0 ||
      rows_with_id == row_id_counts.end() || rows_with_id->second != 1) {
    return -1;
  }
  int candidate = -1;
  int count = 0;
  for (size_t i = 0; i < devices.size(); ++i) {
    const auto& device = devices[i];
    if (device.pci_bus.empty() &&
        device.vendor_id == row.vendor_id &&
        device.device_id == row.device_id) {
      candidate = static_cast<int>(i);
      ++count;
    }
  }
  return count == 1 ? candidate : -1;
}

int find_pci_match(
    const std::vector<InventoryDevice>& devices,
    const std::string& pci_bus) {
  const std::string wanted = normalize_pci_bus(pci_bus);
  if (wanted.empty()) {
    return -1;
  }
  for (size_t i = 0; i < devices.size(); ++i) {
    if (!devices[i].pci_bus.empty() &&
        normalize_pci_bus(devices[i].pci_bus) == wanted) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

bool external_topology(const std::filesystem::path& device_path) {
  std::error_code ec;
  std::filesystem::path path = std::filesystem::canonical(device_path, ec);
  if (ec) {
    path = device_path;
  }
  for (int depth = 0; depth < 24 && !path.empty(); ++depth) {
    if (read_text(path / "external_facing") == "1" ||
        read_text(path / "removable") == "removable") {
      return true;
    }
    // Apple Silicon USB4: the kernel exposes no external_facing/removable
    // attributes, but a PCI device whose ancestry passes through the
    // thunderbolt controller driver (thunderbolt-apple-acio) is behind the
    // USB4 tunnel by construction.
    const auto driver = std::filesystem::read_symlink(path / "driver", ec);
    if (!ec && driver.filename().string().find("thunderbolt") !=
                   std::string::npos) {
      return true;
    }
    const auto parent = path.parent_path();
    if (parent == path || parent.empty() || parent == path.root_path()) {
      break;
    }
    path = parent;
  }
  return false;
}

std::unordered_map<std::string, uint64_t> read_key_values(
    const std::filesystem::path& path) {
  std::unordered_map<std::string, uint64_t> values;
  std::ifstream in(path);
  std::string key;
  std::string text;
  while (in >> key >> text) {
    uint64_t value = 0;
    if (parse_u64(text, value)) {
      values[key] = value;
    }
  }
  return values;
}

bool card_directory(const std::filesystem::path& path) {
  const std::string name = path.filename().string();
  if (name.rfind("card", 0) != 0 || name.size() == 4) {
    return false;
  }
  return std::all_of(name.begin() + 4, name.end(), [](unsigned char c) {
    return std::isdigit(c) != 0;
  });
}

std::vector<SysfsGpu> scan_sysfs(
    const std::filesystem::path& root,
    int agx_sample_ms,
    std::vector<std::string>& warnings) {
  std::vector<SysfsGpu> rows;
  const auto drm_root = root / "class/drm";
  std::error_code ec;
  if (!std::filesystem::exists(drm_root, ec)) {
    return rows;
  }
  // Compute-capable GPUs expose a render node; display-only DRM devices
  // (apple-drm, simpledrm framebuffers) do not. When any render node
  // exists, cards without one are not GPUs for pooling purposes.
  std::vector<std::string> render_devices;
  for (const auto& entry : std::filesystem::directory_iterator(drm_root, ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("renderD", 0) != 0) {
      continue;
    }
    const auto canonical =
        std::filesystem::canonical(entry.path() / "device", ec);
    if (!ec) {
      render_devices.push_back(canonical.string());
    }
  }
  for (const auto& entry : std::filesystem::directory_iterator(drm_root, ec)) {
    if (ec || !card_directory(entry.path())) {
      continue;
    }
    const auto device_path = entry.path() / "device";
    if (!std::filesystem::exists(device_path, ec)) {
      continue;
    }
    if (!render_devices.empty()) {
      const auto canonical = std::filesystem::canonical(device_path, ec);
      if (!ec &&
          std::find(render_devices.begin(), render_devices.end(),
                    canonical.string()) == render_devices.end()) {
        continue;
      }
    }
    SysfsGpu row;
    row.vendor_id = read_hex_file(device_path / "vendor");
    row.device_id = read_hex_file(device_path / "device");
    row.name = read_text(device_path / "product_name");
    row.vram_capacity_bytes = read_u64_file(device_path / "mem_info_vram_total");
    {
      const std::string used_text =
          read_text(device_path / "mem_info_vram_used");
      uint64_t used_value = 0;
      if (!used_text.empty() && parse_u64(used_text, used_value)) {
        row.vram_used_bytes = used_value;
        row.vram_used_known = true;
      }
    }

    std::error_code link_error;
    const auto driver = std::filesystem::read_symlink(
        device_path / "driver", link_error);
    if (!link_error) {
      row.kernel_driver = driver.filename().string();
    }

    const std::string uevent = read_text(device_path / "uevent");
    std::istringstream lines(uevent);
    std::string line;
    while (std::getline(lines, line)) {
      const std::string prefix = "PCI_SLOT_NAME=";
      if (line.rfind(prefix, 0) == 0) {
        row.pci_bus = normalize_pci_bus(line.substr(prefix.size()));
      }
    }

    const uint64_t busy = read_u64_file(device_path / "gpu_busy_percent");
    if (busy != 0 || std::filesystem::exists(device_path / "gpu_busy_percent", ec)) {
      row.gpu_busy_percent = static_cast<double>(busy);
      row.gpu_busy_known = true;
    }

    const auto agx_stats = device_path / "agx_stats";
    if (std::filesystem::exists(agx_stats, ec)) {
      const auto stats = read_key_values(agx_stats);
      const auto busy = stats.find("busy_ns");
      if (busy != stats.end()) {
        row.agx_stats_path = agx_stats.string();
        row.agx_busy_ns = busy->second;
        row.agx_busy_known = true;
      }
    }

    row.external = external_topology(device_path);
    // Positive evidence (external_facing/removable on the device or an
    // ancestor) is the only external=yes. Absence of that evidence is not
    // proof of internal for a PCI device (egpu_doctor calls it unverified),
    // so the only negative we assert is a non-PCI Apple platform GPU.
    row.external_known = row.external ||
        (row.pci_bus.empty() && is_apple_kernel_driver(row.kernel_driver));
    if (row.name.empty()) {
      row.name = !row.kernel_driver.empty() ? row.kernel_driver : row.pci_bus;
    }
    rows.push_back(std::move(row));
  }

  bool has_agx = false;
  for (const auto& row : rows) {
    has_agx = has_agx || !row.agx_stats_path.empty();
  }
  if (has_agx && agx_sample_ms > 0) {
    const auto start = std::chrono::steady_clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(agx_sample_ms));
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    for (auto& row : rows) {
      if (row.agx_stats_path.empty() || row.gpu_busy_known) {
        continue;
      }
      const auto stats = read_key_values(row.agx_stats_path);
      const auto busy = stats.find("busy_ns");
      if (busy != stats.end() && busy->second >= row.agx_busy_ns &&
          elapsed > 0.0) {
        const double percent = 100.0 *
            (static_cast<double>(busy->second - row.agx_busy_ns) / 1e9) /
            elapsed;
        row.gpu_busy_percent = std::clamp(percent, 0.0, 100.0);
        row.gpu_busy_known = true;
      }
    }
  }
  return rows;
}

struct VulkanApi {
  void* library{nullptr};
  PFN_vkGetInstanceProcAddr GetInstanceProcAddr{nullptr};
  PFN_vkCreateInstance CreateInstance{nullptr};
  PFN_vkEnumerateInstanceVersion EnumerateInstanceVersion{nullptr};
  PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices{nullptr};
  PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2{nullptr};
  PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2{nullptr};
  PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties{nullptr};
  PFN_vkDestroyInstance DestroyInstance{nullptr};

  ~VulkanApi() {
    if (library != nullptr) {
      dlclose(library);
    }
  }
};

template <typename T>
T load_sym(void* library, const char* name) {
  return reinterpret_cast<T>(dlsym(library, name));
}

bool load_vulkan_api(VulkanApi& api, std::string& error) {
  api.library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (api.library == nullptr) {
    api.library = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  }
  if (api.library == nullptr) {
    error = "Vulkan loader not found";
    return false;
  }
  api.GetInstanceProcAddr = load_sym<PFN_vkGetInstanceProcAddr>(
      api.library, "vkGetInstanceProcAddr");
  if (api.GetInstanceProcAddr == nullptr) {
    error = "Vulkan loader has no vkGetInstanceProcAddr";
    return false;
  }
  auto load_instance0 = [&](const char* name) {
    return reinterpret_cast<PFN_vkVoidFunction>(
        api.GetInstanceProcAddr(nullptr, name));
  };
  api.CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
      load_instance0("vkCreateInstance"));
  api.EnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      load_instance0("vkEnumerateInstanceVersion"));
  if (api.CreateInstance == nullptr || api.EnumerateInstanceVersion == nullptr) {
    error = "Vulkan loader predates Vulkan 1.1";
    return false;
  }
  return true;
}

bool load_instance_api(VulkanApi& api, VkInstance instance, std::string& error) {
  auto load = [&](const char* name) {
    return api.GetInstanceProcAddr(instance, name);
  };
  api.EnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      load("vkEnumeratePhysicalDevices"));
  api.GetPhysicalDeviceProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      load("vkGetPhysicalDeviceProperties2"));
  api.GetPhysicalDeviceMemoryProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
      load("vkGetPhysicalDeviceMemoryProperties2"));
  api.EnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      load("vkEnumerateDeviceExtensionProperties"));
  api.DestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
      load("vkDestroyInstance"));
  if (!api.EnumeratePhysicalDevices || !api.GetPhysicalDeviceProperties2 ||
      !api.GetPhysicalDeviceMemoryProperties2 ||
      !api.EnumerateDeviceExtensionProperties || !api.DestroyInstance) {
    error = "Vulkan instance lacks physical-device inventory entry points";
    return false;
  }
  return true;
}

bool has_extension(
    const std::vector<VkExtensionProperties>& extensions,
    const char* name) {
  return std::any_of(extensions.begin(), extensions.end(), [&](const auto& ext) {
    return std::strcmp(ext.extensionName, name) == 0;
  });
}

std::vector<InventoryDevice> scan_vulkan(std::vector<std::string>& warnings) {
  VulkanApi api;
  std::string error;
  if (!load_vulkan_api(api, error)) {
    warnings.push_back(error);
    return {};
  }

  // Never request more than the loader provides: an older loader rejects the
  // instance outright, which would cost the whole Vulkan half of the
  // inventory.
  uint32_t loader_version = VK_API_VERSION_1_1;
  uint32_t queried = 0;
  if (api.EnumerateInstanceVersion(&queried) == VK_SUCCESS && queried != 0) {
    loader_version = queried;
  }
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "mlx-omarchy-info";
  app.pEngineName = "mlx-omarchy";
  app.apiVersion = std::min(loader_version, VK_API_VERSION_1_3);
  VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  create.pApplicationInfo = &app;
  VkInstance instance = VK_NULL_HANDLE;
  const VkResult created = api.CreateInstance(&create, nullptr, &instance);
  if (created != VK_SUCCESS) {
    warnings.push_back("vkCreateInstance failed with VkResult " + std::to_string(created));
    return {};
  }
  if (!load_instance_api(api, instance, error)) {
    warnings.push_back(error);
    if (api.DestroyInstance) {
      api.DestroyInstance(instance, nullptr);
    }
    return {};
  }

  uint32_t count = 0;
  VkResult result = api.EnumeratePhysicalDevices(instance, &count, nullptr);
  if (result != VK_SUCCESS || count == 0) {
    if (result != VK_SUCCESS) {
      warnings.push_back("vkEnumeratePhysicalDevices failed with VkResult " +
                         std::to_string(result));
    }
    api.DestroyInstance(instance, nullptr);
    return {};
  }
  std::vector<VkPhysicalDevice> physical(count);
  result = api.EnumeratePhysicalDevices(instance, &count, physical.data());
  if (result != VK_SUCCESS) {
    warnings.push_back("vkEnumeratePhysicalDevices readback failed with VkResult " +
                       std::to_string(result));
    count = 0;
  }

  std::vector<InventoryDevice> devices;
  for (uint32_t index = 0; index < count; ++index) {
    uint32_t extension_count = 0;
    std::vector<VkExtensionProperties> extensions;
    if (api.EnumerateDeviceExtensionProperties(
            physical[index], nullptr, &extension_count, nullptr) == VK_SUCCESS) {
      extensions.resize(extension_count);
      api.EnumerateDeviceExtensionProperties(
          physical[index], nullptr, &extension_count, extensions.data());
    }
    const bool pci_bus_info =
        has_extension(extensions, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);

    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties ids{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceDriverProperties driver{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    driver.pNext = &ids;
    if (pci_bus_info) {
      ids.pNext = &pci;
    }
    VkPhysicalDeviceProperties2 props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &driver;
    api.GetPhysicalDeviceProperties2(physical[index], &props);

    if (props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
      continue;
    }

    VkPhysicalDeviceMemoryProperties2 memory{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    api.GetPhysicalDeviceMemoryProperties2(physical[index], &memory);
    const MemoryUsage usage = select_memory_usage(
        memory.memoryProperties, props.properties.deviceType);

    InventoryDevice device;
    device.vulkan_index = static_cast<int>(index);
    device.name = props.properties.deviceName;
    device.device_type = device_type_name(props.properties.deviceType);
    device.vendor_id = props.properties.vendorID;
    device.device_id = props.properties.deviceID;
    device.vulkan_driver_name = driver.driverName;
    device.vulkan_device_uuid = uuid_string(ids.deviceUUID);
    device.vulkan_api_version = vulkan_version_string(props.properties.apiVersion);
    device.vulkan_available = true;
    // UMA is a hardware property of integrated GPUs. A discrete card with
    // a host-visible BAR window still has its own VRAM, so the raw
    // memory-layout overlap in usage.unified_memory is not reported here.
    device.unified_memory =
        props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    device.unified_memory_known = true;
    device.vram_capacity_bytes = usage.capacity_bytes;
    device.vram_used_bytes = usage.used_bytes;
    device.vram_used_known = usage.used_known;
    if (pci_bus_info) {
      std::ostringstream bus;
      bus << std::hex << std::setfill('0') << std::setw(4) << pci.pciDomain
          << ":" << std::setw(2) << pci.pciBus << ":" << std::setw(2)
          << pci.pciDevice << "." << pci.pciFunction;
      device.pci_bus = bus.str();
    }
    refresh_memory_load(device);
    add_source(device, "vulkan");
    devices.push_back(std::move(device));
  }

  api.DestroyInstance(instance, nullptr);
  return devices;
}

// fork + poll + SIGKILL with a hard deadline: the inventory never blocks on
// nvidia-smi. `timeout -k` is not enough here because a driver-wedged
// nvidia-smi in D-state ignores every signal and popen/pclose would hang the
// CLI; this implementation never waits on the child past the deadline. A
// child that still cannot die is left for init to reap when this short-lived
// process exits.
std::optional<std::string> run_nvidia_smi(std::vector<std::string>& warnings) {
  int pipefd[2];
  if (pipe(pipefd) != 0) {
    return std::nullopt;
  }
  const pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    return std::nullopt;
  }
  if (pid == 0) {
    close(pipefd[0]);
    if (dup2(pipefd[1], STDOUT_FILENO) < 0) {
      _exit(127);
    }
    const int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      dup2(devnull, STDERR_FILENO);
    }
    execlp("nvidia-smi", "nvidia-smi",
           "--query-gpu=pci.bus_id,name,utilization.gpu,memory.used,memory.total",
           "--format=csv,noheader,nounits",
           static_cast<const char*>(nullptr));
    _exit(127);
  }
  close(pipefd[1]);

  std::string output;
  bool eof = false;
  bool timed_out = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
  std::array<char, 4096> buffer{};
  while (!eof) {
    const auto remaining = deadline - std::chrono::steady_clock::now();
    if (remaining <= std::chrono::steady_clock::duration::zero()) {
      timed_out = true;
      break;
    }
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(remaining).count();
    pollfd pfd{pipefd[0], POLLIN, 0};
    const int ready = poll(&pfd, 1, static_cast<int>(ms));
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (ready == 0) {
      continue;
    }
    if ((pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
      const ssize_t n = read(pipefd[0], buffer.data(), buffer.size());
      if (n > 0) {
        output.append(buffer.data(), static_cast<size_t>(n));
      } else if (n == 0 ||
                 (n < 0 && errno != EINTR && errno != EAGAIN)) {
        eof = true;
      }
    }
  }
  close(pipefd[0]);
  if (timed_out) {
    kill(pid, SIGKILL);
    warnings.push_back(
        "nvidia-smi did not answer within 2.5s; its rows are missing");
  }
  // Reap without ever blocking past ~100 ms; see the comment above.
  int status = 0;
  for (int attempt = 0; attempt < 20; ++attempt) {
    if (waitpid(pid, &status, WNOHANG) != 0) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  if (timed_out || output.empty()) {
    return std::nullopt;
  }
  return output;
}

void assign_indices(std::vector<InventoryDevice>& devices) {
  // Mirror the MLX backend's stable order (device.cpp device_order): discrete
  // GPUs first, everything else Vulkan gave us in discovery order, then
  // sysfs-only rows the backend does not see.
  const auto rank = [](const InventoryDevice& device) {
    if (device.device_type == "discrete") {
      return 0;
    }
    return device.vulkan_index >= 0 ? 1 : 2;
  };
  std::stable_sort(devices.begin(), devices.end(), [&rank](const auto& a, const auto& b) {
    return rank(a) < rank(b);
  });
  for (size_t i = 0; i < devices.size(); ++i) {
    devices[i].inventory_index = static_cast<int>(i);
  }
}

} // namespace

MemoryUsage select_memory_usage(
    const VkPhysicalDeviceMemoryProperties& memory,
    VkPhysicalDeviceType device_type) {
  uint64_t device_local = 0;
  uint32_t device_local_heap = VK_MAX_MEMORY_HEAPS;
  uint64_t host_visible = 0;
  uint32_t host_visible_heap = VK_MAX_MEMORY_HEAPS;
  bool unified = false;

  for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
    const auto& heap = memory.memoryHeaps[i];
    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 &&
        heap.size > device_local) {
      device_local = heap.size;
      device_local_heap = i;
    }
  }
  for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
    const auto& type = memory.memoryTypes[i];
    if (type.heapIndex >= memory.memoryHeapCount) {
      continue;
    }
    const bool visible = (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool coherent = (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    const auto& heap = memory.memoryHeaps[type.heapIndex];
    if (visible && heap.size > host_visible) {
      host_visible = heap.size;
      host_visible_heap = type.heapIndex;
    }
    if (visible && coherent &&
        (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
      unified = true;
    }
  }

  MemoryUsage out;
  out.unified_memory = unified;
  uint32_t usage_heap = VK_MAX_MEMORY_HEAPS;
  // Discrete-card capacity is its device-local VRAM. Integrated and
  // unified-memory GPUs have no separate VRAM pool, so their schedulable
  // capacity is the host-visible heap they share with the system.
  if (device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && device_local != 0) {
    out.capacity_bytes = device_local;
    usage_heap = device_local_heap;
  } else if (host_visible != 0) {
    out.capacity_bytes = host_visible;
    usage_heap = host_visible_heap;
  } else {
    out.capacity_bytes = device_local;
    usage_heap = device_local_heap;
  }
  (void)usage_heap;
  return out;
}

std::string normalize_pci_bus(const std::string& bus) {
  static const std::regex pattern(
      R"(^([0-9a-fA-F]{1,8}):([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\.([0-7])$)");
  std::smatch match;
  const std::string value = trim(bus);
  if (!std::regex_match(value, match, pattern)) {
    return {};
  }
  const auto hex = [](const std::string& text) {
    return static_cast<unsigned>(std::stoul(text, nullptr, 16));
  };
  std::ostringstream out;
  out << std::hex << std::nouppercase << std::setfill('0')
      << std::setw(4) << hex(match[1]) << ":"
      << std::setw(2) << hex(match[2]) << ":"
      << std::setw(2) << hex(match[3]) << "." << match[4].str();
  return out.str();
}

std::vector<NvidiaSmiRow> parse_nvidia_smi_csv(const std::string& text) {
  std::vector<NvidiaSmiRow> rows;
  std::istringstream input(text);
  std::string line;
  while (std::getline(input, line)) {
    std::vector<std::string> fields;
    std::stringstream row(line);
    std::string field;
    while (std::getline(row, field, ',')) {
      fields.push_back(trim(field));
    }
    if (fields.size() != 5) {
      continue;
    }
    NvidiaSmiRow parsed;
    parsed.pci_bus = normalize_pci_bus(fields[0]);
    if (parsed.pci_bus.empty()) {
      continue;
    }
    parsed.name = fields[1];
    double busy = 0.0;
    if (parse_double_strict(fields[2], busy)) {
      parsed.gpu_busy_percent = busy;
      parsed.gpu_busy_known = true;
    }
    // Memory fields are optional (N/A on some driver states): keep the row
    // with identity and utilization rather than dropping everything.
    uint64_t used_mib = 0;
    uint64_t total_mib = 0;
    if (parse_u64(fields[3], used_mib)) {
      parsed.vram_used_bytes = used_mib << 20;
      parsed.vram_used_known = true;
    }
    if (parse_u64(fields[4], total_mib)) {
      parsed.vram_capacity_bytes = total_mib << 20;
      parsed.vram_capacity_known = true;
    }
    rows.push_back(std::move(parsed));
  }
  return rows;
}

std::string device_type_name(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return "cpu";
    default:
      return "other";
  }
}

std::string uuid_string(const uint8_t uuid[VK_UUID_SIZE]) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (int i = 0; i < VK_UUID_SIZE; ++i) {
    out << std::setw(2) << static_cast<unsigned>(uuid[i]);
    if (i == 3 || i == 5 || i == 7 || i == 9) {
      out << '-';
    }
  }
  return out.str();
}

std::string vulkan_version_string(uint32_t version) {
  return std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
      std::to_string(VK_API_VERSION_MINOR(version)) + "." +
      std::to_string(VK_API_VERSION_PATCH(version));
}

void merge_sysfs_rows(
    std::vector<InventoryDevice>& devices,
    const std::vector<SysfsGpu>& rows) {
  std::unordered_map<uint64_t, int> row_id_counts;
  for (const auto& row : rows) {
    const uint64_t key =
        (static_cast<uint64_t>(row.vendor_id) << 32) | row.device_id;
    ++row_id_counts[key];
  }
  for (const auto& row : rows) {
    int index = find_sysfs_match(devices, row, row_id_counts);
    if (index < 0) {
      InventoryDevice device;
      device.name = row.name;
      device.pci_bus = row.pci_bus;
      device.vendor_id = row.vendor_id;
      device.device_id = row.device_id;
      device.device_type = "sysfs";
      devices.push_back(std::move(device));
      index = static_cast<int>(devices.size()) - 1;
    }
    auto& device = devices[static_cast<size_t>(index)];
    if (!row.name.empty() &&
        (device.name.empty() || device.name == device.pci_bus)) {
      device.name = row.name;
    }
    if (!row.kernel_driver.empty()) {
      device.kernel_driver = row.kernel_driver;
    }
    if (device.vendor_id == 0) {
      device.vendor_id = row.vendor_id;
    }
    if (device.device_id == 0) {
      device.device_id = row.device_id;
    }
    if (device.pci_bus.empty()) {
      device.pci_bus = row.pci_bus;
    }
    if (row.external_known) {
      device.external = row.external;
      device.external_known = true;
    }
    if (device.vram_capacity_bytes == 0 && row.vram_capacity_bytes != 0) {
      device.vram_capacity_bytes = row.vram_capacity_bytes;
    }
    if (!device.vram_used_known && row.vram_used_known) {
      device.vram_used_bytes = row.vram_used_bytes;
      device.vram_used_known = true;
    }
    if (!device.gpu_busy_known && row.gpu_busy_known) {
      device.gpu_busy_percent = row.gpu_busy_percent;
      device.gpu_busy_known = true;
    }
    add_source(device, "sysfs");
    refresh_memory_load(device);
  }
}

void merge_nvidia_rows(
    std::vector<InventoryDevice>& devices,
    const std::vector<NvidiaSmiRow>& rows) {
  for (const auto& row : rows) {
    int index = find_pci_match(devices, row.pci_bus);
    if (index < 0) {
      InventoryDevice device;
      device.pci_bus = row.pci_bus;
      device.vendor_id = 0x10de;
      device.device_type = "nvidia";
      devices.push_back(std::move(device));
      index = static_cast<int>(devices.size()) - 1;
    }
    auto& device = devices[static_cast<size_t>(index)];
    if (!row.name.empty()) {
      device.name = row.name;
    }
    if (device.device_type == "sysfs") {
      device.device_type = "discrete";
    }
    if (device.vram_capacity_bytes == 0 && row.vram_capacity_known) {
      device.vram_capacity_bytes = row.vram_capacity_bytes;
    }
    if (!device.vram_used_known && row.vram_used_known) {
      device.vram_used_bytes = row.vram_used_bytes;
      device.vram_used_known = true;
    }
    if (!device.gpu_busy_known && row.gpu_busy_known) {
      device.gpu_busy_percent = row.gpu_busy_percent;
      device.gpu_busy_known = true;
    }
    add_source(device, "nvidia-smi");
    refresh_memory_load(device);
  }
}

GpuInventory collect_gpu_inventory(
    const std::filesystem::path& sysfs_root,
    int agx_sample_ms,
    bool use_nvidia_smi) {
  GpuInventory inventory;
  inventory.devices = scan_vulkan(inventory.warnings);
  inventory.vulkan_enumerated = !inventory.devices.empty();

  const auto sysfs_rows = scan_sysfs(sysfs_root, agx_sample_ms, inventory.warnings);
  merge_sysfs_rows(inventory.devices, sysfs_rows);

  if (use_nvidia_smi) {
    if (const auto output = run_nvidia_smi(inventory.warnings)) {
      merge_nvidia_rows(inventory.devices, parse_nvidia_smi_csv(*output));
      inventory.nvidia_smi_enumerated = true;
    }
  }
  for (auto& device : inventory.devices) {
    refresh_memory_load(device);
  }
  assign_indices(inventory.devices);
  return inventory;
}

} // namespace omarchy_info
