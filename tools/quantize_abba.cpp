// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan parity and matched-ABBA benchmark harness for
// overlay/mlx/backend/omarchy/shaders/quantize.comp across all 6 compiled
// SPIR-V variants (affine f32/f16/bf16 and FP_MODE f32/f16/bf16).
//
// Build:
//   g++ -O2 -std=c++20 tools/quantize_abba.cpp -lvulkan -o quantize_abba
//
// Usage:
//   ./quantize_abba --base-dir <dir> --head-dir <dir> [--device <substr>]
//                   [--mode parity|bench|both] [--rounds 9] [--json <path>]

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ComputeParams {
  uint32_t count = 0;
  uint32_t operation = 0;
  uint32_t lhs_size = 0;
  uint32_t rhs_size = 0;
  uint32_t reduce_size = 0;
  uint32_t output_size = 0;
  uint32_t lhs_offset = 0;
  uint32_t rhs_offset = 0;
  uint32_t output_offset = 0;
  uint32_t aux_size = 0;
  uint32_t aux_offset = 0;
  uint32_t matrix_m = 0;
  uint32_t matrix_n = 0;
  uint32_t matrix_k = 0;
  uint32_t flags = 0;
  float alpha = 0.0f;
  float beta = 0.0f;
  uint32_t dims = 0;
  uint32_t shape[4] = {0, 0, 0, 0};
  uint32_t in_strides[4] = {0, 0, 0, 0};
  uint32_t out_strides[4] = {0, 0, 0, 0};
};

static_assert(sizeof(ComputeParams) == 120, "ComputeParams must match GLSL std430 push constants");

constexpr uint32_t kMaxComputeGroupCountX = 65535u;
constexpr uint32_t kThreadsPerGroup = 256u;

uint32_t dispatch_group_count(uint32_t count) {
  if (count == 0) return 0;
  uint32_t groups = (count - 1u) / kThreadsPerGroup + 1u;
  return std::min(groups, kMaxComputeGroupCountX);
}

void vk_check(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed with VkResult=" + std::to_string(r));
  }
}

// Minimal SHA-256 for SPIR-V provenance.
std::string sha256_hex(const std::vector<uint8_t>& data) {
  static constexpr uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::vector<uint8_t> msg = data;
  uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ull;
  msg.push_back(0x80u);
  while ((msg.size() % 64u) != 56u) msg.push_back(0u);
  for (int i = 7; i >= 0; --i) msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu));
  for (size_t off = 0; off < msg.size(); off += 64u) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(msg[off + 4 * i]) << 24) | (uint32_t(msg[off + 4 * i + 1]) << 16) |
             (uint32_t(msg[off + 4 * i + 2]) << 8) | uint32_t(msg[off + 4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  std::ostringstream oss;
  for (uint32_t x : h) oss << std::hex << std::setfill('0') << std::setw(8) << x;
  return oss.str();
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("Cannot open " + path);
  auto sz = ifs.tellg();
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char*>(buf.data()), sz);
  return buf;
}

uint16_t f32_to_bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  uint32_t bias = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16);
}

uint16_t f32_to_f16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127;
  uint32_t mant = bits & 0x7fffffu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u | (mant >> 13) : 0u));
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
  if (exp < -14) {
    if (exp < -24) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    uint32_t half = (mant >> shift);
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1u);
    if (rem > mid || (rem == mid && (half & 1u))) half += 1u;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
  uint32_t h_mant = mant >> 13;
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    h_mant += 1u;
    if (h_mant == 0x400u) {
      h_mant = 0u;
      h_exp += 0x400u;
    }
  }
  return static_cast<uint16_t>(sign | h_exp | h_mant);
}

struct XorShift64 {
  uint64_t state;
  explicit XorShift64(uint64_t s) : state(s ? s : 0x9e3779b97f4a7c15ull) {}
  uint64_t next_u64() {
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
  }
  float uniform(float lo, float hi) {
    double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
  float normal(float std_dev = 1.0f) {
    float u1 = std::max(uniform(0.0f, 1.0f), 1e-7f);
    float u2 = uniform(0.0f, 1.0f);
    return std_dev * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
  }
};

struct VkCtx {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkQueryPool query_pool = VK_NULL_HANDLE;

  std::string device_name;
  std::string driver_info;
  uint32_t api_version = 0;
  uint32_t subgroup_size = 0;
  float timestamp_period = 0.0f;
  bool has_timestamps = false;
  bool has_f16 = false;
  bool has_bf16 = false;

  void init(const std::string& device_filter) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "quantize_abba";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    uint32_t dev_count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> devs(dev_count);
    vk_check(vkEnumeratePhysicalDevices(instance, &dev_count, devs.data()), "vkEnumeratePhysicalDevices");

    int chosen = -1;
    for (uint32_t i = 0; i < dev_count; ++i) {
      VkPhysicalDeviceProperties p{};
      vkGetPhysicalDeviceProperties(devs[i], &p);
      std::string name(p.deviceName);
      if (!device_filter.empty()) {
        std::string nl = name, fl = device_filter;
        std::transform(nl.begin(), nl.end(), nl.begin(), ::tolower);
        std::transform(fl.begin(), fl.end(), fl.begin(), ::tolower);
        if (nl.find(fl) != std::string::npos) {
          chosen = static_cast<int>(i);
          break;
        }
      } else {
        if (chosen < 0) chosen = static_cast<int>(i);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
          VkPhysicalDeviceProperties prev{};
          vkGetPhysicalDeviceProperties(devs[chosen], &prev);
          if (prev.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) chosen = static_cast<int>(i);
        }
      }
    }
    if (chosen < 0) throw std::runtime_error("No matching Vulkan physical device found");
    phys = devs[chosen];

    VkPhysicalDeviceDriverProperties driver_props{};
    driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &driver_props;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    device_name = props2.properties.deviceName;
    driver_info = std::string(driver_props.driverName) + " " + driver_props.driverInfo;
    api_version = props2.properties.apiVersion;
    subgroup_size = sg_props.subgroupSize;
    timestamp_period = props2.properties.limits.timestampPeriod;

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    bool found_q = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
      if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        queue_family = i;
        has_timestamps = (timestamp_period > 0.0f) && (qfs[i].timestampValidBits > 0);
        found_q = true;
        break;
      }
    }
    if (!found_q) throw std::runtime_error("No compute queue family");

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDevice16BitStorageFeatures f16{};
    f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    f16.pNext = &f12;
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.pNext = &f16;
    vkGetPhysicalDeviceFeatures2(phys, &feats2);

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.shaderFloat16 = f12.shaderFloat16;
    en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    en12.shaderInt8 = f12.shaderInt8;
    VkPhysicalDevice16BitStorageFeatures en16{};
    en16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    en16.storageBuffer16BitAccess = f16.storageBuffer16BitAccess;
    en16.pNext = &en12;
    VkPhysicalDeviceFeatures2 en_feats{};
    en_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_feats.features.shaderInt16 = feats2.features.shaderInt16;
    en_feats.pNext = &en16;

    has_f16 = (f16.storageBuffer16BitAccess == VK_TRUE) && (f12.shaderFloat16 == VK_TRUE);
    has_bf16 = (f16.storageBuffer16BitAccess == VK_TRUE) && (feats2.features.shaderInt16 == VK_TRUE);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en_feats;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = queue_family;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vk_check(vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool), "vkCreateCommandPool");

    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    for (uint32_t i = 0; i < 4; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 4;
    dslci.pBindings = bindings.data();
    vk_check(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &ds_layout), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(ComputeParams);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &ds_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout), "vkCreatePipelineLayout");

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 16;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    vk_check(vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool), "vkCreateDescriptorPool");

    if (has_timestamps) {
      VkQueryPoolCreateInfo qpci{};
      qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = 2;
      vk_check(vkCreateQueryPool(device, &qpci, nullptr, &query_pool), "vkCreateQueryPool");
    }
  }

  uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    throw std::runtime_error("No suitable Vulkan memory type");
  }

  struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
  };

  Buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) const {
    Buffer out{};
    out.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = out.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(device, &bci, nullptr, &out.buf), "vkCreateBuffer");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device, out.buf, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mr.memoryTypeBits, props);
    vk_check(vkAllocateMemory(device, &mai, nullptr, &out.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(device, out.buf, out.mem, 0), "vkBindBufferMemory");
    return out;
  }

  void destroy_buffer(Buffer& b) const {
    if (b.buf) vkDestroyBuffer(device, b.buf, nullptr);
    if (b.mem) vkFreeMemory(device, b.mem, nullptr);
    b = {};
  }

  void upload(const Buffer& dst_dev, const void* src, size_t nbytes) const {
    if (nbytes == 0) return;
    Buffer stg = create_buffer(nbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* ptr = nullptr;
    vk_check(vkMapMemory(device, stg.mem, 0, nbytes, 0, &ptr), "vkMapMemory");
    std::memcpy(ptr, src, nbytes);
    vkUnmapMemory(device, stg.mem);
    copy_buffer(stg.buf, dst_dev.buf, nbytes);
    destroy_buffer(stg);
  }

  void download(const Buffer& src_dev, void* dst, size_t nbytes) const {
    if (nbytes == 0) return;
    Buffer stg = create_buffer(nbytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    copy_buffer(src_dev.buf, stg.buf, nbytes);
    void* ptr = nullptr;
    vk_check(vkMapMemory(device, stg.mem, 0, nbytes, 0, &ptr), "vkMapMemory");
    std::memcpy(dst, ptr, nbytes);
    vkUnmapMemory(device, stg.mem);
    destroy_buffer(stg);
  }

  void copy_buffer(VkBuffer src, VkBuffer dst, VkDeviceSize nbytes) const {
    VkCommandBuffer cmd = alloc_cmd();
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    VkBufferCopy reg{0, 0, nbytes};
    vkCmdCopyBuffer(cmd, src, dst, 1, &reg);
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    submit_and_wait(cmd);
    vkFreeCommandBuffers(device, cmd_pool, 1, &cmd);
  }

  VkCommandBuffer alloc_cmd() const {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmd_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device, &ai, &cmd), "vkAllocateCommandBuffers");
    return cmd;
  }

  void submit_and_wait(VkCommandBuffer cmd) const {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
  }

  VkPipeline create_pipeline(const std::vector<uint8_t>& spv) const {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device, &smci, nullptr, &mod), "vkCreateShaderModule");

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = pipe_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe), "vkCreateComputePipelines");
    vkDestroyShaderModule(device, mod, nullptr);
    return pipe;
  }

  VkDescriptorSet make_desc_set(const std::array<Buffer, 4>& bufs) const {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &ds_layout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device, &ai, &ds), "vkAllocateDescriptorSets");

    std::array<VkDescriptorBufferInfo, 4> infos{};
    std::array<VkWriteDescriptorSet, 4> writes{};
    for (uint32_t i = 0; i < 4; ++i) {
      infos[i] = {bufs[i].buf, 0, VK_WHOLE_SIZE};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, 4, writes.data(), 0, nullptr);
    return ds;
  }

  double run_dispatches_us(VkPipeline pipe, VkDescriptorSet ds, const ComputeParams& params, uint32_t reps) const {
    uint32_t gx = dispatch_group_count(params.count);
    VkCommandBuffer cmd = alloc_cmd();
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    if (has_timestamps) {
      vkCmdResetQueryPool(cmd, query_pool, 0, 2);
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
    for (uint32_t r = 0; r < reps; ++r) {
      vkCmdDispatch(cmd, gx, 1, 1);
      if (r + 1 < reps) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      }
    }
    if (has_timestamps) {
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
    }
    vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    submit_and_wait(cmd);
    vkFreeCommandBuffers(device, cmd_pool, 1, &cmd);

    if (has_timestamps) {
      uint64_t ts[2] = {0, 0};
      vk_check(vkGetQueryPoolResults(device, query_pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
               "vkGetQueryPoolResults");
      double ns = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period);
      return (ns / 1000.0) / static_cast<double>(reps);
    }
    return 0.0;
  }

  ~VkCtx() {
    if (device) {
      vkDeviceWaitIdle(device);
      if (query_pool) vkDestroyQueryPool(device, query_pool, nullptr);
      if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (pipe_layout) vkDestroyPipelineLayout(device, pipe_layout, nullptr);
      if (ds_layout) vkDestroyDescriptorSetLayout(device, ds_layout, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
  }
};

enum class Dtype { F32, F16, BF16 };

size_t elem_bytes(Dtype dt) { return dt == Dtype::F32 ? 4u : 2u; }

std::string variant_name(bool fp_mode, Dtype dt) {
  std::string s = fp_mode ? "quantize_fp_" : "quantize_";
  if (dt == Dtype::F32) s += "f32";
  else if (dt == Dtype::F16) s += "f16";
  else s += "bf16";
  return s;
}

std::vector<uint8_t> encode_floats(const std::vector<float>& vals, Dtype dt) {
  std::vector<uint8_t> out(vals.size() * elem_bytes(dt));
  if (dt == Dtype::F32) {
    std::memcpy(out.data(), vals.data(), out.size());
  } else if (dt == Dtype::F16) {
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_f16(vals[i]);
  } else {
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
  }
  return out;
}

std::vector<float> make_adversarial_input(uint32_t total_elems, uint32_t group_size, uint64_t seed, int dist_kind) {
  XorShift64 rng(seed);
  std::vector<float> x(total_elems);
  if (dist_kind == 0) {
    // Realistic Gaussian weights/activations
    for (uint32_t i = 0; i < total_elems; ++i) x[i] = rng.normal(0.5f);
  } else if (dist_kind == 1) {
    // Mixed edge groups: zeros, negatives, positives, ties, subnormals, huge, inf, nan
    uint32_t num_groups = total_elems / group_size;
    for (uint32_t g = 0; g < num_groups; ++g) {
      uint32_t base = g * group_size;
      uint32_t pattern = g % 10u;
      for (uint32_t j = 0; j < group_size; ++j) {
        if (pattern == 0) x[base + j] = 0.0f;
        else if (pattern == 1) x[base + j] = -std::abs(rng.normal(2.0f)) - 0.1f; // all negative
        else if (pattern == 2) x[base + j] = std::abs(rng.normal(2.0f)) + 0.1f;  // all positive
        else if (pattern == 3) x[base + j] = 3.25f;                               // constant
        else if (pattern == 4) {
          // Exact FP4 thresholds & tie boundaries
          static constexpr float kThresh[] = {
              -6.0f, -5.0f, -3.5f, -2.5f, -1.75f, -1.25f, -0.75f, -0.25f,
              -0.0f, 0.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f};
          x[base + j] = kThresh[(j + g) % 18u];
        } else if (pattern == 5) {
          // Near exact affine halfway boundaries (e.g. 218.5)
          x[base + j] = (j == 0) ? 0.0f : (j == 1) ? 7.654194f : (j == 2) ? 6.55859375f : rng.uniform(-7.0f, 7.0f);
        } else if (pattern == 6) {
          x[base + j] = (j % 4 == 0) ? 1e-20f : (j % 4 == 1) ? -1e-20f : rng.normal(1e-5f);
        } else if (pattern == 7) {
          x[base + j] = (j == 3) ? std::numeric_limits<float>::quiet_NaN() : rng.normal(1.0f);
        } else if (pattern == 8) {
          x[base + j] = std::numeric_limits<float>::quiet_NaN(); // all NaN group
        } else {
          x[base + j] = (j == 0) ? std::numeric_limits<float>::infinity()
                      : (j == 1) ? -std::numeric_limits<float>::infinity()
                                 : rng.normal(100.0f);
        }
      }
    }
  } else {
    // Wide dynamic range uniform
    for (uint32_t i = 0; i < total_elems; ++i) x[i] = rng.uniform(-12.0f, 12.0f);
  }
  return x;
}

struct ParityCase {
  bool fp_mode;
  Dtype dt;
  uint32_t bits;
  uint32_t group_size;
  uint32_t count;
  uint32_t lhs_offset;
  uint32_t rhs_offset;
  uint32_t output_offset;
  uint32_t aux_offset;
  bool has_global_scale;
  uint32_t global_scale_offset;
  float global_scale_val;
  int dist_kind;
};

void run_parity_case(
    const VkCtx& ctx,
    VkPipeline base_pipe,
    VkPipeline head_pipe,
    const ParityCase& pc) {
  uint32_t total_elems = pc.lhs_offset + pc.count * pc.group_size + 16u;
  std::vector<float> host_f = make_adversarial_input(
      total_elems, pc.group_size,
      0x12345678ull ^ (pc.count * 131u) ^ (pc.bits * 17u) ^ (pc.group_size * 7u) ^ pc.dist_kind,
      pc.dist_kind);
  std::vector<uint8_t> in_bytes = encode_floats(host_f, pc.dt);

  uint32_t words_per_group = (pc.group_size * pc.bits) / 32u;
  uint32_t packed_words = pc.output_offset + pc.count * words_per_group + 16u;
  size_t packed_bytes = static_cast<size_t>(packed_words) * 4u;

  size_t scales_bytes = 0;
  size_t aux_bytes = 0;
  if (pc.fp_mode) {
    uint32_t scale_words = (pc.rhs_offset + pc.count + 19u) / 4u;
    scales_bytes = static_cast<size_t>(scale_words) * 4u;
    aux_bytes = static_cast<size_t>(pc.global_scale_offset + 4u) * 4u;
  } else {
    scales_bytes = static_cast<size_t>(pc.rhs_offset + pc.count + 16u) * elem_bytes(pc.dt);
    aux_bytes = static_cast<size_t>(pc.aux_offset + pc.count + 16u) * elem_bytes(pc.dt);
  }

  VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

  auto b_in = ctx.create_buffer(in_bytes.size(), usage, dev_mem);
  auto b_pk = ctx.create_buffer(packed_bytes, usage, dev_mem);
  auto b_sc = ctx.create_buffer(scales_bytes, usage, dev_mem);
  auto b_ax = ctx.create_buffer(aux_bytes, usage, dev_mem);

  ctx.upload(b_in, in_bytes.data(), in_bytes.size());

  std::vector<uint8_t> poison_pk(packed_bytes, 0xA5u);
  std::vector<uint8_t> poison_sc(scales_bytes, 0x5Au);
  std::vector<uint8_t> poison_ax(aux_bytes, 0x3Cu);
  if (pc.fp_mode && pc.has_global_scale) {
    uint32_t gbits;
    std::memcpy(&gbits, &pc.global_scale_val, 4);
    std::memcpy(poison_ax.data() + pc.global_scale_offset * 4u, &gbits, 4);
  }

  ComputeParams params{};
  params.count = pc.count;
  params.operation = pc.bits;
  params.reduce_size = pc.group_size;
  params.lhs_size = pc.count * pc.group_size;
  params.rhs_size = pc.count;
  params.output_size = pc.count * words_per_group;
  params.lhs_offset = pc.lhs_offset;
  params.rhs_offset = pc.rhs_offset;
  params.output_offset = pc.output_offset;
  params.aux_offset = pc.aux_offset;
  params.aux_size = pc.fp_mode ? (pc.has_global_scale ? pc.global_scale_offset : 0u) : pc.count;
  params.flags = (pc.fp_mode && pc.has_global_scale) ? 2u : 0u;

  std::array<VkCtx::Buffer, 4> binds = {b_in, b_pk, b_sc, pc.fp_mode && !pc.has_global_scale ? b_sc : b_ax};
  VkDescriptorSet ds = ctx.make_desc_set(binds);

  // Run base
  ctx.upload(b_pk, poison_pk.data(), poison_pk.size());
  ctx.upload(b_sc, poison_sc.data(), poison_sc.size());
  ctx.upload(b_ax, poison_ax.data(), poison_ax.size());
  ctx.run_dispatches_us(base_pipe, ds, params, 1);
  std::vector<uint8_t> base_pk(packed_bytes), base_sc(scales_bytes), base_ax(aux_bytes);
  ctx.download(b_pk, base_pk.data(), packed_bytes);
  ctx.download(b_sc, base_sc.data(), scales_bytes);
  ctx.download(b_ax, base_ax.data(), aux_bytes);

  // Run head
  ctx.upload(b_pk, poison_pk.data(), poison_pk.size());
  ctx.upload(b_sc, poison_sc.data(), poison_sc.size());
  ctx.upload(b_ax, poison_ax.data(), poison_ax.size());
  ctx.run_dispatches_us(head_pipe, ds, params, 1);
  std::vector<uint8_t> head_pk(packed_bytes), head_sc(scales_bytes), head_ax(aux_bytes);
  ctx.download(b_pk, head_pk.data(), packed_bytes);
  ctx.download(b_sc, head_sc.data(), scales_bytes);
  ctx.download(b_ax, head_ax.data(), aux_bytes);

  vkFreeDescriptorSets(ctx.device, ctx.desc_pool, 1, &ds);
  ctx.destroy_buffer(b_in);
  ctx.destroy_buffer(b_pk);
  ctx.destroy_buffer(b_sc);
  ctx.destroy_buffer(b_ax);

  auto check_eq = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* field) {
    if (a != b) {
      size_t first = 0;
      while (first < a.size() && a[first] == b[first]) ++first;
      std::ostringstream oss;
      oss << "BIT MISMATCH in " << variant_name(pc.fp_mode, pc.dt)
          << " bits=" << pc.bits << " G=" << pc.group_size << " count=" << pc.count
          << " offs=(" << pc.lhs_offset << "," << pc.rhs_offset << "," << pc.output_offset << "," << pc.aux_offset << ")"
          << " dist=" << pc.dist_kind << " field=" << field
          << " at byte " << first << " (base=0x" << std::hex << int(a[first])
          << " head=0x" << int(b[first]) << ")";
      throw std::runtime_error(oss.str());
    }
  };
  check_eq(base_pk, head_pk, "packed");
  check_eq(base_sc, head_sc, "scales");
  if (!pc.fp_mode) check_eq(base_ax, head_ax, "biases");
}

struct BenchCase {
  std::string label;
  bool fp_mode;
  Dtype dt;
  uint32_t bits;
  uint32_t group_size;
  uint32_t count;
  bool has_global_scale;
  uint32_t reps;
};

struct BenchResult {
  BenchCase spec;
  double base_median_us = 0.0;
  double head_median_us = 0.0;
  double median_speedup = 0.0;
  double pair_geo_speedup = 0.0;
  std::vector<double> base_samples_us;
  std::vector<double> head_samples_us;
  bool parity_ok = false;
};

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

BenchResult run_bench_case(
    const VkCtx& ctx,
    VkPipeline base_pipe,
    VkPipeline head_pipe,
    const BenchCase& bc,
    int rounds) {
  uint32_t total_elems = bc.count * bc.group_size;
  std::vector<float> host_f = make_adversarial_input(
      total_elems, bc.group_size,
      0x99887766ull ^ bc.count ^ (bc.bits << 16) ^ (bc.group_size << 24), 0);
  std::vector<uint8_t> in_bytes = encode_floats(host_f, bc.dt);

  uint32_t words_per_group = (bc.group_size * bc.bits) / 32u;
  size_t packed_bytes = static_cast<size_t>(bc.count) * words_per_group * 4u;
  size_t scales_bytes = bc.fp_mode
      ? static_cast<size_t>((bc.count + 3u) / 4u) * 4u
      : static_cast<size_t>(bc.count) * elem_bytes(bc.dt);
  size_t aux_bytes = bc.fp_mode ? 16u : static_cast<size_t>(bc.count) * elem_bytes(bc.dt);

  VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkMemoryPropertyFlags dev_mem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

  auto b_in = ctx.create_buffer(in_bytes.size(), usage, dev_mem);
  auto b_pk = ctx.create_buffer(packed_bytes, usage, dev_mem);
  auto b_sc = ctx.create_buffer(scales_bytes, usage, dev_mem);
  auto b_ax = ctx.create_buffer(aux_bytes, usage, dev_mem);
  ctx.upload(b_in, in_bytes.data(), in_bytes.size());
  if (bc.fp_mode && bc.has_global_scale) {
    float gs = 12.5f;
    ctx.upload(b_ax, &gs, 4);
  }

  ComputeParams params{};
  params.count = bc.count;
  params.operation = bc.bits;
  params.reduce_size = bc.group_size;
  params.lhs_size = total_elems;
  params.rhs_size = bc.count;
  params.output_size = bc.count * words_per_group;
  params.aux_size = bc.fp_mode ? 0u : bc.count;
  params.flags = (bc.fp_mode && bc.has_global_scale) ? 2u : 0u;

  std::array<VkCtx::Buffer, 4> binds = {b_in, b_pk, b_sc, bc.fp_mode && !bc.has_global_scale ? b_sc : b_ax};
  VkDescriptorSet ds = ctx.make_desc_set(binds);

  // Bit-exact check on the exact benchmark tensors before timing
  std::vector<uint8_t> zeros_pk(packed_bytes, 0xA5u);
  std::vector<uint8_t> zeros_sc(scales_bytes, 0x5Au);
  std::vector<uint8_t> zeros_ax(aux_bytes, 0x3Cu);
  if (bc.fp_mode && bc.has_global_scale) {
    float gs = 12.5f;
    std::memcpy(zeros_ax.data(), &gs, 4);
  }

  ctx.upload(b_pk, zeros_pk.data(), packed_bytes);
  ctx.upload(b_sc, zeros_sc.data(), scales_bytes);
  if (!bc.fp_mode) ctx.upload(b_ax, zeros_ax.data(), aux_bytes);
  ctx.run_dispatches_us(base_pipe, ds, params, 1);
  std::vector<uint8_t> bp(packed_bytes), bs(scales_bytes), ba(aux_bytes);
  ctx.download(b_pk, bp.data(), packed_bytes);
  ctx.download(b_sc, bs.data(), scales_bytes);
  if (!bc.fp_mode) ctx.download(b_ax, ba.data(), aux_bytes);

  ctx.upload(b_pk, zeros_pk.data(), packed_bytes);
  ctx.upload(b_sc, zeros_sc.data(), scales_bytes);
  if (!bc.fp_mode) ctx.upload(b_ax, zeros_ax.data(), aux_bytes);
  ctx.run_dispatches_us(head_pipe, ds, params, 1);
  std::vector<uint8_t> hp(packed_bytes), hs(scales_bytes), ha(aux_bytes);
  ctx.download(b_pk, hp.data(), packed_bytes);
  ctx.download(b_sc, hs.data(), scales_bytes);
  if (!bc.fp_mode) ctx.download(b_ax, ha.data(), aux_bytes);

  if (bp != hp || bs != hs || (!bc.fp_mode && ba != ha)) {
    throw std::runtime_error("Bench pre-check parity mismatch on " + bc.label);
  }

  // Warmup
  for (int w = 0; w < 3; ++w) {
    ctx.run_dispatches_us(base_pipe, ds, params, bc.reps);
    ctx.run_dispatches_us(head_pipe, ds, params, bc.reps);
  }

  BenchResult res{};
  res.spec = bc;
  res.parity_ok = true;
  double log_ratio_sum = 0.0;
  int pair_count = 0;

  // Matched ABBA cycles: each cycle records A1, B1, B2, A2
  for (int r = 0; r < rounds; ++r) {
    double a1 = ctx.run_dispatches_us(base_pipe, ds, params, bc.reps);
    double b1 = ctx.run_dispatches_us(head_pipe, ds, params, bc.reps);
    double b2 = ctx.run_dispatches_us(head_pipe, ds, params, bc.reps);
    double a2 = ctx.run_dispatches_us(base_pipe, ds, params, bc.reps);
    res.base_samples_us.push_back(a1);
    res.base_samples_us.push_back(a2);
    res.head_samples_us.push_back(b1);
    res.head_samples_us.push_back(b2);
    if (b1 > 0.0 && b2 > 0.0) {
      log_ratio_sum += std::log((a1 + a2) / (b1 + b2));
      pair_count += 1;
    }
  }

  res.base_median_us = median_of(res.base_samples_us);
  res.head_median_us = median_of(res.head_samples_us);
  res.median_speedup = res.head_median_us > 0.0 ? (res.base_median_us / res.head_median_us) : 0.0;
  res.pair_geo_speedup = pair_count > 0 ? std::exp(log_ratio_sum / pair_count) : 0.0;

  vkFreeDescriptorSets(ctx.device, ctx.desc_pool, 1, &ds);
  ctx.destroy_buffer(b_in);
  ctx.destroy_buffer(b_pk);
  ctx.destroy_buffer(b_sc);
  ctx.destroy_buffer(b_ax);
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  std::string base_dir, head_dir, device_filter, mode = "both", json_path;
  int rounds = 7;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--base-dir" && i + 1 < argc) base_dir = argv[++i];
    else if (a == "--head-dir" && i + 1 < argc) head_dir = argv[++i];
    else if (a == "--device" && i + 1 < argc) device_filter = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else {
      std::cerr << "Unknown arg: " << a << "\n";
      return 2;
    }
  }
  if (base_dir.empty() || head_dir.empty()) {
    std::cerr << "Usage: quantize_abba --base-dir <dir> --head-dir <dir> [--device <sub >] [--mode parity|bench|both] [--rounds N] [--json file]\n";
    return 2;
  }

  VkCtx ctx;
  ctx.init(device_filter);
  std::cout << "Device: " << ctx.device_name << " (" << ctx.driver_info << ")\n";
  std::cout << "Vulkan API: " << VK_VERSION_MAJOR(ctx.api_version) << "."
            << VK_VERSION_MINOR(ctx.api_version) << "." << VK_VERSION_PATCH(ctx.api_version)
            << " | subgroupSize=" << ctx.subgroup_size
            << " | timestamps=" << (ctx.has_timestamps ? "yes" : "no")
            << " (period=" << ctx.timestamp_period << " ns)"
            << " | f16=" << ctx.has_f16 << " | bf16=" << ctx.has_bf16 << "\n";

  struct VariantSlot {
    bool fp_mode;
    Dtype dt;
    std::string name;
    std::string base_sha = {};
    std::string head_sha = {};
    VkPipeline base_pipe = VK_NULL_HANDLE;
    VkPipeline head_pipe = VK_NULL_HANDLE;
  };
  std::vector<VariantSlot> slots = {
      {false, Dtype::F32, "quantize_f32", "", "", VK_NULL_HANDLE, VK_NULL_HANDLE},
      {false, Dtype::F16, "quantize_f16", "", "", VK_NULL_HANDLE, VK_NULL_HANDLE},
      {false, Dtype::BF16, "quantize_bf16", "", "", VK_NULL_HANDLE, VK_NULL_HANDLE},
      {true, Dtype::F32, "quantize_fp_f32", "", "", VK_NULL_HANDLE, VK_NULL_HANDLE},
      {true, Dtype::F16, "quantize_fp_f16", "", "", VK_NULL_HANDLE, VK_NULL_HANDLE},
      {true, Dtype::BF16, "quantize_fp_bf16", "", "", VK_NULL_HANDLE, VK_NULL_HANDLE},
  };

  for (auto& s : slots) {
    if (s.dt == Dtype::F16 && !ctx.has_f16) continue;
    if (s.dt == Dtype::BF16 && !ctx.has_bf16) continue;
    auto b_spv = read_file_bytes(base_dir + "/" + s.name + ".spv");
    auto h_spv = read_file_bytes(head_dir + "/" + s.name + ".spv");
    s.base_sha = sha256_hex(b_spv);
    s.head_sha = sha256_hex(h_spv);
    if (s.base_sha == s.head_sha) {
      throw std::runtime_error("Base and head SPIR-V are identical for " + s.name);
    }
    s.base_pipe = ctx.create_pipeline(b_spv);
    s.head_pipe = ctx.create_pipeline(h_spv);
    std::cout << "SPIR-V " << s.name << ": base=" << s.base_sha.substr(0, 12)
              << " head=" << s.head_sha.substr(0, 12) << "\n";
  }

  auto find_slot = [&](bool fp_mode, Dtype dt) -> const VariantSlot* {
    for (const auto& s : slots) {
      if (s.fp_mode == fp_mode && s.dt == dt && s.base_pipe && s.head_pipe) return &s;
    }
    return nullptr;
  };

  int parity_passed = 0;
  if (mode == "parity" || mode == "both") {
    std::vector<ParityCase> cases;
    const std::array<Dtype, 3> dts = {Dtype::F32, Dtype::F16, Dtype::BF16};

    // Affine exhaustive matrix
    const std::array<uint32_t, 6> affine_bits = {2u, 3u, 4u, 5u, 6u, 8u};
    const std::array<uint32_t, 5> affine_gs = {16u, 32u, 64u, 128u, 256u};
    const std::array<uint32_t, 7> counts = {1u, 3u, 16u, 31u, 65u, 255u, 273u};
    for (Dtype dt : dts) {
      if (!find_slot(false, dt)) continue;
      for (uint32_t bits : affine_bits) {
        for (uint32_t gs : affine_gs) {
          if ((gs * bits) % 32u != 0u) continue;
          for (uint32_t c : counts) {
            cases.push_back({false, dt, bits, gs, c, 0, 0, 0, 0, false, 0, 1.0f, 0});
          }
          // Non-zero odd offsets + adversarial distributions
          cases.push_back({false, dt, bits, gs, 37u, 3u, 5u, 7u, 11u, false, 0, 1.0f, 1});
          cases.push_back({false, dt, bits, gs, 261u, 1u, 2u, 3u, 5u, false, 0, 1.0f, 2});
        }
      }
    }

    // FP_MODE exhaustive matrix: mxfp4 (4,32), nvfp4 (4,16 +/- gs), mxfp8 (8,32)
    struct FpSpec { uint32_t bits; uint32_t gs; bool has_gs; };
    const std::array<FpSpec, 4> fp_specs = {{{4u, 32u, false}, {4u, 16u, false}, {4u, 16u, true}, {8u, 32u, false}}};
    const std::array<uint32_t, 8> fp_counts = {1u, 2u, 3u, 4u, 5u, 31u, 67u, 263u};
    for (Dtype dt : dts) {
      if (!find_slot(true, dt)) continue;
      for (const auto& fs : fp_specs) {
        for (uint32_t c : fp_counts) {
          cases.push_back({true, dt, fs.bits, fs.gs, c, 0, 0, 0, 0, fs.has_gs, 0, 12.5f, 0});
        }
        // Aligned rhs_offset=4 and unaligned rhs_offset=1,3 + adversarial edge values
        cases.push_back({true, dt, fs.bits, fs.gs, 71u, 3u, 4u, 5u, 0u, fs.has_gs, 2u, 42.0f, 1});
        cases.push_back({true, dt, fs.bits, fs.gs, 71u, 1u, 1u, 3u, 0u, fs.has_gs, 1u, 0.25f, 1});
        cases.push_back({true, dt, fs.bits, fs.gs, 259u, 7u, 3u, 2u, 0u, fs.has_gs, 3u, 100.0f, 2});
      }
    }

    for (const auto& pc : cases) {
      const auto* s = find_slot(pc.fp_mode, pc.dt);
      run_parity_case(ctx, s->base_pipe, s->head_pipe, pc);
      ++parity_passed;
    }
    std::cout << "PARITY PASS: " << parity_passed << "/" << cases.size() << " bit-exact cases\n";
  }

  std::vector<BenchResult> results;
  if (mode == "bench" || mode == "both") {
    if (!ctx.has_timestamps) {
      std::cout << "WARNING: Vulkan timestamps unavailable on this device; skipping ABBA timing.\n";
    } else {
      std::vector<BenchCase> bcs = {
          // Decode & prefill KV cache quantization
          {"kv_decode_q4_g64_bf16_16g",    false, Dtype::BF16, 4,  64,     16, false, 64},
          {"kv_batch_q4_g64_bf16_512g",    false, Dtype::BF16, 4,  64,    512, false, 32},
          {"kv_prefill_q4_g64_bf16_32kg",  false, Dtype::BF16, 4,  64,  32768, false, 16},
          {"kv_prefill_q8_g64_bf16_32kg",  false, Dtype::BF16, 8,  64,  32768, false, 16},
          {"kv_prefill_q4_g32_bf16_64kg",  false, Dtype::BF16, 4,  32,  65536, false, 16},
          // Weight quantization (4096x4096 = 16M elems)
          {"weight_4k4k_q4_g64_bf16",      false, Dtype::BF16, 4,  64, 262144, false,  8},
          {"weight_4k4k_q4_g64_f16",       false, Dtype::F16,  4,  64, 262144, false,  8},
          {"weight_4k4k_q4_g64_f32",       false, Dtype::F32,  4,  64, 262144, false,  8},
          {"weight_4k4k_q4_g128_bf16",     false, Dtype::BF16, 4, 128, 131072, false,  8},
          {"weight_4k4k_q8_g64_bf16",      false, Dtype::BF16, 8,  64, 262144, false,  8},
          {"weight_4k4k_q2_g64_bf16",      false, Dtype::BF16, 2,  64, 262144, false,  8},
          {"weight_4k4k_q3_g64_bf16",      false, Dtype::BF16, 3,  64, 262144, false,  8},
          {"weight_4k4k_q5_g64_bf16",      false, Dtype::BF16, 5,  64, 262144, false,  8},
          {"weight_4k4k_q6_g64_bf16",      false, Dtype::BF16, 6,  64, 262144, false,  8},
          // FP_MODE: MXFP4 / NVFP4 / MXFP8
          {"fp_mxfp4_g32_bf16_128g",       true,  Dtype::BF16, 4,  32,    128, false, 64},
          {"fp_mxfp4_g32_bf16_128kg",      true,  Dtype::BF16, 4,  32, 131072, false, 16},
          {"fp_nvfp4_g16_bf16_256kg",      true,  Dtype::BF16, 4,  16, 262144,  true, 16},
          {"fp_mxfp8_g32_bf16_128kg",      true,  Dtype::BF16, 8,  32, 131072, false, 16},
          {"fp_mxfp4_g32_f16_128kg",       true,  Dtype::F16,  4,  32, 131072, false, 16},
      };

      // Clock-stabilization warmup (untimed) so GPUs exit idle P-states before
      // measuring small decode shapes.
      if (const auto* ws = find_slot(false, Dtype::BF16)) {
        BenchCase warm{"warmup", false, Dtype::BF16, 4, 64, 262144, false, 16};
        (void)run_bench_case(ctx, ws->base_pipe, ws->head_pipe, warm, 1);
      }

      std::cout << "\nMatched ABBA (" << rounds << " cycles = " << (2 * rounds) << " samples/arm, DEVICE_LOCAL, GPU timestamps):\n";
      std::cout << std::left << std::setw(32) << "Case"
                << std::right << std::setw(12) << "Base(us)"
                << std::setw(12) << "Head(us)"
                << std::setw(11) << "MedRatio"
                << std::setw(11) << "PairGeo"
                << "  Parity\n";
      for (const auto& bc : bcs) {
        const auto* s = find_slot(bc.fp_mode, bc.dt);
        if (!s) continue;
        auto r = run_bench_case(ctx, s->base_pipe, s->head_pipe, bc, rounds);
        std::cout << std::left << std::setw(32) << bc.label
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(12) << r.base_median_us
                  << std::setw(12) << r.head_median_us
                  << std::setprecision(3)
                  << std::setw(10) << r.median_speedup << "x"
                  << std::setw(10) << r.pair_geo_speedup << "x"
                  << "  " << (r.parity_ok ? "PASS" : "FAIL") << "\n";
        results.push_back(std::move(r));
      }
    }
  }

  if (!json_path.empty()) {
    std::ofstream ofs(json_path);
    ofs << "{\n";
    ofs << "  \"device\": \"" << ctx.device_name << "\",\n";
    ofs << "  \"driver\": \"" << ctx.driver_info << "\",\n";
    ofs << "  \"subgroup_size\": " << ctx.subgroup_size << ",\n";
    ofs << "  \"timestamp_period_ns\": " << ctx.timestamp_period << ",\n";
    ofs << "  \"parity_cases_passed\": " << parity_passed << ",\n";
    ofs << "  \"rounds\": " << rounds << ",\n";
    ofs << "  \"spirv\": {\n";
    bool first_s = true;
    for (const auto& s : slots) {
      if (!s.base_pipe) continue;
      if (!first_s) ofs << ",\n";
      first_s = false;
      ofs << "    \"" << s.name << "\": {\"base_sha256\": \"" << s.base_sha
          << "\", \"head_sha256\": \"" << s.head_sha << "\"}";
    }
    ofs << "\n  },\n";
    ofs << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      ofs << "    {\"case\": \"" << r.spec.label << "\", \"fp_mode\": " << (r.spec.fp_mode ? "true" : "false")
          << ", \"bits\": " << r.spec.bits << ", \"group_size\": " << r.spec.group_size
          << ", \"count\": " << r.spec.count << ", \"reps\": " << r.spec.reps
          << ", \"base_median_us\": " << std::fixed << std::setprecision(4) << r.base_median_us
          << ", \"head_median_us\": " << r.head_median_us
          << ", \"median_speedup\": " << r.median_speedup
          << ", \"pair_geo_speedup\": " << r.pair_geo_speedup
          << ", \"parity_ok\": " << (r.parity_ok ? "true" : "false")
          << ", \"base_samples_us\": [";
      for (size_t j = 0; j < r.base_samples_us.size(); ++j) ofs << (j ? "," : "") << r.base_samples_us[j];
      ofs << "], \"head_samples_us\": [";
      for (size_t j = 0; j < r.head_samples_us.size(); ++j) ofs << (j ? "," : "") << r.head_samples_us[j];
      ofs << "]}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
  }

  for (auto& s : slots) {
    if (s.base_pipe) vkDestroyPipeline(ctx.device, s.base_pipe, nullptr);
    if (s.head_pipe) vkDestroyPipeline(ctx.device, s.head_pipe, nullptr);
  }
  return 0;
}
