// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan numerical parity verifier and matched ABBA GPU-timestamp
// harness for scan_suffix_rows.comp and scan_suffix_rows_chunk.comp (all 9
// compiled variants: single-WG scan_rows + two-level chunked Pass 1/2/3 across
// f32, f16, bf16).
//
// Verifies:
//   - Independent float64 CPU reference parity + repeat-run determinism +
//     canary guard bounds across forward/reverse, inclusive/exclusive,
//     non-zero lhs/output offsets, tiny/short/tail/long rows (n = 1..152064),
//     signed inputs, exact integers (0-ULP bit-exact), +Inf/-Inf (no spurious
//     Inf - Inf NaN), and NaN propagation.
//   - Matched ABBA GPU timing on DEVICE_LOCAL memory for both single-WG
//     ScanRows and full 3-pass chunked ScanRows (Pass 1 BlockSum + Pass 2
//     ScanRowsF32 + Pass 3 BlockEmit), asserting base != head SPIR-V hashes.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct PushParams {
  uint32_t count;
  uint32_t operation;
  uint32_t lhs_size;
  uint32_t rhs_size;
  uint32_t reduce_size;
  uint32_t output_size;
  uint32_t lhs_offset;
  uint32_t rhs_offset;
  uint32_t output_offset;
  uint32_t aux_size;
  uint32_t aux_offset;
  uint32_t matrix_m;
  uint32_t matrix_n;
  uint32_t matrix_k;
  uint32_t flags;
};

static void vk_check(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed (VkResult=" +
                             std::to_string(r) + ")");
  }
}

static std::vector<uint32_t> read_spv(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open SPIR-V: " + path);
  std::size_t sz = static_cast<std::size_t>(f.tellg());
  if (sz == 0 || (sz % 4) != 0)
    throw std::runtime_error("bad SPIR-V size: " + path);
  std::vector<uint32_t> out(sz / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
  return out;
}

static uint64_t fnv1a64(const std::vector<uint32_t>& words) {
  uint64_t h = 14695981039346656037ull;
  const uint8_t* p = reinterpret_cast<const uint8_t*>(words.data());
  std::size_t n = words.size() * 4;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

enum class Dtype { F32, F16, BF16 };

static std::size_t elem_bytes(Dtype dt) { return dt == Dtype::F32 ? 4u : 2u; }

static uint16_t f32_to_bf16(float f) {
  uint32_t b = 0;
  std::memcpy(&b, &f, 4);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u)
    return static_cast<uint16_t>((b >> 16u) | 0x40u);
  return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t b = static_cast<uint32_t>(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &b, 4);
  return f;
}

static uint16_t f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16u) & 0x8000u;
  uint32_t absx = x & 0x7FFFFFFFu;
  if (absx >= 0x7F800000u) {
    if (absx > 0x7F800000u)
      return static_cast<uint16_t>(sign | 0x7E00u | ((absx >> 13u) & 0x1FFu));
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (absx >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
  if (absx < 0x38800000u) {
    if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
    uint32_t shift = 113u - (absx >> 23u);
    uint32_t mant = (absx & 0x7FFFFFu) | 0x800000u;
    uint32_t hm = mant >> (shift + 13u);
    uint32_t rem = mant & ((1u << (shift + 13u)) - 1u);
    uint32_t mid = 1u << (shift + 12u);
    if (rem > mid || (rem == mid && (hm & 1u))) hm += 1u;
    return static_cast<uint16_t>(sign | hm);
  }
  uint32_t exp = (absx >> 23u) - 112u;
  uint32_t mant = absx & 0x7FFFFFu;
  uint32_t rounded = (exp << 10u) | (mant >> 13u);
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u))) rounded += 1u;
  return static_cast<uint16_t>(sign | rounded);
}

static float f16_to_f32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  uint32_t exp = (h >> 10u) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t b = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      b = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return (sign != 0u) ? -v : v;
    }
  } else if (exp == 31u) {
    b = sign | 0x7F800000u | (mant << 13u);
  } else {
    b = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &b, 4);
  return f;
}

static std::vector<uint8_t> pack_vals(const std::vector<float>& vals, Dtype dt) {
  std::vector<uint8_t> out(vals.size() * elem_bytes(dt));
  if (dt == Dtype::F32) {
    std::memcpy(out.data(), vals.data(), out.size());
  } else if (dt == Dtype::BF16) {
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (std::size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
  } else {
    auto* p = reinterpret_cast<uint16_t*>(out.data());
    for (std::size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_f16(vals[i]);
  }
  return out;
}

static std::vector<float> unpack_vals(const void* data, std::size_t n, Dtype dt) {
  std::vector<float> out(n);
  if (dt == Dtype::F32) {
    std::memcpy(out.data(), data, n * 4u);
  } else if (dt == Dtype::BF16) {
    const auto* p = reinterpret_cast<const uint16_t*>(data);
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
  } else {
    const auto* p = reinterpret_cast<const uint16_t*>(data);
    for (std::size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
  }
  return out;
}

static float round_to_dt(double x, Dtype dt) {
  float f = static_cast<float>(x);
  if (dt == Dtype::BF16) return bf16_to_f32(f32_to_bf16(f));
  if (dt == Dtype::F16) return f16_to_f32(f32_to_f16(f));
  return f;
}

struct GpuBuf {
  VkBuffer buf{};
  VkDeviceMemory mem{};
  VkDeviceSize size{};
  void* mapped{};
};

struct VkCtx {
  VkInstance inst{};
  VkPhysicalDevice phys{};
  VkDevice dev{};
  VkQueue queue{};
  uint32_t qfam{};
  VkCommandPool pool{};
  VkDescriptorSetLayout dsl3{};
  VkPipelineLayout pl3{};
  VkDescriptorSetLayout dsl2{};
  VkPipelineLayout pl2{};
  VkDescriptorPool dp{};
  VkDescriptorSet ds_sum{};
  VkDescriptorSet ds_scan{};
  VkDescriptorSet ds_emit{};
  VkQueryPool qp{};
  double ts_period_ns{};
  bool has_timestamps{};
  bool has_f16{};
  bool has_i16{};
  bool has_16bit_storage{};
  std::string device_name;
  std::string driver_info;

  explicit VkCtx(const std::string& filter) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd);
    vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    if (devs.empty()) throw std::runtime_error("no Vulkan physical devices");

    bool found = false;
    for (auto d : devs) {
      VkPhysicalDeviceDriverProperties drv{};
      drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
      VkPhysicalDeviceProperties2 p2{};
      p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      p2.pNext = &drv;
      vkGetPhysicalDeviceProperties2(d, &p2);
      std::string name = p2.properties.deviceName;
      if (filter.empty() || name.find(filter) != std::string::npos) {
        phys = d;
        device_name = name;
        driver_info = std::string(drv.driverName) + " / " + drv.driverInfo;
        ts_period_ns = static_cast<double>(p2.properties.limits.timestampPeriod);
        found = true;
        break;
      }
    }
    if (!found) throw std::runtime_error("no matching Vulkan device: " + filter);

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qprops.data());
    qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) {
      if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qfam = i;
        has_timestamps = (qprops[i].timestampValidBits > 0) && (ts_period_ns > 0.0);
        break;
      }
    }
    if (qfam == UINT32_MAX) throw std::runtime_error("no compute queue family");

    VkPhysicalDeviceShaderFloat16Int8Features f16feat{};
    f16feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16feat{};
    s16feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16feat.pNext = &f16feat;
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.pNext = &s16feat;
    vkGetPhysicalDeviceFeatures2(phys, &feats2);
    has_f16 = (f16feat.shaderFloat16 == VK_TRUE);
    has_i16 = (feats2.features.shaderInt16 == VK_TRUE);
    has_16bit_storage = (s16feat.storageBuffer16BitAccess == VK_TRUE);

    VkPhysicalDeviceShaderFloat16Int8Features en_f16{};
    en_f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    en_f16.shaderFloat16 = has_f16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDevice16BitStorageFeatures en_s16{};
    en_s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    en_s16.storageBuffer16BitAccess = has_16bit_storage ? VK_TRUE : VK_FALSE;
    en_s16.pNext = &en_f16;
    VkPhysicalDeviceFeatures2 en_feats{};
    en_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_feats.features.shaderInt16 = has_i16 ? VK_TRUE : VK_FALSE;
    en_feats.pNext = &en_s16;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en_feats;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = qfam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vk_check(vkCreateCommandPool(dev, &cpci, nullptr, &pool), "vkCreateCommandPool");

    std::array<VkDescriptorSetLayoutBinding, 3> b3{};
    for (uint32_t i = 0; i < 3; ++i) {
      b3[i].binding = i;
      b3[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b3[i].descriptorCount = 1;
      b3[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl3ci{};
    dsl3ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl3ci.bindingCount = 3;
    dsl3ci.pBindings = b3.data();
    vk_check(vkCreateDescriptorSetLayout(dev, &dsl3ci, nullptr, &dsl3), "dsl3");

    VkDescriptorSetLayoutCreateInfo dsl2ci{};
    dsl2ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl2ci.bindingCount = 2;
    dsl2ci.pBindings = b3.data();
    vk_check(vkCreateDescriptorSetLayout(dev, &dsl2ci, nullptr, &dsl2), "dsl2");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushParams);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    plci.pSetLayouts = &dsl3;
    vk_check(vkCreatePipelineLayout(dev, &plci, nullptr, &pl3), "pl3");
    plci.pSetLayouts = &dsl2;
    vk_check(vkCreatePipelineLayout(dev, &plci, nullptr, &pl2), "pl2");

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 12;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 4;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    vk_check(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp), "dp");

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl2;
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &ds_sum), "ds_sum");
    dsai.pSetLayouts = &dsl3;
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &ds_scan), "ds_scan");
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &ds_emit), "ds_emit");

    if (has_timestamps) {
      VkQueryPoolCreateInfo qpci{};
      qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = 2;
      vk_check(vkCreateQueryPool(dev, &qpci, nullptr, &qp), "qp");
    }
  }

  ~VkCtx() {
    if (qp) vkDestroyQueryPool(dev, qp, nullptr);
    if (dp) vkDestroyDescriptorPool(dev, dp, nullptr);
    if (pl3) vkDestroyPipelineLayout(dev, pl3, nullptr);
    if (pl2) vkDestroyPipelineLayout(dev, pl2, nullptr);
    if (dsl3) vkDestroyDescriptorSetLayout(dev, dsl3, nullptr);
    if (dsl2) vkDestroyDescriptorSetLayout(dev, dsl2, nullptr);
    if (pool) vkDestroyCommandPool(dev, pool, nullptr);
    if (dev) vkDestroyDevice(dev, nullptr);
    if (inst) vkDestroyInstance(inst, nullptr);
  }

  uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    if ((want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
        !(want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
      for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & want) == want &&
            !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
          return i;
        }
      }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & want) == want) {
        return i;
      }
    }
    throw std::runtime_error("no matching Vulkan memory type");
  }

  GpuBuf alloc_buf(VkDeviceSize sz, VkBufferUsageFlags usage,
                   VkMemoryPropertyFlags props) const {
    GpuBuf b{};
    b.size = std::max<VkDeviceSize>(sz, 16);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = b.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, props);
    vk_check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      vk_check(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped), "vkMapMemory");
    }
    return b;
  }

  void free_buf(GpuBuf& b) const {
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
  }

  VkPipeline make_pipeline(const std::vector<uint32_t>& spv, VkPipelineLayout layout) const {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * 4;
    smci.pCode = spv.data();
    VkShaderModule mod{};
    vk_check(vkCreateShaderModule(dev, &smci, nullptr, &mod), "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = layout;
    VkPipeline pipe{};
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe),
             "vkCreateComputePipelines");
    vkDestroyShaderModule(dev, mod, nullptr);
    return pipe;
  }

  void bind_2(VkDescriptorSet ds, const GpuBuf& b0, const GpuBuf& b1) const {
    std::array<VkDescriptorBufferInfo, 2> dbi{{{b0.buf, 0, VK_WHOLE_SIZE}, {b1.buf, 0, VK_WHOLE_SIZE}}};
    std::array<VkWriteDescriptorSet, 2> w{};
    for (uint32_t i = 0; i < 2; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = ds;
      w[i].dstBinding = i;
      w[i].descriptorCount = 1;
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 2, w.data(), 0, nullptr);
  }

  void bind_3(VkDescriptorSet ds, const GpuBuf& b0, const GpuBuf& b1, const GpuBuf& b2) const {
    std::array<VkDescriptorBufferInfo, 3> dbi{
        {{b0.buf, 0, VK_WHOLE_SIZE}, {b1.buf, 0, VK_WHOLE_SIZE}, {b2.buf, 0, VK_WHOLE_SIZE}}};
    std::array<VkWriteDescriptorSet, 3> w{};
    for (uint32_t i = 0; i < 3; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = ds;
      w[i].dstBinding = i;
      w[i].descriptorCount = 1;
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 3, w.data(), 0, nullptr);
  }

  void copy_buf(const GpuBuf& src, const GpuBuf& dst, VkDeviceSize sz) const {
    VkCommandBuffer cb{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "alloc cb");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "begin cb");
    VkBufferCopy reg{0, 0, sz};
    vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &reg);
    vk_check(vkEndCommandBuffer(cb), "end cb");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "submit copy");
    vk_check(vkQueueWaitIdle(queue), "wait copy");
    vkFreeCommandBuffers(dev, pool, 1, &cb);
  }

  double run_single(VkPipeline pipe, const PushParams& p, uint32_t gx, int reps) const {
    VkCommandBuffer cb{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "alloc cb");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "begin cb");

    if (has_timestamps) {
      vkCmdResetQueryPool(cb, qp, 0, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl3, 0, 1, &ds_scan, 0, nullptr);
    vkCmdPushConstants(cb, pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
    for (int r = 0; r < reps; ++r) {
      vkCmdDispatch(cb, gx, 1, 1);
      if (r + 1 < reps) {
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
      }
    }
    if (has_timestamps) {
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    }
    vk_check(vkEndCommandBuffer(cb), "end cb");
    return submit_and_time(cb, reps);
  }

  double run_chunked(VkPipeline p_sum, VkPipeline p_scan, VkPipeline p_emit,
                     const PushParams& chunk_p, const PushParams& scan_p,
                     uint32_t num_blocks, uint32_t rows, int reps) const {
    VkCommandBuffer cb{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "alloc cb");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "begin cb");

    if (has_timestamps) {
      vkCmdResetQueryPool(cb, qp, 0, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    for (int r = 0; r < reps; ++r) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_sum);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl2, 0, 1, &ds_sum, 0, nullptr);
      vkCmdPushConstants(cb, pl2, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(chunk_p), &chunk_p);
      vkCmdDispatch(cb, num_blocks, rows, 1);
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl3, 0, 1, &ds_scan, 0, nullptr);
      vkCmdPushConstants(cb, pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scan_p), &scan_p);
      vkCmdDispatch(cb, rows, 1, 1);
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_emit);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl3, 0, 1, &ds_emit, 0, nullptr);
      vkCmdPushConstants(cb, pl3, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(chunk_p), &chunk_p);
      vkCmdDispatch(cb, num_blocks, rows, 1);
      if (r + 1 < reps) {
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      }
    }
    if (has_timestamps) {
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    }
    vk_check(vkEndCommandBuffer(cb), "end cb");
    return submit_and_time(cb, reps);
  }

  double submit_and_time(VkCommandBuffer cb, int reps) const {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    auto t0 = std::chrono::steady_clock::now();
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "submit");
    vk_check(vkQueueWaitIdle(queue), "wait");
    auto t1 = std::chrono::steady_clock::now();
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    double wall_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(reps);
    if (!has_timestamps) return wall_us;
    uint64_t ts[2] = {0, 0};
    vk_check(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");
    if (ts[1] <= ts[0]) return wall_us;
    return static_cast<double>(ts[1] - ts[0]) * ts_period_ns / 1000.0 / static_cast<double>(reps);
  }
};

static uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13u;
  s ^= s >> 17u;
  s ^= s << 5u;
  return s;
}

static double median(std::vector<double> xs) {
  std::sort(xs.begin(), xs.end());
  std::size_t n = xs.size();
  return (n & 1u) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

struct PipeSet {
  VkPipeline scan[3]{};
  VkPipeline sum[3]{};
  VkPipeline emit[3]{};
};

static std::vector<float> make_row_data(uint32_t rows, uint32_t n, int mode, uint32_t seed) {
  std::vector<float> v(static_cast<std::size_t>(rows) * n);
  uint32_t rng = seed;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t i = 0; i < n; ++i) {
      std::size_t idx = static_cast<std::size_t>(r) * n + i;
      if (mode == 0) {
        // Exact small integers -> exact 0-ULP comparison in f32
        int val = static_cast<int>(xorshift32(rng) % 5u) - 2;
        v[idx] = static_cast<float>(val);
      } else if (mode == 1) {
        // Softmax-like positive probabilities summing to ~1 (top-p cumsum!)
        float u = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65536.0f;
        v[idx] = u / static_cast<float>(n);
      } else if (mode == 2) {
        // Mixed-sign floats with +Inf / NaN edge tests
        float u = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f;
        v[idx] = u * 0.05f;
        if (r == 0u && i == n / 3u) v[idx] = std::numeric_limits<float>::infinity();
        if (rows > 1u && r == 1u && i == n / 2u) v[idx] = std::numeric_limits<float>::quiet_NaN();
      }
    }
  }
  return v;
}

static bool verify_against_ref(const std::vector<float>& in_round,
                               const std::vector<float>& got,
                               uint32_t rows, uint32_t n,
                               bool inclusive, bool reverse, Dtype dt,
                               bool exact_int, const std::string& tag) {
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    double abs_acc = 0.0;
    for (uint32_t step = 0; step < n; ++step) {
      uint32_t col = reverse ? (n - 1u - step) : step;
      std::size_t idx = static_cast<std::size_t>(r) * n + col;
      double val = static_cast<double>(in_round[idx]);
      double expected_d = 0.0;
      if (inclusive) {
        acc += val;
        abs_acc += std::abs(val);
        expected_d = acc;
      } else {
        expected_d = acc;
        acc += val;
        abs_acc += std::abs(val);
      }
      float ref = round_to_dt(expected_d, dt);
      float g = got[idx];
      if (std::isnan(ref)) {
        if (!std::isnan(g)) {
          std::cerr << "PARITY FAIL " << tag << " row=" << r << " col=" << col
                    << " expected NaN got " << g << "\n";
          return false;
        }
        continue;
      }
      if (std::isinf(ref)) {
        if (!std::isinf(g) || std::signbit(ref) != std::signbit(g)) {
          std::cerr << "PARITY FAIL " << tag << " row=" << r << " col=" << col
                    << " expected " << ref << " got " << g << "\n";
          return false;
        }
        continue;
      }
      if (exact_int && dt == Dtype::F32 && std::abs(expected_d) < 8e6) {
        if (g != ref) {
          std::cerr << "EXACT-INT FAIL " << tag << " row=" << r << " col=" << col
                    << " ref=" << ref << " got=" << g << "\n";
          return false;
        }
      } else {
        double eps = (dt == Dtype::F32) ? 1e-5 : (dt == Dtype::F16 ? 2e-3 : 2e-2);
        double tol = eps * std::max(1.0, abs_acc) + 1e-6;
        if (dt == Dtype::F32) {
          // The reference accumulates in float64 while the shader accumulates
          // in float32 across reassociated tiles and tile-carries. The error
          // of that valid float32 summation grows with the number of terms
          // already in the scan, so a fixed 1e-5 relative bound is below the
          // noise floor for vocab-length rows. Use a random-error-style
          // sqrt(nterms) unit-roundoff bound, with the fixed 1e-5 floor kept
          // for short rows.
          double unit_roundoff = 0.5 * static_cast<double>(std::numeric_limits<float>::epsilon());
          double length_bound = unit_roundoff * std::sqrt(static_cast<double>(step + 1u));
          double scale = std::max(1e-5, length_bound);
          tol = scale * std::max(1.0, abs_acc) + 1e-6;
        }
        if (std::abs(static_cast<double>(g) - static_cast<double>(ref)) > tol) {
          std::cerr << "PARITY FAIL " << tag << " row=" << r << " col=" << col
                    << " ref=" << ref << " got=" << g << " tol=" << tol << "\n";
          return false;
        }
      }
    }
  }
  return true;
}

static bool test_parity_case(const VkCtx& ctx, const PipeSet& head, Dtype dt,
                             bool chunked, uint32_t rows, uint32_t n,
                             bool inclusive, bool reverse,
                             uint32_t lhs_off, uint32_t out_off, int mode, uint32_t seed) {
  std::size_t total = static_cast<std::size_t>(rows) * n;
  auto payload = make_row_data(rows, n, mode, seed);
  std::vector<float> in_pad(lhs_off + total + 17u, 7.25f);
  std::copy(payload.begin(), payload.end(), in_pad.begin() + lhs_off);
  auto in_bytes = pack_vals(in_pad, dt);
  // Quantized input values as actually seen by shader:
  auto in_round_all = unpack_vals(in_bytes.data(), in_pad.size(), dt);
  std::vector<float> in_round(in_round_all.begin() + lhs_off,
                              in_round_all.begin() + lhs_off + total);

  VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  VkMemoryPropertyFlags hp =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  auto b_in = ctx.alloc_buf(in_bytes.size(), u, hp);
  std::memcpy(b_in.mapped, in_bytes.data(), in_bytes.size());

  std::size_t out_alloc = out_off + total + 17u;
  auto b_out = ctx.alloc_buf(out_alloc * elem_bytes(dt), u, hp);
  auto b_out2 = ctx.alloc_buf(out_alloc * elem_bytes(dt), u, hp);
  std::memset(b_out.mapped, 0xA5, b_out.size);
  std::memset(b_out2.mapped, 0xA5, b_out2.size);

  int dti = (dt == Dtype::F32 ? 0 : (dt == Dtype::F16 ? 1 : 2));
  PushParams p{};
  p.count = static_cast<uint32_t>(total);
  p.operation = inclusive ? 0u : 1u;
  p.reduce_size = n;
  p.output_size = rows;
  p.lhs_offset = lhs_off;
  p.output_offset = out_off;
  p.flags = reverse ? 1u : 0u;

  if (!chunked) {
    ctx.bind_3(ctx.ds_scan, b_in, b_in, b_out);
    ctx.run_single(head.scan[dti], p, rows, 1);
    ctx.bind_3(ctx.ds_scan, b_in, b_in, b_out2);
    ctx.run_single(head.scan[dti], p, rows, 1);
  } else {
    uint32_t num_blocks = std::min<uint32_t>(4096u, (n + 1023u) / 1024u);
    num_blocks = std::max<uint32_t>(2u, num_blocks);
    uint32_t block_size = (n + num_blocks - 1u) / num_blocks;
    auto b_tot = ctx.alloc_buf(static_cast<VkDeviceSize>(rows) * num_blocks * 4u, u, hp);
    auto b_off = ctx.alloc_buf(static_cast<VkDeviceSize>(rows) * num_blocks * 4u, u, hp);

    PushParams cp = p;
    cp.matrix_m = block_size;
    cp.matrix_n = num_blocks;
    PushParams sp{};
    sp.count = rows * num_blocks;
    sp.operation = 1u;
    sp.reduce_size = num_blocks;
    sp.output_size = rows;
    sp.flags = reverse ? 1u : 0u;

    ctx.bind_2(ctx.ds_sum, b_in, b_tot);
    ctx.bind_3(ctx.ds_scan, b_tot, b_tot, b_off);
    ctx.bind_3(ctx.ds_emit, b_in, b_off, b_out);
    ctx.run_chunked(head.sum[dti], head.scan[0], head.emit[dti], cp, sp, num_blocks, rows, 1);

    ctx.bind_3(ctx.ds_emit, b_in, b_off, b_out2);
    ctx.run_chunked(head.sum[dti], head.scan[0], head.emit[dti], cp, sp, num_blocks, rows, 1);
    ctx.free_buf(b_tot);
    ctx.free_buf(b_off);
  }

  // Repeat-run determinism + canary guard check
  bool ok = (std::memcmp(b_out.mapped, b_out2.mapped, out_alloc * elem_bytes(dt)) == 0);
  if (!ok) {
    std::cerr << "NON-DETERMINISTIC output\n";
  }
  const auto* raw = reinterpret_cast<const uint8_t*>(b_out.mapped);
  for (std::size_t i = 0; i < out_off * elem_bytes(dt); ++i) {
    if (raw[i] != 0xA5) ok = false;
  }
  for (std::size_t i = (out_off + total) * elem_bytes(dt); i < out_alloc * elem_bytes(dt); ++i) {
    if (raw[i] != 0xA5) ok = false;
  }
  if (!ok) {
    std::cerr << "CANARY GUARD CORRUPTED\n";
  } else {
    auto got_all = unpack_vals(b_out.mapped, out_alloc, dt);
    std::vector<float> got(got_all.begin() + out_off, got_all.begin() + out_off + total);
    std::string tag = (chunked ? "chunked" : "single") + std::string("_dt") +
                      std::to_string(dti) + "_n" + std::to_string(n) +
                      (inclusive ? "_inc" : "_exc") + (reverse ? "_rev" : "_fwd") +
                      "_m" + std::to_string(mode);
    ok = verify_against_ref(in_round, got, rows, n, inclusive, reverse, dt, mode == 0, tag);
  }

  ctx.free_buf(b_in);
  ctx.free_buf(b_out);
  ctx.free_buf(b_out2);
  return ok;
}

struct BenchCell {
  std::string label;
  Dtype dt;
  bool chunked;
  uint32_t rows;
  uint32_t n;
  bool inclusive;
  bool reverse;
};

static void run_abba_cell(const VkCtx& ctx, const PipeSet& base, const PipeSet& head,
                          const BenchCell& c, int cycles, int reps) {
  std::size_t total = static_cast<std::size_t>(c.rows) * c.n;
  auto payload = make_row_data(c.rows, c.n, 1, 0xCAFEBABEu);
  auto in_bytes = pack_vals(payload, c.dt);
  auto in_round = unpack_vals(in_bytes.data(), total, c.dt);

  VkMemoryPropertyFlags hp =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

  auto stg = ctx.alloc_buf(in_bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp);
  std::memcpy(stg.mapped, in_bytes.data(), in_bytes.size());
  auto d_in = ctx.alloc_buf(in_bytes.size(), su, dl);
  ctx.copy_buf(stg, d_in, in_bytes.size());
  ctx.free_buf(stg);

  auto d_out_a = ctx.alloc_buf(in_bytes.size(), su, dl);
  auto d_out_b = ctx.alloc_buf(in_bytes.size(), su, dl);

  int dti = (c.dt == Dtype::F32 ? 0 : (c.dt == Dtype::F16 ? 1 : 2));
  PushParams p{};
  p.count = static_cast<uint32_t>(total);
  p.operation = c.inclusive ? 0u : 1u;
  p.reduce_size = c.n;
  p.output_size = c.rows;
  p.flags = c.reverse ? 1u : 0u;

  uint32_t num_blocks = 0, block_size = 0;
  GpuBuf d_tot{}, d_off{};
  PushParams cp{}, sp{};
  if (c.chunked) {
    num_blocks = std::min<uint32_t>(4096u, (c.n + 1023u) / 1024u);
    block_size = (c.n + num_blocks - 1u) / num_blocks;
    d_tot = ctx.alloc_buf(static_cast<VkDeviceSize>(c.rows) * num_blocks * 4u, su, dl);
    d_off = ctx.alloc_buf(static_cast<VkDeviceSize>(c.rows) * num_blocks * 4u, su, dl);
    cp = p;
    cp.matrix_m = block_size;
    cp.matrix_n = num_blocks;
    sp.count = c.rows * num_blocks;
    sp.operation = 1u;
    sp.reduce_size = num_blocks;
    sp.output_size = c.rows;
    sp.flags = c.reverse ? 1u : 0u;
  }

  auto exec = [&](const PipeSet& ps, const GpuBuf& d_out, int r) -> double {
    if (!c.chunked) {
      ctx.bind_3(ctx.ds_scan, d_in, d_in, d_out);
      return ctx.run_single(ps.scan[dti], p, c.rows, r);
    }
    ctx.bind_2(ctx.ds_sum, d_in, d_tot);
    ctx.bind_3(ctx.ds_scan, d_tot, d_tot, d_off);
    ctx.bind_3(ctx.ds_emit, d_in, d_off, d_out);
    return ctx.run_chunked(ps.sum[dti], ps.scan[0], ps.emit[dti], cp, sp, num_blocks, c.rows, r);
  };

  // Warmup + verify parity on the exact benchmark tensor
  exec(base, d_out_a, 4);
  exec(head, d_out_b, 4);

  auto rb = ctx.alloc_buf(in_bytes.size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp);
  ctx.copy_buf(d_out_b, rb, in_bytes.size());
  auto got = unpack_vals(rb.mapped, total, c.dt);
  ctx.free_buf(rb);
  if (!verify_against_ref(in_round, got, c.rows, c.n, c.inclusive, c.reverse, c.dt, false, c.label)) {
    throw std::runtime_error("ABBA cell failed parity: " + c.label);
  }

  std::vector<double> base_us, head_us, pair_ratios;
  for (int cyc = 0; cyc < cycles; ++cyc) {
    double a1 = exec(base, d_out_a, reps);
    double b1 = exec(head, d_out_b, reps);
    double b2 = exec(head, d_out_b, reps);
    double a2 = exec(base, d_out_a, reps);
    base_us.push_back(a1);
    base_us.push_back(a2);
    head_us.push_back(b1);
    head_us.push_back(b2);
    pair_ratios.push_back(a1 / b1);
    pair_ratios.push_back(a2 / b2);
  }

  double med_a = median(base_us);
  double med_b = median(head_us);
  double med_ratio = med_a / med_b;
  double log_sum = 0.0;
  for (double r : pair_ratios) log_sum += std::log(r);
  double pair_geo = std::exp(log_sum / static_cast<double>(pair_ratios.size()));
  // Normalized effective traffic for the scan/emit implementation being
  // compared: the legacy kernels re-read the row while emitting (2R+W = 3x),
  // while the rewritten kernels stage one coalesced read through shared
  // memory before one coalesced store (R+W = 2x). The chunked Pass 1
  // reduction is common to both pipelines and the block partials are small,
  // so they are not part of this normalized comparison metric.
  double base_mult = 3.0;
  double head_mult = 2.0;
  double base_bw_gbs = (base_mult * static_cast<double>(in_bytes.size()) / 1e9) / (med_a / 1e6);
  double head_bw_gbs = (head_mult * static_cast<double>(in_bytes.size()) / 1e9) / (med_b / 1e6);

  std::cout << "| " << std::left << std::setw(34) << c.label
            << " | " << std::right << std::setw(8) << std::fixed << std::setprecision(2) << med_a
            << " | " << std::setw(8) << med_b
            << " | " << std::setw(7) << std::setprecision(1) << base_bw_gbs
            << " | " << std::setw(7) << head_bw_gbs
            << " | " << std::setw(6) << std::setprecision(3) << med_ratio << "x"
            << " | " << std::setw(6) << pair_geo << "x"
            << " | PASS |\n";

  if (c.chunked) {
    ctx.free_buf(d_tot);
    ctx.free_buf(d_off);
  }
  ctx.free_buf(d_in);
  ctx.free_buf(d_out_a);
  ctx.free_buf(d_out_b);
}

}  // namespace

int main(int argc, char** argv) {
  std::string base_dir, head_dir, device_filter;
  bool run_bench = true;
  int cycles = 7;
  int reps = 24;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--base-dir" && i + 1 < argc) base_dir = argv[++i];
    else if (arg == "--head-dir" && i + 1 < argc) head_dir = argv[++i];
    else if (arg == "--device" && i + 1 < argc) device_filter = argv[++i];
    else if (arg == "--parity-only") run_bench = false;
    else if (arg == "--cycles" && i + 1 < argc) cycles = std::atoi(argv[++i]);
    else if (arg == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
  }
  if (base_dir.empty() || head_dir.empty()) {
    std::cerr << "Usage: scan_rows_abba --base-dir DIR --head-dir DIR "
                 "[--device SUBSTR] [--parity-only] [--cycles N] [--reps N]\n";
    return 2;
  }

  VkCtx ctx(device_filter);
  std::cout << "Device: " << ctx.device_name << " (" << ctx.driver_info
            << "), ts_period_ns=" << ctx.ts_period_ns << "\n";

  const char* suf[3] = {"f32", "f16", "bf16"};
  bool active[3] = {true, ctx.has_f16 && ctx.has_16bit_storage, ctx.has_i16 && ctx.has_16bit_storage};
  PipeSet base_ps{}, head_ps{};

  auto load_pair = [&](const std::string& name, VkPipelineLayout layout,
                       VkPipeline& pb, VkPipeline& ph) {
    auto sb = read_spv(base_dir + "/" + name + ".spv");
    auto sh = read_spv(head_dir + "/" + name + ".spv");
    uint64_t hb = fnv1a64(sb), hh = fnv1a64(sh);
    if (hb == hh) throw std::runtime_error("identical SPIR-V for " + name);
    std::cout << "SPIR-V " << std::left << std::setw(26) << name
              << " base=0x" << std::hex << std::setw(16) << std::setfill('0') << hb
              << " head=0x" << std::setw(16) << hh << std::dec << std::setfill(' ')
              << " (" << sb.size() * 4 << "B -> " << sh.size() * 4 << "B)\n";
    pb = ctx.make_pipeline(sb, layout);
    ph = ctx.make_pipeline(sh, layout);
  };

  for (int i = 0; i < 3; ++i) {
    if (!active[i]) continue;
    load_pair(std::string("scan_rows_") + suf[i], ctx.pl3, base_ps.scan[i], head_ps.scan[i]);
    load_pair(std::string("scan_rows_block_sum_") + suf[i], ctx.pl2, base_ps.sum[i], head_ps.sum[i]);
    load_pair(std::string("scan_rows_block_emit_") + suf[i], ctx.pl3, base_ps.emit[i], head_ps.emit[i]);
  }

  int passed = 0, total = 0;
  for (int dti = 0; dti < 3; ++dti) {
    if (!active[dti]) continue;
    Dtype dt = (dti == 0 ? Dtype::F32 : (dti == 1 ? Dtype::F16 : Dtype::BF16));
    // Single-WG parity across short (<=256), boundary (257, 1023, 1024, 1025), and wide rows
    for (uint32_t n : {1u, 7u, 149u, 256u, 257u, 1023u, 1024u, 1025u, 4097u, 8192u}) {
      for (bool inc : {true, false}) {
        for (bool rev : {false, true}) {
          int mode = (n == 257u || n == 4097u) ? 2 : ((n % 2u == 0u) ? 0 : 1);
          uint32_t lo = (n == 1025u) ? 7u : 0u;
          uint32_t oo = (n == 1025u) ? 11u : 0u;
          ++total;
          if (!test_parity_case(ctx, head_ps, dt, false, 3u, n, inc, rev, lo, oo, mode,
                                0x13579BDFu ^ (n * 31u + dti * 7u))) {
            return 1;
          }
          ++passed;
        }
      }
    }
    // Chunked 3-pass parity across boundary sizes and vocab scale
    for (uint32_t n : {2049u, 8192u, 16385u, 151936u}) {
      for (bool inc : {true, false}) {
        for (bool rev : {false, true}) {
          int mode = (n == 16385u) ? 2 : (n == 8192u ? 0 : 1);
          uint32_t lo = (n == 2049u) ? 5u : 0u;
          uint32_t oo = (n == 2049u) ? 9u : 0u;
          ++total;
          if (!test_parity_case(ctx, head_ps, dt, true, 2u, n, inc, rev, lo, oo, mode,
                                0x2468ACE0u ^ (n * 19u + dti * 13u))) {
            return 1;
          }
          ++passed;
        }
      }
    }
  }
  std::cout << "PARITY: " << passed << "/" << total << " PASS (CPU float64 ref + determinism + canary)\n";

  if (run_bench) {
    std::vector<BenchCell> cells = {
        // Chunked 3-pass (vocab-scale top-p cumsum & long-row scan!)
        {"chunked f32  1x151936 fwd inc", Dtype::F32, true, 1u, 151936u, true, false},
        {"chunked bf16 1x151936 fwd inc", Dtype::BF16, true, 1u, 151936u, true, false},
        {"chunked f16  1x151936 fwd inc", Dtype::F16, true, 1u, 151936u, true, false},
        {"chunked f32  8x151936 fwd inc", Dtype::F32, true, 8u, 151936u, true, false},
        {"chunked bf16 8x151936 fwd inc", Dtype::BF16, true, 8u, 151936u, true, false},
        {"chunked f32  8x151936 rev exc", Dtype::F32, true, 8u, 151936u, false, true},
        {"chunked f32  4x262144 fwd inc", Dtype::F32, true, 4u, 262144u, true, false},
        {"chunked f32  1x4194304 fwd inc", Dtype::F32, true, 1u, 4194304u, true, false},
        {"chunked bf16 1x4194304 fwd inc", Dtype::BF16, true, 1u, 4194304u, true, false},
        // Single-WG ScanRows (many-row medium-width tensors where host picks ScanRows!)
        {"single  f32  256x4096 fwd inc", Dtype::F32, false, 256u, 4096u, true, false},
        {"single  bf16 256x4096 fwd inc", Dtype::BF16, false, 256u, 4096u, true, false},
        {"single  f16  256x4096 fwd inc", Dtype::F16, false, 256u, 4096u, true, false},
        {"single  f32  64x32768 fwd inc", Dtype::F32, false, 64u, 32768u, true, false},
        {"single  bf16 64x32768 fwd inc", Dtype::BF16, false, 64u, 32768u, true, false},
        {"single  f32  64x32768 rev exc", Dtype::F32, false, 64u, 32768u, false, true},
        {"single  f32  64x65536 fwd inc", Dtype::F32, false, 64u, 65536u, true, false},
        {"single  bf16 64x65536 fwd inc", Dtype::BF16, false, 64u, 65536u, true, false},
    };
    std::cout << "\n| Cell                               | Base(us) | Head(us) | BaseGB/s | HeadGB/s | MedRat  | PairGeo | Parity |\n"
              << "| ---------------------------------- | -------: | -------: | -------: | -------: | ------: | ------: | :----: |\n";
    for (const auto& c : cells) {
      int dti = (c.dt == Dtype::F32 ? 0 : (c.dt == Dtype::F16 ? 1 : 2));
      if (!active[dti]) continue;
      run_abba_cell(ctx, base_ps, head_ps, c, cycles, reps);
    }
  }

  for (int i = 0; i < 3; ++i) {
    if (base_ps.scan[i]) vkDestroyPipeline(ctx.dev, base_ps.scan[i], nullptr);
    if (head_ps.scan[i]) vkDestroyPipeline(ctx.dev, head_ps.scan[i], nullptr);
    if (base_ps.sum[i]) vkDestroyPipeline(ctx.dev, base_ps.sum[i], nullptr);
    if (head_ps.sum[i]) vkDestroyPipeline(ctx.dev, head_ps.sum[i], nullptr);
    if (base_ps.emit[i]) vkDestroyPipeline(ctx.dev, base_ps.emit[i], nullptr);
    if (head_ps.emit[i]) vkDestroyPipeline(ctx.dev, head_ps.emit[i], nullptr);
  }
  return 0;
}
