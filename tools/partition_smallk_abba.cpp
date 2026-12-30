// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan bit-parity and GPU-timestamp matched ABBA harness for
// partition_smallk.comp and partition_smallk_arg.comp.
//
// Compares baseline (origin/main) and candidate (HEAD) SPIR-V shaders on the
// exact same VkDevice, queue, descriptor bindings, and buffers. Verifies:
//  - exact bit-for-bit equality of the top-k tail [kth, n) across all 10
//    variants (f32/f16/bf16/i32/u32 x value/arg), including -0.0/+0.0,
//    distinct NaN payloads, +/-inf, UINT32_MAX, heavy ties, and all-equal rows;
//  - true permutation property over the full row [0, n) and <= threshold on
//    the leading band [0, kth);
//  - GPU-timestamp matched ABBA pairs (A, B, B, A) across LLM vocab & MoE shapes.

#include <vulkan/vulkan.h>

#include <algorithm>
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
  float alpha;
  float beta;
  uint32_t dims;
  uint32_t shape[4];
  uint32_t in_strides[4];
  uint32_t out_strides[4];
};

static void vk_check(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed (VkResult=" + std::to_string(r) + ")");
  }
}

static std::vector<uint32_t> read_spv(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open SPIR-V: " + path);
  std::size_t sz = static_cast<std::size_t>(f.tellg());
  if (sz == 0 || (sz % 4) != 0) throw std::runtime_error("bad SPIR-V size: " + path);
  std::vector<uint32_t> out(sz / 4);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
  return out;
}

struct VkCtx {
  VkInstance inst{};
  VkPhysicalDevice phys{};
  VkDevice dev{};
  VkQueue queue{};
  uint32_t qfam{};
  VkCommandPool pool{};
  VkDescriptorSetLayout dsl{};
  VkPipelineLayout pl{};
  VkDescriptorPool dp{};
  VkDescriptorSet ds{};
  VkQueryPool qp{};
  double ts_period_ns{};
  std::string device_name;
  std::string driver_info;
  uint32_t subgroup_size{};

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
      VkPhysicalDeviceSubgroupProperties sgp{};
      sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
      sgp.pNext = &drv;
      VkPhysicalDeviceProperties2 p2{};
      p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      p2.pNext = &sgp;
      vkGetPhysicalDeviceProperties2(d, &p2);
      std::string name = p2.properties.deviceName;
      if (filter.empty() || name.find(filter) != std::string::npos) {
        phys = d;
        device_name = name;
        driver_info = drv.driverInfo;
        ts_period_ns = p2.properties.limits.timestampPeriod;
        subgroup_size = sgp.subgroupSize;
        found = true;
        break;
      }
    }
    if (!found) throw std::runtime_error("no Vulkan device matching: " + filter);

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qps(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps.data());
    qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) {
      if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qfam = i;
        break;
      }
    }
    if (qfam == UINT32_MAX) throw std::runtime_error("no compute queue");

    VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
    f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    s16.pNext = &f16i8;
    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &s16;
    vkGetPhysicalDeviceFeatures2(phys, &feat2);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = qfam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vk_check(vkCreateCommandPool(dev, &cpci, nullptr, &pool), "vkCreateCommandPool");

    VkDescriptorSetLayoutBinding b[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
      b[i].binding = i;
      b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b[i].descriptorCount = 1;
      b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = b;
    vk_check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushParams);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(dev, &plci, nullptr, &pl), "vkCreatePipelineLayout");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    vk_check(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &ds), "vkAllocateDescriptorSets");

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    vk_check(vkCreateQueryPool(dev, &qpci, nullptr, &qp), "vkCreateQueryPool");
  }

  ~VkCtx() {
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
  }

  uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    throw std::runtime_error("no suitable memory type");
  }

  struct Buf {
    VkDevice dev{};
    VkBuffer buf{};
    VkDeviceMemory mem{};
    void* ptr{};
    VkDeviceSize size{};
    bool host_visible{};
    Buf(const VkCtx& ctx, VkDeviceSize sz, VkMemoryPropertyFlags req, VkBufferUsageFlags usage)
        : dev(ctx.dev), size(sz), host_visible((req & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
      VkBufferCreateInfo bci{};
      bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bci.size = sz;
      bci.usage = usage;
      bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      vk_check(vkCreateBuffer(dev, &bci, nullptr, &buf), "vkCreateBuffer");
      VkMemoryRequirements mr{};
      vkGetBufferMemoryRequirements(dev, buf, &mr);
      VkMemoryAllocateInfo mai{};
      mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      mai.allocationSize = mr.size;
      mai.memoryTypeIndex = ctx.find_mem(mr.memoryTypeBits, req);
      vk_check(vkAllocateMemory(dev, &mai, nullptr, &mem), "vkAllocateMemory");
      vk_check(vkBindBufferMemory(dev, buf, mem, 0), "vkBindBufferMemory");
      if (host_visible) {
        vk_check(vkMapMemory(dev, mem, 0, sz, 0, &ptr), "vkMapMemory");
      }
    }
    ~Buf() {
      if (host_visible) vkUnmapMemory(dev, mem);
      vkDestroyBuffer(dev, buf, nullptr);
      vkFreeMemory(dev, mem, nullptr);
    }
  };

  Buf make_device_buf(VkDeviceSize sz) const {
    return Buf(*this, sz, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  }

  Buf make_staging_buf(VkDeviceSize sz) const {
    return Buf(*this, sz,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  }

  void copy_buf(const Buf& src, const Buf& dst, VkDeviceSize sz) const {
    VkCommandBuffer cb{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    VkBufferCopy region{0, 0, sz};
    vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &region);
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    vkFreeCommandBuffers(dev, pool, 1, &cb);
  }

  VkPipeline make_pipeline(const std::string& spv_path) const {
    auto code = read_spv(spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VkShaderModule sm{};
    vk_check(vkCreateShaderModule(dev, &smci, nullptr, &sm), "vkCreateShaderModule");

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipe{};
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe),
             "vkCreateComputePipelines");
    vkDestroyShaderModule(dev, sm, nullptr);
    return pipe;
  }

  void bind(const Buf& in, const Buf& out) const {
    VkDescriptorBufferInfo bi[2] = {{in.buf, 0, in.size}, {out.buf, 0, out.size}};
    VkWriteDescriptorSet w[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
      w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w[i].dstSet = ds;
      w[i].dstBinding = i;
      w[i].descriptorCount = 1;
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
  }

  double run_pipe(VkPipeline pipe, const PushParams& pp, uint32_t rows, uint32_t reps) const {
    VkCommandBuffer cb{};
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pp), &pp);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
    for (uint32_t r = 0; r < reps; ++r) {
      vkCmdDispatch(cb, rows, 1, 1);
      if (r + 1 < reps) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
      }
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    auto t0 = std::chrono::steady_clock::now();
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    auto t1 = std::chrono::steady_clock::now();
    double wall_ns =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / double(reps);

    uint64_t ts[2] = {0, 0};
    vk_check(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
             "vkGetQueryPoolResults");
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    double gpu_ns = (ts[1] > ts[0]) ? double(ts[1] - ts[0]) * ts_period_ns / double(reps) : 0.0;
    return gpu_ns > 0.0 ? gpu_ns : wall_ns;
  }
};

enum class DType { F32, F16, BF16, I32, U32 };
enum class Dist { LOGITS, UNIFORM, HEAVY_TIES, ALL_EQUAL, EDGE_SPECIALS };

static uint32_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
}

static uint16_t f32_to_f16_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  uint32_t sign = (b >> 16) & 0x8000u;
  int exp = int((b >> 23) & 0xffu) - 127 + 15;
  uint32_t man = b & 0x7fffffu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | (man >> 13));
}

static uint16_t f32_to_bf16_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return static_cast<uint16_t>(b >> 16);
}

static uint32_t key_of_elem(DType dt, uint32_t raw) {
  switch (dt) {
    case DType::U32: return raw;
    case DType::I32: return raw ^ 0x80000000u;
    case DType::F32:
      if ((raw & 0x7fffffffu) > 0x7f800000u) return 0xfffffffeu;
      return (raw & 0x80000000u) ? ~raw : (raw | 0x80000000u);
    case DType::BF16: {
      uint32_t u = raw & 0xffffu;
      if ((u & 0x7fffu) > 0x7f80u) return 0xffffu;
      return (u & 0x8000u) ? ((~u) & 0xffffu) : (u | 0x8000u);
    }
    case DType::F16: {
      uint32_t u = raw & 0xffffu;
      if ((u & 0x7fffu) > 0x7c00u) return 0xffffu;
      return (u & 0x8000u) ? ((~u) & 0xffffu) : (u | 0x8000u);
    }
  }
  return 0;
}

static void fill_data(DType dt, Dist dist, uint32_t rows, uint32_t n, uint32_t lhs_off,
                      void* dst, uint64_t seed) {
  const bool is16 = (dt == DType::F16 || dt == DType::BF16);
  auto put = [&](uint32_t idx, uint32_t bits) {
    if (is16) static_cast<uint16_t*>(dst)[lhs_off + idx] = static_cast<uint16_t>(bits);
    else static_cast<uint32_t*>(dst)[lhs_off + idx] = bits;
  };
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t u = splitmix(seed);
      uint32_t bits = 0;
      if (dist == Dist::ALL_EQUAL) {
        if (dt == DType::F32) { float v = 1.5f; std::memcpy(&bits, &v, 4); }
        else if (dt == DType::F16) bits = f32_to_f16_bits(1.5f);
        else if (dt == DType::BF16) bits = f32_to_bf16_bits(1.5f);
        else bits = 42u;
      } else if (dist == Dist::HEAVY_TIES) {
        int bucket = int(u % 17u) - 8;
        if (i % 101 == 0) bucket = 12; // ~1500 tied top elements
        if (i == n / 3 || i == n / 2) bucket = 15; // a few strictly above
        float v = float(bucket) * 0.5f;
        if (dt == DType::F32) std::memcpy(&bits, &v, 4);
        else if (dt == DType::F16) bits = f32_to_f16_bits(v);
        else if (dt == DType::BF16) bits = f32_to_bf16_bits(v);
        else bits = static_cast<uint32_t>(bucket + 100);
      } else if (dist == Dist::EDGE_SPECIALS) {
        if (dt == DType::U32) {
          static const uint32_t sp[] = {0u, 1u, 0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu};
          bits = (i % 13 == 0) ? sp[i % 6] : u;
        } else if (dt == DType::I32) {
          static const uint32_t sp[] = {0x80000000u, 0xffffffffu, 0u, 1u, 0x7fffffffu};
          bits = (i % 13 == 0) ? sp[i % 5] : u;
        } else if (dt == DType::F32) {
          static const uint32_t sp[] = {0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
                                        0x7fc00001u, 0xffc00002u, 0x7fc00003u, 0x00000001u,
                                        0x80000001u};
          bits = (i % 29 == 0) ? sp[(i / 29) % 9] : (u & 0x7fffffffu) > 0x7f800000u ? 0x3f800000u : u;
        } else if (dt == DType::F16) {
          static const uint16_t sp[] = {0x0000u, 0x8000u, 0x7c00u, 0xfc00u, 0x7e01u, 0xfe02u,
                                        0x7e03u, 0x0001u, 0x8001u};
          uint16_t h = static_cast<uint16_t>(u);
          bits = (i % 29 == 0) ? sp[(i / 29) % 9] : ((h & 0x7fffu) > 0x7c00u ? 0x3c00u : h);
        } else {
          static const uint16_t sp[] = {0x0000u, 0x8000u, 0x7f80u, 0xff80u, 0x7fc1u, 0xffc2u,
                                        0x7fc3u, 0x0001u, 0x8001u};
          uint16_t h = static_cast<uint16_t>(u);
          bits = (i % 29 == 0) ? sp[(i / 29) % 9] : ((h & 0x7fffu) > 0x7f80u ? 0x3f80u : h);
        }
      } else if (dist == Dist::UNIFORM) {
        if (dt == DType::F32) {
          float v = (float(u & 0xffffffu) / float(0x1000000u)) * 20.0f - 10.0f;
          std::memcpy(&bits, &v, 4);
        } else if (dt == DType::F16) {
          float v = (float(u & 0xffffffu) / float(0x1000000u)) * 20.0f - 10.0f;
          bits = f32_to_f16_bits(v);
        } else if (dt == DType::BF16) {
          float v = (float(u & 0xffffffu) / float(0x1000000u)) * 20.0f - 10.0f;
          bits = f32_to_bf16_bits(v);
        } else {
          bits = u;
        }
      } else { // LOGITS: sum of 4 uniforms (~Gaussian(0, 3)) + sparse high logit peaks
        float g = 0.0f;
        for (int t = 0; t < 4; ++t) {
          uint32_t w = splitmix(seed);
          g += float(w & 0xffffu) / 65536.0f - 0.5f;
        }
        float v = g * 6.0f;
        if ((u & 0xfffu) == 0u) v += 14.0f + float((u >> 12) & 0xffu) * 0.05f;
        if (dt == DType::F32) std::memcpy(&bits, &v, 4);
        else if (dt == DType::F16) bits = f32_to_f16_bits(v);
        else if (dt == DType::BF16) bits = f32_to_bf16_bits(v);
        else bits = static_cast<uint32_t>(int32_t(v * 10000.0f));
      }
      put(r * n + i, bits);
    }
  }
}

static void verify_output(DType dt, bool is_arg, uint32_t rows, uint32_t n, uint32_t k,
                          uint32_t lhs_off, uint32_t out_off, const void* in_ptr,
                          const void* base_ptr, const void* head_ptr, const std::string& label) {
  const uint32_t kth = n - k;
  const bool in16 = (dt == DType::F16 || dt == DType::BF16);
  auto read_in = [&](uint32_t idx) -> uint32_t {
    return in16 ? static_cast<const uint16_t*>(in_ptr)[lhs_off + idx]
                : static_cast<const uint32_t*>(in_ptr)[lhs_off + idx];
  };
  auto read_out = [&](const void* p, uint32_t idx) -> uint32_t {
    if (!is_arg && in16) return static_cast<const uint16_t*>(p)[out_off + idx];
    return static_cast<const uint32_t*>(p)[out_off + idx];
  };

  for (uint32_t r = 0; r < rows; ++r) {
    // 1. Exact bit-for-bit match on the entire top-k tail [kth, n).
    for (uint32_t i = kth; i < n; ++i) {
      uint32_t a = read_out(base_ptr, r * n + i);
      uint32_t b = read_out(head_ptr, r * n + i);
      if (a != b) {
        std::ostringstream os;
        os << label << " row=" << r << " tail[" << i << "] mismatch: base=0x" << std::hex << a
           << " head=0x" << b;
        throw std::runtime_error(os.str());
      }
    }
    // 2. Partition invariant & true permutation over all n elements.
    if (is_arg) {
      std::vector<uint8_t> seen(n, 0);
      uint32_t thresh_key = key_of_elem(dt, read_in(r * n + read_out(head_ptr, r * n + kth)));
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t idx = read_out(head_ptr, r * n + i);
        if (idx >= n || seen[idx]) {
          throw std::runtime_error(label + " row=" + std::to_string(r) + " not a permutation");
        }
        seen[idx] = 1;
        uint32_t key = key_of_elem(dt, read_in(r * n + idx));
        if (i < kth && key > thresh_key) {
          throw std::runtime_error(label + " lead element > threshold");
        }
        if (i >= kth && key < thresh_key) {
          throw std::runtime_error(label + " tail element < threshold");
        }
      }
    } else {
      uint32_t thresh_key = key_of_elem(dt, read_out(head_ptr, r * n + kth));
      std::vector<uint32_t> src_bits(n), got_bits(n);
      for (uint32_t i = 0; i < n; ++i) {
        src_bits[i] = read_in(r * n + i);
        got_bits[i] = read_out(head_ptr, r * n + i);
        uint32_t key = key_of_elem(dt, got_bits[i]);
        if (i < kth && key > thresh_key) {
          throw std::runtime_error(label + " lead value > threshold");
        }
        if (i >= kth && key < thresh_key) {
          throw std::runtime_error(label + " tail value < threshold");
        }
      }
      std::sort(src_bits.begin(), src_bits.end());
      std::sort(got_bits.begin(), got_bits.end());
      if (src_bits != got_bits) {
        throw std::runtime_error(label + " value output is not an exact bit-permutation");
      }
    }
  }
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " <base_spv_dir> <head_spv_dir> [--device SUBSTR] [--test-only]\n";
    return 2;
  }
  std::string base_dir = argv[1];
  std::string head_dir = argv[2];
  std::string dev_filter;
  bool test_only = false;
  for (int i = 3; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) dev_filter = argv[++i];
    else if (arg == "--test-only") test_only = true;
  }

  VkCtx ctx(dev_filter);
  std::cout << "device=" << ctx.device_name << " | driver=" << ctx.driver_info
            << " | subgroup_size=" << ctx.subgroup_size
            << " | ts_period_ns=" << ctx.ts_period_ns << "\n";

  struct Variant {
    const char* name;
    DType dt;
    bool is_arg;
  };
  const Variant variants[] = {
      {"partition_smallk_f32", DType::F32, false},
      {"partition_smallk_f16", DType::F16, false},
      {"partition_smallk_bf16", DType::BF16, false},
      {"partition_smallk_i32", DType::I32, false},
      {"partition_smallk_u32", DType::U32, false},
      {"partition_smallk_arg_f32", DType::F32, true},
      {"partition_smallk_arg_f16", DType::F16, true},
      {"partition_smallk_arg_bf16", DType::BF16, true},
      {"partition_smallk_arg_i32", DType::I32, true},
      {"partition_smallk_arg_u32", DType::U32, true},
  };

  // 1. Exhaustive bit-exact parity suite across ALL 10 variants.
  struct TestCase {
    const char* tag;
    uint32_t rows, n, k, lhs_off, out_off;
    Dist dist;
  };
  const TestCase cases[] = {
      {"n1_k1", 1, 1, 1, 0, 0, Dist::LOGITS},
      {"n2_k1", 2, 2, 1, 0, 0, Dist::EDGE_SPECIALS},
      {"n256_k256", 2, 256, 256, 0, 0, Dist::UNIFORM},
      {"n257_k1", 2, 257, 1, 3, 5, Dist::LOGITS},
      {"n257_k256", 2, 257, 256, 0, 0, Dist::EDGE_SPECIALS},
      {"n1025_k64_logits", 4, 1025, 64, 7, 11, Dist::LOGITS},
      {"n4097_k50_ties", 2, 4097, 50, 0, 0, Dist::HEAVY_TIES},
      {"n4097_k64_equal", 2, 4097, 64, 0, 0, Dist::ALL_EQUAL},
      {"n4097_k256_specials", 2, 4097, 256, 0, 0, Dist::EDGE_SPECIALS},
      {"n32000_k40_uniform", 2, 32000, 40, 0, 0, Dist::UNIFORM},
      {"n152064_k64_logits", 2, 152064, 64, 0, 0, Dist::LOGITS},
      {"n152064_k256_ties", 1, 152064, 256, 0, 0, Dist::HEAVY_TIES},
      {"n152064_k16_equal", 1, 152064, 16, 0, 0, Dist::ALL_EQUAL},
  };

  uint64_t seed = 0x20261226ULL;
  uint32_t passed = 0;
  for (const auto& v : variants) {
    VkPipeline p_base = ctx.make_pipeline(base_dir + "/" + v.name + ".spv");
    VkPipeline p_head = ctx.make_pipeline(head_dir + "/" + v.name + ".spv");
    const std::size_t in_elem_sz = (v.dt == DType::F16 || v.dt == DType::BF16) ? 2 : 4;
    const std::size_t out_elem_sz = v.is_arg ? 4 : in_elem_sz;

    for (const auto& tc : cases) {
      std::size_t in_bytes = (std::size_t(tc.rows) * tc.n + tc.lhs_off + 16) * in_elem_sz;
      std::size_t out_bytes = (std::size_t(tc.rows) * tc.n + tc.out_off + 16) * out_elem_sz;
      auto stg_in = ctx.make_staging_buf(in_bytes);
      auto stg_base = ctx.make_staging_buf(out_bytes);
      auto stg_head = ctx.make_staging_buf(out_bytes);
      auto buf_in = ctx.make_device_buf(in_bytes);
      auto buf_out = ctx.make_device_buf(out_bytes);
      std::memset(stg_in.ptr, 0, in_bytes);
      fill_data(v.dt, tc.dist, tc.rows, tc.n, tc.lhs_off, stg_in.ptr, seed++);
      ctx.copy_buf(stg_in, buf_in, in_bytes);

      PushParams pp{};
      pp.count = tc.rows * tc.n;
      pp.matrix_m = tc.n - tc.k;
      pp.matrix_n = tc.k;
      pp.matrix_k = tc.n;
      pp.lhs_offset = tc.lhs_off;
      pp.output_offset = tc.out_off;

      std::memset(stg_base.ptr, 0xa5, out_bytes);
      ctx.copy_buf(stg_base, buf_out, out_bytes);
      ctx.bind(buf_in, buf_out);
      ctx.run_pipe(p_base, pp, tc.rows, 1);
      ctx.copy_buf(buf_out, stg_base, out_bytes);

      std::memset(stg_head.ptr, 0x5a, out_bytes);
      ctx.copy_buf(stg_head, buf_out, out_bytes);
      ctx.bind(buf_in, buf_out);
      ctx.run_pipe(p_head, pp, tc.rows, 1);
      ctx.copy_buf(buf_out, stg_head, out_bytes);

      verify_output(v.dt, v.is_arg, tc.rows, tc.n, tc.k, tc.lhs_off, tc.out_off, stg_in.ptr,
                    stg_base.ptr, stg_head.ptr, std::string(v.name) + "/" + tc.tag);
      passed++;
    }
    vkDestroyPipeline(ctx.dev, p_base, nullptr);
    vkDestroyPipeline(ctx.dev, p_head, nullptr);
  }
  std::cout << "PARITY PASS: " << passed << "/" << passed
            << " cases (10 variants x 13 distributions/edges) bit-exact tail + true permutation!\n";
  if (test_only) return 0;

  // 2. GPU-timestamp matched ABBA benchmark (7 cycles = 14 samples/arm).
  struct BenchCase {
    const char* variant;
    DType dt;
    bool is_arg;
    const char* dist_name;
    Dist dist;
    uint32_t rows, n, k, reps;
  };
  const BenchCase benches[] = {
      {"partition_smallk_f32", DType::F32, false, "logits", Dist::LOGITS, 1, 152064, 64, 8},
      {"partition_smallk_bf16", DType::BF16, false, "logits", Dist::LOGITS, 1, 152064, 64, 8},
      {"partition_smallk_f16", DType::F16, false, "logits", Dist::LOGITS, 1, 152064, 64, 8},
      {"partition_smallk_arg_f32", DType::F32, true, "logits", Dist::LOGITS, 1, 152064, 64, 8},
      {"partition_smallk_arg_bf16", DType::BF16, true, "logits", Dist::LOGITS, 1, 152064, 64, 8},
      {"partition_smallk_f32", DType::F32, false, "logits", Dist::LOGITS, 8, 152064, 64, 4},
      {"partition_smallk_bf16", DType::BF16, false, "logits", Dist::LOGITS, 8, 152064, 64, 4},
      {"partition_smallk_arg_bf16", DType::BF16, true, "logits", Dist::LOGITS, 8, 152064, 64, 4},
      {"partition_smallk_bf16", DType::BF16, false, "logits", Dist::LOGITS, 1, 262144, 64, 4},
      {"partition_smallk_arg_f32", DType::F32, true, "logits", Dist::LOGITS, 1, 262144, 64, 4},
      {"partition_smallk_f32", DType::F32, false, "heavy_ties", Dist::HEAVY_TIES, 4, 152064, 64, 4},
      {"partition_smallk_arg_f32", DType::F32, true, "heavy_ties", Dist::HEAVY_TIES, 4, 152064, 64, 4},
      {"partition_smallk_u32", DType::U32, false, "uniform", Dist::UNIFORM, 4, 152064, 64, 4},
  };

  std::cout << "variant,dist,shape,k,base_med_us,head_med_us,ratio_med,pair_geo_ratio,bit_exact\n";
  for (const auto& bc : benches) {
    VkPipeline p_base = ctx.make_pipeline(base_dir + "/" + bc.variant + ".spv");
    VkPipeline p_head = ctx.make_pipeline(head_dir + "/" + bc.variant + ".spv");
    const std::size_t in_elem_sz = (bc.dt == DType::F16 || bc.dt == DType::BF16) ? 2 : 4;
    const std::size_t out_elem_sz = bc.is_arg ? 4 : in_elem_sz;
    std::size_t in_bytes = std::size_t(bc.rows) * bc.n * in_elem_sz;
    std::size_t out_bytes = std::size_t(bc.rows) * bc.n * out_elem_sz;
    auto stg_in = ctx.make_staging_buf(in_bytes);
    auto stg_a = ctx.make_staging_buf(out_bytes);
    auto stg_b = ctx.make_staging_buf(out_bytes);
    auto buf_in = ctx.make_device_buf(in_bytes);
    auto buf_out = ctx.make_device_buf(out_bytes);
    fill_data(bc.dt, bc.dist, bc.rows, bc.n, 0, stg_in.ptr, seed++);
    ctx.copy_buf(stg_in, buf_in, in_bytes);

    PushParams pp{};
    pp.count = bc.rows * bc.n;
    pp.matrix_m = bc.n - bc.k;
    pp.matrix_n = bc.k;
    pp.matrix_k = bc.n;

    ctx.bind(buf_in, buf_out);
    ctx.run_pipe(p_base, pp, bc.rows, 1);
    ctx.copy_buf(buf_out, stg_a, out_bytes);
    ctx.run_pipe(p_head, pp, bc.rows, 1);
    ctx.copy_buf(buf_out, stg_b, out_bytes);
    verify_output(bc.dt, bc.is_arg, bc.rows, bc.n, bc.k, 0, 0, stg_in.ptr, stg_a.ptr, stg_b.ptr,
                  std::string(bc.variant) + "/bench");

    const uint32_t reps = std::max(bc.reps, 32u);
    (void)ctx.run_pipe(p_base, pp, bc.rows, reps);
    (void)ctx.run_pipe(p_head, pp, bc.rows, reps);

    std::vector<double> ta, tb, ratios;
    for (int cyc = 0; cyc < 7; ++cyc) {
      double a1 = ctx.run_pipe(p_base, pp, bc.rows, reps) / 1e3;
      double b1 = ctx.run_pipe(p_head, pp, bc.rows, reps) / 1e3;
      double b2 = ctx.run_pipe(p_head, pp, bc.rows, reps) / 1e3;
      double a2 = ctx.run_pipe(p_base, pp, bc.rows, reps) / 1e3;
      ta.push_back(a1);
      ta.push_back(a2);
      tb.push_back(b1);
      tb.push_back(b2);
      ratios.push_back((a1 + a2) / (b1 + b2));
    }
    double logsum = 0.0;
    for (double r : ratios) logsum += std::log(r);
    double geo = std::exp(logsum / ratios.size());
    double ma = median(ta), mb = median(tb);
    std::cout << bc.variant << "," << bc.dist_name << "," << bc.rows << "x" << bc.n << "," << bc.k
              << "," << std::fixed << std::setprecision(1) << ma << "," << mb << ","
              << std::setprecision(3) << (ma / mb) << "x," << geo << "x,PASS\n";

    vkDestroyPipeline(ctx.dev, p_base, nullptr);
    vkDestroyPipeline(ctx.dev, p_head, nullptr);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "ERROR: " << e.what() << "\n";
  return 1;
}
