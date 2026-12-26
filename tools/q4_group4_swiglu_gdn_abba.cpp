// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan 0-ULP parity + interleaved ABBA microbenchmark for:
//   1. Active-expert grouped fused Q4 SwiGLU (GatherQmmQ4W2Group4Swiglu{BF16,F16})
//      vs ungrouped fused (GatherQmmQ4W2R2S8Swiglu{BF16,F16})
//      vs stock B>=2 unfused (2x GatherQmmQ4W2R4S8{BF16,F16} + Swiglu{BF16,F16})
//   2. Batched GDN full-chain decode (GatedDeltaDecodeConvNormBF16Sg32Fast, B=4)
//      vs 4x B=1 reference (0-ULP bit-exact on y_out, hf_out, conv_state_out).
//
// Compile: g++ -O3 -std=c++20 tools/q4_group4_swiglu_gdn_abba.cpp -lvulkan -o q4_g4_abba

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void vk_check(VkResult r, const char* msg) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error(std::string(msg) + " (VkResult=" + std::to_string(r) + ")");
  }
}

struct ComputeParams {
  uint32_t count{0}, operation{0}, lhs_size{0}, rhs_size{0}, reduce_size{0}, output_size{0};
  uint32_t lhs_offset{0}, rhs_offset{0}, output_offset{0}, aux_size{0}, aux_offset{0};
  uint32_t matrix_m{0}, matrix_n{0}, matrix_k{0}, flags{0};
  float alpha{1.0f}, beta{0.0f};
  uint32_t dims{0};
  uint32_t shape[4]{};
  uint32_t in_strides[4]{};
  uint32_t out_strides[4]{};
};

struct SwigluParams {
  uint32_t count{0};
  uint32_t gate_offset{0};
  uint32_t up_offset{0};
  uint32_t materialize{0};
};

struct Buf {
  VkBuffer buf{VK_NULL_HANDLE};
  VkDeviceMemory mem{VK_NULL_HANDLE};
  VkDeviceSize size{0};
  void* mapped{nullptr};
};

struct VkCtx {
  VkInstance inst{VK_NULL_HANDLE};
  VkPhysicalDevice phys{VK_NULL_HANDLE};
  VkDevice dev{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  uint32_t qfam{0};
  VkCommandPool pool{VK_NULL_HANDLE};
  VkDescriptorPool dpool{VK_NULL_HANDLE};
  VkQueryPool qpool{VK_NULL_HANDLE};
  float ts_period_ns{0.0f};
  bool has_ts{false};
  std::string dev_name;
  std::string driver_info;
  uint32_t sg_size{0};
  bool pin32{false};

  void init() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    vk_check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(inst, &n, devs.data());
    if (devs.empty()) throw std::runtime_error("No Vulkan physical devices");
    phys = devs[0];
    for (auto d : devs) {
      VkPhysicalDeviceProperties p{};
      vkGetPhysicalDeviceProperties(d, &p);
      if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
        phys = d;
        break;
      }
    }

    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties sp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    p13.pNext = &dp;
    dp.pNext = &sp;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p13;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    dev_name = p2.properties.deviceName;
    driver_info = std::string(dp.driverName) + " " + dp.driverInfo;
    sg_size = sp.subgroupSize;
    ts_period_ns = p2.properties.limits.timestampPeriod;
    has_ts = (ts_period_ns > 0.0f);

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qps(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qps.data());
    for (uint32_t i = 0; i < qn; ++i) {
      if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qfam = i;
        if (qps[i].timestampValidBits == 0) has_ts = false;
        break;
      }
    }

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f12.pNext = &f13;
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(phys, &f2);

    pin32 = (f13.subgroupSizeControl == VK_TRUE) &&
            ((p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
            (p13.minSubgroupSize <= 32u && p13.maxSubgroupSize >= 32u);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    en13.subgroupSizeControl = f13.subgroupSizeControl;
    VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    en12.pNext = &en13;
    en12.shaderFloat16 = f12.shaderFloat16;
    en12.shaderInt8 = f12.shaderInt8;
    VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    en11.pNext = &en12;
    en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
    VkPhysicalDeviceFeatures2 en2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    en2.pNext = &en11;
    en2.features.shaderInt16 = f2.features.shaderInt16;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &en2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vk_check(vkCreateCommandPool(dev, &cpci, nullptr, &pool), "vkCreateCommandPool");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 64;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    vk_check(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool), "vkCreateDescriptorPool");

    if (has_ts) {
      VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = 4;
      vk_check(vkCreateQueryPool(dev, &qpci, nullptr, &qpool), "vkCreateQueryPool");
    }
  }

  void destroy() {
    if (dev) {
      vkDeviceWaitIdle(dev);
      if (qpool) vkDestroyQueryPool(dev, qpool, nullptr);
      if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
      if (pool) vkDestroyCommandPool(dev, pool, nullptr);
      vkDestroyDevice(dev, nullptr);
    }
    if (inst) vkDestroyInstance(inst, nullptr);
    *this = {};
  }

  uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) {
        return i;
      }
    }
    throw std::runtime_error("No suitable memory type");
  }

  Buf alloc_buf(VkDeviceSize sz) {
    Buf b;
    b.size = std::max<VkDeviceSize>(sz, 64);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = b.size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(dev, &bci, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem(
        mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(dev, &mai, nullptr, &b.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped), "vkMapMemory");
    std::memset(b.mapped, 0, b.size);
    return b;
  }

  void free_buf(Buf& b) {
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
  }

  struct Pipe {
    VkDescriptorSetLayout dsl{VK_NULL_HANDLE};
    VkPipelineLayout pl{VK_NULL_HANDLE};
    VkPipeline p{VK_NULL_HANDLE};
    VkShaderModule sm{VK_NULL_HANDLE};
    uint32_t nbind{0};
    uint32_t pc_size{0};
  };

  void free_pipe(Pipe& p) {
    if (p.p) vkDestroyPipeline(dev, p.p, nullptr);
    if (p.pl) vkDestroyPipelineLayout(dev, p.pl, nullptr);
    if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
    if (p.sm) vkDestroyShaderModule(dev, p.sm, nullptr);
    p = {};
  }

  Pipe load_pipe(const std::string& path, uint32_t nbind, uint32_t pc_size, bool req_sg32) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open SPIR-V: " + path);
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    ifs.read(reinterpret_cast<char*>(code.data()), sz);

    Pipe out;
    out.nbind = nbind;
    out.pc_size = pc_size;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sz;
    smci.pCode = code.data();
    vk_check(vkCreateShaderModule(dev, &smci, nullptr, &out.sm), "vkCreateShaderModule");

    std::vector<VkDescriptorSetLayoutBinding> binds(nbind);
    for (uint32_t i = 0; i < nbind; ++i) {
      binds[i].binding = i;
      binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      binds[i].descriptorCount = 1;
      binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = nbind;
    dslci.pBindings = binds.data();
    vk_check(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &out.dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    vk_check(vkCreatePipelineLayout(dev, &plci, nullptr, &out.pl), "vkCreatePipelineLayout");

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = 32;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = out.sm;
    cpci.stage.pName = "main";
    if (req_sg32 && pin32) {
      cpci.stage.pNext = &rss;
    }
    cpci.layout = out.pl;
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.p),
             ("vkCreateComputePipelines " + path).c_str());
    return out;
  }

  VkDescriptorSet make_ds(const Pipe& p, const std::vector<Buf*>& bufs) {
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.dsl;
    VkDescriptorSet ds{VK_NULL_HANDLE};
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &ds), "vkAllocateDescriptorSets");
    std::vector<VkDescriptorBufferInfo> dbi(bufs.size());
    std::vector<VkWriteDescriptorSet> wr(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      dbi[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds,
               static_cast<uint32_t>(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               nullptr, &dbi[i], nullptr};
    }
    vkUpdateDescriptorSets(dev, static_cast<uint32_t>(wr.size()), wr.data(), 0, nullptr);
    return ds;
  }

  struct Dispatch {
    const Pipe* pipe;
    VkDescriptorSet ds;
    const void* pc;
    uint32_t pc_size;
    uint32_t gx, gy, gz;
  };

  std::pair<double, double> run_chain(const std::vector<Dispatch>& steps, int iters) {
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb{VK_NULL_HANDLE};
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &cbbi), "vkBeginCommandBuffer");
    if (has_ts) {
      vkCmdResetQueryPool(cb, qpool, 0, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    for (int it = 0; it < iters; ++it) {
      for (size_t si = 0; si < steps.size(); ++si) {
        const auto& s = steps[si];
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe->p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe->pl, 0, 1, &s.ds, 0, nullptr);
        vkCmdPushConstants(cb, s.pipe->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, s.pc_size, s.pc);
        vkCmdDispatch(cb, s.gx, s.gy, s.gz);
        if (si + 1 < steps.size() || it + 1 < iters) {
          vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
      }
    }
    if (has_ts) {
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    }
    vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");

    auto t0 = std::chrono::steady_clock::now();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    auto t1 = std::chrono::steady_clock::now();
    double wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    double gpu_us = wall_us;
    if (has_ts) {
      uint64_t ts[2] = {0, 0};
      vk_check(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
               "vkGetQueryPoolResults");
      gpu_us = (static_cast<double>(ts[1] - ts[0]) * ts_period_ns) / (1000.0 * iters);
    }
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    return {wall_us, gpu_us};
  }
};

static uint16_t f32_to_bf16(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  if (std::isnan(v)) return static_cast<uint16_t>((b >> 16) | 0x40u);
  return static_cast<uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

static uint16_t f32_to_f16(float v) {
  uint32_t x;
  std::memcpy(&x, &v, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = ((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (exp << 10) | ((mant + 0x1000u) >> 13));
}

struct Rng {
  uint32_t s{0x12345678u};
  uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
  float uf() { return static_cast<float>(next() & 0xFFFFu) / 32768.0f - 1.0f; }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <spv_dir> [--quick]\n";
    return 1;
  }
  std::string spv_dir = argv[1];
  bool quick = (argc > 2 && std::string(argv[2]) == "--quick");

  VkCtx vk;
  vk.init();
  std::cout << "DEVICE: " << vk.dev_name << " | DRIVER: " << vk.driver_info
            << " | sg=" << vk.sg_size << " | pin32=" << vk.pin32
            << " | ts=" << vk.has_ts << "\n";

  auto p_grp1      = vk.load_pipe(spv_dir + "/expert_group4.spv", 3, sizeof(ComputeParams), false);
  auto p_q4_bf16   = vk.load_pipe(spv_dir + "/q4_r4s8_bf16.spv", 8, sizeof(ComputeParams), true);
  auto p_swi_bf16  = vk.load_pipe(spv_dir + "/swiglu_bf16.spv", 5, sizeof(SwigluParams), false);
  auto p_fsw_bf16  = vk.load_pipe(spv_dir + "/fsw_r1_bf16.spv", 10, sizeof(ComputeParams), true);
  auto p_g4r1_bf16 = vk.load_pipe(spv_dir + "/g4_r1_bf16.spv", 9, sizeof(ComputeParams), true);
  auto p_g4r2_bf16 = vk.load_pipe(spv_dir + "/g4_r2_bf16.spv", 9, sizeof(ComputeParams), true);

  auto p_q4_f16    = vk.load_pipe(spv_dir + "/q4_r4s8_f16.spv", 7, sizeof(ComputeParams), true);
  auto p_swi_f16   = vk.load_pipe(spv_dir + "/swiglu_f16.spv", 5, sizeof(SwigluParams), false);
  auto p_fsw_f16   = vk.load_pipe(spv_dir + "/fsw_r1_f16.spv", 10, sizeof(ComputeParams), true);
  auto p_g4r1_f16  = vk.load_pipe(spv_dir + "/g4_r1_f16.spv", 9, sizeof(ComputeParams), true);
  auto p_g4r2_f16  = vk.load_pipe(spv_dir + "/g4_r2_f16.spv", 9, sizeof(ComputeParams), true);

  auto p_gdn_fast  = vk.load_pipe(spv_dir + "/gdn_sg32_fast.spv", 13, sizeof(ComputeParams), true);

  const uint32_t E = quick ? 32u : 256u;
  const uint32_t K = quick ? 512u : 2048u;
  const uint32_t N = quick ? 128u : 512u;
  const uint32_t B = 4u;
  const uint32_t TOPK = 8u;
  const uint32_t M = B * TOPK;

  Rng rng;
  auto fill_16 = [&](Buf& b, size_t n, bool f16, float scale) {
    auto* p = reinterpret_cast<uint16_t*>(b.mapped);
    for (size_t i = 0; i < n; ++i) {
      float v = rng.uf() * scale;
      p[i] = f16 ? f32_to_f16(v) : f32_to_bf16(v);
    }
  };
  auto fill_u32 = [&](Buf& b, size_t n) {
    auto* p = reinterpret_cast<uint32_t*>(b.mapped);
    for (size_t i = 0; i < n; ++i) p[i] = rng.next();
  };

  auto test_swiglu = [&](bool is_f16, bool run_bench) {
    const char* dt_name = is_f16 ? "F16" : "BF16";
    Buf x_b   = vk.alloc_buf(size_t(B) * K * 2);
    Buf gw_b  = vk.alloc_buf(size_t(E) * N * (K / 8) * 4);
    Buf gs_b  = vk.alloc_buf(size_t(E) * N * (K / 64) * 2);
    Buf gb_b  = vk.alloc_buf(size_t(E) * N * (K / 64) * 2);
    Buf uw_b  = vk.alloc_buf(size_t(E) * N * (K / 8) * 4);
    Buf us_b  = vk.alloc_buf(size_t(E) * N * (K / 64) * 2);
    Buf ub_b  = vk.alloc_buf(size_t(E) * N * (K / 64) * 2);
    Buf lhs_b = vk.alloc_buf(size_t(M) * 4);
    Buf rhs_b = vk.alloc_buf(size_t(M) * 4);
    Buf gt_b  = vk.alloc_buf(size_t(1 + 10 * M) * 4);
    Buf tmp_g = vk.alloc_buf(size_t(M) * N * 2);
    Buf tmp_u = vk.alloc_buf(size_t(M) * N * 2);
    Buf dummy = vk.alloc_buf(size_t(M) * N * 2);
    Buf out_a0= vk.alloc_buf(size_t(M) * N * 2);
    Buf out_a1= vk.alloc_buf(size_t(M) * N * 2);
    Buf out_b1= vk.alloc_buf(size_t(M) * N * 2);
    Buf out_b2= vk.alloc_buf(size_t(M) * N * 2);

    fill_16(x_b, size_t(B) * K, is_f16, 0.5f);
    fill_u32(gw_b, size_t(E) * N * (K / 8));
    fill_u32(uw_b, size_t(E) * N * (K / 8));
    fill_16(gs_b, size_t(E) * N * (K / 64), is_f16, 0.05f);
    fill_16(gb_b, size_t(E) * N * (K / 64), is_f16, 0.05f);
    fill_16(us_b, size_t(E) * N * (K / 64), is_f16, 0.05f);
    fill_16(ub_b, size_t(E) * N * (K / 64), is_f16, 0.05f);
    auto* lp = reinterpret_cast<uint32_t*>(lhs_b.mapped);
    for (uint32_t i = 0; i < M; ++i) lp[i] = i / TOPK;

    auto set_pattern = [&](const std::vector<uint32_t>& ids) {
      auto* rp = reinterpret_cast<uint32_t*>(rhs_b.mapped);
      for (uint32_t i = 0; i < M; ++i) rp[i] = ids[i] % E;
    };

    std::vector<uint32_t> pat_mix = {
        0, 1, 2, 3, 4, 5, 6, 7,
        0, 1, 2, 3, 8, 5, 9, 10,
        0, 1, 11, 3, 4, 5, 12, 13,
        0, 14, 15, 3, 6, 7, 11, 12,
    };
    set_pattern(pat_mix);

    const auto& pq4  = is_f16 ? p_q4_f16 : p_q4_bf16;
    const auto& pswi = is_f16 ? p_swi_f16 : p_swi_bf16;
    const auto& pfsw = is_f16 ? p_fsw_f16 : p_fsw_bf16;
    const auto& pg41 = is_f16 ? p_g4r1_f16 : p_g4r1_bf16;
    const auto& pg42 = is_f16 ? p_g4r2_f16 : p_g4r2_bf16;

    std::vector<Buf*> q4g_bufs = {&x_b, &gs_b, &gw_b, &tmp_g, &gb_b, &lhs_b, &rhs_b};
    std::vector<Buf*> q4u_bufs = {&x_b, &us_b, &uw_b, &tmp_u, &ub_b, &lhs_b, &rhs_b};
    if (!is_f16) { q4g_bufs.push_back(&dummy); q4u_bufs.push_back(&dummy); }
    auto ds_q4g  = vk.make_ds(pq4, q4g_bufs);
    auto ds_q4u  = vk.make_ds(pq4, q4u_bufs);
    auto ds_swi  = vk.make_ds(pswi, {&tmp_g, &tmp_u, &out_a0, &dummy, &dummy});
    auto ds_fsw  = vk.make_ds(pfsw, {&x_b, &gw_b, &gs_b, &gb_b, &uw_b, &us_b, &ub_b, &rhs_b, &rhs_b, &out_a1});
    auto ds_grp1 = vk.make_ds(p_grp1, {&rhs_b, &rhs_b, &gt_b});
    auto ds_g41  = vk.make_ds(pg41, {&x_b, &gw_b, &gs_b, &gb_b, &uw_b, &us_b, &ub_b, &gt_b, &out_b1});
    auto ds_g42  = vk.make_ds(pg42, {&x_b, &gw_b, &gs_b, &gb_b, &uw_b, &us_b, &ub_b, &gt_b, &out_b2});

    ComputeParams pc_q4{};
    pc_q4.reduce_size = 64;
    pc_q4.matrix_n = N;
    pc_q4.matrix_k = K;
    pc_q4.shape[0] = M;

    SwigluParams pc_swi{};
    pc_swi.count = M * N;

    ComputeParams pc_fsw{};
    pc_fsw.matrix_n = N;
    pc_fsw.matrix_k = K;
    pc_fsw.flags = 8u;
    pc_fsw.dims = TOPK;
    pc_fsw.shape[0] = M;

    ComputeParams pc_grp1{};
    pc_grp1.shape[0] = M;
    pc_grp1.dims = TOPK;

    ComputeParams pc_g4{};
    pc_g4.matrix_n = N;
    pc_g4.matrix_k = K;
    pc_g4.shape[0] = M;

    uint32_t wgs_q4  = M * ((N + 31u) / 32u);
    uint32_t wgs_fsw = M * ((N + 7u) / 8u);
    uint32_t wgs_g41 = M * ((N + 7u) / 8u);
    uint32_t wgs_g42 = M * ((N + 15u) / 16u);
    uint32_t wgs_swi = (M * N / 4u + 255u) / 256u;

    std::vector<VkCtx::Dispatch> arm_a0 = {
        {&pq4, ds_q4g, &pc_q4, sizeof(pc_q4), wgs_q4, 1, 1},
        {&pq4, ds_q4u, &pc_q4, sizeof(pc_q4), wgs_q4, 1, 1},
        {&pswi, ds_swi, &pc_swi, sizeof(pc_swi), wgs_swi, 1, 1},
    };
    std::vector<VkCtx::Dispatch> arm_a1 = {
        {&pfsw, ds_fsw, &pc_fsw, sizeof(pc_fsw), wgs_fsw, 1, 1},
    };
    std::vector<VkCtx::Dispatch> arm_b1 = {
        {&p_grp1, ds_grp1, &pc_grp1, sizeof(pc_grp1), 1, 1, 1},
        {&pg41, ds_g41, &pc_g4, sizeof(pc_g4), wgs_g41, 1, 1},
    };
    std::vector<VkCtx::Dispatch> arm_b2 = {
        {&p_grp1, ds_grp1, &pc_grp1, sizeof(pc_grp1), 1, 1, 1},
        {&pg42, ds_g42, &pc_g4, sizeof(pc_g4), wgs_g42, 1, 1},
    };

    vk.run_chain(arm_a0, 1);
    vk.run_chain(arm_a1, 1);
    vk.run_chain(arm_b1, 1);
    vk.run_chain(arm_b2, 1);

    auto check_eq = [&](const char* label, const Buf& ref, const Buf& got) {
      const auto* a = reinterpret_cast<const uint16_t*>(ref.mapped);
      const auto* b = reinterpret_cast<const uint16_t*>(got.mapped);
      size_t n = size_t(M) * N;
      size_t diff = 0;
      uint32_t max_ulp = 0;
      for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
          ++diff;
          uint32_t d = a[i] > b[i] ? (a[i] - b[i]) : (b[i] - a[i]);
          if (d > max_ulp) max_ulp = d;
        }
      }
      std::cout << "PARITY " << dt_name << " " << label << ": diff=" << diff
                << "/" << n << " max_ulp=" << max_ulp << "\n";
      if (diff != 0) throw std::runtime_error("PARITY FAILURE: " + std::string(label));
    };
    check_eq("A1_ungrouped_vs_A0_unfused", out_a0, out_a1);
    check_eq("B1_group4_r1_vs_A0_unfused", out_a0, out_b1);
    check_eq("B2_group4_r2_vs_A0_unfused", out_a0, out_b2);

    if (run_bench && !is_f16) {
      struct Regime { const char* name; std::vector<uint32_t> ids; };
      std::vector<Regime> regimes = {
          {"unique_32of32_0pct", {
              0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15,
              16,17,18,19,20,21,22,23, 24,25,26,27,28,29,30,31}},
          {"mild_24of32_25pct", {
              0,1,2,3,4,5,6,7, 0,1,8,9,10,11,12,13,
              2,3,14,15,16,17,18,19, 0,4,5,6,20,21,22,23}},
          {"hot_16of32_50pct", {
              0,1,2,3,4,5,6,7, 0,1,2,3,8,9,10,11,
              0,1,4,5,8,9,12,13, 0,2,4,6,8,10,14,15}},
          {"shared_10of32_69pct", {
              0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,8,
              0,1,2,3,4,5,7,9, 0,1,2,3,4,6,8,9}},
      };
      int iters = quick ? 2 : 20;
      int pairs = quick ? 2 : 7;
      std::cout << "\n--- ABBA MoE SwiGLU BF16 (E=" << E << " K=" << K << " N=" << N
                << " B=" << B << " top_k=" << TOPK << " iters=" << iters << " pairs=" << pairs << ") ---\n";
      for (const auto& reg : regimes) {
        set_pattern(reg.ids);
        vk.run_chain(arm_a0, 2);
        vk.run_chain(arm_a1, 2);
        vk.run_chain(arm_b1, 2);
        vk.run_chain(arm_b2, 2);

        std::vector<double> t_a0, t_a1, t_b1, t_b2;
        for (int p = 0; p < pairs; ++p) {
          t_a0.push_back(vk.run_chain(arm_a0, iters).second);
          t_a1.push_back(vk.run_chain(arm_a1, iters).second);
          t_b1.push_back(vk.run_chain(arm_b1, iters).second);
          t_b2.push_back(vk.run_chain(arm_b2, iters).second);
          t_b2.push_back(vk.run_chain(arm_b2, iters).second);
          t_b1.push_back(vk.run_chain(arm_b1, iters).second);
          t_a1.push_back(vk.run_chain(arm_a1, iters).second);
          t_a0.push_back(vk.run_chain(arm_a0, iters).second);
        }
        double ma0 = median(t_a0), ma1 = median(t_a1), mb1 = median(t_b1), mb2 = median(t_b2);
        uint32_t gcnt = reinterpret_cast<uint32_t*>(gt_b.mapped)[0];
        std::cout << std::fixed << std::setprecision(1)
                  << "REGIME " << reg.name << " (groups=" << gcnt << "): "
                  << "A0_unfused=" << ma0 << "us | A1_fused=" << ma1 << "us ("
                  << std::setprecision(2) << (ma0 / ma1) << "x) | "
                  << "B1_g4r1=" << std::setprecision(1) << mb1 << "us ("
                  << std::setprecision(2) << (ma0 / mb1) << "x vs A0, " << (ma1 / mb1) << "x vs A1) | "
                  << "B2_g4r2=" << std::setprecision(1) << mb2 << "us ("
                  << std::setprecision(2) << (ma0 / mb2) << "x vs A0, " << (ma1 / mb2) << "x vs A1)\n";
      }
    }

    vk.free_buf(x_b); vk.free_buf(gw_b); vk.free_buf(gs_b); vk.free_buf(gb_b);
    vk.free_buf(uw_b); vk.free_buf(us_b); vk.free_buf(ub_b); vk.free_buf(lhs_b);
    vk.free_buf(rhs_b); vk.free_buf(gt_b); vk.free_buf(tmp_g); vk.free_buf(tmp_u);
    vk.free_buf(dummy); vk.free_buf(out_a0); vk.free_buf(out_a1); vk.free_buf(out_b1); vk.free_buf(out_b2);
  };

  test_swiglu(false, true);
  test_swiglu(true, false);

  // Part 2: Batched GDN Full-Chain Decode (B=4 vs 4x B=1 0-ULP Parity + ABBA)
  {
    const uint32_t GB = 4u;
    const uint32_t HK = quick ? 4u : 16u;
    const uint32_t HV = quick ? 8u : 32u;
    const uint32_t D = 128u;
    const uint32_t key_dim = HK * D;
    const uint32_t conv_dim = (2u * HK + HV) * D;

    Buf cs_b  = vk.alloc_buf(size_t(GB) * 3 * conv_dim * 2);
    Buf qkv_b = vk.alloc_buf(size_t(GB) * conv_dim * 2);
    Buf cw_b  = vk.alloc_buf(size_t(conv_dim) * 4 * 2);
    Buf a_b   = vk.alloc_buf(size_t(GB) * HV * 2);
    Buf b_b   = vk.alloc_buf(size_t(GB) * HV * 2);
    Buf h0_b  = vk.alloc_buf(size_t(GB) * HV * D * D * 4);
    Buf al_b  = vk.alloc_buf(size_t(HV) * 4);
    Buf dt_b  = vk.alloc_buf(size_t(HV) * 2);
    Buf ng_b  = vk.alloc_buf(size_t(GB) * HV * D * 2);
    Buf nw_b  = vk.alloc_buf(size_t(D) * 2);

    Buf y_ref = vk.alloc_buf(size_t(GB) * HV * D * 2);
    Buf hf_ref= vk.alloc_buf(size_t(GB) * HV * D * D * 4);
    Buf cso_ref=vk.alloc_buf(size_t(GB) * 3 * conv_dim * 2);

    Buf y_bat = vk.alloc_buf(size_t(GB) * HV * D * 2);
    Buf hf_bat= vk.alloc_buf(size_t(GB) * HV * D * D * 4);
    Buf cso_bat=vk.alloc_buf(size_t(GB) * 3 * conv_dim * 2);

    fill_16(cs_b, size_t(GB) * 3 * conv_dim, false, 0.2f);
    fill_16(qkv_b, size_t(GB) * conv_dim, false, 0.2f);
    fill_16(cw_b, size_t(conv_dim) * 4, false, 0.2f);
    fill_16(a_b, size_t(GB) * HV, false, 0.2f);
    fill_16(b_b, size_t(GB) * HV, false, 0.2f);
    fill_16(dt_b, size_t(HV), false, 0.3f);
    fill_16(ng_b, size_t(GB) * HV * D, false, 0.5f);
    fill_16(nw_b, size_t(D), false, 1.0f);
    {
      auto* fp = reinterpret_cast<float*>(h0_b.mapped);
      for (size_t i = 0; i < size_t(GB) * HV * D * D; ++i) fp[i] = rng.uf() * 0.1f;
      auto* ap = reinterpret_cast<float*>(al_b.mapped);
      for (size_t i = 0; i < HV; ++i) ap[i] = rng.uf() * 0.3f;
    }

    auto ds_ref = vk.make_ds(p_gdn_fast, {&cs_b, &qkv_b, &cw_b, &a_b, &b_b, &h0_b,
                                          &y_ref, &hf_ref, &al_b, &dt_b, &cso_ref, &ng_b, &nw_b});
    auto ds_bat = vk.make_ds(p_gdn_fast, {&cs_b, &qkv_b, &cw_b, &a_b, &b_b, &h0_b,
                                          &y_bat, &hf_bat, &al_b, &dt_b, &cso_bat, &ng_b, &nw_b});

    auto make_gdn_pc = [&](uint32_t batch_cnt, uint32_t b_idx) {
      ComputeParams p{};
      p.count = D;
      p.operation = 4u;
      p.lhs_size = 3u;
      p.rhs_size = key_dim;
      p.reduce_size = conv_dim;
      p.output_size = 0u;
      p.lhs_offset = b_idx * 3u * conv_dim;
      p.rhs_offset = b_idx * conv_dim;
      p.output_offset = b_idx * HV * D;
      p.aux_size = 0u;
      p.aux_offset = b_idx * HV;
      p.matrix_m = D;
      p.matrix_n = D;
      p.matrix_k = batch_cnt * HV;
      p.flags = 8u | 512u | 1024u;
      p.alpha = 1e-6f;
      p.dims = batch_cnt;
      p.shape[0] = b_idx * HV;
      p.shape[1] = b_idx * HV * D * D;
      p.shape[2] = b_idx * HV * D * D;
      p.shape[3] = b_idx * HV * D;
      p.in_strides[0] = 0u;
      p.in_strides[1] = 0u;
      p.in_strides[2] = HV;
      p.in_strides[3] = (HK == HV) ? 0u : HK;
      p.out_strides[0] = b_idx * 3u * conv_dim;
      float eps = 1e-6f / 128.0f;
      float sq = 1.0f / 128.0f;
      float sk = 1.0f / std::sqrt(128.0f);
      std::memcpy(&p.out_strides[1], &eps, 4);
      std::memcpy(&p.out_strides[2], &sq, 4);
      std::memcpy(&p.out_strides[3], &sk, 4);
      return p;
    };

    std::vector<ComputeParams> ref_pcs(GB);
    std::vector<VkCtx::Dispatch> arm_ref;
    for (uint32_t b = 0; b < GB; ++b) {
      ref_pcs[b] = make_gdn_pc(1u, b);
      arm_ref.push_back({&p_gdn_fast, ds_ref, &ref_pcs[b], sizeof(ComputeParams), HV, 1, 1});
    }
    ComputeParams bat_pc = make_gdn_pc(GB, 0u);
    std::vector<VkCtx::Dispatch> arm_bat = {
        {&p_gdn_fast, ds_bat, &bat_pc, sizeof(ComputeParams), GB * HV, 1, 1},
    };

    vk.run_chain(arm_ref, 1);
    vk.run_chain(arm_bat, 1);

    auto check_bytes = [&](const char* name, const Buf& a, const Buf& b, size_t nbytes) {
      size_t diff = 0;
      const auto* pa = reinterpret_cast<const uint8_t*>(a.mapped);
      const auto* pb = reinterpret_cast<const uint8_t*>(b.mapped);
      for (size_t i = 0; i < nbytes; ++i) if (pa[i] != pb[i]) ++diff;
      std::cout << "PARITY GDN_B4 " << name << ": byte_diff=" << diff << "/" << nbytes << "\n";
      if (diff != 0) throw std::runtime_error("GDN PARITY FAILURE: " + std::string(name));
    };
    check_bytes("y_out", y_ref, y_bat, size_t(GB) * HV * D * 2);
    check_bytes("hf_out", hf_ref, hf_bat, size_t(GB) * HV * D * D * 4);
    check_bytes("conv_state_out", cso_ref, cso_bat, size_t(GB) * 3 * conv_dim * 2);

    int iters = quick ? 2 : 15;
    int pairs = quick ? 2 : 7;
    vk.run_chain(arm_ref, 2);
    vk.run_chain(arm_bat, 2);
    std::vector<double> t_ref, t_bat;
    for (int p = 0; p < pairs; ++p) {
      t_ref.push_back(vk.run_chain(arm_ref, iters).second);
      t_bat.push_back(vk.run_chain(arm_bat, iters).second);
      t_bat.push_back(vk.run_chain(arm_bat, iters).second);
      t_ref.push_back(vk.run_chain(arm_ref, iters).second);
    }
    double mr = median(t_ref), mb = median(t_bat);
    std::cout << std::fixed << std::setprecision(1)
              << "\n--- ABBA GDN B=" << GB << " Hk=" << HK << " Hv=" << HV << " ---\n"
              << "4xB1_serial=" << mr << "us | B4_single_dispatch=" << mb << "us ("
              << std::setprecision(2) << (mr / mb) << "x vs 4xB1)\n";

    vk.free_buf(cs_b); vk.free_buf(qkv_b); vk.free_buf(cw_b); vk.free_buf(a_b);
    vk.free_buf(b_b); vk.free_buf(h0_b); vk.free_buf(al_b); vk.free_buf(dt_b);
    vk.free_buf(ng_b); vk.free_buf(nw_b); vk.free_buf(y_ref); vk.free_buf(hf_ref);
    vk.free_buf(cso_ref); vk.free_buf(y_bat); vk.free_buf(hf_bat); vk.free_buf(cso_bat);
  }

  vk.free_pipe(p_grp1); vk.free_pipe(p_q4_bf16); vk.free_pipe(p_swi_bf16);
  vk.free_pipe(p_fsw_bf16); vk.free_pipe(p_g4r1_bf16); vk.free_pipe(p_g4r2_bf16);
  vk.free_pipe(p_q4_f16); vk.free_pipe(p_swi_f16); vk.free_pipe(p_fsw_f16);
  vk.free_pipe(p_g4r1_f16); vk.free_pipe(p_g4r2_f16); vk.free_pipe(p_gdn_fast);
  vk.destroy();

  // Vulkan device reopen recovery check
  VkCtx vk2;
  vk2.init();
  std::cout << "VULKAN_REOPEN: OK (" << vk2.dev_name << ")\n";
  vk2.destroy();
  std::cout << "ALL_OK\n";
  return 0;
}
