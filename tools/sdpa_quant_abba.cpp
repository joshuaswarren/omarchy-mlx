// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan parity verifier and matched ABBA GPU benchmark for
// affine Q4/Q8 quantized KV-cache decode/verify SDPA shaders:
//   - sdpa_decode_split_q8_ms_p1.comp (+ sdpa_decode_split_ms_p2.comp)
//   - sdpa_decode_online_q4.comp / sdpa_decode_online_q8.comp
//
// Builds with:
//   g++ -O3 -std=c++17 tools/sdpa_quant_abba.cpp -lvulkan -o sdpa_quant_abba

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

#define VK_CHECK(expr)                                                     \
  do {                                                                     \
    VkResult _r = (expr);                                                  \
    if (_r != VK_SUCCESS) {                                                \
      std::fprintf(stderr, "VK_ERROR %d at %s:%d (%s)\n", (int)_r,         \
                   __FILE__, __LINE__, #expr);                             \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

struct ComputeParams {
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
static_assert(sizeof(ComputeParams) == 120, "ComputeParams must be 120 bytes");

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16u;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return uint16_t((u >> 16u) | 0x0040u);
  }
  uint32_t bias = 0x00007fffu + ((u >> 16u) & 1u);
  return uint16_t((u + bias) >> 16u);
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
  uint64_t next_u64() {
    uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return x * 2685821657736338717ULL;
  }
  double uniform01() {
    return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
  float normal(float scale = 1.0f) {
    double u1 = std::max(1e-12, uniform01());
    double u2 = uniform01();
    double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    return float(z * scale);
  }
};

std::vector<uint32_t> read_spirv(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "Failed to open SPIR-V: %s\n", path.c_str());
    std::exit(1);
  }
  size_t sz = size_t(ifs.tellg());
  if (sz == 0 || (sz % 4) != 0) {
    std::fprintf(stderr, "Invalid SPIR-V size %zu: %s\n", sz, path.c_str());
    std::exit(1);
  }
  ifs.seekg(0);
  std::vector<uint32_t> out(sz / 4);
  ifs.read(reinterpret_cast<char*>(out.data()), std::streamsize(sz));
  return out;
}

struct VkCtx {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t qfam = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkQueryPool qpool = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceSubgroupProperties sg_props{};
  VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
  VkPhysicalDeviceDriverProperties drv_props{};
  bool has_sg_size_ctrl = false;
  bool has_timestamps = false;
  uint32_t ts_valid_bits = 0;
  double ts_period_ns = 0.0;

  void init(const std::string& dev_filter) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sdpa_quant_abba";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    if (count == 0) {
      std::fprintf(stderr, "No Vulkan physical devices found\n");
      std::exit(1);
    }
    std::vector<VkPhysicalDevice> devs(count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, devs.data()));

    int picked = -1;
    for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceProperties p{};
      vkGetPhysicalDeviceProperties(devs[i], &p);
      std::string name(p.deviceName);
      if (!dev_filter.empty()) {
        if (name.find(dev_filter) != std::string::npos) {
          picked = int(i);
          break;
        }
      } else {
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && picked < 0) {
          picked = int(i);
        }
      }
    }
    if (picked < 0) {
      if (!dev_filter.empty()) {
        std::fprintf(stderr, "No Vulkan device matched filter '%s'. Available:\n",
                     dev_filter.c_str());
        for (uint32_t i = 0; i < count; ++i) {
          VkPhysicalDeviceProperties p{};
          vkGetPhysicalDeviceProperties(devs[i], &p);
          std::fprintf(stderr, "  [%u] %s\n", i, p.deviceName);
        }
        std::exit(1);
      }
      picked = 0;
    }
    phys = devs[picked];

    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    p2.pNext = &sg_props;
    sg_props.pNext = &sg_ctrl_props;
    sg_ctrl_props.pNext = &drv_props;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    props = p2.properties;

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
    bool found_q = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
      if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        qfam = i;
        ts_valid_bits = qfs[i].timestampValidBits;
        found_q = true;
        break;
      }
    }
    if (!found_q) {
      std::fprintf(stderr, "No compute queue family\n");
      std::exit(1);
    }
    ts_period_ns = double(props.limits.timestampPeriod);
    has_timestamps = (ts_valid_bits >= 32 && ts_period_ns > 0.0 &&
                      props.limits.timestampComputeAndGraphics);

    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(phys, &f2);

    has_sg_size_ctrl = (f13.subgroupSizeControl == VK_TRUE) &&
                       (sg_ctrl_props.minSubgroupSize <= 32) &&
                       (sg_ctrl_props.maxSubgroupSize >= 32) &&
                       ((sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0);

    VkPhysicalDeviceVulkan11Features en11{};
    en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.shaderFloat16 = f12.shaderFloat16;
    en12.shaderInt8 = f12.shaderInt8;
    en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    en12.uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess;

    VkPhysicalDeviceVulkan13Features en13{};
    en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en13.subgroupSizeControl = has_sg_size_ctrl ? VK_TRUE : VK_FALSE;

    en11.pNext = &en12;
    en12.pNext = &en13;

    VkPhysicalDeviceFeatures en_core{};
    en_core.shaderInt16 = f2.features.shaderInt16;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo dqci{};
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = qfam;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.pEnabledFeatures = &en_core;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
    vkGetDeviceQueue(device, qfam, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &pool));

    if (has_timestamps) {
      VkQueryPoolCreateInfo qpci{};
      qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = 2;
      VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &qpool));
    }

    std::printf(
        "DEVICE: %s | driver=%s (%s) | sg=%u (ctrl32=%s) | shmem=%u | ts=%s (period=%.4fns, bits=%u)\n",
        props.deviceName, drv_props.driverName, drv_props.driverInfo,
        sg_props.subgroupSize, has_sg_size_ctrl ? "yes" : "no",
        props.limits.maxComputeSharedMemorySize,
        has_timestamps ? "yes" : "no", ts_period_ns, ts_valid_bits);
    std::fflush(stdout);
  }

  uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags req,
                    VkMemoryPropertyFlags pref = 0) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    if (pref) {
      for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref)) {
          return i;
        }
      }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & req) == req) {
        return i;
      }
    }
    std::fprintf(stderr, "No matching Vulkan memory type for flags 0x%x\n", req);
    std::exit(1);
  }

  ~VkCtx() {
    if (device) {
      vkDeviceWaitIdle(device);
      if (qpool) vkDestroyQueryPool(device, qpool, nullptr);
      if (pool) vkDestroyCommandPool(device, pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance) vkDestroyInstance(instance, nullptr);
  }
};

struct Buf {
  VkDevice dev = VK_NULL_HANDLE;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize size = 0;

  void create(const VkCtx& ctx, VkDeviceSize sz, VkBufferUsageFlags usage,
              VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref = 0) {
    dev = ctx.device;
    size = std::max<VkDeviceSize>(sz, 16);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = ctx.find_mem(mr.memoryTypeBits, req, pref);
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
  }

  void destroy() {
    if (dev) {
      if (buf) vkDestroyBuffer(dev, buf, nullptr);
      if (mem) vkFreeMemory(dev, mem, nullptr);
    }
    buf = VK_NULL_HANDLE;
    mem = VK_NULL_HANDLE;
    dev = VK_NULL_HANDLE;
  }
  ~Buf() { destroy(); }
};

void copy_buf_sync(const VkCtx& ctx, VkBuffer src, VkBuffer dst, VkDeviceSize sz) {
  VkCommandBufferAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool = ctx.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb = VK_NULL_HANDLE;
  VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &cb));
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(cb, &bi));
  VkBufferCopy region{0, 0, sz};
  vkCmdCopyBuffer(cb, src, dst, 1, &region);
  VK_CHECK(vkEndCommandBuffer(cb));
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
  VK_CHECK(vkQueueWaitIdle(ctx.queue));
  vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &cb);
}

void upload_device_local(const VkCtx& ctx, Buf& dst, const void* data, size_t nbytes) {
  VkDeviceSize sz = std::max<VkDeviceSize>(nbytes, 16);
  dst.create(ctx, sz,
             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  Buf stage;
  stage.create(ctx, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  void* ptr = nullptr;
  VK_CHECK(vkMapMemory(ctx.device, stage.mem, 0, sz, 0, &ptr));
  std::memset(ptr, 0, sz);
  if (nbytes > 0 && data != nullptr) {
    std::memcpy(ptr, data, nbytes);
  }
  vkUnmapMemory(ctx.device, stage.mem);
  copy_buf_sync(ctx, stage.buf, dst.buf, sz);
}

void download_device_local(const VkCtx& ctx, const Buf& src, void* out, size_t nbytes) {
  VkDeviceSize sz = std::max<VkDeviceSize>(nbytes, 16);
  Buf stage;
  stage.create(ctx, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  copy_buf_sync(ctx, src.buf, stage.buf, sz);
  void* ptr = nullptr;
  VK_CHECK(vkMapMemory(ctx.device, stage.mem, 0, sz, 0, &ptr));
  if (nbytes > 0) std::memcpy(out, ptr, nbytes);
  vkUnmapMemory(ctx.device, stage.mem);
}

struct PipelineObj {
  VkDevice dev = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout pl = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkShaderModule mod = VK_NULL_HANDLE;
  VkDescriptorPool dpool = VK_NULL_HANDLE;
  VkDescriptorSet dset = VK_NULL_HANDLE;
  uint32_t nbindings = 0;

  void create(const VkCtx& ctx, const std::string& spv_path, uint32_t num_bindings,
              bool force_sg32) {
    dev = ctx.device;
    nbindings = num_bindings;
    auto code = read_spirv(spv_path);
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &mod));

    std::vector<VkDescriptorSetLayoutBinding> b(num_bindings);
    for (uint32_t i = 0; i < num_bindings; ++i) {
      b[i].binding = i;
      b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      b[i].descriptorCount = 1;
      b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_bindings;
    dslci.pBindings = b.data();
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(ComputeParams);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgs{};
    sgs.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sgs.requiredSubgroupSize = 32;

    VkPipelineShaderStageCreateInfo st{};
    st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    st.module = mod;
    st.pName = "main";
    if (force_sg32 && ctx.has_sg_size_ctrl) {
      st.pNext = &sgs;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = st;
    cpci.layout = pl;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, num_bindings};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
  }

  void bind_buffers(const std::vector<VkBuffer>& bufs) {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      infos[i] = {bufs[i], 0, VK_WHOLE_SIZE};
      writes[i] = {};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = dset;
      writes[i].dstBinding = uint32_t(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev, uint32_t(writes.size()), writes.data(), 0, nullptr);
  }

  ~PipelineObj() {
    if (dev) {
      if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
      if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
      if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
      if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
      if (mod) vkDestroyShaderModule(dev, mod, nullptr);
    }
  }
};

enum class MaskKind { None, Bcast, PerHead, Causal, MiddleChunkMasked, AllMasked, QsaSparse };
enum class SinksKind { None, Sinks1D, Sinks2D };

struct CaseSpec {
  std::string name;
  uint32_t bits = 4;
  uint32_t head_dim = 128;
  uint32_t group_size = 64;
  uint32_t heads = 32;
  uint32_t kv_heads = 8;
  uint32_t q_len = 1;
  uint32_t k_len = 4096;
  uint32_t kv_cap = 0;       // if > k_len, simulates sliced preallocated cache
  uint32_t kv_start = 0;     // slice start offset along k axis
  MaskKind mask = MaskKind::None;
  SinksKind sinks = SinksKind::None;
  uint64_t seed = 20261226;
};

struct HostData {
  std::vector<uint16_t> q_bf16;
  std::vector<uint32_t> kq;
  std::vector<uint16_t> ks;
  std::vector<uint16_t> kb;
  std::vector<uint32_t> vq;
  std::vector<uint16_t> vs;
  std::vector<uint16_t> vb;
  std::vector<uint16_t> mask_bf16;
  std::vector<uint16_t> sinks_bf16;
  std::vector<float> ref_f32;
  ComputeParams p1{};
  ComputeParams p2{};
  ComputeParams ponline{};
  uint32_t nblocks = 0;
  uint32_t out_elems = 0;
  uint32_t scratch_floats = 0;
};

void quantize_affine(const std::vector<float>& src, uint32_t rows, uint32_t D,
                     uint32_t group_size, uint32_t bits,
                     std::vector<uint32_t>& q_out, std::vector<uint16_t>& s_out,
                     std::vector<uint16_t>& b_out) {
  uint32_t per_word = 32u / bits;
  uint32_t words_per_row = D / per_word;
  uint32_t groups_per_row = D / group_size;
  uint32_t qmax = (1u << bits) - 1u;
  q_out.assign(size_t(rows) * words_per_row, 0u);
  s_out.assign(size_t(rows) * groups_per_row, 0u);
  b_out.assign(size_t(rows) * groups_per_row, 0u);

  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t g = 0; g < groups_per_row; ++g) {
      float vmin = std::numeric_limits<float>::infinity();
      float vmax = -std::numeric_limits<float>::infinity();
      for (uint32_t j = 0; j < group_size; ++j) {
        float x = src[size_t(r) * D + g * group_size + j];
        vmin = std::min(vmin, x);
        vmax = std::max(vmax, x);
      }
      float span = vmax - vmin;
      float sc = (span > 0.0f) ? (span / float(qmax)) : 1.0f;
      uint16_t sc_bf = f32_to_bf16(sc);
      uint16_t bi_bf = f32_to_bf16(vmin);
      s_out[size_t(r) * groups_per_row + g] = sc_bf;
      b_out[size_t(r) * groups_per_row + g] = bi_bf;
      float sc_f = bf16_to_f32(sc_bf);
      float bi_f = bf16_to_f32(bi_bf);
      float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      for (uint32_t j = 0; j < group_size; ++j) {
        uint32_t d = g * group_size + j;
        float x = src[size_t(r) * D + d];
        int qi = int(std::nearbyint((x - bi_f) * inv_sc));
        qi = std::max(0, std::min(int(qmax), qi));
        uint32_t wi = d / per_word;
        uint32_t sh = (d % per_word) * bits;
        q_out[size_t(r) * words_per_row + wi] |= (uint32_t(qi) << sh);
      }
    }
  }
}

HostData build_case(const CaseSpec& cs, bool compute_ref) {
  HostData hd;
  Rng rng(cs.seed);
  uint32_t D = cs.head_dim;
  uint32_t per_word = 32u / cs.bits;
  uint32_t words = D / per_word;
  uint32_t groups = D / cs.group_size;
  uint32_t cap = std::max(cs.kv_cap, cs.kv_start + cs.k_len);
  float scale = 1.0f / std::sqrt(float(D));

  // Add optional small non-zero head offsets when kv_cap > k_len to test offsets.
  uint32_t q_pad = (cs.kv_start > 0) ? 16u : 0u;
  uint32_t out_pad = (cs.kv_start > 0) ? 16u : 0u;

  hd.q_bf16.assign(q_pad + size_t(cs.heads) * cs.q_len * D, 0u);
  for (size_t i = q_pad; i < hd.q_bf16.size(); ++i) {
    hd.q_bf16[i] = f32_to_bf16(rng.normal(0.55f));
  }

  std::vector<float> k_raw(size_t(cs.kv_heads) * cap * D);
  std::vector<float> v_raw(size_t(cs.kv_heads) * cap * D);
  for (auto& x : k_raw) x = bf16_to_f32(f32_to_bf16(rng.normal(0.55f)));
  for (auto& x : v_raw) x = bf16_to_f32(f32_to_bf16(rng.normal(0.55f)));

  quantize_affine(k_raw, cs.kv_heads * cap, D, cs.group_size, cs.bits, hd.kq, hd.ks, hd.kb);
  quantize_affine(v_raw, cs.kv_heads * cap, D, cs.group_size, cs.bits, hd.vq, hd.vs, hd.vb);

  uint32_t mask_heads = 1;
  uint32_t mask_q = 1;
  bool has_mask = (cs.mask != MaskKind::None);
  if (has_mask) {
    if (cs.mask == MaskKind::PerHead) {
      mask_heads = cs.heads;
      mask_q = cs.q_len;
    } else if (cs.mask == MaskKind::Causal) {
      mask_heads = 1;
      mask_q = cs.q_len;
    } else {
      mask_heads = 1;
      mask_q = 1;
    }
    hd.mask_bf16.assign(size_t(mask_heads) * mask_q * cs.k_len, f32_to_bf16(0.0f));
    uint16_t neginf_bf = 0xFF80u;
    if (cs.mask == MaskKind::AllMasked) {
      std::fill(hd.mask_bf16.begin(), hd.mask_bf16.end(), neginf_bf);
    } else if (cs.mask == MaskKind::MiddleChunkMasked) {
      for (uint32_t k = 128; k < std::min(cs.k_len, 256u); ++k) {
        hd.mask_bf16[k] = neginf_bf;
      }
    } else if (cs.mask == MaskKind::QsaSparse) {
      std::fill(hd.mask_bf16.begin(), hd.mask_bf16.end(), neginf_bf);
      const uint32_t live[] = {0, 31, 32, 63, 64, 127, 256};
      for (uint32_t idx : live) {
        if (idx < cs.k_len) hd.mask_bf16[idx] = f32_to_bf16(0.0f);
      }
    } else if (cs.mask == MaskKind::Causal) {
      for (uint32_t qr = 0; qr < mask_q; ++qr) {
        uint32_t valid_end = (cs.k_len > (mask_q - 1u - qr))
                                 ? (cs.k_len - (mask_q - 1u - qr))
                                 : 0u;
        for (uint32_t k = 0; k < cs.k_len; ++k) {
          hd.mask_bf16[size_t(qr) * cs.k_len + k] =
              (k >= valid_end) ? neginf_bf : f32_to_bf16(rng.normal(0.15f));
        }
      }
    } else {
      for (uint32_t mh = 0; mh < mask_heads; ++mh) {
        for (uint32_t qr = 0; qr < mask_q; ++qr) {
          for (uint32_t k = 0; k < cs.k_len; ++k) {
            bool drop = (((k + mh * 7u + qr * 3u) % 11u) == 0u);
            hd.mask_bf16[(size_t(mh) * mask_q + qr) * cs.k_len + k] =
                drop ? neginf_bf : f32_to_bf16(rng.normal(0.25f));
          }
        }
      }
    }
  } else {
    hd.mask_bf16.assign(16, 0u);
  }

  bool has_sinks = (cs.sinks != SinksKind::None);
  if (has_sinks) {
    uint32_t srows = (cs.sinks == SinksKind::Sinks2D) ? cs.q_len : 1u;
    hd.sinks_bf16.resize(size_t(srows) * cs.heads);
    for (auto& v : hd.sinks_bf16) v = f32_to_bf16(rng.normal(1.2f));
  } else {
    hd.sinks_bf16.assign(16, 0u);
  }

  // Build ComputeParams matching primitives.cpp exactly.
  ComputeParams base{};
  base.count = cs.heads * cs.q_len * D;
  base.operation = cs.group_size;
  base.matrix_m = cs.heads;
  base.matrix_n = cs.kv_heads;
  base.matrix_k = cs.k_len;
  base.alpha = scale;
  base.flags = (has_mask ? 1u : 0u) | (has_sinks ? 2u : 0u);

  base.lhs_offset = q_pad;
  base.shape[0] = cs.q_len * D;  // q_head_stride

  base.rhs_offset = cs.kv_start * words;  // kq_offset
  base.shape[1] = cap * words;            // kq_head_stride
  base.shape[2] = words;                  // kq_key_stride

  base.aux_offset = cs.kv_start * groups; // ks_offset
  base.in_strides[1] = cap * groups;      // ks_head_stride
  base.in_strides[2] = groups;            // ks_key_stride
  base.out_strides[1] = cs.kv_start * groups; // kb_offset

  base.lhs_size = cs.kv_start * words;    // vq_offset
  base.out_strides[0] = cap * words;      // vq_head_stride
  base.out_strides[2] = words;            // vq_key_stride

  base.output_size = cs.kv_start * groups; // vs_offset
  base.rhs_size = cap * groups;            // vs_head_stride
  base.reduce_size = groups;               // vs_key_stride
  base.out_strides[3] = cs.kv_start * groups; // vb_offset

  base.output_offset = out_pad;

  if (has_mask) {
    base.shape[3] = 0u;
    base.in_strides[0] = (mask_heads == 1u) ? 0u : (mask_q * cs.k_len);
    base.in_strides[3] = 1u;
  }
  if (has_sinks) {
    base.aux_size = 0u;
    base.dims = 1u;
  }

  hd.ponline = base;

  hd.p1 = base;
  hd.p1.output_offset = 0u;
  hd.p1.flags = has_mask ? 1u : 0u;
  hd.p1.aux_size = D;  // q_q_stride
  hd.p1.dims = (has_mask && mask_q > 1u) ? cs.k_len : 0u;

  hd.p2 = ComputeParams{};
  hd.p2.count = base.count;
  hd.p2.matrix_m = cs.heads;
  hd.p2.matrix_n = cs.kv_heads;
  hd.p2.matrix_k = cs.k_len;
  hd.p2.output_offset = out_pad;
  hd.p2.flags = has_sinks ? 2u : 0u;
  if (has_sinks) {
    hd.p2.aux_size = 0u;
    hd.p2.dims = 1u;
    hd.p2.out_strides[1] = (cs.sinks == SinksKind::Sinks2D) ? cs.heads : 0u;
  }
  hd.p2.out_strides[0] = cs.q_len * D;
  hd.p2.out_strides[2] = D;

  hd.nblocks = (cs.k_len + 127u) / 128u;
  hd.out_elems = out_pad + cs.heads * cs.q_len * D;
  hd.scratch_floats = cs.q_len * cs.heads * hd.nblocks * (D + 4u);

  if (compute_ref) {
    hd.ref_f32.assign(size_t(cs.heads) * cs.q_len * D, 0.0f);
    uint32_t rep = cs.heads / cs.kv_heads;
    uint32_t qmask = (1u << cs.bits) - 1u;

    // Dequantize K and V in float64 per kv_head on the fly.
    std::vector<double> kd(size_t(cs.k_len) * D);
    std::vector<double> vd(size_t(cs.k_len) * D);
    std::vector<double> scores(cs.k_len);
    std::vector<double> weights(cs.k_len);

    for (uint32_t kvh = 0; kvh < cs.kv_heads; ++kvh) {
      for (uint32_t k = 0; k < cs.k_len; ++k) {
        uint32_t row = kvh * cap + cs.kv_start + k;
        for (uint32_t d = 0; d < D; ++d) {
          uint32_t g = d / cs.group_size;
          uint32_t wi = d / per_word;
          uint32_t sh = (d % per_word) * cs.bits;
          double kcode = double((hd.kq[size_t(row) * words + wi] >> sh) & qmask);
          double ks = double(bf16_to_f32(hd.ks[size_t(row) * groups + g]));
          double kb = double(bf16_to_f32(hd.kb[size_t(row) * groups + g]));
          kd[size_t(k) * D + d] = kcode * ks + kb;

          double vcode = double((hd.vq[size_t(row) * words + wi] >> sh) & qmask);
          double vs = double(bf16_to_f32(hd.vs[size_t(row) * groups + g]));
          double vb = double(bf16_to_f32(hd.vb[size_t(row) * groups + g]));
          vd[size_t(k) * D + d] = vcode * vs + vb;
        }
      }

      for (uint32_t r = 0; r < rep; ++r) {
        uint32_t h = kvh * rep + r;
        for (uint32_t qr = 0; qr < cs.q_len; ++qr) {
          const uint16_t* qptr = &hd.q_bf16[q_pad + (size_t(h) * cs.q_len + qr) * D];
          double gmax = -std::numeric_limits<double>::infinity();
          for (uint32_t k = 0; k < cs.k_len; ++k) {
            double dot = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
              dot += double(bf16_to_f32(qptr[d])) * kd[size_t(k) * D + d];
            }
            double sc = dot * double(scale);
            if (has_mask) {
              uint32_t mh = (mask_heads == 1u) ? 0u : h;
              uint32_t mq = (mask_q == 1u) ? 0u : qr;
              double mb = double(bf16_to_f32(
                  hd.mask_bf16[(size_t(mh) * mask_q + mq) * cs.k_len + k]));
              sc += mb;
            }
            scores[k] = sc;
            if (sc > gmax) gmax = sc;
          }
          double sink_v = -std::numeric_limits<double>::infinity();
          if (has_sinks) {
            uint32_t sidx = (cs.sinks == SinksKind::Sinks2D) ? (qr * cs.heads + h) : h;
            sink_v = double(bf16_to_f32(hd.sinks_bf16[sidx]));
            if (sink_v > gmax) gmax = sink_v;
          }
          float* optr = &hd.ref_f32[(size_t(h) * cs.q_len + qr) * D];
          if (!std::isfinite(gmax)) {
            std::fill(optr, optr + D, 0.0f);
            continue;
          }
          double denom = 0.0;
          for (uint32_t k = 0; k < cs.k_len; ++k) {
            double w = std::isinf(scores[k]) && scores[k] < 0.0
                           ? 0.0
                           : std::exp(scores[k] - gmax);
            weights[k] = w;
            denom += w;
          }
          if (has_sinks && !(std::isinf(sink_v) && sink_v < 0.0)) {
            denom += std::exp(sink_v - gmax);
          }
          if (denom <= 0.0) {
            std::fill(optr, optr + D, 0.0f);
            continue;
          }
          for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t k = 0; k < cs.k_len; ++k) {
              acc += weights[k] * vd[size_t(k) * D + d];
            }
            optr[d] = float(acc / denom);
          }
        }
      }
    }
  }
  return hd;
}

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double run_timed_split(const VkCtx& ctx, PipelineObj& p1, PipelineObj* p2,
                       const ComputeParams& cp1, const ComputeParams& cp2,
                       uint32_t nblocks, uint32_t kv_heads, uint32_t heads,
                       uint32_t q_len, int reps, bool include_p2) {
  VkCommandBufferAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool = ctx.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb = VK_NULL_HANDLE;
  VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &cb));

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(cb, &bi));

  if (ctx.has_timestamps) {
    vkCmdResetQueryPool(cb, ctx.qpool, 0, 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx.qpool, 0);
  }

  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

  for (int r = 0; r < reps; ++r) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p1.pl, 0, 1,
                            &p1.dset, 0, nullptr);
    vkCmdPushConstants(cb, p1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp1), &cp1);
    vkCmdDispatch(cb, nblocks, kv_heads, q_len);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    if (include_p2 && p2 != nullptr) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2->pipe);
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2->pl, 0, 1,
                              &p2->dset, 0, nullptr);
      vkCmdPushConstants(cb, p2->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp2), &cp2);
      vkCmdDispatch(cb, heads, q_len, 1);
      vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    }
  }

  if (ctx.has_timestamps) {
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx.qpool, 1);
  }
  VK_CHECK(vkEndCommandBuffer(cb));

  auto t0 = std::chrono::steady_clock::now();
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
  VK_CHECK(vkQueueWaitIdle(ctx.queue));
  auto t1 = std::chrono::steady_clock::now();

  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps);
  if (ctx.has_timestamps) {
    uint64_t ts[2] = {0, 0};
    VkResult qr = vkGetQueryPoolResults(
        ctx.device, ctx.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (qr == VK_SUCCESS && ts[1] > ts[0]) {
      us = double(ts[1] - ts[0]) * ctx.ts_period_ns / 1000.0 / double(reps);
    }
  }
  vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &cb);
  return us;
}

double run_timed_online(const VkCtx& ctx, PipelineObj& po,
                        const ComputeParams& cp, uint32_t heads, int reps) {
  VkCommandBufferAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool = ctx.pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb = VK_NULL_HANDLE;
  VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &cb));

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK_CHECK(vkBeginCommandBuffer(cb, &bi));

  if (ctx.has_timestamps) {
    vkCmdResetQueryPool(cb, ctx.qpool, 0, 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx.qpool, 0);
  }

  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

  for (int r = 0; r < reps; ++r) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, po.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, po.pl, 0, 1,
                            &po.dset, 0, nullptr);
    vkCmdPushConstants(cb, po.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
    vkCmdDispatch(cb, heads, 1, 1);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }

  if (ctx.has_timestamps) {
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx.qpool, 1);
  }
  VK_CHECK(vkEndCommandBuffer(cb));

  auto t0 = std::chrono::steady_clock::now();
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
  VK_CHECK(vkQueueWaitIdle(ctx.queue));
  auto t1 = std::chrono::steady_clock::now();

  double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps);
  if (ctx.has_timestamps) {
    uint64_t ts[2] = {0, 0};
    VkResult qr = vkGetQueryPoolResults(
        ctx.device, ctx.qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (qr == VK_SUCCESS && ts[1] > ts[0]) {
      us = double(ts[1] - ts[0]) * ctx.ts_period_ns / 1000.0 / double(reps);
    }
  }
  vkFreeCommandBuffers(ctx.device, ctx.pool, 1, &cb);
  return us;
}

struct ParityStats {
  double max_abs_base_vs_ref = 0.0;
  double max_abs_head_vs_ref = 0.0;
  double max_abs_head_vs_base = 0.0;
  int max_bf16_ulp = 0;
  size_t diff_count = 0;
  size_t total = 0;
  bool all_finite = true;
  bool deterministic = true;
};

ParityStats check_outputs(const std::vector<uint16_t>& base_bf,
                          const std::vector<uint16_t>& head_bf,
                          const std::vector<uint16_t>& head_bf2,
                          const std::vector<float>& ref_f32,
                          uint32_t out_offset) {
  ParityStats st;
  st.total = ref_f32.size();
  for (size_t i = 0; i < ref_f32.size(); ++i) {
    uint16_t b = base_bf[out_offset + i];
    uint16_t h = head_bf[out_offset + i];
    uint16_t h2 = head_bf2[out_offset + i];
    if (h != h2) st.deterministic = false;
    float fb = bf16_to_f32(b);
    float fh = bf16_to_f32(h);
    if (!std::isfinite(fh)) st.all_finite = false;
    st.max_abs_base_vs_ref = std::max(st.max_abs_base_vs_ref, std::abs(double(fb) - double(ref_f32[i])));
    st.max_abs_head_vs_ref = std::max(st.max_abs_head_vs_ref, std::abs(double(fh) - double(ref_f32[i])));
    st.max_abs_head_vs_base = std::max(st.max_abs_head_vs_base, std::abs(double(fh) - double(fb)));
    if (b != h) {
      st.diff_count++;
      // Signed-magnitude BF16 ULP distance
      auto to_ord = [](uint16_t x) -> int32_t {
        return (x & 0x8000u) ? -int32_t(x & 0x7fffu) : int32_t(x);
      };
      int ulp = std::abs(to_ord(h) - to_ord(b));
      st.max_bf16_ulp = std::max(st.max_bf16_ulp, ulp);
    }
  }
  return st;
}

double kv_bytes_per_dispatch(const CaseSpec& cs, bool online_repeats) {
  // Minimum KV bytes read per dispatch:
  // K_q + V_q + K_s + K_b + V_s + V_b
  uint32_t per_word = 32u / cs.bits;
  double bytes_per_key =
      2.0 * (double(cs.head_dim / per_word) * 4.0 +
             2.0 * double(cs.head_dim / cs.group_size) * 2.0);
  double heads_mult = online_repeats ? double(cs.heads) : double(cs.kv_heads);
  return bytes_per_key * double(cs.k_len) * heads_mult * double(cs.q_len);
}

MaskKind parse_mask(const std::string& s) {
  if (s == "none") return MaskKind::None;
  if (s == "bcast") return MaskKind::Bcast;
  if (s == "perhead") return MaskKind::PerHead;
  if (s == "causal") return MaskKind::Causal;
  if (s == "middle") return MaskKind::MiddleChunkMasked;
  if (s == "all") return MaskKind::AllMasked;
  if (s == "qsa") return MaskKind::QsaSparse;
  std::fprintf(stderr, "Unknown mask kind: %s\n", s.c_str());
  std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "split";
  std::string device_filter;
  std::string base_spv;
  std::string head_spv;
  std::string p2_spv;
  std::string stage64_spv;
  uint32_t bits = 4;
  uint32_t head_dim = 128;
  uint32_t group_size = 64;
  uint32_t heads = 32;
  uint32_t kv_heads = 8;
  uint32_t q_len = 1;
  uint32_t k_len = 4096;
  MaskKind mask = MaskKind::None;
  SinksKind sinks = SinksKind::None;
  int cycles = 7;
  int reps = 32;
  int warmup = 4;
  bool parity_suite = false;
  bool include_p2 = true;
  bool require_bit_exact = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", name);
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--mode") mode = need("--mode");
    else if (a == "--device") device_filter = need("--device");
    else if (a == "--base") base_spv = need("--base");
    else if (a == "--head") head_spv = need("--head");
    else if (a == "--p2") p2_spv = need("--p2");
    else if (a == "--stage64") stage64_spv = need("--stage64");
    else if (a == "--bits") bits = uint32_t(std::stoul(need("--bits")));
    else if (a == "--hd") head_dim = uint32_t(std::stoul(need("--hd")));
    else if (a == "--gs") group_size = uint32_t(std::stoul(need("--gs")));
    else if (a == "--heads") heads = uint32_t(std::stoul(need("--heads")));
    else if (a == "--kv-heads") kv_heads = uint32_t(std::stoul(need("--kv-heads")));
    else if (a == "--q-len") q_len = uint32_t(std::stoul(need("--q-len")));
    else if (a == "--k-len") k_len = uint32_t(std::stoul(need("--k-len")));
    else if (a == "--mask") mask = parse_mask(need("--mask"));
    else if (a == "--sinks") {
      std::string v = need("--sinks");
      sinks = (v == "1d") ? SinksKind::Sinks1D : (v == "2d") ? SinksKind::Sinks2D : SinksKind::None;
    }
    else if (a == "--cycles") cycles = std::stoi(need("--cycles"));
    else if (a == "--reps") reps = std::stoi(need("--reps"));
    else if (a == "--warmup") warmup = std::stoi(need("--warmup"));
    else if (a == "--parity-suite") parity_suite = true;
    else if (a == "--p1-only") include_p2 = false;
    else if (a == "--bit-exact") require_bit_exact = true;
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 1;
    }
  }

  if (base_spv.empty() || head_spv.empty()) {
    std::fprintf(stderr, "Usage: %s --mode split|online --base <spv> --head <spv> [--p2 <spv>] ...\n", argv[0]);
    return 1;
  }

  VkCtx ctx;
  ctx.init(device_filter);

  if (mode == "split") {
    if (p2_spv.empty()) {
      std::fprintf(stderr, "--p2 <spv> required in split mode\n");
      return 1;
    }
    PipelineObj pipe_base, pipe_head, pipe_p2, pipe_s64;
    pipe_base.create(ctx, base_spv, 9, true);
    pipe_head.create(ctx, head_spv, 9, true);
    pipe_p2.create(ctx, p2_spv, 4, true);
    bool has_s64 = !stage64_spv.empty();
    if (has_s64) {
      pipe_s64.create(ctx, stage64_spv, 9, true);
    }

    if (parity_suite) {
      uint32_t rep = heads / kv_heads;
      std::vector<CaseSpec> cases;
      auto add = [&](const char* nm, uint32_t ql, uint32_t kl, uint32_t cap, uint32_t st,
                     uint32_t gs, MaskKind mk, SinksKind sk, uint64_t sd) {
        CaseSpec c;
        c.name = nm;
        c.bits = bits;
        c.head_dim = head_dim;
        c.group_size = gs;
        c.heads = heads;
        c.kv_heads = kv_heads;
        c.q_len = ql;
        c.k_len = kl;
        c.kv_cap = cap;
        c.kv_start = st;
        c.mask = mk;
        c.sinks = sk;
        c.seed = sd;
        cases.push_back(c);
      };
      add("k1_plain", 1, 1, 0, 0, group_size, MaskKind::None, SinksKind::None, 101);
      add("k17_plain", 1, 17, 0, 0, group_size, MaskKind::None, SinksKind::Sinks1D, 102);
      add("k31_plain", 1, 31, 0, 0, group_size, MaskKind::None, SinksKind::None, 103);
      add("k32_plain", 1, 32, 0, 0, group_size, MaskKind::None, SinksKind::None, 104);
      add("k33_plain", 1, 33, 0, 0, group_size, MaskKind::Bcast, SinksKind::Sinks1D, 105);
      add("k63_sliced", 1, 63, 128, 19, group_size, MaskKind::Bcast, SinksKind::None, 106);
      add("k64_plain", 1, 64, 0, 0, group_size, MaskKind::None, SinksKind::None, 107);
      add("k65_q2_bcast", 2, 65, 112, 7, group_size, MaskKind::Bcast, SinksKind::Sinks2D, 108);
      add("k127_perhead", 1, 127, 0, 0, group_size, MaskKind::PerHead, SinksKind::Sinks1D, 109);
      add("k128_allmasked_sink", 1, 128, 0, 0, group_size, MaskKind::AllMasked, SinksKind::Sinks1D, 110);
      add("k128_allmasked_nosink", 1, 128, 0, 0, group_size, MaskKind::AllMasked, SinksKind::None, 111);
      add("k129_plain", 1, 129, 0, 0, group_size, MaskKind::None, SinksKind::None, 112);
      add("k257_q4_causal_2dsink", 4, 257, 320, 11, group_size, MaskKind::Causal, SinksKind::Sinks2D, 113);
      add("k257_q8_qsa_2dsink", 8, 257, 320, 5, group_size, MaskKind::QsaSparse, SinksKind::Sinks2D, 114);
      add("k384_midmasked_sink", 1, 384, 0, 0, group_size, MaskKind::MiddleChunkMasked, SinksKind::Sinks1D, 115);
      add("k513_q4_perhead_2dsink", 4, 513, 0, 0, group_size, MaskKind::PerHead, SinksKind::Sinks2D, 116);
      add("k1025_sliced_plain", 1, 1025, 1152, 23, group_size, MaskKind::None, SinksKind::Sinks1D, 117);
      if (bits == 8) {
        add("k260_gs32_perhead", 2, 260, 0, 0, 32, MaskKind::PerHead, SinksKind::Sinks2D, 118);
      }

      int passed = 0;
      for (const auto& cs : cases) {
        auto hd = build_case(cs, true);
        Buf bq, bkq, bks, bkb, bvq, bvs, bvb, bmask, bsinks, bscratch, bout;
        upload_device_local(ctx, bq, hd.q_bf16.data(), hd.q_bf16.size() * 2);
        upload_device_local(ctx, bkq, hd.kq.data(), hd.kq.size() * 4);
        upload_device_local(ctx, bks, hd.ks.data(), hd.ks.size() * 2);
        upload_device_local(ctx, bkb, hd.kb.data(), hd.kb.size() * 2);
        upload_device_local(ctx, bvq, hd.vq.data(), hd.vq.size() * 4);
        upload_device_local(ctx, bvs, hd.vs.data(), hd.vs.size() * 2);
        upload_device_local(ctx, bvb, hd.vb.data(), hd.vb.size() * 2);
        upload_device_local(ctx, bmask, hd.mask_bf16.data(), hd.mask_bf16.size() * 2);
        upload_device_local(ctx, bsinks, hd.sinks_bf16.data(), hd.sinks_bf16.size() * 2);
        bscratch.create(ctx, size_t(hd.scratch_floats) * 4,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        bout.create(ctx, size_t(hd.out_elems) * 2,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        std::vector<VkBuffer> b1 = {bq.buf, bkq.buf, bks.buf, bkb.buf, bvq.buf,
                                    bvs.buf, bvb.buf, bscratch.buf, bmask.buf};
        std::vector<VkBuffer> b2 = {bscratch.buf, bout.buf, bsinks.buf, bscratch.buf};
        pipe_base.bind_buffers(b1);
        pipe_head.bind_buffers(b1);
        pipe_p2.bind_buffers(b2);

        std::vector<uint16_t> out_base(hd.out_elems), out_head(hd.out_elems), out_head2(hd.out_elems);
        run_timed_split(ctx, pipe_base, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
        download_device_local(ctx, bout, out_base.data(), out_base.size() * 2);
        run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
        download_device_local(ctx, bout, out_head.data(), out_head.size() * 2);
        run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
        download_device_local(ctx, bout, out_head2.data(), out_head2.size() * 2);

        auto st = check_outputs(out_base, out_head, out_head2, hd.ref_f32, hd.p2.output_offset);
        bool s64_ok = true;
        if (has_s64) {
          pipe_s64.bind_buffers(b1);
          std::vector<uint16_t> out_s64(hd.out_elems);
          run_timed_split(ctx, pipe_s64, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
          download_device_local(ctx, bout, out_s64.data(), out_s64.size() * 2);
          for (size_t i = hd.p2.output_offset; i < hd.out_elems; ++i) {
            if (out_s64[i] != out_head[i]) {
              s64_ok = false;
              break;
            }
          }
        }

        double max_ref = 0.0;
        for (float v : hd.ref_f32) max_ref = std::max(max_ref, std::abs(double(v)));
        double bf16_step = max_ref * (1.0 / 256.0);
        double tol = std::max(st.max_abs_base_vs_ref + 2.0 * bf16_step + 1e-6,
                              3.0 * bf16_step + 1e-5);
        bool ok = st.all_finite && st.deterministic && s64_ok &&
                  (st.max_abs_head_vs_ref <= tol) &&
                  (!require_bit_exact || st.diff_count == 0);
        std::printf(
            "PARITY %-24s q%u hd%u r%u gs%u | base_ref=%.3e head_ref=%.3e head_base=%.3e ulp=%d diff=%zu/%zu det=%d%s | %s\n",
            cs.name.c_str(), bits, head_dim, rep, cs.group_size,
            st.max_abs_base_vs_ref, st.max_abs_head_vs_ref, st.max_abs_head_vs_base,
            st.max_bf16_ulp, st.diff_count, st.total, st.deterministic ? 1 : 0,
            has_s64 ? (s64_ok ? " s64=EXACT" : " s64=DIFF") : "",
            ok ? "PASS" : "FAIL");
        if (!ok) {
          std::fprintf(stderr, "PARITY FAILURE on %s (tol=%.3e)\n", cs.name.c_str(), tol);
          return 2;
        }
        passed++;
      }
      std::printf("PARITY_SUITE_OK: %d/%zu passed\n", passed, cases.size());
      return 0;
    }

    // Single case: parity check + matched ABBA benchmark.
    CaseSpec cs;
    cs.name = "abba";
    cs.bits = bits;
    cs.head_dim = head_dim;
    cs.group_size = group_size;
    cs.heads = heads;
    cs.kv_heads = kv_heads;
    cs.q_len = q_len;
    cs.k_len = k_len;
    cs.mask = mask;
    cs.sinks = sinks;

    bool do_ref = (uint64_t(cs.k_len) * cs.heads * cs.q_len * cs.head_dim <= (1ULL << 26));
    auto hd = build_case(cs, do_ref);

    Buf bq, bkq, bks, bkb, bvq, bvs, bvb, bmask, bsinks, bscratch, bout;
    upload_device_local(ctx, bq, hd.q_bf16.data(), hd.q_bf16.size() * 2);
    upload_device_local(ctx, bkq, hd.kq.data(), hd.kq.size() * 4);
    upload_device_local(ctx, bks, hd.ks.data(), hd.ks.size() * 2);
    upload_device_local(ctx, bkb, hd.kb.data(), hd.kb.size() * 2);
    upload_device_local(ctx, bvq, hd.vq.data(), hd.vq.size() * 4);
    upload_device_local(ctx, bvs, hd.vs.data(), hd.vs.size() * 2);
    upload_device_local(ctx, bvb, hd.vb.data(), hd.vb.size() * 2);
    upload_device_local(ctx, bmask, hd.mask_bf16.data(), hd.mask_bf16.size() * 2);
    upload_device_local(ctx, bsinks, hd.sinks_bf16.data(), hd.sinks_bf16.size() * 2);
    bscratch.create(ctx, size_t(hd.scratch_floats) * 4,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    bout.create(ctx, size_t(hd.out_elems) * 2,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    std::vector<VkBuffer> b1 = {bq.buf, bkq.buf, bks.buf, bkb.buf, bvq.buf,
                                bvs.buf, bvb.buf, bscratch.buf, bmask.buf};
    std::vector<VkBuffer> b2 = {bscratch.buf, bout.buf, bsinks.buf, bscratch.buf};
    pipe_base.bind_buffers(b1);
    pipe_head.bind_buffers(b1);
    pipe_p2.bind_buffers(b2);

    // Pre-timing exact parity check
    std::vector<uint16_t> out_base(hd.out_elems), out_head(hd.out_elems), out_head2(hd.out_elems);
    run_timed_split(ctx, pipe_base, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
    download_device_local(ctx, bout, out_base.data(), out_base.size() * 2);
    run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
    download_device_local(ctx, bout, out_head.data(), out_head.size() * 2);
    run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 1, true);
    download_device_local(ctx, bout, out_head2.data(), out_head2.size() * 2);

    size_t diffs = 0;
    int max_ulp = 0;
    double max_abs_hb = 0.0;
    bool det = true, fin = true;
    for (size_t i = hd.p2.output_offset; i < hd.out_elems; ++i) {
      if (out_head[i] != out_head2[i]) det = false;
      float fb = bf16_to_f32(out_base[i]);
      float fh = bf16_to_f32(out_head[i]);
      if (!std::isfinite(fh)) fin = false;
      max_abs_hb = std::max(max_abs_hb, std::abs(double(fh) - double(fb)));
      if (out_base[i] != out_head[i]) {
        diffs++;
        auto to_ord = [](uint16_t x) -> int32_t {
          return (x & 0x8000u) ? -int32_t(x & 0x7fffu) : int32_t(x);
        };
        max_ulp = std::max(max_ulp, std::abs(to_ord(out_head[i]) - to_ord(out_base[i])));
      }
    }
    if (!fin || !det || max_abs_hb > 2e-3 || (require_bit_exact && diffs > 0)) {
      std::fprintf(stderr, "PRE-BENCH PARITY FAIL: fin=%d det=%d max_ulp=%d diffs=%zu max_abs=%.3e\n",
                   fin ? 1 : 0, det ? 1 : 0, max_ulp, diffs, max_abs_hb);
      return 2;
    }

    // Warmup
    for (int w = 0; w < warmup; ++w) {
      run_timed_split(ctx, pipe_base, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 4, include_p2);
      run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, 4, include_p2);
    }

    // Matched ABBA cycles
    std::vector<double> a_samples, b_samples, pair_ratios;
    for (int c = 0; c < cycles; ++c) {
      double a1 = run_timed_split(ctx, pipe_base, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, reps, include_p2);
      double b1t = run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, reps, include_p2);
      double b2t = run_timed_split(ctx, pipe_head, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, reps, include_p2);
      double a2 = run_timed_split(ctx, pipe_base, &pipe_p2, hd.p1, hd.p2, hd.nblocks, cs.kv_heads, cs.heads, cs.q_len, reps, include_p2);
      a_samples.push_back(a1);
      a_samples.push_back(a2);
      b_samples.push_back(b1t);
      b_samples.push_back(b2t);
      pair_ratios.push_back((a1 + a2) / (b1t + b2t));
    }

    double med_a = median_of(a_samples);
    double med_b = median_of(b_samples);
    double log_sum = 0.0;
    for (double r : pair_ratios) log_sum += std::log(r);
    double pair_geo = std::exp(log_sum / double(pair_ratios.size()));
    double kv_bytes = kv_bytes_per_dispatch(cs, false);
    double bw_a = kv_bytes / (med_a * 1e-6) / 1e9;
    double bw_b = kv_bytes / (med_b * 1e-6) / 1e9;

    std::printf(
        "ABBA split q%u hd%u r%u H=%u/%u L=%u K=%u %s | base=%.2fus (%.1f GB/s) head=%.2fus (%.1f GB/s) | med_ratio=%.3fx pair_geo=%.3fx | max_ulp=%d diff=%zu/%zu det=1\n",
        bits, head_dim, heads / kv_heads, heads, kv_heads, q_len, k_len,
        include_p2 ? "P1+P2" : "P1", med_a, bw_a, med_b, bw_b, med_a / med_b,
        pair_geo, max_ulp, diffs, size_t(cs.heads) * cs.q_len * cs.head_dim);
    return 0;
  }

  // Online single-dispatch mode
  PipelineObj pipe_base, pipe_head;
  pipe_base.create(ctx, base_spv, 10, true);
  pipe_head.create(ctx, head_spv, 10, true);

  if (parity_suite) {
    std::vector<CaseSpec> cases;
    auto add = [&](const char* nm, uint32_t h, uint32_t kvh, uint32_t kl, uint32_t cap,
                   uint32_t st, uint32_t gs, MaskKind mk, SinksKind sk, uint64_t sd) {
      CaseSpec c;
      c.name = nm;
      c.bits = bits;
      c.head_dim = 128;
      c.group_size = gs;
      c.heads = h;
      c.kv_heads = kvh;
      c.q_len = 1;
      c.k_len = kl;
      c.kv_cap = cap;
      c.kv_start = st;
      c.mask = mk;
      c.sinks = sk;
      c.seed = sd;
      cases.push_back(c);
    };
    add("k1_plain", 8, 8, 1, 0, 0, group_size, MaskKind::None, SinksKind::None, 201);
    add("k17_plain", 16, 4, 17, 0, 0, group_size, MaskKind::None, SinksKind::Sinks1D, 202);
    add("k31_plain", 32, 8, 31, 0, 0, group_size, MaskKind::None, SinksKind::None, 203);
    add("k32_plain", 32, 8, 32, 0, 0, group_size, MaskKind::None, SinksKind::None, 204);
    add("k33_bcast", 32, 8, 33, 0, 0, group_size, MaskKind::Bcast, SinksKind::Sinks1D, 205);
    add("k64_plain", 32, 8, 64, 0, 0, group_size, MaskKind::None, SinksKind::None, 206);
    add("k127_sliced", 24, 3, 127, 192, 13, group_size, MaskKind::Bcast, SinksKind::Sinks1D, 207);
    add("k128_perhead", 24, 3, 128, 0, 0, group_size, MaskKind::PerHead, SinksKind::Sinks1D, 208);
    add("k129_plain", 32, 8, 129, 0, 0, group_size, MaskKind::None, SinksKind::None, 209);
    add("k257_perhead_sink", 32, 8, 257, 320, 17, group_size, MaskKind::PerHead, SinksKind::Sinks1D, 210);
    add("k512_plain", 32, 8, 512, 0, 0, group_size, MaskKind::None, SinksKind::None, 211);
    add("k768_midmask_sink", 24, 3, 768, 0, 0, group_size, MaskKind::MiddleChunkMasked, SinksKind::Sinks1D, 212);
    add("k1023_bcast_sink", 32, 8, 1023, 0, 0, group_size, MaskKind::Bcast, SinksKind::Sinks1D, 213);
    add("k128_allmasked_sink", 8, 2, 128, 0, 0, group_size, MaskKind::AllMasked, SinksKind::Sinks1D, 214);
    if (bits == 8) {
      add("k513_gs32_perhead", 24, 3, 513, 0, 0, 32, MaskKind::PerHead, SinksKind::Sinks1D, 215);
    }

    int passed = 0;
    for (const auto& cs : cases) {
      auto hd = build_case(cs, true);
      Buf bq, bkq, bks, bkb, bvq, bvs, bvb, bout, bmask, bsinks;
      upload_device_local(ctx, bq, hd.q_bf16.data(), hd.q_bf16.size() * 2);
      upload_device_local(ctx, bkq, hd.kq.data(), hd.kq.size() * 4);
      upload_device_local(ctx, bks, hd.ks.data(), hd.ks.size() * 2);
      upload_device_local(ctx, bkb, hd.kb.data(), hd.kb.size() * 2);
      upload_device_local(ctx, bvq, hd.vq.data(), hd.vq.size() * 4);
      upload_device_local(ctx, bvs, hd.vs.data(), hd.vs.size() * 2);
      upload_device_local(ctx, bvb, hd.vb.data(), hd.vb.size() * 2);
      bout.create(ctx, size_t(hd.out_elems) * 2,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      upload_device_local(ctx, bmask, hd.mask_bf16.data(), hd.mask_bf16.size() * 2);
      upload_device_local(ctx, bsinks, hd.sinks_bf16.data(), hd.sinks_bf16.size() * 2);

      std::vector<VkBuffer> bufs = {bq.buf, bkq.buf, bks.buf, bkb.buf, bvq.buf,
                                    bvs.buf, bvb.buf, bout.buf, bmask.buf, bsinks.buf};
      pipe_base.bind_buffers(bufs);
      pipe_head.bind_buffers(bufs);

      std::vector<uint16_t> out_base(hd.out_elems), out_head(hd.out_elems), out_head2(hd.out_elems);
      run_timed_online(ctx, pipe_base, hd.ponline, cs.heads, 1);
      download_device_local(ctx, bout, out_base.data(), out_base.size() * 2);
      run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, 1);
      download_device_local(ctx, bout, out_head.data(), out_head.size() * 2);
      run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, 1);
      download_device_local(ctx, bout, out_head2.data(), out_head2.size() * 2);

      auto st = check_outputs(out_base, out_head, out_head2, hd.ref_f32, hd.ponline.output_offset);
      double max_ref = 0.0;
      for (float v : hd.ref_f32) max_ref = std::max(max_ref, std::abs(double(v)));
      double bf16_step = max_ref * (1.0 / 256.0);
      double tol = std::max(st.max_abs_base_vs_ref + 2.0 * bf16_step + 1e-6,
                            3.0 * bf16_step + 1e-5);
      bool ok = st.all_finite && st.deterministic &&
                (st.max_abs_head_vs_ref <= tol) &&
                (!require_bit_exact || st.diff_count == 0);
      std::printf(
          "PARITY_ONLINE %-22s q%u gs%u | base_ref=%.3e head_ref=%.3e head_base=%.3e ulp=%d diff=%zu/%zu det=%d | %s\n",
          cs.name.c_str(), bits, cs.group_size,
          st.max_abs_base_vs_ref, st.max_abs_head_vs_ref, st.max_abs_head_vs_base,
          st.max_bf16_ulp, st.diff_count, st.total, st.deterministic ? 1 : 0,
          ok ? "PASS" : "FAIL");
      if (!ok) {
        std::fprintf(stderr, "ONLINE PARITY FAILURE on %s (tol=%.3e)\n", cs.name.c_str(), tol);
        return 2;
      }
      passed++;
    }
    std::printf("ONLINE_PARITY_SUITE_OK: %d/%zu passed\n", passed, cases.size());
    return 0;
  }

  CaseSpec cs;
  cs.name = "online_abba";
  cs.bits = bits;
  cs.head_dim = 128;
  cs.group_size = group_size;
  cs.heads = heads;
  cs.kv_heads = kv_heads;
  cs.q_len = 1;
  cs.k_len = k_len;
  cs.mask = mask;
  cs.sinks = sinks;
  auto hd = build_case(cs, false);

  Buf bq, bkq, bks, bkb, bvq, bvs, bvb, bout, bmask, bsinks;
  upload_device_local(ctx, bq, hd.q_bf16.data(), hd.q_bf16.size() * 2);
  upload_device_local(ctx, bkq, hd.kq.data(), hd.kq.size() * 4);
  upload_device_local(ctx, bks, hd.ks.data(), hd.ks.size() * 2);
  upload_device_local(ctx, bkb, hd.kb.data(), hd.kb.size() * 2);
  upload_device_local(ctx, bvq, hd.vq.data(), hd.vq.size() * 4);
  upload_device_local(ctx, bvs, hd.vs.data(), hd.vs.size() * 2);
  upload_device_local(ctx, bvb, hd.vb.data(), hd.vb.size() * 2);
  bout.create(ctx, size_t(hd.out_elems) * 2,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  upload_device_local(ctx, bmask, hd.mask_bf16.data(), hd.mask_bf16.size() * 2);
  upload_device_local(ctx, bsinks, hd.sinks_bf16.data(), hd.sinks_bf16.size() * 2);

  std::vector<VkBuffer> bufs = {bq.buf, bkq.buf, bks.buf, bkb.buf, bvq.buf,
                                bvs.buf, bvb.buf, bout.buf, bmask.buf, bsinks.buf};
  pipe_base.bind_buffers(bufs);
  pipe_head.bind_buffers(bufs);

  std::vector<uint16_t> out_base(hd.out_elems), out_head(hd.out_elems), out_head2(hd.out_elems);
  run_timed_online(ctx, pipe_base, hd.ponline, cs.heads, 1);
  download_device_local(ctx, bout, out_base.data(), out_base.size() * 2);
  run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, 1);
  download_device_local(ctx, bout, out_head.data(), out_head.size() * 2);
  run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, 1);
  download_device_local(ctx, bout, out_head2.data(), out_head2.size() * 2);

  size_t diffs = 0;
  int max_ulp = 0;
  double max_abs_hb = 0.0;
  bool det = true, fin = true;
  for (size_t i = hd.ponline.output_offset; i < hd.out_elems; ++i) {
    if (out_head[i] != out_head2[i]) det = false;
    float fb = bf16_to_f32(out_base[i]);
    float fh = bf16_to_f32(out_head[i]);
    if (!std::isfinite(fh)) fin = false;
    max_abs_hb = std::max(max_abs_hb, std::abs(double(fh) - double(fb)));
    if (out_base[i] != out_head[i]) {
      diffs++;
      auto to_ord = [](uint16_t x) -> int32_t {
        return (x & 0x8000u) ? -int32_t(x & 0x7fffu) : int32_t(x);
      };
      max_ulp = std::max(max_ulp, std::abs(to_ord(out_head[i]) - to_ord(out_base[i])));
    }
  }
  if (!fin || !det || max_abs_hb > 2e-3 || (require_bit_exact && diffs > 0)) {
    std::fprintf(stderr, "ONLINE PRE-BENCH PARITY FAIL: fin=%d det=%d max_ulp=%d diffs=%zu max_abs=%.3e\n",
                 fin ? 1 : 0, det ? 1 : 0, max_ulp, diffs, max_abs_hb);
    return 2;
  }

  for (int w = 0; w < warmup; ++w) {
    run_timed_online(ctx, pipe_base, hd.ponline, cs.heads, 4);
    run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, 4);
  }
  std::vector<double> a_samples, b_samples, pair_ratios;
  for (int c = 0; c < cycles; ++c) {
    double a1 = run_timed_online(ctx, pipe_base, hd.ponline, cs.heads, reps);
    double b1t = run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, reps);
    double b2t = run_timed_online(ctx, pipe_head, hd.ponline, cs.heads, reps);
    double a2 = run_timed_online(ctx, pipe_base, hd.ponline, cs.heads, reps);
    a_samples.push_back(a1);
    a_samples.push_back(a2);
    b_samples.push_back(b1t);
    b_samples.push_back(b2t);
    pair_ratios.push_back((a1 + a2) / (b1t + b2t));
  }
  double med_a = median_of(a_samples);
  double med_b = median_of(b_samples);
  double log_sum = 0.0;
  for (double r : pair_ratios) log_sum += std::log(r);
  double pair_geo = std::exp(log_sum / double(pair_ratios.size()));
  double kv_bytes = kv_bytes_per_dispatch(cs, true);
  double bw_a = kv_bytes / (med_a * 1e-6) / 1e9;
  double bw_b = kv_bytes / (med_b * 1e-6) / 1e9;
  std::printf(
      "ABBA online q%u hd128 H=%u/%u K=%u | base=%.2fus (%.1f GB/s) head=%.2fus (%.1f GB/s) | med_ratio=%.3fx pair_geo=%.3fx | max_ulp=%d diff=%zu/%zu det=1\n",
      bits, heads, kv_heads, k_len, med_a, bw_a, med_b, bw_b, med_a / med_b,
      pair_geo, max_ulp, diffs, size_t(cs.heads) * 128u);
  return 0;
}
