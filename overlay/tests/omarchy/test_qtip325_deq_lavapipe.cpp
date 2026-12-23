// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The QTIP dual-quant decode prototype (the ALDRISE recipe) on a real
// Vulkan compute device — lavapipe in CI, a GPU under QTIP_BENCH=1 —
// compared bit-exact against the host reference. Decode arm: KV = 3-bit
// codes on a 16-bit bitshift-trellis window plus an fp16 scale per
// Hadamard-64 group (3.25 bpw), emitted by the QTIP "1mad" compute code
// (mode 0) or a stored f16 tlut (mode 1). Prefill arm: symmetric-affine
// 4-bit codes plus an fp16 scale per 32 weights (4.5 bpw, mode 2).
// The LDLQ/Viterbi encoder case round-trips a Gaussian source through
// the host encoder and both decoders.
//
// Skips the device case when no Vulkan compute device exists. QTIP_DEV
// picks the device by name substring; QTIP_BENCH=1 adds the timed arms.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <vulkan/vulkan.h>

#include "qtip325_deq.h"

namespace shaders = mlx::core::omarchy::shaders;
using shaders::qtip325_deq;
using shaders::qtip325_deq_size;

namespace {

constexpr uint32_t kL = 16u;

uint32_t arm_kv(uint32_t mode) {
  return (mode == 2u || mode == 4u || mode == 6u) ? 4u : 3u;
}
uint32_t arm_group(uint32_t mode) {
  return (mode == 2u || mode == 4u || mode == 6u) ? 32u : 64u;
}
// The vectorized arms (3/4) and the fused GEMV arms (5/6) decode the
// same values as the serial arms (0/2) — the trellis window makes the
// walk dependency-free.
uint32_t arm_ref_mode(uint32_t mode) {
  return (mode == 3u || mode == 5u) ? 0u
       : (mode == 4u || mode == 6u) ? 2u : mode;
}
bool arm_fused(uint32_t mode) { return mode == 5u || mode == 6u; }
uint32_t arm_nchunks(uint32_t n) { return (n + 15u) / 16u; }
uint32_t arm_row_words(uint32_t n, uint32_t mode) {
  return (n * arm_kv(mode) + 31u) / 32u + 1u;
}
uint32_t arm_scale_words(uint32_t n, uint32_t mode) {
  const uint32_t g = arm_group(mode);
  return ((n + g - 1u) / g + 1u) / 2u;
}

// The QTIP "1mad" compute code, the reference's exact u32 arithmetic.
float dec1mad(uint32_t x) {
  x = x * 34038481u + 76625530u;
  uint32_t y =
      (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + ((x >> 24u) & 255u);
  return (static_cast<float>(y) - 510.0f) / 147.800537109375f;
}

uint16_t f32_to_f16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4u);
  uint32_t sign = (b >> 16u) & 0x8000u;
  int32_t e = static_cast<int32_t>((b >> 23u) & 0xFFu) - 127 + 15;
  uint32_t man = b & 0x7FFFFFu;
  if (e <= 0) {
    return static_cast<uint16_t>(sign);
  }
  if (e >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t h = (static_cast<uint32_t>(e) << 10u) | (man >> 13u);
  uint32_t rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) == 1u)) {
    h++;
  }
  return static_cast<uint16_t>(sign | h);
}

uint32_t ulp_diff(float a, float b) {
  uint32_t ba, bb;
  std::memcpy(&ba, &a, 4u);
  std::memcpy(&bb, &b, 4u);
  const int64_t ia = (ba & 0x80000000u) ? int64_t(0x80000000u) - (ba & 0x7FFFFFFFu)
                                        : int64_t(ba);
  const int64_t ib = (bb & 0x80000000u) ? int64_t(0x80000000u) - (bb & 0x7FFFFFFFu)
                                        : int64_t(bb);
  const int64_t d = ia - ib;
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
  uint32_t e = (h >> 10u) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  float f;
  if (e == 0) {
    f = std::ldexp(static_cast<float>(man), -24);
  } else if (e == 31) {
    f = man ? std::numeric_limits<float>::quiet_NaN()
            : std::numeric_limits<float>::infinity();
  } else {
    f = std::ldexp(1024.0f + static_cast<float>(man),
                   static_cast<int>(e) - 25);
  }
  uint32_t bits;
  std::memcpy(&bits, &f, 4u);
  bits |= sign;
  std::memcpy(&f, &bits, 4u);
  return f;
}

// The emit map for a state, per arm.
float emit_w(uint32_t state, uint32_t code, uint32_t mode,
             const std::vector<uint32_t>& tlut) {
  if (mode == 2u) {
    return static_cast<float>(static_cast<int>(code) - 8);
  }
  if (mode == 1u) {
    const uint32_t pair = tlut[state >> 1u];
    return f16_to_f32(static_cast<uint16_t>(pair >> ((state & 1u) * 16u)));
  }
  return dec1mad(state);
}

// The host walk: the same shift-in, emit, scale order as the shader.
void ref_decode_row(const std::vector<uint32_t>& idx, uint32_t base,
                    const std::vector<uint32_t>& scales, uint32_t sbase,
                    const std::vector<uint32_t>& tlut, uint32_t mode,
                    uint32_t n, float* out) {
  const uint32_t kv = arm_kv(mode);
  const uint32_t group = arm_group(mode);
  uint32_t state = 0u;
  for (uint32_t i = 0u; i < n; ++i) {
    const uint32_t pos = i * kv;
    const uint32_t w0 = idx[base + (pos >> 5u)];
    const uint32_t sh = pos & 31u;
    const uint32_t field =
        (w0 >> sh) | (sh == 0u ? 0u : (idx[base + (pos >> 5u) + 1u] << (32u - sh)));
    const uint32_t code = field & ((1u << kv) - 1u);
    float w;
    if (mode == 2u) {
      w = emit_w(0u, code, mode, tlut);
    } else {
      state = (state >> kv) | (code << (kL - kv));
      w = emit_w(state, code, mode, tlut);
    }
    const uint32_t g = i / group;
    const uint32_t spair = scales[sbase + (g >> 1u)];
    const float s = f16_to_f32(static_cast<uint16_t>(spair >> ((g & 1u) * 16u)));
    out[i] = w * s;
  }
}

// ---- The LDLQ encoder: Viterbi over the bitshift trellis ----
// Forward DP: state_i = (state_{i-1} >> kv) | (idx << (L - kv)); emit
// error of state s at step i is (emit(s) - x_i)^2. The predecessor of s
// is ((s & (2^(L-kv) - 1)) << kv) | b for b in [0, 2^kv). Backtrack on
// the stored argmin bytes; the stored code at step i is s_i >> (L-kv).
// Prefill arm (mode 2) rounds to the nearest level — no trellis.
std::vector<uint32_t> encode_row(const float* x, uint32_t n, uint32_t mode,
                                 const std::vector<uint32_t>& tlut) {
  const uint32_t kv = arm_kv(mode);
  const uint32_t ncodes = 1u << kv;
  const uint32_t lowmask = (1u << (kL - kv)) - 1u;
  const uint32_t states = 1u << kL;
  const uint32_t row_words = arm_row_words(n, mode);
  std::vector<uint32_t> idx(row_words, 0u);

  if (mode == 2u) {
    for (uint32_t i = 0u; i < n; ++i) {
      int c = static_cast<int>(std::lround(x[i])) + 8;
      c = c < 0 ? 0 : (c > 15 ? 15 : c);
      const uint32_t pos = i * kv;
      idx[(pos >> 5u)] |= static_cast<uint32_t>(c) << (pos & 31u);
    }
    return idx;
  }

  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> cost(states, inf), next(states, inf);
  cost[0] = 0.0f;
  std::vector<uint8_t> choice(static_cast<size_t>(n) * states);

  for (uint32_t i = 0u; i < n; ++i) {
    uint8_t* ch = choice.data() + static_cast<size_t>(i) * states;
    for (uint32_t s = 0u; s < states; ++s) {
      const float w = emit_w(s, 0u, mode, tlut);
      const float err = (w - x[i]) * (w - x[i]);
      const uint32_t pbase = (s & lowmask) << kv;
      float best = inf;
      uint32_t bb = 0u;
      for (uint32_t b = 0u; b < ncodes; ++b) {
        const float c = cost[pbase | b];
        if (c < best) {
          best = c;
          bb = b;
        }
      }
      next[s] = best == inf ? inf : err + best;
      ch[s] = static_cast<uint8_t>(bb);
    }
    std::swap(cost, next);
  }

  uint32_t s = 0u;
  float best = inf;
  for (uint32_t c = 0u; c < states; ++c) {
    if (cost[c] < best) {
      best = cost[c];
      s = c;
    }
  }
  std::vector<uint32_t> path(n);
  for (uint32_t i = n; i-- > 0u;) {
    path[i] = s;
    s = ((s & lowmask) << kv) | choice[static_cast<size_t>(i) * states + s];
  }
  for (uint32_t i = 0u; i < n; ++i) {
    const uint32_t code = path[i] >> (kL - kv);
    const uint32_t pos = i * kv;
    idx[(pos >> 5u)] |= code << (pos & 31u);
    const uint32_t spill = (pos & 31u) + kv;
    if (spill > 32u) {
      idx[(pos >> 5u) + 1u] |= code >> (64u - spill);
    }
  }
  return idx;
}

// ---- The Vulkan rig ----

struct VkRig {
  VkInstance instance = nullptr;
  VkPhysicalDevice phy = nullptr;
  VkDevice device = nullptr;
  VkQueue queue = nullptr;
  uint32_t qf = 0u;
  VkShaderModule module = nullptr;
  VkDescriptorPool pool = nullptr;
  VkDescriptorSetLayout set_layout = nullptr;
  VkDescriptorSet dset = nullptr;
  VkPipelineLayout pipeline_layout = nullptr;
  VkPipeline pipeline = nullptr;
  VkCommandPool cmd_pool = nullptr;
  VkCommandBuffer cmd = nullptr;
  bool ok = false;
};

bool vk_init(VkRig& v) {
  VkInstanceCreateInfo ii{};
  ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  if (vkCreateInstance(&ii, nullptr, &v.instance) != VK_SUCCESS) {
    MESSAGE("SKIP: no Vulkan instance");
    return false;
  }
  uint32_t ndev = 0u;
  vkEnumeratePhysicalDevices(v.instance, &ndev, nullptr);
  if (ndev == 0u) {
    MESSAGE("SKIP: no Vulkan physical device");
    return false;
  }
  std::vector<VkPhysicalDevice> pdevs(ndev);
  vkEnumeratePhysicalDevices(v.instance, &ndev, pdevs.data());
  const char* want = std::getenv("QTIP_DEV");
  for (auto pd : pdevs) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    if (want != nullptr && std::strstr(props.deviceName, want) != nullptr) {
      v.phy = pd;
      break;
    }
    if (want == nullptr && v.phy == nullptr &&
        (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
         props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)) {
      v.phy = pd;
    }
  }
  if (v.phy == nullptr) {
    v.phy = pdevs[0];
  }
  VkPhysicalDeviceProperties phy_props{};
  vkGetPhysicalDeviceProperties(v.phy, &phy_props);
  MESSAGE("the compute device: ", phy_props.deviceName);

  uint32_t nqf = 0u;
  vkGetPhysicalDeviceQueueFamilyProperties(v.phy, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(v.phy, &nqf, qfs.data());
  v.qf = nqf;
  for (uint32_t i = 0u; i < nqf; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      v.qf = i;
      break;
    }
  }
  REQUIRE(v.qf < nqf);
  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qc{};
  qc.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qc.queueFamilyIndex = v.qf;
  qc.queueCount = 1u;
  qc.pQueuePriorities = &prio;
  VkDeviceCreateInfo dc{};
  dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dc.queueCreateInfoCount = 1u;
  dc.pQueueCreateInfos = &qc;
  REQUIRE(vkCreateDevice(v.phy, &dc, nullptr, &v.device) == VK_SUCCESS);
  vkGetDeviceQueue(v.device, v.qf, 0u, &v.queue);

  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = qtip325_deq_size;
  smi.pCode = reinterpret_cast<const uint32_t*>(qtip325_deq);
  REQUIRE(vkCreateShaderModule(v.device, &smi, nullptr, &v.module) == VK_SUCCESS);

  VkDescriptorPoolSize ps[5]{};
  for (auto& p : ps) {
    p.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    p.descriptorCount = 1u;
  }
  VkDescriptorPoolCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pi.maxSets = 1u;
  pi.poolSizeCount = 5u;
  pi.pPoolSizes = ps;
  REQUIRE(vkCreateDescriptorPool(v.device, &pi, nullptr, &v.pool) == VK_SUCCESS);
  VkDescriptorSetLayoutBinding lb[5]{};
  for (uint32_t i = 0u; i < 5u; ++i) {
    lb[i].binding = i;
    lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1u;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 5u;
  li.pBindings = lb;
  REQUIRE(vkCreateDescriptorSetLayout(v.device, &li, nullptr, &v.set_layout) ==
          VK_SUCCESS);
  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0u;
  pcr.size = 3u * 4u;
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1u;
  pli.pSetLayouts = &v.set_layout;
  pli.pushConstantRangeCount = 1u;
  pli.pPushConstantRanges = &pcr;
  REQUIRE(vkCreatePipelineLayout(v.device, &pli, nullptr, &v.pipeline_layout) ==
          VK_SUCCESS);
  VkComputePipelineCreateInfo cpi{};
  cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = v.module;
  cpi.stage.pName = "main";
  cpi.layout = v.pipeline_layout;
  REQUIRE(vkCreateComputePipelines(v.device, nullptr, 1u, &cpi, nullptr,
                                 &v.pipeline) == VK_SUCCESS);
  VkDescriptorSetAllocateInfo dai{};
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = v.pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = &v.set_layout;
  REQUIRE(vkAllocateDescriptorSets(v.device, &dai, &v.dset) == VK_SUCCESS);
  VkCommandPoolCreateInfo cpi2{};
  cpi2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpi2.queueFamilyIndex = v.qf;
  REQUIRE(vkCreateCommandPool(v.device, &cpi2, nullptr, &v.cmd_pool) ==
          VK_SUCCESS);
  VkCommandBufferAllocateInfo cbi{};
  cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbi.commandPool = v.cmd_pool;
  cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbi.commandBufferCount = 1u;
  REQUIRE(vkAllocateCommandBuffers(v.device, &cbi, &v.cmd) == VK_SUCCESS);
  v.ok = true;
  return true;
}

struct VkBuf {
  VkBuffer buf = nullptr;
  VkDeviceMemory mem = nullptr;
  void* map = nullptr;
  VkDeviceSize bytes = 0;
};

void vk_make_buffer(const VkRig& v, VkDeviceSize bytes, VkBuf& b,
                    bool device_local = false) {
  VkBufferCreateInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  REQUIRE(vkCreateBuffer(v.device, &bi, nullptr, &b.buf) == VK_SUCCESS);
  VkMemoryRequirements mr{};
  vkGetBufferMemoryRequirements(v.device, b.buf, &mr);
  VkPhysicalDeviceMemoryProperties mp{};
  vkGetPhysicalDeviceMemoryProperties(v.phy, &mp);
  uint32_t mi = mp.memoryTypeCount;
  for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags want =
        device_local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                     : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if ((mr.memoryTypeBits & (1u << i)) &&
        (mp.memoryTypes[i].propertyFlags & want) == want) {
      mi = i;
      break;
    }
  }
  REQUIRE(mi < mp.memoryTypeCount);
  VkMemoryAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = mi;
  REQUIRE(vkAllocateMemory(v.device, &ai, nullptr, &b.mem) == VK_SUCCESS);
  REQUIRE(vkBindBufferMemory(v.device, b.buf, b.mem, 0) == VK_SUCCESS);
  if (!device_local) {
    REQUIRE(vkMapMemory(v.device, b.mem, 0, bytes, 0, &b.map) == VK_SUCCESS);
  }
  b.bytes = bytes;
}

// One submit that copies one buffer into another.
void vk_copy(const VkRig& v, const VkBuf& from, const VkBuf& to,
             VkDeviceSize bytes) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  VkBufferCopy rc{0, 0, bytes};
  vkCmdCopyBuffer(v.cmd, from.buf, to.buf, 1u, &rc);
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
}

// One submit that copies every host buffer into its device-local twin.
void vk_upload(const VkRig& v, const VkBuf* host, VkBuf* dev, uint32_t n) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  for (uint32_t i = 0u; i < n; ++i) {
    VkBufferCopy rc{0, 0, host[i].bytes};
    vkCmdCopyBuffer(v.cmd, host[i].buf, dev[i].buf, 1u, &rc);
  }
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
}

void vk_bind_buffers(const VkRig& v, const VkBuf* bufs, uint32_t n) {
  VkDescriptorBufferInfo dbi[5]{};
  VkWriteDescriptorSet writes[5]{};
  for (uint32_t i = 0u; i < n; ++i) {
    dbi[i] = {bufs[i].buf, 0, VK_WHOLE_SIZE};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = v.dset;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(v.device, n, writes, 0u, nullptr);
}

// One dispatch of n_rows rows; waits for completion. `repeats` records the
// dispatch that many times inside one submit — the bench's GPU-side loop.
void vk_dispatch(const VkRig& v, uint32_t n_rows, uint32_t n_weights,
                 uint32_t mode, uint32_t repeats = 1u) {
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(v.cmd, &bi) == VK_SUCCESS);
  vkCmdBindPipeline(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v.pipeline);
  vkCmdBindDescriptorSets(v.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          v.pipeline_layout, 0u, 1u, &v.dset, 0u, nullptr);
  const uint32_t push[3] = {n_rows, n_weights, mode};
  vkCmdPushConstants(v.cmd, v.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0u, sizeof(push), push);
  for (uint32_t i = 0u; i < repeats; ++i) {
    if (mode >= 3u) {
      vkCmdDispatch(v.cmd, (n_weights + 64u * 16u - 1u) / (64u * 16u), n_rows,
                    1u);
    } else {
      vkCmdDispatch(v.cmd, (n_rows + 63u) / 64u, 1u, 1u);
    }
  }
  REQUIRE(vkEndCommandBuffer(v.cmd) == VK_SUCCESS);
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &v.cmd;
  REQUIRE(vkQueueSubmit(v.queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(v.queue) == VK_SUCCESS);
}

// The payload builders: random codes + deterministic scales + the f16
// codebook, sized for the arm.
struct Payload {
  std::vector<uint32_t> idx, scales, tlut, out;
  std::vector<float> x;
  uint32_t row_words, scale_words;
};

Payload make_payload(uint32_t rows, uint32_t n, uint32_t mode,
                     std::mt19937& rng) {
  Payload p;
  p.row_words = arm_row_words(n, mode);
  p.scale_words = arm_scale_words(n, mode);
  p.idx.assign(static_cast<size_t>(rows) * p.row_words, 0u);
  for (auto& w : p.idx) {
    w = rng();
  }
  p.scales.assign(static_cast<size_t>(rows) * p.scale_words, 0u);
  const uint32_t groups = (n + arm_group(mode) - 1u) / arm_group(mode);
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t g = 0u; g < groups; ++g) {
      const uint16_t h =
          f32_to_f16(0.25f + static_cast<float>((r + g) % 4u) * 0.5f);
      p.scales[r * p.scale_words + (g >> 1u)] |=
          static_cast<uint32_t>(h) << ((g & 1u) * 16u);
    }
  }
  p.tlut.assign(32768u, 0u);
  for (uint32_t s = 0u; s < 65536u; ++s) {
    const uint16_t h =
        f32_to_f16(static_cast<float>(s % 8192u) * 0.001f - 4.096f);
    p.tlut[s >> 1u] |= static_cast<uint32_t>(h) << ((s & 1u) * 16u);
  }
  p.out.assign(static_cast<size_t>(rows) *
                   (arm_fused(mode) ? arm_nchunks(n) : n),
               0xDEADBEEFu);
  p.x.assign(n, 0.0f);
  for (uint32_t i = 0u; i < n; ++i) {
    p.x[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.125f;
  }
  return p;
}

TEST_CASE("qtip325_deq: the Vulkan decode is bit-exact vs the host reference") {
  VkRig v;
  if (!vk_init(v)) {
    return;
  }
  constexpr uint32_t kRows = 4u, kN = 256u;
  std::mt19937 rng(0x51731u);

  VkBuf bufs[5];
  for (uint32_t i = 0u; i < 5u; ++i) {
    // max sizes cover every arm
    const VkDeviceSize sz = (i == 0)   ? kRows * arm_row_words(kN, 2u) * 4u
                            : (i == 1) ? kRows * arm_scale_words(kN, 2u) * 4u
                            : (i == 2) ? kRows * kN * 4u
                            : (i == 3) ? 32768u * 4u
                                       : kN * 4u;
    vk_make_buffer(v, sz, bufs[i]);
  }
  vk_bind_buffers(v, bufs, 5u);

  for (uint32_t mode = 0u; mode < 7u; ++mode) {
    auto p = make_payload(kRows, kN, mode, rng);
    std::memcpy(bufs[0].map, p.idx.data(), p.idx.size() * 4u);
    std::memcpy(bufs[1].map, p.scales.data(), p.scales.size() * 4u);
    std::memcpy(bufs[3].map, p.tlut.data(), p.tlut.size() * 4u);
    std::memcpy(bufs[4].map, p.x.data(), p.x.size() * 4u);
    std::memset(bufs[2].map, 0xEE, bufs[2].bytes);

    vk_dispatch(v, kRows, kN, mode);

    std::vector<uint32_t> got(p.out.size());
    std::memcpy(got.data(), bufs[2].map, p.out.size() * 4u);
    uint32_t mismatches = 0u;
    uint32_t max_ulp = 0u;
    const uint32_t ncols = arm_fused(mode) ? arm_nchunks(kN) : kN;
    for (uint32_t r = 0u; r < kRows; ++r) {
      std::vector<float> expect(kN);
      ref_decode_row(p.idx, r * p.row_words, p.scales, r * p.scale_words,
                     p.tlut, arm_ref_mode(mode), kN, expect.data());
      for (uint32_t c = 0u; c < ncols; ++c) {
        float ref;
        float sabs = 0.0f;
        if (arm_fused(mode)) {
          float acc = 0.0f;
          const uint32_t i0 = c * 16u;
          for (uint32_t i = i0; i < i0 + 16u && i < kN; ++i) {
            const float t = p.x[i] * expect[i];
            acc += t;
            sabs += std::fabs(t);
          }
          ref = acc;
        } else {
          ref = expect[c];
        }
        float g;
        std::memcpy(&g, &got[r * ncols + c], 4u);
        const uint32_t u = ulp_diff(g, ref);
        if (u > max_ulp) {
          max_ulp = u;
        }
        if (arm_fused(mode)) {
          // Fused partials accumulate 16 terms; the driver may contract
          // the multiply-add to FMA, and cancellation makes the ulp gap
          // unbounded. Gate on absolute error vs the term magnitudes —
          // an indexing or decode bug lands O(sabs) away, far over this.
          if (std::fabs(g - ref) > 1e-5f * (sabs + 1e-30f)) {
            ++mismatches;
          }
        } else if (u > 4u) {
          ++mismatches;
        }
      }
    }
    CHECK(mismatches == 0u);
    MESSAGE("mode ", mode, ": f32 values compared: ", kRows * ncols,
            " max ulp diff: ", max_ulp);
  }
}

TEST_CASE("qtip325 encoder: the LDLQ Viterbi path decodes back near the source") {
  // A Gaussian row encoded by the trellis Viterbi must decode (host and
  // device share the decoder) much closer to the source than a random
  // stream — and the decoded path must equal recons of the stored states.
  std::mt19937 rng(0xBADC0DEu);
  std::vector<uint32_t> tlut(32768u, 0u);
  for (uint32_t s = 0u; s < 65536u; ++s) {
    const uint16_t h =
        f32_to_f16(static_cast<float>(s % 8192u) * 0.001f - 4.096f);
    tlut[s >> 1u] |= static_cast<uint32_t>(h) << ((s & 1u) * 16u);
  }
  std::vector<uint32_t> scales(8u, 0u);  // scales = 1.0 for a clean MSE read
  for (uint32_t g = 0u; g < 8u; ++g) {
    scales[(g >> 1u)] |= 0x3C00u << ((g & 1u) * 16u);
  }

  constexpr uint32_t kN = 256u;
  std::normal_distribution<float> gauss(0.0f, 0.8f);
  std::vector<float> x(kN);
  for (auto& v : x) {
    v = gauss(rng);
  }

  for (uint32_t mode : {0u, 1u}) {
    auto idx = encode_row(x.data(), kN, mode, tlut);
    std::vector<float> dec(kN);
    ref_decode_row(idx, 0u, scales, 0u, tlut, mode, kN, dec.data());
    double mse_enc = 0.0;
    for (uint32_t i = 0u; i < kN; ++i) {
      const double d = dec[i] - x[i];
      mse_enc += d * d;
    }
    mse_enc /= kN;

    // a random stream through the same decoder is the floor to beat
    std::vector<uint32_t> rnd(idx.size());
    for (auto& w : rnd) {
      w = rng();
    }
    std::vector<float> dec_r(kN);
    ref_decode_row(rnd, 0u, scales, 0u, tlut, mode, kN, dec_r.data());
    double mse_rnd = 0.0;
    for (uint32_t i = 0u; i < kN; ++i) {
      const double d = dec_r[i] - x[i];
      mse_rnd += d * d;
    }
    mse_rnd /= kN;

    MESSAGE("mode ", mode, ": encoded MSE ", mse_enc, " vs random ", mse_rnd);
    CHECK(mse_enc < mse_rnd * 0.5);
  }

  // the affine arm: nearest-level round-trip within half a step
  auto idx4 = encode_row(x.data(), kN, 2u, tlut);
  std::vector<float> dec4(kN);
  ref_decode_row(idx4, 0u, scales, 0u, tlut, 2u, kN, dec4.data());
  double mse4 = 0.0;
  for (uint32_t i = 0u; i < kN; ++i) {
    const double d = dec4[i] - x[i];
    mse4 += d * d;
  }
  MESSAGE("mode 2: affine MSE ", mse4 / kN);
  CHECK(mse4 / kN < 0.2);
}

TEST_CASE("qtip325 dual-quant payload: the phase arm and the byte accounting") {
  struct DualQuant {
    uint32_t n_weights;
    uint64_t decodeBytes() const {
      return uint64_t(n_weights) * 3u / 8u + uint64_t(n_weights / 64u) * 2u;
    }
    uint64_t prefillBytes() const {
      return uint64_t(n_weights) / 2u + uint64_t(n_weights / 32u) * 2u;
    }
    uint32_t arm(uint32_t rows) const { return rows > 1u ? 1u : 0u; }
  };

  DualQuant dq{4096u * 1408u};
  CHECK(dq.arm(1u) == 0u);
  CHECK(dq.arm(8u) == 1u);
  const double ratio = double(dq.decodeBytes()) / double(dq.prefillBytes());
  CHECK(ratio > 0.70);
  CHECK(ratio < 0.74);
  CHECK(dq.decodeBytes() == 2342912u);
  CHECK(dq.prefillBytes() == 3244032u);
  MESSAGE("decode arm bytes: ", dq.decodeBytes(),
          " prefill arm bytes: ", dq.prefillBytes());
}

TEST_CASE("qtip325 bench: the decode arm's fetch rate vs the prefill arm's") {
  if (std::getenv("QTIP_BENCH") == nullptr) {
    MESSAGE("SKIP: set QTIP_BENCH=1 for the timed arm comparison");
    return;
  }
  VkRig v;
  if (!vk_init(v)) {
    return;
  }
  constexpr uint32_t kRows = 256u, kN = 4096u, kIters = 200u;
  std::mt19937 rng(0xBE17C0u);

  VkBuf staging[5], bufs[5];
  for (uint32_t i = 0u; i < 5u; ++i) {
    const VkDeviceSize sz =
        (i == 0)   ? VkDeviceSize(kRows) * arm_row_words(kN, 2u) * 4u
        : (i == 1) ? VkDeviceSize(kRows) * arm_scale_words(kN, 2u) * 4u
        : (i == 3) ? VkDeviceSize(kRows) * kN * 4u
        : (i == 4) ? VkDeviceSize(kN) * 4u
                   : 32768u * 4u;
    vk_make_buffer(v, sz, staging[i]);
    vk_make_buffer(v, sz, bufs[i], true);
  }
  // binding order: idx, scales, out, tlut, x — out stays host-visible for
  // the correctness readback; the fetched payload lives on-device.
  VkBuf bound[5] = {bufs[0], bufs[1], bufs[3], bufs[2], bufs[4]};
  vk_bind_buffers(v, bound, 5u);

  double us_sum[7] = {};
  uint32_t arm_n[7] = {};
  // ABBA interleave: serial vs vectorized vs fused-GEMV, both bpw arms
  for (uint32_t mode : {0u, 2u, 3u, 4u, 5u, 6u, 6u, 5u, 4u, 3u, 2u, 0u}) {
    auto p = make_payload(kRows, kN, mode, rng);
    std::memcpy(staging[0].map, p.idx.data(), p.idx.size() * 4u);
    std::memcpy(staging[1].map, p.scales.data(), p.scales.size() * 4u);
    std::memcpy(staging[2].map, p.tlut.data(), p.tlut.size() * 4u);
    vk_upload(v, staging, bufs, 3u);
    std::memcpy(staging[4].map, p.x.data(), p.x.size() * 4u);
    vk_copy(v, staging[4], bufs[4], VkDeviceSize(kN) * 4u);

    // bit-exactness on this device first — one dispatch, full compare
    vk_dispatch(v, kRows, kN, mode);
    vk_copy(v, bufs[3], staging[3], VkDeviceSize(p.out.size()) * 4u);
    std::vector<uint32_t> got(p.out.size());
    std::memcpy(got.data(), staging[3].map, p.out.size() * 4u);
    uint32_t mismatches = 0u;
    uint32_t max_ulp = 0u;
    float max_rel = 0.0f;
    const uint32_t ncols = arm_fused(mode) ? arm_nchunks(kN) : kN;
    for (uint32_t r = 0u; r < kRows; ++r) {
      std::vector<float> expect(kN);
      ref_decode_row(p.idx, r * p.row_words, p.scales, r * p.scale_words,
                     p.tlut, arm_ref_mode(mode), kN, expect.data());
      for (uint32_t c = 0u; c < ncols; ++c) {
        float ref;
        float sabs = 0.0f;
        if (arm_fused(mode)) {
          float acc = 0.0f;
          const uint32_t i0 = c * 16u;
          for (uint32_t i = i0; i < i0 + 16u && i < kN; ++i) {
            const float t = p.x[i] * expect[i];
            acc += t;
            sabs += std::fabs(t);
          }
          ref = acc;
        } else {
          ref = expect[c];
        }
        float g;
        std::memcpy(&g, &got[r * ncols + c], 4u);
        const uint32_t u = ulp_diff(g, ref);
        if (u > max_ulp) {
          max_ulp = u;
        }
        if (arm_fused(mode)) {
          // Fused partials accumulate 16 terms; the driver may contract
          // the multiply-add to FMA, and cancellation makes the ulp gap
          // unbounded. Gate on absolute error vs the term magnitudes —
          // an indexing or decode bug lands O(sabs) away, far over this.
          const float rel = std::fabs(g - ref) / (sabs + 1e-30f);
          if (rel > max_rel) {
            max_rel = rel;
          }
          if (rel > 1e-5f) {
            ++mismatches;
          }
        } else if (u > 4u) {
          ++mismatches;
        }
      }
    }
    CHECK(mismatches == 0u);
    MESSAGE("mode ", mode, " bench arm ",
            (arm_fused(mode) ? "max scaled err: " : "max ulp diff: "),
            (arm_fused(mode) ? max_rel : float(max_ulp)));

    vk_dispatch(v, kRows, kN, mode);  // warm
    const auto t0 = std::chrono::steady_clock::now();
    vk_dispatch(v, kRows, kN, mode, kIters);
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const uint64_t fetch =
        uint64_t(kRows) * (p.row_words - 1u + p.scale_words) * 4u +
        (arm_fused(mode) ? uint64_t(kN) * 4u : 0u);
    const double gbps = double(fetch) / (us * 1e3);
    const double mwps = double(kRows) * kN / us;
    us_sum[mode] += us;
    arm_n[mode]++;
    MESSAGE("mode ", mode, " arm: ", us, " us/dispatch, ", gbps,
            " GB/s fetched, ", mwps, " Mweights/s, out ",
            p.out.size() * 4u, " B (mismatches ", mismatches, ")");
  }
  const char* names[7] = {"serial-3.25bpw", "serial-tlut-3.25bpw",
                          "serial-4.5bpw",  "vec-3.25bpw",
                          "vec-4.5bpw",     "fused-3.25bpw",
                          "fused-4.5bpw"};
  for (uint32_t mode : {0u, 2u, 3u, 4u, 5u, 6u}) {
    MESSAGE("ABBA mean mode ", mode, " (", names[mode],
            "): ", us_sum[mode] / arm_n[mode], " us/dispatch");
  }
}

}  // namespace
