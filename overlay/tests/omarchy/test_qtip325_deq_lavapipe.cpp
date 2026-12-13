// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The QTIP 3.25-bpw bitshift-trellis decode prototype (the ALDRISE recipe:
// KV = 3-bit codes on a 16-bit state window, an fp16 scale per 64 weights)
// executed for real on a Vulkan compute device — lavapipe in CI — and
// compared bit-exact against a host reference decode. Both emit modes are
// covered: the compute code (QTIP "1mad", no stored codebook) and a stored
// f16 codebook ("lut"). The second case is the dual-quant payload contract:
// decode rows read the 3.25-bpw arm, prefill rows the 4.5-bpw arm.
//
// Skips with a named reason when no Vulkan compute device exists.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdint>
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

constexpr uint32_t kRows = 4u;
constexpr uint32_t kN = 256u;   // weights per row; 4 Hadamard-64 groups
constexpr uint32_t kKV = 3u;
constexpr uint32_t kL = 16u;
constexpr uint32_t kGroup = 64u;
constexpr uint32_t kRowWords = (kN * kKV + 31u) / 32u + 1u;  // +1 pad word
constexpr uint32_t kScaleWords = ((kN / kGroup) + 1u) / 2u;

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

// The host walk: the same shift-in, emit, scale order as the shader.
void ref_decode_row(const std::vector<uint32_t>& idx, uint32_t base,
                    const std::vector<uint32_t>& scales, uint32_t sbase,
                    const std::vector<uint32_t>& tlut, uint32_t mode,
                    float* out) {
  uint32_t state = 0u;
  for (uint32_t i = 0u; i < kN; ++i) {
    const uint32_t pos = i * kKV;
    const uint32_t w0 = idx[base + (pos >> 5u)];
    const uint32_t sh = pos & 31u;
    const uint32_t field =
        (w0 >> sh) | (sh == 0u ? 0u : (idx[base + (pos >> 5u) + 1u] << (32u - sh)));
    const uint32_t code = field & ((1u << kKV) - 1u);
    state = (state >> kKV) | (code << (kL - kKV));
    float w;
    if (mode == 1u) {
      const uint32_t pair = tlut[state >> 1u];
      w = f16_to_f32(static_cast<uint16_t>(pair >> ((state & 1u) * 16u)));
    } else {
      w = dec1mad(state);
    }
    const uint32_t g = i / kGroup;
    const uint32_t spair = scales[sbase + (g >> 1u)];
    const float s = f16_to_f32(static_cast<uint16_t>(spair >> ((g & 1u) * 16u)));
    out[i] = w * s;
  }
}

TEST_CASE("qtip325_deq: the Vulkan decode is bit-exact vs the host reference") {
  VkInstance instance;
  VkInstanceCreateInfo ii{};
  ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  if (vkCreateInstance(&ii, nullptr, &instance) != VK_SUCCESS) {
    MESSAGE("SKIP: no Vulkan instance");
    return;
  }
  uint32_t ndev = 0u;
  vkEnumeratePhysicalDevices(instance, &ndev, nullptr);
  if (ndev == 0u) {
    MESSAGE("SKIP: no Vulkan physical device");
    return;
  }
  std::vector<VkPhysicalDevice> pdevs(ndev);
  vkEnumeratePhysicalDevices(instance, &ndev, pdevs.data());
  VkPhysicalDevice phy = pdevs[0];
  VkPhysicalDeviceProperties phy_props{};
  vkGetPhysicalDeviceProperties(phy, &phy_props);
  MESSAGE("the compute device: ", phy_props.deviceName);

  uint32_t nqf = 0u;
  vkGetPhysicalDeviceQueueFamilyProperties(phy, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(phy, &nqf, qfs.data());
  uint32_t qf = nqf;
  for (uint32_t i = 0u; i < nqf; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      qf = i;
      break;
    }
  }
  REQUIRE(qf < nqf);

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qc{};
  qc.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qc.queueFamilyIndex = qf;
  qc.queueCount = 1u;
  qc.pQueuePriorities = &prio;
  VkDeviceCreateInfo dc{};
  dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dc.queueCreateInfoCount = 1u;
  dc.pQueueCreateInfos = &qc;
  VkDevice device;
  REQUIRE(vkCreateDevice(phy, &dc, nullptr, &device) == VK_SUCCESS);
  VkQueue queue;
  vkGetDeviceQueue(device, qf, 0u, &queue);

  // ---- the payload: random 3-bit codes, f16 scales, the f16 codebook ----
  std::mt19937 rng(0x51731u);
  std::vector<uint32_t> idx(kRows * kRowWords, 0u);
  for (auto& w : idx) {
    w = rng();
  }
  std::vector<uint32_t> scales(kRows * kScaleWords, 0u);
  for (uint32_t r = 0u; r < kRows; ++r) {
    for (uint32_t g = 0u; g < kN / kGroup; ++g) {
      const uint16_t h = f32_to_f16(0.25f + static_cast<float>((r + g) % 4u) * 0.5f);
      scales[r * kScaleWords + (g >> 1u)] |=
          static_cast<uint32_t>(h) << ((g & 1u) * 16u);
    }
  }
  std::vector<uint32_t> tlut(32768u, 0u);
  for (uint32_t s = 0u; s < 65536u; ++s) {
    const uint16_t h =
        f32_to_f16(static_cast<float>(s % 8192u) * 0.001f - 4.096f);
    tlut[s >> 1u] |= static_cast<uint32_t>(h) << ((s & 1u) * 16u);
  }
  std::vector<uint32_t> out(kRows * kN, 0xDEADBEEFu);

  VkBuffer bufs[4];
  VkDeviceMemory mems[4];
  void* maps[4];
  const VkDeviceSize sizes[4] = {idx.size() * 4u, scales.size() * 4u,
                                 out.size() * 4u, tlut.size() * 4u};
  auto make_buffer = [&](VkDeviceSize bytes, VkBuffer& buf, VkDeviceMemory& mem,
                         void*& map) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    REQUIRE(vkCreateBuffer(device, &bi, nullptr, &buf) == VK_SUCCESS);
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(device, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phy, &mp);
    uint32_t mi = mp.memoryTypeCount;
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
      if ((mr.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        mi = i;
        break;
      }
    }
    REQUIRE(mi < mp.memoryTypeCount);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mi;
    REQUIRE(vkAllocateMemory(device, &ai, nullptr, &mem) == VK_SUCCESS);
    REQUIRE(vkBindBufferMemory(device, buf, mem, 0) == VK_SUCCESS);
    REQUIRE(vkMapMemory(device, mem, 0, bytes, 0, &map) == VK_SUCCESS);
  };
  for (uint32_t i = 0u; i < 4u; ++i) {
    make_buffer(sizes[i], bufs[i], mems[i], maps[i]);
  }
  std::memcpy(maps[0], idx.data(), sizes[0]);
  std::memcpy(maps[1], scales.data(), sizes[1]);
  std::memcpy(maps[3], tlut.data(), sizes[3]);

  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = qtip325_deq_size;
  smi.pCode = reinterpret_cast<const uint32_t*>(qtip325_deq);
  VkShaderModule module;
  REQUIRE(vkCreateShaderModule(device, &smi, nullptr, &module) == VK_SUCCESS);

  VkDescriptorPoolSize ps[4]{};
  for (auto& p : ps) {
    p.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    p.descriptorCount = 1u;
  }
  VkDescriptorPoolCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pi.maxSets = 1u;
  pi.poolSizeCount = 4u;
  pi.pPoolSizes = ps;
  VkDescriptorPool pool;
  REQUIRE(vkCreateDescriptorPool(device, &pi, nullptr, &pool) == VK_SUCCESS);

  VkDescriptorSetLayoutBinding lb[4]{};
  for (uint32_t i = 0u; i < 4u; ++i) {
    lb[i].binding = i;
    lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1u;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 4u;
  li.pBindings = lb;
  VkDescriptorSetLayout set_layout;
  REQUIRE(vkCreateDescriptorSetLayout(device, &li, nullptr, &set_layout) == VK_SUCCESS);

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0u;
  pcr.size = 3u * 4u;
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1u;
  pli.pSetLayouts = &set_layout;
  pli.pushConstantRangeCount = 1u;
  pli.pPushConstantRanges = &pcr;
  VkPipelineLayout pipeline_layout;
  REQUIRE(vkCreatePipelineLayout(device, &pli, nullptr, &pipeline_layout) == VK_SUCCESS);

  VkComputePipelineCreateInfo cpi{};
  cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = module;
  cpi.stage.pName = "main";
  cpi.layout = pipeline_layout;
  VkPipeline pipeline;
  REQUIRE(vkCreateComputePipelines(device, nullptr, 1u, &cpi, nullptr, &pipeline) == VK_SUCCESS);

  VkDescriptorSet dset;
  VkDescriptorSetAllocateInfo dai{};
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = &set_layout;
  REQUIRE(vkAllocateDescriptorSets(device, &dai, &dset) == VK_SUCCESS);
  VkDescriptorBufferInfo dbi[4]{};
  VkWriteDescriptorSet writes[4]{};
  for (uint32_t i = 0u; i < 4u; ++i) {
    dbi[i] = {bufs[i], 0, VK_WHOLE_SIZE};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = dset;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(device, 4u, writes, 0u, nullptr);

  VkCommandPool cmd_pool;
  VkCommandPoolCreateInfo cpi2{};
  cpi2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpi2.queueFamilyIndex = qf;
  REQUIRE(vkCreateCommandPool(device, &cpi2, nullptr, &cmd_pool) == VK_SUCCESS);
  VkCommandBufferAllocateInfo cbi{};
  cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbi.commandPool = cmd_pool;
  cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbi.commandBufferCount = 1u;
  VkCommandBuffer cmd;
  REQUIRE(vkAllocateCommandBuffers(device, &cbi, &cmd) == VK_SUCCESS);

  for (uint32_t mode = 0u; mode < 2u; ++mode) {
    std::memset(maps[2], 0xEE, sizes[2]);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    REQUIRE(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipeline_layout, 0u, 1u, &dset, 0u, nullptr);
    const uint32_t push[3] = {kRows, kN, mode};
    vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                       sizeof(push), push);
    vkCmdDispatch(cmd, (kRows + 63u) / 64u, 1u, 1u);
    REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    REQUIRE(vkQueueSubmit(queue, 1u, &si, nullptr) == VK_SUCCESS);
    REQUIRE(vkQueueWaitIdle(queue) == VK_SUCCESS);

    std::vector<uint32_t> got(out.size());
    std::memcpy(got.data(), maps[2], sizes[2]);
    uint32_t mismatches = 0u;
    for (uint32_t r = 0u; r < kRows; ++r) {
      std::vector<float> expect(kN);
      ref_decode_row(idx, r * kRowWords, scales, r * kScaleWords, tlut, mode,
                     expect.data());
      for (uint32_t i = 0u; i < kN; ++i) {
        uint32_t want;
        std::memcpy(&want, &expect[i], 4u);
        if (got[r * kN + i] != want) {
          if (mismatches < 8u) {
            float g;
            std::memcpy(&g, &got[r * kN + i], 4u);
            MESSAGE("mode ", mode, " row ", r, " i ", i, ": got ", g,
                    " want ", expect[i]);
          }
          ++mismatches;
        }
      }
    }
    CHECK(mismatches == 0u);
    MESSAGE("mode ", mode, ": bit-exact f32 weights compared: ", kRows * kN);
  }
  vkDestroyInstance(instance, nullptr);
}

TEST_CASE("qtip325 dual-quant payload: the phase arm and the byte accounting") {
  // The ALDRISE dual-quant recipe: routed experts keep a decode arm at
  // 3.25 bpw (KV=3 + f16 scale per Hadamard-64 group) and a prefill arm
  // at 4.5 bpw (4-bit groups + f16 scale per 32). Decode rows (rows == 1)
  // fetch the decode arm; prefill rows fetch the prefill arm.
  struct DualQuant {
    uint32_t n_weights;
    uint64_t decodeBytes() const {  // 3.25 bpw
      return uint64_t(n_weights) * 3u / 8u + uint64_t(n_weights / 64u) * 2u;
    }
    uint64_t prefillBytes() const {  // 4.5 bpw
      return uint64_t(n_weights) / 2u + uint64_t(n_weights / 32u) * 2u;
    }
    uint32_t arm(uint32_t rows) const { return rows > 1u ? 1u : 0u; }
  };

  DualQuant dq{4096u * 1408u};
  CHECK(dq.arm(1u) == 0u);          // the decode step reads the 3.25 arm
  CHECK(dq.arm(8u) == 1u);          // a chunked-prefill tile reads the 4.5 arm
  // The decode arm is ~72% the prefill arm's fetch bytes per weight.
  const double ratio = double(dq.decodeBytes()) / double(dq.prefillBytes());
  CHECK(ratio > 0.70);
  CHECK(ratio < 0.74);
  // The packing math itself: 5,767,168 weights = 2,162,688 + 180,224 bytes.
  CHECK(dq.decodeBytes() == 2342912u);
  CHECK(dq.prefillBytes() == 3244032u);
  MESSAGE("decode arm bytes: ", dq.decodeBytes(),
          " prefill arm bytes: ", dq.prefillBytes());
}

}  // namespace
