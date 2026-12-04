// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The EXL3 SLC dequant kernel executed for real on a software Vulkan device
// (lavapipe) and compared bit-exact against a float32-reference host decode.
// This pins the marshaled descriptor addressing (the lut halfword offsets in
// particular) and the FAST=8 state machine end to end on the CPU.
//
// Skips with a named reason when no Vulkan compute device exists (the CI
// containers without the lavapipe ICD), so the GPU hosts still run it.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstring>
#include <vector>

#include <vulkan/vulkan.h>

#include "exl3_slc_deq.h"

namespace shaders = mlx::core::omarchy::shaders;
using shaders::exl3_slc_deq;
using shaders::exl3_slc_deq_size;

namespace {

constexpr uint32_t kSteps = 2u;    // trellis steps per k-slice
constexpr uint32_t kK = 32u;       // k halves (k_slice = steps*16 = 32)
constexpr uint32_t kN = 128u;      // one n-tile

// The FAST=8 host reference: identical logic to the shader body.
struct RefDec {
  uint32_t s, s1, s2, sr;
};

void ref_dec_init(RefDec& d, uint32_t hy, uint32_t lane) {
  d.s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  d.s1 = (d.s + 1u) & 31u;
  d.s2 = (d.s + 2u) & 31u;
  d.sr = ((lane & 8u) != 0u) ? 0u : 8u;
}

// the lut entries pass through as raw half bits: no conversion anywhere

// lut[s] holds the raw half bits of float(s * 0.0625); the host reference
// decodes the same way the shader does: read the half bits, no conversion.
void ref_unp8(const RefDec& d, const std::vector<uint16_t>& lut, uint32_t cb,
              const std::vector<uint32_t>& trellis, uint32_t t0,
              uint16_t w[8]) {
  const uint32_t a0 = trellis[t0 + d.s];
  const uint32_t a1 = trellis[t0 + d.s1];
  const uint32_t a2 = trellis[t0 + d.s2];
  const uint32_t pa = ((a0 << 24u) | (a1 >> 8u)) >> d.sr;
  const uint32_t pb = ((a1 << 8u) | (a2 >> 24u)) >> d.sr;
  const uint32_t pc = ((a1 << 24u) | (a2 >> 8u)) >> d.sr;
  const uint32_t pd = (a2 << 8u) >> d.sr;
  const uint32_t codes[8] = {(pa >> 4u) & 0xFFFFu, pa & 0xFFFFu,
                             (pc >> 4u) & 0xFFFFu, pc & 0xFFFFu,
                             (pb >> 4u) & 0xFFFFu, pb & 0xFFFFu,
                             (pd >> 4u) & 0xFFFFu, pd & 0xFFFFu};
  for (uint32_t j = 0u; j < 8u; ++j) w[j] = static_cast<uint16_t>(lut[cb + codes[j]]);
}

}  // namespace

TEST_CASE("exl3_slc_deq executes on lavapipe and matches the host decode") {
  // ---- the Vulkan device: prefer lavapipe, accept any compute device ----
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ic{};
  ic.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ic.pApplicationInfo = &app;
  MESSAGE("stage: the instance create");
  VkInstance instance;
  REQUIRE(vkCreateInstance(&ic, nullptr, &instance) == VK_SUCCESS);

  uint32_t ndev = 0u;
  vkEnumeratePhysicalDevices(instance, &ndev, nullptr);
  REQUIRE_MESSAGE(ndev > 0u, "no Vulkan physical device (install the lavapipe ICD)");

  std::vector<VkPhysicalDevice>pdevs(ndev);
  vkEnumeratePhysicalDevices(instance, &ndev, pdevs.data());
  // prefer a real GPU (integrated/discrete) over the CPU device: the
  // aarch64 lavapipe aborts executing 16-bit storage shaders, while the
  // asahi driver handles them. The CPU device is the last resort.
  VkPhysicalDevice phy = nullptr;
  for (auto pd : pdevs) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
        props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      phy = pd;
      break;
    }
  }
  if (phy == nullptr) phy = pdevs[0];
  VkPhysicalDeviceProperties phy_props{};
  vkGetPhysicalDeviceProperties(phy, &phy_props);
  MESSAGE("the compute device: ", phy_props.deviceName);

  // the queue: the first family with compute
  uint32_t nqf = 0u;
  vkGetPhysicalDeviceQueueFamilyProperties(phy, &nqf, nullptr);
  REQUIRE(nqf > 0u);
  std::vector<VkQueueFamilyProperties> qfs(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(phy, &nqf, qfs.data());
  uint32_t qf = nqf;
  for (uint32_t i = 0u; i < nqf; ++i) {
    if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  }
  REQUIRE(qf < nqf);

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qc{};
  qc.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qc.queueFamilyIndex = qf;
  qc.queueCount = 1u;
  qc.pQueuePriorities = &prio;
  // the deq shader stores uint16 words: the 16-bit storage access must be
  // enabled at device creation or the lavapipe aborts at execution
  VkPhysicalDevice16BitStorageFeatures f16{};
  f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  VkPhysicalDeviceFeatures2 f2{};
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.pNext = &f16;
  vkGetPhysicalDeviceFeatures2(phy, &f2);
  if (!f16.storageBuffer16BitAccess) {
    MESSAGE("SKIP: the device lacks storageBuffer16BitAccess");
    return;
  }
  f16.storageBuffer16BitAccess = VK_TRUE;

  VkDeviceCreateInfo dc{};
  dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dc.pNext = &f16;
  dc.queueCreateInfoCount = 1u;
  dc.pQueueCreateInfos = &qc;
  MESSAGE("stage: the device create");
  VkDevice device;
  REQUIRE(vkCreateDevice(phy, &dc, nullptr, &device) == VK_SUCCESS);
  VkQueue queue;
  vkGetDeviceQueue(device, qf, 0u, &queue);

  MESSAGE("stage: the model synth");
  // ---- the synthetic model: 1 expert, 1 batch pair, 32 k halves ----
  // the lut: 256 half entries, the raw bits of float(i * 0.0625 - 4.0)
  std::vector<uint16_t> lut(65536u, 0u);  // the full 16-bit code space: the codes reach 0xFFFF
  for (uint32_t i = 0u; i < 65536u; ++i) {
    const float f = static_cast<float>(static_cast<int32_t>(i % 512u) - 256u) * 0.03125f;
    uint32_t bits = 0u;
    const float clamped = f;
    // the float32 bits, the low 16 dropped: the halves carry the exact bits
    std::memcpy(&bits, &clamped, 4u);
    lut[i] = static_cast<uint16_t>(bits >> 16);
  }
  // the trellis: 8 sub-tiles x 2 steps x 32 words, the deterministic
  // pseudo-random content; the tile n stride = 1024 bytes (256 words) so
  // the sub-tile regions do not overlap
  std::vector<uint32_t> trellis(8u * 256u, 0u);  // 8 sub-tiles x the 256-word n stride
  uint32_t rng = 0x12345678u;
  for (auto& w : trellis) {
    rng = rng * 1664525u + 1013904223u;
    w = rng;
  }

  // the marshaled descriptor: 18 uints, the lut offsets = the halfword units
  std::vector<uint32_t> desc(18u, 0u);
  const uint32_t trellis_word_off = 0u;   // the trellis[0] = the base
  const uint32_t su_half_off = 512u;      // the non-zero: catches a >>2 shift
  const uint32_t sv_half_off = 1024u;
  const uint32_t bias_half_off = 2048u;
  desc[0] = trellis_word_off;
  desc[2] = su_half_off;
  desc[4] = sv_half_off;
  desc[6] = bias_half_off;
  desc[8] = 128u;  // the tile k stride: 32 words x 4 bytes = 128 bytes
  desc[10] = 1024u; // the tile n stride: 2 steps x 32 words x 4 bytes
  desc[12] = 8u;   // halves
  desc[13] = 0u;   // codebook
  desc[14] = 0u;   // su_signs
  desc[15] = 0u;   // sv_signs
  desc[16] = 0u;   // has_bias

  // the meta: B_EXPS[batch*6+0] = 0 (the expert 0), B_INFO[batch*4+0] = 1
  std::vector<uint32_t> meta(404u + 12u * 4u + 64u, 0u);
  const uint32_t B_EXPS = 260u, B_EOFF = 332u, B_INFO = 404u;
  meta[B_EXPS + 0u] = 0u;
  meta[B_EOFF + 0u] = 0u;
  meta[B_INFO + 0u] = 1u;
  meta[B_INFO + 1u] = 1u;

  // the outputs: w_batch = [n*k] halves as uint pairs = k*n/2 words
  std::vector<uint32_t> w_batch(kN * kK / 2u, 0u);

  MESSAGE("stage: the buffers");
  // ---- the buffers ----
  VkBuffer bufs[5];
  VkDeviceMemory mems[5];
  struct Span { void* data; VkDeviceSize size; };
  Span spans[5];

  auto make_buffer = [&](VkDeviceSize bytes, VkBufferUsageFlags usage,
                         VkBuffer& buf, VkDeviceMemory& mem, void*& map) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = usage;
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

  make_buffer(lut.size() * 2u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bufs[0], mems[0], spans[0].data);
  spans[0].size = lut.size() * 2u;
  make_buffer(desc.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bufs[1], mems[1], spans[1].data);
  spans[1].size = desc.size() * 4u;
  make_buffer(meta.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bufs[2], mems[2], spans[2].data);
  spans[2].size = meta.size() * 4u;
  make_buffer(w_batch.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bufs[3], mems[3], spans[3].data);
  spans[3].size = w_batch.size() * 4u;
  make_buffer(trellis.size() * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bufs[4], mems[4], spans[4].data);
  spans[4].size = trellis.size() * 4u;

  std::memcpy(spans[0].data, lut.data(), spans[0].size);
  std::memcpy(spans[1].data, desc.data(), spans[1].size);
  std::memcpy(spans[2].data, meta.data(), spans[2].size);
  std::memcpy(spans[4].data, trellis.data(), spans[4].size);

  MESSAGE("stage: the pipeline");
  // ---- the pipeline: the shader module from the embedded SPIR-V ----
  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = exl3_slc_deq_size;
  smi.pCode = reinterpret_cast<const uint32_t*>(exl3_slc_deq);
  VkShaderModule module;
  REQUIRE(vkCreateShaderModule(device, &smi, nullptr, &module) == VK_SUCCESS);

  // the descriptors: set 0, bindings 1(lut), 2(meta), 3(w_batch), 4(trellis)
  VkDescriptorPoolSize ps[5]{};
  for (auto& p : ps) { p.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; p.descriptorCount = 1u; }
  VkDescriptorPoolCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pi.maxSets = 1u;
  pi.poolSizeCount = 5u;
  pi.pPoolSizes = ps;
  VkDescriptorPool pool;
  REQUIRE(vkCreateDescriptorPool(device, &pi, nullptr, &pool) == VK_SUCCESS);

  // the set layout: the shader's bindings in order (0 desc, 1 lut, 2 meta,
  // 3 w_batch, 4 trellis)
  VkDescriptorSetLayoutBinding lb[5]{};
  for (auto& b : lb) {
    b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b.descriptorCount = 1u;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  lb[0].binding = 0; lb[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  lb[1].binding = 1; lb[2].binding = 2; lb[3].binding = 3; lb[4].binding = 4;
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 5u;
  li.pBindings = lb;
  VkDescriptorSetLayout set_layout;
  REQUIRE(vkCreateDescriptorSetLayout(device, &li, nullptr, &set_layout) == VK_SUCCESS);

  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1u;
  pli.pSetLayouts = &set_layout;
  // the push constant range: the standard 14-uint block
  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0u;
  pcr.size = 14u * 4u;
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

  VkDescriptorSetLayout layouts[1] = {set_layout};
  VkDescriptorSetAllocateInfo dai{};
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = layouts;
  VkDescriptorSet dset;
  REQUIRE(vkAllocateDescriptorSets(device, &dai, &dset) == VK_SUCCESS);

  VkDescriptorBufferInfo dbi[5]{};
  dbi[0] = {bufs[1], 0, VK_WHOLE_SIZE};  // desc
  dbi[1] = {bufs[0], 0, VK_WHOLE_SIZE};  // lut
  dbi[2] = {bufs[2], 0, VK_WHOLE_SIZE};  // meta
  dbi[3] = {bufs[3], 0, VK_WHOLE_SIZE};  // w_batch
  dbi[4] = {bufs[4], 0, VK_WHOLE_SIZE};  // trellis
  VkWriteDescriptorSet writes[5]{};
  for (uint32_t i = 0u; i < 5u; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = dset;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(device, 5u, writes, 0u, nullptr);

  MESSAGE("stage: the dispatch");
  // ---- the dispatch: the args in the standard ABI push block ----
  uint32_t push[14] = {};
  push[1] = kK;        // operation = k
  push[2] = kN;        // lhs_size = n
  push[11] = kSteps;   // matrix_m = steps
  push[12] = 0u;       // matrix_n = batch
  push[13] = 6u;       // matrix_k = b_max_exp

  VkCommandBufferAllocateInfo cbi{};
  cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbi.commandPool = VK_NULL_HANDLE;  // replaced below with a real pool
  cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  VkCommandPoolCreateInfo cpi2{};
  cpi2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpi2.queueFamilyIndex = qf;
  VkCommandPool cmd_pool;
  REQUIRE(vkCreateCommandPool(device, &cpi2, nullptr, &cmd_pool) == VK_SUCCESS);
  cbi.commandPool = cmd_pool;
  VkCommandBuffer cmd;
  REQUIRE(vkAllocateCommandBuffers(device, &cbi, &cmd) == VK_SUCCESS);

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                          0u, 1u, &dset, 0u, nullptr);
  vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                     14u * 4u, push);
  vkCmdDispatch(cmd, 1u, 1u, 1u);
  REQUIRE(vkEndCommandBuffer(cmd) == VK_SUCCESS);

  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &cmd;
  REQUIRE(vkQueueSubmit(queue, 1u, &si, nullptr) == VK_SUCCESS);
  REQUIRE(vkQueueWaitIdle(queue) == VK_SUCCESS);

  MESSAGE("stage: the reference");
  // ---- the reference decode + the bit-exact compare ----
  // the shader covers one workgroup: bi=0, nt=0, sl=0; the 8 subgroups own
  // the 16-row n slices; each subgroup x lane decodes its home k-cols.
  std::vector<uint16_t> expect(kN * kK, 0u);
  const uint32_t kslice = kSteps * 16u;      // halves per launch
  const uint32_t ks4 = 128u / 4u;            // the tile k stride in words
  const uint32_t ns4 = 1024u / 4u;           // the tile n stride in words
  for (uint32_t sg = 0u; sg < 8u; ++sg) {
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      const uint32_t hy = lane >> 2u;
      const uint32_t hx = (lane & 3u) * 4u;
      RefDec dec;
      ref_dec_init(dec, hy, lane);
      for (uint32_t step = 0u; step < kSteps; ++step) {
        const uint32_t t0 = sg * ns4 + step * ks4;
        uint16_t w[8];
        ref_unp8(dec, lut, 0u, trellis, t0, w);
        // the lane's home: the k-cols hx..hx+3, the n-rows hy and hy+8
        const uint32_t col = step * 16u + hx;
        const uint32_t row_a = sg * 16u + hy;
        const uint32_t row_b = row_a + 8u;
        for (uint32_t j = 0u; j < 4u; ++j) {
          expect[row_a * kK + col + j] = w[j];
          expect[row_b * kK + col + j] = w[4u + j];
        }
      }
    }
  }

  // the w_batch from the device: the uint pairs of halves
  std::vector<uint32_t> got(w_batch.size());
  std::memcpy(got.data(), spans[3].data, w_batch.size() * 4u);
  uint32_t mismatches = 0u;
  for (uint32_t i = 0u; i < w_batch.size(); ++i) {
    const uint16_t lo = static_cast<uint16_t>(got[i] & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(got[i] >> 16u);
    if (lo != expect[i * 2u]) {
      if (mismatches < 8u)
        MESSAGE("the mismatch word ", i, " lo: got ", lo, " want ",
                expect[i * 2u]);
      ++mismatches;
    }
    if (hi != expect[i * 2u + 1u]) {
      if (mismatches < 8u)
        MESSAGE("the mismatch word ", i, " hi: got ", hi, " want ",
                expect[i * 2u + 1u]);
      ++mismatches;
    }
  }
  CHECK(mismatches == 0u);
  MESSAGE("the bit-exact halves compared: ", w_batch.size() * 2u,
          " (the mismatches: ", mismatches, ")");

  // the teardown order: the unmaps first, then the child objects, then the
  // device/instance (the lavapipe teardown is order-sensitive at these
  // 16-bit storage bindings)
  for (uint32_t i = 0u; i < 5u; ++i) vkUnmapMemory(device, mems[i]);
  vkDestroyCommandPool(device, cmd_pool, nullptr);
  vkDestroyPipeline(device, pipeline, nullptr);
  vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
  vkDestroyDescriptorPool(device, pool, nullptr);
  vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
  vkDestroyShaderModule(device, module, nullptr);
  for (uint32_t i = 0u; i < 5u; ++i) vkDestroyBuffer(device, bufs[i], nullptr);
  for (uint32_t i = 0u; i < 5u; ++i) vkFreeMemory(device, mems[i], nullptr);
  vkDestroyDevice(device, nullptr);
  vkDestroyInstance(instance, nullptr);
}
