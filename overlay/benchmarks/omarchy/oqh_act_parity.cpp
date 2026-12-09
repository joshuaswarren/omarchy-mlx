// Copyright 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// HINT8-oQh activation-rotation parity harness: dispatches oqh_act.comp
// (MODE 3 rotation) on a real Vulkan device and compares every output word
// bit-exact against a host float32 oracle (same butterfly order). Also
// reports matched GPU timing.
//
// Exit: 0 ok, 1 runtime error, 2 usage error, 3 parity failure.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

[[noreturn]] void die(const char* what, int code = 1) {
  std::fprintf(stderr, "ERROR: %s\n", what);
  std::exit(code);
}
void req(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    std::fprintf(stderr, "ERROR: %s (VkResult %d)\n", what, int(r));
    std::exit(1);
  }
}

// ------------------------- CPU oracle --------------------------------------
// Sign-multiply by column, in-place butterflies in ascending stage order,
// rsqrt(BLK) scale — identical pairings/order to the shader.
void oracle_rotate(const float* a, const float* sg, uint32_t L, uint32_t BLK,
                   float* out) {
  const float scale = (BLK == 256) ? 0.0625f : 0.08838834764831845f;
  for (uint32_t base = 0; base < L; base += BLK) {
    std::vector<float> b(BLK);
    for (uint32_t e = 0; e < BLK; ++e) b[e] = sg[base + e] * a[base + e];
    for (uint32_t s = 1; s < BLK; s <<= 1) {
      for (uint32_t e = 0; e < BLK; ++e) {
        if ((e & s) == 0) {
          float u = b[e], v = b[e ^ s];
          b[e] = u + v;
          b[e ^ s] = u - v;
        }
      }
    }
    for (uint32_t e = 0; e < BLK; ++e) out[base + e] = b[e] * scale;
  }
}

// ------------------------- Vulkan bits -------------------------------------
uint32_t arg_u32(int argc, char** argv, const char* name, uint32_t dflt) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0)
      return uint32_t(std::strtoul(argv[i + 1], nullptr, 0));
  return dflt;
}
const char* arg_str(int argc, char** argv, const char* name, const char* dflt) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
  return dflt;
}

// ------------------------- SHA-256 (provenance hashing) --------------------
namespace sha256_impl {
constexpr uint32_t k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
}  // namespace sha256_impl

void sha256_hex(const uint8_t* data, size_t len, char out[65]) {
  using namespace sha256_impl;
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto block = [&](const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
             (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
             g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  uint64_t total_bits = uint64_t(len) * 8;
  while (len >= 64) { block(data); data += 64; len -= 64; }
  uint8_t tail[128] = {0};
  std::memcpy(tail, data, len);
  tail[len] = 0x80;
  size_t tail_len = (len < 56) ? 64 : 128;
  for (int i = 0; i < 8; ++i)
    tail[tail_len - 8 + i] = uint8_t(total_bits >> (56 - 8 * i));
  for (int i = 0; i < tail_len; i += 64) block(tail + i);
  char* o = out;
  for (uint32_t v : h) {
    std::snprintf(o, 9, "%08x", v);
    o += 8;
  }
  out[64] = '\0';
}

}  // namespace

#ifndef OQH_BUILD_ID
#define OQH_BUILD_ID "standalone-" __DATE__ "-" __TIME__
#endif

int main(int argc, char** argv) {
  const char* spv_path =
      arg_str(argc, argv, "--spv",
#ifdef OQH_ACT_SPIRV
              OQH_ACT_SPIRV
#else
              "oqh_act.spv"
#endif
      );
  const uint32_t L = arg_u32(argc, argv, "--L", 2560);
  const uint32_t ROWS = arg_u32(argc, argv, "--rows", 1);
  const uint32_t BLK = arg_u32(argc, argv, "--blk", 128);
  const long iters_arg =
      std::strtol(arg_str(argc, argv, "--iters", "30"), nullptr, 0);
  const uint64_t seed =
      std::strtoull(arg_str(argc, argv, "--seed", "4242"), nullptr, 0);
  if (L == 0 || (BLK != 128 && BLK != 256) || L % BLK != 0 || ROWS == 0 ||
      iters_arg < 0) {
    std::fprintf(stderr,
                 "ERROR: need L a multiple of BLK in {128,256}, rows > 0, "
                 "iters >= 0 (0 = parity only, no timing)\n");
    return 2;
  }
  const uint32_t iters = uint32_t(iters_arg);

  // ---------- instance + device ----------
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "oqh-act-parity";
  app.apiVersion = VK_API_VERSION_1_1;
  if (vkEnumerateInstanceVersion) {
    uint32_t avail = VK_API_VERSION_1_1;
    if (vkEnumerateInstanceVersion(&avail) == VK_SUCCESS &&
        avail >= VK_API_VERSION_1_3)
      app.apiVersion = VK_API_VERSION_1_3;
  }
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst;
  req(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

  uint32_t ndev = 0;
  vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
  if (!ndev) die("no Vulkan physical devices");
  std::vector<VkPhysicalDevice> phys(ndev);
  vkEnumeratePhysicalDevices(inst, &ndev, phys.data());

  VkPhysicalDevice chosen = VK_NULL_HANDLE;
  for (uint32_t i = 0; i < ndev; ++i) {
    VkPhysicalDeviceSubgroupProperties sgp{};
    sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sgp;
    vkGetPhysicalDeviceProperties2(phys[i], &p2);
    const auto& pr = p2.properties;
    bool gpu = pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
    bool ok = (sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
              (sgp.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) &&
              (sgp.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
              sgp.subgroupSize == 32;
    std::fprintf(stderr, "device %u: %s type=%d subgroup=%u ops=0x%x %s\n", i,
                 pr.deviceName, int(pr.deviceType), sgp.subgroupSize,
                 sgp.supportedOperations,
                 ok ? (gpu ? "ACCEPT" : "cpu-fallback-ok") : "skip");
    if (ok && (gpu || chosen == VK_NULL_HANDLE)) {
      chosen = phys[i];
      if (gpu) break;
    }
  }
  if (!chosen) die("no Vulkan device with 32-lane subgroup shuffle");

  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(chosen, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qp(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(chosen, &nq, qp.data());
  uint32_t qfam = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i)
    if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
  if (qfam == UINT32_MAX) die("no compute queue family");

  VkPhysicalDeviceMemoryProperties mp{};
  vkGetPhysicalDeviceMemoryProperties(chosen, &mp);
  uint32_t mem_type = UINT32_MAX;
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
    auto f = mp.memoryTypes[i].propertyFlags;
    if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
        (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
      mem_type = i;
      break;
    }
  }
  if (mem_type == UINT32_MAX) die("no host-visible coherent memory type");

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi{};
  qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qi.queueFamilyIndex = qfam;
  qi.queueCount = 1;
  qi.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qi;
  VkDevice dev;
  req(vkCreateDevice(chosen, &dci, nullptr, &dev), "vkCreateDevice");
  VkQueue queue;
  vkGetDeviceQueue(dev, qfam, 0, &queue);

  // ---------- pipeline ----------
  FILE* f = std::fopen(spv_path, "rb");
  if (!f) die("cannot open spv", 2);
  std::fseek(f, 0, SEEK_END);
  long spv_len = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint32_t> spv((spv_len + 3) / 4);
  if (std::fread(spv.data(), 1, spv_len, f) != size_t(spv_len))
    die("short spv read");
  std::fclose(f);
  char spv_sha[65];
  sha256_hex(reinterpret_cast<const uint8_t*>(spv.data()), size_t(spv_len),
             spv_sha);
  std::fprintf(stderr, "provenance harness=%s spv=%s sha256=%s\n",
               OQH_BUILD_ID, spv_path, spv_sha);
  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = spv_len;
  smi.pCode = spv.data();
  VkShaderModule sm;
  req(vkCreateShaderModule(dev, &smi, nullptr, &sm), "vkCreateShaderModule");

  VkDescriptorSetLayoutBinding lb[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    lb[i].binding = i;
    lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 3;
  li.pBindings = lb;
  VkDescriptorSetLayout dsl;
  req(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl), "dsl");

  VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &dsl;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pc;
  VkPipelineLayout pl;
  req(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "pipeline layout");

  // Specialization constant 0: workgroup size = BLK/4.
  uint32_t wg_size = BLK / 4;
  VkSpecializationMapEntry sme{0, 0, sizeof(uint32_t)};
  VkSpecializationInfo spi{1, &sme, sizeof(uint32_t), &wg_size};

  VkComputePipelineCreateInfo cpi{};
  cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = sm;
  cpi.stage.pName = "main";
  cpi.stage.pSpecializationInfo = &spi;
  cpi.layout = pl;
  VkPipeline pipe;
  req(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe),
      "vkCreateComputePipelines");

  // ---------- buffers ----------
  auto make_buf = [&](VkDeviceSize bytes, void** map) -> VkBuffer {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer b;
    req(vkCreateBuffer(dev, &bi, nullptr, &b), "vkCreateBuffer");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, b, &mr);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mem_type;
    VkDeviceMemory m;
    req(vkAllocateMemory(dev, &ai, nullptr, &m), "vkAllocateMemory");
    req(vkBindBufferMemory(dev, b, m, 0), "vkBindBufferMemory");
    req(vkMapMemory(dev, m, 0, bytes, 0, map), "vkMapMemory");
    return b;
  };

  float *pa, *psg, *pout;
  VkBuffer ba = make_buf(VkDeviceSize(ROWS) * L * 4, (void**)&pa);
  VkBuffer bsg = make_buf(VkDeviceSize(L) * 4, (void**)&psg);
  VkBuffer bout = make_buf(VkDeviceSize(ROWS) * L * 4, (void**)&pout);

  // ---------- inputs (deterministic) ----------
  {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> g(0.0f, 0.5f);
    for (uint64_t i = 0; i < uint64_t(ROWS) * L; ++i) pa[i] = g(rng);
    for (uint32_t i = 0; i < L; ++i) psg[i] = (rng() & 1) ? -1.0f : 1.0f;
    std::memset(pout, 0xAB, size_t(ROWS) * L * 4);
  }

  // ---------- descriptors ----------
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo pi{};
  pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pi.maxSets = 1;
  pi.poolSizeCount = 1;
  pi.pPoolSizes = &ps;
  VkDescriptorPool dp;
  req(vkCreateDescriptorPool(dev, &pi, nullptr, &dp), "descriptor pool");
  VkDescriptorSetAllocateInfo dai{};
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = dp;
  dai.descriptorSetCount = 1;
  dai.pSetLayouts = &dsl;
  VkDescriptorSet ds;
  req(vkAllocateDescriptorSets(dev, &dai, &ds), "descriptor set");
  VkBuffer bufs[3] = {ba, bsg, bout};
  VkDescriptorBufferInfo dbi[3]{};
  VkWriteDescriptorSet wr[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    dbi[i].buffer = bufs[i];
    dbi[i].offset = 0;
    dbi[i].range = VK_WHOLE_SIZE;
    wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[i].dstSet = ds;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
    wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);

  // ---------- command buffer ----------
  VkCommandPoolCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.queueFamilyIndex = qfam;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  VkCommandPool cp;
  req(vkCreateCommandPool(dev, &cpci, nullptr, &cp), "command pool");
  VkCommandBufferAllocateInfo cbai{};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = cp;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cb;
  req(vkAllocateCommandBuffers(dev, &cbai, &cb), "command buffer");
  VkFenceCreateInfo fi{};
  fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence;
  req(vkCreateFence(dev, &fi, nullptr, &fence), "fence");

  uint32_t pcv[2] = {L, BLK};
  auto record = [&]() {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    req(vkBeginCommandBuffer(cb, &bi), "begin cb");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds,
                            0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcv);
    vkCmdDispatch(cb, ROWS * (L / BLK), 1, 1);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    req(vkEndCommandBuffer(cb), "end cb");
  };
  auto submit = [&]() {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    req(vkQueueSubmit(queue, 1, &si, fence), "submit");
    req(vkWaitForFences(dev, 1, &fence, VK_TRUE, 30u * 1000u * 1000u * 1000u),
        "fence wait");
    req(vkResetFences(dev, 1, &fence), "fence reset");
    req(vkResetCommandBuffer(cb, 0), "cb reset");
  };

  // warmup + timed runs
  record();
  submit();
  if (iters > 0) {
    std::vector<double> ts;
    ts.reserve(iters);
    for (uint32_t it = 0; it < iters; ++it) {
      auto t0 = std::chrono::steady_clock::now();
      record();
      submit();
      ts.push_back(
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    std::fprintf(
        stderr,
        "oqh_act rows=%u L=%u BLK=%u: median %.3f ms  min %.3f  max %.3f "
        "(%u iters, submit+fence wall time)\n",
        ROWS, L, BLK, ts[iters / 2], ts.front(), ts.back(), iters);
  } else {
    std::fprintf(stderr, "oqh_act rows=%u L=%u BLK=%u: iters=0 (parity only)\n",
                 ROWS, L, BLK);
  }

  // ---------- oracle + bit compare ----------
  std::vector<float> yref(size_t(ROWS) * L);
  for (uint32_t r = 0; r < ROWS; ++r)
    oracle_rotate(pa + size_t(r) * L, psg, L, BLK, yref.data() + size_t(r) * L);

  uint32_t bad = 0;
  for (uint64_t i = 0; i < uint64_t(ROWS) * L; ++i) {
    if (std::memcmp(&pout[i], &yref[i], 4) != 0) {
      if (bad < 8)
        std::fprintf(stderr,
                     "mismatch out[%llu]: gpu=%a (0x%08x) cpu=%a (0x%08x)\n",
                     (unsigned long long)i, pout[i], *(uint32_t*)&pout[i],
                     yref[i], *(uint32_t*)&yref[i]);
      ++bad;
    }
  }
  if (bad) {
    std::fprintf(stderr, "PARITY-FAIL %u/%llu words differ\n", bad,
                 (unsigned long long)(uint64_t(ROWS) * L));
    return 3;
  }
  std::fprintf(stderr,
               "PARITY-OK %llu words bit-exact (rows=%u L=%u BLK=%u)\n",
               (unsigned long long)(uint64_t(ROWS) * L), ROWS, L, BLK);
  return 0;
}
