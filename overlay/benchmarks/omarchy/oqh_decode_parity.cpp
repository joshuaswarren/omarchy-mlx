// Copyright 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// HINT8-oQh decode parity harness: dispatches oqh_decode.comp on a real
// Vulkan device and compares every output word bit-exact against a host
// float32 oracle (ascending-k accumulation). Also reports matched GPU timing.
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

const float kInvSqrtBlk = 0.08838834764831845f;  // 1/sqrt(128) rounded to f32

// ------------------------- CPU oracle --------------------------------------
// Signed block FWHT, block = 128, in-place butterflies in ascending stage
// order — the same pairings and stage order as the shader.
void oracle_fwht(float* v, const float* x, const float* sg, uint32_t K) {
  for (uint32_t base = 0; base < K; base += 128) {
    float b[128];
    for (uint32_t e = 0; e < 128; ++e) b[e] = sg[base + e] * x[base + e];
    for (uint32_t s = 1; s < 128; s <<= 1) {
      for (uint32_t e = 0; e < 128; ++e) {
        if ((e & s) == 0) {
          float a = b[e], c = b[e ^ s];
          b[e] = a + c;
          b[e ^ s] = a - c;
        }
      }
    }
    for (uint32_t e = 0; e < 128; ++e) v[base + e] = b[e] * kInvSqrtBlk;
  }
}

// Strictly ascending-k fp32 fold — the oracle contract.
void oracle_gemv_row(const float* xr, const uint32_t* wp, const float* rs,
                     uint32_t K, uint32_t N, float* y) {
  const uint32_t words = K / 8;
  for (uint32_t r = 0; r < N; ++r) {
    const float scale = rs[r];
    float acc = 0.0f;
    for (uint32_t wi = 0; wi < words; ++wi) {
      uint32_t wv = wp[r * words + wi];
      for (uint32_t c = 0; c < 8; ++c) {
        uint32_t q = (wv >> (c * 4u)) & 15u;
        float w = scale * (float(q) - 7.5f);
        acc += xr[wi * 8 + c] * w;
      }
    }
    y[r] = acc;
  }
}

// ------------------------- Vulkan bits -------------------------------------
struct Buf {
  VkBuffer b = VK_NULL_HANDLE;
  VkDeviceMemory m = VK_NULL_HANDLE;
  void* map = nullptr;
};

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

}  // namespace

int main(int argc, char** argv) {
  const char* spv_path =
      arg_str(argc, argv, "--spv",
#ifdef OQH_DECODE_SPIRV
              OQH_DECODE_SPIRV
#else
              "oqh_decode.spv"
#endif
      );
  const uint32_t K = arg_u32(argc, argv, "--K", 2560);
  const uint32_t N = arg_u32(argc, argv, "--N", 4096);
  const uint32_t ROWS = arg_u32(argc, argv, "--rows", 1);
  const uint32_t iters = arg_u32(argc, argv, "--iters", 30);
  const uint64_t seed =
      std::strtoull(arg_str(argc, argv, "--seed", "4242"), nullptr, 0);
  if (K == 0 || K % 128 != 0 || K > 4096 || N == 0 || ROWS == 0) {
    std::fprintf(stderr,
                 "ERROR: need K a multiple of 128 in (0,4096], N,rows > 0\n");
    return 2;
  }

  // ---------- instance + device ----------
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "oqh-decode-parity";
  app.apiVersion = VK_API_VERSION_1_1;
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
  uint32_t subgroup_size = 0;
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
      if (gpu || chosen == VK_NULL_HANDLE) {
        chosen = phys[i];
        subgroup_size = sgp.subgroupSize;
      }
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
  VkShaderModuleCreateInfo smi{};
  smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smi.codeSize = spv_len;
  smi.pCode = spv.data();
  VkShaderModule sm;
  req(vkCreateShaderModule(dev, &smi, nullptr, &sm), "vkCreateShaderModule");

  VkDescriptorSetLayoutBinding lb[5]{};
  for (uint32_t i = 0; i < 5; ++i) {
    lb[i].binding = i;
    lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lb[i].descriptorCount = 1;
    lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo li{};
  li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  li.bindingCount = 5;
  li.pBindings = lb;
  VkDescriptorSetLayout dsl;
  req(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl), "dsl");

  VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &dsl;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pc;
  VkPipelineLayout pl;
  req(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "pipeline layout");

  VkComputePipelineCreateInfo cpi{};
  cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = sm;
  cpi.stage.pName = "main";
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

  float *px, *psg, *prs, *py;
  uint32_t* pwp;
  VkBuffer bx = make_buf(VkDeviceSize(ROWS) * K * 4, (void**)&px);
  VkBuffer bsg = make_buf(VkDeviceSize(K) * 4, (void**)&psg);
  VkBuffer bwp = make_buf(VkDeviceSize(N) * (K / 8) * 4, (void**)&pwp);
  VkBuffer brs = make_buf(VkDeviceSize(N) * 4, (void**)&prs);
  VkBuffer by = make_buf(VkDeviceSize(ROWS) * N * 4, (void**)&py);

  // ---------- inputs (deterministic) ----------
  {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> g(0.0f, 0.5f);
    std::uniform_int_distribution<uint32_t> wgen;
    std::uniform_real_distribution<float> sgen(0.0005f, 0.02f);
    for (uint64_t i = 0; i < uint64_t(ROWS) * K; ++i) px[i] = g(rng);
    for (uint32_t i = 0; i < K; ++i) psg[i] = (rng() & 1) ? -1.0f : 1.0f;
    for (uint64_t i = 0; i < uint64_t(N) * (K / 8); ++i) pwp[i] = wgen(rng);
    for (uint32_t i = 0; i < N; ++i) prs[i] = sgen(rng);
    std::memset(py, 0xAB, size_t(ROWS) * N * 4);
  }

  // ---------- descriptors ----------
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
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
  VkBuffer bufs[5] = {bx, bsg, bwp, brs, by};
  VkDescriptorBufferInfo dbi[5]{};
  VkWriteDescriptorSet wr[5]{};
  for (uint32_t i = 0; i < 5; ++i) {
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
  vkUpdateDescriptorSets(dev, 5, wr, 0, nullptr);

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

  uint32_t pcv[4] = {ROWS, N, K, 128u};
  auto record = [&]() {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    req(vkBeginCommandBuffer(cb, &bi), "begin cb");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds,
                            0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pcv);
    vkCmdDispatch(cb, (N + 31) / 32, ROWS, 1);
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
  std::fprintf(stderr,
               "oqh_decode rows=%u K=%u N=%u: median %.3f ms  min %.3f  max %.3f "
               "(%u iters, submit+fence wall time)\n",
               ROWS, K, N, ts[iters / 2], ts.front(), ts.back(), iters);

  // ---------- oracle + bit compare ----------
  std::vector<float> xr(size_t(ROWS) * K), yref(size_t(ROWS) * N);
  for (uint32_t r = 0; r < ROWS; ++r)
    oracle_fwht(xr.data() + size_t(r) * K, px + size_t(r) * K, psg, K);
  for (uint32_t r = 0; r < ROWS; ++r)
    oracle_gemv_row(xr.data() + size_t(r) * K, pwp, prs, K, N,
                    yref.data() + size_t(r) * N);

  uint32_t bad = 0;
  for (uint64_t i = 0; i < uint64_t(ROWS) * N; ++i) {
    if (std::memcmp(&py[i], &yref[i], 4) != 0) {
      if (bad < 8)
        std::fprintf(stderr, "mismatch y[%llu]: gpu=%a (0x%08x) cpu=%a (0x%08x)\n",
                     (unsigned long long)i, py[i], *(uint32_t*)&py[i], yref[i],
                     *(uint32_t*)&yref[i]);
      ++bad;
    }
  }
  if (bad) {
    std::fprintf(stderr, "PARITY-FAIL %u/%llu words differ\n", bad,
                 (unsigned long long)(uint64_t(ROWS) * N));
    return 3;
  }
  std::fprintf(stderr, "PARITY-OK %llu words bit-exact (rows=%u K=%u N=%u)\n",
               (unsigned long long)(uint64_t(ROWS) * N), ROWS, K, N);
  return 0;
}
