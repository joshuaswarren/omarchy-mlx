// Copyright 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Prefill GEMM (gemm.comp) parity + ABBA harness: dispatches one or two SPIR-V
// builds of the same kernel on a real Vulkan device, checks both against a
// host float32 oracle and against each other (bit-exact), then reports matched
// interleaved A/B/A/B wall timings. --batch N times N dispatches per submit
// and reports per-dispatch times, so host record/submit/fence-wait overhead
// stops compressing device speedups. Runs on any compute-capable device
// (no subgroup requirement), including software Vulkan stacks.
//
// Exit: 0 ok, 1 runtime error, 2 usage error, 3 parity failure.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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

const char* arg_str(int argc, char** argv, const char* key,
                    const char* fallback) {
  for (int i = 1; i + 1 < argc; ++i)
    if (!std::strcmp(argv[i], key)) return argv[i + 1];
  return fallback;
}
bool arg_flag(int argc, char** argv, const char* key) {
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], key)) return true;
  return false;
}
uint32_t arg_u32(int argc, char** argv, const char* key, uint32_t fallback) {
  const char* v = arg_str(argc, argv, key, nullptr);
  return v ? uint32_t(std::strtoul(v, nullptr, 0)) : fallback;
}

// ------------------------- host fp16 ---------------------------------------
// Round-half-up (ties away from zero) float -> IEEE half bits (software,
// portable). NOT round-to-nearest-even: an exact tie rounds up, where the
// hardware conversion behind GLSL packHalf2x16 rounds to even. Fine here
// (the oracle is fed from the decoded stored bits, never from these
// pre-rounding floats), but do not copy this routine as a packHalf2x16
// reference converter.
uint16_t f32_to_f16_bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = int((x >> 23) & 0xFF) - 127 + 15;
  uint32_t man = x & 0x7FFFFFu;
  if (((x >> 23) & 0xFF) == 0xFF)  // inf/nan
    return uint16_t(sign | (man ? 0x7E00u : 0x7C00u));
  if (exp >= 0x1F) return uint16_t(sign | 0x7C00u);  // overflow -> inf
  if (exp <= 0) {  // subnormal or zero
    if (exp < -10) return uint16_t(sign);
    man |= 0x800000u;
    uint32_t bits = man >> uint32_t(14 - exp);
    if ((man >> uint32_t(13 - exp)) & 1u) bits += 1u;  // round half up
    return uint16_t(sign | bits);
  }
  uint32_t bits = sign | (uint32_t(exp) << 10) | (man >> 13);
  if (man & 0x1000u) bits += 1u;  // round half up (NOT packHalf2x16 RNE)
  return uint16_t(bits);
}
float f16_bits_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t man = h & 0x3FFu;
  float f;
  uint32_t x;
  if (exp == 0) {
    f = std::ldexp(float(man), -24);
    std::memcpy(&x, &f, 4);
    x |= sign;
  } else if (exp == 0x1F) {
    x = sign | 0x7F800000u | (man << 13);
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (man << 13);
  }
  std::memcpy(&f, &x, 4);
  return f;
}

// ------------------------- CPU oracle --------------------------------------
// Ascending-k fp32 accumulation, one pair at a time, matching the shader's
// per-output-element order. Values come from the same decoded inputs the GPU
// sees (fp16 inputs are unpacked exactly).
void oracle_gemm(const float* a, const float* w, float* c, uint32_t M,
                 uint32_t N, uint32_t K) {
  for (uint32_t r = 0; r < M; ++r) {
    for (uint32_t cc = 0; cc < N; ++cc) {
      float acc = 0.0f;
      for (uint32_t k = 0; k + 1 < K; k += 2) {
        acc += a[r * K + k] * w[cc * K + k] +
               a[r * K + k + 1] * w[cc * K + k + 1];
      }
      c[r * N + cc] = acc;
    }
  }
}

struct Buf {
  VkBuffer b = VK_NULL_HANDLE;
  VkDeviceMemory m = VK_NULL_HANDLE;
};

struct Arm {
  const char* path;
  VkPipeline pipe = VK_NULL_HANDLE;
};

}  // namespace

int main(int argc, char** argv) {
  const char* spv_a = arg_str(argc, argv, "--spv-a", nullptr);
  const char* spv_b = arg_str(argc, argv, "--spv-b", nullptr);
  const uint32_t M = arg_u32(argc, argv, "--m", 512);
  const uint32_t N = arg_u32(argc, argv, "--n", 512);
  const uint32_t K = arg_u32(argc, argv, "--k", 512);
  const uint32_t iters = arg_u32(argc, argv, "--iters", 5);
  const uint32_t reps = arg_u32(argc, argv, "--reps", 5);
  const uint32_t batch = arg_u32(argc, argv, "--batch", 1);
  const bool fp16 = arg_flag(argc, argv, "--fp16");
  const bool base = arg_flag(argc, argv, "--base");
  const uint64_t seed =
      std::strtoull(arg_str(argc, argv, "--seed", "4242"), nullptr, 0);
  if (!spv_a || !M || !N || !K || (K % 4u) || !iters || !reps || !batch) {
    std::fprintf(stderr,
                 "usage: gemm_prefill_abba --spv-a old.spv [--spv-b new.spv] "
                 "[--m M --n N --k K] [--iters n --reps n] [--batch n] "
                 "[--base] [--fp16] [--seed s]\n"
                 "  requires --spv-a, M,N>0, K%%4==0, iters>0, reps>0, "
                 "batch>0\n"
                 "  --batch n: time n dispatches per submit, report "
                 "per-dispatch times (amortizes host record/submit/fence-wait "
                 "overhead; default 1 = one dispatch per sample)\n"
                 "  --base: both arms are base single-buffered builds, so the "
                 "shared-memory gate checks the base footprint instead of the "
                 "double-buffered one\n");
    return 2;
  }

  // ---------- instance + device ----------
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "gemm-prefill-abba";
  app.apiVersion = VK_API_VERSION_1_1;
  uint32_t avail = VK_API_VERSION_1_1;
  if (vkEnumerateInstanceVersion(&avail) == VK_SUCCESS &&
      avail >= VK_API_VERSION_1_3)
    app.apiVersion = VK_API_VERSION_1_3;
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
  VkPhysicalDeviceProperties chosen_props{};
  for (uint32_t i = 0; i < ndev; ++i) {
    VkPhysicalDeviceSubgroupProperties sgp{};
    sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sgp;
    vkGetPhysicalDeviceProperties2(phys[i], &p2);
    const auto& pr = p2.properties;
    std::fprintf(stderr,
                 "device %u: %s type=%d subgroup=%u shared=%uKB\n", i,
                 pr.deviceName, int(pr.deviceType), sgp.subgroupSize,
                 pr.limits.maxComputeSharedMemorySize / 1024u);
    if (chosen == VK_NULL_HANDLE ||
        (pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU &&
         chosen_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)) {
      chosen = phys[i];
      chosen_props = pr;
    }
  }
  // The double-buffered shader needs 17,536 B (fp16: two uvec2 banks
  // 2*64*9 + 2*8*65 words) or 18,560 B (fp32: two vec4 banks 2*64*5 +
  // 2*4*65 words) of workgroup shared memory. The base single-buffered
  // shader needs 8,512 B (fp16: sa[64][17] + tb[16][65] uint) or 17,024 B
  // (fp32: the same layout in vec2). --base says both arms are base builds,
  // so the gate checks the base footprint instead of demanding the
  // double-buffered one.
  const uint32_t shared_need =
      base ? (fp16 ? 8512u : 17024u) : (fp16 ? 17536u : 18560u);
  if (chosen_props.limits.maxComputeSharedMemorySize < shared_need) {
    std::fprintf(stderr,
                 "ERROR: device shared limit %uB is under the %uB the %s %s "
                 "build needs\n",
                 chosen_props.limits.maxComputeSharedMemorySize,
                 shared_need, base ? "base" : "double-buffered",
                 fp16 ? "fp16" : "fp32");
    vkDestroyInstance(inst, nullptr);
    return 1;
  }

  bool fp16_ok = false;
  if (fp16) {
    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &next, nullptr);
    std::vector<VkExtensionProperties> exts(next);
    vkEnumerateDeviceExtensionProperties(chosen, nullptr, &next, exts.data());
    for (const auto& e : exts)
      if (!std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME))
        fp16_ok = true;
    VkPhysicalDeviceShaderFloat16Int8Features f16f{};
    f16f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f16f;
    vkGetPhysicalDeviceFeatures2(chosen, &f2);
    fp16_ok = fp16_ok && f16f.shaderFloat16;
    if (!fp16_ok)
      die("device lacks VK_KHR_shader_float16_int8 shaderFloat16");
  }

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
  VkPhysicalDeviceShaderFloat16Int8Features f16en{};
  f16en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  f16en.shaderFloat16 = fp16;
  VkPhysicalDeviceFeatures2 df2{};
  df2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  df2.pNext = &f16en;
  const char* dev_exts[] = {VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME};
  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  // Chaining Float16Int8 features is only valid when the extension is
  // enabled; an fp32 run leaves pNext null.
  dci.pNext = fp16 ? &df2 : nullptr;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qi;
  if (fp16) {
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;
  }
  VkDevice dev;
  req(vkCreateDevice(chosen, &dci, nullptr, &dev), "vkCreateDevice");
  VkQueue queue;
  vkGetDeviceQueue(dev, qfam, 0, &queue);

  // ---------- pipelines ----------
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
  VkPipelineLayoutCreateInfo pli{};
  pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &dsl;
  VkPipelineLayout pl;
  req(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "pipeline layout");

  uint32_t spec[3] = {M, N, K};
  VkSpecializationMapEntry sme[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    sme[i].constantID = i;
    sme[i].offset = i * 4;
    sme[i].size = 4;
  }
  VkSpecializationInfo sinfo{};
  sinfo.mapEntryCount = 3;
  sinfo.pMapEntries = sme;
  sinfo.dataSize = sizeof(spec);
  sinfo.pData = spec;

  std::vector<Arm> arms;
  for (const char* path : {spv_a, spv_b}) {
    if (!path) continue;
    FILE* f = std::fopen(path, "rb");
    if (!f) die("cannot open spv", 2);
    std::fseek(f, 0, SEEK_END);
    long len = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> spv((len + 3) / 4);
    if (std::fread(spv.data(), 1, len, f) != size_t(len))
      die("short spv read");
    std::fclose(f);
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = len;
    smi.pCode = spv.data();
    VkShaderModule sm;
    req(vkCreateShaderModule(dev, &smi, nullptr, &sm),
        "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = "main";
    cpi.stage.pSpecializationInfo = &sinfo;
    cpi.layout = pl;
    Arm a{path};
    req(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr,
                                 &a.pipe),
        "vkCreateComputePipelines");
    arms.push_back(a);
    vkDestroyShaderModule(dev, sm, nullptr);
  }

  // ---------- buffers ----------
  const VkDeviceSize a_bytes = VkDeviceSize(M) * K * (fp16 ? 2 : 4);
  const VkDeviceSize w_bytes = VkDeviceSize(N) * K * (fp16 ? 2 : 4);
  const VkDeviceSize c_bytes = VkDeviceSize(M) * N * 4;
  auto make_buf = [&](VkDeviceSize bytes) -> Buf {
    Buf r;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    req(vkCreateBuffer(dev, &bi, nullptr, &r.b), "vkCreateBuffer");
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev, r.b, &mr);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mem_type;
    req(vkAllocateMemory(dev, &ai, nullptr, &r.m), "vkAllocateMemory");
    req(vkBindBufferMemory(dev, r.b, r.m, 0), "vkBindBufferMemory");
    return r;
  };
  Buf ba = make_buf(a_bytes), bw = make_buf(w_bytes), bc = make_buf(c_bytes);
  float* pa;
  float* pw;
  float* pc;
  void* raw;
  req(vkMapMemory(dev, ba.m, 0, a_bytes, 0, &raw), "map a");
  pa = (float*)raw;
  req(vkMapMemory(dev, bw.m, 0, w_bytes, 0, &raw), "map w");
  pw = (float*)raw;
  req(vkMapMemory(dev, bc.m, 0, c_bytes, 0, &raw), "map c");
  pc = (float*)raw;

  // decoded fp32 views used by the oracle (for fp16 these are the half values)
  std::vector<float> a_dec(size_t(M) * K), w_dec(size_t(N) * K);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> uf(-0.5f, 0.5f);
  if (!fp16) {
    for (size_t i = 0; i < a_dec.size(); ++i) a_dec[i] = uf(rng);
    for (size_t i = 0; i < w_dec.size(); ++i) w_dec[i] = uf(rng);
    std::memcpy(pa, a_dec.data(), a_bytes);
    std::memcpy(pw, w_dec.data(), w_bytes);
  } else {
    uint32_t* pa32 = (uint32_t*)pa;
    uint32_t* pw32 = (uint32_t*)pw;
    for (size_t i = 0; i < a_dec.size() / 2; ++i) {
      float lo = uf(rng), hi = uf(rng);
      a_dec[2 * i] = f16_bits_to_f32(f32_to_f16_bits(lo));
      a_dec[2 * i + 1] = f16_bits_to_f32(f32_to_f16_bits(hi));
      pa32[i] = uint32_t(f32_to_f16_bits(a_dec[2 * i])) |
                (uint32_t(f32_to_f16_bits(a_dec[2 * i + 1])) << 16);
    }
    for (size_t i = 0; i < w_dec.size() / 2; ++i) {
      float lo = uf(rng), hi = uf(rng);
      w_dec[2 * i] = f16_bits_to_f32(f32_to_f16_bits(lo));
      w_dec[2 * i + 1] = f16_bits_to_f32(f32_to_f16_bits(hi));
      pw32[i] = uint32_t(f32_to_f16_bits(w_dec[2 * i])) |
                (uint32_t(f32_to_f16_bits(w_dec[2 * i + 1])) << 16);
    }
  }

  // ---------- descriptors ----------
  VkDescriptorPoolSize ps{};
  ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  ps.descriptorCount = 3;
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
  VkDescriptorBufferInfo dbi[3] = {
      {ba.b, 0, a_bytes}, {bw.b, 0, w_bytes}, {bc.b, 0, c_bytes}};
  VkWriteDescriptorSet wr[3]{};
  for (uint32_t i = 0; i < 3; ++i) {
    wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[i].dstSet = ds;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
    wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);

  // ---------- commands ----------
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

  const uint32_t gx = (N + 63) / 64, gy = (M + 63) / 64;
  auto record = [&](VkPipeline pipe, uint32_t count) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    req(vkBeginCommandBuffer(cb, &bi), "begin cb");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds,
                            0, nullptr);
    for (uint32_t di = 0; di < count; ++di) vkCmdDispatch(cb, gx, gy, 1);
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
    req(vkWaitForFences(dev, 1, &fence, VK_TRUE, 60ull * 1000u * 1000u * 1000u),
        "fence wait");
    req(vkResetFences(dev, 1, &fence), "fence reset");
    req(vkResetCommandBuffer(cb, 0), "cb reset");
  };

  // ---------- correctness: run every arm, oracle + cross-bit compare --------
  std::vector<float> cref(size_t(M) * N);
  oracle_gemm(a_dec.data(), w_dec.data(), cref.data(), M, N, K);

  std::vector<std::vector<float>> cgot(arms.size());
  for (size_t ai = 0; ai < arms.size(); ++ai) {
    std::memset(pc, 0xEE, c_bytes);
    record(arms[ai].pipe, 1);
    submit();
    cgot[ai].assign(pc, pc + size_t(M) * N);
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < cref.size(); ++i) {
      double d = std::fabs(double(cgot[ai][i]) - double(cref[i]));
      // std::max would silently ignore NaN, even for a whole invalid arm.
      if (!std::isfinite(d)) {
        std::fprintf(stderr, "PARITY-FAIL arm %zu: non-finite error at %zu\n", ai, i);
        return 3;
      }
      max_abs = std::max(max_abs, d);
      max_rel = std::max(max_rel, d / std::max(1e-3, double(std::fabs(cref[i]))));
    }
    std::fprintf(stderr,
                 "arm %zu (%s): oracle max_abs=%.3e max_rel=%.3e\n", ai,
                 arms[ai].path, max_abs, max_rel);
    if (max_abs > 0.05) {
      std::fprintf(stderr, "PARITY-FAIL arm %zu vs host oracle\n", ai);
      return 3;
    }
  }
  if (arms.size() == 2) {
    uint32_t bad = 0;
    for (size_t i = 0; i < cref.size(); ++i)
      if (std::memcmp(&cgot[0][i], &cgot[1][i], 4) != 0) ++bad;
    if (bad) {
      std::fprintf(stderr, "PARITY-FAIL %u/%llu words differ between arms\n",
                   bad, (unsigned long long)cref.size());
      return 3;
    }
    std::fprintf(stderr, "VARIANT-PARITY-OK %llu words bit-exact\n",
                 (unsigned long long)cref.size());
  }

  // ---------- ABBA timing ---------------------------------------------------
  // Each sample's wall time covers record + submit + fence-wait; --batch N
  // amortizes that host overhead across N dispatches and reports the
  // per-dispatch time instead.
  std::vector<std::vector<double>> ts(arms.size());
  for (auto& v : ts) v.reserve(size_t(reps) * iters);
  for (uint32_t rep = 0; rep < reps; ++rep) {
    for (uint32_t pass = 0; pass < 2; ++pass) {
      for (size_t ai = 0; ai < arms.size(); ++ai) {
        size_t idx = pass ? arms.size() - 1 - ai : ai;  // A,B then B,A
        for (uint32_t it = 0; it < iters; ++it) {
          auto t0 = std::chrono::steady_clock::now();
          record(arms[idx].pipe, batch);
          submit();
          ts[idx].push_back(
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count() /
              double(batch));
        }
      }
    }
  }
  for (size_t ai = 0; ai < arms.size(); ++ai) {
    std::sort(ts[ai].begin(), ts[ai].end());
    std::fprintf(stderr,
                 "arm %zu (%s): median %.3f ms%s  min %.3f  max %.3f  "
                 "(%zu samples, %u dispatch/sample)\n",
                 ai, arms[ai].path, ts[ai][ts[ai].size() / 2],
                 batch > 1 ? "/dispatch" : "", ts[ai].front(), ts[ai].back(),
                 ts[ai].size(), batch);
  }
  if (arms.size() == 2)
    std::fprintf(stderr, "ABBA speedup B-vs-A: %.3fx (median)\n",
                 ts[0][ts[0].size() / 2] / ts[1][ts[1].size() / 2]);
  return 0;
}
