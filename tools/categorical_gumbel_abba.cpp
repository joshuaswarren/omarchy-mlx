// SPDX-License-Identifier: MIT
// CategoricalGumbelChunk + ArgReduceCombine bit-exact parity and Vulkan GPU
// timestamp ABBA harness (base origin/main SPIR-V vs candidate SPIR-V).
//
// Usage:
//   categorical_gumbel_abba [--allow-cpu] <base.spv> <cand.spv> <combine.spv> \
//       <dtype:f32|f16|bf16> <rows> <vocab> <mode:topk20|topk40|topp05|dense|edge> \
//       <cycles> <reps>

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void ok(VkResult r) {
  if (r != VK_SUCCESS) {
    throw std::runtime_error("VkResult=" + std::to_string(r));
  }
}

struct Params {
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
static_assert(sizeof(Params) == 60);

static uint16_t f32_to_bf16(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  if ((b & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((b >> 16) | 0x40u);
  }
  uint32_t rb = 0x7fffu + ((b >> 16) & 1u);
  return static_cast<uint16_t>((b + rb) >> 16);
}

static uint16_t f32_to_f16(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  uint32_t sign = (b >> 16) & 0x8000u;
  uint32_t exp = (b >> 23) & 0xffu;
  uint32_t mant = b & 0x7fffffu;
  if (exp == 0xffu) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
  }
  int32_t e = static_cast<int32_t>(exp) - 127 + 15;
  if (e >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - e);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) |
                               ((mant + 0x1000u) >> 13));
}

struct Harness {
  VkInstance instance{};
  VkPhysicalDevice phys{};
  VkDevice dev{};
  VkQueue queue{};
  VkCommandPool pool{};
  VkCommandBuffer cmd{};
  VkDescriptorPool descriptors{};
  VkQueryPool ticks{};
  VkPhysicalDeviceMemoryProperties mem{};
  VkPhysicalDeviceProperties props{};
  uint32_t timestamp_bits = 0;

  struct Buffer {
    VkBuffer b;
    VkDeviceMemory m;
    void* ptr;
    size_t n;
  };
  struct Pipe {
    VkPipeline p;
    VkPipelineLayout l;
    VkDescriptorSet s;
    VkDescriptorSetLayout d;
  };
  std::vector<Buffer> buffers;
  std::vector<Pipe> pipes;

  explicit Harness(bool allow_cpu, bool need_f16, bool need_i16) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ic.pApplicationInfo = &ai;
    ok(vkCreateInstance(&ic, nullptr, &instance));
    uint32_t n = 0;
    ok(vkEnumeratePhysicalDevices(instance, &n, nullptr));
    if (!n) throw std::runtime_error("no Vulkan physical device");
    std::vector<VkPhysicalDevice> devs(n);
    ok(vkEnumeratePhysicalDevices(instance, &n, devs.data()));
    phys = devs[0];
    for (auto d : devs) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(d, &p);
      if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
        phys = d;
        break;
      }
    }
    vkGetPhysicalDeviceProperties(phys, &props);
    if (!allow_cpu && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
      throw std::runtime_error("refusing software Vulkan without --allow-cpu");
    }
    vkGetPhysicalDeviceMemoryProperties(phys, &mem);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qp(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qp.data());
    uint32_t family = 0;
    while (family < n && !(qp[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      ++family;
    }
    if (family == n) throw std::runtime_error("no compute queue");
    timestamp_bits = qp[family].timestampValidBits;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = family;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;

    VkPhysicalDeviceFeatures f{};
    if (need_i16) f.shaderInt16 = VK_TRUE;
    VkPhysicalDeviceShaderFloat16Int8Features f16_arith{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    if (need_f16) f16_arith.shaderFloat16 = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures f16_stor{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    if (need_f16 || need_i16) {
      f16_stor.storageBuffer16BitAccess = VK_TRUE;
    }
    f16_stor.pNext = &f16_arith;

    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dc.queueCreateInfoCount = 1;
    dc.pQueueCreateInfos = &q;
    dc.pEnabledFeatures = &f;
    dc.pNext = (need_f16 || need_i16) ? &f16_stor : nullptr;
    ok(vkCreateDevice(phys, &dc, nullptr, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.queueFamilyIndex = family;
    ok(vkCreateCommandPool(dev, &cp, nullptr, &pool));
    VkCommandBufferAllocateInfo ca{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = pool;
    ca.commandBufferCount = 1;
    ok(vkAllocateCommandBuffers(dev, &ca, &cmd));

    VkDescriptorPoolSize ds{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
    VkDescriptorPoolCreateInfo dp{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = 8;
    dp.poolSizeCount = 1;
    dp.pPoolSizes = &ds;
    ok(vkCreateDescriptorPool(dev, &dp, nullptr, &descriptors));

    if (timestamp_bits > 0) {
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = 2;
      ok(vkCreateQueryPool(dev, &qi, nullptr, &ticks));
    }
  }

  Buffer buf(size_t bytes) {
    Buffer b{};
    b.n = std::max<size_t>(bytes, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = b.n;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    ok(vkCreateBuffer(dev, &bi, nullptr, &b.b));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.b, &req);
    const auto pref = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const auto fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t idx = mem.memoryTypeCount;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (mem.memoryTypes[i].propertyFlags & pref) == pref) {
        idx = i;
        break;
      }
    }
    if (idx == mem.memoryTypeCount) {
      for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (mem.memoryTypes[i].propertyFlags & fallback) == fallback) {
          idx = i;
          break;
        }
      }
    }
    if (idx == mem.memoryTypeCount) {
      throw std::runtime_error("no host-visible coherent memory type");
    }
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ma.memoryTypeIndex = idx;
    ma.allocationSize = req.size;
    ok(vkAllocateMemory(dev, &ma, nullptr, &b.m));
    ok(vkBindBufferMemory(dev, b.b, b.m, 0));
    ok(vkMapMemory(dev, b.m, 0, b.n, 0, &b.ptr));
    buffers.push_back(b);
    return b;
  }

  Pipe pipe(const std::string& path, std::initializer_list<Buffer> bufs) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("open failed: " + path);
    auto end = in.tellg();
    if (end <= 0 || end % 4 != 0) throw std::runtime_error("bad SPIR-V");
    size_t nbytes = static_cast<size_t>(end);
    in.seekg(0);
    std::vector<uint32_t> words(nbytes / 4);
    if (!in.read(reinterpret_cast<char*>(words.data()), nbytes)) {
      throw std::runtime_error("read failed");
    }
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    si.codeSize = nbytes;
    si.pCode = words.data();
    VkShaderModule shader;
    ok(vkCreateShaderModule(dev, &si, nullptr, &shader));
    Pipe p{};
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    uint32_t idx = 0;
    for (size_t i = 0; i < bufs.size(); ++i) {
      bindings.push_back({idx++, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                          VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    }
    VkDescriptorSetLayoutCreateInfo dl{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = static_cast<uint32_t>(bindings.size());
    dl.pBindings = bindings.data();
    ok(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &p.d));

    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
    VkPipelineLayoutCreateInfo li{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &p.d;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &range;
    ok(vkCreatePipelineLayout(dev, &li, nullptr, &p.l));

    VkComputePipelineCreateInfo pi{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pi.layout = p.l;
    pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pi.stage.module = shader;
    pi.stage.pName = "main";
    ok(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &p.p));
    vkDestroyShaderModule(dev, shader, nullptr);

    VkDescriptorSetAllocateInfo da{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = descriptors;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &p.d;
    ok(vkAllocateDescriptorSets(dev, &da, &p.s));

    idx = 0;
    for (auto b : bufs) {
      VkDescriptorBufferInfo info{b.b, 0, b.n};
      VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr.dstSet = p.s;
      wr.dstBinding = idx++;
      wr.descriptorCount = 1;
      wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      wr.pBufferInfo = &info;
      vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
    }
    pipes.push_back(p);
    return p;
  }

  void dispatch_cmd(Pipe p, const Params& pc, uint32_t gx) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.l, 0, 1, &p.s, 0, nullptr);
    vkCmdPushConstants(
        cmd, p.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
  }

  template <class F>
  double run_timed(F f, uint32_t reps) {
    ok(vkResetCommandPool(dev, pool, 0));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ok(vkBeginCommandBuffer(cmd, &begin));
    if (timestamp_bits > 0) {
      vkCmdResetQueryPool(cmd, ticks, 0, 2);
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ticks, 0);
    }
    for (uint32_t i = 0; i < reps; ++i) {
      f();
    }
    if (timestamp_bits > 0) {
      vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ticks, 1);
    }
    ok(vkEndCommandBuffer(cmd));
    VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    sub.commandBufferCount = 1;
    sub.pCommandBuffers = &cmd;
    ok(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
    ok(vkQueueWaitIdle(queue));
    if (timestamp_bits == 0) return 0.0;
    uint64_t t[2];
    ok(vkGetQueryPoolResults(
        dev, ticks, 0, 2, sizeof(t), t, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t mask = timestamp_bits == 64 ? ~uint64_t(0)
                                         : ((uint64_t(1) << timestamp_bits) - 1);
    return static_cast<double>((t[1] - t[0]) & mask) *
           static_cast<double>(props.limits.timestampPeriod) /
           static_cast<double>(reps) / 1000.0;
  }

  ~Harness() {
    for (auto p : pipes) {
      vkDestroyPipeline(dev, p.p, nullptr);
      vkDestroyPipelineLayout(dev, p.l, nullptr);
      vkDestroyDescriptorSetLayout(dev, p.d, nullptr);
    }
    for (auto b : buffers) {
      vkUnmapMemory(dev, b.m);
      vkDestroyBuffer(dev, b.b, nullptr);
      vkFreeMemory(dev, b.m, nullptr);
    }
    if (ticks) vkDestroyQueryPool(dev, ticks, nullptr);
    vkDestroyDescriptorPool(dev, descriptors, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
  }
};

int main(int argc, char** argv) try {
  int argi = 1;
  bool allow_cpu = false;
  if (argi < argc && std::string(argv[argi]) == "--allow-cpu") {
    allow_cpu = true;
    ++argi;
  }
  if (argc - argi != 9) {
    std::cerr << "usage: categorical_gumbel_abba [--allow-cpu] base.spv cand.spv "
                 "combine.spv f32|f16|bf16 rows vocab mode cycles reps\n";
    return 2;
  }
  std::string base_spv = argv[argi++];
  std::string cand_spv = argv[argi++];
  std::string comb_spv = argv[argi++];
  std::string dtype = argv[argi++];
  uint32_t rows = static_cast<uint32_t>(std::stoul(argv[argi++]));
  uint32_t vocab = static_cast<uint32_t>(std::stoul(argv[argi++]));
  std::string mode = argv[argi++];
  uint32_t cycles = static_cast<uint32_t>(std::stoul(argv[argi++]));
  uint32_t reps = static_cast<uint32_t>(std::stoul(argv[argi++]));

  bool need_f16 = (dtype == "f16");
  bool need_i16 = (dtype == "bf16");
  size_t elem_bytes = (dtype == "f32") ? 4 : 2;
  Harness h(allow_cpu, need_f16, need_i16);

  constexpr uint32_t kChunk = 4096u;
  uint32_t base_chunks = (vocab + kChunk - 1u) / kChunk;
  bool cand_paired = (rows == 1u && vocab >= 2u);
  uint32_t cand_span = cand_paired ? (vocab / 2u) : vocab;
  uint32_t cand_chunks = (cand_span + kChunk - 1u) / kChunk;

  auto key_buf = h.buf(8);
  auto logits_buf = h.buf(size_t(rows) * vocab * elem_bytes);
  auto part_a = h.buf(size_t(rows) * base_chunks * 8);
  auto part_b = h.buf(size_t(rows) * cand_chunks * 8);
  auto out_a = h.buf(size_t(rows) * 4);
  auto out_b = h.buf(size_t(rows) * 4);

  auto pipe_a = h.pipe(base_spv, {key_buf, logits_buf, part_a});
  auto pipe_b = h.pipe(cand_spv, {key_buf, logits_buf, part_b});
  auto comb_a = h.pipe(comb_spv, {part_a, out_a});
  auto comb_b = h.pipe(comb_spv, {part_b, out_b});

  uint32_t* key_p = static_cast<uint32_t*>(key_buf.ptr);
  key_p[0] = 0x13579bdfu;
  key_p[1] = 0x2468ace0u;

  std::vector<float> host_logits(size_t(rows) * vocab);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float pos_inf = std::numeric_limits<float>::infinity();
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(-4.0f, 3.0f);

  auto fill_logits = [&](const std::string& m, uint32_t seed_salt) {
    rng.seed(42u + seed_salt);
    if (m == "dense") {
      for (auto& x : host_logits) x = dist(rng);
    } else if (m == "all_neginf") {
      std::fill(host_logits.begin(), host_logits.end(), neg_inf);
    } else if (m == "edge") {
      std::fill(host_logits.begin(), host_logits.end(), neg_inf);
      for (uint32_t r = 0; r < rows; ++r) {
        size_t off = size_t(r) * vocab;
        if (vocab > 5) {
          host_logits[off + 3] = -1.0f;
          host_logits[off + vocab / 2] = 0.25f;
          host_logits[off + vocab - 1] = 0.25f;
          if (seed_salt == 1) {
            host_logits[off + 19] = pos_inf;
            host_logits[off + vocab - 7] = pos_inf;
          } else if (seed_salt == 2) {
            host_logits[off + 23] = qnan;
            host_logits[off + vocab - 11] = qnan;
          }
        } else {
          host_logits[off] = 0.0f;
        }
      }
    } else {
      std::fill(host_logits.begin(), host_logits.end(), neg_inf);
      uint32_t active = (m == "topk20") ? 20u : (m == "topk40") ? 40u : std::max(1u, vocab / 200u);
      for (uint32_t r = 0; r < rows; ++r) {
        size_t off = size_t(r) * vocab;
        for (uint32_t j = 0; j < active; ++j) {
          uint32_t idx = rng() % vocab;
          host_logits[off + idx] = dist(rng);
        }
      }
    }
    if (dtype == "f32") {
      std::memcpy(logits_buf.ptr, host_logits.data(), host_logits.size() * 4);
    } else if (dtype == "f16") {
      auto* dst = static_cast<uint16_t*>(logits_buf.ptr);
      for (size_t i = 0; i < host_logits.size(); ++i) dst[i] = f32_to_f16(host_logits[i]);
    } else {
      auto* dst = static_cast<uint16_t*>(logits_buf.ptr);
      for (size_t i = 0; i < host_logits.size(); ++i) dst[i] = f32_to_bf16(host_logits[i]);
    }
  };

  Params pa{};
  pa.count = rows * base_chunks;
  pa.operation = 1u;
  pa.lhs_size = rows * vocab;
  pa.reduce_size = vocab;
  pa.output_size = rows;
  pa.matrix_m = kChunk;
  pa.matrix_n = base_chunks;
  pa.flags = 0u;

  Params pb = pa;
  pb.count = rows * cand_chunks;
  pb.matrix_n = cand_chunks;
  pb.flags = cand_paired ? 1u : 0u;

  auto run_a = [&]() {
    h.dispatch_cmd(pipe_a, pa, pa.count);
    h.dispatch_cmd(comb_a, pa, rows);
  };
  auto run_b = [&]() {
    h.dispatch_cmd(pipe_b, pb, pb.count);
    h.dispatch_cmd(comb_b, pb, rows);
  };

  // Parity sweep across multiple seeds and edge distributions.
  std::vector<std::string> parity_modes =
      (mode == "edge") ? std::vector<std::string>{"edge", "all_neginf", "topk20", "dense"}
                       : std::vector<std::string>{mode, "all_neginf", "edge"};
  uint32_t parity_checks = 0;
  for (const auto& pm : parity_modes) {
    for (uint32_t s = 0; s < 3; ++s) {
      key_p[0] = 0x13579bdfu + s * 101u;
      key_p[1] = 0x2468ace0u + s * 313u;
      fill_logits(pm, s);
      h.run_timed(run_a, 1);
      h.run_timed(run_b, 1);
      auto* ra = static_cast<uint32_t*>(out_a.ptr);
      auto* rb = static_cast<uint32_t*>(out_b.ptr);
      for (uint32_t r = 0; r < rows; ++r) {
        if (ra[r] != rb[r]) {
          std::cerr << "PARITY_FAIL dtype=" << dtype << " rows=" << rows
                    << " vocab=" << vocab << " mode=" << pm << " seed=" << s
                    << " row=" << r << " base=" << ra[r] << " cand=" << rb[r]
                    << "\n";
          return 1;
        }
      }
      ++parity_checks;
    }
  }

  if (cycles == 0 || reps == 0) {
    std::cout << "PARITY_OK device=\"" << h.props.deviceName << "\" dtype=" << dtype
              << " rows=" << rows << " vocab=" << vocab << " mode=" << mode
              << " checks=" << parity_checks << "\n";
    return 0;
  }

  // Warmup + ABBA GPU timestamp measurement on requested workload.
  key_p[0] = 0x13579bdfu;
  key_p[1] = 0x2468ace0u;
  fill_logits(mode, 0);
  h.run_timed(run_a, 4);
  h.run_timed(run_b, 4);

  std::vector<double> a_us, b_us, ratios;
  for (uint32_t c = 0; c < cycles; ++c) {
    double a1 = h.run_timed(run_a, reps);
    double b1 = h.run_timed(run_b, reps);
    double b2 = h.run_timed(run_b, reps);
    double a2 = h.run_timed(run_a, reps);
    a_us.push_back(a1);
    a_us.push_back(a2);
    b_us.push_back(b1);
    b_us.push_back(b2);
    ratios.push_back(a1 / b1);
    ratios.push_back(a2 / b2);
  }
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
  };
  double geo = 1.0;
  for (double r : ratios) geo *= std::pow(r, 1.0 / double(ratios.size()));
  std::cout << std::fixed << std::setprecision(2)
            << "ABBA_OK device=\"" << h.props.deviceName
            << "\" dtype=" << dtype << " rows=" << rows << " vocab=" << vocab
            << " mode=" << mode << " base_us=" << median(a_us)
            << " cand_us=" << median(b_us)
            << " median_speedup=" << std::setprecision(3) << median(ratios)
            << "x geo_speedup=" << geo << "x parity_checks=" << parity_checks
            << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "ERROR: " << e.what() << "\n";
  return 1;
}
