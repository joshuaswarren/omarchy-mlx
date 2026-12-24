// Interleaved timing of 4-bit prefill QMM tiles (shaders/qmm_coopmat.comp builds) without building a wheel.
//
// Times are submit-to-fence, one dispatch each: Honeykrisp gives equal start and end timestamps around a lone
// dispatch. Use shapes that take milliseconds, so the fixed submit cost (about 0.15 ms) stays small.
//
// Every arm gets the same seeded inputs and push constants. Each round runs the arms forwards then backwards, so
// clock and heat drift cancel. Every arm's output is compared bit for bit with the first arm's; any difference fails
// the run (exit 1), except for arms marked `:nocheck` (a synthetic ceiling kernel has no meaningful output).
//
//   g++ -std=c++20 -O2 tile_bench.cpp -lvulkan -o tile_bench
//   ./tile_bench M N K ROUNDS DEVICE_SUBSTRING arm.spv:TILE_M:TILE_N:RASTER_GM[:nocheck] ...
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define VK(call)                                                      \
  do {                                                                \
    if (VkResult r = (call); r != VK_SUCCESS) {                       \
      std::fprintf(stderr, "%s:%d VkResult %d\n", __FILE__, __LINE__, r); \
      std::exit(2);                                                   \
    }                                                                 \
  } while (0)

// Must match the push_constant block of qmm_coopmat.comp.
struct Params {
  uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size, lhs_offset, rhs_offset, output_offset,
      aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags;
  float alpha, beta;
  uint32_t dims, shape[4], in_strides[4], out_strides[4];
};

struct Buffer {
  VkBuffer handle;
  void* map;
  size_t size;
};

struct Arm {
  std::string name;
  uint32_t groups;
  bool check;
  VkPipeline pipeline;
  VkDescriptorSet set;
  Buffer out;
  std::vector<double> us;
};

extern char** environ;

// MLX turns the driver's load hoist on for the M2 Max before it creates the instance (should_auto_enable_agx_hoist_loads
// in device.h). Do the same, or the arms are compiled in a way that MLX does not use. A value from the user stays.
static void match_mlx_compiler_settings() {
  std::ifstream dt("/proc/device-tree/compatible", std::ios::binary);
  for (std::string token; std::getline(dt, token, '\0');) {
    if (token == "apple,t6021") {
      setenv("AGX_HOIST_LOADS", "1", /*overwrite=*/0);
    }
  }
}

// The driver build and its AGX_* switches decide how an arm is compiled, so a result means little without them.
static void print_driver(VkPhysicalDevice gpu) {
  VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
  vkGetPhysicalDeviceProperties2(gpu, &props);
  std::printf("driver: %s, %s;", driver.driverName, driver.driverInfo);
  bool any = false;
  for (char** e = environ; *e; ++e) {
    if (std::strncmp(*e, "AGX_", 4) == 0) {
      std::printf(" %s", *e);
      any = true;
    }
  }
  std::printf("%s\n", any ? "" : " no AGX_* set");
}

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s M N K ROUNDS DEVICE arm.spv:TILE_M:TILE_N:GM[:nocheck] ...\n", argv[0]);
    return 2;
  }
  const uint32_t M = std::atoi(argv[1]), N = std::atoi(argv[2]), K = std::atoi(argv[3]);
  const int rounds = std::atoi(argv[4]);
  if (M == 0 || N % 64 || K % 64 || rounds < 1) {
    std::fprintf(stderr, "N and K must be multiples of 64\n");
    return 2;
  }

  match_mlx_compiler_settings();
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance instance;
  VK(vkCreateInstance(&ici, nullptr, &instance));
  uint32_t n = 0;
  VK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
  std::vector<VkPhysicalDevice> devices(n);
  VK(vkEnumeratePhysicalDevices(instance, &n, devices.data()));
  VkPhysicalDevice gpu = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  for (auto d : devices) {
    vkGetPhysicalDeviceProperties(d, &props);
    if (std::strstr(props.deviceName, argv[5])) {
      gpu = d;
      break;
    }
  }
  if (!gpu) {
    std::fprintf(stderr, "no device matching %s\n", argv[5]);
    return 2;
  }
  print_driver(gpu);

  uint32_t family = UINT32_MAX;
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
  std::vector<VkQueueFamilyProperties> families(n);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families.data());
  for (uint32_t i = 0; i < n; ++i) {
    if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      family = i;
      break;
    }
  }
  if (family == UINT32_MAX) {
    std::fprintf(stderr, "no compute queue\n");
    return 2;
  }

  // Enable everything the device reports, minus bounds checks: MLX does not ask for them either.
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &coop};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  vkGetPhysicalDeviceFeatures2(gpu, &features);
  features.features.robustBufferAccess = VK_FALSE;
  f13.robustImageAccess = VK_FALSE;
  if (!coop.cooperativeMatrix) {
    std::fprintf(stderr, "device has no cooperative matrix support\n");
    return 2;
  }
  const float priority = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &priority;
  const char* extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = 1;
  dci.ppEnabledExtensionNames = extensions;
  VkDevice device;
  VK(vkCreateDevice(gpu, &dci, nullptr, &device));
  VkQueue queue;
  vkGetDeviceQueue(device, family, 0, &queue);

  VkPhysicalDeviceMemoryProperties memory;
  vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
  auto make_buffer = [&](size_t size) {
    Buffer b{};
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VK(vkCreateBuffer(device, &bci, nullptr, &b.handle));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.handle, &req);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits >> i & 1) && (memory.memoryTypes[i].propertyFlags & want) == want) {
        mai.memoryTypeIndex = i;
        break;
      }
    }
    if (mai.memoryTypeIndex == UINT32_MAX) {
      std::fprintf(stderr, "no unified host-visible memory\n");
      std::exit(2);
    }
    VkDeviceMemory mem;
    VK(vkAllocateMemory(device, &mai, nullptr, &mem));
    VK(vkBindBufferMemory(device, b.handle, mem, 0));
    VK(vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
  };

  // Inputs: x is bf16 widened to f32 (what the cast pass feeds the tile), weights are packed 4-bit codes.
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto bf16_bits = [](float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>(u >> 16);
  };
  Buffer x = make_buffer(size_t(M) * K * 4), w = make_buffer(size_t(N) * K / 2);
  Buffer scales = make_buffer(size_t(N) * K / 64 * 2), biases = make_buffer(size_t(N) * K / 64 * 2);
  for (size_t i = 0; i < x.size / 4; ++i) {
    const uint32_t bits = uint32_t(bf16_bits(normal(rng))) << 16;
    std::memcpy(static_cast<char*>(x.map) + 4 * i, &bits, 4);
  }
  for (size_t i = 0; i < w.size / 4; ++i) static_cast<uint32_t*>(w.map)[i] = rng();
  for (size_t i = 0; i < scales.size / 2; ++i) {
    const float s = 0.002f * (1.0f + std::abs(normal(rng)));
    static_cast<uint16_t*>(scales.map)[i] = bf16_bits(s);
    static_cast<uint16_t*>(biases.map)[i] = bf16_bits(-7.5f * s);
  }

  std::vector<VkDescriptorSetLayoutBinding> bindings;
  for (uint32_t i = 0; i < 5; ++i) {
    bindings.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  }
  VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lci.bindingCount = bindings.size();
  lci.pBindings = bindings.data();
  VkDescriptorSetLayout set_layout;
  VK(vkCreateDescriptorSetLayout(device, &lci, nullptr, &set_layout));
  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &set_layout;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &range;
  VkPipelineLayout layout;
  VK(vkCreatePipelineLayout(device, &plci, nullptr, &layout));
  const uint32_t arm_count = argc - 6;
  VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * arm_count};
  VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpci.maxSets = arm_count;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &pool_size;
  VkDescriptorPool pool;
  VK(vkCreateDescriptorPool(device, &dpci, nullptr, &pool));

  std::vector<Arm> arms;
  for (int a = 6; a < argc; ++a) {
    std::vector<std::string> part;
    std::stringstream spec(argv[a]);
    for (std::string s; std::getline(spec, s, ':');) part.push_back(s);
    if (part.size() < 4) {
      std::fprintf(stderr, "bad arm %s\n", argv[a]);
      return 2;
    }
    const uint32_t tile_m = std::stoul(part[1]), tile_n = std::stoul(part[2]), gm = std::stoul(part[3]);
    const uint32_t m_tiles = (M + tile_m - 1) / tile_m, n_tiles = (N + tile_n - 1) / tile_n;
    Arm arm{part[0], n_tiles * gm * ((m_tiles + gm - 1) / gm), part.size() < 5, {}, {}, {}, {}};
    std::ifstream file(part[0], std::ios::binary);
    std::vector<char> code((std::istreambuf_iterator<char>(file)), {});
    if (code.empty() || code.size() % 4) {
      std::fprintf(stderr, "cannot read %s\n", part[0].c_str());
      return 2;
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size();
    smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule module;
    VK(vkCreateShaderModule(device, &smci, nullptr, &module));
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main",
                  nullptr};
    cpci.layout = layout;
    VK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &arm.pipeline));
    arm.out = make_buffer(size_t(M) * N * 2);
    std::memset(arm.out.map, 0xAA, arm.out.size);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &set_layout;
    VK(vkAllocateDescriptorSets(device, &dsai, &arm.set));
    const VkBuffer bound[5] = {x.handle, w.handle, scales.handle, biases.handle, arm.out.handle};
    VkDescriptorBufferInfo info[5];
    VkWriteDescriptorSet write[5];
    for (uint32_t i = 0; i < 5; ++i) {
      info[i] = {bound[i], 0, VK_WHOLE_SIZE};
      write[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, arm.set, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  nullptr, &info[i], nullptr};
    }
    vkUpdateDescriptorSets(device, 5, write, 0, nullptr);
    arms.push_back(arm);
  }

  Params params{};
  params.matrix_m = M;
  params.matrix_n = N;
  params.matrix_k = K;
  params.shape[0] = 1;  // batch

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = family;
  VkCommandPool command_pool;
  VK(vkCreateCommandPool(device, &cpi, nullptr, &command_pool));
  VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbai.commandPool = command_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VK(vkAllocateCommandBuffers(device, &cbai, &cmd));
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  VK(vkCreateFence(device, &fci, nullptr, &fence));

  auto run = [&](Arm& arm) {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cmd, &begin));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, arm.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &arm.set, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
    vkCmdDispatch(cmd, arm.groups, 1, 1);
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    const auto start = std::chrono::steady_clock::now();
    VK(vkQueueSubmit(queue, 1, &submit, fence));
    VK(vkWaitForFences(device, 1, &fence, VK_TRUE, 20'000'000'000ull));
    const auto stop = std::chrono::steady_clock::now();
    VK(vkResetFences(device, 1, &fence));
    return std::chrono::duration<double, std::micro>(stop - start).count();
  };

  for (auto& arm : arms) run(arm);  // discarded: first use
  for (int r = 0; r < rounds; ++r) {
    for (size_t i = 0; i < arms.size(); ++i) arms[i].us.push_back(run(arms[i]));
    for (size_t i = arms.size(); i-- > 0;) arms[i].us.push_back(run(arms[i]));
  }

  bool ok = true;
  const double flops = 2.0 * M * N * K;
  std::printf("%s M=%u N=%u K=%u rounds=%d\n", props.deviceName, M, N, K, rounds);
  double base = 0;
  for (auto& arm : arms) {
    size_t bad = 0;
    if (arm.check) {
      const auto* a = static_cast<uint16_t*>(arms[0].out.map);
      const auto* b = static_cast<uint16_t*>(arm.out.map);
      size_t unwritten = 0;
      for (size_t i = 0; i < size_t(M) * N; ++i) {
        bad += a[i] != b[i];
        unwritten += b[i] == 0xAAAA;
      }
      // Buffers no kernel wrote would also match each other.
      if (unwritten > size_t(M) * N / 1000) {
        std::printf("%s left %zu outputs unwritten\n", arm.name.c_str(), unwritten);
        ok = false;
      }
      ok &= bad == 0;
    }
    std::vector<double> s = arm.us;
    std::sort(s.begin(), s.end());
    const double med = s[s.size() / 2];
    if (base == 0) base = med;
    std::printf("%-26s groups=%6u min=%9.1f med=%9.1f max=%9.1f us  %5.2f TFLOP/s  %+6.2f%% speed  %s\n", arm.name.c_str(),
                arm.groups, s.front(), med, s.back(), flops / med / 1e6, 100 * (base / med - 1),
                arm.check ? (bad ? ("MISMATCH " + std::to_string(bad)).c_str() : "bit-identical") : "not compared");
  }
  return ok ? 0 : 1;
}
