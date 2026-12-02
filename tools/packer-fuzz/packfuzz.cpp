// Pipeline-creation probe: does vkCreateComputePipelines accept a given
// SPIR-V blob on this device? Prints device name + result.
// Same shape as the #662 repro harness (compilecheck/cc4): contiguous SSBO
// bindings {0..nssbo-1}, no features enabled — on G18G the refuse signal is
// the AGX3 binary packer inside vkCreateComputePipelines, not a validator.
//
// Usage: packfuzz <shader.spv> [num_ssbo]     (default nssbo = 2)
// Build: g++ -O2 -o packfuzz packfuzz.cpp -lvulkan
//
// Exit 0 = pipeline created, 1 = refused (any VkResult != VK_SUCCESS),
// 2 = harness/setup failure (do not count as a packer reject).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>
#include <vulkan/vulkan.h>

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s shader.spv [num_ssbo]\n", argv[0]); return 2; }
  uint32_t nssbo = argc > 2 ? (uint32_t)atoi(argv[1]) : 2;

  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  VkInstance inst;
  if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { std::fprintf(stderr, "instance fail\n"); return 2; }

  uint32_t nphys = 0;
  vkEnumeratePhysicalDevices(inst, &nphys, nullptr);
  std::vector<VkPhysicalDevice> phys(nphys);
  vkEnumeratePhysicalDevices(inst, &nphys, phys.data());
  VkPhysicalDevice pd = phys[0];
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(pd, &props);
  std::printf("device: %s api=%u.%u.%u\n", props.deviceName,
              VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
              VK_VERSION_PATCH(props.apiVersion));

  uint32_t nqf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
  std::vector<VkQueueFamilyProperties> qfp(nqf);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp.data());
  uint32_t qfam = 0;
  for (; qfam < nqf; ++qfam) if (qfp[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT) break;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio};

  // Enable every advertised device extension + feature (the G18G bring-up
  // path may gate SSBO pipeline creation behind device-level capability
  // enables; a bare VkDeviceCreateInfo refuses ALL descriptor pipelines).
  uint32_t next = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &next, nullptr);
  std::vector<VkExtensionProperties> exts(next);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &next, exts.data());
  std::vector<const char*> ext_names;
  for (auto& e : exts) ext_names.push_back(e.extensionName);
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  f11.pNext = &f12; f12.pNext = &f13;
  VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  vkGetPhysicalDeviceFeatures2(pd, &feats2);
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats2, 0, 1, &qci, 0, nullptr,
                         (uint32_t)ext_names.size(), ext_names.data(), nullptr};
  VkDevice dev;
  if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) {
    // fall back to the bare cc4-style device (no extensions, no features)
    VkDeviceCreateInfo dci2{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    if (vkCreateDevice(pd, &dci2, nullptr, &dev) != VK_SUCCESS) { std::fprintf(stderr, "device fail\n"); return 2; }
    std::printf("device: bare mode (feature-enabled create refused)\n");
  } else {
    std::printf("device: %zu extensions + all features enabled\n", ext_names.size());
  }

  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> spv((std::istreambuf_iterator<char>(f)), {});
  if (spv.empty()) { std::fprintf(stderr, "empty spv %s\n", argv[1]); return 2; }
  std::printf("spv_bytes: %zu\n", spv.size());

  VkShaderModule mod;
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
  if (vkCreateShaderModule(dev, &smi, nullptr, &mod) != VK_SUCCESS) { std::fprintf(stderr, "shader module fail\n"); return 2; }

  std::vector<VkDescriptorSetLayoutBinding> binds(nssbo);
  for (uint32_t i = 0; i < nssbo; ++i) {
    binds[i].binding = i;
    binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[i].descriptorCount = 1;
    binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, nssbo, binds.data()};
  VkDescriptorSetLayout dsl;
  vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl);
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl};
  VkPipelineLayout pl;
  vkCreatePipelineLayout(dev, &pli, nullptr, &pl);

  VkPipelineShaderStageCreateInfo sti{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main"};
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, sti, pl};
  VkPipeline pipe;
  VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
  std::printf("vkCreateComputePipelines: %s (rc=%d)\n", r == VK_SUCCESS ? "VK_SUCCESS" : "FAILED", r);
  return r == VK_SUCCESS ? 0 : 1;
}
