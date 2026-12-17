// icmpsel compile-only repro: create a compute pipeline from a .spv file.
// The G18G defect fires inside vkCreateComputePipelines; no dispatch needed.
// usage: compile-probe SHADER.spv
// build: cc -O2 -o compile-probe compile-probe.c -lvulkan
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
   setbuf(stdout, NULL);
   if (argc < 2) return 64;
   FILE *f = fopen(argv[1], "rb");
   if (!f) { perror("spv"); return 64; }
   fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
   uint32_t *code = malloc(sz);
   if (fread(code, 1, sz, f) != (size_t)sz) return 64;
   fclose(f);

   VkApplicationInfo ai = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai};
   VkInstance inst;
   VkResult r = vkCreateInstance(&ici, NULL, &inst);
   if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateInstance: %d\n", r); return 2; }
   uint32_t n = 1; VkPhysicalDevice pd;
   r = vkEnumeratePhysicalDevices(inst, &n, &pd);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || n < 1) { fprintf(stderr, "no device\n"); return 2; }

   VkPhysicalDeviceProperties p;
   vkGetPhysicalDeviceProperties(pd, &p);
   printf("device: %s (api %u.%u.%u)\n", p.deviceName,
          VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));

   VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                           .storageBuffer16BitAccess = VK_TRUE};
   VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11,
                                   .features.shaderInt16 = VK_TRUE};
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = 0,
                                  .queueCount = 1, .pQueuePriorities = &prio};
   uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
   VkQueueFamilyProperties qp[16]; if (nq > 16) nq = 16;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
   for (uint32_t i = 0; i < nq; ++i) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qci.queueFamilyIndex = i; break; }
   VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2,
                             .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
   VkDevice dev; r = vkCreateDevice(pd, &dci, NULL, &dev);
   if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice: %d\n", r); return 2; }

   VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = sz, .pCode = code};
   VkShaderModule sm;
   r = vkCreateShaderModule(dev, &smci, NULL, &sm);
   if (r != VK_SUCCESS) { fprintf(stderr, "vkCreateShaderModule: %d\n", r); return 2; }

   VkDescriptorSetLayoutBinding lb[4];
   for (int i = 0; i < 4; ++i)
      lb[i] = (VkDescriptorSetLayoutBinding){.binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
   VkDescriptorSetLayoutCreateInfo dlci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .bindingCount = 4, .pBindings = lb};
   VkDescriptorSetLayout dl;
   vkCreateDescriptorSetLayout(dev, &dlci, NULL, &dl);
   VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 256};
   VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .setLayoutCount = 1, .pSetLayouts = &dl,
                                     .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
   VkPipelineLayout pl;
   vkCreatePipelineLayout(dev, &plci, NULL, &pl);

   uint32_t specv = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 0) : 0;
   VkSpecializationMapEntry sme = {.constantID = 0, .offset = 0, .size = 4};
   VkSpecializationInfo sinfo = {.mapEntryCount = 1, .pMapEntries = &sme, .dataSize = 4, .pData = &specv};
   VkComputePipelineCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm, .pName = "main", .pSpecializationInfo = argc > 2 ? &sinfo : NULL}};
   VkPipeline pipe;
   r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
   printf("vkCreateComputePipelines: %d %s\n", r, r == VK_SUCCESS ? "VK_SUCCESS" : "(FAIL)");
   return r == VK_SUCCESS ? 0 : 1;
}
