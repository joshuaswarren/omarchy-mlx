// Does folding RMSNorm into the matmul prologue pay on the B60?
// E1: [norm -> barrier -> matmul -> barrier] per iteration (two dependent dispatches)
// E2: [fused norm+matmul -> barrier]                        (one dispatch)
// E3: [matmul -> barrier]                                   (matmul alone, y static)
// Weights stream from rotating windows of a 512 MB buffer so they are DRAM-bound.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1);} } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint32_t *load_spv(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  uint32_t *b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b;
}
static VkPipeline pfused2;
static VkDevice dev; static VkPhysicalDevice pd; static VkPipelineLayout lay; static VkDescriptorSet ds;
static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  exit(2);
}
static VkBuffer mkbuf(VkDeviceSize sz) {
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
  VkBuffer b; CK(vkCreateBuffer(dev, &bi, 0, &b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, memtype(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, 0, &m)); CK(vkBindBufferMemory(dev, b, m, 0)); return b;
}
static VkPipeline mkpipe(const char *spv) {
  size_t n; uint32_t *code = load_spv(spv, &n);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm));
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
  VkPipeline p; CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p)); return p;
}
static void cbarrier(VkCommandBuffer cb) {
  VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb}; vkCmdPipelineBarrier2(cb, &di);
}
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

enum { E_UNFUSED, E_FUSED, E_MMONLY, E_FUSED2 };
static void run(VkQueue q, VkCommandPool pool, VkFence fence, VkPipeline pnorm, VkPipeline pmm, VkPipeline pfused, const char *label, int mode, uint32_t nvec, int N) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &ds, 0, 0);
  for (int i = 0; i < N; i++) {
    uint32_t pc[2] = {nvec, (uint32_t)(i % 16) * nvec};
    if (mode == E_UNFUSED) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pnorm); vkCmdDispatch(cb, 1, 1, 1); cbarrier(cb);
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pmm);
    } else if (mode == E_FUSED) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pfused);
    else if (mode == E_FUSED2) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pfused2);
    else vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pmm);
    vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    vkCmdDispatch(cb, 1024, 1, 1); cbarrier(cb);
  }
  CK(vkEndCommandBuffer(cb));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb}; double ts[7];
  for (int r = -1; r < 7; r++) {
    CK(vkResetFences(dev, 1, &fence)); double t0 = now(); CK(vkQueueSubmit(q, 1, &si, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull)); double t1 = now();
    if (r >= 0) ts[r] = t1 - t0;
  }
  qsort(ts, 7, sizeof(double), cmpd);
  double bytes = (double)nvec * 16.0;
  printf("%-44s %8.2f us/iter   (matmul bytes %.1f MB -> %.0f GB/s equiv)\n", label, ts[3] / N * 1e6, bytes / 1e6, bytes / (ts[3] / N) / 1e9);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : ".";
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkfuse", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; i++) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Intel")) { pd = pds[i]; printf("device: %s\n", pr.deviceName); } }
  if (!pd) return 1;
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);

  VkBuffer bufs[5] = {mkbuf(512u << 20), mkbuf(1u << 20), mkbuf(1u << 20), mkbuf(1u << 20), mkbuf(8u << 20)};
  VkDescriptorSetLayoutBinding b[5]; for (int k = 0; k < 5; k++) b[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 5, b};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl}; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
  VkDescriptorBufferInfo dbi[5]; VkWriteDescriptorSet w[5];
  for (int k = 0; k < 5; k++) { dbi[k] = (VkDescriptorBufferInfo){bufs[k], 0, VK_WHOLE_SIZE}; w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &dbi[k]}; }
  vkUpdateDescriptorSets(dev, 5, w, 0, 0);

  char path[512]; VkPipeline pn, pm, pf;
  snprintf(path, sizeof path, "%s/norm.spv", dir); pn = mkpipe(path);
  snprintf(path, sizeof path, "%s/mm_unfused.spv", dir); pm = mkpipe(path);
  snprintf(path, sizeof path, "%s/mm_fused.spv", dir); pf = mkpipe(path);
  snprintf(path, sizeof path, "%s/mm_fused2.spv", dir); pfused2 = mkpipe(path);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; VkCommandPool pool; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fi, 0, &fence));

  const int N = 200;
  const uint32_t mbs[3] = {9, 28, 2};  // o_proj-like, MLP-like, kv-like matmul bytes
  for (int s = 0; s < 3; s++) {
    uint32_t nvec = (mbs[s] * 1000000u) / 16u; char lab[96];
    printf("-- matmul window %u MB --\n", mbs[s]);
    snprintf(lab, sizeof lab, "E3 matmul alone (no norm)"); run(q, pool, fence, pn, pm, pf, lab, E_MMONLY, nvec, N);
    snprintf(lab, sizeof lab, "E1 UNFUSED norm dispatch + matmul dispatch"); run(q, pool, fence, pn, pm, pf, lab, E_UNFUSED, nvec, N);
    snprintf(lab, sizeof lab, "E2 FUSED, 16KB shared ys (1 dispatch)"); run(q, pool, fence, pn, pm, pf, lab, E_FUSED, nvec, N);
    snprintf(lab, sizeof lab, "E2b FUSED, scalar-r prologue (1 dispatch)"); run(q, pool, fence, pn, pm, pf, lab, E_FUSED2, nvec, N);
  }
  return 0;
}
