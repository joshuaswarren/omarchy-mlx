// Raw Vulkan dispatch-floor microbench (no mlx in the path).
// Measures per-dispatch cost of N back-to-back compute dispatches in ONE command
// buffer, with: no barrier / compute->compute barrier / broad (ALL_COMMANDS) barrier.
// Kernels: trivial RMW (1 WG) and a streaming read of S bytes (matmul-sized).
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

static VkDevice dev; static VkPhysicalDevice pd; static uint32_t qf;
static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  fprintf(stderr, "no memtype\n"); exit(1);
}
static VkBuffer mkbuf(VkDeviceSize sz) {
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
  VkBuffer b; CK(vkCreateBuffer(dev, &bi, 0, &b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, memtype(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, 0, &m)); CK(vkBindBufferMemory(dev, b, m, 0));
  return b;
}

typedef struct { VkPipeline pl; VkPipelineLayout lay; } Pipe;
static VkDescriptorSetLayout dsl; static VkDescriptorSet ds;

static Pipe mkpipe(const char *spv) {
  size_t n; uint32_t *code = load_spv(spv, &n);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm));
  VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pc};
  Pipe p; CK(vkCreatePipelineLayout(dev, &li, 0, &p.lay));
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, p.lay, 0, 0};
  CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p.pl));
  return p;
}

enum { BAR_NONE, BAR_COMPUTE, BAR_ALL };
static const char *barname[] = {"none", "compute->compute", "ALL_COMMANDS/MEM_RW"};

static void barrier(VkCommandBuffer cb, int kind) {
  if (kind == BAR_NONE) return;
  VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  if (kind == BAR_COMPUTE) {
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  } else {
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT; mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  }
  VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb};
  vkCmdPipelineBarrier2(cb, &di);
}

static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

static void run(VkQueue q, VkCommandPool pool, VkFence fence, Pipe p, const char *label, uint32_t groups, uint32_t pcval, int bar, int N) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.lay, 0, 1, &ds, 0, 0);
  vkCmdPushConstants(cb, p.lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &pcval);
  for (int i = 0; i < N; i++) { vkCmdDispatch(cb, groups, 1, 1); barrier(cb, bar); }
  CK(vkEndCommandBuffer(cb));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb};
  double ts[7];
  for (int r = -1; r < 7; r++) {  // r=-1 warm
    CK(vkResetFences(dev, 1, &fence));
    double t0 = now(); CK(vkQueueSubmit(q, 1, &si, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull)); double t1 = now();
    if (r >= 0) ts[r] = t1 - t0;
  }
  qsort(ts, 7, sizeof(double), cmpd);
  printf("%-34s %-22s groups=%6u  %8.2f us/dispatch (min %.2f)\n", label, barname[bar], groups, ts[3] / N * 1e6, ts[0] / N * 1e6);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : ".";
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkfloor", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  pd = 0;
  for (uint32_t i = 0; i < np; i++) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Intel")) { pd = pds[i]; printf("device: %s\n", pr.deviceName); } }
  if (!pd) { fprintf(stderr, "no Intel device\n"); return 1; }
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);

  VkBuffer data = mkbuf(64u << 20), out = mkbuf(8u << 20);
  VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0}};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 2, b}; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl}; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
  VkDescriptorBufferInfo bi0 = {data, 0, VK_WHOLE_SIZE}, bi1 = {out, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bi0},
                               {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bi1}};
  vkUpdateDescriptorSets(dev, 2, w, 0, 0);

  char path[512];
  snprintf(path, sizeof path, "%s/trivial.spv", dir); Pipe triv = mkpipe(path);
  snprintf(path, sizeof path, "%s/stream.spv", dir); Pipe strm = mkpipe(path);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; VkCommandPool pool; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fi, 0, &fence));

  const int N = 2000;
  printf("-- trivial RMW kernel, %d dispatches per submit --\n", N);
  for (int k = 0; k < 3; k++) run(q, pool, fence, triv, "trivial 64 elems (1 WG)", 1, 64, k, N);
  for (int k = 0; k < 3; k++) run(q, pool, fence, triv, "trivial 4096 elems (64 WG)", 64, 4096, k, N);
  printf("-- streaming read kernel (matmul-sized), %d dispatches per submit --\n", 400);
  const uint32_t mbs[3] = {2, 9, 28};  // ~ kv proj, o_proj, MLP gate/up bytes
  for (int s = 0; s < 3; s++) {
    uint32_t nvec = (mbs[s] * 1000000u) / 16u; char lab[64]; snprintf(lab, sizeof lab, "stream read %u MB", mbs[s]);
    for (int k = 0; k < 3; k++) run(q, pool, fence, strm, lab, 1024, nvec, k, 400);
  }
  return 0;
}
