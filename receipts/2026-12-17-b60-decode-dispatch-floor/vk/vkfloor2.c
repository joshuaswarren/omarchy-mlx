// Which per-dispatch state change costs the ~17us the real stack shows?
// All cases: trivial 1-WG kernels, compute->compute barrier, N dispatches/submit.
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
static VkDevice dev; static VkPhysicalDevice pd;
static PFN_vkCmdPushDescriptorSetKHR pushdesc;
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
static VkDescriptorSetLayout dsl; static VkPipelineLayout lay; static VkDescriptorSet ds_static;
#define NB 8
static VkPipeline mkpipe(const char *spv) {
  size_t n; uint32_t *code = load_spv(spv, &n);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm));
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
  VkPipeline p; CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p)); return p;
}
static VkEvent evs[2048];
static VkBuffer gbuf0;
static void cbarrier_v(VkCommandBuffer cb, int mode, int i) {
  if (mode & 64) {  // buffer-scoped barrier on the buffer the kernel writes
    VkBufferMemoryBarrier2 bb = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    bb.srcStageMask = bb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; bb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bb.srcQueueFamilyIndex = bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; bb.buffer = gbuf0; bb.offset = 0; bb.size = VK_WHOLE_SIZE;
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 0, 0, 1, &bb}; vkCmdPipelineBarrier2(cb, &di); return;
  }
  VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  mb.dstAccessMask = (mode & 128) ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
  VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb};
  if (mode & 256) { // event-based: SetEvent2 after the dispatch, WaitEvents2 before the next
    vkCmdSetEvent2(cb, evs[i & 2047], &di); vkCmdWaitEvents2(cb, 1, &evs[i & 2047], &di); return;
  }
  vkCmdPipelineBarrier2(cb, &di);
}
static void cbarrier(VkCommandBuffer cb) {
  VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb}; vkCmdPipelineBarrier2(cb, &di);
}
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
static VkBuffer bufs[NB];
static VkDescriptorSet sets8[8];

// mode bits: 1 = alternate pipelines, 2 = push descriptors every dispatch, 4 = push 64B constants every dispatch, 8 = vary the pushed buffer offsets
static void run(VkQueue q, VkCommandPool pool, VkFence fence, VkPipeline pa, VkPipeline pb, const char *label, int mode, int N) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pa);
  if (!(mode & 2) && !(mode & 32)) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &ds_static, 0, 0);
  uint32_t pc[16] = {64};
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, pc);
  for (int i = 0; i < N; i++) {
    if (mode & 1) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (i & 1) ? pb : pa);
    if (mode & 2) {
      VkDescriptorBufferInfo dbi[NB]; VkWriteDescriptorSet w[NB];
      for (int k = 0; k < NB; k++) {
        dbi[k] = (VkDescriptorBufferInfo){bufs[k], (mode & 8) ? (VkDeviceSize)(i % 64) * 256 : 0, 65536};
        w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, 0, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &dbi[k]};
      }
      pushdesc(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, NB, w);
    }
    if (mode & 4) { pc[1] = i; vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, pc); }
    if (mode & 32) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &sets8[i & 7], 0, 0);
    vkCmdDispatch(cb, 1, 1, 1); if (!(mode & 16)) cbarrier_v(cb, mode, i);
  }
  CK(vkEndCommandBuffer(cb));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb}; double ts[7];
  for (int r = -1; r < 7; r++) {
    CK(vkResetFences(dev, 1, &fence)); double t0 = now(); CK(vkQueueSubmit(q, 1, &si, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull)); double t1 = now();
    if (r >= 0) ts[r] = t1 - t0;
  }
  qsort(ts, 7, sizeof(double), cmpd);
  printf("%-52s %8.2f us/dispatch\n", label, ts[3] / N * 1e6);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : ".";
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkfloor2", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; i++) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Intel")) { pd = pds[i]; printf("device: %s\n", pr.deviceName); } }
  if (!pd) return 1;
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE;
  const char *exts[] = {"VK_KHR_push_descriptor"};
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f13, 0, 1, &qi, 0, 0, 1, exts};
  CK(vkCreateDevice(pd, &di, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
  pushdesc = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");

  for (int k = 0; k < NB; k++) bufs[k] = mkbuf(1u << 20);
  gbuf0 = bufs[0];
  { VkEventCreateInfo ei = {VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, 0, VK_EVENT_CREATE_DEVICE_ONLY_BIT}; for (int k = 0; k < 2048; k++) CK(vkCreateEvent(dev, &ei, 0, &evs[k])); }
  VkDescriptorSetLayoutBinding b[NB]; for (int k = 0; k < NB; k++) b[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, NB, b};
  CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  // a non-push layout with the same bindings for the static-set baseline
  VkDescriptorSetLayoutCreateInfo dli2 = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, NB, b};
  VkDescriptorSetLayout dsl2; CK(vkCreateDescriptorSetLayout(dev, &dli2, 0, &dsl2));
  VkPipelineLayoutCreateInfo li2 = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl2, 1, &pcr}; VkPipelineLayout lay2; CK(vkCreatePipelineLayout(dev, &li2, 0, &lay2));

  char path[512]; VkPipeline pa, pb, pa2, pb2;
  snprintf(path, sizeof path, "%s/trivial8.spv", dir); pa = mkpipe(path);
  snprintf(path, sizeof path, "%s/trivial8b.spv", dir); pb = mkpipe(path);
  VkPipelineLayout save = lay; lay = lay2;  // static-set pipelines use the non-push layout
  snprintf(path, sizeof path, "%s/trivial8.spv", dir); pa2 = mkpipe(path);
  snprintf(path, sizeof path, "%s/trivial8b.spv", dir); pb2 = mkpipe(path);
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NB}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl2}; CK(vkAllocateDescriptorSets(dev, &dai, &ds_static));
  VkDescriptorBufferInfo dbi[NB]; VkWriteDescriptorSet w[NB];
  for (int k = 0; k < NB; k++) { dbi[k] = (VkDescriptorBufferInfo){bufs[k], 0, 65536}; w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds_static, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &dbi[k]}; }
  vkUpdateDescriptorSets(dev, NB, w, 0, 0);
  {
    VkDescriptorPoolSize ps8 = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NB * 8}; VkDescriptorPoolCreateInfo dpi8 = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps8};
    VkDescriptorPool dp8; CK(vkCreateDescriptorPool(dev, &dpi8, 0, &dp8));
    for (int j = 0; j < 8; j++) {
      VkDescriptorSetAllocateInfo a8 = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp8, 1, &dsl2}; CK(vkAllocateDescriptorSets(dev, &a8, &sets8[j]));
      VkDescriptorBufferInfo d8[NB]; VkWriteDescriptorSet w8[NB];
      for (int k = 0; k < NB; k++) { d8[k] = (VkDescriptorBufferInfo){bufs[k], (VkDeviceSize)j * 256, 65536}; w8[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets8[j], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d8[k]}; }
      vkUpdateDescriptorSets(dev, NB, w8, 0, 0);
    }
  }
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; VkCommandPool pool; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fi, 0, &fence));

  const int N = 2000;
  lay = lay2;  // static-set cases
  run(q, pool, fence, pa2, pb2, "M0 1 pipeline, static set, 1x push const", 0, N);
  run(q, pool, fence, pa2, pb2, "M1 alternate 2 pipelines (static set)", 1, N);
  run(q, pool, fence, pa2, pb2, "M4 push 64B constants every dispatch", 4, N);
  run(q, pool, fence, pa2, pb2, "B1 alt pipes + global barrier (baseline)", 1, N);
  run(q, pool, fence, pa2, pb2, "B2 alt pipes + BUFFER-scoped barrier", 1 | 64, N);
  run(q, pool, fence, pa2, pb2, "B3 alt pipes + dst=READ only", 1 | 128, N);
  run(q, pool, fence, pa2, pb2, "B4 alt pipes + SetEvent2/WaitEvents2", 1 | 256, N);
  run(q, pool, fence, pa2, pb2, "M5 rotate 8 PRE-BUILT sets, 1 pipeline", 32, N);
  run(q, pool, fence, pa2, pb2, "M5b rotate 8 PRE-BUILT sets + alternate pipelines", 32 | 1, N);
  run(q, pool, fence, pa2, pb2, "M6 alternate pipelines, NO barrier", 1 | 16, N);
  run(q, pool, fence, pa2, pb2, "M6b alternate pipes + pre-built sets, NO barrier", 1 | 16 | 32, N);
  lay = save;  // push-descriptor cases
  run(q, pool, fence, pa, pb, "M2 push 8 descriptors every dispatch (same offsets)", 2, N);
  run(q, pool, fence, pa, pb, "M2v push 8 descriptors, varying offsets", 2 | 8, N);
  run(q, pool, fence, pa, pb, "M3 alt pipelines + push desc(vary) + push consts", 1 | 2 | 4 | 8, N);
  run(q, pool, fence, pa, pb, "M7 push desc(vary), NO barrier", 2 | 8 | 16, N);
  return 0;
}
