// Raw-Vulkan parity check for qmm_vec_q4_top1_merge.comp (pass 2 of the
// fused Q4 GEMV + top-1 argmax). Feeds num_groups (val, idx) winners per
// batch row through the 256-lane merge and compares out_tokens bit for bit.
// Fixture covers: ties (lowest idx wins), first-NaN rule, UINT_MAX holes,
// and num_groups both under and over 256.
//
// usage: top1_abba batch groups base.spv [cand.spv ...]
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1);} } while (0)

static VkDevice dev; static VkPhysicalDevice pd; static VkPipelineLayout lay; static VkQueue q; static VkCommandPool pool;

typedef struct { uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size, lhs_offset, rhs_offset,
  output_offset, aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags; float alpha, beta; uint32_t dims, shape[4], in_strides[4], out_strides[4]; } Params;

static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  fprintf(stderr, "no memtype\n"); exit(2);
}
typedef struct { VkBuffer b; void *p; size_t n; } Buf;
static Buf mkbuf(size_t sz, int host) {
  Buf r; r.n = sz; r.p = 0;
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
  CK(vkCreateBuffer(dev, &bi, 0, &r.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size,
    memtype(mr.memoryTypeBits, host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, 0, &m)); CK(vkBindBufferMemory(dev, r.b, m, 0));
  if (host) { CK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &r.p)); memset(r.p, 0, sz); }
  return r;
}
static void submit_wait(VkCommandBuffer cb) {
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f; CK(vkCreateFence(dev, &fi, 0, &f));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb};
  CK(vkQueueSubmit(q, 1, &si, f)); CK(vkWaitForFences(dev, 1, &f, VK_TRUE, ~0ull)); vkDestroyFence(dev, f, 0);
}
static void copy_buf(VkBuffer dst, VkBuffer src, size_t n) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  VkBufferCopy c = {0, 0, n}; vkCmdCopyBuffer(cb, src, dst, 1, &c); CK(vkEndCommandBuffer(cb)); submit_wait(cb);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}
static uint32_t *load_spv(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  uint32_t *b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b;
}
static VkPipeline mkpipe(const char *spv) {
  size_t n; uint32_t *code = load_spv(spv, &n);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm));
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sg.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
  VkPipeline p; CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p)); return p;
}
static void cbarrier(VkCommandBuffer cb) {
  VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb}; vkCmdPipelineBarrier2(cb, &di);
}
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float rndf(void) { return (float)(rnd() & 0xFFFFFF) / 16777216.0f; }

static void run_pass(VkPipeline pipe, VkDescriptorSet set, Params *pp, uint32_t wgs) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  vkCmdDispatch(cb, wgs, 1, 1); cbarrier(cb);
  CK(vkEndCommandBuffer(cb));
  submit_wait(cb);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: batch groups base.spv [cand.spv ...]\n"); return 2; }
  const uint32_t B = atoi(argv[1]), G = atoi(argv[2]);
  if (B < 1 || G < 1 || B > 256) { fprintf(stderr, "bad args\n"); return 2; }
  const size_t n_part = (size_t)B * G;
  const int ncand = argc - 4;
  if (ncand > 7) { fprintf(stderr, "too many candidates\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "t1ab", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); if (np > 8) np = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  const char *want = getenv("VK_DEVICE_NAME");
  for (uint32_t i = 0; i < np; i++) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(pds[i], &pr);
    if (!want || strstr(pr.deviceName, want)) { pd = pds[i]; printf("device: %s\n", pr.deviceName); break; }
  }
  if (!pd) { fprintf(stderr, "no matching Vulkan device\n"); return 1; }
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); if (nq > 8) nq = 8; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE; f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  Buf s_v = mkbuf(n_part * 4, 1), s_i = mkbuf(n_part * 4, 1);
  float *pv = s_v.p; uint32_t *pidx = s_i.p;
  float nanv; { uint32_t nb = 0x7FC00001u; memcpy(&nanv, &nb, 4); }
  for (size_t i = 0; i < n_part; i++) {
    uint32_t r = rnd() % 20;
    if (r < 3) { pidx[i] = 0xFFFFFFFFu; pv[i] = 0.0f; continue; }       // hole
    pidx[i] = (uint32_t)(rnd() % 60000);
    if (r < 5) pv[i] = nanv;                                          // NaN challenger
    else if (r < 7) pv[i] = (float)(int)(rnd() % 8) - 4.0f;           // small set -> ties
    else pv[i] = rndf() * 200.0f - 100.0f;
  }
  // Force known tie/NaN edges in batch 0 and batch 1.
  if (n_part >= 4) {
    pidx[0] = 500; pv[0] = 9.5f;
    pidx[1] = 300; pv[1] = 9.5f;   // tie -> lowest idx (300) must win
    pidx[2] = 100; pv[2] = nanv;   // first NaN by idx beats the tie
    pidx[3] = 0xFFFFFFFFu; pv[3] = 0.0f;
  }
  if (n_part >= (size_t)G + 8) {
    size_t o = G;
    for (int k = 0; k < 8; k++) { pidx[o + k] = 900 + k; pv[o + k] = -3.25f; }  // 8-way tie
  }
  Buf d_v = mkbuf(n_part * 4, 0), d_i = mkbuf(n_part * 4, 0), d_o[8];
  copy_buf(d_v.b, s_v.b, s_v.n); copy_buf(d_i.b, s_i.b, s_i.n);
  for (int c = 0; c <= ncand; c++) d_o[c] = mkbuf(B * 4, 0);
  Buf rb = mkbuf(B * 4, 1);

  VkDescriptorSetLayoutBinding bd[3]; for (int k = 0; k < 3; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 3, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[8]; VkDescriptorSetLayout ls[8]; for (int i = 0; i < 8; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    VkBuffer map[3] = {d_v.b, d_i.b, d_o[c].b};
    VkDescriptorBufferInfo d[3]; VkWriteDescriptorSet wr[3];
    for (int k = 0; k < 3; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 3, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.count = B; p.reduce_size = G;

  VkPipeline pipes[8];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[3 + c]);
  for (int c = 0; c <= ncand; c++) run_pass(pipes[c], sets[c], &p, B);

  uint32_t *ro = rb.p, *ref = malloc(B * 4);
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    long bad = 0;
    copy_buf(rb.b, d_o[c].b, B * 4);
    if (c == 0) memcpy(ref, ro, B * 4);
    else for (uint32_t i = 0; i < B; i++) if (ro[i] != ref[i]) bad++;
    { char on[64]; snprintf(on, sizeof on, "top1_out.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 4, B, of); fclose(of); } }
    printf("%-44s %s  token mismatches: %ld / %u\n", argv[3 + c],
           c == 0 ? "(baseline)" : bad ? "MISMATCH" : "bit-identical", bad, B);
    if (bad) bad_any = 1;
  }
  return bad_any;
}
