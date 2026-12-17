// Raw-Vulkan bench and bit-exactness check for the Intel qmm prefill tiles.
// Runs a baseline SPIR-V (the 64-lane 32x32 kernel) and candidate SPIR-V files on the
// same random Q4 group-64 weights and bf16 activations in DEVICE-LOCAL memory, compares
// every output bit, and times back-to-back dispatches.
//
// QB_GRID_DIV=<d> launches the candidates on a grid shrunk by d in x and 2 in y, so every workgroup
// loops over several tiles (the persistent-loop path).
// usage: qmm_tile_bench M N K base.spv base_tile_m base_tile_n cand.spv cand_tile_m cand_tile_n [...]
//   (candidates repeat as spv / tile_m / tile_n triples; lanes per workgroup are taken from
//   the SPIR-V LocalSize)
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo ss = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, 0, 32};
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &ss, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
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
static float gauss(void) { float s = 0; for (int i = 0; i < 12; i++) s += rndf(); return s - 6.0f; }
static uint16_t f2bf(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }

static double run(VkPipeline pipe, VkDescriptorSet set, Params *pp, uint32_t gx, uint32_t gy, int reps) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  for (int r = 0; r < reps; r++) { vkCmdDispatch(cb, gx, gy, 1); cbarrier(cb); }
  CK(vkEndCommandBuffer(cb));
  struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0); submit_wait(cb); clock_gettime(CLOCK_MONOTONIC, &t1);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
  return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e3 / reps;
}

int main(int argc, char **argv) {
  if (argc < 7) { fprintf(stderr, "usage: M N K base.spv tm tn [cand.spv tm tn]...\n"); return 2; }
  uint32_t M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
  int ncand = (argc - 4) / 3 - 1;  // candidates after the baseline
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "qmmbench", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; i++) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Intel")) { pd = pds[i]; printf("device: %s (shared %u B, invocations %u)\n", pr.deviceName, pr.limits.maxComputeSharedMemorySize, pr.limits.maxComputeWorkGroupInvocations); } }
  if (!pd) return 1;
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceShaderBfloat16FeaturesKHR bff = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
  bff.shaderBFloat16Type = VK_TRUE; bff.shaderBFloat16CooperativeMatrix = VK_TRUE;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &bff}; cmf.cooperativeMatrix = VK_TRUE;
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &cmf}; f13.synchronization2 = VK_TRUE; f13.subgroupSizeControl = VK_TRUE; f13.computeFullSubgroups = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.vulkanMemoryModel = VK_TRUE; f12.vulkanMemoryModelDeviceScope = VK_TRUE; f12.storageBuffer8BitAccess = VK_TRUE; f12.shaderFloat16 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  const char *exts[] = {"VK_KHR_cooperative_matrix", "VK_KHR_shader_bfloat16", "VK_KHR_vulkan_memory_model"};
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi, 0, 0, 3, exts};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  size_t xn = (size_t)M * K * 2, wn = (size_t)N * (K / 8) * 4, sn = (size_t)N * (K / 64) * 2, on = (size_t)M * N * 2;
  Buf sx = mkbuf(xn, 1), sw = mkbuf(wn, 1), ss_ = mkbuf(sn, 1), sb = mkbuf(sn, 1);
  uint16_t *x = sx.p; for (size_t i = 0; i < (size_t)M * K; i++) x[i] = f2bf(gauss());
  uint32_t *w = sw.p; for (size_t i = 0; i < wn / 4; i++) w[i] = rnd() ^ (rnd() << 16);
  uint16_t *s = ss_.p, *bb = sb.p; for (size_t i = 0; i < sn / 2; i++) { s[i] = f2bf(0.002f + 0.02f * rndf()); bb[i] = f2bf(-0.05f + 0.1f * rndf()); }
  Buf dx = mkbuf(xn, 0), dw = mkbuf(wn, 0), ds = mkbuf(sn, 0), db = mkbuf(sn, 0);
  copy_buf(dx.b, sx.b, xn); copy_buf(dw.b, sw.b, wn); copy_buf(ds.b, ss_.b, sn); copy_buf(db.b, sb.b, sn);
  Buf dout[8]; for (int i = 0; i <= ncand; i++) dout[i] = mkbuf(on, 0);
  Buf rb = mkbuf(on, 1);

  VkDescriptorSetLayoutBinding bd[5]; for (int k = 0; k < 5; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 5, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[8]; VkDescriptorSetLayout ls[8]; for (int i = 0; i < 8; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    VkBuffer map[5] = {dx.b, dw.b, ds.b, db.b, dout[c].b};
    VkDescriptorBufferInfo d[5]; VkWriteDescriptorSet wr[5];
    for (int k = 0; k < 5; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 5, wr, 0, 0);
  }
  Params pp; memset(&pp, 0, sizeof pp); pp.matrix_m = M; pp.matrix_n = N; pp.matrix_k = K; pp.shape[0] = 1; pp.shape[1] = 0; pp.shape[2] = 0;
  pp.count = M * N; pp.output_size = M * N;

  uint16_t *ref = malloc(on);
  double flop = 2.0 * M * (double)N * K;
  VkPipeline pipes[8]; double best[8];
  for (int c = 0; c <= ncand; c++) { pipes[c] = mkpipe(argv[4 + 3 * c]); best[c] = 1e30; }
  // Interleave the candidates over several rounds and keep each one's best, so clock and
  // thermal state do not favour whichever ran last.
  for (int round = 0; round < 4; round++) {
    for (int c = 0; c <= ncand; c++) {
      uint32_t tm = atoi(argv[5 + 3 * c]), tn = atoi(argv[6 + 3 * c]);
      uint32_t gx = (N + tn - 1) / tn, gy = (M + tm - 1) / tm;
      if (c > 0 && getenv("QB_GRID_DIV") && atoi(getenv("QB_GRID_DIV")) > 0) { uint32_t d = atoi(getenv("QB_GRID_DIV")); gx = (gx + d - 1) / d; gy = (gy + 1) / 2; }  // persistent-loop check
      run(pipes[c], sets[c], &pp, gx, gy, 2);
      for (int rep = 0; rep < 3; rep++) { double us = run(pipes[c], sets[c], &pp, gx, gy, 20); if (us < best[c]) best[c] = us; }
    }
  }
  for (int c = 0; c <= ncand; c++) {
    const char *spv = argv[4 + 3 * c]; uint32_t tm = atoi(argv[5 + 3 * c]), tn = atoi(argv[6 + 3 * c]);
    uint32_t gx = (N + tn - 1) / tn, gy = (M + tm - 1) / tm;
    copy_buf(rb.b, dout[c].b, on);
    uint16_t *o = rb.p; long bad = 0;
    if (c == 0) memcpy(ref, o, on); else for (size_t i = 0; i < (size_t)M * N; i++) if (o[i] != ref[i]) bad++;
    printf("%-28s tile %3ux%-3u grid %4ux%-4u  %9.1f us  %6.2f TFLOP/s  %s\n", spv, tm, tn, gx, gy, best[c], flop / best[c] / 1e6,
           c == 0 ? "(baseline)" : bad ? "MISMATCH" : "bit-identical");
    if (bad) printf("   mismatches: %ld of %zu\n", bad, (size_t)M * N);
  }
  return 0;
}
