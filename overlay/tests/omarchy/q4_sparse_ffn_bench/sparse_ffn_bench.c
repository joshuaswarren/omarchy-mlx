// Raw-Vulkan bit-exactness check and timing of a sparse-Q4 FFN gather-GEMV
// (gather_q4_sparse_ffn.comp) against the dense baseline
// (gather_qmm_q4_w2.comp, flags=0 non-WSUM path). Same buffers, same params,
// same dispatch grid for both pipelines; compares the bf16 output rows bit
// for bit and times back-to-back dispatches.
//
// usage: sparse_ffn_bench index_count K N group_size sparsity_pct base.spv [cand.spv ...]
//   index_count  = gathered rows (token-expert pairs), params.shape[0]
//   K            = inner dim, multiple of 32
//   N            = output width per gathered row
//   group_size   = quantization group 32|64|128 (params.reduce_size)
//   sparsity_pct = percent of 16-element activation blocks forced all-+0
// Weight pool: 8 expert matrices of [N, K] packed Q4; activation pool:
// 8 rows of [K] bf16; lhs/rhs index rows pick from the pools at random.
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
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sg.requiredSubgroupSize = getenv("FFN_SG") ? (uint32_t)atoi(getenv("FFN_SG")) : 0;
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, sg.requiredSubgroupSize ? &sg : 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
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

static double run_pass_gz(VkPipeline pipe, VkDescriptorSet set, Params *pp, uint32_t gx, uint32_t gz, int reps) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  for (int r = 0; r < reps; r++) { vkCmdDispatch(cb, gx, 1, gz); cbarrier(cb); }
  CK(vkEndCommandBuffer(cb));
  struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0); submit_wait(cb); clock_gettime(CLOCK_MONOTONIC, &t1);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
  return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e3 / reps;
}

int main(int argc, char **argv) {
  if (argc < 7) { fprintf(stderr, "usage: index_count K N group_size sparsity_pct base.spv [cand.spv...]\n"); return 2; }
  const uint32_t IC = atoi(argv[1]), K = atoi(argv[2]), N = atoi(argv[3]), GS = atoi(argv[4]), SPARS = atoi(argv[5]);
  if (GS != 32 && GS != 64 && GS != 128) { fprintf(stderr, "group_size must be 32, 64 or 128\n"); return 2; }
  if (K % 32 || K % GS) { fprintf(stderr, "K must be a multiple of 32 and group_size\n"); return 2; }
  const uint32_t E = 8, L = 8;
  const int ncand = argc - 7;
  if (ncand > 8) { fprintf(stderr, "too many candidate shaders (max 8)\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "ffnsp", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); if (np > 8) np = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; i++) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(pds[i], &pr);
    if (strstr(pr.deviceName, "Intel") || strstr(pr.deviceName, "Apple M")) {
      pd = pds[i];
      printf("device: %s\n", pr.deviceName);
      break;
    }
  }
  if (!pd) { fprintf(stderr, "No Intel or Apple M Vulkan device found\n"); return 1; }
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); if (nq > 8) nq = 8; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE; f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.storageBuffer8BitAccess = VK_TRUE; f12.shaderInt8 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  const uint32_t pairs_per_row = K >> 4;
  const uint32_t gshift = GS == 32 ? 1 : (GS == 128 ? 3 : 2);
  const uint32_t groups_per_row = pairs_per_row >> gshift;
  const size_t n_x = (size_t)L * K,            xz = n_x * 2;
  const size_t n_w = (size_t)E * N * pairs_per_row * 2, wz = n_w * 4;      // u32 pairs
  const size_t n_sb = (size_t)E * N * groups_per_row, sbz = n_sb * 2;      // u16 each
  const size_t n_out = (size_t)IC * N,         oz = n_out * 2;

  Buf s_x = mkbuf(xz, 1), s_w = mkbuf(wz, 1), s_s = mkbuf(sbz, 1), s_b = mkbuf(sbz, 1),
      s_li = mkbuf(IC * 4, 1), s_ri = mkbuf(IC * 4, 1), s_rw = mkbuf(IC * 2, 1);
  uint16_t *px = s_x.p, *psc = s_s.p, *pbi = s_b.p, *prw = s_rw.p;
  uint32_t *pw = s_w.p, *pli = s_li.p, *pri = s_ri.p;

  for (size_t i = 0; i < n_x; i++) px[i] = f2bf(gauss() * 0.7f);
  // Activation sparsity: zero whole 16-element blocks so the sparse kernel's
  // skip check engages at a controllable density.
  for (size_t r = 0; r < L; r++)
    for (uint32_t b = 0; b < K / 16; b++)
      if (rnd() % 100 < SPARS) memset(&px[r * K + b * 16], 0, 32);
  for (size_t i = 0; i < n_w; i++) pw[i] = rnd();
  for (size_t i = 0; i < n_sb; i++) psc[i] = f2bf(0.5f + rndf());
  for (size_t i = 0; i < n_sb; i++) pbi[i] = f2bf(gauss() * 0.05f);
  for (uint32_t i = 0; i < IC; i++) { pli[i] = rnd() % L; pri[i] = rnd() % E; prw[i] = f2bf(0.5f); }

  Buf d_x = mkbuf(xz, 0), d_w = mkbuf(wz, 0), d_s = mkbuf(sbz, 0), d_b = mkbuf(sbz, 0),
      d_li = mkbuf(IC * 4, 0), d_ri = mkbuf(IC * 4, 0), d_rw = mkbuf(IC * 2, 0);
  copy_buf(d_x.b, s_x.b, xz); copy_buf(d_w.b, s_w.b, wz); copy_buf(d_s.b, s_s.b, sbz);
  copy_buf(d_b.b, s_b.b, sbz); copy_buf(d_li.b, s_li.b, IC * 4); copy_buf(d_ri.b, s_ri.b, IC * 4);
  copy_buf(d_rw.b, s_rw.b, IC * 2);
  Buf d_o[9], rb = mkbuf(oz, 1);
  for (int c = 0; c <= ncand; c++) d_o[c] = mkbuf(oz, 0);

  VkDescriptorSetLayoutBinding bd[8]; for (int k = 0; k < 8; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 8, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 9, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[9]; VkDescriptorSetLayout ls[9]; for (int i = 0; i < 9; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    VkBuffer map[8] = {d_x.b, d_s.b, d_w.b, d_o[c].b, d_b.b, d_li.b, d_ri.b, d_rw.b};
    VkDescriptorBufferInfo d[8]; VkWriteDescriptorSet wr[8];
    for (int k = 0; k < 8; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 8, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.count = IC; p.reduce_size = GS; p.matrix_m = 1; p.matrix_n = N; p.matrix_k = K; p.dims = 1;
  p.shape[0] = IC; p.shape[2] = 0; p.shape[3] = 0;   // scales base 0, biases base 0 in own buffer
  VkPipeline pipes[9];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[6 + c]);

  const uint32_t cols_per_wg = 4 * 4;  // SUBGROUPS * ROWS_PER_SG (compile with matching defines)
  const uint64_t wgs = (uint64_t)IC * ((N + cols_per_wg - 1) / cols_per_wg);
  if (wgs > 65535u * 65535u) { fprintf(stderr, "grid too large\n"); return 2; }
  const uint32_t gx = (uint32_t)(wgs > 65535u ? 65535u : wgs);
  const uint32_t gz = (uint32_t)((wgs + 65535u - 1) / 65535u);

  double bt[9]; for (int c = 0; c <= ncand; c++) bt[c] = 1e30;
  for (int c = 0; c <= ncand; c++) run_pass_gz(pipes[c], sets[c], &p, gx, gz, 1);
  uint16_t *ro = rb.p;
  uint16_t *ref = malloc(oz);
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    copy_buf(rb.b, d_o[c].b, oz);
    long bo = 0, bz = 0;
    if (c == 0) memcpy(ref, ro, oz);
    else {
      for (size_t i = 0; i < n_out; i++) {
        if (ro[i] == ref[i]) continue;
        if ((ro[i] == 0 || ro[i] == 0x8000u) && (ref[i] == 0 || ref[i] == 0x8000u)) { bz++; continue; }
        bo++;
      }
    }
    printf("%-44s %s  mismatches: out=%ld signed-zero=%ld\n", argv[6 + c], c == 0 ? "(baseline)" : (bo || bz) ? "MISMATCH" : "bit-identical", bo, bz);
    if (bo) bad_any = 1;
  }
  for (int round = 0; round < 3; round++) for (int c = 0; c <= ncand; c++) {
    double u = run_pass_gz(pipes[c], sets[c], &p, gx, gz, 30); if (u < bt[c]) bt[c] = u;
  }
  for (int c = 0; c <= ncand; c++) printf("%-44s %9.1f us per dispatch\n", argv[6 + c], bt[c]);
  return bad_any;
}
