// Raw-Vulkan bit-exactness check and timing of the gated-delta decode step
// kernel (gated_delta_decode.comp, the tiled ROWS=16 build). Runs a baseline
// SPIR-V and candidate SPIR-V files on the same random inputs in DEVICE-LOCAL
// memory, compares the bf16 outputs and the terminal state bit for bit, and
// times back-to-back dispatches.
//
// usage: gdn_decode_bench heads model_hv flags base.spv [cand.spv ...]
//   heads    = workgroups on x (B * Hv folded: params.matrix_k)
//   model_hv = in_strides[2], the A_log / dt_bias head modulus
//   flags    = bit3 raw-gates (a/b/A_log/dt_bias), bit9 composed order
// Dk = Dv = 128, gy = Dv / ROWS = 8 (the dispatch contract).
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
  // GDN_SG=16|32 pins requiredSubgroupSize like the backend does on this device (it pins the reported size).
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sg.requiredSubgroupSize = getenv("GDN_SG") ? (uint32_t)atoi(getenv("GDN_SG")) : 0;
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

static double run_pass(VkPipeline pipe, VkDescriptorSet set, Params *pp, uint32_t gx, uint32_t gy, int reps) {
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
  if (argc < 6) { fprintf(stderr, "usage: heads model_hv flags base.spv [cand.spv...]\n"); return 2; }
  const uint32_t HD = atoi(argv[1]), MH = atoi(argv[2]), FL = atoi(argv[3]);
  const uint32_t DK = 128, DV = 128, GY = DV / 16;
  const int ncand = argc - 5;
  if (ncand > 7) { fprintf(stderr, "too many candidate shaders (max 7 + baseline)\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "gdndec", 1, "x", 1, VK_API_VERSION_1_3};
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

  const size_t n_qk = (size_t)HD * DK, n_v = (size_t)HD * DV, n_h = (size_t)HD * DV * DK;
  const int s16 = getenv("GDN_STATE16") != 0;   // STATE_BF16 builds: state rides u16
  const size_t n_sb = n_h * (s16 ? 2 : 4);
  // Bit 9 (composed) selects an f32 A_log read as two u16 words per head.
  const size_t alz = (size_t)MH * ((FL & 512u) ? 4 : 2);
  // inputs
  Buf s_q = mkbuf(n_qk * 2, 1), s_k = mkbuf(n_qk * 2, 1), s_v = mkbuf(n_v * 2, 1),
      s_ga = mkbuf((size_t)HD * 2, 1), s_bb = mkbuf((size_t)HD * 2, 1),
      s_h0 = mkbuf(n_sb, 1), s_al = mkbuf(alz, 1), s_dt = mkbuf((size_t)MH * 2, 1);
  uint16_t *pq = s_q.p, *pk = s_k.p, *pv = s_v.p, *pga = s_ga.p, *pbb = s_bb.p, *pal = s_al.p, *pdt = s_dt.p;
  float *ph = s_h0.p; uint16_t *ph16 = s_h0.p;
  for (size_t i = 0; i < n_qk; i++) { pq[i] = f2bf(gauss() * 0.09f); pk[i] = f2bf(gauss() * 0.09f); }
  for (size_t i = 0; i < n_v; i++) pv[i] = f2bf(gauss());
  for (size_t i = 0; i < n_h; i++) if (s16) ph16[i] = f2bf(gauss() * 0.02f); else ph[i] = gauss() * 0.02f;
  if (FL & 8u) {
    // Raw gates: a, b, A_log, dt_bias ride bf16 like the Qwen3.x checkpoints.
    for (uint32_t i = 0; i < HD; i++) pga[i] = f2bf(gauss() * 2.0f);
    for (uint32_t i = 0; i < HD; i++) pbb[i] = f2bf(gauss() * 0.7f);
    for (uint32_t i = 0; i < MH; i++) {
      if (FL & 512u) {
        uint32_t bits; float v = -4.0f - 3.0f * rndf(); memcpy(&bits, &v, 4);
        pal[2 * i] = (uint16_t)(bits & 0xffffu); pal[2 * i + 1] = (uint16_t)(bits >> 16);
      } else pal[i] = f2bf(-4.0f - 3.0f * rndf());
    }
    for (uint32_t i = 0; i < MH; i++) pdt[i] = f2bf(0.5f + rndf());
  } else {
    for (uint32_t i = 0; i < HD; i++) pga[i] = f2bf(0.9f + 0.0999f * rndf());  // g
    for (uint32_t i = 0; i < HD; i++) pbb[i] = f2bf(0.05f + 0.9f * rndf());   // beta
  }
  Buf d_q = mkbuf(n_qk * 2, 0), d_k = mkbuf(n_qk * 2, 0), d_v = mkbuf(n_v * 2, 0),
      d_ga = mkbuf((size_t)HD * 2, 0), d_bb = mkbuf((size_t)HD * 2, 0),
      d_h0 = mkbuf(n_sb, 0), d_al = mkbuf(alz, 0), d_dt = mkbuf((size_t)MH * 2, 0);
  copy_buf(d_q.b, s_q.b, s_q.n); copy_buf(d_k.b, s_k.b, s_k.n); copy_buf(d_v.b, s_v.b, s_v.n);
  copy_buf(d_ga.b, s_ga.b, s_ga.n); copy_buf(d_bb.b, s_bb.b, s_bb.n); copy_buf(d_h0.b, s_h0.b, s_h0.n);
  copy_buf(d_al.b, s_al.b, s_al.n); copy_buf(d_dt.b, s_dt.b, s_dt.n);
  Buf d_y[8], d_hf[8];
  for (int c = 0; c <= ncand; c++) { d_y[c] = mkbuf(n_v * 2, 0); d_hf[c] = mkbuf(n_sb, 0); }
  Buf rb_y = mkbuf(n_v * 2, 1), rb_h = mkbuf(n_sb, 1);

  VkDescriptorSetLayoutBinding bd[10]; for (int k = 0; k < 10; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 10, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[8]; VkDescriptorSetLayout ls[8]; for (int i = 0; i < 8; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    // bindings: q k v g|a beta|b h0 y hf A_log dt_bias (the tiled decode contract)
    VkBuffer map[10] = {d_q.b, d_k.b, d_v.b, d_ga.b, d_bb.b, d_h0.b, d_y[c].b, d_hf[c].b, d_al.b, d_dt.b};
    VkDescriptorBufferInfo d[10]; VkWriteDescriptorSet wr[10];
    for (int k = 0; k < 10; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 10, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.count = DV; p.matrix_m = DK; p.matrix_n = DV; p.matrix_k = HD; p.dims = 1;
  p.in_strides[2] = MH;
  p.flags = FL;
  VkPipeline pipes[8];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[4 + c]);
  double bt[8]; for (int c = 0; c <= ncand; c++) bt[c] = 1e30;
  for (int c = 0; c <= ncand; c++) run_pass(pipes[c], sets[c], &p, HD, GY, 1);
  uint16_t *ry = rb_y.p; char *rh = rb_h.p;
  uint16_t *ref_y = malloc(n_v * 2); char *ref_h = malloc(n_sb);
  const size_t esz = s16 ? 2 : 4;
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    copy_buf(rb_y.b, d_y[c].b, n_v * 2); copy_buf(rb_h.b, d_hf[c].b, n_sb);
    long by = 0, bh = 0;
    if (c == 0) { memcpy(ref_y, ry, n_v * 2); memcpy(ref_h, rh, n_sb); }
    else {
      for (size_t i = 0; i < n_v; i++) by += ry[i] != ref_y[i];
      for (size_t i = 0; i < n_h; i++) bh += memcmp(rh + i * esz, ref_h + i * esz, esz) != 0;
    }
    printf("%-36s %s  mismatches: y=%ld hf=%ld\n", argv[4 + c], c == 0 ? "(baseline)" : (by || bh) ? "MISMATCH" : "bit-identical", by, bh);
    if (by || bh) bad_any = 1;
  }
  for (int round = 0; round < 3; round++) for (int c = 0; c <= ncand; c++) {
    double u = run_pass(pipes[c], sets[c], &p, HD, GY, 30); if (u < bt[c]) bt[c] = u;
  }
  for (int c = 0; c <= ncand; c++) printf("%-36s %9.1f us per dispatch\n", argv[4 + c], bt[c]);
  return bad_any;
}
