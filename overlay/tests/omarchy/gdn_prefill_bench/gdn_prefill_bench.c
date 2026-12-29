// Raw-Vulkan bit-exactness check and timing of the gated-delta prefill scan kernels.
// Runs the two-pass chunked scan (pass 0 prefix scan with snapshots, pass 1 chunk-parallel
// outputs) for a baseline SPIR-V and candidate SPIR-V files on the same random inputs in
// DEVICE-LOCAL memory, compares the snapshots, the bf16 outputs and the terminal state bit
// for bit, and times each pass.
//
// usage: gdn_prefill_bench T Hv flags base.spv [cand.spv[:wph] ...]
//   :wph = workgroups per head of that candidate (default 4; a LANES=2 build uses 2)
//   flags: bit0 per-Dk decay, bit1 mask, bit2 g is f32
// Dk = Dv = 128, chunk 64, four workgroups per head (the dispatch contract).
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
  output_offset, aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags; float alpha, beta; uint32_t dims, shape[4], in_strides[4], out_strides[4], chunk, chunks; } Params;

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

// Time pass 0 and pass 1 separately: reps of each, best of rounds.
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
  if (argc < 5) { fprintf(stderr, "usage: T Hv flags base.spv [cand.spv...]\n"); return 2; }
  const uint32_t T = atoi(argv[1]), HV = atoi(argv[2]), FL = atoi(argv[3]);
  const uint32_t DK = 128, DV = 128, C = getenv("GDN_C") ? (uint32_t)atoi(getenv("GDN_C")) : 64u, CH = (T + C - 1) / C;
  const int ncand = argc - 5;
  const int parity_only = getenv("GDN_PARITY_ONLY") != NULL;
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "gdnbench", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; i++) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(pds[i], &pr);
    if (strstr(pr.deviceName, "Intel") || strstr(pr.deviceName, "Apple M") ||
        (parity_only && pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)) {
      pd = pds[i];
      printf("device: %s\n", pr.deviceName);
      break;
    }
  }
  if (!pd) { fprintf(stderr, "No eligible Vulkan device found\n"); return 1; }
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE; f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.storageBuffer8BitAccess = VK_TRUE; f12.shaderInt8 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  const size_t n_qk = (size_t)T * HV * DK, n_v = (size_t)T * HV * DV, n_h = (size_t)HV * DV * DK;
  const uint32_t CHMAX = (T + 63u) / 64u > CH ? (T + 63u) / 64u : CH;
  const size_t n_snap = (CHMAX > 1 ? (size_t)(CHMAX - 1) : 1) * n_h;
  // inputs
  const size_t n_g = (FL & 1u) ? n_qk : (size_t)T * HV;
  Buf s_q = mkbuf(n_qk * 2, 1), s_k = mkbuf(n_qk * 2, 1), s_v = mkbuf(n_v * 2, 1), s_g = mkbuf(n_g * 4, 1),
      s_b = mkbuf((size_t)T * HV * 2, 1), s_h0 = mkbuf(n_h * 4, 1), s_m = mkbuf(((size_t)T + 3) & ~3ull, 1);
  uint16_t *pq = s_q.p, *pk = s_k.p, *pv = s_v.p, *pb = s_b.p; float *pg = s_g.p, *ph = s_h0.p; uint8_t *pm = s_m.p;
  for (size_t i = 0; i < n_qk; i++) { pq[i] = f2bf(gauss() * 0.09f); pk[i] = f2bf(gauss() * 0.09f); }
  for (size_t i = 0; i < n_v; i++) pv[i] = f2bf(gauss());
  for (size_t i = 0; i < n_g; i++) {
    float gv = 0.9f + 0.0999f * rndf();
    if (FL & 4u) pg[i] = gv; else ((uint16_t *)s_g.p)[i] = f2bf(gv);   // g is f32 or bf16 per flags bit2
  }
  for (size_t i = 0; i < (size_t)T * HV; i++) pb[i] = f2bf(0.05f + 0.9f * rndf());
  for (size_t i = 0; i < n_h; i++) ph[i] = gauss() * 0.02f;
  // Optional real inputs: GDN_CAP_DIR holds q/k/v/beta (bf16), g/state (f32) raw dumps for this T and Hv
  // (flags 4: scalar f32 decay). Replaces the random fill so timing and numerics see model-shaped data.
  if (getenv("GDN_CAP_DIR") && *getenv("GDN_CAP_DIR")) {
    const struct { const char *n; void *dst; size_t bytes; } cap[] = {
      {"q", pq, n_qk * 2}, {"k", pk, n_qk * 2}, {"v", pv, n_v * 2}, {"g", pg, (size_t)T * HV * 4},
      {"beta", pb, (size_t)T * HV * 2}, {"state", ph, n_h * 4}};
    for (int i = 0; i < 6; i++) {
      char path[512]; snprintf(path, sizeof path, "%s/%s.bin", getenv("GDN_CAP_DIR"), cap[i].n);
      FILE *fp = fopen(path, "rb"); if (!fp) { perror(path); return 1; }
      size_t got = fread(cap[i].dst, 1, cap[i].bytes, fp); fclose(fp);
      if (got != cap[i].bytes) { fprintf(stderr, "%s: short read %zu of %zu\n", path, got, cap[i].bytes); return 1; }
    }
    printf("inputs: captured dump %s\n", getenv("GDN_CAP_DIR"));
  }
  for (uint32_t t = 0; t < T; t++) pm[t] = (FL & 2u) ? ((rnd() % 10) != 0) : 1;
  Buf d_q = mkbuf(n_qk * 2, 0), d_k = mkbuf(n_qk * 2, 0), d_v = mkbuf(n_v * 2, 0), d_g = mkbuf(n_g * 4, 0),
      d_b = mkbuf((size_t)T * HV * 2, 0), d_h0 = mkbuf(n_h * 4, 0), d_m = mkbuf(((size_t)T + 3) & ~3ull, 0);
  copy_buf(d_q.b, s_q.b, s_q.n); copy_buf(d_k.b, s_k.b, s_k.n); copy_buf(d_v.b, s_v.b, s_v.n); copy_buf(d_g.b, s_g.b, s_g.n);
  copy_buf(d_b.b, s_b.b, s_b.n); copy_buf(d_h0.b, s_h0.b, s_h0.n); copy_buf(d_m.b, s_m.b, s_m.n);
  Buf d_y[8], d_hf[8], d_sn[8];
  for (int c = 0; c <= ncand; c++) { d_y[c] = mkbuf(n_v * 2, 0); d_hf[c] = mkbuf(n_h * 4, 0); d_sn[c] = mkbuf(n_snap * 4, 0); }
  Buf rb_y = mkbuf(n_v * 2, 1), rb_h = mkbuf(n_h * 4, 1), rb_s = mkbuf(n_snap * 4, 1);

  VkDescriptorSetLayoutBinding bd[11]; for (int k = 0; k < 11; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 11, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[8]; VkDescriptorSetLayout ls[8]; for (int i = 0; i < 8; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    // bindings: q k v g beta h0 y hf mask g_f32 snap (g binds the same buffer as bf16 and f32 views)
    VkBuffer map[11] = {d_q.b, d_k.b, d_v.b, d_g.b, d_b.b, d_h0.b, d_y[c].b, d_hf[c].b, d_m.b, d_g.b, d_sn[c].b};
    VkDescriptorBufferInfo d[11]; VkWriteDescriptorSet wr[11];
    for (int k = 0; k < 11; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 11, wr, 0, 0);
  }
  Params p0; memset(&p0, 0, sizeof p0);
  p0.count = DV; p0.matrix_m = DK; p0.matrix_n = DV; p0.matrix_k = HV; p0.dims = T; p0.chunk = C; p0.chunks = CH; p0.flags = FL;
  Params p1 = p0; p1.flags = FL | 8u;
  // candidate spec: file[:workgroups_per_head[:chunk]]; a candidate chunk other than the baseline's replays the scan
  // with different chunk boundaries (chunk = T is the single-workgroup scan); y and the final state must still match.
  uint32_t wph[8], cch[8], cn[8]; VkPipeline pipes[8]; Params pc0[8], pc1[8];
  for (int c = 0; c <= ncand; c++) {
    char name[256]; strncpy(name, argv[4 + c], sizeof name - 1); name[sizeof name - 1] = 0;
    wph[c] = 4; cch[c] = C;
    char *colon = strchr(name, ':');
    if (colon) { wph[c] = atoi(colon + 1); *colon = 0; char *c2 = strchr(colon + 1, ':'); if (c2) cch[c] = atoi(c2 + 1); }
    cn[c] = (T + cch[c] - 1) / cch[c];
    pc0[c] = p0; pc0[c].chunk = cch[c]; pc0[c].chunks = cn[c];
    pc1[c] = pc0[c]; pc1[c].flags = FL | 8u;
    pipes[c] = mkpipe(name);
  }
  double b0[8], b1[8]; for (int c = 0; c <= ncand; c++) { b0[c] = b1[c] = 1e30; }
  // correctness run first (one pass 0 then one pass 1, so snapshots and outputs are final)
  for (int c = 0; c <= ncand; c++) {
    if (cn[c] > 1) run_pass(pipes[c], sets[c], &pc0[c], HV * wph[c], 1, 1);
    run_pass(pipes[c], sets[c], &pc1[c], HV * wph[c], cn[c], 1);
  }
  uint16_t *ry = rb_y.p; float *rh = rb_h.p, *rs_ = rb_s.p;
  uint16_t *ref_y = malloc(n_v * 2); float *ref_h = malloc(n_h * 4), *ref_s = malloc(n_snap * 4);
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    copy_buf(rb_y.b, d_y[c].b, n_v * 2); copy_buf(rb_h.b, d_hf[c].b, n_h * 4); copy_buf(rb_s.b, d_sn[c].b, n_snap * 4);
    long by = 0, bh = 0, bs = 0;
    if (c == 0) { memcpy(ref_y, ry, n_v * 2); memcpy(ref_h, rh, n_h * 4); memcpy(ref_s, rs_, n_snap * 4); }
    else {
      for (size_t i = 0; i < n_v; i++) by += ry[i] != ref_y[i];
      for (size_t i = 0; i < n_h; i++) bh += memcmp(&rh[i], &ref_h[i], 4) != 0;
      // pass 0 writes (chunks - 1) snapshots; compare only those (the rest of the buffer is never written)
      if (parity_only && cn[c] > 1 && getenv("GDN_FLIP_SNAPSHOT")) ((uint8_t *)rs_)[0] ^= 1u;
      if (cn[c] == cn[0] && cn[c] > 1) for (size_t i = 0; i < (size_t)(cn[c] - 1) * n_h; i++) bs += memcmp(&rs_[i], &ref_s[i], 4) != 0;
    }
    printf("%-30s %s  mismatches: y=%ld hf=%ld snap=%ld\n", argv[4 + c], c == 0 ? "(baseline)" : (by || bh || bs) ? "MISMATCH" : "bit-identical", by, bh, bs);
    if (by || bh || bs) bad_any = 1;
  }
  if (parity_only || bad_any) return bad_any;
  for (int round = 0; round < 3; round++) for (int c = 0; c <= ncand; c++) {
    if (cn[c] > 1) { double u = run_pass(pipes[c], sets[c], &pc0[c], HV * wph[c], 1, 3); if (u < b0[c]) b0[c] = u; }
    double u1 = run_pass(pipes[c], sets[c], &pc1[c], HV * wph[c], cn[c], 3); if (u1 < b1[c]) b1[c] = u1;
  }
  for (int c = 0; c <= ncand; c++) { if (b0[c] > 1e29) b0[c] = 0; printf("%-30s pass0 %9.1f us  pass1 %9.1f us  total %9.1f us\n", argv[4 + c], b0[c], b1[c], b0[c] + b1[c]); }
  return bad_any;
}
