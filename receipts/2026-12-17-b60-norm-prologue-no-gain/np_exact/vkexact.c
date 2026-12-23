// Bit-exactness harness for the norm-prologue Q4 word GEMV (QMM_NORM_PROLOGUE).
// For many random rows it checks, bit for bit:
//   (1) the prologue's normalised x (QMM_NP_DUMP build) == the standalone
//       fast_norm.comp (-DUSE_BF16) output, and
//   (2) the final GEMV output of the prologue kernel == base R2S16 GEMV reading
//       the standalone norm's output.
// Covers extreme magnitudes, the unit-offset weight flag, several eps values.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1);} } while (0)

static VkDevice dev; static VkPhysicalDevice pd; static VkPipelineLayout lay;

typedef struct { uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size, lhs_offset, rhs_offset,
  output_offset, aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags; float alpha, beta; uint32_t dims, shape[4], in_strides[4], out_strides[4]; } Params;

static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  fprintf(stderr, "no memtype\n"); exit(2);
}
typedef struct { VkBuffer b; void *p; size_t n; } Buf;
static Buf mkbuf(size_t sz) {
  Buf r; r.n = sz;
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
  CK(vkCreateBuffer(dev, &bi, 0, &r.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, memtype(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, 0, &m)); CK(vkBindBufferMemory(dev, r.b, m, 0)); CK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &r.p));
  memset(r.p, 0, sz); return r;
}
static uint32_t *load_spv(const char *p, size_t *n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
  uint32_t *b = malloc(*n); if (fread(b, 1, *n, f) != *n) exit(1); fclose(f); return b;
}
static VkPipeline mkpipe(const char *spv, int sg32) {
  size_t n; uint32_t *code = load_spv(spv, &n);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm));
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo ss = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, 0, 32};
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, sg32 ? &ss : 0, sg32 ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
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
static uint16_t f2bf(float v) { uint32_t b; memcpy(&b, &v, 4); if (v != v) return (uint16_t)((b >> 16) | 0x40u); return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
static float gauss(void) { float s = 0; for (int i = 0; i < 12; i++) s += rndf(); return s - 6.0f; }

#define K 4096
#define N 12288
int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : ".";
  int trials = argc > 2 ? atoi(argv[2]) : 60;
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkexact", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; i++) { VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Intel")) { pd = pds[i]; printf("device: %s\n", pr.deviceName); } }
  if (!pd) return 1;
  uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.synchronization2 = VK_TRUE; f13.subgroupSizeControl = VK_TRUE; f13.computeFullSubgroups = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f13}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);

  // Buffers: 0 x(raw or normed) / 1 weights / 2 scales / 3 biases / 4 out / 5 norm weight
  Buf bx = mkbuf(K * 2), by = mkbuf(K * 2), bw = mkbuf((size_t)N * (K / 8) * 4), bs = mkbuf((size_t)N * (K / 64) * 2),
      bb = mkbuf((size_t)N * (K / 64) * 2), bnw = mkbuf(K * 2), bo_base = mkbuf((size_t)N * 2), bo_np = mkbuf((size_t)N * 2),
      bo_dump = mkbuf((size_t)N * 2), bo_dummy = mkbuf(16);
  VkDescriptorSetLayoutBinding bd[6]; for (int k = 0; k < 6; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 6, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[4];  // 0: norm(x->y)  1: base gemv(y)  2: np gemv(x,nw)->o_np   3: np dump(x,nw)->o_dump
  VkDescriptorSetLayout ls[4] = {dsl, dsl, dsl, dsl};
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 4, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  VkBuffer map[4][6] = {
    {bx.b, bnw.b, bo_dummy.b, by.b, bo_dummy.b, bo_dummy.b},          // norm: in=0, w=1, out=3
    {by.b, bw.b, bs.b, bb.b, bo_base.b, bo_dummy.b},                  // base gemv reads normed y
    {bx.b, bw.b, bs.b, bb.b, bo_np.b, bnw.b},                         // prologue gemv
    {bx.b, bw.b, bs.b, bb.b, bo_dump.b, bnw.b}};                      // prologue dump
  for (int s = 0; s < 4; s++) { VkDescriptorBufferInfo d[6]; VkWriteDescriptorSet w[6];
    for (int k = 0; k < 6; k++) { d[k] = (VkDescriptorBufferInfo){map[s][k], 0, VK_WHOLE_SIZE}; w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[s], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 6, w, 0, 0); }

  char path[512];
  snprintf(path, sizeof path, "%s/fast_rms_norm_bf16.spv", dir); VkPipeline pnorm = mkpipe(path, 0);
  snprintf(path, sizeof path, "%s/r2s16_base.spv", dir); VkPipeline pbase = mkpipe(path, 1);
  snprintf(path, sizeof path, "%s/r2s16_np.spv", dir); VkPipeline pnp = mkpipe(path, 1);
  snprintf(path, sizeof path, "%s/r2s16_np_dump.spv", dir); VkPipeline pdump = mkpipe(path, 1);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; VkCommandPool pool; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fi, 0, &fence));

  // Static weights (same for all trials): random packed nibbles + small positive scales/biases.
  uint32_t *w32 = bw.p; for (size_t i = 0; i < (size_t)N * (K / 8); i++) w32[i] = rnd() ^ (rnd() << 16);
  uint16_t *s16 = bs.p, *b16 = bb.p; for (size_t i = 0; i < (size_t)N * (K / 64); i++) { s16[i] = f2bf(0.002f + 0.02f * rndf()); b16[i] = f2bf(-0.05f + 0.1f * rndf()); }

  const float epss[3] = {1e-6f, 1e-5f, 1e-12f};
  long norm_bad = 0, out_bad = 0, total = 0;
  for (int t = 0; t < trials; t++) {
    int unit = t % 3 == 2, eps_i = t % 3;
    float mag = (t % 7 == 0) ? 3000.0f : (t % 7 == 1) ? 1e-3f : 1.0f;   // extreme magnitudes included
    uint16_t *x = bx.p, *nw = bnw.p;
    for (int i = 0; i < K; i++) {
      float v = mag * gauss(); if ((rnd() & 255u) == 0) v *= 40.0f;     // occasional outliers
      x[i] = f2bf(v);
      nw[i] = f2bf(unit ? (-0.3f + 0.6f * rndf()) : (0.5f + 1.5f * rndf()));
    }
    Params pn; memset(&pn, 0, sizeof pn);   // standalone norm params exactly as norm_params() + RMSNorm::eval_gpu set them
    pn.count = K; pn.reduce_size = K; pn.output_size = 1; pn.alpha = epss[eps_i]; pn.lhs_size = K; pn.flags = unit ? 16u : 0u;
    Params pg; memset(&pg, 0, sizeof pg);    // plain GEMV params (matrix_m=1, batch=1)
    pg.operation = 4; pg.reduce_size = 64; pg.matrix_m = 1; pg.matrix_n = N; pg.matrix_k = K; pg.shape[0] = 1; pg.count = N; pg.output_size = N;
    Params pp = pg; pp.alpha = epss[eps_i] * (getenv("NP_NEG") ? 8.0f : 1.0f); pp.dims = unit ? 1u : 0u; pp.lhs_size = K; pp.rhs_size = 0;

    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
    #define DISP(pipe, set, prm, groups) do { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &sets[set], 0, 0); \
      vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), &prm); vkCmdDispatch(cb, groups, 1, 1); cbarrier(cb); } while (0)
    DISP(pnorm, 0, pn, 1);
    DISP(pbase, 1, pg, (N + 31) / 32);
    DISP(pnp, 2, pp, getenv("NP_GRID") ? (uint32_t)atoi(getenv("NP_GRID")) : (N + 31) / 32);
    DISP(pdump, 3, pp, 1);
    CK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb};
    CK(vkResetFences(dev, 1, &fence)); CK(vkQueueSubmit(q, 1, &si, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull));
    vkFreeCommandBuffers(dev, pool, 1, &cb);

    long nb = 0, ob = 0; uint16_t *y = by.p, *dump = bo_dump.p, *ob_ = bo_base.p, *on_ = bo_np.p;
    for (int i = 0; i < K; i++) if (y[i] != dump[i]) { if (nb < 3) printf("  trial %d norm mismatch @%d: std=%04x prologue=%04x (x=%04x)\n", t, i, y[i], dump[i], x[i]); nb++; }
    for (int i = 0; i < N; i++) if (ob_[i] != on_[i]) { if (ob < 3) printf("  trial %d gemv mismatch @%d: base=%04x prologue=%04x\n", t, i, ob_[i], on_[i]); ob++; }
    norm_bad += nb; out_bad += ob; total++;
    if (nb || ob) printf("trial %d (mag=%g eps=%g unit=%d): norm_mismatch=%ld gemv_mismatch=%ld\n", t, mag, epss[eps_i], unit, nb, ob);
  }
  printf("RESULT trials=%ld norm_elems_checked=%ld norm_mismatches=%ld gemv_elems_checked=%ld gemv_mismatches=%ld\n", total, total * K, norm_bad, total * N, out_bad);
  printf(norm_bad == 0 && out_bad == 0 ? "BIT-EXACT: prologue == standalone norm + base GEMV on every checked element\n" : "NOT BIT-EXACT\n");
  return norm_bad || out_bad;
}
