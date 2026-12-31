// Raw-Vulkan parity check for sdpa_decode_split_q8_ms_p1.comp (Split-K
// affine-q4/q8 decode SDPA, phase 1). Reproduces the primitive's dispatch:
// grid (nblocks, kv_heads, rows), contiguous bf16/quantized fixture,
// broadcast mask with -inf holes to exercise the KV8 value-read skip.
// Compares the f32 scratch tile (per-block max/sum + partial outputs)
// bit for bit between the pre-change and head kernels.
//
// usage: sdpa_p1_abba heads klen D group bits base.spv [cand.spv ...]
//   heads = SPLIT_R of the build; kv_heads fixed at 1; rows fixed at 1.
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
static float gauss(void) { float u = rndf() + 1e-9f, v = rndf(); return sqrtf(-2.f * logf(u)) * cosf(6.2831853f * v); }
static uint16_t f2bf(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }

static void run_pass(VkPipeline pipe, VkDescriptorSet set, Params *pp, uint32_t x, uint32_t y, uint32_t z) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  vkCmdDispatch(cb, x, y, z); cbarrier(cb);
  CK(vkEndCommandBuffer(cb));
  submit_wait(cb);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: heads klen D group bits base.spv [cand.spv ...]\n"); return 2; }
  const uint32_t H = atoi(argv[1]), KL = atoi(argv[2]), D = atoi(argv[3]), GS = atoi(argv[4]), BITS = atoi(argv[5]);
  if (!H || !KL || (D != 128 && D != 256) || (GS != 32 && GS != 64) || (BITS != 4 && BITS != 8) || H > 8) return 2;
  const uint32_t NB = (KL + 127) / 128;          // blocks
  const uint32_t WPK = D * BITS / 32;            // u32 words per key/value
  const uint32_t GPK = D / GS;                   // groups per key/value
  const size_t n_q = (size_t)H * D;
  const size_t n_kv = (size_t)KL * WPK;
  const size_t n_s = (size_t)KL * GPK;
  const size_t n_sc = (size_t)H * NB * (D + 4);
  const int ncand = argc - 7;
  if (ncand < 0 || ncand > 7) return 2;

  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "p1ab", 1, "x", 1, VK_API_VERSION_1_3};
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
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.storageBuffer8BitAccess = VK_TRUE; f12.shaderInt8 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  Buf s_q = mkbuf(n_q * 2, 1), s_kq = mkbuf(n_kv * 4, 1), s_ks = mkbuf(n_s * 2, 1),
      s_kb = mkbuf(n_s * 2, 1), s_vq = mkbuf(n_kv * 4, 1), s_vs = mkbuf(n_s * 2, 1),
      s_vb = mkbuf(n_s * 2, 1), s_mk = mkbuf(KL * 2, 1);
  uint16_t *pq = s_q.p, *pks = s_ks.p, *pkb = s_kb.p, *pvs = s_vs.p, *pvb = s_vb.p, *pm = s_mk.p;
  uint32_t *pkq = s_kq.p, *pvq = s_vq.p;
  for (size_t i = 0; i < n_q; i++) pq[i] = f2bf(gauss() * 0.5f);
  for (size_t i = 0; i < n_kv; i++) { pkq[i] = rnd(); pvq[i] = rnd(); }
  for (size_t i = 0; i < n_s; i++) {
    pks[i] = f2bf(0.02f + 0.03f * rndf()); pkb[i] = f2bf(gauss() * 0.1f);
    pvs[i] = f2bf(0.02f + 0.03f * rndf()); pvb[i] = f2bf(gauss() * 0.1f);
  }
  // Broadcast mask: mostly 0, a finite bias, and -inf holes incl. at
  // block boundaries so the KV8 skip sees mixed tiles.
  for (uint32_t i = 0; i < KL; i++) pm[i] = f2bf(0.0f);
  for (uint32_t i = 1; i < KL; i += 7) pm[i] = 0xff80u;
  if (KL > 130) pm[128] = 0xff80u;
  if (KL > 5) pm[3] = f2bf(0.25f);

  Buf d_q = mkbuf(n_q * 2, 0), d_kq = mkbuf(n_kv * 4, 0), d_ks = mkbuf(n_s * 2, 0),
      d_kb = mkbuf(n_s * 2, 0), d_vq = mkbuf(n_kv * 4, 0), d_vs = mkbuf(n_s * 2, 0),
      d_vb = mkbuf(n_s * 2, 0), d_mk = mkbuf(KL * 2, 0), d_sc[8];
  copy_buf(d_q.b, s_q.b, s_q.n); copy_buf(d_kq.b, s_kq.b, s_kq.n);
  copy_buf(d_ks.b, s_ks.b, s_ks.n); copy_buf(d_kb.b, s_kb.b, s_kb.n);
  copy_buf(d_vq.b, s_vq.b, s_vq.n); copy_buf(d_vs.b, s_vs.b, s_vs.n);
  copy_buf(d_vb.b, s_vb.b, s_vb.n); copy_buf(d_mk.b, s_mk.b, s_mk.n);
  for (int c = 0; c <= ncand; c++) d_sc[c] = mkbuf(n_sc * 4, 0);
  Buf rb = mkbuf(n_sc * 4, 1);

  VkDescriptorSetLayoutBinding bd[9]; for (int k = 0; k < 9; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 9, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[8]; VkDescriptorSetLayout ls[8]; for (int i = 0; i < 8; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    VkBuffer map[9] = {d_q.b, d_kq.b, d_ks.b, d_kb.b, d_vq.b, d_vs.b, d_vb.b, d_sc[c].b, d_mk.b};
    VkDescriptorBufferInfo d[9]; VkWriteDescriptorSet wr[9];
    for (int k = 0; k < 9; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 9, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.count = H * NB; p.operation = GS;
  p.lhs_size = 0;                    // vq_offset
  p.rhs_size = n_s;                  // vs_head_stride (bf16)
  p.reduce_size = GPK;               // vs_key_stride
  p.output_size = 0;                 // vs_offset
  p.lhs_offset = 0;                  // q offset
  p.rhs_offset = 0;                  // kq offset
  p.output_offset = 0;
  p.aux_size = n_q;                  // q row stride (bf16)
  p.aux_offset = 0;                  // ks offset
  p.matrix_m = H; p.matrix_n = 1; p.matrix_k = KL;
  p.flags = 1u;                      // has_mask
  p.alpha = 0.0625f;
  p.dims = 0;                        // mask_q_stride: broadcast along q_len
  p.shape[0] = D;                    // q head stride
  p.shape[1] = n_kv;                 // kq head stride (u32)
  p.shape[2] = WPK;                  // kq key stride
  p.shape[3] = 0;                    // mask offset
  p.in_strides[0] = 0;               // mask head stride: broadcast
  p.in_strides[1] = n_s;             // ks head stride (bf16)
  p.in_strides[2] = GPK;             // ks key stride
  p.in_strides[3] = 1;               // mask key stride
  p.out_strides[0] = n_kv;           // vq head stride (u32)
  p.out_strides[1] = 0;              // kb offset
  p.out_strides[2] = WPK;            // vq key stride
  p.out_strides[3] = 0;              // vb offset

  VkPipeline pipes[8];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[6 + c]);
  for (int c = 0; c <= ncand; c++) run_pass(pipes[c], sets[c], &p, NB, 1, 1);

  float *ro = rb.p, *ref = malloc(n_sc * 4);
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    long bad = 0, live = 0;
    copy_buf(rb.b, d_sc[c].b, n_sc * 4);
    if (c == 0) memcpy(ref, ro, n_sc * 4);
    else for (size_t i = 0; i < n_sc; i++) {
      uint32_t a, b; memcpy(&a, &ro[i], 4); memcpy(&b, &ref[i], 4);
      if (a != b) bad++;
    }
    for (size_t i = 0; i < n_sc; i++) if (isfinite(ro[i]) && ro[i] != 0.0f) live++;
    { char on[64]; snprintf(on, sizeof on, "p1_sc.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 4, n_sc, of); fclose(of); } }
    printf("%-44s %s  scratch mismatches: %ld / %zu (nonzero_finite=%ld)\n", argv[6 + c],
           c == 0 ? "(baseline)" : bad ? "MISMATCH" : "bit-identical", bad, n_sc, live);
    if (bad) bad_any = 1;
  }
  return bad_any;
}
