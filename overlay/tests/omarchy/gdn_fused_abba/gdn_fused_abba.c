// Raw-Vulkan parity check for gated_delta_decode_perrow_pf.comp built with
// -DQKV_BF16=1 -DGDN_CONV_FUSED=1 (plus the production variant defines).
// Fixture mirrors fast::gdn_conv_delta_update's dispatch contract: B=1,
// K=4, equal value/key heads (in_strides[3]=0), raw gates (flag bit 8),
// bf16 A_log/dt_bias, f32 recurrent state. One workgroup per value head.
// Compares y, the recurrent-state out, and the conv carry-out bit for bit.
//
// usage: gdn_fused_abba heads base.spv [cand.spv ...]
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1);} } while (0)

static VkDevice dev; static VkPhysicalDevice pd; static VkPipelineLayout lay; static VkQueue q; static VkCommandPool pool;

typedef struct { uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size, lhs_offset, rhs_offset,
  output_offset, aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags; float alpha, beta_f; uint32_t dims, shape[4], in_strides[4], out_strides[4]; } Params;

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
  if (argc < 3) { fprintf(stderr, "usage: heads base.spv [cand.spv ...]\n"); return 2; }
  const uint32_t HV = atoi(argv[1]);
  if (HV < 1 || HV > 64) { fprintf(stderr, "bad heads\n"); return 2; }
  const uint32_t DK = 128, DV = 128, K = 4;
  const uint32_t KEY_DIM = HV * 128;            // equal heads: Hk = Hv
  const uint32_t C = 2 * KEY_DIM + HV * DV;     // q | k | v channels
  const size_t n_cs = (size_t)(K - 1) * C, n_x = C, n_w = (size_t)C * K;
  const size_t n_h = (size_t)HV * DV * DK, n_y = (size_t)HV * DV, n_gate = (size_t)HV * 128;
  const int ncand = argc - 3;
  if (ncand > 7) { fprintf(stderr, "too many candidate shaders (max 7 + baseline)\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "gdnab", 1, "x", 1, VK_API_VERSION_1_3};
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

  Buf s_cs = mkbuf(n_cs * 2, 1), s_x = mkbuf(n_x * 2, 1), s_w = mkbuf(n_w * 2, 1),
      s_a = mkbuf(HV * 2, 1), s_b = mkbuf(HV * 2, 1), s_h0 = mkbuf(n_h * 4, 1),
      s_al = mkbuf(HV * 2, 1), s_dt = mkbuf(HV * 2, 1), s_ng = mkbuf(n_gate * 2, 1),
      s_nw = mkbuf(128 * 2, 1);
  uint16_t *pcs = s_cs.p, *px = s_x.p, *pw = s_w.p, *pa = s_a.p, *pb = s_b.p,
           *pal = s_al.p, *pdt = s_dt.p, *png = s_ng.p, *pnw = s_nw.p;
  float *ph = s_h0.p;
  for (size_t i = 0; i < n_cs; i++) pcs[i] = f2bf(gauss() * 0.03f);
  for (size_t i = 0; i < n_x; i++) px[i] = f2bf(gauss() * 0.09f);
  for (size_t i = 0; i < n_w; i++) pw[i] = f2bf(0.5f + gauss() * 0.25f);
  for (uint32_t i = 0; i < HV; i++) pa[i] = f2bf(gauss() * 2.0f);
  for (uint32_t i = 0; i < HV; i++) pb[i] = f2bf(gauss() * 0.7f);
  for (uint32_t i = 0; i < HV; i++) pal[i] = f2bf(-4.0f - 3.0f * rndf());
  for (uint32_t i = 0; i < HV; i++) pdt[i] = f2bf(0.5f + rndf());
  for (size_t i = 0; i < n_h; i++) ph[i] = gauss() * 0.02f;
  for (size_t i = 0; i < n_gate; i++) png[i] = f2bf(gauss() * 0.5f);
  for (uint32_t i = 0; i < 128; i++) pnw[i] = f2bf(0.9f + 0.2f * rndf());
  Buf d_cs = mkbuf(n_cs * 2, 0), d_x = mkbuf(n_x * 2, 0), d_w = mkbuf(n_w * 2, 0),
      d_a = mkbuf(HV * 2, 0), d_b = mkbuf(HV * 2, 0), d_h0 = mkbuf(n_h * 4, 0),
      d_al = mkbuf(HV * 2, 0), d_dt = mkbuf(HV * 2, 0), d_cso = mkbuf(n_cs * 2, 0),
      d_ng = mkbuf(n_gate * 2, 0), d_nw = mkbuf(128 * 2, 0);
  copy_buf(d_cs.b, s_cs.b, s_cs.n); copy_buf(d_x.b, s_x.b, s_x.n);
  copy_buf(d_w.b, s_w.b, s_w.n); copy_buf(d_a.b, s_a.b, s_a.n);
  copy_buf(d_b.b, s_b.b, s_b.n); copy_buf(d_h0.b, s_h0.b, s_h0.n);
  copy_buf(d_al.b, s_al.b, s_al.n); copy_buf(d_dt.b, s_dt.b, s_dt.n);
  copy_buf(d_ng.b, s_ng.b, s_ng.n); copy_buf(d_nw.b, s_nw.b, s_nw.n);
  Buf d_y[8], d_hf[8], d_co[8];
  for (int c = 0; c <= ncand; c++) { d_y[c] = mkbuf(n_y * 2, 0); d_hf[c] = mkbuf(n_h * 4, 0); d_co[c] = mkbuf(n_cs * 2, 0); }
  Buf rb = mkbuf(n_h * 4, 1);

  VkDescriptorSetLayoutBinding bd[13]; for (int k = 0; k < 13; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 13, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 13 * 8}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[8]; VkDescriptorSetLayout ls[8]; for (int i = 0; i < 8; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    // fused contract: conv_state conv_x conv_w | a b s_in y s_out A_log dt | conv_state_out norm_gate norm_w
    VkBuffer map[13] = {d_cs.b, d_x.b, d_w.b, d_a.b, d_b.b, d_h0.b, d_y[c].b, d_hf[c].b, d_al.b, d_dt.b, d_co[c].b, d_ng.b, d_nw.b};
    VkDescriptorBufferInfo d[13]; VkWriteDescriptorSet wr[13];
    for (int k = 0; k < 13; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 13, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.count = DK; p.operation = K; p.lhs_size = K - 1; p.rhs_size = KEY_DIM;
  p.reduce_size = C; p.matrix_m = DK; p.matrix_n = DV; p.matrix_k = HV;
  p.flags = 8u; p.dims = 1;
  float qk_eps = 1e-5f, qk_sq = 1.0f, qk_sk = 1.0f;
  memcpy(&p.out_strides[1], &qk_eps, 4);
  memcpy(&p.out_strides[2], &qk_sq, 4);
  memcpy(&p.out_strides[3], &qk_sk, 4);
  p.in_strides[2] = HV;   // A_log/dt_bias index head % Hv
  p.alpha = 1e-5f;        // gated-norm eps

  VkPipeline pipes[8];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[2 + c]);
  for (int c = 0; c <= ncand; c++) run_pass(pipes[c], sets[c], &p, HV);

  uint32_t *ro = rb.p;
  uint32_t *ref_y = malloc(n_y * 2), *ref_h = malloc(n_h * 4), *ref_c = malloc(n_cs * 2);
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    long by = 0, bh = 0, bc = 0, nz = 0;
    copy_buf(rb.b, d_y[c].b, n_y * 2);
    if (c == 0) memcpy(ref_y, ro, n_y * 2);
    else for (size_t i = 0; i < n_y / 2; i++) if (ro[i] != ref_y[i]) by++;
    { char on[64]; snprintf(on, sizeof on, "gdn_y.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 2, n_y, of); fclose(of); } }
    copy_buf(rb.b, d_hf[c].b, n_h * 4);
    if (c == 0) memcpy(ref_h, ro, n_h * 4);
    else for (size_t i = 0; i < n_h; i++) if (ro[i] != ref_h[i]) bh++;
    { char on[64]; snprintf(on, sizeof on, "gdn_h.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 4, n_h, of); fclose(of); } }
    copy_buf(rb.b, d_co[c].b, n_cs * 2);
    if (c == 0) memcpy(ref_c, ro, n_cs * 2);
    else for (size_t i = 0; i < n_cs / 2; i++) if (ro[i] != ref_c[i]) bc++;
    { char on[64]; snprintf(on, sizeof on, "gdn_co.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 2, n_cs, of); fclose(of); } }
    { FILE *of = fopen("gdn_y.0.bin", "rb"); uint16_t *yy = malloc(n_y * 2);
      if (of) { if (fread(yy, 2, n_y, of) == n_y) { for (size_t i = 0; i < n_y; i++) if (yy[i] != 0 && yy[i] != 0x8000u) nz++; } fclose(of); } free(yy); }
    printf("%-44s %s  mismatches: y=%ld state=%ld conv_out=%ld nonzero_y=%ld\n", argv[2 + c],
           c == 0 ? "(baseline)" : (by || bh || bc) ? "MISMATCH" : "bit-identical", by, bh, bc, nz);
    if (by || bh || bc) bad_any = 1;
  }
  return bad_any;
}
