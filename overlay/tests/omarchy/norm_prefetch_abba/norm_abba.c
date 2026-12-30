// Raw-Vulkan parity check for fast_norm_apple.comp compiled with
// -DQ4_SLC_PREFETCH: one workgroup per RMSNorm row plus extra prefetch
// workgroups. Every shader runs on the same deterministic bf16 fixture:
// `rows` rows of `width` elements, a bf16 weight vector, and aux_size
// uvec4 packed-weight words for the prefetch path. Compares the bf16
// output rows bit for bit against the first (baseline) shader and checks
// every prefetch sink word against the XOR the header computes.
//
// usage: norm_abba rows width extra_wgs base.spv [cand.spv ...]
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
  if (argc < 5) { fprintf(stderr, "usage: rows width extra_wgs base.spv [cand.spv ...]\n"); return 2; }
  const uint32_t ROWS = atoi(argv[1]), W = atoi(argv[2]), EXTRA = atoi(argv[3]);
  if (ROWS < 1 || W < 32 || W > 65536 || W % 256 || EXTRA > 64) { fprintf(stderr, "bad rows/width/extra\n"); return 2; }
  const uint32_t NQ4 = 4096;   // packed-weight uvec4 words for the prefetch path
  const int ncand = argc - 5;
  if (ncand > 8) { fprintf(stderr, "too many candidate shaders (max 8)\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "normab", 1, "x", 1, VK_API_VERSION_1_3};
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
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  const size_t n_x = (size_t)ROWS * W, xz = n_x * 2;
  const size_t wz = (size_t)W * 2, q4z = (size_t)NQ4 * 16;
  const uint32_t n_sink = EXTRA * 256, sinkz = n_sink * 4;
  Buf s_x = mkbuf(xz, 1), s_w = mkbuf(wz, 1), s_q4 = mkbuf(q4z, 1);
  uint16_t *px = s_x.p, *pw16 = s_w.p; uint32_t *pq4 = s_q4.p;
  for (size_t i = 0; i < n_x; i++) px[i] = f2bf((rndf() - 0.5f) * 4.0f);
  for (size_t i = 0; i < W; i++) pw16[i] = f2bf(0.5f + rndf());
  for (size_t i = 0; i < NQ4 * 4; i++) pq4[i] = 17u * (uint32_t)(i / 4) + (uint32_t)(i % 4);
  Buf d_x = mkbuf(xz, 0), d_w = mkbuf(wz, 0), d_q4 = mkbuf(q4z, 0), rb = mkbuf(xz, 1);
  copy_buf(d_x.b, s_x.b, xz); copy_buf(d_w.b, s_w.b, wz); copy_buf(d_q4.b, s_q4.b, q4z);
  Buf d_o[9], d_sink[9], rsb = mkbuf(sinkz ? sinkz : 4, 1);
  for (int c = 0; c <= ncand; c++) { d_o[c] = mkbuf(xz, 0); d_sink[c] = mkbuf(sinkz ? sinkz : 4, 0); }

  VkDescriptorSetLayoutBinding bd[5]; for (int k = 0; k < 5; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 5, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 * 5}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 9, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[9]; VkDescriptorSetLayout ls[9]; for (int i = 0; i < 9; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    VkBuffer map[5] = {d_x.b, d_w.b, d_q4.b, d_o[c].b, d_sink[c].b};
    VkDescriptorBufferInfo d[5]; VkWriteDescriptorSet wr[5];
    for (int k = 0; k < 5; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 5, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.count = ROWS; p.lhs_size = W; p.reduce_size = W; p.output_size = ROWS;
  p.aux_size = NQ4; p.matrix_k = 1; p.flags = 0; p.alpha = 1e-5f;

  VkPipeline pipes[9];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[4 + c]);
  for (int c = 0; c <= ncand; c++) run_pass(pipes[c], sets[c], &p, ROWS + EXTRA);

  uint16_t *ro = rb.p;
  uint16_t *ref = malloc(xz);
  uint32_t *rso = rsb.p;
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    copy_buf(rb.b, d_o[c].b, xz);
    { char on[64]; snprintf(on, sizeof on, "norm_out.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 2, n_x, of); fclose(of); } }
    long bo = 0, bz = 0, nz = 0;
    if (c == 0) memcpy(ref, ro, xz);
    else {
      for (size_t i = 0; i < n_x; i++) {
        if (ro[i] == ref[i]) continue;
        if ((ro[i] == 0 || ro[i] == 0x8000u) && (ref[i] == 0 || ref[i] == 0x8000u)) { bz++; continue; }
        bo++;
      }
    }
    for (size_t i = 0; i < n_x; i++) if (ro[i] != 0 && ro[i] != 0x8000u) nz++;
    printf("%-44s %s  mismatches: out=%ld signed-zero=%ld nonzero=%ld\n", argv[4 + c], c == 0 ? "(baseline)" : (bo || bz) ? "MISMATCH" : "bit-identical", bo, bz, nz);
    if (bo) bad_any = 1;
    if (n_sink) {
      copy_buf(rsb.b, d_sink[c].b, sinkz);
      const uint32_t stride = EXTRA * 256;
      long bad = 0;
      for (uint32_t lane = 0; lane < n_sink; lane++) {
        uint32_t ax = 0, ay = 0, az = 0, aw = 0;
        for (uint32_t i = lane; i < NQ4; i += stride) {
          ax ^= pq4[i * 4 + 0]; ay ^= pq4[i * 4 + 1]; az ^= pq4[i * 4 + 2]; aw ^= pq4[i * 4 + 3];
        }
        if (rso[lane] != (ax ^ ay ^ az ^ aw)) bad++;
      }
      printf("%-44s sinks: %ld of %u wrong%s\n", argv[4 + c], bad, n_sink, c == 0 ? " (no prefetch path)" : "");
      if (c > 0 && bad) bad_any = 1;
    }
  }
  return bad_any;
}
