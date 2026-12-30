// Raw-Vulkan bit-exactness check of the two-pass decode SDPA merge kernel
// (sdpa_decode_native_p2.comp): every candidate SPIR-V is dispatched on the
// same deterministic scratch fixture - per head, `blocks` block maxima,
// `blocks` block sums, and PAIRS*blocks*SIMD packed f16 output pairs - and
// the f16 output rows are compared bit for bit against the first (baseline)
// shader. Written for the spec-evidence sidecar of
// perf/sdpa-native-split-merge-transpose.
//
// usage: sdpa_p2_abba dim heads blocks base.spv [cand.spv ...]
//   dim    = SDPA_DIM the shaders were compiled with (64 or 128)
//   heads  = number of output heads (grid.x workgroups)
//   blocks = partial-block count per head (params.flags)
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

// IEEE-754 binary32 -> binary16, round to nearest even, saturating to inf.
static uint16_t f2h(float v) {
  uint32_t b; memcpy(&b, &v, 4);
  uint32_t sign = (b >> 16) & 0x8000u, e = (b >> 23) & 0xffu, m = b & 0x7fffffu;
  if (e == 255) return (uint16_t)(sign | (m ? 0x7e00u : 0x7c00u));
  int h = (int)e - 127 + 15;
  if (h >= 31) return (uint16_t)(sign | 0x7c00u);
  if (h <= 0) {
    if (h < -10) return (uint16_t)sign;
    m |= 0x800000u;
    uint32_t sh = (uint32_t)(14 - h), half = m >> sh;
    if ((m >> (sh - 1)) & 1u) half += (m & ((1u << (sh - 1)) - 1u)) ? 1u : (half & 1u);
    return (uint16_t)(sign | half);
  }
  uint32_t half = (uint32_t)h << 10 | (m >> 13);
  if (m & 0x1000u) half += (m & 0xfffu) ? 1u : (half & 1u);
  return (uint16_t)(sign | half);
}
static float h2f(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  if (e == 0) { float v = ldexpf((float)m, -24); return sign ? -v : v; }
  uint32_t b = sign | ((e == 31 ? 255u : e - 15 + 127) << 23) | (m << 13);
  float v; memcpy(&v, &b, 4); return v;
}

static void run_pass(VkPipeline pipe, VkDescriptorSet set, Params *pp, uint32_t heads, int reps) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  for (int r = 0; r < reps; r++) { vkCmdDispatch(cb, heads, 1, 1); cbarrier(cb); }
  CK(vkEndCommandBuffer(cb));
  submit_wait(cb);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: dim heads blocks base.spv [cand.spv ...]\n"); return 2; }
  const uint32_t DIM = atoi(argv[1]), HEADS = atoi(argv[2]), BLOCKS = atoi(argv[3]);
  if (DIM != 64 && DIM != 128) { fprintf(stderr, "dim must be 64 or 128\n"); return 2; }
  if (HEADS < 1 || HEADS > 1024 || BLOCKS < 1 || BLOCKS > 8192) { fprintf(stderr, "bad heads/blocks\n"); return 2; }
  const uint32_t PAIRS = DIM / 64, STRIDE = 2 + 32 * PAIRS;
  const int ncand = argc - 5;
  if (ncand > 8) { fprintf(stderr, "too many candidate shaders (max 8)\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "sdpap2", 1, "x", 1, VK_API_VERSION_1_3};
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
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.shaderFloat16 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  const size_t n_scr = (size_t)HEADS * BLOCKS * STRIDE, scrz = n_scr * 4;
  const size_t n_out = (size_t)HEADS * DIM, oz = n_out * 2;
  Buf s_scr = mkbuf(scrz, 1);
  uint32_t *pw = s_scr.p;
  for (uint32_t h = 0; h < HEADS; h++) {
    uint32_t hb = h * BLOCKS * STRIDE;
    for (uint32_t b = 0; b < BLOCKS; b++) {
      float mx = -1.0f + 0.25f * (float)((h * 7 + b * 3) % 9);
      float sm = 0.5f + 0.125f * (float)((h * 5 + b * 11) % 8);
      memcpy(&pw[hb + b], &mx, 4);
      memcpy(&pw[hb + BLOCKS + b], &sm, 4);
    }
    for (uint32_t p = 0; p < PAIRS; p++)
      for (uint32_t b = 0; b < BLOCKS; b++)
        for (uint32_t lane = 0; lane < 32; lane++) {
          float v0 = ((float)(rnd() & 0xFFF) - 2048.0f) / 512.0f;
          float v1 = ((float)(rnd() & 0xFFF) - 2048.0f) / 512.0f;
          pw[hb + 2 * BLOCKS + (p * BLOCKS + b) * 32 + lane] = (uint32_t)f2h(v0) | ((uint32_t)f2h(v1) << 16);
        }
  }
  Buf d_scr = mkbuf(scrz, 0), rb = mkbuf(oz, 1);
  copy_buf(d_scr.b, s_scr.b, scrz);
  Buf d_o[9];
  for (int c = 0; c <= ncand; c++) d_o[c] = mkbuf(oz, 0);

  VkDescriptorSetLayoutBinding bd[2]; for (int k = 0; k < 2; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 2, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 * 2}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 9, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet sets[9]; VkDescriptorSetLayout ls[9]; for (int i = 0; i < 9; i++) ls[i] = dsl;
  VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, (uint32_t)ncand + 1, ls}; CK(vkAllocateDescriptorSets(dev, &dai, sets));
  for (int c = 0; c <= ncand; c++) {
    VkBuffer map[2] = {d_scr.b, d_o[c].b};
    VkDescriptorBufferInfo d[2]; VkWriteDescriptorSet wr[2];
    for (int k = 0; k < 2; k++) { d[k] = (VkDescriptorBufferInfo){map[k], 0, VK_WHOLE_SIZE}; wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, sets[c], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &d[k]}; }
    vkUpdateDescriptorSets(dev, 2, wr, 0, 0);
  }
  Params p; memset(&p, 0, sizeof p);
  p.flags = BLOCKS; p.output_size = (uint32_t)n_out;

  VkPipeline pipes[9];
  for (int c = 0; c <= ncand; c++) pipes[c] = mkpipe(argv[4 + c]);

  for (int c = 0; c <= ncand; c++) run_pass(pipes[c], sets[c], &p, HEADS, 1);
  uint16_t *ro = rb.p;
  uint16_t *ref = malloc(oz);
  int bad_any = 0;
  for (int c = 0; c <= ncand; c++) {
    copy_buf(rb.b, d_o[c].b, oz);
    { char on[64]; snprintf(on, sizeof on, "p2_out.%d.bin", c);
      FILE *of = fopen(on, "wb"); if (of) { fwrite(ro, 2, n_out, of); fclose(of); } }
    long bo = 0, bz = 0, nz = 0;
    if (c == 0) memcpy(ref, ro, oz);
    else {
      for (size_t i = 0; i < n_out; i++) {
        if (ro[i] == ref[i]) continue;
        if ((ro[i] == 0 || ro[i] == 0x8000u) && (ref[i] == 0 || ref[i] == 0x8000u)) { bz++; continue; }
        bo++;
      }
    }
    for (size_t i = 0; i < n_out; i++) if (ro[i] != 0 && ro[i] != 0x8000u) nz++;
    printf("%-44s %s  mismatches: out=%ld signed-zero=%ld nonzero=%ld\n", argv[4 + c], c == 0 ? "(baseline)" : (bo || bz) ? "MISMATCH" : "bit-identical", bo, bz, nz);
    if (bo) bad_any = 1;
  }
  printf("first8 f16:");
  for (int i = 0; i < 8 && i < (int)n_out; i++) printf(" %g", (double)h2f(ref[i]));
  printf("\n");
  return bad_any;
}
