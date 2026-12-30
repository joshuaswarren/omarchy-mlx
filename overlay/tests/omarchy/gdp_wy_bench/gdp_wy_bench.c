// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone Vulkan parity + matched ABBA benchmark harness comparing:
//   Arm A (baseline): gated_delta_prefill.comp -DPRODUCT=1 (scalar 4-lane scan, SG=16)
//   Arm B (candidate): 3-Stage Decoupled Parallel Schur-Euler WY coopmat
//                      (gated_delta_product_wy.comp -DWY_STAGE={1,2,3}, SG=32)
// against an exact FP64 host reference.
//
// Usage:
//   gdp_wy_bench <mode: parity|abba> <T> <Hv> <Dk> <Dv> <flags> <pattern>
//                <base.spv> <prep.spv> <scan.spv> <out.spv> [pairs] [reps]
//   flags:   bit2 (4) = f32 g, bit4 (16) = f32 beta
//   pattern: 0 = normalized random Gaussian (model-like),
//            1 = adversarial unit-correlated keys (cos=1, beta=1, g=0.999),
//            2 = extreme decay (g=0.1/token)
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define CK(x) do { \
  VkResult r_ = (x); \
  if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); \
    exit(1); \
  } \
} while (0)

static VkDevice dev;
static VkPhysicalDevice pd;
static VkPipelineLayout lay;
static VkDescriptorSetLayout dsl;
static VkQueue q;
static VkCommandPool pool;
static int sg16_admitted = 0;

typedef struct {
  uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size;
  uint32_t lhs_offset, rhs_offset, output_offset, aux_size, aux_offset;
  uint32_t matrix_m, matrix_n, matrix_k, flags;
  float alpha, beta;
  uint32_t dims, shape[4], in_strides[4], out_strides[4], chunk, chunks;
} Params;

static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
      return i;
  }
  fprintf(stderr, "no memtype for flags 0x%x\n", want);
  exit(2);
}

typedef struct {
  VkBuffer b;
  VkDeviceMemory m;
  void *p;
  size_t n;
} Buf;

static Buf mkbuf(size_t sz, int host) {
  if (sz < 16) sz = 16;
  Buf r = {0};
  r.n = sz;
  VkBufferCreateInfo bi = {
      VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      VK_SHARING_MODE_EXCLUSIVE};
  CK(vkCreateBuffer(dev, &bi, 0, &r.b));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, r.b, &mr);
  VkMemoryAllocateInfo ai = {
      VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size,
      memtype(mr.memoryTypeBits,
              host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                   : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
  CK(vkAllocateMemory(dev, &ai, 0, &r.m));
  CK(vkBindBufferMemory(dev, r.b, r.m, 0));
  if (host) {
    CK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.p));
    memset(r.p, 0, sz);
  }
  return r;
}

static void submit_wait(VkCommandBuffer cb) {
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence f;
  CK(vkCreateFence(dev, &fi, 0, &f));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb};
  CK(vkQueueSubmit(q, 1, &si, f));
  CK(vkWaitForFences(dev, 1, &f, VK_TRUE, ~0ull));
  vkDestroyFence(dev, f, 0);
}

static void copy_buf(VkBuffer dst, VkBuffer src, size_t n) {
  VkCommandBufferAllocateInfo ai = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool,
      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CK(vkBeginCommandBuffer(cb, &bi));
  VkBufferCopy c = {0, 0, n};
  vkCmdCopyBuffer(cb, src, dst, 1, &c);
  CK(vkEndCommandBuffer(cb));
  submit_wait(cb);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
}

static uint32_t *load_spv(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END);
  *n = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  uint32_t *b = (uint32_t *)malloc(*n);
  if (!b || fread(b, 1, *n, f) != *n) { fprintf(stderr, "read failed: %s\n", path); exit(1); }
  fclose(f);
  return b;
}

static VkPipeline mkpipe(const char *spv, uint32_t req_sg) {
  size_t n = 0;
  uint32_t *code = load_spv(spv, &n);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm;
  CK(vkCreateShaderModule(dev, &si, 0, &sm));
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sg.requiredSubgroupSize = req_sg;
  VkComputePipelineCreateInfo ci = {
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       req_sg ? &sg : 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0},
      lay, 0, 0};
  VkPipeline p;
  CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p));
  vkDestroyShaderModule(dev, sm, 0);
  free(code);
  return p;
}

static void cbarrier(VkCommandBuffer cb) {
  VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, 0, 0, 1, &mb};
  vkCmdPipelineBarrier2(cb, &di);
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
  rng_s ^= rng_s << 13;
  rng_s ^= rng_s >> 7;
  rng_s ^= rng_s << 17;
  return (uint32_t)(rng_s >> 16);
}
static float rndf(void) { return (float)(rnd() & 0xFFFFFFu) / 16777216.0f; }
static float gauss(void) {
  float s = 0.0f;
  for (int i = 0; i < 12; i++) s += rndf();
  return s - 6.0f;
}
static uint16_t f2bf(float v) {
  uint32_t b;
  memcpy(&b, &v, 4);
  if ((b & 0x7fff0000u) == 0x7f800000u) return (uint16_t)((b >> 16) | 0x40u);
  return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
static float bf2f(uint16_t h) {
  uint32_t b = ((uint32_t)h) << 16;
  float v;
  memcpy(&v, &b, 4);
  return v;
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da < db) ? -1 : (da > db ? 1 : 0);
}

// Exact FP64 host reference for Gated DeltaProduct (R = 3)
static void ref_gdp_f64(
    uint32_t T, uint32_t HV, uint32_t DK, uint32_t DV,
    const uint16_t *q_bf, const uint16_t *k_bf, const uint16_t *v_bf,
    const float *g_f32, const float *b_f32, const float *h0,
    float *y_out, float *hf_out) {
  const uint32_t R = 3u;
  double *S = (double *)malloc((size_t)DV * DK * sizeof(double));
  for (uint32_t h = 0; h < HV; h++) {
    for (uint32_t dv = 0; dv < DV; dv++) {
      for (uint32_t dk = 0; dk < DK; dk++) {
        S[(size_t)dv * DK + dk] = (double)h0[((size_t)h * DV + dv) * DK + dk];
      }
    }
    for (uint32_t t = 0; t < T; t++) {
      const double gt = (double)g_f32[(size_t)t * HV + h];
      for (size_t i = 0; i < (size_t)DV * DK; i++) S[i] *= gt;
      for (uint32_t r = 0; r < R; r++) {
        const size_t step = (size_t)t * R + r;
        const double bt = (double)b_f32[step * HV + h];
        const uint16_t *kp = k_bf + (step * HV + h) * DK;
        const uint16_t *vp = v_bf + (step * HV + h) * DV;
        for (uint32_t dv = 0; dv < DV; dv++) {
          double dot = 0.0;
          double *sr = S + (size_t)dv * DK;
          for (uint32_t dk = 0; dk < DK; dk++) dot += sr[dk] * (double)bf2f(kp[dk]);
          const double delta = bt * ((double)bf2f(vp[dv]) - dot);
          for (uint32_t dk = 0; dk < DK; dk++) sr[dk] += delta * (double)bf2f(kp[dk]);
        }
      }
      const uint16_t *qp = q_bf + ((size_t)t * HV + h) * DK;
      for (uint32_t dv = 0; dv < DV; dv++) {
        double dot = 0.0;
        const double *sr = S + (size_t)dv * DK;
        for (uint32_t dk = 0; dk < DK; dk++) dot += sr[dk] * (double)bf2f(qp[dk]);
        y_out[((size_t)t * HV + h) * DV + dv] = bf2f(f2bf((float)dot));
      }
    }
    for (uint32_t dv = 0; dv < DV; dv++) {
      for (uint32_t dk = 0; dk < DK; dk++) {
        hf_out[((size_t)h * DV + dv) * DK + dk] = (float)S[(size_t)dv * DK + dk];
      }
    }
  }
  free(S);
}

static double time_base(VkPipeline p_base, VkDescriptorSet set, const Params *pp,
                        uint32_t gx, int reps) {
  VkCommandBufferAllocateInfo ai = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool,
      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_base);
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  for (int r = 0; r < reps; r++) {
    vkCmdDispatch(cb, gx, 1u, 1u);
    cbarrier(cb);
  }
  CK(vkEndCommandBuffer(cb));
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  submit_wait(cb);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
  return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e6 / reps;
}

static double time_wy(VkPipeline p_prep, VkPipeline p_scan, VkPipeline p_out,
                      VkDescriptorSet set, const Params *pp,
                      uint32_t HV, uint32_t DV, uint32_t nChunks, int reps,
                      int stage_mask) {
  VkCommandBufferAllocateInfo ai = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool,
      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set, 0, 0);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), pp);
  for (int r = 0; r < reps; r++) {
    if (stage_mask & 1) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_prep);
      vkCmdDispatch(cb, HV, nChunks, 1u);
      cbarrier(cb);
    }
    if (stage_mask & 2) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan);
      vkCmdDispatch(cb, HV, DV / 8u, 1u);
      cbarrier(cb);
    }
    if (stage_mask & 4) {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_out);
      vkCmdDispatch(cb, HV, nChunks, DV / 8u);
      cbarrier(cb);
    }
  }
  CK(vkEndCommandBuffer(cb));
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  submit_wait(cb);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  vkFreeCommandBuffers(dev, pool, 1, &cb);
  return ((t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec)) / 1e6 / reps;
}

static uint64_t fnv1a_bytes(const void *p, size_t n) {
  const uint8_t *b = (const uint8_t *)p;
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ull;
  }
  return h;
}

int main(int argc, char **argv) {
  if (argc < 12) {
    fprintf(stderr, "usage: %s <parity|abba> T Hv Dk Dv flags pattern base.spv prep.spv scan.spv out.spv [pairs] [reps]\n", argv[0]);
    return 2;
  }
  const int is_abba = (strcmp(argv[1], "abba") == 0);
  const uint32_t T = (uint32_t)atoi(argv[2]);
  const uint32_t HV = (uint32_t)atoi(argv[3]);
  const uint32_t DK = (uint32_t)atoi(argv[4]);
  const uint32_t DV = (uint32_t)atoi(argv[5]);
  const uint32_t FL = (uint32_t)atoi(argv[6]);
  const int pattern = atoi(argv[7]);
  const char *spv_base = argv[8];
  const char *spv_prep = argv[9];
  const char *spv_scan = argv[10];
  const char *spv_out  = argv[11];
  const int pairs = (argc >= 13) ? atoi(argv[12]) : 8;
  const int reps  = (argc >= 14) ? atoi(argv[13]) : 3;
  const uint32_t R = 3u;
  const uint32_t C = 8u;
  const uint32_t nChunks = (T + C - 1u) / C;

  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "gdpwy", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst;
  CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 0;
  vkEnumeratePhysicalDevices(inst, &np, 0);
  VkPhysicalDevice pds[8];
  vkEnumeratePhysicalDevices(inst, &np, pds);
  char dev_name[256] = {0};
  for (uint32_t i = 0; i < np; i++) {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(pds[i], &pr);
    if (strstr(pr.deviceName, "Apple M")) {
      pd = pds[i];
      snprintf(dev_name, sizeof(dev_name), "%s", pr.deviceName);
      break;
    }
  }
  if (!pd) { fprintf(stderr, "No Apple M Vulkan device found\n"); return 1; }

  VkPhysicalDeviceSubgroupSizeControlProperties sg_props = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg_props};
  vkGetPhysicalDeviceProperties2(pd, &p2);
  if (sg_props.minSubgroupSize <= 16u && sg_props.maxSubgroupSize >= 16u) {
    sg16_admitted = 1;
  }

  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0);
  VkQueueFamilyProperties qp[8];
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 99;
  for (uint32_t i = 0; i < nq; i++) {
    if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
  }
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};

  const char *exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  fcm.cooperativeMatrix = VK_TRUE;
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &fcm};
  f13.synchronization2 = VK_TRUE;
  f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  f12.vulkanMemoryModel = VK_TRUE;
  f12.vulkanMemoryModelDeviceScope = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  f2.features.shaderInt16 = VK_TRUE;

  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi, 0, 0, 1, exts, 0};
  CK(vkCreateDevice(pd, &di, 0, &dev));
  vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {
      VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0,
      VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
  CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  VkDescriptorSetLayoutBinding bs[11];
  for (uint32_t i = 0; i < 11; i++) {
    bs[i].binding = i;
    bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bs[i].descriptorCount = 1;
    bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bs[i].pImmutableSamplers = 0;
  }
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 11, bs};
  CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr};
  CK(vkCreatePipelineLayout(dev, &pli, 0, &lay));

  const size_t n_q = (size_t)T * HV * DK;
  const size_t n_k = (size_t)T * R * HV * DK;
  const size_t n_v = (size_t)T * R * HV * DV;
  const size_t n_g = (size_t)T * HV;
  const size_t n_b = (size_t)T * R * HV;
  const size_t n_h = (size_t)HV * DV * DK;
  const size_t n_y = (size_t)T * HV * DV;
  const size_t n_dv8 = DV / 8u;
  const size_t ws_floats = (size_t)HV * nChunks * (56u * DK + 208u + 256u * n_dv8);

  Buf s_q = mkbuf(n_q * 2, 1), s_k = mkbuf(n_k * 2, 1), s_v = mkbuf(n_v * 2, 1);
  Buf s_g = mkbuf(n_g * 4, 1), s_b = mkbuf(n_b * 4, 1), s_h0 = mkbuf(n_h * 4, 1);
  Buf s_m = mkbuf(((size_t)T + 3) & ~3ull, 1);
  Buf s_y_base = mkbuf(n_y * 2, 1), s_hf_base = mkbuf(n_h * 4, 1);
  Buf s_y_wy   = mkbuf(n_y * 2, 1), s_hf_wy   = mkbuf(n_h * 4, 1);

  float *g_ref = (float *)malloc(n_g * sizeof(float));
  float *b_ref = (float *)malloc(n_b * sizeof(float));

  uint16_t *pq = (uint16_t *)s_q.p;
  uint16_t *pk = (uint16_t *)s_k.p;
  uint16_t *pv = (uint16_t *)s_v.p;
  float *ph0 = (float *)s_h0.p;

  rng_s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)T << 32) ^ ((uint64_t)DK << 8) ^ (uint64_t)pattern;

  if (pattern == 1) {
    // Adversarial unit-correlated keys: all keys identical unit vector, beta = 1.0, g = 0.999
    // Flat Euler-Neumann L^2..L^16 explodes catastrophically here; hierarchical Schur-Euler stays bounded.
    const float inv_sqrt_dk = 1.0f / sqrtf((float)DK);
    for (size_t i = 0; i < n_q; i++) pq[i] = f2bf(inv_sqrt_dk * (1.0f + 0.05f * gauss()));
    for (size_t i = 0; i < n_k; i++) pk[i] = f2bf(inv_sqrt_dk);
    for (size_t i = 0; i < n_v; i++) pv[i] = f2bf(gauss() * 0.5f);
    for (size_t i = 0; i < n_g; i++) {
      float gv = 0.999f;
      if (FL & 4u) { ((float *)s_g.p)[i] = gv; g_ref[i] = gv; }
      else { uint16_t h = f2bf(gv); ((uint16_t *)s_g.p)[i] = h; g_ref[i] = bf2f(h); }
    }
    for (size_t i = 0; i < n_b; i++) {
      float bv = 1.0f;
      if (FL & 16u) { ((float *)s_b.p)[i] = bv; b_ref[i] = bv; }
      else { uint16_t h = f2bf(bv); ((uint16_t *)s_b.p)[i] = h; b_ref[i] = bf2f(h); }
    }
  } else {
    // Model-like normalized Q/K (pattern 0) or extreme decay (pattern 2)
    for (size_t row = 0; row < (size_t)T * HV; row++) {
      float tmp[128], nrm = 0.0f;
      for (uint32_t d = 0; d < DK; d++) { tmp[d] = gauss(); nrm += tmp[d] * tmp[d]; }
      float sc = 1.0f / (sqrtf(nrm + 1e-12f) * sqrtf((float)DK));
      for (uint32_t d = 0; d < DK; d++) pq[row * DK + d] = f2bf(tmp[d] * sc);
    }
    for (size_t row = 0; row < (size_t)T * R * HV; row++) {
      float tmp[128], nrm = 0.0f;
      for (uint32_t d = 0; d < DK; d++) { tmp[d] = gauss(); nrm += tmp[d] * tmp[d]; }
      float sc = 1.0f / sqrtf(nrm + 1e-12f);
      for (uint32_t d = 0; d < DK; d++) pk[row * DK + d] = f2bf(tmp[d] * sc);
    }
    for (size_t i = 0; i < n_v; i++) pv[i] = f2bf(gauss() * 0.5f);
    for (size_t i = 0; i < n_g; i++) {
      float gv = (pattern == 2) ? (0.05f + 0.1f * rndf()) : (0.90f + 0.099f * rndf());
      if (FL & 4u) { ((float *)s_g.p)[i] = gv; g_ref[i] = gv; }
      else { uint16_t h = f2bf(gv); ((uint16_t *)s_g.p)[i] = h; g_ref[i] = bf2f(h); }
    }
    for (size_t i = 0; i < n_b; i++) {
      float bv = 0.1f + 0.85f * rndf();
      if (FL & 16u) { ((float *)s_b.p)[i] = bv; b_ref[i] = bv; }
      else { uint16_t h = f2bf(bv); ((uint16_t *)s_b.p)[i] = h; b_ref[i] = bf2f(h); }
    }
  }
  for (size_t i = 0; i < n_h; i++) ph0[i] = gauss() * 0.1f;

  // Device-local buffers
  Buf dq = mkbuf(s_q.n, 0), dk = mkbuf(s_k.n, 0), dv = mkbuf(s_v.n, 0);
  Buf dg = mkbuf(s_g.n, 0), db = mkbuf(s_b.n, 0), dh0 = mkbuf(s_h0.n, 0), dm = mkbuf(s_m.n, 0);
  Buf dy_base = mkbuf(n_y * 2, 0), dhf_base = mkbuf(n_h * 4, 0);
  Buf dy_wy   = mkbuf(n_y * 2, 0), dhf_wy   = mkbuf(n_h * 4, 0);
  Buf dws     = mkbuf(ws_floats * sizeof(float), 0);

  copy_buf(dq.b, s_q.b, s_q.n); copy_buf(dk.b, s_k.b, s_k.n); copy_buf(dv.b, s_v.b, s_v.n);
  copy_buf(dg.b, s_g.b, s_g.n); copy_buf(db.b, s_b.b, s_b.n); copy_buf(dh0.b, s_h0.b, s_h0.n);
  copy_buf(dm.b, s_m.b, s_m.n);

  VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 22};
  VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 2, 1, &psz};
  VkDescriptorPool dp;
  CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSetLayout dsls[2] = {dsl, dsl};
  VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 2, dsls};
  VkDescriptorSet sets[2];
  CK(vkAllocateDescriptorSets(dev, &dsai, sets));

  VkBuffer b_base[11] = {dq.b, dk.b, dv.b, dg.b, db.b, dh0.b, dy_base.b, dhf_base.b, dm.b, dg.b, dy_base.b};
  VkBuffer b_wy[11]   = {dq.b, dk.b, dv.b, dg.b, db.b, dh0.b, dy_wy.b,   dhf_wy.b,   dm.b, dg.b, dws.b};
  VkDescriptorBufferInfo bi_arr[22];
  VkWriteDescriptorSet ws_arr[22];
  for (int s = 0; s < 2; s++) {
    VkBuffer *arr = (s == 0) ? b_base : b_wy;
    for (int i = 0; i < 11; i++) {
      int k = s * 11 + i;
      bi_arr[k].buffer = arr[i];
      bi_arr[k].offset = 0;
      bi_arr[k].range = VK_WHOLE_SIZE;
      memset(&ws_arr[k], 0, sizeof(VkWriteDescriptorSet));
      ws_arr[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      ws_arr[k].dstSet = sets[s];
      ws_arr[k].dstBinding = (uint32_t)i;
      ws_arr[k].descriptorCount = 1;
      ws_arr[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      ws_arr[k].pBufferInfo = &bi_arr[k];
    }
  }
  vkUpdateDescriptorSets(dev, 22, ws_arr, 0, 0);

  // Baseline pipeline uses SG=16 when admitted (matching omarchy-mlx compute.cpp:7247!)
  VkPipeline p_base = mkpipe(spv_base, sg16_admitted ? 16u : 0u);
  VkPipeline p_prep = mkpipe(spv_prep, 32u);
  VkPipeline p_scan = mkpipe(spv_scan, 32u);
  VkPipeline p_out  = mkpipe(spv_out,  32u);

  Params pp_base = {0};
  pp_base.count = DV;
  pp_base.reduce_size = R;
  pp_base.matrix_m = DK;
  pp_base.matrix_n = DV;
  pp_base.matrix_k = HV;
  pp_base.dims = T * R;          // baseline PRODUCT scan counts micro-steps
  pp_base.chunk = T * R;         // single-pass full sequence (default in primitives.cpp)
  pp_base.chunks = 1u;
  pp_base.flags = FL | 8u;       // bit3 = output pass

  Params pp_wy = {0};
  pp_wy.count = DV;
  pp_wy.reduce_size = R;
  pp_wy.matrix_m = DK;
  pp_wy.matrix_n = DV;
  pp_wy.matrix_k = HV;
  pp_wy.dims = T;                // WY kernel counts query tokens
  pp_wy.chunk = C;
  pp_wy.chunks = nChunks;
  pp_wy.flags = FL;

  const uint32_t base_gx = HV * (DV / 32u);

  // Always run both once for verification (and pipeline warm-up)
  (void)time_base(p_base, sets[0], &pp_base, base_gx, 1);
  (void)time_wy(p_prep, p_scan, p_out, sets[1], &pp_wy, HV, DV, nChunks, 1, 7);

  copy_buf(s_y_base.b, dy_base.b, n_y * 2);
  copy_buf(s_hf_base.b, dhf_base.b, n_h * 4);
  copy_buf(s_y_wy.b, dy_wy.b, n_y * 2);
  copy_buf(s_hf_wy.b, dhf_wy.b, n_h * 4);

  const uint16_t *yb = (const uint16_t *)s_y_base.p;
  const uint16_t *yw = (const uint16_t *)s_y_wy.p;
  const float *hb = (const float *)s_hf_base.p;
  const float *hw = (const float *)s_hf_wy.p;

  double max_y_vs_base = 0.0, max_h_vs_base = 0.0;
  double max_y_vs_f64 = 0.0, max_h_vs_f64 = 0.0;
  double max_base_vs_f64_y = 0.0, max_base_vs_f64_h = 0.0;
  int nan_wy = 0;

  for (size_t i = 0; i < n_y; i++) {
    float fb = bf2f(yb[i]), fw = bf2f(yw[i]);
    if (!isfinite(fw)) nan_wy++;
    double d = fabs((double)fw - (double)fb);
    if (d > max_y_vs_base) max_y_vs_base = d;
  }
  for (size_t i = 0; i < n_h; i++) {
    if (!isfinite(hw[i])) nan_wy++;
    double d = fabs((double)hw[i] - (double)hb[i]);
    if (d > max_h_vs_base) max_h_vs_base = d;
  }

  if (!is_abba) {
    float *y_f64 = (float *)malloc(n_y * sizeof(float));
    float *h_f64 = (float *)malloc(n_h * sizeof(float));
    ref_gdp_f64(T, HV, DK, DV, pq, pk, pv, g_ref, b_ref, ph0, y_f64, h_f64);
    for (size_t i = 0; i < n_y; i++) {
      double dw = fabs((double)bf2f(yw[i]) - (double)y_f64[i]);
      double db2 = fabs((double)bf2f(yb[i]) - (double)y_f64[i]);
      if (dw > max_y_vs_f64) max_y_vs_f64 = dw;
      if (db2 > max_base_vs_f64_y) max_base_vs_f64_y = db2;
    }
    for (size_t i = 0; i < n_h; i++) {
      double dw = fabs((double)hw[i] - (double)h_f64[i]);
      double db2 = fabs((double)hb[i] - (double)h_f64[i]);
      if (dw > max_h_vs_f64) max_h_vs_f64 = dw;
      if (db2 > max_base_vs_f64_h) max_base_vs_f64_h = db2;
    }
    free(y_f64);
    free(h_f64);
    printf("PARITY device=\"%s\" T=%u Hv=%u Dk=%u Dv=%u fl=%u pat=%d "
           "wy_vs_f64(y=%.3e,h=%.3e) base_vs_f64(y=%.3e,h=%.3e) "
           "wy_vs_base(y=%.3e,h=%.3e) nan=%d\n",
           dev_name, T, HV, DK, DV, FL, pattern,
           max_y_vs_f64, max_h_vs_f64, max_base_vs_f64_y, max_base_vs_f64_h,
           max_y_vs_base, max_h_vs_base, nan_wy);
    if (nan_wy > 0 || max_y_vs_f64 > 5e-2 || max_h_vs_f64 > 5e-4) {
      fprintf(stderr, "PARITY FAIL!\n");
      return 3;
    }
  } else {
    // True ABBA matched timing pairs: each pair runs (A, B, B, A)
    double *a_ms = (double *)malloc((size_t)pairs * sizeof(double));
    double *b_ms = (double *)malloc((size_t)pairs * sizeof(double));
    double *ratios = (double *)malloc((size_t)pairs * sizeof(double));
    int wins = 0;
    for (int p = 0; p < pairs; p++) {
      double a1 = time_base(p_base, sets[0], &pp_base, base_gx, reps);
      double b1 = time_wy(p_prep, p_scan, p_out, sets[1], &pp_wy, HV, DV, nChunks, reps, 7);
      double b2 = time_wy(p_prep, p_scan, p_out, sets[1], &pp_wy, HV, DV, nChunks, reps, 7);
      double a2 = time_base(p_base, sets[0], &pp_base, base_gx, reps);
      a_ms[p] = 0.5 * (a1 + a2);
      b_ms[p] = 0.5 * (b1 + b2);
      ratios[p] = a_ms[p] / b_ms[p];
      if (b_ms[p] < a_ms[p]) wins++;
    }
    // Stage breakdown (3 reps median)
    double s1_ms = time_wy(p_prep, p_scan, p_out, sets[1], &pp_wy, HV, DV, nChunks, reps, 1);
    double s2_ms = time_wy(p_prep, p_scan, p_out, sets[1], &pp_wy, HV, DV, nChunks, reps, 2);
    double s3_ms = time_wy(p_prep, p_scan, p_out, sets[1], &pp_wy, HV, DV, nChunks, reps, 4);

    qsort(a_ms, (size_t)pairs, sizeof(double), cmp_double);
    qsort(b_ms, (size_t)pairs, sizeof(double), cmp_double);
    qsort(ratios, (size_t)pairs, sizeof(double), cmp_double);
    double med_a = a_ms[pairs / 2];
    double med_b = b_ms[pairs / 2];
    double med_r = ratios[pairs / 2];
    uint64_t dig_b = fnv1a_bytes(yb, n_y * 2) ^ fnv1a_bytes(hb, n_h * 4);
    uint64_t dig_w = fnv1a_bytes(yw, n_y * 2) ^ fnv1a_bytes(hw, n_h * 4);
    printf("ABBA device=\"%s\" sg16_base=%d T=%u Hv=%u Dk=%u Dv=%u "
           "base_med=%.3fms wy_med=%.3fms speedup=%.2fx (min=%.2fx,max=%.2fx,wins=%d/%d) "
           "stages=(prep=%.3f,scan=%.3f,out=%.3f) ws=%.1fMB "
           "diff_vs_base(y=%.3e,h=%.3e) nan=%d dig=(%016llx,%016llx)\n",
           dev_name, sg16_admitted, T, HV, DK, DV,
           med_a, med_b, med_r, ratios[0], ratios[pairs - 1], wins, pairs,
           s1_ms, s2_ms, s3_ms, (double)(ws_floats * 4) / (1024.0 * 1024.0),
           max_y_vs_base, max_h_vs_base, nan_wy,
           (unsigned long long)dig_b, (unsigned long long)dig_w);
    free(a_ms); free(b_ms); free(ratios);
    if (nan_wy > 0 || max_y_vs_base > 5e-2 || max_h_vs_base > 5e-4) {
      fprintf(stderr, "ABBA PARITY FAIL!\n");
      return 3;
    }
  }

  free(g_ref);
  free(b_ref);
  return 0;
}
