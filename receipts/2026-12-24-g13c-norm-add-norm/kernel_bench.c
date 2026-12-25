// Bit parity and GPU time: norm, add, norm as three dispatches against the fused kernel, bf16, one row.
// usage: sandwich_bench WIDTH SEEDS ROUNDS norm.spv add.spv fused.spv      env: SB_DEV device name part, SB_MODE nan|na|an
//   nan: norm, add, norm (default)   na: norm, add   an: add, norm
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s: %d line %d\n", #x, r_, __LINE__); exit(1); } } while (0)
typedef struct { uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size, lhs_offset, rhs_offset, output_offset, aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags; float alpha, beta; uint32_t pad[15]; } P;
typedef struct { VkBuffer b; VkDeviceMemory m; uint16_t *p; } B;
typedef struct { VkPipeline p; VkPipelineLayout l; VkDescriptorSetLayout d; } K;
static VkDevice dev; static VkPhysicalDevice pd; static VkQueue q; static VkCommandPool pool; static VkDescriptorPool dp; static VkQueryPool qp; static double tick;
enum { L = 24, NB = 6 };
static B buf(size_t n) {
  B r; VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, n * 2 + 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}; CK(vkCreateBuffer(dev, &bi, 0, &r.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr); VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  uint32_t t = 0, want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  while (t < mp.memoryTypeCount && !((mr.memoryTypeBits >> t & 1) && (mp.memoryTypes[t].propertyFlags & want) == want)) t++;
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, t}; CK(vkAllocateMemory(dev, &ai, 0, &r.m)); CK(vkBindBufferMemory(dev, r.b, r.m, 0));
  void *p; CK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &p)); r.p = p; memset(p, 0xAB, n * 2 + 64); return r;
}
static K pipe_(const char *f, int nb) {
  FILE *h = fopen(f, "rb"); if (!h) { perror(f); exit(1); } fseek(h, 0, SEEK_END); long n = ftell(h); rewind(h); uint32_t *c = malloc(n); if (fread(c, 1, n, h) != (size_t)n) exit(1); fclose(h);
  K k; VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, c}; VkShaderModule m; CK(vkCreateShaderModule(dev, &si, 0, &m));
  VkDescriptorSetLayoutBinding lb[NB]; for (int i = 0; i < nb; i++) lb[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo di = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, nb, lb}; CK(vkCreateDescriptorSetLayout(dev, &di, 0, &k.d));
  VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P)}; VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &k.d, 1, &pr}; CK(vkCreatePipelineLayout(dev, &li, 0, &k.l));
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, 0, 32};
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, getenv("SB_PIN32") ? &sg : 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main"}, k.l};
  CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &k.p)); return k;
}
static VkDescriptorSet set_(K *k, const B **b, int nb) {
  VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &k->d}; VkDescriptorSet s; CK(vkAllocateDescriptorSets(dev, &ai, &s));
  for (int i = 0; i < nb; i++) { VkDescriptorBufferInfo bi = {b[i]->b, 0, VK_WHOLE_SIZE}; VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, s, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bi}; vkUpdateDescriptorSets(dev, 1, &w, 0, 0); }
  return s;
}
static void go(VkCommandBuffer cb, K *k, VkDescriptorSet s, const P *p, uint32_t groups) {
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->l, 0, 1, &s, 0, 0);
  vkCmdPushConstants(cb, k->l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P), p); vkCmdDispatch(cb, groups, 1, 1);
  VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
}
static uint64_t rs; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static uint16_t bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float gauss(void) { double u = (rnd() + 1.0) / 4294967297.0, v = rnd() / 4294967296.0; return (float)(sqrt(-2 * log(u)) * cos(6.283185307 * v)); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
int main(int c, char **v) {
  if (c < 7) { fprintf(stderr, "usage\n"); return 2; }
  const uint32_t W = atoi(v[1]); const int seeds = atoi(v[2]), rounds = atoi(v[3]); const char *mode = getenv("SB_MODE") ? getenv("SB_MODE") : "nan";
  const int pre = mode[0] == 'n', next = strcmp(mode, "na") != 0;
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, 0, 0, 0, 0, VK_API_VERSION_1_3}; VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app}; VkInstance in; CK(vkCreateInstance(&ii, 0, &in));
  uint32_t np = 8; VkPhysicalDevice ps[8]; vkEnumeratePhysicalDevices(in, &np, ps); VkPhysicalDeviceProperties pr; int ok = 0;
  for (uint32_t i = 0; i < np && !ok; i++) { vkGetPhysicalDeviceProperties(ps[i], &pr); if (strstr(pr.deviceName, getenv("SB_DEV") ? getenv("SB_DEV") : "Apple")) { pd = ps[i]; ok = 1; } }
  if (!ok) { fprintf(stderr, "no device\n"); return 2; }
  float one = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &one};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f13}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo dc = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi}; CK(vkCreateDevice(pd, &dc, 0, &dev)); vkGetDeviceQueue(dev, 0, 0, &q); tick = pr.limits.timestampPeriod;
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkDescriptorPoolSize sz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 512, 1, &sz}; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkQueryPoolCreateInfo qc = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, 2}; CK(vkCreateQueryPool(dev, &qc, 0, &qp));
  K kn = pipe_(v[4], 4), ka = pipe_(v[5], 3), kf = pipe_(v[6], 6);
  // Offsets differ per operand, so a swapped offset shows. The add kernel wants multiples of four.
  enum { OX = 8, OW1 = 16, OR_ = 24, OW2 = 32, OS = 40, ON = 48 };
  B x[L + 1][2], w1[L], w2[L], res[L], t[L], sum[L][2]; const size_t n = W + 64;
  for (int l = 0; l <= L; l++) for (int k = 0; k < 2; k++) x[l][k] = buf(n);
  for (int l = 0; l < L; l++) { w1[l] = buf(n); w2[l] = buf(n); res[l] = buf(n); t[l] = buf(n); sum[l][0] = buf(n); sum[l][1] = buf(n); }
  VkDescriptorSet s1[L], s2[L], s3[L], sf[L]; P p1 = {0}, p2 = {0}, p3 = {0}, pf = {0};
  p1.count = W; p1.lhs_size = W; p1.reduce_size = W; p1.output_size = 1; p1.lhs_offset = OX; p1.rhs_offset = OW1; p1.output_offset = 0; p1.alpha = 1e-6f;
  p2.count = W; p2.lhs_size = p2.rhs_size = W; p2.lhs_offset = pre ? 0 : OX; p2.rhs_offset = OR_; p2.output_offset = OS;
  p3 = p1; p3.lhs_offset = OS; p3.rhs_offset = OW2; p3.output_offset = ON; p3.alpha = 1e-5f;
  pf.count = W; pf.reduce_size = W; pf.output_size = 1; pf.lhs_offset = OX; pf.rhs_offset = OW1; pf.aux_offset = OR_; pf.matrix_m = OS; pf.matrix_n = OW2; pf.output_offset = ON; pf.alpha = 1e-6f; pf.beta = 1e-5f;
  for (int l = 0; l < L; l++) {
    s1[l] = set_(&kn, (const B *[]){&x[l][0], &w1[l], &w1[l], &t[l]}, 4); s2[l] = set_(&ka, (const B *[]){pre ? &t[l] : &x[l][0], &res[l], &sum[l][0]}, 3);
    s3[l] = set_(&kn, (const B *[]){&sum[l][0], &w2[l], &w2[l], &x[l + 1][0]}, 4); sf[l] = set_(&kf, (const B *[]){&x[l][1], &res[l], &sum[l][1], &w1[l], &w2[l], &x[l + 1][1]}, 6);
  }
  VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1}; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ca, &cb));
  double *tm[2] = {malloc(8 * (rounds * 2 + 1)), malloc(8 * (rounds * 2 + 1))}, *tw[2] = {malloc(8 * (rounds * 2 + 1)), malloc(8 * (rounds * 2 + 1))}; uint64_t raw[2] = {0, 0}; long bad = 0, words = 0;
  for (int seed = 0, it = 0; seed < seeds; seed++) {
    rs = 0x9E3779B97F4A7C15ull * (seed + 1);
    const float scale = (float[]){1.f, 40.f, 1e-3f, 3e4f}[seed & 3];
    for (int l = 0; l < L; l++) for (uint32_t i = 0; i < W; i++) {
      w1[l].p[OW1 + i] = bf(1.f + .3f * gauss()); w2[l].p[OW2 + i] = bf(1.f + .3f * gauss()); res[l].p[OR_ + i] = bf(scale * 4.f * gauss());
      if (seed % 5 == 4) { uint32_t r = rnd() % 97; if (r == 0) res[l].p[OR_ + i] = 0x8000; else if (r == 1) res[l].p[OR_ + i] = 0; else if (r == 2) w1[l].p[OW1 + i] = 0x8000; }
    }
    if (seed % 7 == 6) { res[L / 2].p[OR_ + 3] = 0x7fc1; res[L - 1].p[OR_ + 5] = 0x7f80; }
    for (int l = 0; l <= L; l++) for (uint32_t i = 0; i < W; i++) { uint16_t a = seed % 9 == 8 && l == 0 ? 0 : bf(scale * gauss()); for (int k = 0; k < 2; k++) { x[l][k].p[OX + i] = a; if (l) x[l][k].p[ON + i] = 0x5555; } }
    for (int l = 1; l <= L; l++) for (int k = 0; k < 2; k++) x[l][k].p[0] = 0;
    for (int r = 0; r < (seed ? 1 : rounds + 1); r++) for (int leg = 0; leg < 2; leg++) {
      const int k = leg ^ (r & 1);
      VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi)); vkCmdResetQueryPool(cb, qp, 0, 2); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 0);
      for (int rep = 0; rep < (seed || !r ? 1 : 16); rep++) for (int l = 0; l < L; l++) {
        if (k) go(cb, &kf, sf[l], &pf, 1);
        else { if (pre) go(cb, &kn, s1[l], &p1, 1); go(cb, &ka, s2[l], &p2, (W / 4 + 255) / 256); if (next) go(cb, &kn, s3[l], &p3, 1); }
      }
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1); CK(vkEndCommandBuffer(cb));
      VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f; CK(vkCreateFence(dev, &fi, 0, &f)); VkSubmitInfo su = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb}; const double w0 = now(); CK(vkQueueSubmit(q, 1, &su, f)); CK(vkWaitForFences(dev, 1, &f, 1, 20000000000ull)); const double w1_ = now() - w0; vkDestroyFence(dev, f, 0);
      uint64_t ts[2]; CK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)); if (!seed && r) { tm[k][r - 1] = (ts[1] - ts[0]) * tick / 1e3 / (16 * L); tw[k][r - 1] = w1_ / (16 * L); raw[0] = ts[0]; raw[1] = ts[1]; }
    }
    for (int l = 0; l < L; l++) for (uint32_t i = 0; i < W; i++) {
      words += 1 + next; const int bs = sum[l][0].p[OS + i] != sum[l][1].p[OS + i], bn = next && x[l + 1][0].p[ON + i] != x[l + 1][1].p[ON + i];
      if ((bs || bn) && bad++ < 4) printf("  seed %d layer %d i %u sum %04x %04x norm %04x %04x\n", seed, l, i, sum[l][0].p[OS + i], sum[l][1].p[OS + i], x[l + 1][0].p[ON + i], x[l + 1][1].p[ON + i]);
    }
    // Words outside the row must stay untouched.
    for (int l = 0; l < L; l++) if (sum[l][1].p[OS - 1] != 0xABAB || sum[l][1].p[OS + W] != 0xABAB || (next && x[l + 1][1].p[ON + W] != 0xABAB)) { bad++; printf("  seed %d layer %d wrote outside the row\n", seed, l); }
    (void)it;
  }
  printf("%s width %u mode %s: %ld of %ld words differ", pr.deviceName, W, mode, bad, words);
  if (rounds) { double m[2]; for (int k = 0; k < 2; k++) { qsort(tm[k], rounds, 8, cmp); m[k] = tm[k][rounds / 2]; } printf(" | GPU ticks: separate %.2f us, fused %.2f us, %+.1f%%", m[0], m[1], 100 * (m[1] / m[0] - 1)); double q1[2], q3[2]; for (int k = 0; k < 2; k++) { qsort(tw[k], rounds, 8, cmp); m[k] = tw[k][rounds / 2]; q1[k] = tw[k][rounds / 4]; q3[k] = tw[k][rounds * 3 / 4]; } printf(" | wall: separate %.2f (%.2f to %.2f), fused %.2f (%.2f to %.2f), %+.1f%% | last ticks %llu %llu", m[0], q1[0], q3[0], m[1], q1[1], q3[1], 100 * (m[1] / m[0] - 1), (unsigned long long)raw[0], (unsigned long long)raw[1]); }
  printf("\n"); return bad != 0;
}
