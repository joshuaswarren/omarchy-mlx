// Raw-Vulkan bit-exactness check and timing of the per-row fused GDN decode kernel
// (gated_delta_decode_perrow_pf.comp built with GDN_CONV_FUSED, GDN_NORM_FUSED and
// GDN_NATIVE_GQA_INDEX: conv, Q/K norm, gated-delta step and gated norm for one
// token, one 128-thread workgroup per value head).
//
// Every shader runs on the same random inputs. Outputs, recurrent state and conv
// state are compared bit for bit with the first shader. Output buffers are filled
// with a sentinel first, so a skipped or stray write is a mismatch too.
//
// Timing walks LAYERS separate layer buffers, as a decode step does. Reusing one
// layer would leave its state in cache and hide the load latency under test.
//
// usage: gdn_perrow_decode_bench hv hk flags rounds base.spv cand.spv [...]
//   flags  = 8 (raw gates, bf16 A_log) or 520 (raw gates, f32 A_log)
//   rounds = timing rounds, each one palindromic (A B C C B A); 0 = parity only
// env: GDN_LAYERS (default 24), GDN_SEEDS (default 4; the last one has edge
//      values), GDN_JSON=path, GDN_REPS = passes over all layers per timing
//      sample (default 20), GDN_DEV = device name to look for (default "Apple M")
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
#define NB 13
#define MAXS 8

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
static VkCommandBuffer cb_begin(void) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi)); return cb;
}
static double cb_run(VkCommandBuffer cb) {
  CK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f; CK(vkCreateFence(dev, &fi, 0, &f));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb};
  struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
  CK(vkQueueSubmit(q, 1, &si, f));
  CK(vkWaitForFences(dev, 1, &f, VK_TRUE, 20000000000ull));  // 20 s bound
  clock_gettime(CLOCK_MONOTONIC, &b);
  vkDestroyFence(dev, f, 0); vkFreeCommandBuffers(dev, pool, 1, &cb);
  return (b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) / 1e3;
}
static void copy_buf(VkBuffer dst, VkBuffer src, size_t n) {
  VkCommandBuffer cb = cb_begin(); VkBufferCopy c = {0, 0, n}; vkCmdCopyBuffer(cb, src, dst, 1, &c); cb_run(cb);
}
static void fill_buf(VkBuffer b) { VkCommandBuffer cb = cb_begin(); vkCmdFillBuffer(cb, b, 0, VK_WHOLE_SIZE, 0xA5C3A5C3u); cb_run(cb); }
static VkPipeline mkpipe(const char *spv) {
  FILE *f = fopen(spv, "rb"); if (!f) { perror(spv); exit(1); }
  fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
  uint32_t *code = malloc(n); if (fread(code, 1, n, f) != n) exit(1); fclose(f);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm)); free(code);
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
  VkPipeline p; CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p)); return p;
}
static void cbarrier(VkCommandBuffer cb) {
  VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
}
static uint64_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float rndf(void) { return (float)(rnd() & 0xFFFFFF) / 16777216.0f; }
static float gauss(void) { float s = 0; for (int i = 0; i < 12; i++) s += rndf(); return s - 6.0f; }
static uint16_t f2bf(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
static uint32_t fbits(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(const double *v, int n) { double *t = malloc(n * sizeof *t); memcpy(t, v, n * sizeof *t); qsort(t, n, sizeof *t, cmpd); double m = n & 1 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]); free(t); return m; }

int main(int argc, char **argv) {
  setvbuf(stdout, 0, _IOLBF, 0);
  if (argc < 7) { fprintf(stderr, "usage: hv hk flags rounds base.spv cand.spv [...]\n"); return 2; }
  const uint32_t HV = atoi(argv[1]), HK = atoi(argv[2]), FL = atoi(argv[3]); const int rounds = atoi(argv[4]);
  const int ns = argc - 5; char **spv = argv + 5;
  if (ns > MAXS) { fprintf(stderr, "at most %d shaders\n", MAXS); return 2; }
  const uint32_t L = getenv("GDN_LAYERS") ? atoi(getenv("GDN_LAYERS")) : 24;
  const int seeds = getenv("GDN_SEEDS") ? atoi(getenv("GDN_SEEDS")) : 4;
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "gdnsplit", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
  VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds);
  VkPhysicalDeviceProperties pr; int found = 0;
  for (uint32_t i = 0; i < np && !found; i++) { vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, getenv("GDN_DEV") ? getenv("GDN_DEV") : "Apple M")) { pd = pds[i]; found = 1; } }
  if (!found) { printf("NO-APPLE-GPU: the driver exposes %u devices\n", np); return 3; }
  printf("device: %s  driver: 0x%x  hv=%u hk=%u flags=%u layers=%u\n", pr.deviceName, pr.driverVersion, HV, HK, FL, L);
  uint32_t nq = 8; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  uint32_t qf = 0; while (qf < nq && !(qp[qf].queueFlags & VK_QUEUE_COMPUTE_BIT)) qf++;
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi};
  CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));

  // Element counts per layer.
  const uint32_t KD = HK * 128, C = 2 * KD + HV * 128, ND = HV * 128, NH = HV * 128 * 128;
  const size_t al = (FL & 512u) ? 4 : 2;
  const size_t sz[NB] = {3ull * C * 2, C * 2ull, 4ull * C * 2, HV * 2ull, HV * 2ull, NH * 4ull, ND * 2ull, NH * 4ull, HV * al, HV * 2ull, 3ull * C * 2, ND * 2ull, 128 * 2ull};
  static const int is_out[NB] = {0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0};
  static const char *oname[NB] = {0, 0, 0, 0, 0, 0, "y", "state", 0, 0, "conv_state", 0, 0};
  Buf h[NB], d[NB], o[MAXS][NB];
  for (int k = 0; k < NB; k++) {
    h[k] = mkbuf(sz[k] * L, 1);
    if (!is_out[k]) d[k] = mkbuf(sz[k] * L, 0);
    else for (int s = 0; s < ns; s++) o[s][k] = mkbuf(sz[k] * L, 0);
  }
  VkDescriptorSetLayoutBinding bd[NB]; for (int k = 0; k < NB; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, NB, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NB * MAXS}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, MAXS, 1, &ps};
  VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  VkDescriptorSet set[MAXS]; VkPipeline pipe[MAXS];
  for (int s = 0; s < ns; s++) {
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl}; CK(vkAllocateDescriptorSets(dev, &dai, &set[s]));
    VkDescriptorBufferInfo bi[NB]; VkWriteDescriptorSet wr[NB];
    for (int k = 0; k < NB; k++) { bi[k] = (VkDescriptorBufferInfo){is_out[k] ? o[s][k].b : d[k].b, 0, VK_WHOLE_SIZE};
      wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, set[s], k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bi[k]}; }
    vkUpdateDescriptorSets(dev, NB, wr, 0, 0);
    pipe[s] = mkpipe(spv[s]);
  }
  if (getenv("GDN_COMPILE_ONLY")) return 0;

  Params *P = calloc(L, sizeof *P);
  for (uint32_t l = 0; l < L; l++) {
    Params *p = &P[l];
    p->count = 128; p->operation = 4; p->lhs_size = 3; p->rhs_size = KD; p->reduce_size = C; p->output_size = l * 128;
    p->lhs_offset = l * 3 * C; p->rhs_offset = l * C; p->output_offset = l * ND; p->aux_size = l * 4 * C; p->aux_offset = l * HV;
    p->matrix_m = p->matrix_n = 128; p->matrix_k = HV; p->flags = FL; p->alpha = 1e-6f; p->dims = 1;
    p->shape[0] = l * HV; p->shape[1] = p->shape[2] = l * NH; p->shape[3] = l * ND;
    p->in_strides[0] = l * HV * (al / 2); p->in_strides[1] = l * HV; p->in_strides[2] = HV; p->in_strides[3] = HK == HV ? 0 : HK;
    p->out_strides[0] = l * 3 * C; p->out_strides[1] = fbits(1e-6f); p->out_strides[2] = fbits(0.0078125f); p->out_strides[3] = fbits(0.08838835f);
  }
#define REC(cb, s, l) do { vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), &P[l]); vkCmdDispatch(cb, HV, 1, 1); cbarrier(cb); } while (0)
#define BIND(cb, s) do { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe[s]); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &set[s], 0, 0); } while (0)

  long bad_total = 0; long bad_by[MAXS] = {0};
  for (int seed = 0; seed < seeds; seed++) {
    rs = 0x9E3779B97F4A7C15ull * (seed + 1);
    for (size_t i = 0; i < 3ull * C * L; i++) ((uint16_t *)h[0].p)[i] = f2bf(gauss());
    for (size_t i = 0; i < (size_t)C * L; i++) ((uint16_t *)h[1].p)[i] = f2bf(gauss());
    for (size_t i = 0; i < 4ull * C * L; i++) ((uint16_t *)h[2].p)[i] = f2bf(gauss() * 0.5f);
    // Every third channel cancels: tap 3 undoes tap 0 and the middle taps sit 2^-16 below, so the
    // residue carries the rounding order of the f32 chain up into the bf16 result.
    for (uint32_t l = 0; l < L; l++) for (uint32_t c = 0; c < C; c += 3) {
      uint16_t *cs = (uint16_t *)h[0].p + 3ull * C * l, *cx = (uint16_t *)h[1].p + (size_t)C * l, *cw = (uint16_t *)h[2].p + 4ull * C * l;
      const uint16_t v = f2bf(1.0f + rndf()), w = f2bf(1.0f + rndf());
      cs[c] = cx[c] = v; cw[4 * c] = w; cw[4 * c + 3] = w ^ 0x8000u;
      cs[C + c] = f2bf(gauss() * 0x1p-8f); cw[4 * c + 1] = f2bf(gauss() * 0x1p-8f);
      cs[2 * C + c] = f2bf(gauss() * 0x1p-8f); cw[4 * c + 2] = f2bf(gauss() * 0x1p-8f);
    }
    for (size_t i = 0; i < (size_t)HV * L; i++) {
      ((uint16_t *)h[3].p)[i] = f2bf(gauss() * 2.0f); ((uint16_t *)h[4].p)[i] = f2bf(gauss() * 0.7f);
      float a = -4.0f - 3.0f * rndf(); if (al == 4) ((float *)h[8].p)[i] = a; else ((uint16_t *)h[8].p)[i] = f2bf(a);
      ((uint16_t *)h[9].p)[i] = f2bf(0.5f + rndf());
    }
    for (size_t i = 0; i < (size_t)NH * L; i++) ((float *)h[5].p)[i] = gauss() * 0.02f;
    // Edge values: signed zeros, a subnormal, large magnitudes, infinity and NaN in one layer.
    if (seed == seeds - 1) {
      static const uint32_t e[] = {0x80000000u, 0x00000001u, 0x7f7fffffu, 0x7f800000u, 0x7fc00000u, 0x00000000u};
      uint16_t *cs = h[0].p, *cx = h[1].p, *cw = h[2].p;
      for (uint32_t c = 0; c < C; c += 97) {  // every product is -0.0: the sum must stay +0.0
        cs[c] = cs[C + c] = cs[2 * C + c] = cx[c] = 0x8000u;
        for (int t = 0; t < 4; t++) cw[4 * c + t] = 0x3f80u;
      }
      for (uint32_t c = 5; c < C; c += 101) {  // one special value in one tap or weight
        const uint16_t v = (uint16_t)(e[c % 6] >> 16);
        if (c & 1) cs[(c % 3) * C + c] = v; else cw[4 * c + c % 4] = v;
      }
      for (int i = 0; i < 6; i++) { ((uint32_t *)h[5].p)[i * 16387u % NH] = e[i]; ((uint16_t *)h[1].p)[i * 131u % C] = (uint16_t)(e[i] >> 16); }
    }
    for (size_t i = 0; i < (size_t)ND * L; i++) ((uint16_t *)h[11].p)[i] = f2bf(gauss());
    for (size_t i = 0; i < 128ull * L; i++) ((uint16_t *)h[12].p)[i] = f2bf(1.0f + 0.1f * gauss());
    for (int k = 0; k < NB; k++) if (!is_out[k]) copy_buf(d[k].b, h[k].b, h[k].n);
    void *ref[NB] = {0};
    for (int s = 0; s < ns; s++) {
      for (int k = 0; k < NB; k++) if (is_out[k]) fill_buf(o[s][k].b);
      VkCommandBuffer cb = cb_begin(); BIND(cb, s);
      for (uint32_t l = 0; l < L; l++) { REC(cb, s, l); }
      cb_run(cb);
      printf("seed %d %-28s", seed, spv[s]);
      long bad = 0, sentinel = 0;
      for (int k = 0; k < NB; k++) if (is_out[k]) {
        copy_buf(h[k].b, o[s][k].b, h[k].n); const size_t es = k == 7 ? 4 : 2, n = h[k].n / es; long m = 0;
        if (s == 0) { ref[k] = malloc(h[k].n); memcpy(ref[k], h[k].p, h[k].n);
          for (size_t i = 0; i < h[k].n / 4; i++) sentinel += ((uint32_t *)h[k].p)[i] == 0xA5C3A5C3u; }
        else for (size_t i = 0; i < n; i++) {
          if (!memcmp((char *)h[k].p + i * es, (char *)ref[k] + i * es, es)) continue;
          if (m++ < (getenv("GDN_SHOW") ? atoi(getenv("GDN_SHOW")) : 0)) {
            uint32_t a = 0, b = 0; memcpy(&a, (char *)ref[k] + i * es, es); memcpy(&b, (char *)h[k].p + i * es, es);
            printf("\n    %s[%zu] base %0*x cand %0*x", oname[k], i, (int)es * 2, a, (int)es * 2, b);
          }
        }
        if (s) printf(" %s=%ld/%zu", oname[k], m, n);
        bad += m;
      }
      if (s == 0) printf(" (baseline, %ld unwritten words)", sentinel);
      printf("%s\n", s == 0 ? "" : bad ? "  MISMATCH" : "  bit-identical");
      if (s == 0 && sentinel) bad = sentinel;
      bad_total += bad; bad_by[s] += bad;
    }
    for (int k = 0; k < NB; k++) free(ref[k]);
  }
  if (rounds > 0) {
    const int reps = getenv("GDN_REPS") ? atoi(getenv("GDN_REPS")) : 20, n = rounds * 2; double *t[MAXS];
    for (int s = 0; s < ns; s++) t[s] = malloc(n * sizeof(double));
    for (int w = 0; w < 3; w++) for (int s = 0; s < ns; s++) { VkCommandBuffer cb = cb_begin(); BIND(cb, s); for (uint32_t l = 0; l < L; l++) REC(cb, s, l); cb_run(cb); }
    for (int r = 0; r < rounds; r++) for (int leg = 0; leg < 2; leg++) for (int j = 0; j < ns; j++) {
      const int s = leg ? ns - 1 - j : j;
      VkCommandBuffer cb = cb_begin(); BIND(cb, s);
      for (int x = 0; x < reps; x++) for (uint32_t l = 0; l < L; l++) REC(cb, s, l);
      t[s][r * 2 + leg] = cb_run(cb) / (reps * L);
    }
    const double b = median(t[0], n);
    for (int s = 0; s < ns; s++) { int wins = 0; for (int i = 0; i < n; i++) wins += t[s][i] < t[0][i];
      const double m = median(t[s], n); printf("%-28s median %8.2f us/dispatch  %+6.2f%%  wins %d/%d\n", spv[s], m, (m / b - 1.0) * 100.0, s ? wins : 0, s ? n : 0); }
    if (getenv("GDN_JSON")) { FILE *f = fopen(getenv("GDN_JSON"), "w"); if (!f) { perror("json"); return 1; }
      fprintf(f, "{\"device\":\"%s\",\"hv\":%u,\"hk\":%u,\"flags\":%u,\"layers\":%u,\"rounds\":%d,\"us\":{", pr.deviceName, HV, HK, FL, L, rounds);
      for (int s = 0; s < ns; s++) { fprintf(f, "%s\"%s\":[", s ? "," : "", spv[s]); for (int i = 0; i < n; i++) fprintf(f, "%s%.3f", i ? "," : "", t[s][i]); fprintf(f, "]"); }
      fprintf(f, "}}\n"); fclose(f); }
  }
  printf("TOTAL mismatches: %ld\n", bad_total);
  return bad_total != 0;
}
