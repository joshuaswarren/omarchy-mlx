// Raw-Vulkan bit check and GPU-timestamp timing of the fused Q4 GEMV + residual
// add + RMSNorm kernels (qmm_vec.comp) at width 5120, against the separate steps.
// Adapted from receipts/2026-12-23-g13g-resnorm-2560-tail/rn_bench.c.
//
// usage: RB_NORM=norm.spv rn5120_bench N K ROUNDS NAME=COLS@file.spv ...
//   COLS    matrix rows per workgroup of that kernel (16, 32 or 64)
//   ROUNDS  timing rounds, arms forward then backward; 0 = bits only.
// Bits: GEMV and sum are compared with the first arm. The norm of every arm,
// the first included, is compared with the standalone norm (fast_norm.comp) run
// on the same sum. That is what the unfused graph computes.
// env: RB_SEEDS (default 300), RB_REPS dispatches per sample (default 40),
//      RB_JSON=path raw samples
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
#define MAXARM 8
#define NB 13
#define DEAD_OUT 0x1000000u // the GEMV output itself is not needed
#define FN 0x4000000u // the standalone norm at this width is fast_norm.comp

static VkPhysicalDevice pd; static VkDevice dev; static VkQueue q; static VkCommandPool pool;
static VkPipelineLayout lay; static VkQueryPool qp; static double period;
static PFN_vkCmdPushDescriptorSetKHR push_set;
typedef struct { VkBuffer b; void *p; size_t n; } Buf;
typedef struct { char name[48]; VkPipeline p; uint32_t groups; } Arm;
static VkPipeline norm_pipe;
static Buf B[NB];
static uint32_t W[32]; // push constants, word order of ComputeParams

static uint32_t memtype(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  fprintf(stderr, "no memtype\n"); exit(2);
}
static Buf mkbuf(size_t sz) {
  Buf r; r.n = sz;
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE};
  CK(vkCreateBuffer(dev, &bi, 0, &r.b));
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, memtype(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
  VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, 0, &m)); CK(vkBindBufferMemory(dev, r.b, m, 0));
  CK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, &r.p)); memset(r.p, 0, sz); return r;
}
static VkPipeline mkpipe(const char *spv) {
  FILE *f = fopen(spv, "rb"); if (!f) { perror(spv); exit(1); }
  fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
  uint32_t *code = malloc(n); if (fread(code, 1, n, f) != n) exit(1); fclose(f);
  VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, n, code};
  VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm)); free(code);
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, 0, 32};
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg, VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0};
  ci.layout = lay;
  VkPipeline p; CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p)); return p;
}
static double run(Arm *a, uint32_t groups, int reps) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb)); vkResetQueryPool(dev, qp, 0, 2);
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  VkDescriptorBufferInfo di[NB]; VkWriteDescriptorSet w[NB];
  for (int i = 0; i < NB; i++) {
    di[i] = (VkDescriptorBufferInfo){B[i].b, 0, VK_WHOLE_SIZE};
    w[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, 0, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &di[i], 0};
  }
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, a->p);
  push_set(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, NB, w);
  vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof W, W);
  for (int r = 0; r < reps; r++) {
    vkCmdDispatch(cb, groups, 1, 1);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
  }
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 1);
  CK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence f; CK(vkCreateFence(dev, &fi, 0, &f));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb}; CK(vkQueueSubmit(q, 1, &si, f));
  CK(vkWaitForFences(dev, 1, &f, VK_TRUE, 20000000000ull));
  uint64_t t[2]; CK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  vkDestroyFence(dev, f, 0); vkFreeCommandBuffers(dev, pool, 1, &cb);
  return (double)(t[1] - t[0]) * period / 1e3 / reps;
}
// The standalone norm over B[6] with weight B[7], written to B[4] (free by then).
static void run_norm(uint32_t N) {
  uint32_t keep[32]; memcpy(keep, W, sizeof W); Buf kb[NB]; memcpy(kb, B, sizeof B);
  W[2] = N; W[4] = N; W[5] = 1; W[6] = W[7] = W[8] = 0; W[13] = 1; W[14] = 0;
  B[0] = kb[6]; B[1] = kb[7]; B[2] = kb[7]; B[3] = kb[4];
  Arm a = {"norm", norm_pipe, 1}; run(&a, 1, 1);
  memcpy(B, kb, sizeof B); memcpy(W, keep, sizeof W);
}
static uint64_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float rndf(void) { return (float)(rnd() & 0xFFFFFF) / 16777216.0f; }
static float gauss(void) { float s = 0; for (int i = 0; i < 6; i++) s += rndf(); return (s - 3.0f) * 1.4142f; }
static uint16_t bf(float v) { uint32_t b; memcpy(&b, &v, 4); return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
static float unbf(uint16_t h) { uint32_t b = (uint32_t)h << 16; float v; memcpy(&v, &b, 4); return v; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double med(const double *v, int n) { double *t = malloc(n * sizeof *t); memcpy(t, v, n * sizeof *t); qsort(t, n, sizeof *t, cmpd); double m = n & 1 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]); free(t); return m; }

static void fill_weights(uint32_t N, uint32_t K) {
  uint32_t *w = B[1].p; uint16_t *s = B[2].p, *b = B[3].p;
  for (size_t i = 0; i < (size_t)N * K / 8; i++) w[i] = rnd();
  for (size_t i = 0; i < (size_t)N * K / 64; i++) {
    const float sc = 0.004f + 0.012f * rndf();
    s[i] = bf((rnd() & 1) ? sc : -sc); b[i] = bf(-unbf(s[i]) * (7.0f + 2.0f * rndf()));
  }
}
// Seed classes: 0 ordinary; 1 to 4 order-sensitive; 5 wide; 6 tiny; 7 zero; 8 inf; 9 NaN.
static long hits[MAXARM][10]; // differing seeds per class
static void fill_vectors(uint32_t N, uint32_t K, int seed) {
  uint16_t *x = B[0].p, *a = B[5].p, *nw = B[7].p;
  const int c = seed % 10;
  for (uint32_t i = 0; i < K; i++) x[i] = bf(c == 5 ? ldexpf(gauss(), (int)(rnd() % 25u) - 12) : c == 6 ? ldexpf(gauss(), -70) : c == 7 ? 0.0f : gauss());
  for (uint32_t i = 0; i < N; i++) {
    a[i] = bf(c == 5 ? ldexpf(gauss(), (int)(rnd() % 25u) - 12) : c == 6 ? ldexpf(gauss(), -70) : c == 7 ? ((rnd() & 1) ? 0.0f : -0.0f) : 8.0f * gauss());
    nw[i] = bf(2.0f * rndf() + 0.1f);
  }
  // Classes 1 to 4: the order of additions must reach the output. x = 0, so the
  // residual sum is the addend. Every element is near 2^-30 (no weight in the
  // sum, but its output shows a changed norm) except a few that hold the energy:
  // one value near 1, and values near 2^-12 whose squares are lost when added
  // after the large one and counted when added to each other first.
  if (c >= 1 && c <= 4) {
    memset(x, 0, K * 2);
    for (uint32_t i = 0; i < N; i++) a[i] = bf(ldexpf(1.0f + rndf(), -30) * ((rnd() & 1) ? 1.0f : -1.0f));
    const uint32_t l = rnd() % 256u, J = N / 256u;
    if (c <= 3) { // inside one lane: elements l, l + 256, ...
      const uint32_t big = c == 1 ? 0u : c == 2 ? J - 1u : rnd() % J;
      for (uint32_t j = 0; j < J; j++) a[l + 256u * j] = bf(j == big ? 1.0f + 0.4f * rndf() : ldexpf(0.75f + 0.24f * rndf(), -12));
    } else { // between lanes: the halving tree
      for (uint32_t t = 0; t < 256u; t++) a[t] = bf(ldexpf(0.75f + 0.24f * rndf(), -12 - (int)(rnd() % 3u)));
      a[l] = bf(1.0f + 0.4f * rndf());
    }
  }
  if (c == 8) a[rnd() % N] = 0x7f80;
  if (c == 9) a[rnd() % N] = 0x7fc1;
}

int main(int argc, char **argv) {
  setvbuf(stdout, 0, _IOLBF, 0);
  if (argc < 5) { fprintf(stderr, "usage: see source\n"); return 2; }
  const uint32_t N = atoi(argv[1]), K = atoi(argv[2]); const int rounds = atoi(argv[3]), na = argc - 4;
  const int seeds = getenv("RB_SEEDS") ? atoi(getenv("RB_SEEDS")) : 300, reps = getenv("RB_REPS") ? atoi(getenv("RB_REPS")) : 40;
  if (na > MAXARM || N != 5120 || K % 512 || !getenv("RB_NORM")) { fprintf(stderr, "bad shape or arm count\n"); return 2; }
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "rnbench", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app}; VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds); VkPhysicalDeviceProperties pr; int found = 0;
  for (uint32_t i = 0; i < np && !found; i++) { vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Apple M")) { pd = pds[i]; found = 1; } }
  if (!found) { printf("NO-APPLE-GPU: the driver exposes %u devices\n", np); return 3; }
  period = pr.limits.timestampPeriod;
  uint32_t nq = 8; VkQueueFamilyProperties qpr[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qpr);
  uint32_t qf = 0; while (qf < nq && !(qpr[qf].queueFlags & VK_QUEUE_COMPUTE_BIT)) qf++;
  printf("device: %s driver 0x%x | N=%u K=%u\n", pr.deviceName, pr.driverVersion, N, K);
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES}; f13.subgroupSizeControl = VK_TRUE; f13.computeFullSubgroups = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.hostQueryReset = VK_TRUE; f12.shaderFloat16 = VK_TRUE; f12.vulkanMemoryModel = VK_TRUE; f12.vulkanMemoryModelDeviceScope = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  const char *ext[] = {"VK_KHR_push_descriptor"};
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi, 0, 0, 1, ext}; CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  push_set = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR"); if (!push_set) return 2;
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkQueryPoolCreateInfo qc = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0}; CK(vkCreateQueryPool(dev, &qc, 0, &qp));
  VkDescriptorSetLayoutBinding bd[NB]; for (int i = 0; i < NB; i++) bd[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, NB, bd};
  VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dl, 0, &dsl));
  VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof W};
  VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pc}; CK(vkCreatePipelineLayout(dev, &pl, 0, &lay));

  // 0 x, 1 weights, 2 scales, 3 biases, 4 GEMV out, 5 addend, 6 sum, 7 norm weight, 8 norm out, 9 ticket; 10-12 alias 6-8.
  B[0] = mkbuf(K * 2); B[1] = mkbuf((size_t)N * K / 2); B[2] = mkbuf((size_t)N * K / 32); B[3] = mkbuf((size_t)N * K / 32);
  for (int i = 4; i < 9; i++) B[i] = mkbuf(N * 2);
  B[9] = mkbuf(64); B[10] = B[6]; B[11] = B[7]; B[12] = B[8];
  // ComputeParams words: 0 count, 2 lhs_size = norm weight size, 13 matrix_k, 14 flags, 15 alpha = eps, 18 shape[0] = N.
  const float eps = 1e-6f; W[0] = N; W[2] = N; W[11] = 1; W[12] = N; W[13] = K; memcpy(&W[15], &eps, 4); W[18] = N;
  static Arm A[MAXARM];
  for (int i = 0; i < na; i++) { char *s = strdup(argv[4 + i]), *eq = strchr(s, '='); if (!eq) return 2; *eq = 0; snprintf(A[i].name, sizeof A[i].name, "%s", s); char *at = strchr(eq + 1, '@'); if (!at) return 2; A[i].groups = N / (uint32_t)atoi(eq + 1); A[i].p = mkpipe(at + 1); }
  norm_pipe = mkpipe(getenv("RB_NORM"));

  static const int chk[3] = {4, 6, 8}; static const char *cn[3] = {"gemv", "sum", "norm"};
  uint16_t *ref[3]; for (int c = 0; c < 3; c++) ref[c] = malloc(N * 2);
  long bad[MAXARM][3] = {{0}}, total = 0, badseeds[MAXARM] = {0}, dead[MAXARM] = {0}, special = 0;
  rs = 0x9E3779B97F4A7C15ull ^ ((uint64_t)N << 20) ^ K; fill_weights(N, K);
  for (int sd = 0; sd < seeds; sd++) {
    fill_vectors(N, K, sd);
    for (int i = 0; i < na; i++) {
      for (int c = 0; c < 3; c++) memset(B[chk[c]].p, 0xA5, N * 2);
      ((uint32_t *)B[9].p)[0] = 0; W[14] = FN; run(&A[i], A[i].groups, 1);
      if (((uint32_t *)B[9].p)[0] != 0) { printf("TICKET-NOT-RESET %s seed %d\n", A[i].name, sd); return 1; }
      long d = 0;
      if (i == 0) {
        memcpy(ref[0], B[4].p, N * 2); memcpy(ref[1], B[6].p, N * 2);
        run_norm(N); memcpy(ref[2], B[4].p, N * 2); memcpy(B[4].p, ref[0], N * 2);
        for (uint32_t e = 0; e < N; e++) special += (ref[2][e] & 0x7f80) == 0x7f80;
      }
      for (int c = 0; c < 3; c++) {
        const uint16_t *o = B[chk[c]].p;
        for (uint32_t e = 0; e < N; e++) if (o[e] != ref[c][e]) { if (!bad[i][c] && !d) printf("DIFF %s seed %d %s[%u] %04x vs %04x\n", A[i].name, sd, cn[c], e, o[e], ref[c][e]); bad[i][c]++; d++; }
      }
      badseeds[i] += d != 0; hits[i][sd % 10] += d != 0;
      // Dead GEMV output, as in the model: sum and norm must not change.
      { W[14] = DEAD_OUT | FN; memset(B[8].p, 0xA5, N * 2); run(&A[i], A[i].groups, 1); for (int c = 1; c < 3; c++) { const uint16_t *o = B[chk[c]].p; for (uint32_t e = 0; e < N; e++) dead[i] += o[e] != ref[c][e]; } W[14] = 0; }
    }
    total += N;
  }
  for (int i = 0; i < na; i++) printf("BITS %-8s N=%u K=%u: gemv %ld sum %ld norm %ld of %ld each differ, in %ld of %d seeds; dead-output run %ld\n", A[i].name, N, K, bad[i][0], bad[i][1], bad[i][2], total, badseeds[i], seeds, dead[i]);
  for (int i = 0; i < na; i++) { printf("CLASS %-8s differing seeds by class 0-9:", A[i].name); for (int c = 0; c < 10; c++) printf(" %ld", hits[i][c]); printf("\n"); }
  if (seeds) printf("REF inf/nan norm elements %ld\n", special);

  if (rounds > 0) {
    rs = 12345; if (!seeds) fill_weights(N, K); fill_vectors(N, K, 0); W[14] = DEAD_OUT | FN;
    double *v = calloc((size_t)na * rounds, sizeof *v);
    for (int i = 0; i < na; i++) run(&A[i], A[i].groups, reps); // warm-up, dropped
    for (int r = 0; r < rounds; r++) for (int j = 0; j < na; j++) { const int i = (r & 1) ? na - 1 - j : j; v[i * rounds + r] = run(&A[i], A[i].groups, reps); }
    const double mb = (double)N * K * 0.5625;
    for (int i = 0; i < na; i++) {
      double *rt = malloc(rounds * sizeof *rt); int win = 0;
      for (int r = 0; r < rounds; r++) { rt[r] = v[i * rounds + r] / v[r]; win += rt[r] < 1.0; }
      const double m = med(v + i * rounds, rounds);
      printf("TIME %-8s N=%u K=%u %8.2f us %5.1f GB/s  paired %+6.2f%%  faster %d/%d\n", A[i].name, N, K, m, mb / m / 1e3, 100.0 * (med(rt, rounds) - 1.0), win, rounds);
      free(rt);
    }
    if (getenv("RB_JSON")) {
      FILE *f = fopen(getenv("RB_JSON"), "a"); if (!f) { perror("RB_JSON"); return 1; }
      fprintf(f, "{\"kind\":\"resnorm\",\"M\":1,\"N\":%u,\"K\":%u,\"reps\":%d,\"gpu_us\":{", N, K, reps);
      for (int i = 0; i < na; i++) { fprintf(f, "%s\"%s\":[", i ? "," : "", A[i].name); for (int r = 0; r < rounds; r++) fprintf(f, "%s%.3f", r ? "," : "", v[i * rounds + r]); fprintf(f, "]"); }
      fprintf(f, "}}\n"); fclose(f);
    }
  }
  printf("DONE\n"); return 0;
}
