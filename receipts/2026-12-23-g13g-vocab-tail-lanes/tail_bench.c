// Raw-Vulkan bit check and GPU-timestamp timing of the vocabulary-tail kernels.
//
// usage: tail_bench DTYPE V ROWS ROUNDS arm [arm...]
//   DTYPE  bf16 | f16 | f32
//   ROUNDS timing rounds, each one palindromic (A B C C B A); 0 = bits only
//   arm    KIND:NAME=stage,stage,...   KIND lse | arg
//   stage  ROLE@file.spv@GROUPS[@FLAG9]
//     ROLE s: bindings src,src,out (single-workgroup kernels)
//          c: bindings src,tmp     (wide pass)
//          m: bindings tmp,out     (merge pass)
//     GROUPS is per row. FLAG9 (hex) goes to push-constant word 9.
// The first arm of a kind is that kind's reference; the others must match it
// bit for bit on every input class.
// env: TB_DIFFS mismatching cases printed per arm (default 3),
//      TB_SEEDS (default 4), TB_REPS dispatch repeats per sample (default 20),
//      TB_JSON=path raw samples
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
#define MAXARM 16
#define MAXST 4
#define CHUNK 4096u

static VkPhysicalDevice pd; static VkDevice dev; static VkQueue q; static VkCommandPool pool; static VkPipelineLayout lay; static VkQueryPool qp; static double period;
typedef struct { uint32_t w[48]; } Params;
typedef struct { char role; VkPipeline p; uint32_t groups, flag9; VkDescriptorSet set; } Stage;
typedef struct { int is_arg; char name[48]; Stage st[MAXST]; int n; } Arm;
typedef struct { VkBuffer b; void *p; size_t n; } Buf;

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
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", 0}, lay, 0, 0};
  VkPipeline p; CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &p)); return p;
}
static void cbarrier(VkCommandBuffer cb) {
  VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
}
static Params P; static uint32_t ROWS;
// Records `reps` dependent repeats of the arm; returns GPU microseconds per repeat.
static double run(Arm *a, int reps) {
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb)); vkResetQueryPool(dev, qp, 0, 2);
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CK(vkBeginCommandBuffer(cb, &bi));
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, 0);
  for (int r = 0; r < reps; r++) for (int s = 0; s < a->n; s++) {
    Params p = P; p.w[9] = a->st[s].flag9;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, a->st[s].p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &a->st[s].set, 0, 0);
    vkCmdPushConstants(cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, &p);
    vkCmdDispatch(cb, a->st[s].groups * ROWS, 1, 1); cbarrier(cb);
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
static uint64_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float rndf(void) { return (float)(rnd() & 0xFFFFFF) / 16777216.0f; }
static float gauss(void) { float s = 0; for (int i = 0; i < 12; i++) s += rndf(); return s - 6.0f; }
static uint32_t fb(float v) { uint32_t b; memcpy(&b, &v, 4); return b; }
static int es, dt; // dt 0 f32, 1 bf16, 2 f16
static void put(Buf *b, size_t i, uint32_t bits) {
  float v; memcpy(&v, &bits, 4);
  if (dt == 0) ((uint32_t *)b->p)[i] = bits;
  else if (dt == 1) ((uint16_t *)b->p)[i] = isnan(v) ? (uint16_t)((bits >> 16) | 1u) : (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  else { _Float16 h = (_Float16)v; uint16_t u; memcpy(&u, &h, 2); if (isnan(v)) u = (uint16_t)(0x7c00u | ((bits >> 13) & 0x3ffu) | 1u | ((bits >> 16) & 0x8000u)); ((uint16_t *)b->p)[i] = u; }
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double med(const double *v, int n) { double *t = malloc(n * sizeof *t); memcpy(t, v, n * sizeof *t); qsort(t, n, sizeof *t, cmpd); double m = n & 1 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]); free(t); return m; }
static double pct(const double *v, int n, double p) { double *t = malloc(n * sizeof *t); memcpy(t, v, n * sizeof *t); qsort(t, n, sizeof *t, cmpd); double m = t[(int)(p * (n - 1) + 0.5)]; free(t); return m; }

// Input classes. 0: logits-like gaussian; 1: wide range; 2: all equal;
// 3: all -inf; 4: one +inf; 5: NaNs with different payloads and signs;
// 6: signed zeros only; 7: many ties at the maximum; 8: some -inf masks;
// 9: maximum exactly 0 and a sum in (1, 2), so the result is log(1.x) and the
// last bits of the sum reach the output. In every other class the row maximum
// or the size of log(sum) hides them: a mutant that adds in another order
// passed classes 0 to 8 (check1, 2026-12-23).
#define NCLASS 10
static const char *cname[NCLASS] = {"logits", "wide", "equal", "all-neginf", "posinf", "nan", "zeros", "ties", "masked", "sensitive"};
static size_t row_n;
static void fill(Buf *b, int cls, size_t n) {
  for (size_t i = 0; i < n; i++) {
    float v = 2.0f * gauss() - 3.0f;
    if (cls == 1) v = gauss() * 30.0f;
    if (cls == 2) v = 1.5f;
    if (cls == 3) v = -INFINITY;
    if (cls == 6) v = (rnd() & 1) ? 0.0f : -0.0f;
    if (cls == 7 && (rnd() & 1023u) == 0) v = 20.0f;
    if (cls == 8 && (rnd() & 3u)) v = -INFINITY;
    if (cls == 9) v = gauss() - logf((float)row_n) - 1.5f;
    put(b, i, fb(v));
  }
  if (cls == 4) put(b, rnd() % n, fb(INFINITY));
  if (cls == 5) for (int k = 0; k < 7; k++) put(b, rnd() % n, 0x7fc00000u | (rnd() & 0x803f0000u));
  if (cls == 9) for (size_t r = 0; r < n; r += row_n) put(b, r + rnd() % row_n, fb(0.0f));
  // Real logits have an outlier top token.
  if (cls == 0) put(b, rnd() % n, fb(18.0f + 4.0f * rndf()));
}

int main(int argc, char **argv) {
  setvbuf(stdout, 0, _IOLBF, 0);
  if (argc < 6) { fprintf(stderr, "usage: see source\n"); return 2; }
  dt = !strcmp(argv[1], "f32") ? 0 : !strcmp(argv[1], "bf16") ? 1 : 2; es = dt ? 2 : 4;
  const uint32_t V = atoi(argv[2]); ROWS = atoi(argv[3]); const int rounds = atoi(argv[4]), na = argc - 5;
  const int seeds = getenv("TB_SEEDS") ? atoi(getenv("TB_SEEDS")) : 4, reps = getenv("TB_REPS") ? atoi(getenv("TB_REPS")) : 20;
  if (na > MAXARM) return 2;
  row_n = V;
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "tailbench", 1, "x", 1, VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app}; VkInstance inst; CK(vkCreateInstance(&ii, 0, &inst));
  uint32_t np = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &np, pds); VkPhysicalDeviceProperties pr; int found = 0;
  for (uint32_t i = 0; i < np && !found; i++) { vkGetPhysicalDeviceProperties(pds[i], &pr); if (strstr(pr.deviceName, "Apple M")) { pd = pds[i]; found = 1; } }
  if (!found) { printf("NO-APPLE-GPU: the driver exposes %u devices\n", np); return 3; }
  period = pr.limits.timestampPeriod;
  uint32_t nq = 8; VkQueueFamilyProperties qpr[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qpr);
  uint32_t qf = 0; while (qf < nq && !(qpr[qf].queueFlags & VK_QUEUE_COMPUTE_BIT)) qf++;
  printf("device: %s driver 0x%x ts_period %.3f ts_bits %u | %s V=%u rows=%u\n", pr.deviceName, pr.driverVersion, period, qpr[qf].timestampValidBits, argv[1], V, ROWS);
  float prio = 1.f; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio};
  VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.hostQueryReset = VK_TRUE; f12.shaderFloat16 = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12}; f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11}; f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi}; CK(vkCreateDevice(pd, &di, 0, &dev)); vkGetDeviceQueue(dev, qf, 0, &q);
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf}; CK(vkCreateCommandPool(dev, &pi, 0, &pool));
  VkQueryPoolCreateInfo qc = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0}; CK(vkCreateQueryPool(dev, &qc, 0, &qp));

  const uint32_t chunks = (V + CHUNK - 1) / CHUNK;
  Buf in = mkbuf((size_t)V * ROWS * es), tmp = mkbuf((size_t)ROWS * 4096 * 4), out = mkbuf(ROWS * 4 + 64);
  VkDescriptorSetLayoutBinding bd[3]; for (int k = 0; k < 3; k++) bd[k] = (VkDescriptorSetLayoutBinding){k, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 3, bd}; VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, 0, &dsl));
  VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128}; VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pcr}; CK(vkCreatePipelineLayout(dev, &li, 0, &lay));
  VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * MAXARM * MAXST}; VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, MAXARM * MAXST, 1, &ps}; VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
  static Arm A[MAXARM];
  for (int i = 0; i < na; i++) {
    char *s = strdup(argv[5 + i]), *eq = strchr(s, '='), *col = strchr(s, ':'); if (!eq || !col) return 2; *eq = *col = 0;
    A[i].is_arg = !strcmp(s, "arg"); snprintf(A[i].name, sizeof A[i].name, "%s", col + 1);
    char *sv; for (char *t = strtok_r(eq + 1, ",", &sv); t; t = strtok_r(0, ",", &sv)) {
      Stage *st = &A[i].st[A[i].n++]; char *sw; st->role = strtok_r(t, "@", &sw)[0]; st->p = mkpipe(strtok_r(0, "@", &sw)); st->groups = atoi(strtok_r(0, "@", &sw));
      char *fl = strtok_r(0, "@", &sw); st->flag9 = fl ? (uint32_t)strtoul(fl, 0, 16) : 0;
      VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl}; CK(vkAllocateDescriptorSets(dev, &dai, &st->set));
      VkBuffer b0 = st->role == 'm' ? tmp.b : in.b, b1 = st->role == 's' ? in.b : st->role == 'c' ? tmp.b : out.b;
      VkDescriptorBufferInfo bi[3] = {{b0, 0, VK_WHOLE_SIZE}, {b1, 0, VK_WHOLE_SIZE}, {out.b, 0, VK_WHOLE_SIZE}}; VkWriteDescriptorSet wr[3];
      for (int k = 0; k < 3; k++) wr[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, st->set, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bi[k]};
      vkUpdateDescriptorSets(dev, 3, wr, 0, 0);
    }
  }
  // ComputeParams words (compute.h): 0 count, 1 operation, 4 reduce_size,
  // 5 output_size, 8 output_offset, 11 matrix_m, 12 matrix_n, 14 flags.
  P.w[0] = ROWS; P.w[1] = 1; P.w[4] = V; P.w[5] = ROWS; P.w[11] = CHUNK; P.w[12] = chunks;

  long bad[MAXARM] = {0}, total = 0; long cases = 0;
  for (int seed = 0; seed < seeds; seed++) for (int c = 0; c < NCLASS; c++) {
    rs = 0x9E3779B97F4A7C15ull * (uint64_t)(seed * 131 + c + 1); fill(&in, c, (size_t)V * ROWS);
    uint32_t ref[2][64]; int have[2] = {0, 0};
    for (int i = 0; i < na; i++) {
      memset(out.p, 0xA5, out.n); memset(tmp.p, 0xA5, tmp.n); run(&A[i], 1);
      const int k = A[i].is_arg, oe = k ? 4 : es; uint32_t got[64] = {0};
      for (uint32_t r = 0; r < ROWS && r < 64; r++) memcpy(&got[r], (char *)out.p + r * oe, oe);
      if (!have[k]) { memcpy(ref[k], got, sizeof got); have[k] = 1; continue; }
      long m = 0; for (uint32_t r = 0; r < ROWS && r < 64; r++) m += got[r] != ref[k][r];
      if (m && bad[i] < (getenv("TB_DIFFS") ? atoi(getenv("TB_DIFFS")) : 3)) printf("  diff seed %d %-10s %-14s got %08x want %08x\n", seed, cname[c], A[i].name, got[0], ref[k][0]);
      bad[i] += m;
    }
    cases++;
  }
  for (int i = 0; i < na; i++) { printf("BITS %s %s V=%u rows=%u %-14s mismatches %ld of %ld\n", argv[1], A[i].is_arg ? "arg" : "lse", V, ROWS, A[i].name, bad[i], cases * ROWS); total += bad[i]; }

  if (rounds > 0) {
    rs = 0x1234567ull; fill(&in, 0, (size_t)V * ROWS); const int n = rounds * 2; double *t[MAXARM];
    for (int i = 0; i < na; i++) { t[i] = malloc(n * sizeof(double)); for (int w = 0; w < 3; w++) run(&A[i], reps); }
    for (int r = 0; r < rounds; r++) for (int leg = 0; leg < 2; leg++) for (int j = 0; j < na; j++) { const int i = leg ? na - 1 - j : j; t[i][r * 2 + leg] = run(&A[i], reps); }
    int refi[2] = {-1, -1};
    for (int i = 0; i < na; i++) { const int k = A[i].is_arg; if (refi[k] < 0) refi[k] = i; int wins = 0; for (int x = 0; x < n; x++) wins += t[i][x] < t[refi[k]][x];
      const double m = med(t[i], n); printf("TIME %s %-14s median %8.2f us  p10 %8.2f p90 %8.2f  %+7.2f%%  wins %d/%d\n", k ? "arg" : "lse", A[i].name, m, pct(t[i], n, .1), pct(t[i], n, .9), (m / med(t[refi[k]], n) - 1) * 100, i == refi[k] ? 0 : wins, i == refi[k] ? 0 : n); }
    if (getenv("TB_JSON")) { FILE *f = fopen(getenv("TB_JSON"), "w"); if (!f) { perror("json"); return 1; }
      fprintf(f, "{\"device\":\"%s\",\"dtype\":\"%s\",\"V\":%u,\"rows\":%u,\"rounds\":%d,\"reps\":%d,\"gpu_us\":{", pr.deviceName, argv[1], V, ROWS, rounds, reps);
      for (int i = 0; i < na; i++) { fprintf(f, "%s\"%s:%s\":[", i ? "," : "", A[i].is_arg ? "arg" : "lse", A[i].name); for (int x = 0; x < n; x++) fprintf(f, "%s%.3f", x ? "," : "", t[i][x]); fprintf(f, "]"); }
      fprintf(f, "}}\n"); fclose(f); }
  }
  printf("DONE total mismatches %ld\n", total);
  return total != 0;
}
