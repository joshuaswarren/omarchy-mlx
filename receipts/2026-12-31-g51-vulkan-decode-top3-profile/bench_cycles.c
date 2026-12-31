// Standalone Vulkan hardware latency & cycle profiler for G51 top-3 Aurora decode kernels
// (plus #4 and #5 context kernels) at exact Qwen4-35B-A3B-4bit M=1 decode shapes.
//
// Measures cold-weight rotating banks (>= 96 MiB working set per kernel) via
// VK_QUERY_TYPE_TIMESTAMP and samples live hardware GPU frequency from
// /sys/class/drm/card1/device/agx_stats during active execution.
//
// Usage: bench_cycles SPV_DIR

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
    fprintf(stderr, "Vulkan error %d at %s:%d (%s)\n", r_, __FILE__, __LINE__, #x); \
    exit(1); \
  } \
} while (0)

typedef struct {
  uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size;
  uint32_t lhs_offset, rhs_offset, output_offset, aux_size, aux_offset;
  uint32_t matrix_m, matrix_n, matrix_k, flags;
  float alpha, beta;
  uint32_t dims;
  uint32_t shape[4];
  uint32_t in_strides[4];
  uint32_t out_strides[4];
} Params;

typedef struct {
  VkBuffer buf;
  VkDeviceMemory mem;
  void *ptr;
  size_t bytes;
} Buf;

typedef struct {
  VkPipeline pipe;
  VkPipelineLayout layout;
  VkDescriptorSetLayout dsl;
} Pipe;

static VkDevice dev;
static VkPhysicalDevice pd;
static VkQueue q;
static VkCommandPool cpool;
static VkDescriptorPool dpool;
static VkQueryPool qpool;
static double ts_period_ns = 1.0;

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t xorshift32(void) {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (uint32_t)(rng_state >> 16);
}

static uint16_t f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static Buf make_buf(size_t bytes, int device_local_only) {
  Buf r = {0};
  r.bytes = bytes < 64 ? 64 : bytes;
  VkBufferCreateInfo bi = {
      VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, r.bytes,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, 0};
  CK(vkCreateBuffer(dev, &bi, 0, &r.buf));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, r.buf, &mr);
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  VkMemoryPropertyFlags want = device_local_only
      ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
      : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  uint32_t t = 0;
  while (t < mp.memoryTypeCount &&
         !(((mr.memoryTypeBits >> t) & 1u) &&
           ((mp.memoryTypes[t].propertyFlags & want) == want))) {
    t++;
  }
  if (t >= mp.memoryTypeCount) {
    want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    t = 0;
    while (t < mp.memoryTypeCount &&
           !(((mr.memoryTypeBits >> t) & 1u) &&
             ((mp.memoryTypes[t].propertyFlags & want) == want))) {
      t++;
    }
  }
  VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, t};
  CK(vkAllocateMemory(dev, &ai, 0, &r.mem));
  CK(vkBindBufferMemory(dev, r.buf, r.mem, 0));
  if (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
    CK(vkMapMemory(dev, r.mem, 0, VK_WHOLE_SIZE, 0, &r.ptr));
  }
  return r;
}

static void free_buf(Buf *b) {
  if (b->ptr) vkUnmapMemory(dev, b->mem);
  if (b->buf) vkDestroyBuffer(dev, b->buf, 0);
  if (b->mem) vkFreeMemory(dev, b->mem, 0);
  memset(b, 0, sizeof(*b));
}

static void fill_bf16(Buf *b, size_t n, float scale) {
  uint16_t *p = (uint16_t *)b->ptr;
  for (size_t i = 0; i < n; i++) {
    float v = (((int32_t)(xorshift32() & 255u) - 128) / 128.0f) * scale;
    p[i] = f32_to_bf16(v);
  }
}

static void fill_q4_words(Buf *b, size_t n_words) {
  uint32_t *p = (uint32_t *)b->ptr;
  for (size_t i = 0; i < n_words; i++) p[i] = xorshift32();
}

static Pipe make_pipe(const char *spv_path, int nb, int pin_sg32) {
  FILE *f = fopen(spv_path, "rb");
  if (!f) {
    perror(spv_path);
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  rewind(f);
  uint32_t *code = (uint32_t *)malloc((size_t)sz);
  if (fread(code, 1, (size_t)sz, f) != (size_t)sz) exit(1);
  fclose(f);

  fprintf(stderr, "=== COMPILE %s ===\n", spv_path);
  fflush(stderr);

  Pipe k = {0};
  VkShaderModuleCreateInfo si = {
      VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, (size_t)sz, code};
  VkShaderModule mod;
  CK(vkCreateShaderModule(dev, &si, 0, &mod));
  free(code);

  VkDescriptorSetLayoutBinding lb[32];
  for (int i = 0; i < nb; i++) {
    lb[i] = (VkDescriptorSetLayoutBinding){
        (uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
        VK_SHADER_STAGE_COMPUTE_BIT, 0};
  }
  VkDescriptorSetLayoutCreateInfo di = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0,
      (uint32_t)nb, lb};
  CK(vkCreateDescriptorSetLayout(dev, &di, 0, &k.dsl));

  VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
  VkPipelineLayoutCreateInfo li = {
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &k.dsl, 1, &pr};
  CK(vkCreatePipelineLayout(dev, &li, 0, &k.layout));

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg = {
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
      0, 32};
  VkComputePipelineCreateInfo ci = {
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0,
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       pin_sg32 ? &sg : 0, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", 0},
      k.layout, 0, 0};
  CK(vkCreateComputePipelines(dev, 0, 1, &ci, 0, &k.pipe));
  vkDestroyShaderModule(dev, mod, 0);
  fflush(stderr);
  return k;
}

static VkDescriptorSet bind_set(Pipe *k, const Buf **bufs, int nb) {
  VkDescriptorSetAllocateInfo ai = {
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dpool, 1, &k->dsl};
  VkDescriptorSet ds;
  CK(vkAllocateDescriptorSets(dev, &ai, &ds));
  VkDescriptorBufferInfo bi[32];
  VkWriteDescriptorSet wr[32];
  for (int i = 0; i < nb; i++) {
    bi[i] = (VkDescriptorBufferInfo){bufs[i]->buf, 0, VK_WHOLE_SIZE};
    wr[i] = (VkWriteDescriptorSet){
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, (uint32_t)i, 0, 1,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &bi[i], 0};
  }
  vkUpdateDescriptorSets(dev, (uint32_t)nb, wr, 0, 0);
  return ds;
}

static uint64_t read_agx_freq_hz(int *out_pstate) {
  FILE *f = fopen("/sys/class/drm/card1/device/agx_stats", "r");
  if (!f) return 0;
  char line[256];
  uint64_t freq = 0;
  int ps = -1;
  while (fgets(line, sizeof(line), f)) {
    unsigned long long v = 0;
    int p = 0;
    if (sscanf(line, "achieved_frequency_hz %llu", &v) == 1) freq = (uint64_t)v;
    if (sscanf(line, "pstate %d", &p) == 1) ps = p;
  }
  fclose(f);
  if (out_pstate) *out_pstate = ps;
  return freq;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

typedef struct {
  double med_ns;
  double p10_ns;
  double p90_ns;
  double med_ticks;
  uint64_t peak_freq_hz;
  int peak_pstate;
  double cycles_per_call;
} Meas;

static Meas measure_banked(
    Pipe *pipe,
    VkDescriptorSet *sets,
    int n_banks,
    const Params *p,
    uint32_t gx, uint32_t gy, uint32_t gz,
    int warmup_rounds,
    int timed_rounds) {
  VkCommandBufferAllocateInfo ca = {
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cpool,
      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  CK(vkAllocateCommandBuffers(dev, &ca, &cb));

  double *per_call_ns = (double *)malloc(sizeof(double) * (size_t)timed_rounds);
  double *per_call_ticks = (double *)malloc(sizeof(double) * (size_t)timed_rounds);
  uint64_t peak_freq = 0;
  int peak_ps = -1;

  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, 0, 0};
  VkFence fence;
  CK(vkCreateFence(dev, &fi, 0, &fence));

  for (int r = 0; r < warmup_rounds + timed_rounds; r++) {
    CK(vkResetFences(dev, 1, &fence));
    CK(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 0, 0, 0};
    CK(vkBeginCommandBuffer(cb, &bi));
    vkCmdResetQueryPool(cb, qpool, 0, 2);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipe);
    vkCmdPushConstants(cb, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), p);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    for (int i = 0; i < n_banks; i++) {
      vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout, 0, 1, &sets[i], 0, 0);
      vkCmdDispatch(cb, gx, gy, gz);
      vkCmdPipelineBarrier(
          cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
    }
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
    CK(vkEndCommandBuffer(cb));

    VkSubmitInfo su = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb, 0, 0};
    CK(vkQueueSubmit(q, 1, &su, fence));

    // Sample live firmware GPU frequency while the burst is in flight.
    int ps = -1;
    uint64_t fhz = read_agx_freq_hz(&ps);
    if (fhz > peak_freq) {
      peak_freq = fhz;
      peak_ps = ps;
    }

    CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 30000000000ull));

    // Sample again immediately on completion.
    fhz = read_agx_freq_hz(&ps);
    if (fhz > peak_freq) {
      peak_freq = fhz;
      peak_ps = ps;
    }

    if (r >= warmup_rounds) {
      uint64_t ts[2] = {0, 0};
      CK(vkGetQueryPoolResults(
          dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      double dticks = (double)(ts[1] - ts[0]) / (double)n_banks;
      per_call_ticks[r - warmup_rounds] = dticks;
      per_call_ns[r - warmup_rounds] = dticks * ts_period_ns;
    }
  }

  vkDestroyFence(dev, fence, 0);
  vkFreeCommandBuffers(dev, cpool, 1, &cb);

  qsort(per_call_ns, (size_t)timed_rounds, sizeof(double), cmp_double);
  qsort(per_call_ticks, (size_t)timed_rounds, sizeof(double), cmp_double);

  Meas m = {0};
  m.med_ns = per_call_ns[timed_rounds / 2];
  m.p10_ns = per_call_ns[timed_rounds / 10];
  m.p90_ns = per_call_ns[(timed_rounds * 9) / 10];
  m.med_ticks = per_call_ticks[timed_rounds / 2];
  m.peak_freq_hz = peak_freq;
  m.peak_pstate = peak_ps;
  m.cycles_per_call = peak_freq ? (m.med_ns * ((double)peak_freq / 1e9)) : 0.0;
  free(per_call_ns);
  free(per_call_ticks);
  return m;
}

static void assert_bf16_nonzero(const char *tag, Buf *b, size_t n) {
  uint16_t *p = (uint16_t *)b->ptr;
  size_t nz = 0, bad = 0;
  for (size_t i = 0; i < n; i++) {
    float v = bf16_to_f32(p[i]);
    if (!isfinite(v)) bad++;
    if (v != 0.0f) nz++;
  }
  if (bad > 0 || nz == 0) {
    fprintf(stderr, "SANITY FAIL %s: nz=%zu/%zu bad=%zu\n", tag, nz, n, bad);
    exit(2);
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s SPV_DIR\n", argv[0]);
    return 2;
  }
  const char *spv_dir = argv[1];

  VkApplicationInfo app = {
      VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "g51_bench", 1, "g51", 1,
      VK_API_VERSION_1_3};
  VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app, 0, 0, 0, 0};
  VkInstance inst;
  CK(vkCreateInstance(&ii, 0, &inst));

  uint32_t np = 8;
  VkPhysicalDevice pds[8];
  CK(vkEnumeratePhysicalDevices(inst, &np, pds));
  VkPhysicalDeviceProperties props;
  int found = 0;
  for (uint32_t i = 0; i < np; i++) {
    vkGetPhysicalDeviceProperties(pds[i], &props);
    if (strstr(props.deviceName, "Apple")) {
      pd = pds[i];
      found = 1;
      break;
    }
  }
  if (!found) {
    fprintf(stderr, "No Apple Vulkan physical device found\n");
    return 2;
  }
  ts_period_ns = props.limits.timestampPeriod;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi = {
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &prio};
  VkPhysicalDeviceVulkan13Features f13 = {0};
  f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  f13.subgroupSizeControl = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12 = {0};
  f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  f12.pNext = &f13;
  f12.vulkanMemoryModel = VK_TRUE;
  f12.vulkanMemoryModelDeviceScope = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11 = {0};
  f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  f11.pNext = &f12;
  f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = {0};
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.pNext = &f11;
  f2.features.shaderInt16 = VK_TRUE;
  VkDeviceCreateInfo dci = {0};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qi;
  CK(vkCreateDevice(pd, &dci, 0, &dev));
  vkGetDeviceQueue(dev, 0, 0, &q);

  VkCommandPoolCreateInfo cpi = {0};
  cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  CK(vkCreateCommandPool(dev, &cpi, 0, &cpool));
  VkDescriptorPoolSize dsz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384};
  VkDescriptorPoolCreateInfo dpi = {0};
  dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpi.maxSets = 1024;
  dpi.poolSizeCount = 1;
  dpi.pPoolSizes = &dsz;
  CK(vkCreateDescriptorPool(dev, &dpi, 0, &dpool));
  VkQueryPoolCreateInfo qpi = {0};
  qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = 2;
  CK(vkCreateQueryPool(dev, &qpi, 0, &qpool));

  printf("{\"device\": \"%s\", \"api_version\": \"%u.%u.%u\", \"timestamp_period_ns\": %.6f, \"kernels\": [\n",
         props.deviceName,
         VK_VERSION_MAJOR(props.apiVersion),
         VK_VERSION_MINOR(props.apiVersion),
         VK_VERSION_PATCH(props.apiVersion),
         ts_period_ns);

  char path[512];

  // -----------------------------------------------------------------------
  // 1. HcMixDownGateQ4BF16: d=2048, hc=4, hd=8192, lowrank=256, m=260, g64
  //    80 independent layers (~90 MiB cold weight working set)
  // -----------------------------------------------------------------------
  {
    snprintf(path, sizeof(path), "%s/hc_mix_down_gate_q4.spv", spv_dir);
    Pipe pipe = make_pipe(path, 8, 1);
    const int NB = 80;
    Buf hyper = make_buf(8192 * 2, 0);
    Buf norm_w = make_buf(8192 * 2, 0);
    Buf normed = make_buf(8192 * 2, 0);
    Buf u_out = make_buf(256 * 2, 0);
    Buf inj_out = make_buf(4 * 2, 0);
    fill_bf16(&hyper, 8192, 1.0f);
    fill_bf16(&norm_w, 8192, 1.0f);

    Buf wd[80], sd[80], bd[80];
    VkDescriptorSet sets[80];
    for (int i = 0; i < NB; i++) {
      wd[i] = make_buf(260 * 1024 * 4, 0);
      sd[i] = make_buf(260 * 128 * 2, 0);
      bd[i] = make_buf(260 * 256, 0); // 260 * 128 * 2
      fill_q4_words(&wd[i], 260 * 1024);
      fill_bf16(&sd[i], 260 * 128, 0.05f);
      fill_bf16(&bd[i], 260 * 128, 0.01f);
      const Buf *bs[8] = {&hyper, &norm_w, &wd[i], &sd[i], &bd[i], &normed, &u_out, &inj_out};
      sets[i] = bind_set(&pipe, bs, 8);
    }
    Params p = {0};
    p.matrix_m = 260;
    p.matrix_n = 8192;
    p.matrix_k = 128;
    p.flags = 130;
    p.alpha = 1e-6f;
    p.shape[0] = 2048;
    p.shape[1] = 4;
    p.shape[2] = 256;
    p.shape[3] = 130;

    Meas m = measure_banked(&pipe, sets, NB, &p, 130, 1, 1, 4, 25);
    assert_bf16_nonzero("HcMixDownGateQ4BF16.u_out", &u_out, 256);
    assert_bf16_nonzero("HcMixDownGateQ4BF16.inj", &inj_out, 4);
    double wbytes = (double)(260 * 1024 * 4 + 260 * 128 * 4 + 8192 * 6);
    printf("  {\"rank\": 1, \"kernel\": \"HcMixDownGateQ4BF16\", \"shape\": \"d=2048,hc=4,m=260,k=8192,g64\", "
           "\"grid\": [130,1,1], \"local_x\": 256, \"banks\": %d, \"bytes_per_call\": %.0f, "
           "\"calls_per_tok_40L\": 80, \"med_us\": %.3f, \"p10_us\": %.3f, \"p90_us\": %.3f, "
           "\"med_ticks\": %.1f, \"peak_freq_hz\": %llu, \"peak_pstate\": %d, "
           "\"cycles_per_call\": %.0f, \"cycles_per_tok_40L\": %.0f, \"eff_gbs\": %.1f},\n",
           NB, wbytes, m.med_ns / 1e3, m.p10_ns / 1e3, m.p90_ns / 1e3,
           m.med_ticks, (unsigned long long)m.peak_freq_hz, m.peak_pstate,
           m.cycles_per_call, m.cycles_per_call * 80.0, wbytes / m.med_ns);

    for (int i = 0; i < NB; i++) { free_buf(&wd[i]); free_buf(&sd[i]); free_buf(&bd[i]); }
    free_buf(&hyper); free_buf(&norm_w); free_buf(&normed); free_buf(&u_out); free_buf(&inj_out);
  }

  // -----------------------------------------------------------------------
  // 2. QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M:
  //    Qwen4 GDN 4-member in_proj: K=2048, N=[8192, 4096, 32, 32], g64
  //    16 independent layers (~208 MiB cold weight working set)
  // -----------------------------------------------------------------------
  {
    snprintf(path, sizeof(path), "%s/qmm_multi_r2s15_4m.spv", spv_dir);
    Pipe pipe = make_pipe(path, 17, 1);
    const int NB = 16;
    const uint32_t ns[4] = {8192, 4096, 32, 32};
    const uint32_t K = 2048;
    Buf x = make_buf(K * 2, 0);
    fill_bf16(&x, K, 1.0f);
    Buf out[4];
    for (int j = 0; j < 4; j++) out[j] = make_buf(ns[j] * 2, 0);

    Buf w[16][4], s[16][4], b[16][4];
    VkDescriptorSet sets[16];
    for (int i = 0; i < NB; i++) {
      const Buf *bs[17];
      bs[0] = &x;
      for (int j = 0; j < 4; j++) {
        w[i][j] = make_buf((size_t)ns[j] * (K / 8) * 4, 0);
        s[i][j] = make_buf((size_t)ns[j] * (K / 64) * 2, 0);
        b[i][j] = make_buf((size_t)ns[j] * (K / 64) * 2, 0);
        fill_q4_words(&w[i][j], (size_t)ns[j] * (K / 8));
        fill_bf16(&s[i][j], (size_t)ns[j] * (K / 64), 0.05f);
        fill_bf16(&b[i][j], (size_t)ns[j] * (K / 64), 0.01f);
        bs[1 + j * 4 + 0] = &w[i][j];
        bs[1 + j * 4 + 1] = &s[i][j];
        bs[1 + j * 4 + 2] = &b[i][j];
        bs[1 + j * 4 + 3] = &out[j];
      }
      sets[i] = bind_set(&pipe, bs, 17);
    }
    Params p = {0};
    p.count = 415; // ceil(8192/30)+ceil(4096/30)+ceil(32/30)+ceil(32/30) = 274+137+2+2
    p.operation = 4;
    p.reduce_size = 64;
    p.matrix_m = 1;
    p.matrix_k = K;
    p.dims = 4;
    for (int j = 0; j < 4; j++) p.shape[j] = ns[j];

    Meas m = measure_banked(&pipe, sets, NB, &p, 415, 1, 1, 4, 25);
    assert_bf16_nonzero("R2S15W2UpfrontFast4M.out0", &out[0], ns[0]);
    assert_bf16_nonzero("R2S15W2UpfrontFast4M.out1", &out[1], ns[1]);
    assert_bf16_nonzero("R2S15W2UpfrontFast4M.out2", &out[2], ns[2]);
    assert_bf16_nonzero("R2S15W2UpfrontFast4M.out3", &out[3], ns[3]);
    double total_n = 8192.0 + 4096.0 + 32.0 + 32.0;
    double wbytes = total_n * (K / 2.0 + (K / 64.0) * 4.0) + K * 2.0 + total_n * 2.0;
    printf("  {\"rank\": 2, \"kernel\": \"QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M\", \"shape\": \"K=2048,N=[8192,4096,32,32],g64\", "
           "\"grid\": [415,1,1], \"local_x\": 480, \"banks\": %d, \"bytes_per_call\": %.0f, "
           "\"calls_per_tok_40L\": 30, \"med_us\": %.3f, \"p10_us\": %.3f, \"p90_us\": %.3f, "
           "\"med_ticks\": %.1f, \"peak_freq_hz\": %llu, \"peak_pstate\": %d, "
           "\"cycles_per_call\": %.0f, \"cycles_per_tok_40L\": %.0f, \"eff_gbs\": %.1f},\n",
           NB, wbytes, m.med_ns / 1e3, m.p10_ns / 1e3, m.p90_ns / 1e3,
           m.med_ticks, (unsigned long long)m.peak_freq_hz, m.peak_pstate,
           m.cycles_per_call, m.cycles_per_call * 30.0, wbytes / m.med_ns);

    // Also measure G17C 32-col sibling R2S16W2UpfrontFast on the exact same weight banks
    snprintf(path, sizeof(path), "%s/qmm_multi_r2s16_up_fast.spv", spv_dir);
    Pipe pipe16 = make_pipe(path, 25, 1);
    VkDescriptorSet sets16[16];
    for (int i = 0; i < NB; i++) {
      const Buf *bs[25];
      bs[0] = &x;
      for (int j = 0; j < 4; j++) {
        bs[1 + j * 6 + 0] = &w[i][j];
        bs[1 + j * 6 + 1] = &s[i][j];
        bs[1 + j * 6 + 2] = &b[i][j];
        bs[1 + j * 6 + 3] = &out[j];
        bs[1 + j * 6 + 4] = &out[j]; // unused addend
        bs[1 + j * 6 + 5] = &out[j]; // unused sum
      }
      sets16[i] = bind_set(&pipe16, bs, 25);
    }
    p.count = 386; // 256+128+1+1
    Meas m16 = measure_banked(&pipe16, sets16, NB, &p, 386, 1, 1, 4, 25);
    assert_bf16_nonzero("R2S16W2UpfrontFast.out0", &out[0], ns[0]);
    printf("  {\"rank\": \"2-g17c-sibling\", \"kernel\": \"QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast\", \"shape\": \"K=2048,N=[8192,4096,32,32],g64\", "
           "\"grid\": [386,1,1], \"local_x\": 512, \"banks\": %d, \"bytes_per_call\": %.0f, "
           "\"calls_per_tok_40L\": 30, \"med_us\": %.3f, \"p10_us\": %.3f, \"p90_us\": %.3f, "
           "\"med_ticks\": %.1f, \"peak_freq_hz\": %llu, \"peak_pstate\": %d, "
           "\"cycles_per_call\": %.0f, \"cycles_per_tok_40L\": %.0f, \"eff_gbs\": %.1f},\n",
           NB, wbytes, m16.med_ns / 1e3, m16.p10_ns / 1e3, m16.p90_ns / 1e3,
           m16.med_ticks, (unsigned long long)m16.peak_freq_hz, m16.peak_pstate,
           m16.cycles_per_call, m16.cycles_per_call * 30.0, wbytes / m16.med_ns);

    for (int i = 0; i < NB; i++)
      for (int j = 0; j < 4; j++) { free_buf(&w[i][j]); free_buf(&s[i][j]); free_buf(&b[i][j]); }
    for (int j = 0; j < 4; j++) free_buf(&out[j]);
    free_buf(&x);
  }

  // -----------------------------------------------------------------------
  // 3. HcMixUpCombineQ4BF16: d=2048, hc=4, hd=8192, lowrank=256, g64
  //    80 independent layers (~94 MiB cold weight working set)
  // -----------------------------------------------------------------------
  {
    snprintf(path, sizeof(path), "%s/hc_mix_up_combine_q4.spv", spv_dir);
    Pipe pipe = make_pipe(path, 6, 1);
    const int NB = 80;
    Buf u_in = make_buf(256 * 2, 0);
    Buf normed = make_buf(8192 * 2, 0);
    Buf mixed = make_buf(2048 * 2, 0);
    fill_bf16(&u_in, 256, 1.0f);
    fill_bf16(&normed, 8192, 1.0f);

    Buf wu[80], su[80], bu[80];
    VkDescriptorSet sets[80];
    for (int i = 0; i < NB; i++) {
      wu[i] = make_buf(8192 * 32 * 4, 0);
      su[i] = make_buf(8192 * 4 * 2, 0);
      bu[i] = make_buf(8192 * 4 * 2, 0);
      fill_q4_words(&wu[i], 8192 * 32);
      fill_bf16(&su[i], 8192 * 4, 0.05f);
      fill_bf16(&bu[i], 8192 * 4, 0.01f);
      const Buf *bs[6] = {&u_in, &normed, &wu[i], &su[i], &bu[i], &mixed};
      sets[i] = bind_set(&pipe, bs, 6);
    }
    Params p = {0};
    p.matrix_m = 8192;
    p.matrix_n = 256;
    p.matrix_k = 4;
    p.shape[0] = 2048;
    p.shape[1] = 4;
    p.shape[2] = 8;

    Meas m = measure_banked(&pipe, sets, NB, &p, 256, 1, 1, 4, 25);
    assert_bf16_nonzero("HcMixUpCombineQ4BF16.mixed", &mixed, 2048);
    double wbytes = (double)(8192 * 32 * 4 + 8192 * 4 * 4 + 8192 * 2 + 2048 * 2 + 256 * 2);
    printf("  {\"rank\": 3, \"kernel\": \"HcMixUpCombineQ4BF16\", \"shape\": \"d=2048,hc=4,m=8192,k=256,g64\", "
           "\"grid\": [256,1,1], \"local_x\": 256, \"banks\": %d, \"bytes_per_call\": %.0f, "
           "\"calls_per_tok_40L\": 80, \"med_us\": %.3f, \"p10_us\": %.3f, \"p90_us\": %.3f, "
           "\"med_ticks\": %.1f, \"peak_freq_hz\": %llu, \"peak_pstate\": %d, "
           "\"cycles_per_call\": %.0f, \"cycles_per_tok_40L\": %.0f, \"eff_gbs\": %.1f},\n",
           NB, wbytes, m.med_ns / 1e3, m.p10_ns / 1e3, m.p90_ns / 1e3,
           m.med_ticks, (unsigned long long)m.peak_freq_hz, m.peak_pstate,
           m.cycles_per_call, m.cycles_per_call * 80.0, wbytes / m.med_ns);

    for (int i = 0; i < NB; i++) { free_buf(&wu[i]); free_buf(&su[i]); free_buf(&bu[i]); }
    free_buf(&u_in); free_buf(&normed); free_buf(&mixed);
  }

  // -----------------------------------------------------------------------
  // 4 (context). QmmVecQ4WordSubgroupBF16R2S4W2FastB1:
  //    Qwen4 GDN out_proj: K=4096, N=2048, g64 (4.46 MiB/layer x 32 = 143 MiB)
  // -----------------------------------------------------------------------
  {
    snprintf(path, sizeof(path), "%s/qmm_word_r2s4_b1.spv", spv_dir);
    Pipe pipe = make_pipe(path, 5, 1);
    const int NB = 32;
    const uint32_t K = 4096, N = 2048;
    Buf x = make_buf(K * 2, 0);
    Buf out = make_buf(N * 2, 0);
    fill_bf16(&x, K, 1.0f);

    Buf w[32], s[32], b[32];
    VkDescriptorSet sets[32];
    for (int i = 0; i < NB; i++) {
      w[i] = make_buf((size_t)N * (K / 8) * 4, 0);
      s[i] = make_buf((size_t)N * (K / 64) * 2, 0);
      b[i] = make_buf((size_t)N * (K / 64) * 2, 0);
      fill_q4_words(&w[i], (size_t)N * (K / 8));
      fill_bf16(&s[i], (size_t)N * (K / 64), 0.05f);
      fill_bf16(&b[i], (size_t)N * (K / 64), 0.01f);
      const Buf *bs[5] = {&x, &w[i], &s[i], &b[i], &out};
      sets[i] = bind_set(&pipe, bs, 5);
    }
    Params p = {0};
    p.count = N / 8;
    p.operation = 4;
    p.reduce_size = 64;
    p.matrix_m = 1;
    p.matrix_n = N;
    p.matrix_k = K;

    Meas m = measure_banked(&pipe, sets, NB, &p, N / 8, 1, 1, 4, 25);
    assert_bf16_nonzero("QmmVecQ4WordSubgroupBF16R2S4W2FastB1.out", &out, N);
    double wbytes = (double)N * (K / 2.0 + (K / 64.0) * 4.0) + K * 2.0 + N * 2.0;
    printf("  {\"rank\": \"4-context\", \"kernel\": \"QmmVecQ4WordSubgroupBF16R2S4W2FastB1\", \"shape\": \"K=4096,N=2048,g64\", "
           "\"grid\": [256,1,1], \"local_x\": 128, \"banks\": %d, \"bytes_per_call\": %.0f, "
           "\"calls_per_tok_40L\": 40, \"med_us\": %.3f, \"p10_us\": %.3f, \"p90_us\": %.3f, "
           "\"med_ticks\": %.1f, \"peak_freq_hz\": %llu, \"peak_pstate\": %d, "
           "\"cycles_per_call\": %.0f, \"cycles_per_tok_40L\": %.0f, \"eff_gbs\": %.1f},\n",
           NB, wbytes, m.med_ns / 1e3, m.p10_ns / 1e3, m.p90_ns / 1e3,
           m.med_ticks, (unsigned long long)m.peak_freq_hz, m.peak_pstate,
           m.cycles_per_call, m.cycles_per_call * 40.0, wbytes / m.med_ns);

    for (int i = 0; i < NB; i++) { free_buf(&w[i]); free_buf(&s[i]); free_buf(&b[i]); }
    free_buf(&x); free_buf(&out);
  }

  // -----------------------------------------------------------------------
  // 5 (context). Qwen4RouterFusedTopkRenormBF16:
  //    K=2048, E=256, top_k=8 (1.0 MiB BF16 weights x 80 = 80 MiB)
  // -----------------------------------------------------------------------
  {
    snprintf(path, sizeof(path), "%s/qwen4_router_fused_topk.spv", spv_dir);
    Pipe pipe = make_pipe(path, 6, 1);
    const int NB = 80;
    Buf x = make_buf(2048 * 2, 0);
    Buf scratch = make_buf(256 * 4, 0);
    Buf inds = make_buf(8 * 4, 0);
    Buf scores = make_buf(8 * 4, 0);
    Buf ticket = make_buf(64 * 4, 0);
    fill_bf16(&x, 2048, 1.0f);
    memset(ticket.ptr, 0, 64 * 4);

    Buf w[80];
    VkDescriptorSet sets[80];
    for (int i = 0; i < NB; i++) {
      w[i] = make_buf(256 * 2048 * 2, 0);
      fill_bf16(&w[i], 256 * 2048, 0.1f);
      const Buf *bs[6] = {&x, &w[i], &scratch, &inds, &scores, &ticket};
      sets[i] = bind_set(&pipe, bs, 6);
    }
    Params p = {0};
    p.count = 1;
    p.matrix_m = 256;
    p.matrix_n = 2048 / 8;
    p.matrix_k = 8;

    Meas m = measure_banked(&pipe, sets, NB, &p, 64, 1, 1, 4, 25);
    float sum_w = 0.0f;
    float *sp = (float *)scores.ptr;
    uint32_t *ip = (uint32_t *)inds.ptr;
    for (int k = 0; k < 8; k++) {
      if (ip[k] >= 256u || !isfinite(sp[k])) {
        fprintf(stderr, "SANITY FAIL router k=%d idx=%u score=%f\n", k, ip[k], sp[k]);
        exit(2);
      }
      sum_w += sp[k];
    }
    if (fabsf(sum_w - 1.0f) > 1e-3f) {
      fprintf(stderr, "SANITY FAIL router softmax sum=%f\n", sum_w);
      exit(2);
    }
    double wbytes = (double)(256 * 2048 * 2 + 2048 * 2);
    printf("  {\"rank\": \"5-context\", \"kernel\": \"Qwen4RouterFusedTopkRenormBF16\", \"shape\": \"K=2048,E=256,top_k=8,bf16\", "
           "\"grid\": [64,1,1], \"local_x\": 128, \"banks\": %d, \"bytes_per_call\": %.0f, "
           "\"calls_per_tok_40L\": 40, \"med_us\": %.3f, \"p10_us\": %.3f, \"p90_us\": %.3f, "
           "\"med_ticks\": %.1f, \"peak_freq_hz\": %llu, \"peak_pstate\": %d, "
           "\"cycles_per_call\": %.0f, \"cycles_per_tok_40L\": %.0f, \"eff_gbs\": %.1f}\n",
           NB, wbytes, m.med_ns / 1e3, m.p10_ns / 1e3, m.p90_ns / 1e3,
           m.med_ticks, (unsigned long long)m.peak_freq_hz, m.peak_pstate,
           m.cycles_per_call, m.cycles_per_call * 40.0, wbytes / m.med_ns);

    for (int i = 0; i < NB; i++) free_buf(&w[i]);
    free_buf(&x); free_buf(&scratch); free_buf(&inds); free_buf(&scores); free_buf(&ticket);
  }

  printf("]}\n");
  vkDestroyQueryPool(dev, qpool, 0);
  vkDestroyDescriptorPool(dev, dpool, 0);
  vkDestroyCommandPool(dev, cpool, 0);
  vkDestroyDevice(dev, 0);
  vkDestroyInstance(inst, 0);
  return 0;
}
