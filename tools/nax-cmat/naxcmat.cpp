// naxcmat - NAX cooperative-matrix bit-correctness proof for M5 (G17C).
//
// Loads a SPIR-V coopmat compute shader, runs one 16x16x16 tile, and
// compares the C output against a CPU reference element-by-element.
//
// Usage: naxcmat <shader.spv> <mode>
//   i8   : SINT8 A,B -> SINT32 C, exact integer compare
//   u8 / u8u / s8u8 / u8s8 : 8-bit mixed-sign variants -> SINT32/UINT32 C
//   bf16 : BF16 A,B (exactly-representable ints) -> F32 C, exact bit compare
//   fp8  : E4M3 A,B (exactly-representable ints) -> F32 C, exact bit compare
//
// Exit 0 = PASS (all 256 elements bit-equal), 1 = FAIL, 2 = setup error.

#include <vulkan/vulkan.h>

/* Fallbacks for Vulkan headers that predate KHR_cooperative_matrix and
 * KHR_shader_bfloat16 (the M5 ships 1.4.x headers; this host does not). */
#ifndef VK_KHR_cooperative_matrix
#define VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "VK_KHR_cooperative_matrix"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR \
   ((VkStructureType)1000506000)
typedef struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
   VkStructureType sType;
   void *pNext;
   VkBool32 cooperativeMatrix;
   VkBool32 cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;
#endif
#ifndef VK_KHR_shader_bfloat16
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR \
   ((VkStructureType)1000341000)
typedef struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
   VkStructureType sType;
   void *pNext;
   VkBool32 shaderBFloat16Type;
   VkBool32 shaderBFloat16DotProduct;
   VkBool32 shaderBFloat16CooperativeMatrix;
} VkPhysicalDeviceShaderBfloat16FeaturesKHR;
#endif
#ifndef VK_EXT_shader_float8
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT \
   ((VkStructureType)1000512000)
typedef struct VkPhysicalDeviceShaderFloat8FeaturesEXT {
   VkStructureType sType;
   void *pNext;
   VkBool32 shaderFloat8;
   VkBool32 shaderFloat8CooperativeMatrix;
   VkBool32 shaderFloat8LinearAlgebra;
   VkBool32 shaderFloat8VectorMatrix;
} VkPhysicalDeviceShaderFloat8FeaturesEXT;
#endif

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>

static uint32_t bf16_bits(int v) {
   float f = (float)v;
   uint32_t u;
   memcpy(&u, &f, 4);
   return (u >> 16) & 0xffff;
}

/* float32 -> e4m3fn (round to nearest even, saturate to +-448).
 * Only used with small-integer inputs here, but kept correct in general. */
static uint8_t f32_to_e4m3(float f) {
   uint32_t u;
   memcpy(&u, &f, 4);
   uint32_t sign = (u >> 31) & 1;
   int exp = ((u >> 23) & 0xff);
   uint32_t mant = u & 0x7fffff;
   if (exp == 0 && mant == 0) return sign << 7;
   if (exp == 255) return (sign << 7) | 0x7f; /* inf/nan -> NaN */
   int e = exp - 127 + 7;
   if (e <= 0) {
      /* subnormal: step 2^-9, i.e. mantissa = round(f * 512) */
      float m = fabsf(f) * 512.0f;
      int mi = (int)(m + 0.5f);
      if (mi > 7) mi = 7;
      return (sign << 7) | (uint8_t)mi;
   }
   if (e > 15) e = 15;
   uint32_t m3 = (mant >> 20) & 7;
   if (mant & 0x80000) { /* round bit */
      m3 += 1;
      if (m3 > 7) { m3 = 0; e += 1; if (e > 15) e = 15; }
   }
   return (sign << 7) | ((e & 0xf) << 3) | (m3 & 7);
}

/* float32 -> e5m2 (round to nearest, e5m2 keeps inf/nan encodings).
 * Only used with small-integer inputs here, but kept correct in general. */
static uint8_t f32_to_e5m2(float f) {
   uint32_t u;
   memcpy(&u, &f, 4);
   uint32_t sign = (u >> 31) & 1;
   int exp = ((u >> 23) & 0xff);
   uint32_t mant = u & 0x7fffff;
   if (exp == 0 && mant == 0) return sign << 7;
   if (exp == 255) return (sign << 7) | (mant ? 0x7f : 0x7c);
   int e = exp - 127 + 15;
   if (e <= 0) {
      /* subnormal: step 2^-16, i.e. mantissa = round(|f| * 65536) */
      float m = fabsf(f) * 65536.0f;
      int mi = (int)(m + 0.5f);
      if (mi > 3) mi = 3;
      return (sign << 7) | (uint8_t)mi;
   }
   if (e > 30) return (sign << 7) | 0x7c; /* overflow -> inf */
   uint32_t m2 = (mant >> 21) & 3;
   if (mant & 0x100000) { /* round bit */
      m2 += 1;
      if (m2 > 3) { m2 = 0; e += 1; if (e > 30) return (sign << 7) | 0x7c; }
   }
   return (sign << 7) | ((e & 0x1f) << 2) | (m2 & 3);
}

/* float32 -> f16 bits (round to nearest even via round bit, inf/nan
 * preserved). Inputs here are small integers, exact in f16. */
static uint16_t f32_to_f16(float f) {
   uint32_t u;
   memcpy(&u, &f, 4);
   uint32_t sign = (u >> 31) & 1;
   int exp = ((u >> 23) & 0xff);
   uint32_t mant = u & 0x7fffff;
   if (exp == 0 && mant == 0) return sign << 15;
   if (exp == 255) return (sign << 15) | (mant ? 0x7e00 : 0x7c00);
   int e = exp - 127 + 15;
   if (e <= 0) {
      /* subnormal: step 2^-24 */
      float m = fabsf(f) * 16777216.0f;
      int mi = (int)(m + 0.5f);
      if (mi > 1023) mi = 1023;
      return (sign << 15) | (uint16_t)mi;
   }
   if (e > 30) return (sign << 15) | 0x7c00;
   uint32_t m10 = (mant >> 13) & 0x3ff;
   if (mant & 0x1000) {
      m10 += 1;
      if (m10 > 1023) { m10 = 0; e += 1; if (e > 30) return (sign << 15) | 0x7c00; }
   }
   return (sign << 15) | ((e & 0x1f) << 10) | (m10 & 0x3ff);
}

static void fail(const char *what, VkResult r) {
   fprintf(stderr, "%s: %d\n", what, r);
   exit(2);
}

#ifndef VK_KHR_cooperative_matrix
typedef struct VkCooperativeMatrixPropertiesKHR {
   VkStructureType sType;
   void *pNext;
   uint32_t MSize, NSize, KSize;
   uint32_t AType, BType, CType, ResultType;
   VkBool32 saturatingAccumulation;
   uint32_t scope; /* VkScopeKHR */
} VkCooperativeMatrixPropertiesKHR;
#endif
typedef VkResult(VKAPI_PTR *PFN_GetCMProps)(
   VkPhysicalDevice, uint32_t *, VkCooperativeMatrixPropertiesKHR *);

static void print_props(VkInstance inst, VkPhysicalDevice pd) {
   auto fn = (PFN_GetCMProps)vkGetInstanceProcAddr(
      inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
   if (!fn) { printf("coopmat props: entry point absent (no KHR_cooperative_matrix)\n"); return; }
   uint32_t n = 0;
   fn(pd, &n, nullptr);
   std::vector<VkCooperativeMatrixPropertiesKHR> p(n);
   for (auto &x : p) x.sType = (VkStructureType)1000506001;
   fn(pd, &n, p.data());
   printf("coopmat props: %u shapes\n", n);
   auto tname = [](uint32_t t) -> const char * {
      static const char *types[] = {"f16","f32","f64","s8","s16","s32","s64","u8","u16","u32","u64"};
      if (t < 11) return types[t];
      if (t == 1000141000u) return "bf16";   /* VK_COMPONENT_TYPE_BFLOAT16_KHR */
      if (t == 1000492000u) return "e4m3";   /* VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT */
      if (t == 1000492001u) return "e5m2";   /* VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT */
      return "?";
   };
   for (auto &x : p) {
      const char *at = tname(x.AType);
      const char *bt = tname(x.BType);
      const char *ct = tname(x.CType);
      const char *rt = tname(x.ResultType);
      printf("  %ux%ux%u %s%s->%s/%s sat=%u scope=%u\n",
             x.MSize, x.NSize, x.KSize, at, bt, ct, rt,
             x.saturatingAccumulation, x.scope);
   }
}

int main(int argc, char **argv) {
   if (argc == 2 && !strcmp(argv[1], "--props")) {
      VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
      app.apiVersion = VK_API_VERSION_1_3;
      VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
      ici.pApplicationInfo = &app;
      VkInstance inst;
      if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) fail("vkCreateInstance", VK_ERROR_UNKNOWN);
      uint32_t nphys = 0;
      vkEnumeratePhysicalDevices(inst, &nphys, nullptr);
      std::vector<VkPhysicalDevice> phys(nphys);
      vkEnumeratePhysicalDevices(inst, &nphys, phys.data());
      for (auto pd : phys) {
         VkPhysicalDeviceProperties props;
         vkGetPhysicalDeviceProperties(pd, &props);
         printf("device: %s\n", props.deviceName);
         print_props(inst, pd);
      }
      return 0;
   }
   if (argc < 3 || argc > 4) {
      fprintf(stderr, "usage: %s <shader.spv> <mode> [ktiles] | --props\n", argv[0]);
      return 2;
   }
   enum Enc { ENC_S8, ENC_U8, ENC_BF16, ENC_E4M3, ENC_E5M2, ENC_F16, ENC_F32 };
   struct Mode { const char *name; Enc aenc, benc; bool c_float; const char *desc; int dim; };
   static const Mode modes[] = {
      {"i8",    ENC_S8,   ENC_S8,   false, "s8s8s32",    16},
      {"u8",    ENC_U8,   ENC_U8,   false, "u8u8s32",    16},
      {"u8u",   ENC_U8,   ENC_U8,   false, "u8u8u32",    16},
      {"s8u8",  ENC_S8,   ENC_U8,   false, "s8u8s32",    16},
      {"u8s8",  ENC_U8,   ENC_S8,   false, "u8s8s32",    16},
      {"bf16",  ENC_BF16, ENC_BF16, true,  "bf16bf16f32", 16},
      {"fp8",   ENC_E4M3, ENC_E4M3, true,  "e4m3e4m3f32", 16},
      {"e5m2",  ENC_E5M2, ENC_E5M2, true,  "e5m2e5m2f32", 16},
      {"f16",   ENC_F16,  ENC_F16,  true,  "f16f16f32",  16},
      {"f32",   ENC_F32,  ENC_F32,  true,  "f32f32f32",  16},
      {"f32x8", ENC_F32,  ENC_F32,  true,  "f32f32f32",  8},
   };
   const Mode *m = nullptr;
   for (auto &x : modes) if (!strcmp(argv[2], x.name)) m = &x;
   int kt = argc > 3 ? atoi(argv[3]) : 1;
   if (kt < 1 || kt > 8) {
      fprintf(stderr, "ktiles must be 1..8 (got %d)\n", kt);
      return 2;
   }
   if (!m) {
      fprintf(stderr, "mode must be one of:");
      for (auto &x : modes) fprintf(stderr, " %s", x.name);
      fprintf(stderr, "\n");
      return 2;
   }
   bool is_bf16 = m->aenc == ENC_BF16;
   bool is_f16 = m->aenc == ENC_F16;
   bool is_fp8 = m->aenc == ENC_E4M3 || m->aenc == ENC_E5M2;

   FILE *f = fopen(argv[1], "rb");
   if (!f) { perror("open spv"); return 2; }
   fseek(f, 0, SEEK_END);
   long spv_len = ftell(f);
   fseek(f, 0, SEEK_SET);
   std::vector<uint32_t> spv(spv_len / 4);
   if (fread(spv.data(), 1, spv_len, f) != (size_t)spv_len) return 2;
   fclose(f);

   VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
   app.apiVersion = VK_API_VERSION_1_3;
   VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
   ici.pApplicationInfo = &app;
   VkInstance inst;
   if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) fail("vkCreateInstance", VK_ERROR_UNKNOWN);

   uint32_t nphys = 0;
   vkEnumeratePhysicalDevices(inst, &nphys, nullptr);
   if (!nphys) fail("no physical devices", VK_ERROR_UNKNOWN);
   std::vector<VkPhysicalDevice> phys(nphys);
   vkEnumeratePhysicalDevices(inst, &nphys, phys.data());
   VkPhysicalDevice pd = phys[0];
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s (api %u.%u.%u, driver %u)\n", props.deviceName,
          VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
          VK_API_VERSION_PATCH(props.apiVersion), props.driverVersion);

   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
   std::vector<VkQueueFamilyProperties> qf(nqf);
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qf.data());
   uint32_t qi = ~0u;
   for (uint32_t i = 0; i < nqf; i++)
      if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
   if (qi == ~0u) fail("no compute queue", VK_ERROR_UNKNOWN);

   VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmat = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
   cmat.cooperativeMatrix = VK_TRUE;
   VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
   f13.pNext = &cmat;
   f13.maintenance4 = VK_TRUE;
   f13.shaderDemoteToHelperInvocation = VK_TRUE;
   VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
   f12.pNext = &f13;
   f12.storageBuffer8BitAccess = VK_TRUE;
   f12.shaderInt8 = VK_TRUE;
   f12.shaderFloat16 = is_f16 ? VK_TRUE : VK_FALSE;
   VkPhysicalDevice16BitStorageFeatures f16s = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
   f16s.storageBuffer16BitAccess = VK_TRUE;
   cmat.pNext = &f16s;
   VkPhysicalDeviceShaderBfloat16FeaturesKHR fbf16 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
   fbf16.shaderBFloat16Type = VK_TRUE;
   if (is_bf16) { f16s.pNext = &fbf16; }
   VkPhysicalDeviceShaderFloat8FeaturesEXT ffp8 = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
   ffp8.shaderFloat8 = VK_TRUE;
   ffp8.shaderFloat8CooperativeMatrix = VK_TRUE;
   if (is_fp8) { f16s.pNext = &ffp8; }

   const char *dev_exts[] = {
      VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
      is_fp8 ? "VK_EXT_shader_float8" : "VK_KHR_shader_bfloat16",
   };
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
   qci.queueFamilyIndex = qi;
   qci.queueCount = 1;
   qci.pQueuePriorities = &prio;
   VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
   dci.pNext = &f12;
   dci.queueCreateInfoCount = 1;
   dci.pQueueCreateInfos = &qci;
   dci.enabledExtensionCount = (is_bf16 || is_fp8) ? 2 : 1;
   dci.ppEnabledExtensionNames = dev_exts;
   VkDevice dev;
   VkResult r = vkCreateDevice(pd, &dci, nullptr, &dev);
   if (r != VK_SUCCESS) fail("vkCreateDevice", r);

   VkQueue q;
   vkGetDeviceQueue(dev, qi, 0, &q);

   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   uint32_t memtype = ~0u;
   VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((mp.memoryTypes[i].propertyFlags & want) == want) { memtype = i; break; }
   if (memtype == ~0u) fail("no host-visible coherent memory", VK_ERROR_UNKNOWN);

   const int dim = m->dim;
   VkDeviceSize esz =
      (is_bf16 || is_f16) ? 2 : (m->aenc == ENC_F32 ? 4 : 1);
   VkDeviceSize ab_bytes = (VkDeviceSize)dim * dim * kt * esz,
                c_bytes = (VkDeviceSize)dim * dim * 4;
   VkBuffer bufs[3];
   VkDeviceMemory mems[3];
   VkDeviceSize sizes[3] = {ab_bytes, ab_bytes, c_bytes};
   for (int i = 0; i < 3; i++) {
      VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bci.size = sizes[i];
      bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      if ((r = vkCreateBuffer(dev, &bci, nullptr, &bufs[i])) != VK_SUCCESS) fail("vkCreateBuffer", r);
      VkMemoryRequirements mr;
      vkGetBufferMemoryRequirements(dev, bufs[i], &mr);
      VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      mai.allocationSize = mr.size;
      mai.memoryTypeIndex = memtype;
      if ((r = vkAllocateMemory(dev, &mai, nullptr, &mems[i])) != VK_SUCCESS) fail("vkAllocateMemory", r);
      vkBindBufferMemory(dev, bufs[i], mems[i], 0);
   }

   // Deterministic inputs: small ints, exactly representable in every mode.
   // For the 8-bit integer modes the reference runs on the *encoded* bytes,
   // so u8 rows see the wrapped values exactly as the hardware does.
   const int ab_elems = dim * dim * kt, kdim = dim * kt;
   std::vector<int> a(ab_elems), b(ab_elems);
   for (int i = 0; i < ab_elems; i++) {
      a[i] = ((i * 7 + 3) % 11) - 5;
      b[i] = ((i * 5 + 1) % 13) - 6;
   }
   std::vector<uint8_t> ea8(ab_elems), eb8(ab_elems);
   uint32_t ref_bits[256];
   if (m->c_float) {
      int ref[256];
      for (int row = 0; row < dim; row++)
         for (int col = 0; col < dim; col++) {
            int acc = 0;
            for (int k = 0; k < kdim; k++)
               acc += a[row * kdim + k] * b[col * kdim + k]; /* B col-major */
            ref[row * dim + col] = acc;
         }
      for (int i = 0; i < dim * dim; i++) {
         float f = (float)ref[i];
         memcpy(&ref_bits[i], &f, 4);
      }
   } else {
      for (int i = 0; i < ab_elems; i++) { ea8[i] = (uint8_t)a[i]; eb8[i] = (uint8_t)b[i]; }
      for (int row = 0; row < dim; row++)
         for (int col = 0; col < dim; col++) {
            int64_t acc = 0;
            for (int k = 0; k < kdim; k++) {
               uint8_t xa = ea8[row * kdim + k], xb = eb8[col * kdim + k];
               int64_t va = m->aenc == ENC_S8 ? (int64_t)(int8_t)xa : (int64_t)xa;
               int64_t vb = m->benc == ENC_S8 ? (int64_t)(int8_t)xb : (int64_t)xb;
               acc += va * vb;
            }
            ref_bits[row * dim + col] = (uint32_t)acc;
         }
   }

   void *pa, *pb;
   vkMapMemory(dev, mems[0], 0, ab_bytes, 0, &pa);
   vkMapMemory(dev, mems[1], 0, ab_bytes, 0, &pb);
   if (is_fp8) {
      auto enc = m->aenc == ENC_E5M2 ? f32_to_e5m2 : f32_to_e4m3;
      for (int i = 0; i < ab_elems; i++) { ((uint8_t *)pa)[i] = enc((float)a[i]); ((uint8_t *)pb)[i] = enc((float)b[i]); }
   } else if (is_bf16) {
      for (int i = 0; i < ab_elems; i++) { ((uint16_t *)pa)[i] = (uint16_t)bf16_bits(a[i]); ((uint16_t *)pb)[i] = (uint16_t)bf16_bits(b[i]); }
   } else if (is_f16) {
      for (int i = 0; i < ab_elems; i++) { ((uint16_t *)pa)[i] = f32_to_f16((float)a[i]); ((uint16_t *)pb)[i] = f32_to_f16((float)b[i]); }
   } else if (m->aenc == ENC_F32) {
      for (int i = 0; i < ab_elems; i++) { float fa = (float)a[i], fb = (float)b[i]; memcpy((char *)pa + i * 4, &fa, 4); memcpy((char *)pb + i * 4, &fb, 4); }
   } else {
      memcpy(pa, ea8.data(), ab_elems); memcpy(pb, eb8.data(), ab_elems);
   }
   vkUnmapMemory(dev, mems[0]);
   vkUnmapMemory(dev, mems[1]);

   VkShaderModuleCreateInfo sci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
   sci.codeSize = spv_len;
   sci.pCode = spv.data();
   VkShaderModule sm;
   if ((r = vkCreateShaderModule(dev, &sci, nullptr, &sm)) != VK_SUCCESS) fail("vkCreateShaderModule", r);

   VkDescriptorSetLayoutBinding binds[3];
   for (int i = 0; i < 3; i++) {
      binds[i].binding = i;
      binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      binds[i].descriptorCount = 1;
      binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      binds[i].pImmutableSamplers = nullptr;
   }
   VkDescriptorSetLayoutCreateInfo dlci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
   dlci.bindingCount = 3;
   dlci.pBindings = binds;
   VkDescriptorSetLayout dsl;
   if ((r = vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl)) != VK_SUCCESS) fail("vkCreateDescriptorSetLayout", r);

   VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
   plci.setLayoutCount = 1;
   plci.pSetLayouts = &dsl;
   VkPipelineLayout pl;
   if ((r = vkCreatePipelineLayout(dev, &plci, nullptr, &pl)) != VK_SUCCESS) fail("vkCreatePipelineLayout", r);

   VkComputePipelineCreateInfo cpci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
   cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
   cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
   cpci.stage.module = sm;
   cpci.stage.pName = "main";
   cpci.layout = pl;
   VkPipeline pipe;
   if ((r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe)) != VK_SUCCESS)
      fail("vkCreateComputePipelines", r);

   VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
   VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
   dpci.maxSets = 1;
   dpci.poolSizeCount = 1;
   dpci.pPoolSizes = &ps;
   VkDescriptorPool dp;
   if ((r = vkCreateDescriptorPool(dev, &dpci, nullptr, &dp)) != VK_SUCCESS) fail("vkCreateDescriptorPool", r);
   VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
   dsai.descriptorPool = dp;
   dsai.descriptorSetCount = 1;
   dsai.pSetLayouts = &dsl;
   VkDescriptorSet ds;
   if ((r = vkAllocateDescriptorSets(dev, &dsai, &ds)) != VK_SUCCESS) fail("vkAllocateDescriptorSets", r);
   VkDescriptorBufferInfo bi[3];
   VkWriteDescriptorSet wr[3];
   for (int i = 0; i < 3; i++) {
      bi[i] = {bufs[i], 0, sizes[i]};
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      wr[i].dstSet = ds;
      wr[i].dstBinding = i;
      wr[i].descriptorCount = 1;
      wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      wr[i].pBufferInfo = &bi[i];
   }
   vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);

   VkCommandPoolCreateInfo cpci2 = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   cpci2.queueFamilyIndex = qi;
   VkCommandPool cp;
   if ((r = vkCreateCommandPool(dev, &cpci2, nullptr, &cp)) != VK_SUCCESS) fail("vkCreateCommandPool", r);
   VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
   cbai.commandPool = cp;
   cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cbai.commandBufferCount = 1;
   VkCommandBuffer cb;
   if ((r = vkAllocateCommandBuffers(dev, &cbai, &cb)) != VK_SUCCESS) fail("vkAllocateCommandBuffers", r);
   VkCommandBufferBeginInfo bbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   vkBeginCommandBuffer(cb, &bbi);
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
   vkCmdDispatch(cb, 1, 1, 1);
   vkEndCommandBuffer(cb);
   VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
   si.commandBufferCount = 1;
   si.pCommandBuffers = &cb;
   if ((r = vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)) != VK_SUCCESS) fail("vkQueueSubmit", r);
   if ((r = vkQueueWaitIdle(q)) != VK_SUCCESS) fail("vkQueueWaitIdle", r);

   uint32_t *out;
   vkMapMemory(dev, mems[2], 0, c_bytes, 0, (void **)&out);
   int bad = 0;
   for (int i = 0; i < dim * dim; i++) {
      uint32_t want = ref_bits[i];
      if (out[i] != want) {
         if (bad < 8) {
            if (m->c_float) {
               float g, w;
               memcpy(&g, &out[i], 4);
               memcpy(&w, &want, 4);
               printf("mismatch c[%d] (%d,%d): got %g (0x%08x) want %g (0x%08x)\n",
                      i, i / dim, i % dim, g, out[i], w, want);
            } else {
               printf("mismatch c[%d] (%d,%d): got %d want %d\n",
                      i, i / dim, i % dim, (int32_t)out[i], (int32_t)want);
            }
         }
         bad++;
      }
   }
   vkUnmapMemory(dev, mems[2]);

   if (bad) {
      printf("FAIL %s: %d/%d elements differ\n", argv[2], bad, dim * dim);
      return 1;
   }
   printf("PASS %s: %dx%dx%d %s bit-exact vs CPU (%d/%d)\n", argv[2],
          dim, dim, kdim, m->desc, dim * dim, dim * dim);
   return 0;
}
