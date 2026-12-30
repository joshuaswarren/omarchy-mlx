# Vulkan `quantize.comp` Cooperative Coalesced Optimization — ABBA Receipt

- **Base commit**: `f189d6b72f` (`origin/main`)
- **Shader**: `overlay/mlx/backend/omarchy/shaders/quantize.comp` (all 6 variants: `quantize_{f32,f16,bf16}`, `quantize_fp_{f32,f16,bf16}`)
- **Harness**: `tools/quantize_abba.cpp`
- **Protocol**: `DEVICE_LOCAL` VRAM buffers, GPU hardware timestamps (`VK_QUERY_TYPE_TIMESTAMP`), clock-stabilization warmup + 3 per-case warmups, 9 matched ABBA rounds per case (18 samples/arm), bit-exact pre-check before timing, distinct SHA-256 proven for all 6 base/head SPIR-V pairs.

## Build & Run Commands

```bash
# Compile base and head SPIR-V (both glslc and glslangValidator validated via spirv-val)
glslc -O --target-env=vulkan1.3 [flags] quantize.comp -o <variant>.spv
glslangValidator -V -Os --target-env vulkan1.3 [flags] quantize.comp -o <variant>.spv
spirv-val --target-env vulkan1.3 <variant>.spv

# Build and run standalone harness
g++ -O2 -std=c++20 -Wall -Wextra -Werror tools/quantize_abba.cpp -lvulkan -o quantize_abba
./quantize_abba --base-dir spv_base --head-dir spv_new --device "<GPU>" --mode both --rounds 9 --json abba.json
./quantize_abba --base-dir spv_base --head-dir spv_glslang --device "<GPU>" --mode parity
```

## Provenance (SPIR-V SHA-256 prefixes, `glslc -O --target-env=vulkan1.3`)

| Variant | Base SHA-256 | Head SHA-256 |
|---|---|---|
| `quantize_f32` | `fe1183c5a271` | `9219a1f1f841` |
| `quantize_f16` | `c8b7de3b6b7b` | `92a48ca81494` |
| `quantize_bf16` | `c8ec3a4e94a6` | `0be3d3d67727` |
| `quantize_fp_f32` | `dcc8d886ef8c` | `6d5c0bcd4af8` |
| `quantize_fp_f16` | `7eee2e4ddac4` | `e77640980748` |
| `quantize_fp_bf16` | `b0571ef88e25` | `81a4236de909` |

## Bit-Exact Parity (5,328 / 5,328 cases passed, 0-ULP byte-identical)

888 cases per compiler (`glslc` and `glslangValidator`) × 3 Vulkan devices = 5,328 cases covering all 6 shader variants, affine `bits in {2,3,4,5,6,8}`, `group_size in {16,32,64,128,256}`, `FP_MODE` (`mxfp4`, `nvfp4` with/without global scale, `mxfp8`), non-zero/unaligned buffer offsets, pre-poisoned outputs, edge counts (`1..273`), and adversarial inputs (zeros, all-negative, all-positive, constants, exact FP4 thresholds, affine halfway ties, subnormals, `±Inf`, `NaN`):

- **NVIDIA GeForce RTX 3090** (Linux x86_64, kernel `6.8.0-155-generic`, NVIDIA `595.112.07`, Vulkan `1.4.329`, `subgroupSize=32`): 888/888 `glslc` + 888/888 `glslangValidator`
- **Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)** (Linux aarch64, kernel `7.3.0-6-2-egpu-ARCH`, Mesa `26.3.1-arch1.3` ANV, Vulkan `1.4.363`, `subgroupSize=32`): 888/888 `glslc` + 888/888 `glslangValidator`
- **`llvmpipe`** (Linux x86_64, Mesa `22.3.6`, Vulkan `1.3.230`, `subgroupSize=8`): 888/888 `glslc` + 888/888 `glslangValidator`

## Matched ABBA Results

### 1. NVIDIA GeForce RTX 3090 (`rtx3090-abba.json`)

Quiescent GPU check: pre `0% util, 1725 MHz core, 9501 MHz mem, 57°C`; post `1% util, 1725 MHz core, 9501 MHz mem, 62°C`. GPU kernel time per quantization dispatch (not end-to-end model throughput):

| Case | Mode / Quant | Groups | Base (µs) | Head (µs) | Median Ratio | Pair-Geo | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `kv_decode_q4_g64_bf16_16g` | Affine Q4 / G64 BF16 | 16 | 13.86 | 3.30 | **4.201×** | **4.200×** | PASS |
| `kv_batch_q4_g64_bf16_512g` | Affine Q4 / G64 BF16 | 512 | 21.82 | 15.10 | **1.446×** | **1.445×** | PASS |
| `kv_prefill_q4_g64_bf16_32kg` | Affine Q4 / G64 BF16 | 32,768 | 39.52 | 18.24 | **2.166×** | **2.167×** | PASS |
| `kv_prefill_q8_g64_bf16_32kg` | Affine Q8 / G64 BF16 | 32,768 | 41.89 | 21.20 | **1.976×** | **1.976×** | PASS |
| `kv_prefill_q4_g32_bf16_64kg` | Affine Q4 / G32 BF16 | 65,536 | 24.51 | 15.15 | **1.618×** | **1.618×** | PASS |
| `weight_4k4k_q4_g64_bf16` | Affine Q4 / G64 BF16 | 262,144 | 637.04 | 74.94 | **8.501×** | **8.505×** | PASS |
| `weight_4k4k_q4_g64_f16` | Affine Q4 / G64 F16 | 262,144 | 628.53 | 62.08 | **10.124×** | **10.111×** | PASS |
| `weight_4k4k_q4_g64_f32` | Affine Q4 / G64 F32 | 262,144 | 1206.98 | 102.91 | **11.728×** | **11.755×** | PASS |
| `weight_4k4k_q4_g128_bf16` | Affine Q4 / G128 BF16 | 131,072 | 1175.63 | 78.04 | **15.064×** | **15.069×** | PASS |
| `weight_4k4k_q8_g64_bf16` | Affine Q8 / G64 BF16 | 262,144 | 816.85 | 77.58 | **10.529×** | **10.546×** | PASS |
| `weight_4k4k_q2_g64_bf16` | Affine Q2 / G64 BF16 | 262,144 | 575.14 | 72.47 | **7.936×** | **7.976×** | PASS |
| `weight_4k4k_q3_g64_bf16` | Affine Q3 / G64 BF16 | 262,144 | 594.88 | 74.76 | **7.957×** | **7.940×** | PASS |
| `weight_4k4k_q5_g64_bf16` | Affine Q5 / G64 BF16 | 262,144 | 628.42 | 81.44 | **7.717×** | **7.716×** | PASS |
| `weight_4k4k_q6_g64_bf16` | Affine Q6 / G64 BF16 | 262,144 | 862.01 | 78.47 | **10.985×** | **10.978×** | PASS |
| `fp_mxfp4_g32_bf16_128g` | MXFP4 / G32 BF16 | 128 | 10.40 | 4.80 | **2.168×** | **2.167×** | PASS |
| `fp_mxfp4_g32_bf16_128kg` | MXFP4 / G32 BF16 | 131,072 | 38.86 | 21.53 | **1.805×** | **1.805×** | PASS |
| `fp_nvfp4_g16_bf16_256kg` | NVFP4 / G16 BF16 | 262,144 | 25.89 | 19.16 | **1.351×** | **1.351×** | PASS |
| `fp_mxfp8_g32_bf16_128kg` | MXFP8 / G32 BF16 | 131,072 | 40.08 | 17.53 | **2.287×** | **2.288×** | PASS |
| `fp_mxfp4_g32_f16_128kg` | MXFP4 / G32 F16 | 131,072 | 38.83 | 21.54 | **1.803×** | **1.804×** | PASS |

### 2. Intel(R) Arc(tm) Pro B60 Graphics (BMG G21, `b60-abba.json`)

Mesa `26.3.1-arch1.3` ANV, Vulkan `1.4.363`, `timestampPeriod=52.0833 ns`. Raw JSON preserves all 18 samples per arm:

| Case | Mode / Quant | Groups | Base (µs) | Head (µs) | Median Ratio | Pair-Geo | Parity |
|---|---|---:|---:|---:|---:|---:|:---:|
| `kv_decode_q4_g64_bf16_16g` | Affine Q4 / G64 BF16 | 16 | 26.63 | 13.29 | **2.003×** | **2.006×** | PASS |
| `kv_batch_q4_g64_bf16_512g` | Affine Q4 / G64 BF16 | 512 | 31.93 | 33.35 | 0.958× | 0.956× | PASS |
| `kv_prefill_q4_g64_bf16_32kg` | Affine Q4 / G64 BF16 | 32,768 | 54.72 | 72.93 | 0.750× | 0.751× | PASS |
| `kv_prefill_q8_g64_bf16_32kg` | Affine Q8 / G64 BF16 | 32,768 | 62.90 | 76.81 | 0.819× | 0.826× | PASS |
| `kv_prefill_q4_g32_bf16_64kg` | Affine Q4 / G32 BF16 | 65,536 | 51.79 | 70.16 | 0.738× | 1.402× | PASS |
| `weight_4k4k_q4_g64_bf16` | Affine Q4 / G64 BF16 | 262,144 | 318.78 | 295.69 | **1.078×** | **1.084×** | PASS |
| `weight_4k4k_q4_g64_f16` | Affine Q4 / G64 F16 | 262,144 | 309.91 | 273.47 | **1.133×** | **1.125×** | PASS |
| `weight_4k4k_q4_g64_f32` | Affine Q4 / G64 F32 | 262,144 | 837.78 | 277.10 | **3.023×** | **3.016×** | PASS |
| `weight_4k4k_q4_g128_bf16` | Affine Q4 / G128 BF16 | 131,072 | 891.10 | 317.60 | **2.806×** | **2.793×** | PASS |
| `weight_4k4k_q8_g64_bf16` | Affine Q8 / G64 BF16 | 262,144 | 353.23 | 311.64 | **1.133×** | **1.127×** | PASS |
| `weight_4k4k_q2_g64_bf16` | Affine Q2 / G64 BF16 | 262,144 | 299.98 | 296.67 | **1.011×** | **1.011×** | PASS |
| `weight_4k4k_q3_g64_bf16` | Affine Q3 / G64 BF16 | 262,144 | 370.71 | 302.13 | **1.227×** | **1.227×** | PASS |
| `weight_4k4k_q5_g64_bf16` | Affine Q5 / G64 BF16 | 262,144 | 707.91 | 316.95 | **2.234×** | **2.217×** | PASS |
| `weight_4k4k_q6_g64_bf16` | Affine Q6 / G64 BF16 | 262,144 | 921.57 | 314.61 | **2.929×** | **2.923×** | PASS |
| `fp_mxfp4_g32_bf16_128g` | MXFP4 / G32 BF16 | 128 | 16.87 | 13.63 | **1.237×** | **1.234×** | PASS |
| `fp_mxfp4_g32_bf16_128kg` | MXFP4 / G32 BF16 | 131,072 | 74.33 | 84.98 | 0.875× | 0.870× | PASS |
| `fp_nvfp4_g16_bf16_256kg` | NVFP4 / G16 BF16 | 262,144 | 68.51 | 65.90 | **1.039×** | **1.042×** | PASS |
| `fp_mxfp8_g32_bf16_128kg` | MXFP8 / G32 BF16 | 131,072 | 70.83 | 72.16 | 0.982× | 0.987× | PASS |
| `fp_mxfp4_g32_f16_128kg` | MXFP4 / G32 F16 | 131,072 | 71.07 | 81.30 | 0.874× | 0.875× | PASS |
