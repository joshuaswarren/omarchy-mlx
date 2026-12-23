# RADV GFX1201 16x16x16 WMMA Admission for Sorted-Expert MoE (`GatherQmmTile*Coopmat16*`) and FP16 Dense QMM (`QmmPrefillCoopmat16NaxF16`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured wheel:** `mlx-omarchy 0.32.4.dev202612131508+8a14b65` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:ceb092073f699f15`), built from the same `GatherQmm` / `QmmPrefillCoopmat16NaxF16` shaders and dispatch logic.
- **Env-proxy methodology disclosure:** Because `MLX_OMARCHY_QMM_NAX_F16=0/1` and `MLX_OMARCHY_GATHER_QMM_COOPMAT16=0/1` select the exact same `QmmPrefillCoopmat16NaxF16` and `GatherQmmTile*Coopmat16*` kernels at every measured shape (`M >= 16`, `index_count >= max(64, 8 * tile_experts)`), all live timing, dispatch trace, and float64 parity measurements were collected via env-proxied A/B (`=0` vs `=1`) on the `8a14b65` wheel without rebuilding a separate wheel for the two 1-line `device.h` default predicates. Note that explicit `=1` also lowers the entry floors (`nax_min_m` `16 -> 8`, `coopmat16_rows_ok` `max(64, 8*E) -> 16`), which were not exercised by the measured shapes (`M >= 64` for dense QMM, `rows = 256` with `E = 8` (`256 >= 64`) for op parity, `rows = 2048` with `E = 32` (`2048 >= 256`) for op timing, and `index_count = 2048/8192` with `E = 60` (`>= 480`) for `Qwen1.5-MoE` `pf512`/`pf2048`; decode `T=1` has `m=1` and `index_count=4`, staying below both thresholds).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Admit `RADV GFX1201` in `omarchy::gather_qmm_tile_coopmat16_default_part` and `omarchy::qmm_prefill_nax_f16_default_part` (`overlay/mlx/backend/omarchy/device.h`). No shader edits, no `primitives.cpp` edits, and explicit `=0`/`=1` env overrides remain intact.

## 1. Op-Level Float64 Parity & Dispatch Kernel Trace (RX 9070)

All 14 cases (`4` dense FP16 QMM + `10` sorted-expert MoE `GatherQmm` with `x=(256, 1, 512)`, `E=8`, `N=256`) dispatched the target 16x16x16 WMMA kernels and matched a float64 dequantized reference:

| Case | Dispatched Kernel ID & Name | `max_abs` vs float64 |
|---|---|---:|
| `QMM_F16 q4 g32` (`M=128, K=512, N=256`) | `988` (`QmmPrefillCoopmat16NaxF16`) | `0.000061` |
| `QMM_F16 q4 g64` (`M=128, K=512, N=256`) | `988` (`QmmPrefillCoopmat16NaxF16`) | `0.000061` |
| `QMM_F16 q4 g128` (`M=128, K=512, N=256`) | `988` (`QmmPrefillCoopmat16NaxF16`) | `0.000061` |
| `QMM_F16 q8 g64` (`M=128, K=512, N=256`) | `988` (`QmmPrefillCoopmat16NaxF16`) | `0.000097` |
| `GatherQmm affine Q4 bf16` | `951` (`GatherQmmTileAffineCoopmat16BF16`) | `0.000488` |
| `GatherQmm affine Q4 f16` | `987` (`GatherQmmTileAffineCoopmat16F16`) | `0.000061` |
| `GatherQmm affine Q8 bf16` | `951` (`GatherQmmTileAffineCoopmat16BF16`) | `0.000488` |
| `GatherQmm affine Q8 f16` | `987` (`GatherQmmTileAffineCoopmat16F16`) | `0.000061` |
| `GatherQmm nvfp4 bf16` | `1021` (`GatherQmmTileNvfp4Coopmat16V2M128K32BF16`) | `0.000488` |
| `GatherQmm nvfp4 f16` | `986` (`GatherQmmTileFpCoopmat16F16`) | `0.000061` |
| `GatherQmm mxfp4 bf16` | `1022` (`GatherQmmTileMxfp4Coopmat16V2M128K32BF16`) | `0.000811` |
| `GatherQmm mxfp4 f16` | `986` (`GatherQmmTileFpCoopmat16F16`) | `0.000061` |
| `GatherQmm mxfp8 bf16` | `1023` (`GatherQmmTileMxfp8Coopmat16V2M128K32BF16`) | `0.000488` |
| `GatherQmm mxfp8 f16` | `986` (`GatherQmmTileFpCoopmat16F16`) | `0.000061` |

## 2. Op-Level Speedups (RX 9070)

### 2a. `GatherQmmTile*Coopmat16*` (`E=32`, `rows=2048` = 64 rows/expert, `K=2048`, `N=1408`, 5-iter mean after 2 warmups)

| Format | Dtype | `=0` (ms) | `=1` (ms) | Speedup |
|---|---|---:|---:|---:|
| `affine Q4` | `bf16` | `4.798` | `1.602` | **2.995x (+199.5%)** |
| `affine Q4` | `f16` | `4.631` | `1.271` | **3.644x (+264.4%)** |
| `affine Q8` | `bf16` | `188.912` | `1.635` | **115.543x (+11,454.3%)** |
| `affine Q8` | `f16` | `191.733` | `1.427` | **134.361x (+13,336.1%)** |
| `mxfp4` | `bf16` | `4.201` | `0.576` | **7.293x (+629.3%)** |
| `mxfp4` | `f16` | `4.542` | `1.417` | **3.205x (+220.5%)** |
| `mxfp8` | `bf16` | `4.652` | `0.610` | **7.626x (+662.6%)** |
| `mxfp8` | `f16` | `4.538` | `1.508` | **3.009x (+200.9%)** |
| `nvfp4` | `bf16` | `3.067` | `0.650` | **4.718x (+371.8%)** |
| `nvfp4` | `f16` | `4.636` | `1.432` | **3.237x (+223.7%)** |

### 2b. `QmmPrefillCoopmat16NaxF16` (`K=2048`, `N=4096`, 8-iter mean after 2 warmups)

| Format | `M` | `=0` (ms) | `=1` (ms) | Speedup |
|---|---:|---:|---:|---:|
| `q4 g32` | `64` | `0.963` | `0.408` | **2.360x (+136.0%)** |
| `q4 g32` | `512` | `5.259` | `0.672` | **7.826x (+682.6%)** |
| `q4 g32` | `2048` | `16.256` | `1.888` | **8.610x (+761.0%)** |
| `q4 g64` | `64` | `0.618` | `0.392` | **1.577x (+57.7%)** |
| `q4 g64` | `512` | `1.330` | `0.670` | **1.985x (+98.5%)** |
| `q4 g64` | `2048` | `4.654` | `1.872` | **2.486x (+148.6%)** |
| `q4 g128` | `64` | `0.688` | `0.337` | **2.042x (+104.2%)** |
| `q4 g128` | `512` | `3.662` | `0.664` | **5.515x (+451.5%)** |
| `q4 g128` | `2048` | `12.259` | `1.861` | **6.587x (+558.7%)** |
| `q8 g64` | `64` | `0.615` | `0.382` | **1.610x (+61.0%)** |
| `q8 g64` | `512` | `3.266` | `0.672` | **4.860x (+386.0%)** |
| `q8 g64` | `2048` | `13.169` | `1.980` | **6.651x (+565.1%)** |

## 3. End-to-End `Qwen1.5-MoE-A2.7B-Chat-4bit` (`FP16`) Dispatch Diff & 4-Pair Interleaved ABBA

### 3a. Exact Dispatch Kernel Count Diff (`pf512`)
- `OFF` → `QMM_NAX_F16=1`: `193 × k=434` (`QmmPrefillFmaF16`) + `24 × k=413` (`QmmTileRbF16`) → `217 × k=988` (`QmmPrefillCoopmat16NaxF16`).
- `OFF` → `GATHER_QMM_COOPMAT16=1`: `24 × k=992` (`GatherQmmQ4W2R4S8F16`) → `24 × k=987` (`GatherQmmTileAffineCoopmat16F16`).
- `BOTH ON`: both replacements apply simultaneously with zero extra dispatches.

### 3b. 4-Pair Interleaved ABBA (`A, B, B, A, A, B, B, A`, fresh subprocess + 300ms BF16 GEMM clock anchor per leg, 16-token greedy SHA256 digest)

- **`pf512`** (`A`: both `=0`, `B`: both `=1`):
  - `A` legs: `690.65, 669.06, 667.28, 670.48 tok/s` → median **`669.77 tok/s`** (`max = 690.65`)
  - `B` legs: `814.10, 784.18, 842.77, 795.99 tok/s` → median **`805.05 tok/s`** (`min = 784.18`)
  - **Result:** **`1.202x` (+20.20%)**, **4/4 unanimous pairs**, zero overlap (`784.18 > 690.65`), 8/8 identical greedy digest `d9db96921d51a452`.
- **`pf2048`** (`A`: both `=0`, `B`: both `=1`):
  - `A` legs: `971.79, 975.53, 975.75, 972.41 tok/s` → median **`973.97 tok/s`** (`max = 975.75`)
  - `B` legs: `1392.46, 1398.75, 1358.65, 1343.35 tok/s` → median **`1375.56 tok/s`** (`min = 1343.35`)
  - **Result:** **`1.412x` (+41.23%)**, **4/4 unanimous pairs**, zero overlap (`1343.35 > 975.75`), 8/8 identical greedy digest `cb656ed67c21d3ca`.

## 4. Falsified Companion NAX Coopmat16 Arms (Omitted From Admission)

Screened on the same RX 9070 / `8a14b65` wheel and intentionally left OFF for `RADV GFX1201`:
- `MLX_OMARCHY_SDPA_FLASH_NAX_F16=1`: `-7.3%` on `Qwen1.5-MoE pf512` (`707.4 -> 655.5 tok/s`, 1-subgroup 32-lane NAX flash loses to existing route on wave64 RADV).
- `MLX_OMARCHY_SDPA_FLASH_NAX_BF16=1`: `-2.0%` on `Qwen3.8-9B pf512` (`1241.0 -> 1215.6`), `-7.1%` on `Qwen3.8-9B pf2048` (`2181.9 -> 2026.6`), `-32.6%` on `Qwen3-4B pf2048` (`3721.5 -> 2507.4`).
- `MLX_OMARCHY_MATMUL_NAX_F16=1`: `-1.7%` on `Qwen1.5-MoE pf512` (`707.4 -> 695.6`).
- `MLX_OMARCHY_MATMUL_NAX_BF16=1`: `-2.4%` on `Qwen3.8-9B pf512` (`1241.0 -> 1211.2`), `+0.4%` (noise) on `Qwen3.8-9B pf2048` (`2181.9 -> 2190.3`).

## 5. Live Exact-Diff C++ Test Verification (Built on top of `d23b975`)

- **Live RX 9070 (`RADV GFX1201`, unset env / default-ON) `omarchy_matmul_family_tests`:**
  - Command: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json omarchy_matmul_family_tests --test-case="*gather_qmm_tile_coopmat16*,*GatherQmmTile*Coopmat16*,*QmmPrefillCoopmat16NaxF16*"`
  - Result: **4/4 test cases passed, 160/160 assertions passed, 0 failed** (also caught and fixed two latent `Shape{rows, 1, 1, k}` -> `Shape{rows, 1, k}` broadcasting bugs in the two F16 `GatherQmmTile*Coopmat16F16` test cases).
- **Live Apple M2 Max (`G14C B1`, kernel `7.3.0-6-1-egpu-ARCH`, `libvulkan_asahi.so` sha256 `d85408e6e7fbcb6a...`) `omarchy_sdpa_decode_fused_tests --test-case="*kvarn k4v2*"`:**
  - Result: **1/1 test case passed, 9,252/9,252 assertions passed, 0 failed** (`device.h` sha256 `a18b3ff0bab2f5aa...`, binary sha256 `2ad9f9aebf037e4a...`); refreshed `receipts/2026-12-13-g14c-kvarn-k4v2-sdpa-parity.json`.
