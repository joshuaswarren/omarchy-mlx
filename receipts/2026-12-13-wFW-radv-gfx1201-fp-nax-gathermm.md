# RADV GFX1201 16x16x16 WMMA Admission for Dense FP QMM (`QmmPrefillFpCoopmat16Nax{BF16,F16}`) and Dense MoE `GatherMM` (`GatherMmTileCoopmat16{BF16,F16}`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured wheel (env-proxied 4-pair ABBA & op parity):** `mlx-omarchy 0.32.4.dev202612131632+f7a2b71` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:82cc842b267ebfbe`).
- **Env-proxy disclosure:** All 4-pair ABBA timings and Python op-level float64 parity traces were collected on wheel `+f7a2b71` via explicit `=0` vs `=1` overrides (`MLX_OMARCHY_QMM_FP_NAX_BF16`, `MLX_OMARCHY_QMM_FP_NAX_F16`, `MLX_OMARCHY_GATHER_MM_COOPMAT16`) at shapes above the default-ON floors (`M >= 64 >= 16` for dense FP QMM; `rows >= 512 >= max(64, 8 * E = 256)` for `GatherMM`). Exact-diff default-ON (unset env) behavior was additionally verified live on RX 9070 via compiled C++ `omarchy_matmul_family_tests` (4/4 cases, 146/146 assertions PASS).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Admit `RADV GFX1201` in `qmm_prefill_fp_nax_bf16_default_part`, `qmm_prefill_fp_nax_f16_default_part`, and `gather_mm_tile_coopmat16_default_part` (`overlay/mlx/backend/omarchy/device.h`). Zero shader or `primitives.cpp` edits; explicit `=0`/`=1` overrides preserved.

## 1. Op-Level Float64 Parity & Dispatch Kernel Trace (RX 9070)

All 8 routes dispatched the exact 16x16x16 WMMA kernels and matched a float64 dequantized reference:

| Case | Dispatched Kernel ID & Name | `max_abs` vs float64 | `rel_l2` |
|---|---|---:|---:|
| `FPQMM nvfp4 bf16` (`M=128, K=512, N=256`) | `929` (`QmmPrefillFpCoopmat16NaxBF16`) | `0.000488` | `0.001663` |
| `FPQMM mxfp4 bf16` (`M=128, K=512, N=256`) | `929` (`QmmPrefillFpCoopmat16NaxBF16`) | `0.000488` | `0.001665` |
| `FPQMM mxfp8 bf16` (`M=128, K=512, N=256`) | `929` (`QmmPrefillFpCoopmat16NaxBF16`) | `0.000580` | `0.001654` |
| `FPQMM nvfp4 f16` (`M=128, K=512, N=256`) | `983` (`QmmPrefillFpCoopmat16NaxF16`) | `0.000100` | `0.000207` |
| `FPQMM mxfp4 f16` (`M=128, K=512, N=256`) | `983` (`QmmPrefillFpCoopmat16NaxF16`) | `0.000119` | `0.000208` |
| `FPQMM mxfp8 f16` (`M=128, K=512, N=256`) | `983` (`QmmPrefillFpCoopmat16NaxF16`) | `0.000061` | `0.000208` |
| `GatherMM bf16` (`E=8, rows=256, K=512, N=256`) | `931` (`GatherMmTileCoopmat16BF16`) | `0.000487` | `0.001661` |
| `GatherMM f16` (`E=8, rows=256, K=512, N=256`) | `984` (`GatherMmTileCoopmat16F16`) | `0.000079` | `0.000207` |

## 2. 4-Pair Interleaved ABBA (`A, B, B, A, A, B, B, A`, fresh subprocess + 250ms BF16 GEMM clock anchor per leg, RX 9070)

**22/22 shapes, 88/88 matched pairs won, zero overlap on every shape:**

| Shape | `=0` legs (med, ms) | `=1` legs (med, ms) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `fpqmm nvfp4 bf16 M=64` (`K=2048, N=4096`) | `0.74, 0.56, 0.56, 0.54` (`0.559`) | `0.43, 0.41, 0.44, 0.41` (`0.424`) | **1.319x (+31.9%)** | 4/4 |
| `fpqmm nvfp4 bf16 M=512` | `4.13, 2.89, 2.89, 2.92` (`2.907`) | `0.73, 0.69, 0.70, 0.69` (`0.697`) | **4.171x (+317.1%)** | 4/4 |
| `fpqmm nvfp4 bf16 M=2048` | `13.90, 11.53, 11.49, 11.58` (`11.554`) | `2.01, 1.98, 1.99, 1.96` (`1.989`) | **5.808x (+480.8%)** | 4/4 |
| `fpqmm mxfp4 bf16 M=64` | `0.64, 0.59, 0.58, 0.58` (`0.584`) | `0.39, 0.36, 0.38, 0.36` (`0.369`) | **1.582x (+58.2%)** | 4/4 |
| `fpqmm mxfp4 bf16 M=512` | `3.41, 3.07, 3.03, 3.14` (`3.106`) | `0.71, 0.70, 0.69, 0.70` (`0.698`) | **4.450x (+345.0%)** | 4/4 |
| `fpqmm mxfp4 bf16 M=2048` | `11.71, 11.83, 11.83, 11.80` (`11.815`) | `2.00, 1.96, 1.99, 1.98` (`1.982`) | **5.960x (+496.0%)** | 4/4 |
| `fpqmm mxfp8 bf16 M=64` | `0.58, 0.56, 0.56, 0.54` (`0.558`) | `0.38, 0.35, 0.35, 0.35` (`0.354`) | **1.579x (+57.9%)** | 4/4 |
| `fpqmm mxfp8 bf16 M=512` | `2.92, 2.96, 2.96, 2.94` (`2.947`) | `0.71, 0.69, 0.68, 0.67` (`0.685`) | **4.301x (+330.1%)** | 4/4 |
| `fpqmm mxfp8 bf16 M=2048` | `11.04, 11.48, 11.50, 11.47` (`11.475`) | `1.98, 1.95, 1.96, 1.98` (`1.969`) | **5.826x (+482.6%)** | 4/4 |
| `fpqmm nvfp4 f16 M=64` | `0.60, 0.60, 0.60, 0.58` (`0.599`) | `0.43, 0.41, 0.42, 0.41` (`0.415`) | **1.443x (+44.3%)** | 4/4 |
| `fpqmm nvfp4 f16 M=512` | `3.13, 3.12, 3.11, 3.12` (`3.123`) | `0.71, 0.69, 0.68, 0.67` (`0.686`) | **4.549x (+354.9%)** | 4/4 |
| `fpqmm nvfp4 f16 M=2048` | `12.18, 12.28, 12.23, 12.23` (`12.227`) | `1.97, 1.94, 1.95, 1.95` (`1.947`) | **6.279x (+527.9%)** | 4/4 |
| `fpqmm mxfp4 f16 M=64` | `0.58, 0.62, 0.60, 0.58` (`0.591`) | `0.38, 0.35, 0.35, 0.37` (`0.359`) | **1.647x (+64.7%)** | 4/4 |
| `fpqmm mxfp4 f16 M=512` | `3.02, 3.04, 3.02, 3.02` (`3.020`) | `0.73, 0.71, 0.71, 0.71` (`0.710`) | **4.251x (+325.1%)** | 4/4 |
| `fpqmm mxfp4 f16 M=2048` | `11.73, 11.78, 11.73, 11.79` (`11.754`) | `2.02, 2.01, 2.01, 2.01` (`2.008`) | **5.853x (+485.3%)** | 4/4 |
| `fpqmm mxfp8 f16 M=64` | `0.56, 0.56, 0.56, 0.54` (`0.558`) | `0.38, 0.36, 0.35, 0.35` (`0.357`) | **1.565x (+56.5%)** | 4/4 |
| `fpqmm mxfp8 f16 M=512` | `2.94, 2.96, 2.93, 2.94` (`2.941`) | `0.72, 0.70, 0.70, 0.70` (`0.702`) | **4.192x (+319.2%)** | 4/4 |
| `fpqmm mxfp8 f16 M=2048` | `11.37, 11.42, 11.43, 11.42` (`11.420`) | `2.04, 2.02, 2.03, 2.03` (`2.033`) | **5.618x (+461.8%)** | 4/4 |
| `gathermm bf16 R=512` (`E=32, K=2048, N=1408`) | `11.15, 11.18, 11.17, 11.21` (`11.178`) | `1.90, 1.89, 1.89, 1.90` (`1.896`) | **5.894x (+489.4%)** | 4/4 |
| `gathermm bf16 R=2048` | `44.00, 44.09, 44.08, 44.13` (`44.088`) | `2.60, 2.60, 2.61, 2.60` (`2.603`) | **16.938x (+1,593.8%)** | 4/4 |
| `gathermm f16 R=512` | `11.25, 11.29, 11.28, 11.33` (`11.281`) | `1.89, 1.88, 1.88, 1.89` (`1.885`) | **5.984x (+498.4%)** | 4/4 |
| `gathermm f16 R=2048` | `44.23, 44.36, 44.42, 44.45` (`44.389`) | `2.60, 2.60, 2.60, 2.59` (`2.598`) | **17.086x (+1,608.6%)** | 4/4 |

## 3. Live Exact-Diff C++ Test Verification (Built on top of `5d1eb18`)

- **Live RX 9070 (`RADV GFX1201`, unset env / default-ON) `omarchy_matmul_family_tests`:**
  - Command: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json omarchy_matmul_family_tests --test-case="*qmm_prefill_fp_nax*,*QmmPrefillFpCoopmat16Nax*,*GatherMmTileCoopmat16*"`
  - Result: **4/4 test cases, 146/146 assertions PASS, 0 failed**.
- **Live Apple M2 Max (`G14C B1`, kernel `7.3.0-6-1-egpu-ARCH`, `libvulkan_asahi.so` sha256 `d85408e6e7fbcb6a...`) `omarchy_sdpa_decode_fused_tests --test-case="*kvarn k4v2*"`:**
  - Result: **1/1 test case, 9,252/9,252 assertions PASS, 0 failed** (`device.h` sha256 `c1cf169b7b8b2490...`, binary sha256 `e47598a9b77325e5...`); refreshed `receipts/2026-12-13-g14c-kvarn-k4v2-sdpa-parity.json`.
