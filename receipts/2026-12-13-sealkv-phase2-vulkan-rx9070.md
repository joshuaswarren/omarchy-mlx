# SealKV Phase 2 Fused Vulkan Decode SDPA — RX 9070 Verification Receipt

- **Date:** 2026-12-13
- **Measured commit:** `c476e5ff196eed9ed930a304e4ecbba2fa7913fb` (`c476e5f`, code and shaders byte-identical to PR head; this receipt commit adds documentation only)
- **Hardware:** AMD Radeon RX 9070 (`RADV GFX1201`, external GPU over USB4/PCIe)
- **Software stack:** Linux `7.3.0-6-1-egpu-ARCH`, Mesa `26.3.1-arch1.3` (`radeon_icd.json`), Vulkan API `1.4.363`
- **Loaded wheel provenance:**
  `provenance: mlx-omarchy 0.32.4.dev202612131116+c476e5f mx=0.32.4.dev202612131116+c476e5f verified=match harness=c476e5f core.cpython-314-aarch64-linux-gnu.so=sha256:0726cb256683cde2 libmlx.so=sha256:a8e743c472c1f500`
- **GPU idle check before runs:** `gpu_busy_percent = 0`

## 1. Live GPU Parity & Dispatch Trace (`tests/test_sealkv_sdpa_decode.py --require-runtime`)

Command:
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python tests/test_sealkv_sdpa_decode.py --require-runtime \
  --expected-rev c476e5f --expect-device "RX 9070"
```

- **Offline contract & dual-compiler shader verification:** 2/2 passed (all 12 variants `{Q4, Q8, K4V2} x SPLIT_R={1, 2, 4, 8}` pass `glslc --target-env=vulkan1.3 -O`, `spirv-val --target-env vulkan1.3`, and `glslangValidator -V`).
- **Existing Phase 1 contract test (`tests/test_mlx_lm_sealkv.py`):** 4/4 passed.
- **Live GPU parity against SealKV Phase 1 dense reconstruction (`mx.dequantize` + block-mean add + tail concat + dense SDPA):** **13/13 passed**, every case `max_abs = 0.007812` (1 BF16 ULP; fused path accumulates unrounded `f32` dequant + `f32` mean offset):

| Case | Max Abs Diff | Output SHA256[:16] |
|---|---:|---|
| `q4_r4_s256_t0` | `0.007812` | `8fe4f06b4d531dc1` |
| `q4_r4_s256_t7` | `0.007812` | `b4b6339278456b9d` |
| `q4_r4_s2048_t15` | `0.007812` | `de0cdbbcc44a56a7` |
| `q8_r4_s256_t5` | `0.007812` | `48d04b1e5dbf3735` |
| `q8_r4_s2048_t11` | `0.007812` | `d62ebc4b942ea45a` |
| `k4v2_r4_s256_t9` | `0.007812` | `79c7396265c7ca2c` |
| `k4v2_r4_s2048_t3` | `0.007812` | `22d782b38807faa7` |
| `q4_r1_mha_s128_t1` | `0.007812` | `80ead57c393b88c6` |
| `q4_r2_s128_t13` | `0.007812` | `7e5b0b7696ec9cfd` |
| `q4_r3_odd_s128_t4` | `0.007812` | `52b8ecfa44cc27a2` |
| `q4_r8_s128_t6` | `0.007812` | `32aab552d10c60f3` |
| `q4_r4_q4_mask_snk` (`q_len=4`, mask + sinks) | `0.007812` | `c85924ea2a6bb0b1` |
| `q8_r4_s16_t0` | `0.007812` | `9427609447cf2879` |

- **Dispatch trace verification (`MLX_OMARCHY_TRACE_DISPATCH=1`):**
  - Default ON: observed exact kernel IDs `[1014, 1496, 1500, 1504]` (`SdpaDecodeSplitMsP2BF16Hd128`, `SdpaDecodeSealKvQ4P1R4BF16Hd128`, `SdpaDecodeSealKvQ8P1R4BF16Hd128`, `SdpaDecodeSealKvK4V2P1R4BF16Hd128`).
  - Kill switch (`MLX_OMARCHY_SEALKV_FUSED=0`): observed `[]` (0 SealKV dispatches; clean fallback to unfused path).
  - Real `mlx_lm` decode on Qwen3-4B-4bit (`SealedQuantizedKVCache(group_size=64, bits=4, v_bits=4)`): traced `[rtmod] DISPATCH kernel=1496 count=1048576 gx=1 gy=8 gz=1` paired with `kernel=1014 count=4096 gx=32 gy=1 gz=1` across decode layers.

## 2. Op-Level Matched 4-Pair Interleaved ABBA (`--bench --pairs 4`)

Command:
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python tests/test_sealkv_sdpa_decode.py --bench --pairs 4 \
  --expected-rev c476e5f --expect-device "RX 9070"
```

Geometry: `B=1, Hq=32, Hkv=8 (GQA R=4), q_len=1, D=128, group_size=64, block_size=16, tail_len=7`.
Each pair alternates arm order (`AB`, `BA`, `AB`, `BA`). **7/7 shapes, 28/28 pairs faster:**

| Case | Phase 1 Median (us/layer) | Phase 2 Fused Median (us/layer) | Speedup | Pair Wins | Raw Phase 1 Legs (us) | Raw Phase 2 Legs (us) |
|---|---:|---:|---:|---:|---|---|
| `q4_ctx512` | 188.83 | 77.48 | **2.44x** | 4/4 | `182.41, 188.83, 195.75, 180.95` | `83.01, 77.48, 74.63, 73.75` |
| `q4_ctx2048` | 463.05 | 115.81 | **4.00x** | 4/4 | `510.78, 463.05, 439.22, 437.69` | `116.30, 115.81, 112.39, 105.90` |
| `q4_ctx8192` | 2959.64 | 248.22 | **11.92x** | 4/4 | `2959.64, 2940.73, 2914.98, 2979.09` | `251.70, 210.30, 216.10, 248.22` |
| `q8_ctx2048` | 454.30 | 93.31 | **4.87x** | 4/4 | `433.15, 440.73, 454.30, 516.51` | `93.31, 84.99, 89.45, 107.15` |
| `q8_ctx8192` | 2875.01 | 203.38 | **14.14x** | 4/4 | `2875.01, 2673.94, 2711.64, 2901.07` | `244.60, 191.38, 175.16, 203.38` |
| `k4v2_ctx2048` | 546.56 | 86.46 | **6.32x** | 4/4 | `570.79, 446.10, 542.48, 546.56` | `107.68, 73.95, 85.14, 86.46` |
| `k4v2_ctx8192` | 2294.50 | 189.87 | **12.08x** | 4/4 | `2265.85, 2238.39, 2580.94, 2294.50` | `259.96, 176.54, 189.87, 186.76` |

## 3. End-to-End Qwen3-4B-4bit (`mlx_lm`, 36 layers, `Hq=32, Hkv=8, D=128`) Matched ABBA

64 steady-state decode tokens after 4 warmup tokens + prefill, with `patches/mlx-lm-0.32/mlx-lm-sealkv.patch` applied.
**Every single leg across BF16, Q4, Q8, and K4V2 at both ctx 2048 and ctx 4096 produced the identical 68-token greedy SHA256 digest `bb17b5a9ed2cdaec`** (100% greedy token parity with dense BF16).

| Context | Mode | KV Size (MB) | Phase 1 ABBA Legs (tok/s) | Phase 2 Fused ABBA Legs (tok/s) | Mean Speedup (P2 / P1) | Dense BF16 Reference (tok/s) |
|---:|---|---:|---|---|---:|---:|
| 2048 | SealKV Q4 (4/4) | 111.94 | `31.26, 30.10` (30.68) | `49.96, 49.74` (**49.85**) | **1.625x** | 46.26 |
| 2048 | SealKV Q8 (8/8) | 192.94 | `29.67, 32.42` (31.05) | `48.21, 48.48` (**48.35**) | **1.557x** | 46.26 |
| 2048 | SealKV K4V2 (4/2) | 91.69 | `34.10, 37.53` (35.82) | `61.84, 61.50` (**61.67**) | **1.722x** | 46.26 |
| 4096 | SealKV Q4 (4/4) | 210.94 | `27.51, 25.55` (26.53) | `53.87, 55.10` (**54.49**) | **2.054x** | 50.32 |
| 4096 | SealKV Q8 (8/8) | 363.94 | `25.13, 27.13` (26.13) | `48.18, 48.29` (**48.24**) | **1.846x** | 50.32 |
| 4096 | SealKV K4V2 (4/2) | 172.69 | `28.02, 25.30` (26.66) | `54.55, 55.69` (**55.12**) | **2.068x** | 50.32 |

*(Note: the single-leg BF16 reference at ctx 4096 ran at a higher GPU boost state than ctx 2048; within each matched ABBA quartet `P1, P2, P2, P1`, Phase 2 outperformed both adjacent Phase 1 legs unanimously by 1.56x–2.07x end-to-end and beat dense BF16 in Q4 and K4V2.)*
