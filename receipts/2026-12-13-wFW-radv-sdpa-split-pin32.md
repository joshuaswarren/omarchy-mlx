# Wave64 + Subgroup-32-Pinned Split-K BF16 Decode SDPA Admission (RADV GFX1201) — Verification Receipt

- **Date:** 2026-12-13
- **Measured commits:**
  - Crossover sweep + op-level float64 parity: `267bb56adcb` (`mlx-omarchy 0.32.4.dev202612131454+267bb56`, `core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:08f3e0aeee737ffb`)
  - Exact-head verification with `k_len >= 1024` crossover guard: `8a14b654fd6` (`mlx-omarchy 0.32.4.dev202612131508+8a14b65`, `core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:ceb092073f699f15`; C++ code byte-identical to PR head — this receipt commit adds documentation only)
- **Hardware:** AMD Radeon RX 9070 (`RADV GFX1201`, external GPU over USB4/PCIe, `gpu_busy_percent = 0`)
- **Software stack:** Linux `7.3.0-6-1-egpu-ARCH`, Mesa `26.3.1-arch1.3` (`radeon_icd.json`), Vulkan API `1.4.363`

## Root Cause

All 40 `SdpaDecodeSplitP1*` / `SdpaDecodeSplitP2*` kernels (`hd=128` and `hd=256`, with fused Q-RoPE and fused Outgate) are already pinned to `requiredSubgroupSize = 32` / `128u` in `overlay/mlx/backend/omarchy/compute.cpp:1656-1698`, and both `SdpaDecodeOnlineMaskSinksSg32` and `SdpaDecodeSplitMsP1` already check `(decode_caps.subgroup_size == 32u || decode_caps.subgroup_size_32_admitted_max_wg >= 128u)`.

`overlay/mlx/backend/omarchy/primitives.cpp:33666` still checked `decode_caps.subgroup_size == 32u` only, locking wave64+pin32 GPUs (including AMD Radeon RX 9070 `RADV GFX1201`) completely out of Split-K BF16 decode SDPA and forcing long-context decode onto single-workgroup-per-head `SdpaDecodeNativeBF16Hd128` (32 WGs on 56 CUs) and `SdpaDecodeNativeRopeOutgateBF16Hd256` (16 WGs on 56 CUs).

## 1. Op-Level Float64 Parity (7/7 shapes, wheel `+267bb56`)

Max absolute difference against float64 CPU attention on identical BF16 inputs across `hd=128` and `hd=256`, GQA ratios `1/2/4/8`, and `K=512..2048`:

| Shape (`D, Hq, Hkv, K`) | Max Abs Diff vs Float64 |
|---|---:|
| `D=128, Hq=32, Hkv=8, K=512` | `0.000228` |
| `D=128, Hq=32, Hkv=8, K=2048` | `0.000113` |
| `D=128, Hq=16, Hkv=2, K=1024` | `0.000122` |
| `D=128, Hq=8, Hkv=8, K=512` | `0.000152` |
| `D=256, Hq=16, Hkv=4, K=2048` | `0.000120` |
| `D=256, Hq=16, Hkv=2, K=2048` | `0.000122` |
| `D=256, Hq=8, Hkv=8, K=512` | `0.000243` |

## 2. Exact-Head `+8a14b65` Dispatch Trace (`MLX_OMARCHY_TRACE_DISPATCH=1`)

- `Qwen3-4B-4bit ctx=512`: `183` dispatches, `36 × kernel=770` (`SdpaDecodeOnlineRopeSg32BF16Hd128`) — Split-K stays OFF below `1024` so short-context fused RoPE+SDPA speed is preserved.
- `Qwen3-4B-4bit ctx=2048`: `291` dispatches, `36 × kernel=648` (`SdpaDecodeSplitP1R4BF16Hd128`) + `36 × kernel=654` (`SdpaDecodeSplitP2BF16Hd128`).
- `Qwen3.8-9B-mlx-4Bit ctx=8192`: `187` dispatches, `8 × kernel=661` (`SdpaDecodeSplitP1R4BF16Hd256`) + `8 × kernel=781` (`SdpaDecodeSplitP2OutgateBF16Hd256`, fused outgate Split-K P2).

## 3. Exact Crossover Sweep (`MLX_OMARCHY_SDPA_DECODE_SPLIT=0` vs ON, wheel `+267bb56`)

Fresh process per leg, 0.35s `2048x2048` BF16 clock anchor, ABBA order `(off, on, on, off)`, 100% identical greedy SHA256 digests on every leg:

| Model & Context | Off Legs (`SPLIT=0`, tok/s) | On Legs (Split-K, tok/s) | Speedup | Greedy Digest[:16] |
|---|---:|---:|---:|---|
| `Qwen3-4B ctx=512` | `129.80, 131.77` (130.79) | `112.79, 113.27` (113.03) | `0.864x` (-13.6%, **gated off below 1024**) | `7aa92080c859fb68` |
| `Qwen3-4B ctx=768` | `126.15, 125.71` (125.93) | `118.89, 125.14` (122.02) | `0.969x` (-3.1%, **gated off below 1024**) | identical |
| `Qwen3-4B ctx=1024` | `123.99, 111.22` (117.60) | `128.55, 125.16` (**126.86**) | **1.079x (+7.9%)** | identical |
| `Qwen3-4B ctx=1280` | `109.29, 110.50` (109.90) | `115.99, 125.54` (**120.77**) | **1.099x (+9.9%)** | identical |
| `Qwen3-4B ctx=1536` | `118.86, 116.93` (117.90) | `125.35, 124.81` (**125.08**) | **1.061x (+6.1%)** | identical |
| `Qwen3-4B ctx=2048` | `74.33, 67.38` (70.85) | `98.53, 89.69` (**94.11**) | **1.328x (+32.8%)** | `142dbee35355d96b` |
| `Qwen3-4B ctx=4096` | `56.88, 57.88` (57.38) | `92.10, 86.34` (**89.22**) | **1.555x (+55.5%)** | `e0fec7f3c9e571e2` |
| `Qwen3-4B ctx=8192` | `21.86, 21.33` (21.59) | `90.02, 89.52` (**89.77**) | **4.157x (+315.7%)** | `aebfc2a0852f7b1d` |

## 4. Exact-Head `+8a14b65` Matched ABBA (`k_len >= 1024` Guard Active)

| Model & Context | Off Legs (`SPLIT=0`, tok/s) | Default ON Legs (tok/s) | Speedup | Greedy Digest[:16] |
|---|---:|---:|---:|---|
| `Qwen3-4B ctx=512` | `130.53, 124.90` (127.72) | `130.22, 113.00` (121.61) *(same `k=770` route; leg 2 clock bin dip)* | `k=770` unchanged | `7aa92080c859fb68` |
| `Qwen3-4B ctx=8192` | `21.84, 21.80` (21.82) | `86.94, 90.53` (**88.73**) | **4.067x (+306.7%)** | `aebfc2a0852f7b1d` |
| `Qwen3.8-9B ctx=8192` | `49.75, 50.38` (50.06) | `76.09, 75.29` (**75.69**) | **1.512x (+51.2%)** | `16f107c3a8ae8b0f` |
