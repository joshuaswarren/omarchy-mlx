# Split-K Affine-Q4 & Affine-Q8 KV Decode/Verify SDPA — NVIDIA RTX 5060 Ti Verification Receipt

- **Date:** 2026-12-13
- **Lane:** w7X (omp-lab-local), host `jw16mbp1-linux` (M1 Max Asahi aarch64 + RTX 5060 Ti eGPU, Gen4/ASPM-off via egpu-load.sh)
- **Wheels:** `mlx-omarchy 0.32.4.dev202612132112+diag.9aadd99` (main @ #2334+#2335, HD=128) and `0.32.4.dev202612132129+diag.32927f8` (#2337 head `32927f875`, HD=256), both built on the target host with `scripts/build-wheel.sh --diagnostics`.
- **Hardware / Driver:** NVIDIA GeForce RTX 5060 Ti 16GB, proprietary driver, `/usr/share/vulkan/icd.d/nvidia_icd.json` (Vulkan ICD-pinned; M1 Max iGPU and B60 eGPU excluded).
- **Scope:** Runtime verification that `SdpaDecodeSplitQ{4,8}MsP1R{1,2,3,4,8}BF16Hd128` (#2335) and `SdpaDecodeSplitQ{4,8}MsP1R{1,2,4,8}BF16Hd256` (#2337) dispatch and are numerically correct on NVIDIA Vulkan. Zero `device.h` edits needed — both routes gate on generic Vulkan capabilities (shared memory ≥8KB/12KB, 128 invocations, binding limit ≥9), which RTX 5060 Ti passes.

## 1. HD=128 (main @ `9aadd99`, shape `Hq=32, Hkv=4 (R4), D=128, gs=64`)

Op-level `mx.fast.quantized_sdpa_decode` wall-per-call (60 eval'd iterations), `SPLIT_Q{4,8}=0` vs unset:

| Shape | `=0` arm | split on | Speedup |
|---|---:|---:|---|
| Q4 L=1 S=1024 | 0.663 ms | 0.673 ms | parity (bit-identical digest; split dispatches per GPU_PROFILE) |
| Q4 L=1 S=8192 | 0.760 ms | 0.720 ms | +5% |
| Q4 L=1 S=16384 | 0.871 ms | 0.791 ms | +10% |
| Q4 L=1 S=32768 | 1.357 ms | 1.142 ms | +19% |
| Q4 L=2 S=8192 | 1.801 ms (dequant fallback) | 0.757 ms | **2.38x** |
| Q4 L=4 S=8192 | 1.795 ms (dequant fallback) | 0.884 ms | **2.03x** |
| Q4 L=8 S=8192 | 1.779 ms (dequant fallback) | 1.110 ms | **1.60x** |
| Q8 L=1 S=8192 | 0.731 ms | 0.719 ms | +2% |
| Q8 L=4 S=8192 | 1.851 ms (dequant fallback) | 0.889 ms | **2.08x** |

Parity: max-abs error 6.1e-05–2.4e-04 vs `dequantize + scaled_dot_product_attention` reference on every arm. GPU_PROFILE confirms `SdpaDecodeSplitQ4MsP1R4BF16Hd128` + `SdpaDecodeSplitMsP2BF16Hd128` dispatch (60× each at S=1024; identical digest to online kernel there is numerics-equal, not a silent fallback).

Honest delta vs RX 9070: RTX's `SdpaDecodeOnlineQ4...Sg32` single-dispatch kernel already parallelizes decode, so q_len=1 gains are modest (+2–19%, growing with S). The verify rows (q_len ≥ 2, where the off-arm cannot fuse at all) carry the win.

## 2. HD=256 (#2337 `32927f875`, shape `Hq=16, Hkv=4 (R4), D=256, gs=64` — Qwen3.8-9B full-attention)

`tests/test_sdpa_split_qkv_hd256.py --require-runtime --expected-rev 32927f8` on RTX:

- **14/14 float64 NumPy parity cases PASS** — `err_split ≤ err_base` on every case (e.g. `q4 L=4 S=513`: 0.000484 vs baseline 0.001565).
- **5/5 exact kernel-ID traces PASS:**
  - `q4_default_L1_S1024`: `[1547, 1508]` (`SdpaDecodeSplitQ4MsP1R4BF16Hd256`, `SdpaDecodeSplitMsP2BF16Hd256`)
  - `q8_default_L1_S1024`: `[1543, 1508]`
  - `q4_default_L4_S1024`: `[1547, 1508]`
  - `q4_kill_L1_S1024`: `[1098, 1098, 470]` (dequant ×2 + RTX's fused bf16 fallback — one kernel vs BMG's two-pass pair)
  - `q8_kill_L1_S1024`: `[432, 432, 470]`

ABBA wall-per-call (`MLX_OMARCHY_SDPA_SPLIT_Q{4,8}=0` vs unset; at hd=256 the `=0` arm always falls back to `dequantize + BF16 SDPA` — there is no fused non-split hd256 route):

| Shape | `=0` fallback | split on | Speedup |
|---|---:|---:|---|
| Q4 L=1 S=2048 | 1.402 ms | 0.672 ms | **2.09x** |
| Q4 L=1 S=8192 | 2.024 ms | 0.731 ms | **2.77x** |
| Q4 L=1 S=16384 | 3.674 ms | 0.769 ms | **4.78x** |
| Q4 L=2 S=8192 | 2.034 ms | 0.742 ms | **2.74x** |
| Q4 L=4 S=8192 | 2.012 ms | 0.831 ms | **2.42x** |
| Q4 L=8 S=8192 | 2.027 ms | 0.979 ms | **2.07x** |
| Q8 L=1 S=8192 | 2.282 ms | 0.724 ms | **3.15x** |
| Q8 L=4 S=8192 | 1.797 ms | 0.838 ms | **2.14x** |

Numbers are wall-per-call including Python dispatch (~0.6ms floor); kernel-only deltas are larger. RTX results sit inside #2337's RX 9070 range (1.86x–6.76x) and grow with S — consistent with the fallback's O(S) dequant+matmul vs split-K's chunked pass.

## 3. Caveats

- **E2E wiring:** on the bench model path the seal-KV decode arms route through `SealKvSdpaDecode` (its own chunked P1+P2 structure) — the verified `QuantizedSdpaDecode` kernels serve generic `QuantizedKVCache` callers of `mx.fast.quantized_sdpa_decode` (patched mlx-lm `_q8_sdpa_decode_ok` / q4 equivalent). The stock mlx-lm in the test venv dequantizes (measured 6.6 t/s at S=8192 on 4B) — split-K q4/q8 fixes that route for patched callers.
- `vkCreateQueryPool` timestamp queries are unavailable on this NV driver/Asahi combination — timings are host-wall, not GPU-tick.
- A transient ~22 t/s contamination mode was observed during co-tenant B60 runs on the shared Thunderbolt chain; all legs above ran with zero co-tenant processes.
