# Float16 Split-K Single-Query Decode SDPA (`R={1,2,4,8}`, `hd={128,256}`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured wheel:** `mlx-omarchy 0.32.4.dev202612131632+f7a2b71` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:82cc842b267ebfbe`).
- **Post-measurement delta disclosure:** One 3-line default-only guard (`split_f16_apple_r1_skip`) was added to `overlay/mlx/backend/omarchy/primitives.cpp` after the `+f7a2b71` wheel benchmarks to keep Apple Silicon MHA (`R=1, hd=128`) on native F16 where `G14C B1` measured `-11.0%..-13.2%` at `4K-8K` (while keeping `R>=2` and `hd=256` default ON on Apple Silicon and keeping all 11/11 shapes default ON on non-Apple GPUs including `RADV GFX1201`). All shader code and all `RADV GFX1201` dispatch behavior are byte-identical to `+f7a2b71`; the post-guard C++ test binary (`omarchy_sdpa_split_tests`) was rebuilt and verified live on both AMD Radeon RX 9070 and Apple M2 Max (40/40 assertions PASS on both).
- **Hardware / Drivers:**
  - AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
  - Apple M2 Max (`G14C B1`), Mesa `26.3.0-devel, Borealis, derived from Honeykrisp`, `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`.
- **Change:** Added `-DUSE_F16=1` (`unpackHalf2x16` / `packHalf2x16`, float32 accumulation) builds of `sdpa_decode_split_p1.comp` and `sdpa_decode_split_p2.comp` (`SdpaDecodeSplitP1R{1,2,4,8}F16Hd{128,256}` + `SdpaDecodeSplitP2F16Hd{128,256}`, 10 SPIR-V targets, pinned to `requiredSubgroupSize=32` / `128u`), wired into `primitives.cpp` with `shader_int16 && storage_buffer_16bit_access` + `capsim::require_backed` guards. Zero `device.h` edits, zero new `.comp` files.

## 1. Dual-GPU Live C++ Float64 Parity & Kernel-ID Verification (`omarchy_sdpa_split_tests --test-case="*split-K f16*"`)

8 shapes (`R={1,2,4,8}` × `hd={128,256}`, `keys=180..515`), verifying `split.launched == 2`, exact `last_dispatched_kernel == SdpaDecodeSplitP2F16Hd{128,256}` when `=1`, fallback when `=0`, and float64 reference error `max_abs <= 2e-3`:
- **AMD Radeon RX 9070 (`RADV GFX1201`):** **1/1 test case, 40/40 assertions PASS, 0 failed** (`max_abs = 2.95e-05 .. 5.90e-05` vs float64).
- **Apple M2 Max (`G14C B1`):** **1/1 test case, 40/40 assertions PASS, 0 failed** (`max_abs = 2.95e-05 .. 5.90e-05` vs float64).

## 2. Exact-Head `+f7a2b71` End-to-End Dispatch Trace (`Qwen1.5-MoE-A2.7B-Chat-4bit`, unset env, RX 9070)

- `ctx=512` (below pin32 `k_len >= 1024` floor): `435` dispatches, `sdpa_kernels = {493: 24}` (`SdpaDecodeNativeF16Hd128`).
- `ctx=2048` (default ON): `459` dispatches, `sdpa_kernels = {1523: 24, 1527: 24}` (`SdpaDecodeSplitP1R1F16Hd128` + `SdpaDecodeSplitP2F16Hd128`).

## 3. Dual-GPU Op-Level Speedups (`MLX_OMARCHY_SDPA_DECODE_SPLIT=0` vs default ON, 8 chained calls/submit × 4 iters after 2 warmups, `+f7a2b71`)

### 3a. AMD Radeon RX 9070 (`RADV GFX1201`) — 11/11 Unanimous Wins

| Shape | `SPLIT=0` (`us`) | Default ON (`us`) | Speedup |
|---|---:|---:|---:|
| `R1_hd128_c1024` (`Hq=16, Hkv=16`) | `90.3` | `30.9` | **2.926x (+192.6%)** |
| `R1_hd128_c2048` (`Hq=16, Hkv=16`) | `148.8` | `37.1` | **4.004x (+300.4%)** |
| `R1_hd128_c4096` (`Hq=16, Hkv=16`) | `298.5` | `48.3` | **6.179x (+517.9%)** |
| `R1_hd128_c8192` (`Hq=16, Hkv=16`) | `809.0` | `62.4` | **12.973x (+1,197.3%)** |
| `R4_hd128_c2048` (`Hq=32, Hkv=8`) | `286.2` | `43.3` | **6.613x (+561.3%)** |
| `R4_hd128_c4096` (`Hq=32, Hkv=8`) | `560.8` | `54.8` | **10.239x (+923.9%)** |
| `R4_hd128_c8192` (`Hq=32, Hkv=8`) | `1403.0` | `73.6` | **19.073x (+1,807.3%)** |
| `R8_hd128_c4096` (`Hq=16, Hkv=2`) | `286.3` | `52.5` | **5.456x (+445.6%)** |
| `R1_hd256_c2048` (`Hq=16, Hkv=16`) | `214.3` | `45.8` | **4.679x (+367.9%)** |
| `R4_hd256_c2048` (`Hq=16, Hkv=4`) | `227.6` | `50.0` | **4.547x (+354.7%)** |
| `R4_hd256_c4096` (`Hq=16, Hkv=4`) | `440.4` | `56.6` | **7.787x (+678.7%)** |

### 3b. Apple M2 Max (`G14C B1`) — GQA & `hd=256` Wins (`R1_hd128` gated off by default on Apple)

| Shape | `SPLIT=0` (`us`) | `SPLIT=1` (`us`) | Speedup | Default on Apple |
|---|---:|---:|---:|---|
| `R4_hd128_c2048` | `76.6` | `68.7` | **1.114x (+11.4%)** | ON |
| `R4_hd128_c4096` | `120.3` | `99.2` | **1.212x (+21.2%)** | ON |
| `R4_hd128_c8192` | `192.8` | `168.9` | **1.142x (+14.2%)** | ON |
| `R8_hd128_c4096` | `69.0` | `67.8` | **1.018x (+1.8%)** | ON |
| `R1_hd256_c2048` | `456.4` | `138.3` | **3.301x (+230.1%)** | ON |
| `R4_hd256_c2048` | `432.6` | `71.4` | **6.060x (+506.0%)** | ON |
| `R4_hd256_c4096` | `817.9` | `129.0` | **6.341x (+534.1%)** | ON |
| `R1_hd128_c1024..c8192` | `49.3..286.4` | `50.1..330.0` | `0.868x..1.173x` | OFF (guarded) |

## 4. End-to-End Matched ABBA (`Qwen1.5-MoE-A2.7B-Chat-4bit` FP16, `SPLIT=0` vs default ON, fresh subprocess + 300ms clock anchor per leg, `+f7a2b71`, RX 9070)

| Context | `SPLIT=0` legs (med, tok/s) | Default ON legs (med, tok/s) | Speedup | Pairs | Greedy Digest (all legs) |
|---|---:|---:|---:|---|---|
| `ctx=512` (stays native `493`) | `70.64, 58.32` (`64.48`) | `68.80, 60.35` (`64.58`) | `1.001x (+0.15%)` | parity | `3d354350f89997ee` (4/4) |
| `ctx=2048` | `49.35, 49.11` (`49.23`) | `54.13, 54.16` (**`54.14`**) | **1.100x (+9.97%)** | **2/2** | `aeb461e5512feed2` (4/4) |
| `ctx=4096` | `49.39, 49.98` (`49.69`) | `62.27, 60.99` (**`61.63`**) | **1.240x (+24.04%)** | **2/2** | `7d3d1502fc9fec01` (4/4) |
| `ctx=8192` | `35.01, 34.13` (`34.57`) | `57.43, 57.75` (**`57.59`**) | **1.666x (+66.60%)** | **2/2** | `ba5347c4b929c41e` (4/4) |
