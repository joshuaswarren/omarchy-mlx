# Split-K Affine-Q4 & Affine-Q8 KV Decode/Verify SDPA for `head_dim=256` (`SdpaDecodeSplitQ{4,8}MsP1R{1,2,4,8}BF16Hd256`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612132021+e7d2250` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:3d16dc0d823a52c7`; final commit only adds this receipt — shader/C++/patch/test payload byte-identical to `e7d2250`).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Parameterized `shaders/sdpa_decode_split_q8_ms_p1.comp` with `-DHEAD_DIM=256` (default `128`, leaving all 10 `hd=128` Q4+Q8 SPIR-V binaries byte-identical) so each 32-lane subgroup loads both 128-element halves coalesced (`q0/q1`, `o0/o1`, zero dynamic shifts for Q4, one `subgroupAdd` per query head per key), feeding directly into existing `SdpaDecodeSplitMsP2BF16Hd256` (260-float scratch, optional broadcast/per-head masks + 1D/2D attention sinks + all-masked NaN guard). Registered 8 targets (`SdpaDecodeSplitQ{4,8}MsP1R{1,2,4,8}BF16Hd256`, pinned 32-lane subgroup / 128-thread WG), gated at `max_compute_shared_memory_size >= 12288u`, and admitted `head_dim == 256` (`1 <= q_len <= 8`, `R in {1, 2, 4, 8}`) in `QuantizedSdpaDecode` (`MLX_OMARCHY_SDPA_SPLIT_Q4=0` / `MLX_OMARCHY_SDPA_SPLIT_Q8=0` kill switches fall back cleanly to `dequantize + BF16 SDPA`). Zero `device.h` edits.

## 1. Live Correctness & Regression Verification (RX 9070, `+e7d2250`)

- **Live `hd=256` float64 NumPy parity + 5 exact kernel-ID traces (`tests/test_sdpa_split_qkv_hd256.py --require-runtime --expected-rev e7d2250`):**
  - **14/14 float64 NumPy parity cases PASS** across `bits in {4, 8}`, `R in {1, 2, 4, 8}`, `q_len in {1, 2, 4, 8}`, broadcast/per-head/all-`-inf` masks, 1D/2D sinks, and sliced caches — equal or tighter max-abs error than baseline on every case (`0.0` on all-masked; up to 3.2x tighter on `L=4`).
  - **5/5 exact kernel-ID traces PASS:**
    - `q4_default_L1_S1024`: `[1547, 1508]` (`SdpaDecodeSplitQ4MsP1R4BF16Hd256`, `SdpaDecodeSplitMsP2BF16Hd256`)
    - `q8_default_L1_S1024`: `[1543, 1508]` (`SdpaDecodeSplitQ8MsP1R4BF16Hd256`, `SdpaDecodeSplitMsP2BF16Hd256`)
    - `q4_default_L4_S1024`: `[1547, 1508]` (`SdpaDecodeSplitQ4MsP1R4BF16Hd256`, `SdpaDecodeSplitMsP2BF16Hd256`)
    - `q4_kill_L1_S1024`: `[1098, 1098, 686, 663]` (dequantize K + dequantize V + BF16 Split-K P1 + P2 fallback)
    - `q8_kill_L1_S1024`: `[432, 432, 686, 663]` (dequantize K + dequantize V + BF16 Split-K P1 + P2 fallback)
- **Live `hd=128` Q4 + Q8 regression checks (`+e7d2250`):**
  - `tests/test_sdpa_split_q4_ms.py --require-runtime --expected-rev e7d2250`: **10/10 parity + 3/3 traces PASS**.
  - `tests/test_sdpa_split_q8_ms.py --require-runtime`: **`ALL_SDPA_SPLIT_Q8_MS_RUNTIME_PARITY_PASS`**.

## 2. 14-Shape 4-Pair Interleaved ABBA (`MLX_OMARCHY_SDPA_SPLIT_Q{4,8}=0` Fallback vs Unset Default, `Hq=16, Hkv=4, D=256`, `group_size=64`, RX 9070, `+e7d2250`)

Fresh subprocess + 300ms BF16 GEMM clock anchor per leg, 10x batched (`S <= 4096`) or 6x batched (`S >= 8192`) × 4 iters after 2 warmups. **14/14 shapes, 56/56 matched pairs won, zero overlap on every shape:**

| Shape (`Hq=16, Hkv=4, D=256`) | `=0` fallback legs (med, us) | Unset Default legs (med, us) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `Q4 L=1, S=1024` (decode) | `56.6, 57.9, 67.1, 61.8` (`59.8`) | `33.1, 30.9, 30.4, 31.2` (**`31.0`**) | **1.93x (+92.9%)** | **4/4** |
| `Q4 L=1, S=4096` (decode) | `113.1, 110.6, 106.2, 103.0` (`108.4`) | `42.7, 46.9, 43.1, 49.3` (**`45.0`**) | **2.41x (+140.9%)** | **4/4** |
| `Q4 L=1, S=8192` (decode) | `190.8, 192.6, 196.8, 189.9` (`191.7`) | `73.0, 81.5, 75.0, 86.6` (**`78.3`**) | **2.45x (+145.0%)** | **4/4** |
| `Q4 L=1, S=16384` (decode) | `344.7, 361.7, 346.9, 346.3` (`346.6`) | `110.2, 122.1, 113.9, 138.4` (**`118.0`**) | **2.94x (+193.7%)** | **4/4** |
| `Q8 L=1, S=1024` (decode) | `55.6, 60.7, 56.7, 57.4` (`57.1`) | `30.0, 30.9, 30.5, 31.6` (**`30.7`**) | **1.86x (+86.0%)** | **4/4** |
| `Q8 L=1, S=4096` (decode) | `124.8, 134.8, 128.3, 136.1` (`131.6`) | `44.5, 44.7, 42.0, 46.8` (**`44.6`**) | **2.95x (+195.1%)** | **4/4** |
| `Q8 L=1, S=8192` (decode) | `220.5, 235.9, 228.0, 247.7` (`231.9`) | `73.4, 80.1, 74.1, 81.3` (**`77.1`**) | **3.01x (+200.7%)** | **4/4** |
| `Q8 L=1, S=16384` (decode) | `453.1, 463.3, 451.8, 468.7` (`458.2`) | `103.1, 110.5, 108.1, 125.2` (**`109.3`**) | **4.19x (+319.2%)** | **4/4** |
| `Q4 L=4, S=1024` (verify) | `125.5, 148.5, 140.0, 168.1` (`144.2`) | `42.2, 44.3, 42.7, 48.6` (**`43.5`**) | **3.32x (+231.8%)** | **4/4** |
| `Q4 L=4, S=4096` (verify) | `444.6, 546.0, 489.5, 629.0` (`517.7`) | `91.4, 101.1, 94.5, 112.8` (**`97.8`**) | **5.29x (+429.2%)** | **4/4** |
| `Q4 L=4, S=8192` (verify) | `1021.0, 1204.2, 1095.1, 1361.0` (`1149.7`) | `167.7, 191.4, 182.9, 213.1` (**`187.1`**) | **6.14x (+514.4%)** | **4/4** |
| `Q8 L=4, S=1024` (verify) | `141.3, 162.2, 150.1, 176.6` (`156.1`) | `39.3, 42.8, 42.0, 46.7` (**`42.4`**) | **3.68x (+268.2%)** | **4/4** |
| `Q8 L=4, S=4096` (verify) | `464.3, 562.6, 507.0, 616.4` (`534.8`) | `85.0, 91.4, 92.1, 101.2` (**`91.8`**) | **5.83x (+482.9%)** | **4/4** |
| `Q8 L=4, S=8192` (verify) | `1038.1, 1236.0, 1117.1, 1331.6` (`1176.6`) | `162.1, 181.6, 166.5, 193.3` (**`174.0`**) | **6.76x (+576.1%)** | **4/4** |
