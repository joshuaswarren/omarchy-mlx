# G14C Native-GQA GDN Coalesced Decode + G14C/RADV GFX1201 `FastNormGatedSg128` Receipt

- **Date:** 2026-12-14
- **Author-Model:** `google-ai-ultra/gemini-4-neon`
- **Measured Wheel:** `mlx_omarchy-0.32.4.dev202612141545+003eccb-cp314-cp314-linux_aarch64.whl` (production C++/test files byte-identical to PR head; final commit adds this receipt only).
- **Devices Tested:**
  - AMD Radeon RX 9070 (RADV GFX1201)
  - Apple M2 Max (G14C B1, Honeykrisp)

## 1. Unit Tests & Dispatch Verification (`tests/test_g14c_gdn_coal_norm_sg128.py`)

- **AMD Radeon RX 9070 (RADV GFX1201):** `2/2 PASS` (`0.44s`). Confirmed `FastNormGatedOnlyBF16` (`468`) at `rows <= 2048`, `FastNormGatedOnlySg128BF16` (`1191`) at `rows >= 4096`, strict `0-ULP` SHA-256 bit-identity across all row counts, and `GatedDeltaDecodeConvNormBF16Sg32Fast` (`806`) on GQA `Hk=16, Hv=32`.
- **Apple M2 Max (G14C B1):** `2/2 PASS` (`0.31s`). Confirmed `FastNormGatedOnlyBF16` (`468`) at `rows == 1024`, `FastNormGatedOnlySg128BF16` (`1191`) at `rows >= 2048`, strict `0-ULP` SHA-256 bit-identity across all row counts, and `GatedDeltaDecodeConvNormBF16Sg32Fast` (`806`) on `bf16 A_log` GQA `Hk=16, Hv=32` (`MLX_OMARCHY_GDN_COALESCED=0` falls back to `GatedDeltaDecodeConvNormBF16PfGqa` `742`).

## 2. `FastNormGatedOnlySg128BF16` (`1191`) vs `FastNormGatedOnlyBF16` (`468`) — 4-Pair ABBA (`A B B A A B B A`), Strict `0-ULP`

`NORM_0ULP_BIT_EXACT=True` (identical output `uint16` SHA-256 on every row count on both GPUs); `11/11` shapes, `44/44` unanimous pairs won:

### AMD Radeon RX 9070 (RADV GFX1201) — `5/5` shapes, `20/20` pairs (`1.17x–3.78x`)
(Rows `<= 2048` stay on `FastNormGatedOnlyBF16` — screen measured `0.86x–0.95x` below `4096` due to 4-rows/WG under-filling 56 CUs.)

| `rows` (`row_length=128`) | `FastNormGatedOnlyBF16` (`us`) | `FastNormGatedOnlySg128BF16` (`us`) | Speedup | Pairs Won |
|---:|---:|---:|---:|---:|
| `4096` | `45.4` | `38.8` | `1.17x` | `4/4` |
| `8192` | `64.4` | `39.5` | `1.63x` | `4/4` |
| `16384` | `121.7` | `42.6` | `2.86x` | `4/4` |
| `32768` | `233.5` | `61.7` | `3.78x` | `4/4` |
| `65536` | `356.9` | `116.3` | `3.07x` | `4/4` |

### Apple M2 Max (G14C B1) — `6/6` shapes, `24/24` pairs (`1.39x–2.52x`)
(Rows `<= 1024` stay on `FastNormGatedOnlyBF16` — screen measured `0.87x–0.88x` below `2048` due to under-filling 38 cores.)

| `rows` (`row_length=128`) | `FastNormGatedOnlyBF16` (`us`) | `FastNormGatedOnlySg128BF16` (`us`) | Speedup | Pairs Won |
|---:|---:|---:|---:|---:|
| `2048` | `65.6` | `47.3` | `1.39x` | `4/4` |
| `4096` | `85.7` | `60.1` | `1.43x` | `4/4` |
| `8192` | `140.4` | `83.3` | `1.68x` | `4/4` |
| `16384` | `234.7` | `115.4` | `2.03x` | `4/4` |
| `32768` | `439.0` | `199.2` | `2.20x` | `4/4` |
| `65536` | `650.6` | `258.0` | `2.52x` | `4/4` |

## 3. Apple M2 Max (G14C B1) Native-GQA `bf16 A_log` GDN Coalesced Decode (`806` vs `742`) — 4-Pair ABBA

- **Isolated `mx.fast.gdn_conv_delta_update` (`Hk=16, Hv=32`, `bf16 A_log`, 32x chained GPU reps):**
  - `GatedDeltaDecodeConvNormBF16PfGqa` (`742`, `MLX_OMARCHY_GDN_COALESCED=0`): `77.2 us`
  - `GatedDeltaDecodeConvNormBF16Sg32Fast` (`806`, default-ON): **`54.9 us` (`1.41x`, `4/4` unanimous pairs)**.
- **End-to-End `Qwen3.8-9B-mlx-4Bit` 64-token Decode (4-pair interleaved ABBA, `A B B A A B B A`):**
  - `MLX_OMARCHY_GDN_COALESCED=0` (`PfGqa`): `42.13 tok/s` (`23.739 ms/tok`)
  - Default-ON (`Sg32Fast`): **`43.84 tok/s` (`22.809 ms/tok`, `+4.08%` / `-0.930 ms/tok`, `4/4` unanimous pairs)**.
- **Numerics / Greedy Parity (`Qwen3.8-9B-mlx-4Bit`, real English prompt):**
  - Step-1 logit diff (`PfGqa` vs `Sg32Fast`): `max_abs = 0.0938`, `mean_abs = 0.019809` (comparable to RADV GFX1201's `0.19` in `device.h:1084`).
  - Greedy tokens from step 1: **`64/64` identical tokens** (`first_greedy_diff_step = 64/64`); on the post-warmup steps `5..68` window in the 8-leg ABBA each arm is deterministic (`1` unique digest per arm across all 4 legs, differing past step 64).
