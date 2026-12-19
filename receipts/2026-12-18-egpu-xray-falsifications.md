# Dual-eGPU Coreglass xray profiles and falsifications (RTX 5060 Ti + Arc Pro B60)

Receipts-only record of live Coreglass xray traces, 0-ULP checks, and falsified kernel candidates on two discrete eGPUs attached to an aarch64 Linux host (`7.3.0-6-2-egpu-ARCH`). None of the candidates below are defaulted on in this PR.

## Environment and provenance

- **Host:** `<egpu-host>` (aarch64 Linux, kernel `7.3.0-6-2-egpu-ARCH`, Python 3.14, `mlx_lm 0.32.0`)
- **Arc Pro B60:** `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` (`xe`, `vulkan-intel 1:26.3.1-3`, `Mesa 26.3.1-arch1.3`, `device_local_memory: 25400705024`, `timestamp_period_ns: 52.083332`)
- **RTX 5060 Ti:** `NVIDIA GeForce RTX 5060 Ti` (`nvidia`, `nvidia-utils 620.73.04-1`, `device_local_memory: 17103323136`, `timestamp_period_ns: 1.0`)
- **Source base commit:** `87d17c206` (`mlx.lock`: upstream MLX `v0.33.0`, `e3bfb83227`)
- **Diag trace wheel:** `0.32.4.dev202612162331+diag.d8a0937`
- **Serialization:** `flock -x -w 30 /tmp/m1-gpu.lock` inside `env -i PATH=/usr/bin:/bin HOME="$HOME"`

`scripts/mlx_provenance.py` output for the `0.33.0` release wheels (all `verified=match`, `version_match=true`):

| Label | `mlx_omarchy` version | Wheel SHA-256 | `mlx/lib/libmlx.so` SHA-256 | `mlx.core` extension SHA-256 |
| --- | --- | --- | --- | --- |
| `base` | `0.33.0.dev202612190100+base.87d17c2` | `34976b062df0e00f71ab6b90be4d98cf019b79d6fe2f9c563b7a5f660e93e7c9` | `617a61fc6a0f92ab9337aa83d33ba2fb27934000251b8f0d0682bb74654a9d97` | `13f7ad0ae6852ee4f5d60fefa98e245a04366e885c4c65b9dcb1d9c79fcb577a` |
| `nvopt1` | `0.33.0.dev202612190124+nvopt1.87d17c2` | `8e75bcb4d598e20e0ea37a48ea122b8c30d219b000b23b9f11cdc5b60b1d05af` | `00d98e7ffaa30f088e1e1bb69ce2397535e02556d942c185214b7d79e917f42a` | `13f7ad0ae6852ee4f5d60fefa98e245a04366e885c4c65b9dcb1d9c79fcb577a` |

`b60opt1` (`0.33.0.dev202612190104+b60opt1.87d17c2`) carried the experimental 4-loop `copy_general.comp` change alongside the MoE shader edit and was removed after `Qwen3-4B-4bit` `N=2048` regressed.

## 1. Coreglass xray baseline highlights (`diag.d8a0937`)

Summarized via `python3 -m coreglass xray <trace.ndjson> --summary --top 30`:

- **Arc Pro B60, `Qwen1.5-MoE-A2.7B-Chat-4bit`** (`32` tok, `med_inter_token_ms = 32.78`, `ids_sha256_16 = 6a17923f469e8c61`):
  - `#7 gpu MoeRegTopkRenormF16: 57.19 ms (5.1%) 815 spans, avg 70.2 us`
  - `#9 gpu CopyGeneralU32: 38.91 ms (3.5%) 1630 spans, avg 23.9 us`
  - `#11 gpu SliceUpdatePairU128: 27.89 ms (2.5%) 816 spans, avg 34.2 us`
- **Arc Pro B60, `Qwen3-4B-4bit`** (`24` tok, `med_inter_token_ms = 28.32`, `ids_sha256_16 = f4e487601f332438`):
  - `#3 gpu FastRopeNormAppleBF16W128: 55.49 ms (8.9%) 1800 spans, avg 30.8 us`
  - `#6 gpu SdpaDecodeOnlineSg32BF16Hd128: 25.29 ms (4.1%) 900 spans, avg 28.1 us`
  - `#8 gpu SliceUpdatePairU128: 23.89 ms (3.8%) 936 spans, avg 25.5 us`
  - `#9 gpu CopyGeneralBF16: 14.65 ms (2.4%) 72 spans, avg 203.4 us`
- **Arc Pro B60, `Qwen3.8-9B-mlx-4Bit`** (`24` tok, `med_inter_token_ms = 36.13`, `ids_sha256_16 = 50b29034e810e444`):
  - `#7 gpu FastRopeNormBF16: 23.16 ms (2.5%) 415 spans, avg 55.8 us`
  - `#9 gpu CopyGeneralU128: 10.89 ms (1.2%) 334 spans, avg 32.6 us`
  - `#10 gpu CopyGeneralBF16: 10.34 ms (1.1%) 40 spans, avg 258.4 us`
  - `#11 gpu SdpaDecodeOnlineSg32BF16Hd256: 8.61 ms (0.9%) 200 spans, avg 43.1 us`
- **RTX 5060 Ti, `Qwen3-4B-4bit`** (`24` tok, `med_inter_token_ms = 20.46`, `ids_sha256_16 = f4e487601f332438`):
  - `#5 gpu SdpaDecodeOnlineSg32BF16Hd128: 24.53 ms (11.3%) 900 spans, avg 27.3 us`
  - `#9 gpu CopyGeneralBF16: 5.32 ms (2.5%) 72 spans, avg 73.8 us`
  - `#10 gpu FastRopeNormPairAppleBF16: 4.39 ms (2.0%) 900 spans, avg 4.9 us`
  - `#11 gpu FastRopeNormBF16W128: 1.61 ms (0.7%) 71 spans, avg 22.6 us`
- **RTX 5060 Ti, `Qwen3.8-9B-mlx-4Bit`** (`24` tok, `med_inter_token_ms = 29.44`, `ids_sha256_16 = 50b29034e810e444`):
  - `#12 gpu FastRopeNormPairAppleBF16: 2.43 ms (0.5%) 200 spans, avg 12.1 us`
  - `#14 gpu CopyGeneralU128: 2.20 ms (0.5%) 334 spans, avg 6.6 us`

## 2. RTX 5060 Ti `FastRopeNormPairSg128BF16` — numeric divergence at `T >= 64`

In the 29-case digest suite (`nv5060_verify.py dump`), `base.87d17c2` vs `nvopt1.87d17c2` matched on all 23 non-pair cases and all `T = 1, 11, 16` pair cases, but diverged on all 6 pair cases with `T >= 64`:

| Case | `base.87d17c2` | `nvopt1.87d17c2` (`PAIR_SG128=1`) |
| --- | --- | --- |
| `rope_norm_pair_q_T64` | `d185982d3fb27f89` | `e4598df8212191d0` |
| `rope_norm_pair_k_T64` | `969169595a8a0d01` | `877412d87b822978` |
| `rope_norm_pair_q_T512` | `a1f7ba2e04e59128` | `22191c3154da4e0b` |
| `rope_norm_pair_k_T512` | `d9e17416ca9d0f53` | `bc273b8121f08885` |
| `rope_norm_pair_q_T2048` | `1eec263f9b8f2ee1` | `5bac5dd028037e33` |
| `rope_norm_pair_k_T2048` | `01db166bffd06308` | `88a6f45401a820a4` |

Setting `MLX_OMARCHY_ROPE_NORM_PAIR_SG128=0` restored `29/29` bit-exact matches against `base.87d17c2`. Isolated comparison at `T = 64`:

- `W128`: `854fcb697a5e485b f360c39fac1a8fb6`
- `SG128`: `854fcb697a5e485b f360c39fac1a8fb6`
- `PAIR_W64`: `854fcb697a5e485b f360c39fac1a8fb6`
- `PAIR_SG128`: `d15a802cc657809f 675e242c295a4886` (`26 / 262144` elements differ, `max_u16_diff = 8`; first 5 differing coordinates: `(0, 0, 40, 12)` `0xbea5 -> 0xbea6`, `(0, 1, 40, 12)` `0x3dd0 -> 0x3dcf`, `(0, 2, 40, 76)` `0x3dc8 -> 0x3dcc`, `(0, 5, 40, 76)` `0x3dbc -> 0x3dc0`, `(0, 6, 40, 12)` `0xbf90 -> 0xbf8f`).

Decision: keep `FastRopeNormPairSg128BF16` off on RTX 5060 Ti.

## 3. RTX 5060 Ti `FastRopeNormSg128BF16` — 0-ULP micro/diag win, not default-on in `0.33.0` E2E

Single-tensor `FastRopeNormSg128BF16` is 0-ULP bit-exact across all digest cases and end-to-end greedy IDs and logprobs, and substantially faster in microbenchmarks and diag-instrumented runs:

- **Microbenchmark ABBA (`base.87d17c2` vs `nvopt1.87d17c2`, `nv5060_verify.py bench`):**
  - `RopeNormSingle_T11`: `25.27 -> 24.37 us` (`1.037x`)
  - `RopeNormSingle_T64`: `32.66 -> 29.57 us` (`1.104x`)
  - `RopeNormSingle_T512`: `120.03 -> 73.73 us` (`1.628x`)
  - `RopeNormSingle_T2048`: `294.07 -> 181.69 us` (`1.619x`)
- **Diag GPU profile (`diag.d8a0937`, `Qwen3-4B-4bit`, `2048/12`, P0 `2962/2955 MHz`, `40.93/41.85 W`, `ids_sha256_16 = 7457d2537dcd2106`):**
  - `SG128=0`: `FastRopeNormBF16W128 n=4544 sum=471.07 ms med=108.4 us`, `prefill_s = 11.002204`, `decode_s = 0.340536`
  - `SG128=1`: `FastRopeNormSg128BF16 n=4544 sum=140.60 ms med=14.8 us` (**3.35x total, 7.32x median**), `prefill_s = 10.622350`, `decode_s = 0.337957`

Clean unperturbed `0.33.0` ABBA (`base.87d17c2`, `MLX_OMARCHY_ROPE_NORM_SG128=0` vs `1`, no `--check-logprobs`):

| Workload | `B1 / B2` prefill (`s`, `tok/s`) | `A1 / A2` prefill (`s`, `tok/s`) | Prefill delta | `B1 / B2` decode (`tok/s`) | `A1 / A2` decode (`tok/s`) | Decode delta | `ids_sha256_16` |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| `Qwen3-4B-4bit` `512/64` | `1.024602` (`499.706`) / `1.019373` (`502.269`) | `1.022503` (`500.732`) / `1.015671` (`504.100`) | **+0.29%** | `118.845` / `120.201` | `120.305` / `120.534` | **+0.75%** | `6560f4d1a2412cfc` |
| `Qwen3-4B-4bit` `2048/64` | `3.909916` (`523.796`) / `3.918628` (`522.632`) | `4.352267` (`470.559`) / `3.975304` (`515.181`) | **-5.80%** | `108.492` / `108.362` | `110.946` / `108.788` | **+1.33%** | `524d15d4e16bbe59` |
| `Qwen3.8-9B-mlx-4Bit` `512/64` | `6.554356` (`78.116`) / `6.974447` (`73.411`) | `6.613824` (`77.414`) / `6.586943` (`77.730`) | **+2.39%** (overlapping) | `74.333` / `74.816` | `74.568` / `74.485` | **-0.06%** | `4d5da55bacd59232` |

In a separate single-leg screen on `Qwen3-4B-4bit` `2048/64` when prefill sat near `5.0 s`, toggling prefill work budget off moved `sg0` from `4.992249 s` (`410.236 tok/s`) to `4.297722 s` (`476.531 tok/s`), while `sg1` stayed at `5.021375 s` / `5.056463 s`. Note also that enabling `--check-logprobs` copies full float32 vocab logprobs per decode step over the link and halves `Qwen3-4B-4bit` decode throughput (`~100 -> ~50 tok/s`), so parity runs and timing runs must stay separate.

Decision: keep `FastRopeNormSg128BF16` behind its opt-in flag on RTX 5060 Ti.

## 4. RTX 5060 Ti `SdpaDecodeOnlineSg32BF16Hd128` prefetch + `score > m_i` branch — falsified

Tested in `nvopt1.87d17c2` vs `base.87d17c2` (`nv5060_verify.py bench`, `B1 A1 B2 A2`):

| Case | `B1` (`us`) | `A1` (`us`) | `B2` (`us`) | `A2` (`us`) | Mean `B -> A` | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SDPA_32Q_8KV_k32` | `27.33` | `25.48` | `24.37` | `25.39` | `25.85 -> 25.43` | `1.016x` |
| `SDPA_32Q_8KV_k512` | `31.88` | `30.33` | `28.17` | `29.79` | `30.02 -> 30.06` | `0.999x` |
| `SDPA_32Q_8KV_k2048` | `44.75` | `44.72` | `41.23` | `43.81` | `42.99 -> 44.27` | **`0.971x`** |
| `SDPA_32Q_8KV_k4096` | `89.71` | `91.63` | `84.15` | `87.70` | `86.93 -> 89.66` | **`0.970x`** |
| `SDPA_32Q_8KV_k8192` | `134.45` | `143.19` | `130.12` | `139.59` | `132.28 -> 141.39` | **`0.936x`** |
| `SDPA_32Q_8KV_k16384` | `259.75` | `288.90` | `256.89` | `286.72` | `258.32 -> 287.81` | **`0.898x`** |
| `SDPA_16Q_4KV_k2048` | `35.59` | `34.51` | `32.77` | `34.35` | `34.18 -> 34.43` | `0.993x` |
| `SDPA_16Q_4KV_k8192` | `90.81` | `93.01` | `86.46` | `93.02` | `88.63 -> 93.02` | **`0.953x`** |

Decision: reverted.

## 5. RTX 5060 Ti `SdpaDecodeSplit` screen (`base.87d17c2`, with `--check-logprobs`)

Single-leg screen on `Qwen3-4B-4bit`:

| Run | `prefill_s` | `decode_s` | `decode_tps` | `ids_sha256_16` | `logprobs_sha256_16` |
| --- | ---: | ---: | ---: | --- | --- |
| `q4b2048-base` | `4.318933` | `1.290065` | `48.835` | `524d15d4e16bbe59` | `140026aaad43105e` |
| `q4b2048-split` | `5.019504` | `1.331746` | `47.306` | `524d15d4e16bbe59` | `025c30536007561e` |
| `q4b2048-splitpv` | `5.306353` | `1.443764` | `43.636` | `524d15d4e16bbe59` | `07822f9b33e7c4c6` |
| `q4b2048-bk64` | `5.048133` | `1.286024` | `48.988` | `524d15d4e16bbe59` | `52df564a6133169d` |
| `q4b8192-base` | `26.037893` | `1.495324` | `42.131` | `53d9a1cfbebc4ee3` | `8242bfbb502b5983` |
| `q4b8192-bk64` | `25.242376` | `1.456175` | `43.264` | `53d9a1cfbebc4ee3` | `8517bee72d76d3d4` |

Decision: `SdpaDecodeSplit` changes float32 logprobs (not 0-ULP) and stays off by default.

## 6. Arc Pro B60 `copy_general.comp` 4-loop specialization — falsified

Duplicating four `while` loops for `dims = 1..4` in `copy_general.comp` (`b60opt1.87d17c2`) matched `13/13` bit-exact digests and cut Mesa Jay simulated cycles from `62234` (`128 instrs, 1888 code size, 15 sends, 2 loops`) to `32975` (`488 instrs, 6672 code size, 27 sends, 7 loops`), but bloated instruction count and regressed large copies and end-to-end `Qwen3-4B-4bit` prefill:

- **Microbenchmark ABBA (`base.87d17c2 -> b60opt1.87d17c2`):**
  - `CopyBF16_T0213_4d_262144`: `49.847 -> 46.503 us` (`1.072x`, `21.04 -> 22.55 GB/s`)
  - `CopyU128_1x32x512x128_T0213_bf16`: `51.151 -> 48.721 us` (`1.050x`, `164.06 -> 172.20 GB/s`)
  - `CopyU128_1x8x2048x128_T0213_bf16`: `49.994 -> 49.040 us` (`1.019x`, `167.80 -> 171.12 GB/s`)
  - `CopyU128_bcast_1x16x512x128_bf16`: `42.877 -> 42.843 us` (`1.001x`, `97.82 -> 97.91 GB/s`)
  - `CopyU128_1x4x16x32_T0213_bf16`: `28.983 -> 29.367 us` (`0.987x`)
  - `CopyU128_1x32x128x128_T0213_bf16`: `41.789 -> 43.197 us` (`0.967x`, `50.19 -> 48.55 GB/s`)
  - `CopyU128_1x32x2048x128_T0213_bf16`: `133.334 -> 136.130 us` (`0.979x`, `251.66 -> 246.50 GB/s`)
- **End-to-end `Qwen3-4B-4bit` (`2048/64`, `ids_sha256_16 = 524d15d4e16bbe59`, `logprobs_sha256_16 = cf4b8fcc1571eebd`):**
  - `B1 / B2`: `7.703295 s` (`265.860`) / `7.701362 s` (`265.927`)
  - `A1 / A2`: `7.883090 s` (`259.797`) / `7.978811 s` (`256.680`)
  - Mean prefill: `265.894 -> 258.239 tok/s` (**-2.88%**).

Decision: reverted before shipping the `MoeRegTopkRenormF16/BF16` PR (`b60opt2.87d17c2`).

## Gates

- `python3 proofs/verify_pin.py`: `13 source pins match`
- `python3 scripts/ci/fused_parity_gate.py check`: `fused-parity: 51 gated kernels, 4 tolerances, 151 unverified`
