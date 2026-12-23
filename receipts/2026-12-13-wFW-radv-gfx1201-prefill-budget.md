# RADV GFX1201 (AMD Radeon RX 9070) — `prefill_budget = 10000` Calibration & W2-PIPE Falsification Receipt

- **Date:** 2026-12-13
- **Hardware:** AMD Radeon RX 9070 (`RADV GFX1201`, external GPU over USB4/PCIe, quiet freshly rebooted system, `gpu_busy_percent = 0`)
- **Software stack:** Linux `7.3.0-6-1-egpu-ARCH`, Mesa `26.3.1-arch1.3` (`radeon_icd.json`), Vulkan API `1.4.363`
- **Measured wheels:**
  - Dose-response sweep: `mlx-omarchy 0.32.4.dev202612130306+d97c14073` (stock `GFX1201` row `{40000}`)
  - 4-pair interleaved ABBA: `mlx-omarchy 0.32.4.dev202612131426+728a592` (built on post-#2313 `origin/main` `2c3c41ce994` with env-gated W2-PIPE probes left OFF, so all default kernels and `encoder.h` are byte-identical to `origin/main`; env-proxied via `MLX_OMARCHY_BATCH_WORK=40000` vs `=10000` on prefill timing `t_pf - t0`).
- **Models:** `Qwen3-4B-4bit` (`36L, D=2560`) and `Qwen3.8-9B-mlx-4Bit` (`qwen3_5`, 24 GDN + 8 full-attn `D=4096`)

## 1. Dose-Response Sweep (`MLX_OMARCHY_BATCH_WORK` on quiet RX 9070)

Prefill (`pf512` & `pf2048`, tok/s) — smaller submits overlap RADV host command recording with RX 9070 GPU execution:

| Workload | `5000` | `10000` | `15000` | `20000` | `40000` (shipped) |
|---|---:|---:|---:|---:|---:|
| `Qwen3-4B-4bit pf512` | 2378.3 | **2292.2** (+9.5%) | 2199.0 | 2205.2 | 2093.3 |
| `Qwen3-4B-4bit pf2048` | 4379.9 | **4476.7** (+1.6%) | 4390.9 | 4519.2 | 4408.1 |
| `Qwen3.8-9B pf512` | 1513.1 | **1459.7** (+4.2%) | 1419.3 | 1390.2 | 1400.5 |
| `Qwen3.8-9B pf2048` | 2094.5 | **2148.6** (+0.3%) | 2159.7 | 2170.3 | 2142.2 |

Decode (`Qwen3-4B-4bit`, `ctx=512`, 64 decode tokens): `40000 = 118.83`, `80000 = 109.19`, `120000 = 119.45`, `160000 = 119.78` tok/s -> decode `budget` stays `40000`.
`prefill_budget = 10000` sits at the knee that beats `40000` across both `pf512` and `pf2048` without `5000`'s dip on `pf2048`.

## 2. Matched 4-Pair Interleaved ABBA (`MLX_OMARCHY_BATCH_WORK=40000` vs `=10000`)

Fresh process per leg, 0.35s `2048x2048` BF16 matmul clock anchor + 64-token warmup, alternating pair order (`40k->10k`, `10k->40k`, `40k->10k`, `10k->40k`). Scheduling-only change: **0-bit identical greedy token digests on every single leg**.

| Workload | `40000` Median (tok/s) | `10000` Median (tok/s) | Median Delta | Pair Wins | Raw `40000` Legs (tok/s) | Raw `10000` Legs (tok/s) | Greedy Digest[:16] |
|---|---:|---:|---:|---:|---|---|---|
| `Qwen3-4B-4bit pf512` | 1545.61 | **1785.49** | **+15.52%** | **4/4** | `1570.78, 1627.14, 1509.64, 1520.43` | `1778.18, 1792.79, 1820.83, 1769.78` | `653ff83c90036fe7` |
| `Qwen3-4B-4bit pf2048` | 3461.29 | **3557.38** | **+2.78%** | **4/4** | `3495.52, 3435.08, 3461.51, 3461.07` | `3532.40, 3582.36, 3628.86, 3485.81` | `44a4ce98f171efd7` |
| `Qwen3.8-9B pf512` | 1109.93 | **1137.78** | **+2.51%** | 2/4 | `1112.39, 1157.20, 1107.46, 1103.47` | `1098.82, 1146.03, 1129.52, 1191.53` | `83d6c5a6679041be` / `f00874e27a026d29` |
| `Qwen3.8-9B pf2048` | 1972.42 | 1967.70 | -0.24% | 2/4 | `1981.56, 1970.10, 1967.78, 1974.75` | `1958.16, 1975.68, 1974.76, 1960.64` | `7afc50bd4381a759` |

*(Note: `Qwen3-4B-4bit pf512` shows zero overlap: `min(10000) = 1769.78 > max(40000) = 1627.14`. `Qwen3.8-9B pf512` pair3 used `gen_n=8` in a separate closing run, matching `40k` and `10k` digests identically within every pair.)*

## 3. Falsified RADV GFX1201 `QMM_W2_PIPE` Decode Probe Arms (Not Shipped)

In the same quiet session (`wheel +728a592`), 4 new double-buffered `QMM_W2_PIPE=1` Q4 decode tiles were compiled, dispatch-traced, and screened against stock `origin/main` (all produced identical greedy digests, but all failed to beat baseline due to VGPR occupancy drops on RDNA4):

- `QmmVecQ4SwigluBF16R2S32W2FastP2`: `Qwen3.8-9B` `75.59` vs `77.94/78.60 tok/s` (**-3.4%**, falsified); `Qwen3-4B` `111.83` vs `126.76` (falsified).
- `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3MP2`: `Qwen3.8-9B` `74.03` vs `77.94/78.60 tok/s` (**-5.4%**, falsified).
- `QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4MP2`: `Qwen3.8-9B` `74.39` vs `77.94/78.60 tok/s` (**-5.0%**, falsified).
- `QmmVecQ4ResNormBF16R2S32W2VecUpFastD2560P2 + Multi3M R2S32`: 4-pair ABBA on `Qwen3-4B` `pair0 +4.57%`, `pair1 -9.45%`, `pair2 +0.05%`, `pair3 -3.13%` (flat/negative, falsified).

None of these 4 probe shaders are shipped; only the proven `{"GFX1201", 40000, 10000}` calibration row in `encoder.h` is included in this PR.
