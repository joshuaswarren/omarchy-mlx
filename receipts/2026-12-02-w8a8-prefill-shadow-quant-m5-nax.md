# M5 Max NAX `16x16x16` `s8s8->s32` W8A8 Prefill-Only Shadow Quant Receipt

## Summary

Prefill-only W8A8 shadow quantization (`QuantizeInt8Act`, `Int8MatmulS8Coop16Op`,
`GatherInt8MatmulS8Coop16Op` with exact `Int8MatmulF32CoopDirectOp` /
`GatherInt8MatmulF32CoopOp` / `GatherInt8MatmulTileOp` fallbacks) was validated
end-to-end on Apple M5 Max (G17C B1) running the Borealis Vulkan driver with
`VK_KHR_cooperative_matrix` `16x16x16` `SINT8xSINT8->SINT32` enabled via a
side-by-side ICD (`VK_ICD_FILENAMES` only).

Key results on `mlx-community/Inkling-2-Mini-4bit` (`group=128`,
`DEFAULT_MIN_PREFILL_TOKENS=256`):

- **C++ test suite live on M5 Max**: `omarchy_int8_matmul_tests` passes **8/8
  test cases (29,588/29,588 assertions)** on both the M5 NAX `16x16x16`
  `s8s8->s32` path and the `MLX_OMARCHY_INT8_NAX=0` fallback path.
- **Kernel microbenchmark (M5 Max, 0-ULP bit-exact across all 6 shapes)**:
  `GatherInt8MatmulS8Coop16Op` runs **1.68-1.71x faster** than the `8x8x8 f32`
  coopmat fallback and **1.35-1.44x faster** than 4-bit `gather_qmm` on Inkling
  128-expert shapes (`bit_exact=True` against exact `int32` tile reference).
- **6-length crossover sweep (`64..1024`, with PR #1470 `GatherQmmTileFp` active
  on the 4-bit baseline)**: crossover is **256 tokens** (`L=64` 0.693x, `L=128`
  1.014x, **`L=256` 1.387x**, `L=384` 1.098x, `L=512` 1.082x, `L=1024` 1.070x).
- **Matched 4-arm ABBA (`A1_4bit`, `B1_w8a8`, `B2_w8a8`, `A2_4bit`,
  `min_prefill=256`)**:
  - Zero regression on short/medium prompts (`eng` 1.008x, `code` 1.001x,
    `chat` 1.000x; all `KLD=0.000000`, `top1=100.0%`, `64/64` identical decode
    tokens).
  - `long512` (838 prompt tokens) improves **84.0 -> 90.7 tok/s (1.080x,
    9,979.4 -> 9,240.8 ms)** on top of PR #1470 `GatherQmmTileFp` (and **46.7 ->
    65.8 tok/s, 1.409x** on the pre-#1470 non-NAX baseline), with
    **`KLD_mean=0.000308`**, **`KLD_last=0.001733`**, **`top1=100.0%`**, and
    **`64/64` bit-identical decode tokens**.
  - Decode throughput remains flat across all 4 prompts (`0.995-1.004x`),
    confirming decode executes exclusively on the 4-bit weights.
- **Vulkan reopen**: `REOPEN_OK 0.32.4.dev202612020312+cff803c 2.0`.

## Environment & Provenance

| Field | Value |
| --- | --- |
| Hardware | Apple M5 Max (G17C B1), 128 GB unified memory (`host-m5`) |
| Kernel | `Linux <host-m5> 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64 GNU/Linux` |
| Vulkan API | `1.4.363` |
| Vulkan Device | `Apple M5 Max (G17C B1)` |
| Vulkan Driver | `Borealis` — `Mesa 26.3.0-devel (git-e087c101e3), Borealis, derived from Honeykrisp` |
| Side-by-side ICD | `VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json` (no system Mesa replacement) |
| Source commit (M5 measurement) | `cff803cdb01a` (rebased on `963e49d03` incl. PR #1470 `GatherQmmTileFp`; branch head merges `deb562351` incl. PR #1471 `InklingMoeRouterTopKSg32F32`) |
| Sealed wheel | `mlx_omarchy-0.32.4.dev202612020312+cff803c-cp314-cp314-linux_aarch64.whl` |
| Wheel SHA-256 | `c7773d4a95032dab0ff1ac3792a0b0642002abee87151324f6858113345b0a77` |
| `libmlx.so` SHA-256 | `575bf0144ef725a28fb7223261e76dfbf53be2bc6e1b087ca66933d927e983c7` (`RECORD` match: `True`) |
| `mlx/core...so` SHA-256 | `b759d7ed464346fc1f76ec44ea278713d90dd137439a584d02cdc7349ad11d39` (`RECORD` match: `True`) |
| Model | `mlx-community/Inkling-2-Mini-4bit`, snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` |
| Quantization | Base: 4-bit decode weights (`17.31 GB`, 153 dense + 40 MoE layers). Shadow: symmetric per-channel `int8` weights (`group=128`, `21.54 GB`: `20.38 GB` MoE + `1.11 GB` dense, built in `29.29 s` on GPU, `42.01 GB` active memory within `52.37 GB` budget). |
| Run timestamps (UTC) | `2026-12-02T03:35:31Z` to `2026-12-02T03:41:05Z` |

### Exact Commands

```bash
VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json ./omarchy_int8_matmul_tests
VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json MLX_OMARCHY_INT8_NAX=0 ./omarchy_int8_matmul_tests

VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json \
  MLX_OMARCHY_NO_MLXLM_WARNING=1 \
  python bench_w8a8_prefill_abba.py \
    --model <hf-cache>/models--mlx-community--Inkling-2-Mini-4bit/snapshots/9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 \
    --out out-m5/m5_w8a8_g128_abba.json \
    --group 128 \
    --crossover-lengths 64,128,256,384,512,1024 \
    --min-prefill 0 \
    --n-decode 64

# Vulkan reopen check
VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json python -c \
  "import mlx.core as mx; a = mx.ones((64, 64), dtype=mx.bfloat16); mx.eval(a + a); print('REOPEN_OK', mx.__version__, float((a+a)[0,0].item()))"
```

## Verification Gates

### 1. Live M5 C++ Tests & Feature-Chain Contract

| Suite | Target / Driver | Result |
| --- | --- | --- |
| `omarchy_int8_matmul_tests` (NAX ON) | Apple M5 Max (G17C B1), Borealis NAX ICD | **8/8 test cases, 29,588/29,588 assertions PASS** |
| `omarchy_int8_matmul_tests` (`MLX_OMARCHY_INT8_NAX=0`) | Apple M5 Max (G17C B1), Borealis NAX ICD | **8/8 test cases, 29,588/29,588 assertions PASS** |
| `omarchy_feature_chain_tests` | Lavapipe (branch head `107b93708`, `shaderInt8` gated on `cooperative_matrix_s8_16` and whitelisted) | **1/1 test case, 38/38 assertions PASS** |
| `omarchy_int8_matmul_tests` | Lavapipe (branch head `107b93708`) | **8/8 test cases, 29,588/29,588 assertions PASS** |
| `omarchy_sdpa_split_tests` | Lavapipe (branch head `107b93708`, incl. PR #1471 `InklingMoeRouterTopKSg32F32`) | **24/24 test cases, 88,030/88,030 assertions PASS** |

### 2. Backend Dispatch Trace Proof (`MLX_OMARCHY_TRACE_DISPATCH=1`)

Dense `(64, 256) x (64, 256)` and sorted MoE `E=4, B=64, N=64, K=256` on `cff803c`
under `VK_ICD_FILENAMES=<nax-icd>/asahi_icd.json` (zero CPU tensor dispatches):

- **NAX ON (default on M5 G17C)**:
  - `kernel=907` (`QuantizeInt8ActBF16Op`, `gx=128`)
  - `kernel=911` (`Int8MatmulS8Coop16Op`, `gx=1 gy=1 gz=1`) — native `16x16x16` `s8s8->s32` cooperative matrix
  - `kernel=912` (`GatherInt8MatmulS8Coop16Op`, `gx=1 gy=2 gz=1`) — native `16x16x16` `s8s8->s32` cooperative matrix
- **Fallback (`MLX_OMARCHY_INT8_NAX=0`)**:
  - `kernel=907` (`QuantizeInt8ActBF16Op`, `gx=128`)
  - `kernel=908` (`Int8MatmulF32CoopDirectOp`, `gx=1 gy=2 gz=1`) — `8x8x8 f32` cooperative matrix fallback
  - `kernel=909` (`GatherInt8MatmulF32CoopOp`, `gx=1 gy=2 gz=1`) — `8x8x8 f32` cooperative matrix fallback

### 3. M5 Max NAX Kernel Microbenchmark & 0-ULP Bit-Identity

| Shape | 4-bit (`ms` / TF/s) | W8A8 Fallback `NAX=0` (`ms`) | W8A8 NAX `s8x16` (`ms` / TIOP/s) | NAX vs Fallback | W8A8 NAX vs 4-bit | 0-ULP Bit-Exact |
| --- | --- | --- | --- | --- | --- | --- |
| `dense_512x2304x2304` | `2.372` / `2.29` | `4.684` | `3.789` / `1.43` | `1.24x` | `0.63x` | `True` (NAX vs fallback) |
| `dense_512x4096x4096` | `6.327` / `2.72` | `13.781` | `12.523` / `1.37` | `1.10x` | `0.51x` | `True` (NAX vs fallback) |
| `dense_256x12288x4096` | `9.872` / `2.61` | `19.992` | `15.692` / `1.64` | `1.27x` | `0.63x` | `True` (NAX vs fallback) |
| `moe_e128_b4096_2304x2304` | `59.013` / `0.74` | `70.354` | `41.115` / `1.06` | **`1.71x`** | **`1.44x`** | `True` (NAX vs exact `int32` tile) |
| `moe_e128_b4096_2304x1152` | `29.357` / `0.74` | `35.811` | `20.912` / `1.04` | **`1.71x`** | **`1.40x`** | `True` (NAX vs exact `int32` tile) |
| `moe_e128_b2000_2304x2304` | `41.684` / `0.51` | `51.844` | `30.820` / `0.69` | **`1.68x`** | **`1.35x`** | `True` (NAX vs exact `int32` tile) |

### 4. M5 Max Prefill Crossover Sweep (`L = 64..1024`)

Measured on `Inkling-2-Mini-4bit` (`cff803c`, with PR #1470 `GatherQmmTileFp`
active on the 4-bit baseline) with W8A8 shadow forced on (`min_prefill=16`):

| Prompt Length (`L`) | 4-bit Prefill (`tok/s` / `ms`) | W8A8 NAX Prefill (`tok/s` / `ms`) | Speedup (`W8A8 / 4-bit`) | Gate (`min=256`) |
| --- | --- | --- | --- | --- |
| `64` | `43.5` / `1,471.4` | `30.1` / `2,124.0` | `0.693x` | OFF (4-bit) |
| `128` | `46.7` / `2,742.6` | `47.3` / `2,704.6` | `1.014x` | OFF (4-bit) |
| **`256`** | `47.5` / `5,389.7` | **`65.9` / `3,886.7`** | **`1.387x`** | **ON (W8A8 NAX)** |
| `384` | `72.7` / `5,282.3` | `79.8` / `4,812.2` | **`1.098x`** | ON (W8A8 NAX) |
| `512` | `81.0` / `6,323.8` | `87.6` / `5,846.0` | **`1.082x`** | ON (W8A8 NAX) |
| `1024` | `90.7` / `11,286.4` | `97.1` / `10,545.8` | **`1.070x`** | ON (W8A8 NAX) |

Auto-selected crossover threshold (`first L with >= 1.05x`): **`256` tokens**
(`DEFAULT_MIN_PREFILL_TOKENS = 256` in `serve/mlx_omarchy_serve/w8a8_prefill.py`).

### 5. Matched 4-Arm ABBA, KLD, and 64-Token Decode SHAs

Procedure: single idle M5 Max host (`host-m5`), single boot, one warmup prompt
prior to timing, interleaved 4-arm order `A1_4bit -> B1_w8a8 -> B2_w8a8 ->
A2_4bit` (`min_prefill=256`, `group=128`, 64 greedy decode tokens per prompt,
KLD computed over last 32 prefill positions in `float64` against `A1_4bit`).

| Prompt (`tokens`) | 4-bit Prefill (`tok/s` / `ms`) | W8A8 NAX Prefill (`tok/s` / `ms`) | Prefill Ratio | Decode (`4-bit -> W8A8`, ratio) | `KLD_mean` | `KLD_last` | `JSD_mean` | Top-1 Match | Decode 64-tok Match | 64-tok SHA (4-bit / W8A8) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `eng` (`46`) | `39.6` / `1,162.0` | `39.9` / `1,153.1` | `1.008x` | `8.18 -> 8.14` (`0.995x`) | `0.000000` | `0.000000` | `0.000000` | `100.0%` | `64/64` | `01081d258a6efa13` / `01081d258a6efa13` |
| `code` (`253`) | `47.2` / `5,361.7` | `47.2` / `5,356.5` | `1.001x` | `8.22 -> 8.22` (`0.999x`) | `0.000000` | `0.000000` | `0.000000` | `100.0%` | `64/64` | `20b7976d5b3508c2` / `20b7976d5b3508c2` |
| `chat` (`50`) | `41.3` / `1,211.3` | `41.3` / `1,211.5` | `1.000x` | `8.17 -> 8.15` (`0.997x`) | `0.000000` | `0.000000` | `0.000000` | `100.0%` | `64/64` | `ce23e26dd92cd117` / `ce23e26dd92cd117` |
| **`long512` (`838`)** | `84.0` / `9,979.4` | **`90.7` / `9,240.8`** | **`1.080x`** | `8.11 -> 8.14` (`1.004x`) | **`0.000308`** | **`0.001733`** | `0.000063` | **`100.0%`** | **`64/64`** | `7556f54514ab1b6a` / `7556f54514ab1b6a` |

Per-arm `long512` prefill timings: `A1=9,971.7 ms`, `B1=9,239.9 ms`,
`B2=9,241.7 ms`, `A2=9,987.1 ms` (`0.15%` arm-to-arm drift, confirming thermal
stability).

### 6. Pre-#1470 Non-NAX Baseline Comparison (`62c4958`) & PR #1470 / #1471 Interaction

- **Pre-#1470 / non-NAX reference (`62c4958`, `libmlx.so` SHA-256 `759f01df...`,
  same M5 host + NAX ICD, `8x8x8 f32` coopmat path, `auto_crossover=384`)**:
  - `long512` prefill: `46.7 -> 65.8 tok/s` (**`1.409x`**, `17,942.0 -> 12,731.4 ms`),
    `KLD_mean=0.000470`, `KLD_last=0.002188`, `top1=100.0%`, `64/64` exact
    (`sha=7556f54514ab1b6a`); `eng`/`code`/`chat` flat (`1.000-1.005x`, `64/64`).
- **PR #1470 (`GatherQmmTileFp`) interaction**: `cff803c` includes PR #1470, which
  lifts the 4-bit MoE prefill baseline on `long512` from `46.7` to `84.0 tok/s`
  (kicking in above `L=256`). With `GatherInt8MatmulS8Coop16Op` on M5 NAX, W8A8
  shadow quantization composes cleanly on top of PR #1470: prompts below `256`
  stay on the 4-bit path with zero regression, `L=256` gains **`1.387x`** (`47.5
  -> 65.9 tok/s`), and `L=384..1024` gain **`1.070-1.098x`** on top of PR #1470
  (`long512` reaches **`90.7 tok/s`**, `1.94x` over the pre-#1470 baseline).
- **PR #1471 (`InklingMoeRouterTopKSg32F32`) interaction**: PR #1471 is merged
  into this branch (`deb562351`), keeping `InklingMoeRouterTopKSg32F32` (32-lane
  workgroup pin) and all four W8A8 coopmat kernels (128-lane workgroup pins)
  disjoint in `compute.h` / `compute.cpp` (`check_compute_kernel_wiring.py` OK,
  915 declared kernels). Because W8A8 is strictly prefill-only (`L >= 256` and
  `sorted_indices && indices.size >= min_prefill_tokens * 8`), 1-token decode
  and `L<=8` MTP verify stay on the 4-bit weights and PR #1471's subgroup router
  unmodified.
