# Wide 256-lane (`R2S8`) exact-row `Batch5..8` bf16 decode GEMV

Date: 2026-12-02
Hardware: Apple M1 (`G13G B1`, Honeykrisp) and Apple M5 Max (`G17C B1`, Borealis).
Base commit: `f089a282e9853c75d7865ada7d703473a6c94609` (`origin/main`, includes `#1535`).
Candidate commit: `72333498b90836af0b5f3a9418898d572c787ab0`.

## Motivation

On the M5 Max verify profile (after `GatherQmmFp4WordBF16` landed in `#1535`), the next-largest decode/verify kernel family is `QmmVecQ4WordSubgroupBatch8{W1,}BF16` (`353` dispatches per verify step across `q/v`, `k/g`, `r`, `a`, `o`, and `lm_head`: `26.09 ms` at `verify_L5` and `42.40 ms` at `verify_L8`).

The existing `Batch8{,W1}` kernels use `ROWS_PER_SLOT=2, SLOTS_PER_GROUP=4` (`128` lanes, `8` cols/WG), always keep all `16` row accumulators (`a0..a7`) live even when `rows = 5, 6, 7`, and execute `8` runtime `if (batch > b)` branches inside every `k`-loop iteration and store epilogue.

## Design

Extend `overlay/mlx/backend/omarchy/shaders/qmm_vec.comp` (`QMM_VEC_BATCH`) with `QMM_BATCH_EXACT=1` and `SLOTS_PER_GROUP=8` (`256` lanes, `16` cols/WG, zero LDS, zero barriers) to emit 8 exact-row kernels (`Batch5R2S8`, `Batch6R2S8`, `Batch7R2S8`, `Batch8R2S8` × `{2W, 1W}`):

- Zero inner-loop `if (batch > b)` branches (`OpUGreaterThan = 0` in all 8 compiled SPIR-V modules).
- Exact accumulator count (`10 / 12 / 14 / 16` live floats for `M = 5 / 6 / 7 / 8`) and zero `Function`-scoped scratch variables (`fvars = 0`).
- Identical per-row arithmetic, quad load order, `input_sum` chain, block epilogue FMA, and 32-lane `subgroupAdd` reduction as single-row `QmmVecQ4WordSubgroupBF16` — bit-for-bit identical output.
- Capability-gated on `max_compute_work_group_invocations >= 256 && max_compute_work_group_size[0] >= 256` (`capsim::require_backed`) alongside the existing 256-lane `subgroup_ready` check; live kill switch `MLX_OMARCHY_QMV_BATCH8_WIDE=0` restores the 128-lane `Batch8{,W1}BF16` kernels.

## Environment & Build Provenance

- Hardware / Vulkan device string (runtime): `Apple M1 (G13G B1)` (`sg=32, wg_inv=1024, wg_x=1024`)
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #4 SMP PREEMPT_DYNAMIC Tue Nov 10 06:03:56 UTC 2026 aarch64 GNU/Linux`
- Vulkan / Mesa driver: `omarchy-mlx-vulkan 0.7.54rc4-1` (`VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`, `/usr/lib/omarchy-mlx/vulkan/libvulkan_asahi.so`, ICD `api_version 1.4.362`); host `mesa-aurora` / `vulkan-aurora` `1:26.3.0_devel.20261127.234134.a6853addcd0-1`
- Source commit built into `libmlx.a`: `72333498b90836af0b5f3a9418898d572c787ab0`
- `libmlx.a` sha256: `cdc01a905c05116346a812defb521e3ac1d7a78d0e83613b8aa08d1dd5717bff`
- `omarchy_qmv_batch_tests` ELF BuildID: `a9303c35a661e94bee79fd1f0da1e8bba4a62259`
- `bench_b8wide_prov` binary sha256: `754ac791d3c6e8e90d74dbfaae81123fab8dfaad6fda42035430753fda967d8c`
- Runtime provenance line printed by `bench_b8wide_prov`:
  `PROVENANCE device="Apple M1 (G13G B1)" sg=32 wg_inv=1024 wg_x=1024`
  (This `G13G` ABBA ran via the standalone C++ binary linked directly against `libmlx.a` rather than a Python wheel; the matched `cp314` wheel M5 Max `G17C B1` E2E ABBA will append `mlx.__version__` / `libmlx.so` sha256 provenance upon completion.)
- Timing and thermal procedure: sole-tenant GPU (`FOREIGN-GPU-USED count=0`), settled host (`SETTLE runnable=0.2120 SETTLED`), 3 warmup iterations per arm, 5 timed trials of `80 / 60 / 40 / 40 / 8` back-to-back GPU dispatches (`median` of 5 trials), interleaved 4-arm ABBA (`WIDE=0 -> WIDE=1 -> WIDE=1 -> WIDE=0`) per `(M, shape)` cell to cancel thermal/clock drift; `GPU-TIMEOUTS delta=0`.
- Matched `cp314` wheels built for M5 Max (`G17C B1`) E2E ABBA:
  - Base `+f089a28`: `mlx_omarchy-0.32.4.dev202612021503+f089a28-cp314-cp314-linux_aarch64.whl` (`sha256: ff6b8e9d7826d711ea1fd1a22c7121bbb615e4e05da1d4636f08f10887888d1f`)
  - Cand `+7233349`: `mlx_omarchy-0.32.4.dev202612021507+7233349-cp314-cp314-linux_aarch64.whl` (`sha256: 3ca809a940fc6ec6d42ef7419cf69c9c66981b76ec40af260b65255d365c7d77`)

## SPIR-V verification

Command:
```bash
spirv-val build-tests/mlx/backend/omarchy/shaders/qmm_vec_q4_word_subgroup_batch*_r2s8*.spv
```

All 8 modules passed `spirv-val` with `LocalSize 256 1 1`, `OpVariable Function = 0`, and `OpUGreaterThan = 0`.

## Bit-exact GPU test suite (Apple M1 `G13G B1`)

Command:
```bash
MLX_OMARCHY_QMM_GEOM=2x4 ./omarchy_qmv_batch_tests
```

Result:
- `test cases: 7 | 7 passed | 0 failed | 0 skipped`
- `assertions: 68 | 68 passed | 0 failed` (`Batch5..8R2S8{,W1}` dispatch checks, bit-exactness vs single-row `rows_one_by_one` across `N = 24, 130, 131, 384, 1024, 2304, 3072` × `M = 5, 6, 7, 8`, and `MLX_OMARCHY_QMV_BATCH8_WIDE=0` fallback)
- Zero GPU timeouts (`GPU-TIMEOUTS delta=0`)

## Matched 4-arm ABBA micro-benchmark (`MLX_OMARCHY_QMV_BATCH8_WIDE=0` vs `1`, Apple M1 `G13G B1`)

Command (settled sole-tenant GPU, `FOREIGN-GPU-USED count=0`, `GPU-TIMEOUTS delta=0`):
```bash
sha256sum ./bench_b8wide_prov && ./bench_b8wide_prov
```

Each cell runs a 4-arm ABBA (`WIDE=0 -> WIDE=1 -> WIDE=1 -> WIDE=0`) through `mlx::core::quantized_matmul` linked against `libmlx.a` (`cdc01a905c051163`, commit `72333498b`), with `reps = 80/60/40/40/8` back-to-back dispatches, median of 5 trials per arm, and exact `array_equal` bit-identity verification on both pairs (`eq=1` on all 20/20 cells):

| M | Shape | Calls | `WIDE=0` (`Batch8` `R2S4`) | `WIDE=1` (Exact `R2S8`) | Speedup | Delta | Bit-exact |
|---|---|---:|---:|---:|---:|---:|---|
| 5 | `r 384x2304` (1W) | 48 | 45.0 us | 28.7 us | 1.57x | -36.3% | `eq=1` |
| 5 | `k/g 1024x2304` (1W) | 96 | 56.2 us | 52.1 us | 1.08x | -7.3% | `eq=1` |
| 5 | `q/v 3072x2304` (1W) | 96 | 159.9 us | 147.5 us | 1.08x | -7.8% | `eq=1` |
| 5 | `o 2304x3072` (2W) | 48 | 153.4 us | 140.3 us | 1.09x | -8.5% | `eq=1` |
| 5 | `lm 65536x2304` (1W) | 1 | 3321.4 us | 3034.0 us | 1.09x | -8.7% | `eq=1` |
| **5** | **Weighted total** | **289** | **33.596 ms** | **30.312 ms** | **1.11x** | **-9.8%** | **all `eq=1`** |
| 6 | `r 384x2304` (1W) | 48 | 26.2 us | 25.1 us | 1.04x | -4.0% | `eq=1` |
| 6 | `k/g 1024x2304` (1W) | 96 | 62.7 us | 59.4 us | 1.06x | -5.2% | `eq=1` |
| 6 | `q/v 3072x2304` (1W) | 96 | 178.7 us | 168.9 us | 1.06x | -5.5% | `eq=1` |
| 6 | `o 2304x3072` (2W) | 48 | 175.3 us | 164.2 us | 1.07x | -6.3% | `eq=1` |
| 6 | `lm 65536x2304` (1W) | 1 | 3690.6 us | 3473.2 us | 1.06x | -5.9% | `eq=1` |
| **6** | **Weighted total** | **289** | **36.536 ms** | **34.473 ms** | **1.06x** | **-5.6%** | **all `eq=1`** |
| 7 | `r 384x2304` (1W) | 48 | 28.3 us | 27.4 us | 1.03x | -3.2% | `eq=1` |
| 7 | `k/g 1024x2304` (1W) | 96 | 68.7 us | 66.2 us | 1.04x | -3.6% | `eq=1` |
| 7 | `q/v 3072x2304` (1W) | 96 | 195.7 us | 188.1 us | 1.04x | -3.9% | `eq=1` |
| 7 | `o 2304x3072` (2W) | 48 | 194.5 us | 183.2 us | 1.06x | -5.8% | `eq=1` |
| 7 | `lm 65536x2304` (1W) | 1 | 4080.5 us | 3910.9 us | 1.04x | -4.2% | `eq=1` |
| **7** | **Weighted total** | **289** | **40.166 ms** | **38.439 ms** | **1.04x** | **-4.3%** | **all `eq=1`** |
| 8 | `r 384x2304` (1W) | 48 | 30.8 us | 30.1 us | 1.02x | -2.2% | `eq=1` |
| 8 | `k/g 1024x2304` (1W) | 96 | 75.2 us | 73.4 us | 1.02x | -2.4% | `eq=1` |
| 8 | `q/v 3072x2304` (1W) | 96 | 216.9 us | 211.4 us | 1.03x | -2.5% | `eq=1` |
| 8 | `o 2304x3072` (2W) | 48 | 216.3 us | 210.9 us | 1.03x | -2.5% | `eq=1` |
| 8 | `lm 65536x2304` (1W) | 1 | 4522.3 us | 4388.9 us | 1.03x | -3.0% | `eq=1` |
| **8** | **Weighted total** | **289** | **44.426 ms** | **43.294 ms** | **1.03x** | **-2.5%** | **all `eq=1`** |

## Matched `cp314` Wheel ABBA (Apple M5 Max `G17C B1`, Borealis)

- Hardware / Driver: `Apple M5 Max (G17C B1)`, `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`, `Linux 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64 GNU/Linux`
- Base `A`: `0.32.4.dev202612021503+f089a28` (`libmlx.so` sha256 `8ef50e7bb5551cb731bfcb652af3d1c98ec258bdcdbe18b203e3ae57a0e6e35b`)
- Cand `B`: `0.32.4.dev202612021507+7233349` (`libmlx.so` sha256 `c3e18be0f4dbfcf3b14757760408c9b84e74ab13582306e922d768a1b5ec8f10`)
- Model / script provenance: `layers.py` sha256 `1a63b70c2ba12328143a54527c16eca1006c22d47d0e5ce367e3e6c5f130e7f9`, `mtp.safetensors` sha256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`
- Protocol: sole-tenant GPU 4-arm ABBA (`A1 -> B1 -> B2 -> A2`), `ABBA_DRIFT` verify max `A=0.51%`, `B=0.68%`; `ALL_B8WIDE_ABBA_CHECKS_PASSED`; `REOPEN_OK 0.32.4.dev202612021507+7233349 2.0`.
- Kernel dispatch trace (`total_disps = 2134`): `TRACE A` (`L=5, L=8`) ran `305` dispatches of kernel ID `920` (`Batch8`); `TRACE B` ran `305` dispatches of kernel ID `923` (`Batch5R2S8` at `L=5`) and `929` (`Batch8R2S8` at `L=8`).

### M5 Max Micro-benchmark (`bench_b8wide_micro.py`, `20/20` shapes `bit_exact=True, max_abs=0.0`)

| M | Base `+f089a28` | Cand `+7233349` | Speedup | Delta | Bit-exact |
|---|---:|---:|---:|---:|---|
| 5 | `18.99 ms` | `17.29 ms` | `1.10x` | `-9.0%` | `max_abs=0.0` |
| 6 | `21.14 ms` | `19.59 ms` | `1.08x` | `-7.3%` | `max_abs=0.0` |
| 7 | `23.33 ms` | `23.18 ms` | `1.01x` | `-0.7%` | `max_abs=0.0` |
| 8 | `25.35 ms` | `24.43 ms` | `1.04x` | `-3.7%` | `max_abs=0.0` |

### M5 Max End-to-End Inkling MTP ABBA (`9/9` MTP arms `ident=True`, `64/64` tokens identical)

| Prompt / Arm | Verify Base `A` | Verify Cand `B` | Verify Delta | Tok/s Base `A` | Tok/s Cand `B` | Tok/s Delta | Identical |
|---|---:|---:|---:|---:|---:|---:|---|
| `chat g=4 (L=5)` | `150.78 ms` | `147.97 ms` | `-1.87%` (`1.02x`) | `16.18` | `16.47` | `+1.80%` | `True` (`2f1dc7c1f83bda73`) |
| `chat g=5 (L=6)` | `170.68 ms` | `168.24 ms` | `-1.43%` (`1.01x`) | `15.00` | `15.26` | `+1.73%` | `True` (`2f1dc7c1f83bda73`) |
| `chat g=7 (L=8)` | `209.41 ms` | `208.35 ms` | `-0.51%` (`1.01x`) | `13.08` | `13.13` | `+0.43%` | `True` (`2f1dc7c1f83bda73`) |
| `code g=4 (L=5)` | `153.88 ms` | `151.57 ms` | `-1.50%` (`1.02x`) | `20.75` | `21.09` | `+1.60%` | `True` (`6921e2acf6671c16`) |
| `code g=5 (L=6)` | `174.10 ms` | `171.88 ms` | `-1.28%` (`1.01x`) | `23.26` | `23.76` | `+2.13%` | `True` (`6921e2acf6671c16`) |
| `code g=7 (L=8)` | `213.89 ms` | `212.24 ms` | `-0.77%` (`1.01x`) | `21.19` | `21.30` | `+0.51%` | `True` (`6921e2acf6671c16`) |
| `eng  g=4 (L=5)` | `150.95 ms` | `148.13 ms` | `-1.87%` (`1.02x`) | `16.70` | `17.00` | `+1.82%` | `True` (`cd542f5ab5b02806`) |
| `eng  g=5 (L=6)` | `171.01 ms` | `168.50 ms` | `-1.47%` (`1.01x`) | `16.27` | `16.62` | `+2.15%` | `True` (`cd542f5ab5b02806`) |
| `eng  g=7 (L=8)` | `209.81 ms` | `207.50 ms` | `-1.10%` (`1.01x`) | `14.40` | `14.57` | `+1.17%` | `True` (`cd542f5ab5b02806`) |

Plain single-token decode (unchanged kernel path, bit-identical SHAs): `chat 14.01 -> 14.06 tok/s (+0.33%)`, `code 13.82 -> 13.80 tok/s (-0.20%)`, `eng 14.12 -> 14.01 tok/s (-0.80%)`.
