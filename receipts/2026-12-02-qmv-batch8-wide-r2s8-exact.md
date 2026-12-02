# Wide 256-lane (`R2S8`) exact-row `Batch5..8` bf16 decode GEMV

Date: 2026-12-02
Hardware: Apple M1 (`G13G B1`, Honeykrisp) — Apple M5 Max (`G17C B1`) E2E ABBA staged behind active M5 runs.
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
