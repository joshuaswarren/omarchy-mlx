# Wide 256-lane (`R2S8`) exact-row `Batch5..8` bf16 decode GEMV

Date: 2026-12-02
Hardware: Apple M1 Pro (`G13G`, Honeykrisp) — M5 Max (`G16S`) E2E ABBA queued behind active M5 trials.
Base commit: `f089a282e9853c75d7865ada7d703473a6c94609` (`origin/main`, includes `#1535`).

## Motivation

On the M5 Max Inkling decode profile (after `GatherQmmFp4WordBF16` landed in `#1535`), the next-largest decode/verify kernel family is `QmmVecQ4WordSubgroupBatch8{W1,}BF16` (`353` dispatches per verify step across `q/v`, `k/g`, `r`, `a`, `o`, and `lm_head`: `37.48 ms / 18.9%` at `verify_L5` and `49.05 ms / 18.3%` at `verify_L8`).

The existing `Batch8{,W1}` kernels use `ROWS_PER_SLOT=2, SLOTS_PER_GROUP=4` (`128` lanes, `8` cols/WG), always keep all `16` row accumulators (`a0..a7`) live even when `rows = 5, 6, 7`, and execute `8` runtime `if (batch > b)` branches inside every `k`-loop iteration and store epilogue.

## Design

Extend `overlay/mlx/backend/omarchy/shaders/qmm_vec.comp` (`QMM_VEC_BATCH`) with `QMM_BATCH_EXACT=1` and `SLOTS_PER_GROUP=8` (`256` lanes, `16` cols/WG, zero LDS, zero barriers) to emit 8 exact-row kernels (`Batch5R2S8`, `Batch6R2S8`, `Batch7R2S8`, `Batch8R2S8` × `{2W, 1W}`):

- Zero inner-loop `if (batch > b)` branches (`OpUGreaterThan = 0` in all 8 compiled SPIR-V modules).
- Exact accumulator count (`10 / 12 / 14 / 16` live floats for `M = 5 / 6 / 7 / 8`) and zero `Function`-scoped scratch variables (`fvars = 0`).
- Identical per-row arithmetic, quad load order, `input_sum` chain, block epilogue FMA, and 32-lane `subgroupAdd` reduction as single-row `QmmVecQ4WordSubgroupBF16` — bit-for-bit identical output.
- Capability-gated on `max_compute_work_group_invocations >= 256 && max_compute_work_group_size[0] >= 256` (`capsim::require_backed`) alongside the existing 256-lane `subgroup_ready` check; live kill switch `MLX_OMARCHY_QMV_BATCH8_WIDE=0` restores the 128-lane `Batch8{,W1}BF16` kernels.

## SPIR-V verification

Command:
```bash
spirv-val build-tests/mlx/backend/omarchy/shaders/qmm_vec_q4_word_subgroup_batch*_r2s8*.spv
```

All 8 modules passed `spirv-val` with `LocalSize 256 1 1`, `OpVariable Function = 0`, and `OpUGreaterThan = 0`.

## Bit-exact GPU test suite (Apple M1 Pro `G13G`)

Command:
```bash
MLX_OMARCHY_QMM_GEOM=2x4 ./omarchy_qmv_batch_tests
```

Result:
- `test cases: 7 | 7 passed | 0 failed | 0 skipped`
- `assertions: 68 | 68 passed | 0 failed` (`Batch5..8R2S8{,W1}` dispatch checks, bit-exactness vs single-row `rows_one_by_one` across `N = 24, 130, 131, 384, 1024, 2304, 3072` × `M = 5, 6, 7, 8`, and `MLX_OMARCHY_QMV_BATCH8_WIDE=0` fallback)
- Zero GPU timeouts (`GPU-TIMEOUTS delta=0`)

## Pure-GPU micro-benchmark (Apple M1 Pro `G13G`, NaN-poisoned `0x7FC07FC0`)

Back-to-back GPU dispatches (`reps = 80/60/40/40/8`, median of 5 trials, `0x7FC07FC0` NaN output poison before every bit-exact check):

| M | Shape | Calls | Baseline `Batch8` (`R2S4`) | Exact `R2S8` (`256`-lane) | Speedup | Bit-exact (`diffs`) |
|---|---|---:|---:|---:|---:|---:|
| 5 | `r 384x2304` (1W) | 48 | 41.6 us | 28.4 us | 1.46x | `eq=1 (0)` |
| 5 | `k/g 1024x2304` (1W) | 96 | 77.6 us | 60.1 us | 1.29x | `eq=1 (0)` |
| 5 | `q/v 3072x2304` (1W) | 96 | 175.9 us | 153.6 us | 1.15x | `eq=1 (0)` |
| 5 | `o 2304x3072` (2W) | 48 | 184.1 us | 146.6 us | 1.26x | `eq=1 (0)` |
| 5 | `lm 65536x2304` (1W) | 1 | 3312.2 us | 3008.1 us | 1.10x | `eq=1 (0)` |
| **5** | **Weighted Inkling total** | **289** | **38.50 ms** | **31.94 ms** | **1.21x (-17.0%)** | **all `0`** |
| 6 | `r 384x2304` (1W) | 48 | 36.0 us | 31.5 us | 1.14x | `eq=1 (0)` |
| 6 | `k/g 1024x2304` (1W) | 96 | 84.4 us | 68.3 us | 1.24x | `eq=1 (0)` |
| 6 | `q/v 3072x2304` (1W) | 96 | 197.1 us | 175.9 us | 1.12x | `eq=1 (0)` |
| 6 | `lm 65536x2304` (1W) | 1 | 3720.4 us | 3431.7 us | 1.08x | `eq=1 (0)` |
| 8 | `r 384x2304` (1W) | 48 | 44.0 us | 38.4 us | 1.15x | `eq=1 (0)` |
| 8 | `k/g 1024x2304` (1W) | 96 | 99.1 us | 85.2 us | 1.16x | `eq=1 (0)` |
| 8 | `q/v 3072x2304` (1W) | 96 | 238.1 us | 223.8 us | 1.06x | `eq=1 (0)` |
| 8 | `o 2304x3072` (2W) | 48 | 245.2 us | 229.0 us | 1.07x | `eq=1 (0)` |
| 8 | `lm 65536x2304` (1W) | 1 | 4519.0 us | 4352.1 us | 1.04x | `eq=1 (0)` |
| **8** | **Weighted Inkling total** | **289** | **50.77 ms** | **46.85 ms** | **1.084x (-7.7%)** | **all `0`** |
