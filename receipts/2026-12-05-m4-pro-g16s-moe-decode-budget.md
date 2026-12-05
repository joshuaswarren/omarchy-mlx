# Apple M4 Pro (G16S) MoE decode batch-work budget: `{15000, 0, 60000}`

Date: 2026-12-05. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S)`, 20 GPU cores, 48 GB unified memory), Linux `7.3.0-1-41-ARCH`, Mesa `26.3.0-devel (git-c3fd4e7df6)` (Honeykrisp Vulkan ICD). All runs executed exclusively one-at-a-time under an exclusive GPU lock on an idle host with zero GPU timeouts and zero foreign GPU usage.

## Question

On Apple M4 Pro (G16S), `kBatchWorkCalibration` defaults to `budget = 15000`. Dense decode (`Qwen3-8B-4bit`, `Qwen3.5-4B-MLX-4bit`, `gemma-3-4b-it-qat-4bit`) emits ~25k-45k workgroups per token (~390 ns/WG), landing in 2-3 submissions/token (~5-6 ms each). MoE decode (`Qwen3.6-35B-A3B-4bit`, `mlx-community/Qwen3.6-35B-A3B-4bit` rev `38740b847e4cb78f352aba30aa41c76e08e6eb46`, 4-bit group-64 affine) emits ~91k-115k smaller workgroups per token (~100 ns/WG; `GatherQmmQ4W2*` launches 512 WGs over small per-expert `K`), so `budget = 15000` over-splits each ~10 ms decode token into 6-8 short submissions (~1.4 ms each) with ~140 us inter-submission GPU idle gaps (`GPU busy = 91.8%`).

Can a separate `moe_decode_budget = 60000` for G16S batches containing non-prefill `GatherQmm*` kernels recover that inter-submission idle time while keeping steady-state submission durations comfortably inside the interactive desktop band and leaving dense decode, prefill, and all other boards unchanged?

## Verdict

Set `G16S` in `kBatchWorkCalibration` to **`{"G16S", 15000, 0, 60000}`** (`budget = 15000`, `prefill_budget = 0`, `moe_decode_budget = 60000`), classify `GatherQmmTile*` as prefill work (`is_prefill_work_kernel_name`) and non-tiled `GatherQmm*` as MoE decode gather work (`is_moe_gather_decode_kernel_name`), with `has_prefill` always taking precedence over `has_moe_gather`:

- Steady-state decode GPU busy on `Qwen3.6-35B-A3B-4bit` rises from **`91.8%`** (`bw=15000`) to **`96.6%`** (`moe_decode_budget=60000`).
- Steady-state decode submission GPU durations remain well below the 33 ms interactive desktop ceiling: **`p50 = 4.59 ms`**, **`p90 = 6.68 ms`**, **`p99 = 6.74 ms`**, **`max = 6.74 ms`**.
- Peak device memory is unchanged (`19404.8 MB -> 19404.8 MB`, `0.0 MB` delta).
- Greedy decode token stream is bit-identical across every tested cell (`SHA1 65794eb6a1`).
- Dense decode controls (`Qwen3-8B-4bit`, `Qwen3.5-4B-MLX-4bit`) show `0.00%` / `-0.02%` delta.
- All other boards keep `moe_decode_budget = 0` (reusing `budget`). Note: adding `GatherQmmTile*` to `is_prefill_work_kernel_name()` also routes tiled MoE prefill batches to `prefill_budget` on boards where `prefill_budget > 0` differs from `budget` (such as `G13G`: `35000 -> 20000`, narrowing submissions in the direction `prefill_budget` exists to enforce; intended and unmeasured on `G13G`, measured on `G16S` where `prefill_budget == budget == 15000`).

## 1. Procedure

Source commit: `origin/main` `96d93ee6` + this PR (`514f8182`).

Every throughput comparison used a single compiled wheel per row with interleaved 3-pair ABBA (`A B B A A B`, 6 runs total) under an exclusive GPU lock, `MLX_DISABLE_COMPILE=1`, 4 untimed warmup decode tokens followed by 64 timed steady-state decode tokens (`mx.synchronize()` bracketing the timed window), after prefilling the target context length (`tg512` or `tg1024`).

- `A`: `MLX_OMARCHY_BATCH_WORK=15000` (prior G16S default)
- `B`: unset (PR default `moe_decode_budget=60000` for G16S MoE decode batches)

GPU-busy sampling and submission timing used the diagnostic build with `MLX_OMARCHY_GPU_PROFILE=1` and `MLX_OMARCHY_GPU_PROFILE_DISPATCH=0` (command-buffer GPU timestamps only, no per-dispatch timestamp barriers) over 64 steady-state decode tokens after warmup, computing `sum(submit_gpu_ms) / wall_ms` and percentiles across steady-state decode submissions.

## 2. Single-Build 3-Pair Interleaved ABBA Results

| Model / Context | A (`bw=15000`) median [min..max] | B (default `moe_decode_budget=60000`) median [min..max] | Delta | Pair wins | Token SHA1 |
|---|---:|---:|---:|---|---|
| `Qwen3.6-35B-A3B-4bit` `tg512` (on `main`) | `90.84` `[90.75..90.92]` tok/s | `91.72` `[91.70..91.76]` tok/s | **`+0.97%`** | `3/3` disjoint | `65794eb6a1` (exact) |
| `Qwen3.6-35B-A3B-4bit` `tg1024` (on `main`) | `86.79` `[86.68..86.79]` tok/s | `87.80` `[87.78..87.95]` tok/s | **`+1.16%`** | `3/3` disjoint | `65794eb6a1` (exact) |
| `Qwen3.6-35B-A3B-4bit` `tg512` (stacked w/ #1761+#1763+#1765) | `98.24` tok/s | `101.21` tok/s | **`+3.02%`** | `3/3` disjoint | `65794eb6a1` (exact) |
| `Qwen3.6-35B-A3B-4bit` `tg1024` (stacked w/ #1761+#1763+#1765) | `94.07` tok/s | `97.29` tok/s | **`+3.42%`** | `3/3` disjoint | `65794eb6a1` (exact) |
| `Qwen3-8B-4bit` `tg1024` (dense control) | `57.15` tok/s | `57.15` tok/s | `0.00%` | neutral | `65794eb6a1` (exact) |
| `Qwen3.5-4B-MLX-4bit` `tg1024` (dense control) | `91.29` tok/s | `91.27` tok/s | `-0.02%` | neutral | `65794eb6a1` (exact) |

## 3. Unit Tests

- `python3 scripts/check_compute_kernel_wiring.py`: pass
- `python3 -m unittest tests/test_g18g_fast_decode.py`: 12/12 pass
- `omarchy_runtime_tests -tc="*budget*,*work*"`: 8/8 test cases, 16,448/16,448 assertions pass (covering the G16S `(has_prefill, has_moe_gather)` 2x2 budget matrix, sibling board preservation, `GatherQmmTile*` prefill classification, and `GatherQmm*` decode classification).
