# Apple M3 (G15G) batch-work calibration: 5000 to 8000

Date: 2026-12-09. This receipt backs the `{"G15G", 8000}` row of
`kBatchWorkCalibration` in `overlay/mlx/backend/omarchy/encoder.h`. Before this
change, `Apple M3 (G15G C0)` matched no row in `kBatchWorkCalibration` and fell
back to `kBatchWorkFallback` (`5000`).

## Machine and stack

- Hardware: Apple MacBook Air 13-inch M3 (`apple,j613`, `apple,t8122`), 8 CPU
  cores, 10 GPU cores, 16 GB unified memory (`total_memory = 8207204352` Vulkan
  working set).
- OS / kernel: Omarchy on Arch Linux ARM, `7.3.0-11-1-ARCH` (`linux-aurora 7.3.0.aurora11-1`).
  Aurora M3 `dmesg` boot/thermal state: `pstate_cap=2`, `runtime cap 2 (618 MHz) of 2..=2`,
  `asahi.m3_unlocked_wait=1`, `asahi.m3_timeout_nohang=1`.
- Vulkan driver: Mesa `26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (`mesa-aurora` / `vulkan-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`),
  Vulkan `1.4.363` (`vulkan-icd-loader 1.4.363.0-1`), vendor `0x10005`, device `0x8122`,
  `deviceName = Apple M3 (G15G C0)`, system ICD `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`.
- Python stack: Python `3.14.10`, `mlx-lm==0.32.2`, `transformers==5.27.0`,
  `HF_HUB_OFFLINE=1`, `MLX_OMARCHY_DEFER_TOKENS=0`.
- Builds (upstream MLX `0.32.3`, commit `9c3d35571ac450a8ecf5c17b4d0e3fac52c08bc8`,
  Release, `-DMLX_OMARCHY_GPU_PROFILING=OFF`, fresh CMake cache per build):
  - Base (`origin/main` `a089329b1`): wheel
    `0.32.4.dev202612091654+a089329`, `libmlx.so` sha256 prefix
    `0c3e9bd775a6b186`, `core.cpython-314-aarch64-linux-gnu.so` sha256 prefix
    `4e5f6d1e2d7036ab`.
  - Patched (`dac5e570d` on `a089329b1`, tree `525edb406736391db32a4fac0bf31ee463b1a46a`,
    built on `m3air` as unsigned commit `ece969f`): wheel
    `0.32.4.dev202612091734+ece969f`, `libmlx.so` sha256 prefix
    `33b8c1e63a5969d9`, `core.cpython-314-aarch64-linux-gnu.so` sha256 prefix
    `4e5f6d1e2d7036ab`.
  - CPU-disabled patched (`MLX_BUILD_CPU=OFF`, `nocpu.ece969f`): wheel
    `0.32.4.dev202612091750+nocpu.ece969f`, `libmlx.so` sha256 prefix
    `4dc58b4ff5754951`, `core.cpython-314-aarch64-linux-gnu.so` sha256 prefix
    `4e5f6d1e2d7036ab`.
  - Every wheel passed `scripts/mlx_provenance.py --expect-wheel` with
    `verified=match` and `version_match=true`.

## Models

- `mlx-community/Qwen3-4B-Instruct-2507-4bit` (snapshot `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`)
- `mlx-community/Llama-3.2-3B-Instruct-4bit` (snapshot `7f0dc925e0d0afb0322d96f9255cfddf2ba5636e`, `Llama3RoPE`, `rope_scaling: "llama3"`)
- `mlx-community/Qwen2.5-3B-Instruct-4bit` (snapshot `4f83f8f146fdf28b512a06562b671d7af4fab457`)

## Verdict: `{"G15G", 8000}`

Under the tail-latency rule in `encoder.h` (`receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p/tail`):

1. `8000` is the largest swept budget that keeps `all_busy p99 <= 40 ms` and
   `max < 78 ms` on both `Qwen3-4B-Instruct-2507-4bit` (`p99 = 36.20 ms`,
   `max = 37.07 ms` on base; `34.92 ms` / `37.36 ms` on patched) and
   `Llama-3.2-3B-Instruct-4bit` (`p99 = 28.30 ms`, `max = 28.50 ms` on base;
   `28.33 ms` / `28.57 ms` on patched), and keeps all `Qwen3-4B` decode
   submissions under `33.3 ms` (`p50 = 28.44..29.12 ms`, `max = 29.44..29.99 ms`).
2. `10000` breaks the `40 ms` p99 cap on both models (`51.73 ms` on `Qwen3-4B`,
   `42.12 ms` on `Llama-3.2-3B`) and pushes `Qwen3-4B` decode `p50` past
   `33.3 ms` (`35.48 ms`, `max = 38.18 ms`).

Note on `Llama3RoPE`: `v0.7.56` (`9a89fad90`) predated `#1874` and `#1879` and
suffered 224 `sync_join`s over a single 2-token prompt (`285` `vk_queue_submit`s,
`Prompt: 67.153 tok/s` on `Llama-3.2-3B-Instruct-4bit`). On `main` (`a089329b1`),
post-warmup `rope_freqs_host` joins are already `0` across 96-token decode
(`ROPE-FREQS=5487`), multi-turn follow-up calls (`ROPE-FREQS=1903`), and
`mx.compile` (`ROPE-FREQS=5`) — only 28 one-time joins occur during warmup
token 0 when each layer's lazy `_freqs` materializes.

## Release-build submission GPU time (DRM scheduler ftrace)

Captured in a dedicated tracefs instance (`gpu_scheduler:drm_sched_job_{queue,run,done}`,
`clock=mono`, 64 MiB buffer) using `receipts/2026-11-22-m3-pro-g15s-batch-work/tools/decode_jobs.py`
and `parse_ftrace.py` (8-token warmup, ~540-token prompt + 64 greedy decode tokens).
`foreign_jobs_in_window` was `0` in every run.

### `Qwen3-4B-Instruct-2507-4bit` (base wheel `+a089329` vs patched `+ece969f`)

| Build / Budget | `gen_tps` | Decode `n` | Decode `busy_ms` p50 / p99 / max | All `busy_ms` p50 / p99 / max | Greedy ids sha256 |
|---|---:|---:|---|---|---|
| Base `+a089329`, `5000` (fallback) | 8.72 | 504 | 17.593 / 18.619 / 19.582 | 4.191 / 34.700 / 36.620 | `7df47e123edd716c` |
| **Base `+a089329`, `8000`** | **8.84** | **315** | **28.435 / 29.137 / 29.444** | **16.477 / 36.200 / 37.066** | `7df47e123edd716c` |
| **Patched `+ece969f`, unset (`8000`)** | **8.63** | **315** | **29.122 / 29.899 / 29.987** | **16.788 / 34.922 / 37.364** | `7df47e123edd716c` |
| Base `+a089329`, `10000` | 8.86 | 252 | 35.475 / 36.466 / 38.177 | 12.835 / 51.732 / 53.815 | `7df47e123edd716c` |

### `Llama-3.2-3B-Instruct-4bit` (base wheel `+a089329` vs patched `+ece969f`)

| Build / Budget | `gen_tps` | Decode `n` | Decode `busy_ms` p50 / p99 / max | All `busy_ms` p50 / p99 / max | Greedy ids sha256 |
|---|---:|---:|---|---|---|
| Base `+a089329`, `5000` (fallback) | 10.37 | 1008 | 6.074 / 10.560 / 10.695 | 6.073 / 33.008 / 33.167 | `73981b028cbdad0d` |
| **Base `+a089329`, `8000`** | **10.56** | **756** | **8.900 / 10.581 / 10.977** | **8.904 / 28.304 / 28.501** | `73981b028cbdad0d` |
| **Patched `+ece969f`, unset (`8000`)** | **10.37** | **756** | **9.062 / 10.772 / 10.944** | **9.064 / 28.328 / 28.565** | `73981b028cbdad0d` |
| Base `+a089329`, `10000` | 10.65 | 567 | 11.781 / 12.011 / 12.567 | 11.785 / 42.118 / 42.389 | `73981b028cbdad0d` |

### `Qwen2.5-3B-Instruct-4bit` (base wheel `+a089329` vs patched `+ece969f`)

| Build / Budget | `gen_tps` | Decode `n` | Decode `busy_ms` p50 / p99 / max | All `busy_ms` p50 / p99 / max | Greedy ids sha256 |
|---|---:|---:|---|---|---|
| Base `+a089329`, unset (`5000`) | 10.57 | 1260 | 4.732 / 8.437 / 8.917 | 4.733 / 25.243 / 25.596 | `bfaabe3b2e5e3cb4` |
| **Patched `+ece969f`, unset (`8000`)** | **10.92** | **882** | **6.855 / 8.738 / 8.828** | **6.857 / 27.039 / 27.524** | `bfaabe3b2e5e3cb4` |

## Two-build interleaved A/B (`MLX_OMARCHY_BATCH_WORK` unset)

Fresh process per arm, interleaved `A B B A A B` order (3 pairs per model),
96 greedy decode tokens + 3x512-token prefill reps (after 1 untimed prefill
warmup), provenance verified inside every arm:

| Model | Arm A (`+a089329`, 5000) | Arm B (`+ece969f`, 8000) | Decode delta | Prefill 512 A -> B (tok/s) | Submits/tok | Greedy ids sha256 |
|---|---|---|---|---|---|---|
| `Llama-3.2-3B-Instruct-4bit` (3 pairs) | 10.217 / 10.206 / 10.201 (med **10.206**) | 10.424 / 10.421 / 10.422 (med **10.422**) | **+2.12%** (3/3) | 160.03 -> 162.35 (**+1.45%**) | 16.0 -> 12.0 | `683476021f21dfe5` |
| `Qwen2.5-3B-Instruct-4bit` (3 pairs) | 10.590 / 10.580 / 10.599 (med **10.590**) | 10.940 / 10.933 / 10.941 (med **10.940**) | **+3.31%** (3/3) | 163.85 -> 165.63 (**+1.09%**) | 20.0 -> 14.0 | `266142ee372407bb` |
| `Qwen3-4B-Instruct-2507-4bit` (3 pairs) | 8.639 / 8.592 / 8.589 (med **8.592**) | 8.726 / 8.725 / 8.719 (med **8.725**) | **+1.55%** (3/3) | 120.56 -> 125.35 (**+3.97%**) | 8.0 -> 5.0 | `d1679820dcfdca34` |

- `Llama-3.2-3B` and `Qwen2.5-3B` `17*23=391` prompt output identical across all arms (`391`).
- Peak memory unchanged (`2.382 GB` Llama-3.2-3B, `2.413 GB` Qwen2.5-3B, `3.609 GB` Qwen3-4B).
- `MLX_OMARCHY_STEP_TIMELINE` (`Llama-3.2-3B`, `17*23` + 96 greedy tok): `vk_queue_submit` `1,688 -> 1,276` (`-24.4%`), `sync_join` `30 -> 30`, `cmd_record/dispatch` `30,455 -> 30,455`.

## CPU-disabled wheel (`MLX_BUILD_CPU=OFF`, `docs/parity-contract.md` 2.1)

- `CMakeCache.txt` confirmed `MLX_BUILD_CPU:BOOL=OFF`, `MLX_BUILD_OMARCHY:BOOL=ON`, and `no_cpu/primitives.cpp.o` compiled.
- CPU negative control (`mx.new_stream(mx.cpu)` -> `mx.add`): raised `RuntimeError: ... Add has no CPU implementation.`.
- `Llama-3.2-3B-Instruct-4bit`: `17*23` = `'391'`, 96 greedy tokens `10.354 tok/s`, identical `ids_sha256=683476021f21dfe5`.

## Tests and reopen

- `omarchy-syntax-check`: 33/33 translation units pass under both `g++` (GCC 16.1.1) and `clang++` (Clang 23.1.5).
- Python CI gates: `test_omarchy_syntax_check.py` (6/6), `test_fused_parity_gate.py` (21/21), `fused_parity_gate.py check` (14 gated kernels, 4 lavapipe cases), `test_token_parity.py`, `test_trig_rope_parity.py`, `test_wheel_card_row*.py` (62 passed, 3 skipped), `test_cbq_vulkan_translation.py` + `test_nemotron_bm32_translation.py` (26/26).
- C++ suites on `m3air`:
  - `omarchy_runtime_tests --test-case='submission-cap default resolves per calibrated board,work budget resolves per device name*,*staging*,a fresh process reopens the Vulkan device'`: 6/6 cases, 144/144 assertions pass.
  - `omarchy_fast_ops_tests`: 66/66 cases, 2,991,438 assertions pass.
  - `omarchy_primitive_tests`: 117/117 cases, 2,772,631/2,772,631 assertions pass.
  - `omarchy_sdpa_split_tests`: 37/37 cases, 376,295/376,295 assertions pass.
  - `omarchy_int8_matmul_tests -tc='quantize_int8_act*,gather_int8_matmul*,int8_matmul matches the fp64*,int8_matmul 3D prefill*'`: 12/12 cases, 142,229/142,229 assertions pass.
  - `omarchy_sdpa_decode_fused_tests --test-case='masked batch-2 BF16 decode keeps the composed score semantics'`: 1/1 case, 8,197/8,197 assertions pass.
  - `omarchy_matmul_family_tests -tc='*BM32*,gather_qmm_tile_fp handles*,gather_qmm_tile_fp_default_part*,gather_qmm sorted-expert tile route*,gather_qmm tile route stays off*,f32 coopmat shape gate*'`: 7/7 cases, 13,814/13,814 assertions pass.
  - `omarchy_custom_kernel_translate_tests` (96/96), `omarchy_vocab_tail_tests` (19/19), `omarchy_reduce_row_tests` (8/8), `omarchy_coopmat_select_tests` (16/16), `omarchy_sg8_swiglu_gate_tests` (4/4), `omarchy_load_scalar_publish_tests` (3/3), `omarchy_feature_chain_tests` (1/1), `omarchy_sdpa_prefill_select_tests`, `omarchy_sdpa_decode_mask_layout_tests`, `omarchy_sdpa_decode_mask_flag_tests`, `omarchy_step_timeline_tests` (10/10), `omarchy_step_timeline_eval_tests`, `omarchy_vram_activations_tests`: all pass.
  - Device reopen: `omarchy_runtime_tests --test-case='a fresh process reopens the Vulkan device'` passed; `(4.0*ones) @ (4.0*ones)` `32x32` matmul sum `524288.0`.
