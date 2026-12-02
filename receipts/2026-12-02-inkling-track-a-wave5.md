# Inkling-2-Mini-4bit Track A Wave 5 (Zero-Copy MTP Verify) — Apple M1 Max (G13C) and Apple M5 Max (G17C) Hardware Receipt

Date: 2026-12-02 (UTC)

## Scope
Eliminates redundant copies, sorts, and transposes in `Inkling-2-Mini-4bit` MTP verification (`L=5..8`) while keeping every single kernel neutral-or-better across both Apple M1 Max (`G13C`) and Apple M5 Max (`G17C`):
- **Deferred conv rewind**: defers sliding conv state rewind during MTP speculative verify rather than cloning/rewinding every step.
- **Unsorted MoE verify (`do_sort >= 128`)**: skips `ArgSort`/`ArgSortMerge` + gather/scatter on verify batches (`L=5..8`, `40..64` expert rows) where `GatherQmmFpWordBF16` runs unsorted directly (`-384` dispatches at `L=8`).
- **Zero-copy strided 2D `InklingMessageGate`** (`inkling_message_gate_pre_down.comp`, `inkling_message_gate_post.comp`, `inkling_message_gate_post_norm.comp`): reads non-contiguous `[N, D]` slices directly with zero-spill full `(R, N, 1)` occupancy (`-216 CopyGeneralF32` dispatches per verify step).
- **Fused transpose-0213 in `InklingGatedMul` and `InklingQkvrNorm(transpose_qkv=true)`**: removes explicit `CopyGeneralBF16` layout copies around attention and gating (`-208 CopyGeneralBF16` dispatches per verify step).
- **In-place `RotatingKVCache` `L > 1` fast path** (with compatibility fallback when `keys_and_values()` is absent).
- **Dispatch reduction**: `-384` dispatches at `L=5` (`2,518 -> 2,134`, `-15.3%`) and **`-768` dispatches at `L=8` (`2,902 -> 2,134`, `-26.5%`)**.

## Artifact Provenance (Shared Across Both Macs)
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (Hugging Face snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, 24 physical / 48 looped layer visits, 128 routed experts, top-8, `hidden_size=2304`, `intermediate_size=1152`)
  - `config.json` SHA-256: `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json` SHA-256: `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
  - MTP draft head (`mtp.safetensors`) SHA-256: `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`
- **Baseline (Arm A)**: `origin/main` `963e49d03` (`mlx_omarchy-0.32.4.dev202612020259+963e49d-cp314-cp314-linux_aarch64.whl`)
  - Wheel SHA-256: `640f438da3d813a472f345201ad0e385c61f7ecca621eec706c2c7047812cc9f`
  - `libmlx.so` SHA-256: `f6877ee1ca024d5d60c66485db0da78ef373160af09f01327ae01b14e49d5c64`
- **Candidate (Arm B)**: PR commit `37c72ff3c` (`mlx_omarchy-0.32.4.dev202612020327+37c72ff-cp314-cp314-linux_aarch64.whl`)
  - Wheel SHA-256: `c6908dc509874221ccd499fcd21a5c3cea5b5e97745466a40fe1d627003aeb09`
  - `libmlx.so` SHA-256: `15e615ec243ed05cced710866a1d04c9b660da173fb0f3821fa5d311263535fa`
- **Diagnostics wheel (M5 Max verify timestamp profile)**: `+diag.37c72ff`
  - Wheel SHA-256: `5b03aa49ad584458bd0bd07b6e4c307bf893c248410a9d77e047a99eecaa0679`
  - `libmlx.so` SHA-256: `6f02d3e0b841732994dfd606170356dc47f0e5c995617ec40c72b6c47bbe9c3c`

## Timing and Thermal Procedure
- **Execution order & isolation**: Matched single-venv `A1 -> B1 -> B2 -> A2` ABBA in fresh Python 3.14 processes on a single-tenant GPU (no concurrent GPU jobs, stock kernel/firmware thermal and fan management with no manual clock or fan overrides). Across 3 prompts (`chat`, `code`, `eng`), each arm runs plain decode plus MTP `g=4` (`L=5`), `g=5` (`L=6`), `g=7` (`L=8`), `64` greedy tokens per arm with strict `sha16` token-identity assertion (`ident=True`, `64/64` exact vs plain decode across all 4 arms).
- **Warm-up & memory hygiene**: Every fresh process loads weights, attaches MTP, runs `mx.synchronize()`, and executes an untimed 16-token warmup forward (`eng` prompt prefix, `w_pids[:16]`, argmax + `mx.synchronize()`), then frees the warmup cache and calls `mx.clear_cache()`. Between prompts/workloads, each arm runs `gc.collect()` and `mx.clear_cache()`.
- **Per-machine pacing & cooldown**:
  - **Apple M1 Max (`G13C`)**: Back-to-back arms `A1` (`06:17:19Z`), `B1` (`06:18:34Z`), `B2` (`06:19:47Z`), `A2` (`06:20:59Z`), `~73 s`/arm, no inter-arm cooldown sleep (`~4.9 min` total ABBA window).
  - **Apple M5 Max (`G17C`)**: Two untimed dry-run passes (`dry_A`, `dry_B`) immediately preceded back-to-back arms `A1` (`03:43:23Z`), `B1` (`03:45:22Z`), `B2` (`03:47:20Z`), `A2` (`03:49:18Z`), `~118 s`/arm, no inter-arm cooldown sleep (`~7.9 min` total ABBA window).
- **Thermal-drift control & measured stability**: Symmetric `A1 -> B1 -> B2 -> A2` bracketing cancels linear thermal drift across the window, and per-arm repeatability confirms thermally steady execution on both machines:
  - **Apple M1 Max (`G13C`)**: max `|A1 - A2| / mean` = `0.36%` verify / `0.61%` decode; max `|B1 - B2| / mean` = `0.16%` verify / `0.43%` decode.
  - **Apple M5 Max (`G17C`)**: max `|A1 - A2| / mean` = `0.46%` verify / `1.46%` decode; max `|B1 - B2| / mean` = `0.36%` verify / `0.59%` decode.
- **Timing method**: All phase timings use `time.perf_counter()` bracketed by `mx.synchronize()` around prefill, decode steps, draft, verify, and rewind. Reported verify latencies are per-arm medians (`verify_ms_med`) averaged across `A = (A1 + A2) / 2` and `B = (B1 + B2) / 2`.
- Exact commands:
  ```bash
  PYTHONPATH="$PP_A" python bench_wave5_full.py --arm A1_main --mtp-weights mtp.safetensors --out out/ab_A1.json
  PYTHONPATH="$PP_B" python bench_wave5_full.py --arm B1_w5v2 --mtp-weights mtp.safetensors --out out/ab_B1.json
  PYTHONPATH="$PP_B" python bench_wave5_full.py --arm B2_w5v2 --mtp-weights mtp.safetensors --out out/ab_B2.json
  PYTHONPATH="$PP_A" python bench_wave5_full.py --arm A2_main --mtp-weights mtp.safetensors --out out/ab_A2.json
  MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_A" python bench_wave5_full.py --arm trace_A --mode trace_verify --trace-Ls 5,8
  MLX_OMARCHY_TRACE_DISPATCH=1 PYTHONPATH="$PP_B" python bench_wave5_full.py --arm trace_B --mode trace_verify --trace-Ls 5,8
  ```

## 1. Apple M1 Max (G13C C0, 16-inch) — Matched 4-Arm ABBA
- **Kernel**: `Linux 7.1.12-2-20261103.2-lab-ARCH #3 SMP PREEMPT_DYNAMIC Tue Nov 3 08:18:50 UTC 2026 aarch64`
- **Vulkan driver**: `Honeykrisp`, `Mesa 26.3.0-devel (git-1650fc1a33)`, `apiVersion = 1.4.362`

| Prompt / Arm | Verify `A -> B` (ms) | Verify Gain | Decode `A -> B` (tok/s) | Decode Gain | 64-tok Identity |
|---|---:|---:|---:|---:|---|
| `chat PLAIN` | — | — | `15.44 -> 15.50` | `+0.4%` | `64/64` exact (`2f1dc7c1f83bda73`) |
| `chat g4 (L=5)` | `127.12 -> 123.13` | **`-3.1%` (`1.03x`)** | `18.63 -> 19.18` | **`+2.9%`** | `64/64` exact (`ident=True`) |
| `chat g5 (L=6)` | `141.86 -> 138.09` | **`-2.7%` (`1.03x`)** | `17.52 -> 17.93` | **`+2.3%`** | `64/64` exact (`ident=True`) |
| `chat g7 (L=8)` | `177.93 -> 168.03` | **`-5.6%` (`1.06x`)** | `14.87 -> 15.60` | **`+4.9%`** | `64/64` exact (`ident=True`) |
| `code PLAIN` | — | — | `14.90 -> 15.08` | `+1.2%` | `64/64` exact (`6921e2acf6671c16`) |
| `code g4 (L=5)` | `130.20 -> 125.12` | **`-3.9%` (`1.04x`)** | `24.88 -> 25.79` | **`+3.6%`** | `64/64` exact (`ident=True`) |
| `code g5 (L=6)` | `145.33 -> 140.05` | **`-3.6%` (`1.04x`)** | `28.48 -> 29.40` | **`+3.2%`** | `64/64` exact (`ident=True`) |
| `code g7 (L=8)` | `181.76 -> 170.14` | **`-6.4%` (`1.07x`)** | `25.40 -> 26.96` | **`+6.1%`** | `64/64` exact (`ident=True`) |
| `eng PLAIN` | — | — | `15.42 -> 15.45` | `+0.2%` | `64/64` exact (`f859ec22660f1e49`) |
| `eng g4 (L=5)` | `127.33 -> 123.18` | **`-3.3%` (`1.03x`)** | `18.43 -> 19.03` | **`+3.2%`** | `64/64` exact (`ident=True`) |
| `eng g5 (L=6)` | `142.22 -> 137.99` | **`-3.0%` (`1.03x`)** | `18.89 -> 19.39` | **`+2.7%`** | `64/64` exact (`ident=True`) |
| `eng g7 (L=8)` | `177.85 -> 167.98` | **`-5.6%` (`1.06x`)** | `16.11 -> 16.94` | **`+5.2%`** | `64/64` exact (`ident=True`) |

- Post-run reopen: `REOPEN_OK 0.32.4.dev202612020327+37c72ff 2.0`, `dmesg` fault delta: `0` (`40 -> 40`).

## 2. Apple M5 Max (G17C B1) — Matched 4-Arm ABBA & GPU-Timestamp Verify Profile
- **Kernel**: `Linux 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64`
- **Vulkan driver**: `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`, `apiVersion = 1.4.363`

| Prompt / Arm | Verify `A -> B` (ms) | Verify Gain | Decode `A -> B` (tok/s) | Decode Gain | 64-tok Identity |
|---|---:|---:|---:|---:|---|
| `chat PLAIN` | — | — | `7.87 -> 7.88` | `+0.2%` | `64/64` exact (`2f1dc7c1f83bda73`) |
| `chat g4 (L=5)` | `222.03 -> 219.16` | **`-1.3%` (`1.01x`)** | `11.30 -> 11.43` | **`+1.1%`** | `64/64` exact (`ident=True`) |
| `chat g5 (L=6)` | `245.51 -> 241.88` | **`-1.5%` (`1.02x`)** | `10.53 -> 10.69` | **`+1.5%`** | `64/64` exact (`ident=True`) |
| `chat g7 (L=8)` | `299.44 -> 288.49` | **`-3.7%` (`1.04x`)** | `9.25 -> 9.64` | **`+4.2%`** | `64/64` exact (`ident=True`) |
| `code PLAIN` | — | — | `7.84 -> 7.83` | `-0.2%` | `64/64` exact (`6921e2acf6671c16`) |
| `code g4 (L=5)` | `226.91 -> 221.82` | **`-2.2%` (`1.02x`)** | `15.33 -> 15.73` | **`+2.6%`** | `64/64` exact (`ident=True`) |
| `code g5 (L=6)` | `251.14 -> 246.05` | **`-2.0%` (`1.02x`)** | `18.01 -> 18.11` | **`+0.6%`** | `64/64` exact (`ident=True`) |
| `code g7 (L=8)` | `304.99 -> 292.76` | **`-4.0%` (`1.04x`)** | `16.64 -> 16.99` | **`+2.1%`** | `64/64` exact (`ident=True`) |
| `eng PLAIN` | — | — | `7.88 -> 7.89` | `+0.2%` | `64/64` exact (`cd542f5ab5b02806`) |
| `eng g4 (L=5)` | `221.82 -> 219.42` | **`-1.1%` (`1.01x`)** | `11.70 -> 11.79` | **`+0.8%`** | `64/64` exact (`ident=True`) |
| `eng g5 (L=6)` | `245.72 -> 242.21` | **`-1.4%` (`1.01x`)** | `11.41 -> 11.66` | **`+2.1%`** | `64/64` exact (`ident=True`) |
| `eng g7 (L=8)` | `299.43 -> 288.53` | **`-3.6%` (`1.04x`)** | `10.29 -> 10.73` | **`+4.4%`** | `64/64` exact (`ident=True`) |

- Post-run reopen: `REOPEN_OK 0.32.4.dev202612020327+37c72ff 2.0`.
- **GPU-timestamped `L=8` verify profile (`+diag.37c72ff`, `2,134` dispatches, `1,070` barriers)**: `QmmVecQ4WordSubgroupBatch8BF16` (`21.0%`, `353` disps), `GatherQmmFpWordBF16` (`10.4%`, `96`), `InklingMessageGatePreDownBF16` (`8.1%`, `96`), `InklingMessageGatePostSg32F32` (`6.6%`, `96`), `InklingRmsNormCastSg32BF16` (`5.6%`, `96`), `InklingMoeCombineBF16` (`4.8%`, `48`), `InklingPostMlpConvResSg32BF16` (`4.7%`, `48`), `InklingShortConvBF16` (`4.7%`, `80`), `InklingSwigluInterleavedBF16` (`4.2%`, `48`), `TakeBF16` (`4.1%`, `96`), `CopyGeneralBF16` (`3.9%`, `416`).

## 3. Dispatch Trace Summary (`MLX_OMARCHY_TRACE_DISPATCH=1`, Identical on Both Macs)
- `L=5` verify-only: `2,518 -> 2,134` dispatches (**`-384`**, `-15.3%`; `CopyGeneralF32` `216 -> 0`, `CopyGeneralBF16` `624 -> 416`).
- `L=8` verify-only: `2,902 -> 2,134` dispatches (**`-768`**, `-26.5%`; `CopyGeneralF32` `216 -> 0`, `CopyGeneralBF16` `624 -> 416`, `ArgSort`/`Take` MoE sort/unsort eliminated `192+96+96 -> 96`).
