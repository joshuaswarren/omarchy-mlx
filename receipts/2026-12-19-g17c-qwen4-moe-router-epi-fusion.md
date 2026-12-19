# Apple M5 Max G17C: Qwen4 MoE Router Top-K & Down-Proj Epilogue Fusion + `moe_q4` Budget Calibration (+10.38% sync / +9.49% pipe decode, 0-ULP exact)

- **Date**: 2026-12-19
- **Hardware**: Apple M5 Max (`G17C B1`, 40 GPU cores, `32 KiB` threadgroup shared memory per core, 66.57 GB GPU-accessible unified memory; redacted host `m5-max-host`)
- **Driver / Kernel**: `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`, Vulkan API `1.4.363`, Linux `7.3.0-k114c-ARCH-m5-3in1r2`
- **Base commit (`Arm A`)**: `52cec6791` (post-`#2631`, merged into `origin/main` as `2a0e812ed`)
- **Candidate wheel commit (`Arm B`)**: `6aff1f9d0` (exact same code delta cleanly rebased onto `origin/main` `63efb4415` -> `8d21bbd06`)
- **Default-ON**: Yes — zero opt-in flags (`MLX_OMARCHY_DEFER_TOKENS=0` only for deterministic synchronous timing; pipelined `generate_step` uses default settings).

## 1. Profiling Diagnosis (Coreglass / `MLX_OMARCHY_GPU_PROFILE` + `AGX_MESA_DEBUG=shaderdb`)

Initial profiling on Apple M5 Max (`G17C B1`) across both `Inkling-2-Mini-4bit` (`M=1` decode, `M=8` verify) and post-`#2631` `Qwen4-35B-A3B-4bit` (`M=1` decode, `M=2/4/8` verify, prefill `128/512`):

1. **`Inkling-2-Mini-4bit` (`M=1` decode ~`83.5 tok/s` ctx 128, `M=8` verify `37.36 ms`)** was already near its G17C hardware bandwidth floor (`GatherQmmNvfp4` at ~`400.7 GB/s`, `QmmVecQ4` at `344–550 GB/s`). Controlled screening of candidate Inkling levers (cooperative shared-`X` `qmm_vec_q4_batch_shx`, `f16` nibble unpack, `R=4` batch-8, `GL_EXT_bfloat16` input `X`, and existing Apple env tuning knobs) were all neutral or slower and were discarded.
2. **Post-`#2631` `Qwen4-35B-A3B-4bit` (`M=1` decode `66.88 tok/s` sync / `110.29 tok/s` pipe)** had the highest remaining single-PR headroom:
   - Each of the 40 MoE layers executed **9 serial waves / 12 dispatches** (`Qwen4RouterScoresF32` -> `MoeRegTopkRenormBF16` -> `GatherQmmQ4W2SwigluBF16` -> `GatherQmmQ4W2BF16` -> `InklingMoeCombine` -> `MoeSharedResidual` -> `HcInject`, plus shared-expert path).
   - `G17C` had `moe_q4_decode_budget = 0` in `encoder.h`, falling back to `moe_decode_budget = 60000` (too coarse for Q4 MoE decode command-buffer pipelining, unlike `G15S`/`G16S`/`G17S` at `30000`).

## 2. Optimization Summary (Default-ON, Zero Opt-In Flags)

1. **`GatherQmmQ4W2R2S4MoeEpiBF16`** (`overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2_moe_epi.comp` + `fused_chain.cpp`):
   - Fuses `GatherQMM(Q4, gs=64, m==1, bf16)` + `InklingMoeCombine` / `ReduceSum` + optional `MoeSharedResidual` (`flags & 32`) + optional `HcInject` (`flags & 64`, lane-parallel across `hc` via `subgroupShuffle`).
   - Geometry: `128` threads (`WSUM_ROWS=2, WSUM_SUBGROUPS=4`, 8 cols/WG, `256` WGs on `N=2048` = `6.4 WGs/core`), **0 shared memory, 0 barriers**.
   - Cold `AGX_MESA_DEBUG=shaderdb`: **`553 instrs, 520 alu, 89 gprs, 274 uniforms, 0 scratch, 1024 threads, 3 loops, 0:0 spills:fills`**.
   - Collapses 4 dispatches + 3 serial barriers per MoE layer into 1 dispatch (**-120 dispatches / -120 barriers per token**). Kill switch: `MLX_OMARCHY_GATHER_Q4_MOE_EPI=0`.
2. **`Qwen4RouterFusedTopkRenormBF16`** (`overlay/mlx/backend/omarchy/shaders/qwen4_router_fused_topk.comp` + `fused_chain.cpp`):
   - Fuses bf16-weight router linear (`Qwen4RouterScoresF32` Mode 1) + `MoeRegTopkRenormBF16` Mode 1 (f32 top-K + softmax) using `GL_KHR_memory_scope_semantics` release/acquire `atomicAdd` and release `atomicStore` reset on `split_ticket_buf[row]`.
   - Geometry: `128` threads (`4` subgroups x `32` lanes = 4 experts/WG), guarded by `gl_NumSubgroups == 4u` so 16-lane `lavapipe` CI replays the exact 32-lane halving tree via `s_f32[32]` / `s_u32[32]`.
   - Cold `AGX_MESA_DEBUG=shaderdb`: **`555 instrs, 561 alu, 95 gprs, 128 uniforms, 0 scratch, 1024 threads, 2 loops, 0:0 spills:fills`**.
   - Eliminates **40 dispatches + 40 critical-path barriers per token**. Kill switch: `MLX_OMARCHY_QWEN4_ROUTER_FUSED=0`.
   - Combined with `GatherQmmQ4W2R2S4MoeEpiBF16`, Qwen4 MoE layers drop from **9 -> 5 serial waves** and **12 -> 7 dispatches** (**-160 dispatches / -160 serial barriers per token**).
3. **`G17C` `moe_q4_decode_budget = 30000`** (`overlay/mlx/backend/omarchy/encoder.h`):
   - Calibrates `{"G17C", 100000, 60000, 60000, 30000}` (matching `G15S`/`G16S`/`G17S`) while keeping `Inkling` nvfp4 (`moe_decode_budget = 60000`) and dense decode (`100000`) unchanged.

### 2.1 Dev-Build Ablation, Geometry Screening & Budget Sweep (`Qwen4-35B-A3B-4bit`, 64 tok, 0-ULP Exact)

| Configuration | Sync tok/s | Pipe tok/s | Notes |
|---|---:|---:|---|
| Base (`52cec6791`, `bw=60k`) | `67.79–70.71` | `115.76` | Post-`#2631` baseline |
| `bw=30k` only | `72.91` | `114.84` | Sync win, slight pipe dip alone |
| `bw=30k` + `MoeEpi R2S8` only | `73.09` | `117.55` | `+2.36%` pipe over `bw=30k` |
| `bw=30k` + `RouterFused` only | `74.37` | `119.52` | `+4.08%` pipe over `bw=30k` |
| `bw=30k` + `MoeEpi R2S8` + `RouterFused` | `76.16` | `122.30` | Super-additive (`9 -> 5` waves) |
| **`bw=30k` + `MoeEpi R2S4` + `RouterFused` (shipped)** | **`75.95`** | **`123.12`** | Best geometry (`89 gprs, 1024 threads, 256 WGs`) |
| Discarded `MoeEpi R4S4` (`117 gprs, 832 threads`) | — | `116.02` | Occupancy drop |
| Discarded `MoeEpi R1S4` (`512 WGs`) | — | `114.43` | Lost 2x `x` reuse & ALU amortization |

Post-fusion `moe_q4_decode_budget` dose sweep (`R2S8`): `20k: 77.08s / 117.08p`, `25k: 76.37s / 121.27p`, **`30k: 75.73s / 121.50p` (joint knee)**, `35k: 74.24s / 121.88p`, `40k: 74.27s / 122.17p`, `60k: 71.48s / 122.31p`.

## 3. Verification

### 3.1 Wheel & Binary Provenance (`scripts/mlx_provenance.py --expect-wheel`)
- **Arm A (base `52cec6791`)**:
  - Wheel: `mlx_omarchy-0.33.0.dev202612191135+52cec6791-cp312-cp312-linux_aarch64.whl` (`sha256=768f78e82c94ef524987b24157964769677ea30b3baabd75782f69b263103408`)
  - `libmlx.so`: `b60fc8d0d82480de090b2017e3c21a33bcedc823225f8ac1818a9f3314f4d19c` (`verified=match`, `version_match=true`)
- **Arm B (cand `6aff1f9d0`, identical code delta to rebased `8d21bbd06`)**:
  - Wheel: `mlx_omarchy-0.33.0.dev202612191422+6aff1f9d0-cp312-cp312-linux_aarch64.whl` (`sha256=d386f092735fcc6dcbe7aa7dbaaa45f7bfd9136a2cb755248df507e961f29462`)
  - `libmlx.so`: `f332b6e1059bbd1fea2de4164bdc9ac85e8efe705c14787861eabd0683c57b5c` (`verified=match`, `version_match=true`)

### 3.2 Static Gates & Live C++ Doctests (M5 Max GPU + `lavapipe` CI Simulation)
- `python3 scripts/check_compute_kernel_wiring.py`: PASS (`1682 declared, 1678 referenced, 1676 dispatch rows, 1675 shader targets`)
- `python3 scripts/ci/fused_parity_gate.py check`: PASS (`53 gated kernels, 4 tolerances`)
- `python3 proofs/verify_pin.py`: PASS (`13 source pins match`)
- `python3 scripts/caps_sim_guard.py`: PASS
- `omarchy_fused_chain_tests` (new differential bit-exact cases: `q4 gather_qmm moe epilogue fold is bit-exact` + `qwen4 fused bf16 router topk fold is bit-exact`):
  - **Live Apple M5 Max (`G17C B1`) GPU**: **2/2 passed, 13,152/13,152 assertions passed** (`12,812` + `340`)
  - **`lavapipe` CI simulation (`LP_NATIVE_VECTOR_WIDTH=1024`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`)**: **2/2 passed, 13,152/13,152 assertions passed**
- `omarchy_hc_residual_mix_tests` (live G17C GPU): **5/5 passed, 73/73 assertions passed**
- `omarchy_moe_shared_residual_tests` (live G17C GPU): **1/1 passed, 18/18 assertions passed**
- `omarchy_runtime_tests`: all `G17C` `calibrated_moe_q4_decode_batch_work == 30000` assertions passed.

### 3.3 Matched Two-Wheel Interleaved Release ABBA (Quiescent `m5-max-host`, `42.4°C -> 66.0°C`, Default-ON)

| Workload | Legs | Arm A (`52cec6791`) Med (Range) | Arm B (`6aff1f9d0`) Med (Range) | Med / Mean Delta | Pairs / Blocks / Non-overlap | 0-ULP SHA-256 Parity |
|---|---:|---|---|---|---|---|
| `Qwen4-35B-A3B-4bit` sync decode (`ctx 128`, 128 tok) | 8 (`ABBA BAAB`) | `66.88 tok/s` (`65.60–68.70`) | **`73.82 tok/s`** (`69.61–74.02`) | **+10.38%** / +8.66% | **4/4**, **2/2**, **yes** | Exact (`4556fa6bf2be5796`) |
| `Qwen4-35B-A3B-4bit` sync decode (`ctx 512`, 128 tok) | 8 (`ABBA BAAB`) | `65.49 tok/s` (`62.31–67.05`) | **`71.48 tok/s`** (`66.04–71.95`) | **+9.15%** / +7.92% | **4/4**, **2/2**, no* | Exact (`df6a5f53b57837f7`) |
| `Qwen4-35B-A3B-4bit` pipe decode (`ctx 128`, 128 tok) | 8 (`ABBA BAAB`) | `110.29 tok/s` (`104.78–113.76`) | **`120.75 tok/s`** (`107.65–121.43`) | **+9.49%** / +7.17% | **4/4**, **2/2**, no* | Exact (`9185ee7d8ae8c7da`) |
| `Qwen4-35B-A3B-4bit` verify `M=2` | 8 (`ABBA BAAB`) | `20.39 ms` (`20.05–20.56`) | **`19.36 ms`** (`19.28–19.50`) | **-5.05%** / -4.78% | **4/4**, **2/2**, **yes** | Exact (`17dfe4d9d7fcefee`) |
| `Qwen4-35B-A3B-4bit` verify `M=4` | 8 (`ABBA BAAB`) | `24.30 ms` (`23.95–24.54`) | **`23.91 ms`** (`23.79–24.16`) | **-1.58%** / -1.35% | **4/4**, **2/2**, no | Exact (`d2f141688837cd75`) |
| `Qwen4-35B-A3B-4bit` verify `M=8` | 8 (`ABBA BAAB`) | `34.18 ms` (`34.00–34.87`) | **`33.91 ms`** (`33.69–35.21`) | **-0.80%** / -0.38% | 3/4, 1/2, no | Exact (`d72dc9a72402044a`) |
| `Qwen4-35B-A3B-4bit` prefill (`ctx 128`) | 8 (`ABBA BAAB`) | `629.58 tok/s` (`629.43–631.16`) | `628.39 tok/s` (`618.17–628.84`) | -0.19% (neutral) | 0/4, 0/2, no | Exact (`7102bef6564cb884`) |
| `Qwen4-35B-A3B-4bit` prefill (`ctx 512`) | 8 (`ABBA BAAB`) | `1053.82 tok/s` (`1039.54–1057.13`) | `1054.03 tok/s` (`1020.88–1058.63`) | +0.02% (neutral) | 2/4, 1/2, no | Exact (`a556dee62045a611`) |
| `Inkling-2-Mini-4bit` pipe decode (`ctx 128`, non-reg) | 4 (`ABBA`) | `83.47 tok/s` (`83.36–83.57`) | **`83.62 tok/s`** (`83.59–83.65`) | +0.19% (neutral) | **2/2**, **1/1**, yes | Exact (`e2554a35cde71af4`) |
| `Inkling-2-Mini-4bit` verify `M=8` (non-reg) | 4 (`ABBA`) | `37.36 ms` (`37.35–37.37`) | **`37.24 ms`** (`37.23–37.26`) | -0.31% (neutral) | **2/2**, **1/1**, yes | Exact (`a54d218938da8056`) |

*\*Legs 0–5 had zero overlap (`sync512`: `71.33–71.95` vs `65.31–67.05`; `pipe128`: `120.53–121.43` vs `107.88–113.76`); final leg 7 ran at sustained `66.0°C` alongside leg 6 (`A`), still beating its paired Arm A leg by `+5.99%` (`sync512`) and `+2.74%` (`pipe128`).*

- **Post-ABBA Vulkan device reopen**: 2/2 consecutive fresh subprocess opens (`0.33.0.dev202612191422+6aff1f9d0`, `Device(gpu, 0)`, `sum=1024.0`).
