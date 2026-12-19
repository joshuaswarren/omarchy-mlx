# 2026-12-19 — RX 9070 (RADV GFX1201) Round 5: Expert-Aligned Q4 Affine GatherQMM V2 (+7.34% / +5.48% / +3.78% / +3.10% Qwen1.5-MoE Prefill, +17.3% to +152.7% Kernel Speedup, 0-ULP Exact)

## Environment

- **GPU**: `AMD Radeon RX 9070 (RADV GFX1201)` (RDNA4, 56 CUs, 16 GiB GDDR6, 64 KiB LDS/CU, USB4 eGPU)
- **Host class**: `m2max-aarch64-egpu` (aarch64 Linux, P-core pinned `taskset -c 4-11`, serialized under GPU lock)
- **Driver**: Mesa RADV `26.3.1` (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`)
- **Runtime settings**: Default-ON (zero optimization env overrides), `HF_HUB_OFFLINE=1`, `MLX_DISABLE_COMPILE=1`, `MLX_OMARCHY_DEFER_TOKENS=0`, greedy (`temp=0.0`, `seed=0`).
- **Base commit**: `63efb4415` (`origin/main`, includes merged PR `#2629`, `#2631`, and Round 4 `#2632`).
- **Candidate code commit**: `f30a3b868` (shader, policy, wiring, and tests).

## 1. Coreglass Vulkan/RADV Profiling (Post-#2632 Baseline)

Phase-split Coreglass dispatch profiling (`MLX_OMARCHY_GPU_PROFILE_DISPATCH=1`) and `RADV_DEBUG=shaderstats` across `Qwen3.8-9B-Distill-mlx-4Bit`, `Qwen3.8-4B-Distill-mlx-4Bit`, and `Qwen1.5-MoE-A2.7B-Chat-4bit` on `AMD Radeon RX 9070 (RADV GFX1201)` isolated sorted-expert Q4 affine cooperative-matrix MoE prefill (`GatherQmmTileAffineQ4Coopmat16V2M{64,128}K32{F16,BF16}`) plus its `8 rows/expert` tail-chunk fallback (`GatherQmmQ4W2R2S8SwigluF16` + `GatherQmmQ4W2R4S8F16`) as the single largest remaining unoptimized prefill bottleneck (~21–28% of `Qwen1.5-MoE-A2.7B` prefill time after `#2632`):

1. **Fixed-tile expert splits (+17% to +47% wasted weight reads)**: fixed 64- and 128-row tiles split sorted expert runs across tile boundaries, forcing adjacent workgroups to redundantly read and dequantize the same expert's Q4 weights (`60 + 28 = 88` weight scans for `M64` at `r=1800`, `60 + 15 = 75` for `M128` at `r=2048`).
2. **LDS bank conflicts & occupancy ceiling**: `SX_STRIDE = SW_STRIDE = 40` (`20` dwords, `gcd(20, 32) = 4`) causes 4-way LDS bank conflicts on `coopMatLoad`, and `sDrain[4*256]` (4,096 B) + `sLhs` brings `M128` LDS to `24,576 B` (2 WGs/CU on 64 KiB CU LDS).
3. **Subgroup under-utilization & branchy inner-K WMMA**: the `2x4` subgroup layout leaves half the subgroups idle whenever `run_len <= 64` (true for the majority of experts on 60-expert MoE prefill), while nested `if ((sg_row_base + 16/32/48) < run_len)` branches inside the K-loop prevent ACO from overlapping `ds_load_b64` and hoisting `s_barrier_signal` above `v_wmma`.
4. **Redundant scale/bias loads & BF16 NaN-check bloat**: reloading identical `scales`/`biases` every 32 K-elements when `group_size >= 64` and converting BF16 weights through `bfloat16_t(uintBitsToFloat(...))` adds per-nibble NaN checks and `s_wait_alu` stalls.
5. **Tail-chunk fallback at `< 8 rows/expert`**: prompts with ~100–120 token tail chunks (e.g., `ctx=2151` -> 103-token tail = `412` rows = `6.87 rows/expert` across 60 experts) miss `index_count >= 8 * tile_experts` (`480`) in both `primitives.cpp` and `fused_chain.cpp` and fall back to the 1-row decode GEMV (`GatherQmmQ4W2R2S8SwigluF16` + `GatherQmmQ4W2R4S8F16`, ~2.4x–2.5x slower).

## 2. Optimization (`GatherQmmTileAffineQ4Coopmat16V2M{64,128}K32Radv{F16,BF16}`)

Added `overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_affine_coopmat16_v2_radv.comp`, compiled into four default-ON kernels on `RADV GFX1201` (`GatherQmmTileAffineQ4Coopmat16V2M64K32Radv{F16,BF16}` and `GatherQmmTileAffineQ4Coopmat16V2M128K32Radv{F16,BF16}`), gated by pure policy helpers `gather_qmm_tile_affine_q4_v2_radv_default_part()` and `gather_qmm_tile_coopmat16_affine_min_rows_per_expert()` (`6` on `RADV GFX1201`, `8` everywhere else) in `overlay/mlx/backend/omarchy/gather_tile_policy.h` with `shader_int16` `capsim::require_backed` guards in `overlay/mlx/backend/omarchy/primitives.cpp` and matching tail admission in `overlay/mlx/backend/omarchy/fused_chain.cpp`. Non-RADV targets (`Apple G17C`, `NVIDIA`, `Intel`) are completely untouched.

- **Expert-aligned chunking with `WIN = TILE_M / 2` workgroup windows**: each expert's sorted rows `[rb, re)` partition into `TILE_M`-row chunks starting at `rb`, and workgroup `j` owns every chunk start falling in `[j*WIN, (j+1)*WIN)`. Eliminates fixed-tile expert boundary splits, parallelizes skewed hot experts (real `Qwen1.5-MoE` prompts put 290–436 rows on the hottest expert) across CUs, and removes `sLhs` LDS (direct `lhs_index` register load).
- **3 WGs/CU occupancy + 2-way peak LDS bandwidth**: `SX_STRIDE = SW_STRIDE = 36` (`18` dwords, `gcd(18, 32) = 2`) + `sDrain[2*256]` (4 epilogue phases) cut LDS to **`15,872 B`** for `TM=64` (`16,384 B` aligned) and **`20,480 B`** for `TM=128`.
- **1x8 (`TM=64`) and interleaved 2x4 (`TM=128`) subgroup layouts**: `TM=64` assigns 16 N-columns to each of the 8 subgroups so all 8 subgroups stay active even at `run_len <= 16` with only 4 `ACC_T` accumulators/SG (`Code size = 7,124 B` F16 / `10,004 B` BF16, `12 sg/SIMD`, `0` spills); RADV selects `TM=64` below `64 rows/expert` and `TM=128` at `>= 64 rows/expert`.
- **Branchless clamped-X `k0 += 64u` loop + packed uint32 staging**: clamping out-of-bounds activation rows to `min(row, run_len - 1)` and masking `sX` writes with bitwise AND keeps the entire `k0 += 64u` loop branch-free so ACO overlaps `X`, `W`, `scales`, and `biases` VMEM loads in one clause and hoists `s_barrier_signal` above unbranched `v_wmma` bursts.
- **0-ULP bit-exact**: F16 uses `float16_t(fma(...))` via `float16BitsToUint16`; BF16 preserves exact unfused `precise float wv = sc * float(q) + bi` with RNE rounding directly into packed `uint32` `sW`.

### RADV Shaderstats (`RADV_DEBUG=shaderstats,nocache`)

| Kernel | LDS (B) | Code Size (B) | VGPRs | SGPRs | Spills | sg/SIMD | VOPD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `GatherQmmTileAffineQ4...M128K32F16` | 24,576 | 9,500 | 96 | 108 | 0 | 8 | — |
| Cand `GatherQmmTileAffineQ4...M64K32RadvF16` | **16,384** | **7,124** | 120 | 108 | 0 | **12** | 33 |
| Cand `GatherQmmTileAffineQ4...M128K32RadvF16` | **20,480** | 11,184 | 168 | 108 | 0 | 9 | 65 |
| Cand `GatherQmmTileAffineQ4...M64K32RadvBF16` | **16,384** | **10,004** | 120 | 108 | 0 | **12** | 81 |
| Cand `GatherQmmTileAffineQ4...M128K32RadvBF16` | **20,480** | 16,048 | 192 | 108 | 0 | 8 | 110 |

## 3. Wheel Provenance (Two Distinct Clean `DEV_RELEASE=1` Release Wheels)

Verified via `scripts/mlx_provenance.py --expect-wheel` (`verified=match`, `version_match=true` on both arms; clean CMake caches, NO `--diagnostics`):

- **Base (`origin/main` `63efb44`)**:
  - Version: `0.33.0.dev202612191509+63efb44`
  - Wheel SHA-256: `f343d74060c15a74efbc1ea46a001bc31f5846fa79e74574cd1c57e2ec4384e4`
  - `mlx/lib/libmlx.so` SHA-256: `cff3c293b971d83e84fe6fc3840677a9e5f00c5f630b4955f37dc33ae29b9f44`
- **Candidate (`f30a3b8`)**:
  - Version: `0.33.0.dev202612191513+f30a3b8`
  - Wheel SHA-256: `d15af981ff552a81b73e25aaaf85e754cf5a78ba7bfe5009e0c6cbe674512266`
  - `mlx/lib/libmlx.so` SHA-256: `40b5bf6facce06caa2cd322e0183d50da106af1fb720dfb502b261f5e7d1c650`

## 4. Verification & 0-ULP Parity

- **Static CI gates**:
  - `python3 proofs/verify_pin.py`: `13 source pins match`
  - `python3 scripts/check_compute_kernel_wiring.py`: `ok — 1684 declared, 1680 referenced, 1678 dispatch rows, 1677 shader targets, 4 dead entries`
  - `python3 scripts/ci/fused_parity_gate.py check`: `fused-parity: 51 gated kernels, 4 tolerances, 152 unverified`
  - `python3 -m unittest tests/test_fused_parity_gate.py`: `21/21 OK`
  - `python3 scripts/caps_sim_guard.py`: pass
  - `python3 scripts/privacy_check.py 63efb4415..HEAD`: clean
- **Live Python & C++ unit tests on RX 9070 (Candidate release wheel `+f30a3b8`)**:
  - `unittest tests/test_gather_qmm_tile_affine_v2_radv.py tests/test_gather_qmm_tile_affine_v2.py tests/test_gather_qmm_swiglu.py tests/test_qmm_prefill_nax_v2_radv.py`: **12/12 passed** (including `glslc`, `spirv-val`, live RADV GFX1201 dispatch for all 4 new kernels, skewed hot-expert & empty-expert 0-ULP parity vs V1, and `MLX_OMARCHY_NAX_V2=0` fallback).
  - Pure C++ policy test (`gather_qmm_tile_affine_q4_v2_radv_default_part` + `gather_qmm_tile_coopmat16_affine_min_rows_per_expert`): **pass**.
- **Op-level cross-wheel 0-ULP parity (`+63efb44` vs `+f30a3b8`)**:
  - **`0 / 20,975,872`** uint16 diffs across all 13 F16 + BF16 Q4 MoE tensors where both arms dispatch coopmat16 (`g32/g64/g128`, ragged N, `M64` & `M128`), and **`0 / 22,271,232`** uint16 diffs across all 15 tensors (including 7.7 r/e tail chunks) against Base with `MLX_OMARCHY_GATHER_QMM_COOPMAT16=1`.
- **Post-ABBA Vulkan device reopen check (2x consecutive fresh processes on `+f30a3b8`)**:
  - `reopen 1 AMD Radeon RX 9070 (RADV GFX1201) 1024.0`
  - `reopen 2 AMD Radeon RX 9070 (RADV GFX1201) 1024.0`

## 5. Matched Two-Wheel Interleaved RELEASE ABBA Results (Default-ON, Zero Env Flags)

Each end-to-end leg ran `scripts/bench_decode.py` (`--tokens 64 --warmup-tokens 4 --temp 0.0 --seed 0 --raw-prompt --wheel <whl>`) in a fresh P-core-pinned (`taskset -c 4-11`) process under GPU lock in strict `B A A B` blocks.

### End-to-End Prefill (48 Legs Total — 20/20 MoE Pairs Won, 48/48 0-ULP Exact Digests)

| Model | Prompt | Prompt Tokens | Legs | Base Prefill Med (`63efb44`) | Cand Prefill Med (`f30a3b8`) | Delta | Pair Wins | 64-tok Greedy Digest |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` | `fox` x215 (with 103-tok tail) | 2151 | 12 (`BAAB` x3) | `3325.04 tok/s` | **`3569.07 tok/s`** | **`+7.34%`** | **6/6** | `ca76872e04572ad0` (12/12) |
| `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` | `fox` x45 | 451 | 8 (`BAAB` x2) | `2164.86 tok/s` | **`2283.39 tok/s`** | **`+5.48%`** | **4/4** | `d461357be9179771` (8/8) |
| `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` | diverse prose (with 197-tok tail) | 2245 | 8 (`BAAB` x2) | `3333.10 tok/s` | **`3459.16 tok/s`** | **`+3.78%`** | **4/4** | `9ec7b04fd6d1152d` (8/8) |
| `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` | `fox` x200 | 2001 | 12 (`BAAB` x3) | `3683.03 tok/s` | **`3797.36 tok/s`** | **`+3.10%`** | **6/6** | `ca76872e04572ad0` (12/12) |
| `nvythong/Qwen3.8-4B-Distill-mlx-4Bit` (control) | `fox` x45 | 451 | 4 (`BAAB` x1) | `2148.57 tok/s` | `2145.37 tok/s` | `-0.15%` | dense control | `f58f8eb9fda43ba6` (4/4) |
| `nvythong/Qwen3.8-9B-Distill-mlx-4Bit` (control) | `fox` x45 | 451 | 4 (`BAAB` x1) | `1790.13 tok/s` | `1732.66 tok/s` | `-3.21%` | dense control | `9ad473b7f1a465e9` (4/4) |

Raw per-leg `Qwen1.5-MoE-A2.7B` prefill tok/s (protocol order):
- `ctx=2151`: Base `[3325.45, 3153.58, 3324.62, 3364.77, 3338.51, 3223.21]`; Cand `[3580.32, 3596.36, 3449.24, 3402.91, 3592.56, 3557.82]`
- `ctx=451`: Base `[2174.69, 2230.22, 2149.46, 2155.03]`; Cand `[2241.19, 2276.44, 2347.38, 2290.34]`
- `ctx=2245` (diverse): Base `[3321.68, 3382.64, 3242.55, 3344.52]`; Cand `[3489.77, 3428.54, 3399.09, 3555.36]`
- `ctx=2001`: Base `[3755.71, 3537.65, 3702.98, 3688.35, 3677.71, 3582.81]`; Cand `[3815.85, 3728.69, 3811.12, 3802.13, 3792.60, 3669.31]`

Decode kernels are completely untouched (`Qwen1.5-MoE` 64-tok decode medians: `ctx=2001` `74.63 -> 75.51 tok/s`, `ctx=2151` `72.85 -> 72.24 tok/s`, `ctx=451` `76.10 -> 80.08 tok/s`, `ctx=2245` `70.63 -> 70.46 tok/s`).

### Isolated Op-Level Q4 `gather_qmm` RELEASE ABBA (8 Legs, `BAAB` x2, 53/56 Pair Wins)

| Shape (`dtype`, routing, `K x N`, Q4 g64) | Base Med | Cand Med | Speedup | Pair Wins |
|---|---:|---:|---:|---:|
| `f16  down    real_tail_c115 (r=460, 23/60 exp)` | `850.0 us` (`3.19 TF`) | **`336.4 us` (`8.06 TF`)** | **`+152.7%` (`2.53x`)** | **4/4** |
| `f16  gate/up real_tail_c115 (r=460, 23/60 exp)` | `767.3 us` (`3.53 TF`) | **`322.4 us` (`8.41 TF`)** | **`+138.0%` (`2.38x`)** | **4/4** |
| `bf16 unif E60 r1800 2048x1408 (30 r/e)` | `1030.3 us` (`10.08 TF`) | **`591.2 us` (`17.56 TF`)** | **`+74.3%` (`1.74x`)** | **4/4** |
| `f16  unif E60 r1800 2048x1408 (30 r/e)` | `945.4 us` (`10.98 TF`) | **`578.9 us` (`17.93 TF`)** | **`+63.3%` (`1.63x`)** | **4/4** |
| `bf16 unif E60 r2048 1408x2048 (34 r/e)` | `814.8 us` (`14.50 TF`) | **`547.1 us` (`21.59 TF`)** | **`+48.9%` (`1.49x`)** | **4/4** |
| `bf16 unif E60 r2048 2048x1408 (34 r/e)` | `876.6 us` (`13.47 TF`) | **`592.2 us` (`19.94 TF`)** | **`+48.0%` (`1.48x`)** | **4/4** |
| `f16  unif E60 r460  2048x1408 (7.7 r/e)` | `761.7 us` (`3.48 TF`) | **`530.3 us` (`5.00 TF`)** | **`+43.6%` (`1.44x`)** | **4/4** |
| `f16  gate/up real_div_c512 (r=2048, 43/60 exp)` | `703.4 us` (`16.28 TF`) | **`512.5 us` (`22.35 TF`)** | **`+37.2%` (`1.37x`)** | **4/4** |
| `f16  gate/up real_fox_c450 (r=1804, 23/60 exp)` | `605.2 us` (`17.57 TF`) | **`449.8 us` (`23.64 TF`)** | **`+34.5%` (`1.35x`)** | **4/4** |
| `f16  down    real_fox_c450 (r=1804, 23/60 exp)` | `532.0 us` (`20.01 TF`) | **`428.1 us` (`24.84 TF`)** | **`+24.3%` (`1.24x`)** | **3/4** |
| `f16  unif E60 r360  2048x1408 (6 r/e)` | `626.4 us` (`3.31 TF`) | **`514.9 us` (`4.03 TF`)** | **`+21.6%` (`1.22x`)** | **3/4** |
| `f16  unif E60 r2048 1408x2048 (34 r/e)` | `639.3 us` (`18.47 TF`) | **`527.5 us` (`22.39 TF`)** | **`+21.2%` (`1.21x`)** | **4/4** |
| `f16  down    real_div_c512 (r=2048, 43/60 exp)` | `608.4 us` (`18.83 TF`) | **`507.9 us` (`22.55 TF`)** | **`+19.8%` (`1.20x`)** | **3/4** |
| `bf16 unif E8  r2048 2048x1408 (256 r/e)` | `515.8 us` (`22.90 TF`) | **`439.7 us` (`26.86 TF`)** | **`+17.3%` (`1.17x`)** | **4/4** |

## 6. Falsified / Dropped Prototypes (Not Shipped)

1. **0-ULP 2-pass `SdpaDecodeNativeRopeOutgateRadv{P1,P2}BF16Hd256` (v1 & v2)**: verified `0 / 30,720` output diffs and `0 / 12,288` K-cache diffs, cut profiled dispatch time by `-26.6 us`, but unprofiled `BAAB` decode on `Qwen3.8-4B` (`c2151`/`c4301`) was neutral within clock variance because SDPA HD256 is only ~4.5–9% of 4B decode at 3.18 GHz. Dropped.
2. **F16 `QMM_W2_PIPE` + aligned-`N` F16 `GemvGroup` fusion on `Qwen1.5-MoE` decode**: verified 0-ULP, but `unpackHalf2x16` + double-buffered loads increased VGPR pressure and regressed `Qwen1.5-MoE` decode (`~77 -> 64 tok/s`), confirming PR `#2629`'s unfused `QmmVecQ4WordSubgroupF16R2S4W2` is already optimal on RADV GFX1201. Dropped.
3. **Per-expert grid (`grid.y = E`) and `WIN = 16` / `WIN = TM` windowing**: per-expert grid (`Z=1`) serialized skewed hot experts (`315–436` rows on real `Qwen1.5-MoE` prompts); `WIN = 16` launched excess empty windows (`558–646 us`); `WIN = TM` increased multi-expert tail latency (`666–799 us`). `WIN = TILE_M / 2` (`32` for `M64`, `64` for `M128`) beat every alternative on both real skewed and uniform distributions.
