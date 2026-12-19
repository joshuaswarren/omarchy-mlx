# 2026-12-19 — RX 9070 (RADV GFX1201) Round 4: Q4 Coopmat16 Prefill Optimization (+10.47% Qwen3.8-9B / +5.45% Qwen3.8-4B / +3.62% Qwen1.5-MoE Prefill, +6% to +48% Kernel TFLOPS (+33% to +48% at M=2048, +6.2% to +34.7% at M=460), 0-ULP Exact)

## Environment

- **GPU**: `AMD Radeon RX 9070 (RADV GFX1201)` (RDNA4, 56 CUs, 16 GiB VRAM, 64 KiB LDS/CU, USB4 eGPU)
- **Host class**: `m2max-aarch64-egpu` (aarch64 Linux, P-core pinned `taskset -c 4-11`, serialized under GPU lock)
- **Driver**: Mesa RADV `26.3.1` (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`)
- **Runtime settings**: Default-ON (zero optimization env overrides), `HF_HUB_OFFLINE=1`, `MLX_DISABLE_COMPILE=1`, `MLX_OMARCHY_DEFER_TOKENS=0`, greedy (`temp=0.0`, `seed=0`).
- **Base commit**: `fb8995519a864aeee8fbf47ee5cc51275ff8bd64` (`git merge-base origin/main HEAD` at this head; `origin/main` tip is `0c2b30e52` after #2634). The baseline bench wheel was built from `245168518` (`origin/main`, immediately after PR #2629), an ancestor of the merge-base.
- **Candidate code commit**: `8de81024a` (shader/policy commit on this branch). `5befad5ff` and `f3903a03` are pre-rebase measured snapshots — the bench wheels were built from `5befad5ff`, which is no longer in history after the #2478 rebase. The PR's own delta is identical via git range-diff and all PR-introduced files are byte-identical between the snapshots.

## 1. Coreglass Vulkan/RADV Xray Profiling (Baseline)

Initial Coreglass Vulkan/RADV xray profiling across all three target models on `AMD Radeon RX 9070 (RADV GFX1201)` isolated dense affine Q4 cooperative-matrix prefill (`QmmPrefillQ4Coopmat16NaxV2M128K32{BF16,F16}`) as the single largest remaining prefill bottleneck:

- `nvythong/Qwen3.8-9B-Distill-mlx-4Bit`: **62.8%** of prefill GPU time (`QmmPrefillQ4Coopmat16NaxV2M128K32BF16`)
- `nvythong/Qwen3.8-4B-Distill-mlx-4Bit`: **58.3%** of prefill GPU time (`QmmPrefillQ4Coopmat16NaxV2M128K32BF16`)
- `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit`: **22.7%** of prefill GPU time (`QmmPrefillQ4Coopmat16NaxV2M128K32F16`, alongside `23.0%` `GatherQmmTileAffineQ4Coopmat16V2M64K32F16`)

Inspecting Mesa RADV ACO disassembly (`RADV_DEBUG=shaders,shaderstats,nocache`) of `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` (`LDS = 24,576 B`, `VGPRs = 120`, `VALU = 980`, `VOPD = 0`) exposed five compounding bottlenecks on RDNA4 GFX1201:

1. **Occupancy capped at 2 workgroups/CU**: `sX[128*40]` (10,240 B) + `sW[128*40]` (10,240 B) + `sDrain[4*256]` (4,096 B) = `24,576 B` fits only `floor(65,536 / 24,576) = 2` WGs/CU on 64 KiB CU LDS.
2. **4-way LDS bank conflicts on `coopMatLoad`**: `SX_STRIDE = SW_STRIDE = 40` elements (`80 B` = `20` dwords, `gcd(20, 32) = 4`) causes 4-way bank conflicts across `ds_load_b64` accesses (`row 0` & `row 8`, `row 5` & `row 13` collide).
3. **BF16 Q4 dequant NaN-check bloat**: scalar `bfloat16_t(fma(float((word >> k) & 0xFu), sc, bi))` compiles in RADV ACO to `v_bfe_u32 + v_cvt_f32_u32 + v_fma_f32 + v_mov_b16 + v_cmp_eq_f32 + v_cndmask_b32` with 5 `s_wait_alu 0xf1ff` stalls (`134` instructions for 16 weights).
4. **8x serialized `s_wait_dscnt 0x0` stalls per `K=32` step**: inner-K `if ((sg_row_base + 16/32/48) < tile_rows)` branches split the 16 `v_wmma` instructions across 8 basic blocks, preventing LDS load overlap and barrier hoisting even though `sX` is already zero-padded for out-of-bounds rows and `drain_one` guards writes by `< tile_rows`.
5. **Redundant per-32-K `scales`/`biases` loads and serialized X/W VMEM bursts**: separate `if (x_valid)` / `if (col_ok)` blocks serialize `input_x` loads ahead of `input_w`/`scales`/`biases`, and `group_size >= 64` re-fetches identical 2-byte `scales`/`biases` every 32 K-elements.

## 2. Optimization (`QmmPrefillQ4Coopmat16NaxV2M128K32Radv{BF16,F16}`)

Added a dedicated RADV GFX1201 Q4 128x128x32 cooperative-matrix prefill shader (`overlay/mlx/backend/omarchy/shaders/qmm_prefill_coopmat16_nax_v2_radv.comp`), compiled into two default-ON kernels (`QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16` and `QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16`) gated by `qmm_prefill_q4_nax_v2_radv_default_part(device_name)` (`overlay/mlx/backend/omarchy/gather_tile_policy.h`) and `coopmat_caps.shader_int16` (`capsim::require_backed`). Non-RADV targets (`Apple G17C`, `NVIDIA`, `Intel`) are completely untouched.

- **3 workgroups/CU occupancy + 2-way peak LDS bandwidth**: `SX_STRIDE = SW_STRIDE = 36` (`18` dwords, `gcd(18, 32) = 2` -> 2-way minimum LDS reads) and `sDrain[2*256]` (2,048 B, 4 epilogue phases) reduce total LDS from `24,576 B` to **`20,480 B`** (`3 * 20,480 = 61,440 <= 65,536 B`, +50% occupancy).
- **Packed `shared uint` staging + `ubyte0..3` Q4 extraction**: `(word & 0x0F0F0F0Fu)` / `((word >> 4u) & 0x0F0F0F0Fu)` with `bitfieldExtract(..., 0/8/16/24, 8)` lowers to `v_cvt_f32_ubyte0..3`; `packUint2x16` lowers to `v_mov_b16`/`v_perm_b32` (BF16, bit-exact to Mesa RADV `f2bf` truncation) and `v_fma_mixlo_f16`/`v_fma_mixhi_f16` (F16, bit-exact to `float16_t(fma(...))`).
- **Unbranched WMMA loop + ACO split-barrier hoist**: removing inner-K `tile_rows` checks allows ACO to issue all 24 `ds_load_b64` in one burst, hoist `s_barrier_signal -1` above all 16 `v_wmma` instructions, and execute all 16 WMMAs back-to-back with zero `s_wait_dscnt(0)` stalls.
- **Unbranched interior-tile `k0 += 64u` loop** (`tile_rows == 128 && n0 + 128 <= N && g_shift >= 6 && K % 64 == 0`): loads `scales`/`biases` once per 64 K-elements and lets ACO coalesce all 4 `buffer_load_b128` (`X`) + 2 `buffer_load_b64` (`W`) into one overlapped VMEM burst across both 32-K sub-steps.

### RADV Shaderstats (`RADV_DEBUG=shaderstats,nocache`)

| Kernel | LDS (B) | WGs/CU (64 KiB) | VGPRs | SGPRs | Spills | Scratch | VOPD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `QmmPrefillQ4...M128K32BF16` | 24,576 | 2 | 120 | 108 | 0 | 0 | 0 |
| Cand `QmmPrefillQ4...M128K32RadvBF16` | **20,480** | **3** | 168 | 108 | 0 | 0 | **66** |
| Base `QmmPrefillQ4...M128K32F16` | 24,576 | 2 | 96 | 108 | 0 | 0 | 36 |
| Cand `QmmPrefillQ4...M128K32RadvF16` | **20,480** | **3** | 168 | 108 | 0 | 0 | **66** |

## 3. Wheel Provenance (Two Distinct Clean Diagnostic Builds)

Verified via `scripts/mlx_provenance.py` (`verified=match`, `version_match=true` on both arms; clean CMake caches):

- **Base (`origin/main` `245168518`)**:
  - Version: `0.33.0.dev202612191041+diag.2451685`
  - `mlx/lib/libmlx.so` SHA-256: `9aff004119a9aad22a757915ccb7623239d9cd914c847d752a5f28408b59d3b6`
- **Candidate (`5befad5ff`)**:
  - Version: `0.33.0.dev202612191045+diag.5befad5`
  - `mlx/lib/libmlx.so` SHA-256: `4509cc5b7777f30c8d845e8ee16a73fba4360b49c04bca4fa87f6b6c03c89192`

## 4. Coreglass Xray Diff (`Qwen3.8-9B-Distill-mlx-4Bit`, ctx=2001)

`coreglass xray --diff --compare` between Base (`+diag.2451685`) and Candidate (`+diag.5befad5`) at matched GPU clocks (unchanged kernels within 1.4%: `CopyGeneralU128` `85.82 -> 84.62 ms`, `GatedDeltaPrefillRecur32BF16` `80.52 -> 81.32 ms`, `BinaryVecBF16` `52.64 -> 53.23 ms`):

- Removed: `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` = `796.77 ms`
- Added: `QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16` = **`638.44 ms`** (**`-158.33 ms` / `-19.87%` / `1.248x` faster**)
- Greedy 16-token digest: `0fc6f853ce1c880a` (identical on both arms).

## 5. Verification & 0-ULP Parity

- **Static CI gates**:
  - `python3 proofs/verify_pin.py`: `13 source pins match`
  - `python3 scripts/check_compute_kernel_wiring.py`: `ok — 1679 declared, 1675 referenced, 1673 dispatch rows, 1672 shader targets, 4 dead entries`
  - `python3 scripts/ci/fused_parity_gate.py check`: `fused-parity: 51 gated kernels, 4 tolerances, 151 unverified`
  - `python3 scripts/privacy_check.py`: pass
- **Live Python & C++ unit tests on RX 9070 (`+diag.5befad5`)**:
  - `unittest tests/test_qmm_prefill_nax_v2_radv.py tests/test_qmm_prefill_nax_v2_f16.py tests/test_qmm_prefill_nax_v2_k64_guard.py`: **11/11 passed** (including `glslc`, `spirv-val`, live RADV GFX1201 dispatch verification, `MLX_OMARCHY_NAX_V2=0` fallback, `K % 64 == 32` fallback, and 0-ULP parity vs V1 + float64 reference).
  - Pure C++ policy test (`qmm_prefill_q4_nax_v2_radv_default_part`): **pass**.
- **Op-level 0-ULP parity (`+diag.2451685` vs `+diag.5befad5`)**:
  - **`0 / 52,897,032`** uint16 bit diffs across 24 BF16 + F16 Q4 tensors (`group_size` in `{32, 64, 128}`, full and partial M/N/K shapes).
- **Post-ABBA Vulkan device reopen check (2x fresh processes on `+diag.5befad5`)**:
  - Both processes cleanly opened `AMD Radeon RX 9070 (RADV GFX1201)` and returned `1024.0`.

## 6. Matched Two-Wheel Interleaved ABBA Results (Default-ON, Zero Env Flags)

Each end-to-end leg ran in a fresh P-core-pinned (`taskset -c 4-11`) process under GPU lock with 1 full-prompt warmup (`max_tokens=4`) followed by 1 measured prefill + 64 greedy tokens (`temp=0.0`, `seed=0`) in strict `B A A B` blocks.

### End-to-End Prefill (48 Legs Total — 21/24 Interleaved Pairs Won, 48/48 0-ULP Exact)

| Model | Prompt Tokens | Legs | Base Prefill Med | Cand Prefill Med | Delta | Pair Wins | 64-tok Greedy Digest |
|---|---:|---:|---:|---:|---:|---:|---|
| `nvythong/Qwen3.8-9B-Distill-mlx-4Bit` | 2001 | 12 (`BAAB` x3) | `2085.3 tok/s` (`959.6 ms`) | **`2303.6 tok/s`** (`868.7 ms`) | **`+10.47%`** | **6/6** | `9ad473b7f1a465e9` (12/12) |
| `nvythong/Qwen3.8-9B-Distill-mlx-4Bit` | 451 | 8 (`BAAB` x2) | `1523.2 tok/s` (`296.1 ms`) | **`1614.7 tok/s`** (`279.3 ms`) | **`+6.01%`** | **4/4** | `9ad473b7f1a465e9` (8/8) |
| `nvythong/Qwen3.8-4B-Distill-mlx-4Bit` | 2001 | 12 (`BAAB` x3) | `2836.1 tok/s` (`705.5 ms`) | **`2990.7 tok/s`** (`669.1 ms`) | **`+5.45%`** | **5/6** | `736b65f49d8daeec` (12/12) |
| `nvythong/Qwen3.8-4B-Distill-mlx-4Bit` | 451 | 8 (`BAAB` x2) | `1911.4 tok/s` (`236.0 ms`) | **`1997.0 tok/s`** (`225.8 ms`) | **`+4.48%`** | **3/4** | `f58f8eb9fda43ba6` (8/8) |
| `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` | 2001 | 8 (`BAAB` x2) | `3467.3 tok/s` (`577.1 ms`) | **`3592.8 tok/s`** (`556.9 ms`) | **`+3.62%`** | **3/4** | `ca76872e04572ad0` (8/8) |

Raw per-leg prefill tok/s (protocol order):
- `Qwen3.8-9B` ctx=2001: Base `[2083.07, 2094.96, 2089.21, 2052.83, 2087.44, 2067.81]`; Cand `[2274.16, 2233.33, 2348.54, 2237.72, 2333.81, 2333.11]`
- `Qwen3.8-9B` ctx=451: Base `[1585.67, 1532.55, 1513.93, 1493.44]`; Cand `[1716.34, 1604.11, 1588.51, 1625.35]`
- `Qwen3.8-4B` ctx=2001: Base `[2747.95, 2784.79, 2796.97, 2930.35, 2909.08, 2875.14]`; Cand `[2962.72, 2881.46, 3067.02, 3044.74, 2894.08, 3018.61]`
- `Qwen3.8-4B` ctx=451: Base `[1879.91, 2087.17, 1935.78, 1886.93]`; Cand `[2007.79, 1986.27, 2035.37, 1945.35]`
- `Qwen1.5-MoE-A2.7B` ctx=2001: Base `[3646.80, 3533.32, 3386.39, 3401.33]`; Cand `[3587.23, 3567.72, 3629.38, 3598.33]`

Decode kernels are completely untouched by this change (64-token decode medians across ctx=451 / ctx=2001 track bimodal RDNA4 SCLK states: `Qwen3.8-9B` ctx=451 `71.28 -> 71.64 tok/s`, `Qwen3.8-4B` ctx=451 `98.59 -> 99.29 tok/s`, `Qwen1.5-MoE` ctx=2001 `69.56 -> 75.17 tok/s`).

### Isolated Op-Level Q4 `quantized_matmul` ABBA (8 Legs, `BAAB` x2, 4/4 Pair Wins on Every Shape)

| Shape (`dtype M x N x K`, Q4 g64) | Base Med (TFLOPS) | Cand Med (TFLOPS) | Speedup |
|---|---:|---:|---:|
| `bf16  460 x  4096 x  4096` | `55.35` | **`66.60`** | **`+20.3%`** |
| `bf16  460 x 12288 x  4096` | `60.20` | **`77.25`** | **`+28.3%`** |
| `bf16  460 x  4096 x 12288` | `59.55` | **`80.20`** | **`+34.7%`** |
| `bf16  460 x  9216 x  2560` | `61.70` | **`73.50`** | **`+19.1%`** |
| `bf16 2048 x  4096 x  4096` | `65.20` | **`88.00`** | **`+35.0%`** |
| `bf16 2048 x 12288 x  4096` | `59.40` | **`83.00`** | **`+39.7%`** |
| `bf16 2048 x  4096 x 12288` | `58.55` | **`86.60`** | **`+47.9%`** |
| `f16   460 x  2048 x  2048` | `55.55` | **`59.00`** | **`+6.2%`** |
| `f16   460 x  5632 x  2048` | `63.60` | **`68.65`** | **`+7.9%`** |
| `f16  2048 x 12288 x  4096` | `63.25` | **`84.35`** | **`+33.4%`** |

## 7. Held-Back / Falsified Prototypes (Not Shipped)

1. **56-CU wave-exact BF16 decode tiles** (`ResNorm D=4096 R2S19`, `ResNorm D=2560 R2S23`, `SwiGLU R2S28`, `Multi 4M R2S28`): 0-ULP bit-exact and cut `ResNorm D=4096` GPU time by `-12.0%` (`4038.1 -> 3552.6 us/tok`) in Coreglass xray, but 8-leg interleaved `BAAB` e2e decode measured `+2.24%` on `Qwen3.8-9B` (`72.86 -> 74.49 tok/s`) and `+1.08%` on `Qwen3.8-4B` (`105.51 -> 106.65 tok/s`) — below the `>= +3.0%` default-on gate. Held back.
2. **`gather_qmm_tile_affine_coopmat16_v2.comp` `k0 += 64` prototype**: 0-ULP bit-exact across 12 BF16/F16 Q4/Q8 tensors, but gating `input_x` with `if (x_valid)` inside `k0 += 64` degraded ACO VMEM scheduling on short MoE expert runs (`run_len ~ 31 < 64`), regressing `Qwen1.5-MoE` ctx=451 prefill by `-6.6%`. Dropped; original `gather_qmm_tile_affine_coopmat16_v2.comp` retained verbatim.
3. **Register-prefetched K-loop + 2D L2 workgroup swizzling (`GROUP_M = 4/8`) + `subgroupShuffleXor` `b128` weight loads**: All 0-ULP bit-exact, but added VGPR/shuffle overhead and trailed the simpler `k0 += 64` `uvec2` loop (`gm0_b64`) in warmed mirror ABBA. Dropped.
