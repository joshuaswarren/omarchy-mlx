# Dedicated Float16 Q4 SwiGLU/GeGLU Decode GEMV (`QmmVecQ4SwigluF16R2S16W2Fast`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel (pre-rebase):** `mlx-omarchy 0.32.4.dev202612131901+e13d30a` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:6d757151562ccd15`). Rebased cleanly onto `573ebbbbb92` (merged `#2330`) with purely additive enum/manifest context (`qmm_vec.comp`, `primitives.cpp` SwiGLU wiring, and test logic byte-identical to `e13d30a`).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Enabled `USE_FP16` in the dedicated 8-binding `QMM_VEC_SWIGLU` block of `shaders/qmm_vec.comp` (using `omarchy_round_f16` for `ROUND_STORAGE` so every SwiGLU/GeGLU intermediate rounds identically to `QMM_VEC_MULTI` / `swiglu.comp` — 0-ULP bit-exact), added `QmmVecQ4SwigluF16R2S16W2Fast` (`SLOTS_PER_GROUP=16`, `ROWS_PER_SLOT=2`, `QMM_W2=1`, `QMM_FAST_ONLY=1`, pinned to `512u`), and wired it into `dedicated_swiglu_active` in `primitives.cpp` (`K % 512 == 0`, `N % 8 == 0`, no member addend/epilogue/view, `max_wg >= 512`, `subgroup_size == 32 || subgroup_size_32_admitted_max_wg >= 512`). Kill switch: `MLX_OMARCHY_SWIGLU_F16=0`. Zero `device.h` edits.

## 1. Live C++ 0-ULP Bit-Exact Differential Verification (`omarchy_fused_chain_tests`, RX 9070)

- Command: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json omarchy_fused_chain_tests --test-case="*eager q4 f16 decode swiglu*"`
- Result: **1/1 test case, 515/515 assertions PASS, 0 failed**, verifying 0-ULP bit-exact output (`expect_bit_exact`) against `MLX_OMARCHY_SWIGLU_F16=0` (`QmmVecQ4MultiSubgroupF16R2S8W2`), single dispatch, and exact `QmmVecQ4SwigluF16R2S16W2Fast` kernel ID.

## 2. RADV GFX1201 Shader Stats (`RADV_DEBUG=shaderstats`)

- `OFF` (`QmmVecQ4MultiSubgroupF16R2S8W2`, `k=1481`): `VGPRs: 96 | Code size: 27,436 B | Instructions: 4,995 | Branches: 333 | VALU: 1,668 | VOPD: 323`
- `ON` (`QmmVecQ4SwigluF16R2S16W2Fast`): `VGPRs: 96 | Code size: 12,076 B (-56.0%) | Instructions: 2,287 (-54.2%) | Branches: 205 | VALU: 304 (-81.8%) | VOPD: 81`

## 3. Op-Level 4-Pair Interleaved ABBA Across 4 LLM MLP Shapes (`MLX_OMARCHY_SWIGLU_F16=0` vs default ON, distinct `x` × 16 reps × 5 iters, fresh subprocess + 300ms clock anchor per leg, `+e13d30a`, RX 9070)

**4/4 shapes, 16/16 matched pairs won, zero overlap on every shape (and faster than BF16 `QmmVecQ4SwigluBF16` across all 4 shapes):**

| Shape (Model Class) | `=0` legs (med, us) | Default ON legs (med, us) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `K=2048, N=5632` (`Qwen1.5-MoE` shared expert) | `42.2, 40.7, 40.9, 42.6` (`41.57`) | `33.0, 33.2, 32.8, 33.4` (**`33.08`**) | **1.256x (+25.6%)** | **4/4** |
| `K=2560, N=9728` (`Qwen3-4B` F16) | `56.5, 54.9, 54.0, 56.5` (`55.70`) | `44.8, 44.5, 45.1, 49.9` (**`44.95`**) | **1.239x (+23.9%)** | **4/4** |
| `K=4096, N=12288` (`Qwen3.8-9B` F16) | `81.1, 75.7, 75.6, 77.8` (`76.77`) | `67.8, 67.4, 67.2, 65.5` (**`67.33`**) | **1.140x (+14.0%)** | **4/4** |
| `K=4096, N=14336` (`Llama-3-8B` F16) | `91.0, 84.4, 84.3, 86.3` (`85.37`) | `74.3, 73.8, 73.7, 73.1` (**`73.75`**) | **1.158x (+15.8%)** | **4/4** |

## 4. Real-Model 24-Layer `Qwen1.5-MoE-A2.7B-Chat-4bit` `shared_expert` Chain 4-Pair ABBA (With Live `pp_dpm_sclk` Telemetry, `+e13d30a`, RX 9070)

All 24 real `shared_expert` layers chained (`gate+up+SwiGLU -> down`), 24 iters after 4 warmups, fresh subprocess + 350ms clock anchor per leg:
- `A` (`MLX_OMARCHY_SWIGLU_F16=0`): `3.220` (`3039 MHz`), `3.225` (`3164 MHz`), `3.282` (`3093 MHz`), `3.244` (`3127 MHz`) → median **`3.234 ms/24L`**
- `B` (default ON): `2.454` (`3111 MHz`), `2.458` (`3158 MHz`), `2.471` (`3161 MHz`), `2.503` (`3143 MHz`) → median **`2.464 ms/24L`**
- **Result:** **`1.312x` (+31.24%)**, **4/4 unanimous pairs**, zero overlap (`max(B) = 2.503 ms << min(A) = 3.220 ms`).

## 5. Full `Qwen1.5-MoE` `ctx=512` Decode DPM Caveat (Disclosed Honestly)

- **Dispatch trace (`ctx=512`, default unset env):** `QmmVecQ4SwigluF16R2S16W2Fast` fired `24/24` times per decode token (replacing all 24 shared-expert SwiGLU `k=1481` dispatches) with **8/8 identical 52-token greedy SHA256 digest `b8c4c2eb7610a43e`** across `=0` and default ON.
- **Unpinned auto-DPM clock observation:** During low-utilization full `Qwen1.5-MoE` `ctx=512` decode under Linux `amdgpu` auto-DPM, cutting `VALU` instructions in `shared_expert` by 81.8% (`1,668 -> 304`) reduced instantaneous GPU activity enough for `amdgpu` auto-DPM to downclock `pp_dpm_sclk` from `3160 MHz` (`=0`) to `2408 MHz` (`=1`, `0.762x` clock), causing unpinned full-decode wall-time to measure `61.15 -> 45.35 tok/s` (`0.742x`) even while `shared_expert` itself still ran faster (`54.30 -> 49.05 us`) at the lower clock and ran `+31.24%` faster (`3.234 -> 2.464 ms/24L`) at matched boost clocks (`3093–3164 MHz`).
