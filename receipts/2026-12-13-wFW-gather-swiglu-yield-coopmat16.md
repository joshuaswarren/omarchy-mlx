# Yield `GatherQmmSwigluFold` to Tiled Cooperative-Matrix Prefill on Sorted-Expert Prefill — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612132313+0775e80` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:4680ed92d52a8286`; final commit only refines `tests/test_gather_qmm_swiglu.py` and adds this receipt — C++ backend byte-identical to `0775e80`).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Root Cause & Fix:** `GatherQmmWsumFold` and `GatherFpSwigluFold` already skipped `right_sorted == true` prefill, whereas `GatherQmmSwigluFold` in `overlay/mlx/backend/omarchy/fused_chain.cpp` ignored `g_rs`/`u_rs` (`right_sorted`). On float16 `SwitchGLU` prefill (where `lhs_same` matched two `Arange` leaves), `GatherQmmSwigluFold` stole `gate_proj + up_proj` away from `GatherQmmTileAffineCoopmat16F16` (`16x16x16` WMMA) and ran the 1-row decode GEMV `GatherQmmQ4W2R2S8SwigluF16` across all sorted prefill rows (leaving only `down_proj` on coopmat16). `GatherQmmSwigluFold` now mirrors `primitives.cpp`'s `GatherQmmTileAffineCoopmat16{F16,BF16}` / `Coopmat8BF16` admission predicates and yields when `g_rs && u_rs` and tiled coopmat prefill will run (preserving decode `M=1`, unsorted calls, and non-coopmat GPUs untouched; `MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL=1` forces the old fold for A/B bisection). Zero new shaders; zero `compute.h` / `device.h` edits.

## 1. Live Unit Verification & Dispatch Traces (RX 9070, `+0775e80`)

- **`python -m unittest -v tests/test_gather_qmm_swiglu.py`:** **3/3 PASS** (`test_bit_exact_decode_and_explicit_lhs`, `test_plan_cache_arange_distinct_0ulp`, and `test_sorted_prefill_yields_to_coopmat_while_decode_keeps_swiglu_fold` verifying decode keeps `GatherQmmQ4W2R2S8SwigluF16`, sorted prefill yields to `GatherQmmTileAffineCoopmat16F16 x2`, `SWIGLU_PREFILL=1` restores `SwigluF16`, and mean parity `< 1e-3`).
- **Full `Qwen1.5-MoE-A2.7B-Chat-4bit` trace (`pf512` + 1 decode step, unset default):**
  - `GatherQmmTileAffineCoopmat16F16` (`k=987`): **72/72** (all `24 × 3` prefill `gate/up/down` GatherQMMs; up from 24 before)
  - `GatherQmmQ4W2R2S8SwigluF16` (`k=1480`): **24/24** (all `24 × 1` decode SwiGLU folds preserved untouched)

## 2. Op-Level `SwitchGLU` F16 4-Pair Interleaved ABBA (`MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL=1` vs Unset Default, `E=60, tk=4, K=2048, N=1408`, RX 9070, `+0775e80`)

Fresh subprocess + 300ms BF16 GEMM clock anchor per leg:

| Shape (`SwitchGLU` F16 Q4 g64) | Old (`=1`) legs (med, ms) | Unset Default legs (med, ms) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `M=128` (`512` rows, `8.5` r/e) | `3.41, 4.04, 4.28, 4.76` (`4.16`) | `3.71, 3.00, 4.17, 3.66` (**`3.69`**) | **1.128x (+12.8%)** | **3/4** |
| `M=512` (`2048` rows, `34.1` r/e) | `9.36, 10.93, 11.22, 12.62` (`11.08`) | `5.83, 4.76, 6.47, 5.71` (**`5.77`**) | **1.921x (+92.1%)** | **4/4** |
| `M=2048` (`8192` rows, `136.5` r/e) | `30.79, 35.09, 35.89, 39.14` (`35.49`) | `16.18, 13.62, 17.90, 15.95` (**`16.06`**) | **2.209x (+120.9%)** | **4/4** |

## 3. Real End-to-End `Qwen1.5-MoE-A2.7B-Chat-4bit` Prefill 4-Pair ABBA (`MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL=1` vs Unset Default, RX 9070, `+0775e80`)

- **`pf512`:**
  - Old (`=1`) legs: `416.2, 341.8, 339.9, 344.6 ms` → median **`343.2 ms` (`1,491.9 tok/s`)**, next token `10010` (4/4)
  - Unset default legs: `248.1, 242.7, 243.2, 242.3 ms` → median **`242.9 ms` (`2,107.5 tok/s`)**, next token `10010` (4/4)
  - **Result:** **`1.413x` (+41.26% end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `10010`.
- **`pf2048`:**
  - Old (`=1`) legs: `1204.1, 1202.4, 1204.3, 1207.9 ms` → median **`1,204.2 ms` (`1,700.7 tok/s`)**, next token `13617` (4/4)
  - Unset default legs: `720.9, 713.6, 720.5, 706.8 ms` → median **`717.1 ms` (`2,856.1 tok/s`)**, next token `13617` (4/4)
  - **Result:** **`1.679x` (+67.94% end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `13617`.
