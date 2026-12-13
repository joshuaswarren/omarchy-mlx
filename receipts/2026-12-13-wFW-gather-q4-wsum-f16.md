# Dedicated Low-VGPR `GatherQmmQ4W2R2S8Wsum{BF16,F16}` & Float16 `GatherQmmWsumFold` — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel (pre-rebase):** `mlx-omarchy 0.32.4.dev202612132048+1e46625` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:e9638e05973bd0c5`). Rebased cleanly onto `fa7e064f125` (post-`#2335` `main`) with purely additive 2-line enum tail context (`gather_qmm_q4_w2.comp`, `fused_chain.cpp`, and `tests/test_gather_q4_wsum.py` byte-identical to `1e46625`).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Added `-DGATHER_Q4_WSUM_ONLY=1` to `shaders/gather_qmm_q4_w2.comp` to emit two dedicated low-VGPR weighted-expert-reduction SPIR-V targets (`GatherQmmQ4W2R2S8WsumBF16` and `GatherQmmQ4W2R2S8WsumF16`, `ROWS_PER_SG=2`, `SUBGROUPS=8`, pinned 256u; plain `GatherQmmQ4W2R4S8{BF16,F16}` byte-identical), using IEEE-754 RNE `omarchy_round_f16` from `shaders/omarchy_half.h` and `precise` product for 0-ULP FP16 parity, and extended `GatherQmmWsumFold` (planner, `GatherQmmWsumTmpl` cache template, and dispatch, gated on `caps.shader_float16` for FP16) to `float16` Form A and Form B (`MLX_OMARCHY_GATHER_Q4_WSUM=0` kill switch). Zero `device.h` edits.

## 1. Live 0-ULP Bit-Exact Unit Verification (`tests/test_gather_q4_wsum.py`, RX 9070, `+1e46625`)

- **10/10 tests PASS (0 failed):** raw `uint16` 0-ULP bit-exact match + strictly fewer dispatches across BF16 Form A/B, F16 Form A (`f32 -> f16`), F16 Form B (`Qwen1.5-MoE` `top_k=4, K=1408, N=2048`), F16 odd `top_k`/`keepdims`, `lhs` zero/perm/noncontig, multi-consumer guard, FoldPlanCache repeat eval, and dual-compiler (`glslc` + `glslangValidator`) shader build.

## 2. RADV GFX1201 Shader Stats (`RADV_DEBUG=shaderstats`)

- Previous shared `GatherQmmQ4W2R4S8BF16` (`k=991`, carrying both `R4` and `flags & 1u` paths): `VGPRs: 96 | VALU: 505`
- New dedicated `GatherQmmQ4W2R2S8WsumBF16`: **`VGPRs: 33 (-65.6%) | VALU: 194 (-61.6%)`**
- New dedicated `GatherQmmQ4W2R2S8WsumF16`: **`VGPRs: 32 (-66.7%) | VALU: 191 (-62.2%)`**

## 3. Op-Level 4-Pair Interleaved ABBA (`MLX_OMARCHY_GATHER_Q4_WSUM=0` vs Unset Default, RX 9070, `+1e46625`)

Fresh subprocess + 300ms BF16 GEMM clock anchor per leg, 16x batched × 5 iters after 3 warmups. **4/4 shapes, 16/16 matched pairs won, zero overlap on every shape:**

| Shape (Model Class) | `=0` legs (med, us) | Unset Default legs (med, us) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `F16 Form B (4x2048x1408, Qwen1.5-MoE)` | `41.6, 35.9, 36.8, 36.9` (`36.9`) | `32.6, 30.4, 32.4, 30.6` (**`31.5`**) | **1.170x (+17.04%)** | **4/4** |
| `F16 Form B (8x2048x512, 8-expert MoE)` | `42.8, 38.0, 37.4, 37.3` (`37.7`) | `28.8, 28.1, 29.3, 27.8` (**`28.5`**) | **1.326x (+32.60%)** | **4/4** |
| `BF16 Form A (8x2048x512, Qwen4-35B-A3B)` | `39.6, 34.4, 37.0, 35.2` (`36.1`) | `29.5, 29.4, 31.0, 29.6` (**`29.5`**) | **1.224x (+22.36%)** | **4/4** |
| `BF16 Form A (8x2048x768, Qwen3-30B-A3B)` | `44.8, 39.2, 39.6, 37.2` (`39.4`) | `34.1, 34.2, 34.8, 34.0` (**`34.2`**) | **1.154x (+15.39%)** | **4/4** |

## 4. Real-Model 24-Layer `Qwen1.5-MoE-A2.7B-Chat-4bit` Routed Experts (`switch_mlp + weighted_sum`) 4-Pair ABBA & Full Decode Dispatch Trace (RX 9070, `+1e46625`)

All 24 real routed `switch_mlp + weighted_sum` layers chained, 24 iters after 4 warmups, fresh subprocess + 350ms clock anchor per leg, with live `pp_dpm_sclk` and 16-token full-model greedy SHA256 digest:
- `A` (`MLX_OMARCHY_GATHER_Q4_WSUM=0`): `4.112` (`3174 MHz`), `3.732` (`2976 MHz`), `3.777` (`3149 MHz`), `3.944` (`3097 MHz`) → median **`3.861 ms/24L`**
- `B` (unset default): `3.007` (`3152 MHz`), `2.929` (`3174 MHz`), `2.893` (`3125 MHz`), `3.162` (`2836 MHz`) → median **`2.968 ms/24L`**
- **Result:** **`1.301x` (+30.07%)**, **4/4 unanimous pairs**, zero overlap (`max(B) = 3.162 ms < min(A) = 3.732 ms`), **8/8 identical greedy SHA256 digest `846a4ce18bfb62d0`**.
- **Full 1-token `Qwen1.5-MoE` decode dispatch count (`=0` vs unset default):** **`436 -> 387` dispatches/token** (**`-49` dispatches & `-49` barriers per token, `-11.2%`**).
