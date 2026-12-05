# M4 Pro (G16S): 0-ULP Unit-Offset RMSNorm Weight Fusion (`rms_norm(x, 1.0 + w)`)

- **Date**: 2026-12-05
- **Hardware**: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory, Arch Linux ARM64, Honeykrisp Vulkan ICD)
- **Base commit**: `origin/main` (`cb7fe552`)
- **Env override**: `MLX_OMARCHY_RMSNORM_UNIT_WEIGHT=0|1` (default ON)

## Design Summary

- Gemma-2 / Gemma-3 `RMSNorm` layers call `mx.fast.rms_norm(x, 1.0 + self.weight, eps)`, emitting 205 private 1D bf16 `Add(w, 1.0)` dispatches per decode token on Gemma-3-4B (68× `AddNormPair`, 68× `q_norm`/`k_norm` `RopeNormFold`, 69× standalone `RMSNorm`).
- Adds `UnitWeightFold` in `EagerFusionScope` (`fused_chain.cpp`, template-cached in `FoldPlanTemplate` with `mix_env("MLX_OMARCHY_RMSNORM_UNIT_WEIGHT")`) to skip private 1D bf16 `Add(base_w, 1.0)` nodes feeding eligible bf16 `RMSNorm::eval_gpu`, `AddNormPair`, `RopeNormFold`, and `RopePair` consumers.
- Folds `bf16_round(w + 1.0)` directly into weight loads via `params.flags` bit 4 (`16u`; bit 5 `32u` for K-side of paired RoPE+RMSNorm) in `fast_norm_apple.comp`, `fast_add_norm_apple.comp`, `fast_norm.comp`, `fast_rope_norm.comp`, and `fast_rope_norm_pair.comp`.
- **Zero new compute kernels or enums**, **0-ULP bit-exact**, fail-closed `replay_unit_weight` if any consumer falls back.

## Measurements (Apple M4 Pro / G16S, single-build `=0` vs default)

- **Isolated 100× chained `mx.fast.rms_norm(x, 1.0 + w, 1e-6)` (`(1, 1, 2560)` bf16)**:
  - `RMSNORM_UNIT_WEIGHT=0`: `1.305 ms` (min `1.287 ms`)
  - `RMSNORM_UNIT_WEIGHT=1`: **`1.074 ms`** (min `1.051 ms`, **1.22x**)
- **End-to-End 3-Pair Interleaved ABBA (`gemma-3-4b-it-qat-4bit`, `A = RMSNORM_UNIT_WEIGHT=0`, `B = default`)**:

| Metric | `A` (`=0`) | `B` (default) | Median Delta | Range Disjoint | Peak VRAM | Exact SHA1 |
|---|---:|---:|---:|---|---:|---|
| `TG=128` (tok/s) | 73.35, 73.64, 73.47 (med **73.47**) | 73.96, 74.27, 74.03 (med **74.03**) | **+0.76%** (+0.56 tok/s) | **3/3 disjoint** | 3,138.1 -> 3,138.1 MB | `f78837684115` (128/128 identical) |
| `PP=1024` (tok/s) | 705.68, 704.53, 704.94 (med **704.94**) | 706.22, 704.75, 706.01 (med **706.01**) | **+0.15%** | neutral | 4,725.8 -> 4,725.8 MB | `ee4bcd42c204` (0-ULP identical) |

## Verification

- `tests/test_rmsnorm_unit_weight.py`: 4/4 pass on GPU (standalone `1+w` and `w+1`, `AddNormPair`, `RopeNorm` solo + pair, repeated decode template cache — all 0-ULP bit-identical). Skips cleanly without mlx.
- `scripts/check_compute_kernel_wiring.py`, `tests/test_g18g_fast_decode.py` (12/12), and `scripts/privacy_check.py origin/main..HEAD` all pass.
