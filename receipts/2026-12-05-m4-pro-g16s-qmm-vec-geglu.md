# M4 Pro (G16S): Paired QmmVec GeGLU Epilogue Fusion

## Hardware & Environment
- **Device**: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- **OS / Driver**: Arch Linux ARM64, Linux 7.3.0, Mesa Honeykrisp 26.3.0-devel
- **Base commit**: `cb7fe552` (`origin/main`)
- **Model**: `mlx-community/gemma-3-4b-it-qat-4bit` (`K=2560`, `N=10240`, 34 GeGLU layers, Q4 group-64 affine bf16)

## Change Summary
Extends the existing paired Q4/g64 bf16 decode GEMV SwiGLU store epilogue (`shaders/qmm_vec.comp`, `QMM_VEC_SWIGLU`, `QMM_VEC_MULTI`, and `QMM_VEC_TOKENS`) with an approximate GeGLU mode selected by `params.flags` bit 25 (`0x2000000u`), passing `c_cubic` in `params.alpha` and `c_sqrt2pi` in `params.beta`. No new shaders, `ComputeKernel` enum entries, or descriptor bindings are added.

In `fused_chain.cpp`, 2-member bf16 decode `GemvGroup`s (`gate_proj` + `up_proj`) feeding a private `mlx.nn.gelu_approx(gate) * up` chain are fused into a single paired GEMV dispatch (`QmmVecQ4SwigluBF16R1S4W2Fast` on G16S), eliminating the separate `gate`/`up` intermediate writes and all 9 serial GeGLU dispatches per layer. `MLX_OMARCHY_QMM_GEGLU_FUSION=0` disables the fold cleanly; `compute_fold_plan_key_impl` mixes 1-element `bfloat16`/`float32` scalar leaf bits for fold-plan cache soundness.

## Isolated Microbenchmark
10 distinct-input `(1, 1, 2560) -> 10240` Q4/g64 bf16 `nn.gelu_approx(gate_proj(x)) * up_proj(x)` chains in one eval (median of 15 runs, idle GPU):
- `A` (`MLX_OMARCHY_QMM_GEGLU_FUSION=0`): `1.560 ms`
- `B` (`MLX_OMARCHY_QMM_GEGLU_FUSION=1`): `1.426 ms` (**1.094x**, `-0.134 ms`)

## End-to-End Interleaved 3-Pair ABBA (`gemma-3-4b-it-qat-4bit`, `TG=128`, greedy `stream_generate`)
Single binary, interleaved `A B B A A B` order, `A = MLX_OMARCHY_QMM_GEGLU_FUSION=0` vs `B = default`:

| Run | Mode | TG128 (tok/s) | Peak VRAM (MB) | 128-token SHA-256 |
|---|---|---:|---:|---|
| 1 | A (off) | 79.09 | 2675.6 | `393ee6c29002` |
| 2 | B (on) | 88.02 | 2676.1 | `393ee6c29002` |
| 3 | B (on) | 87.97 | 2676.1 | `393ee6c29002` |
| 4 | A (off) | 79.01 | 2676.1 | `393ee6c29002` |
| 5 | A (off) | 79.04 | 2676.1 | `393ee6c29002` |
| 6 | B (on) | 87.96 | 2676.1 | `393ee6c29002` |

- **Median**: `79.04 -> 87.97 tok/s` (**+11.29%**, `+8.93 tok/s`)
- **Separation**: 3/3 strictly disjoint (`A max = 79.09 < B min = 87.96`)
- **Parity**: **0-ULP bit-identical** across all 128 generated tokens (`393ee6c29002`) and all unit test cases (`tests/test_qmm_vec_geglu.py`).
