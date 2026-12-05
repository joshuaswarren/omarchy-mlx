# Apple M4 Pro (G16S): Enable D=2560 QmmResNorm and HD=256 outgate SdpaOnlineRope<=768

## Summary

Completes two Apple M4 Pro (G16S, 20 GPU cores) decode default routes on top of PR #1746 (`2x8w2` decode geometry, `QMM_FAST_ONLY`, `ResNormVec`, and `D=2560 ResNormVec R2S10`):

1. **`qmm_residual_norm_enabled` (`overlay/mlx/backend/omarchy/fused_chain.cpp`)**:
   - Adds `G16S` to the `norm_cols == 2560` allowlist so the `D=2560 ResNormVec R2S10` default enabled in #1746 actually fires at plan time on `D=2560` models (`Qwen3.5-4B`, `Qwen3-4B`).
   - Leaves `MLX_OMARCHY_QMM_RESIDUAL_NORM=0/1` override unchanged.
2. **HD=256 fused outgate `SdpaOnlineRope` (`overlay/mlx/backend/omarchy/device.h`)**:
   - Adds `G16S` to `sdpa_online_rope_max_keys` with cap `768` strictly for `head_dim == 256 && has_outgate` (matching `sdpa_split_wide_min_keys("G16S") == 768` so `k_len <= 768` takes the single-dispatch fused Q/K RMSNorm + RoPE + KV-write + online-softmax + outgate kernel with `split=1`, while `k_len > 768` and all `HD=128` contexts stay on Split-K).
   - Adds `G16S` to `sdpa_g14c_hd256_fast_default_part` (`MLX_OMARCHY_SDPA_HD256_FAST=0/1`).

## Hardware & Environment

- Hardware: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64 (`7.3.0-1-41-ARCH`), Borealis/Honeykrisp Vulkan ICD (`MESA_SHADER_CACHE_DISABLE=true`)

## Single-Build 3-Pair Interleaved ABBA (`A B B A A B`, 64 generated tokens after 4-token warmup)

`A` = prior G16S defaults (`MLX_OMARCHY_QMM_RESIDUAL_NORM=0` on D=2560, `MLX_OMARCHY_SDPA_ONLINE_ROPE=0`, `MLX_OMARCHY_SDPA_HD256_FAST=0`); `B` = new G16S defaults (all env vars unset).

| Model | Context | Baseline (`A`) median [min..max] | New G16S Default (`B`) median [min..max] | Delta | Disjoint | Greedy Token SHA1 |
|---|---:|---:|---:|---:|:---:|:---:|
| `Qwen3.5-4B-MLX-4bit` | 512 | 84.30 [84.30..84.31] tok/s | **90.11** [90.02..90.13] tok/s | **+6.89%** | Yes | `65794eb6a1` (identical) |
| `Qwen3.5-4B-MLX-4bit` | 1024 | 87.43 [87.16..87.48] tok/s | **90.04** [89.58..90.10] tok/s | **+2.99%** | Yes | `65794eb6a1` (identical) |
| `Qwen3.5-4B-MLX-4bit` | 4096 | 84.03 [83.97..84.04] tok/s | **86.29** [86.28..86.35] tok/s | **+2.69%** | Yes | `65794eb6a1` (identical) |
| `Qwen3.6-35B-A3B-4bit` | 512 | 86.67 [86.58..86.77] tok/s | **90.80** [90.73..90.96] tok/s | **+4.77%** | Yes | `65794eb6a1` (identical) |

## Negative / Boundary Screens (Why Caps Stay Conservative)

- `HD=128` `SdpaOnlineRope` (`Qwen3-8B-4bit`): slower than Split-K on 20-core G16S (`56.49 -> 54.01 tok/s` at ctx 1024, `51.71 -> 43.22 tok/s` at ctx 4096), so `head_dim == 128` returns `0`.
- `HD=256` `SdpaOnlineRope` past `768` keys on `Qwen3.5-4B`: Split-K beats OnlineRope at ctx 1024 (`90.03` vs `88.97 tok/s`) and ctx 2048 (`88.61` vs `86.82 tok/s`), so the cap stays at `768`.
- `D=2560` wider ResNorm variants (`R2S20`, `R2S19`) on `Qwen3.5-4B`: slower than `R2S10` (`84.64` vs `89.93 tok/s`), so G16S keeps `R2S10`.
- `Gemma3-4B` (`D=2560`, post-norm architecture without residual-add->norm fold) and `Qwen3-8B` (`D=4096`, `HD=128`): neutral / untouched.

## Verification

- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: PASS
- `overlay/tests/omarchy/test_fused_chain.cpp` & `overlay/tests/omarchy/test_qmm_geometry.cpp`: updated with G16S assertions
- `PRIVACY_REPO="$PWD" python3 scripts/privacy_check.py origin/main..HEAD`: PASS
