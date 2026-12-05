# Apple M4 Pro (G16S): 2x8w2 decode geometry + QMM_FAST_ONLY + D=2560 ResNormVec R2S10

## Summary

Admits Apple M4 Pro (G16S, 20 GPU cores) to the `2x8w2` Q4 decode geometry and its 0-ULP bit-identical fast-only / vectorized `D=2560` ResNorm routes, replacing the legacy `2x16` fallback (`QmmVecQ4MultiSubgroupBF16R2S16` without hoisted `uvec2` weight loads or dedicated SwiGLU):

- `device_local_activations.h`: add `G16S` to `select_qmm_apple_2x8w2` (and exclude from `select_qmm_wide_2x16`), matching G13G, G13C, G14C, G17C, and G18G.
- `device.h`:
  - `qmm_fast_only_default_part`: enable fast-tile-only `R2S8W2` Q4 decode variants on G16S (`MLX_OMARCHY_QMM_FAST_ONLY=0/1` overrides).
  - `resnorm_vec_default_part` + `qmm_resnorm_d2560_r2s10_default_part`: enable coalesced `uvec4` `R2S10W2VecFast` ResNorm for `D=2560` models (`Qwen3.5-4B`, `gemma-3-4b`, `MLX_OMARCHY_RESNORM_VEC=0/1` and `MLX_OMARCHY_RESNORM_D2560_R2S10=0/1` override).
- `overlay/tests/omarchy/test_vram_activations.cpp`: pin `"Apple G16S"` -> `"2x8w2"` in the default QMM geometry table.

Zero new shaders, zero `ComputeKernel` enum changes, and 0-ULP bit-identical greedy outputs across all four tested model families.

## Hardware & Environment

- Hardware: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64 (`7.3.0-1-41-ARCH`), Honeykrisp Vulkan ICD (`MESA_SHADER_CACHE_DISABLE=true`)
- Runtime: `mlx-lm 0.31.3` with `scripts/apply-mlx-lm-patches.sh`, G16S calibrated `MLX_OMARCHY_BATCH_WORK` default (`15000`), `MLX_OMARCHY_WAVE_SCHED=1`, `MLX_OMARCHY_CPU_UCLAMP=0`, `MLX_OMARCHY_NORM_APPLE_4096=1`
- Measurement method: single-build 3-pair interleaved ABBA (`A B B A A B`, 128 greedy generated tokens per cell, idle CPU & exclusive GPU lock), comparing `MLX_OMARCHY_QMM_GEOM=2x16` + `FAST_ONLY=0` + `RESNORM_VEC=0` + `R2S10=0` against `2x8w2` + `=1`.

## Single-Build 4-Model ABBA Results (`data/decode-abba.txt`)

| Model | Context | Baseline (`2x16`) median [min..max] | Enabled (`2x8w2 + FastOnly + R2S10`) median [min..max] | Delta | Disjoint | Greedy Token SHA1 |
|---|---:|---:|---:|---:|:---:|---|
| `Qwen3-8B-4bit` (`D=4096`) | 1024 | 53.19 [53.19..53.22] tok/s | **54.67** [54.67..54.71] tok/s | **+2.78%** | Yes | `534cd1309bf5` (0-ULP identical) |
| `Qwen3-8B-4bit` (`D=4096`) | 4096 | 48.56 [48.56..48.63] tok/s | **49.76** [49.74..49.80] tok/s | **+2.47%** | Yes | `fffd60f18187` (0-ULP identical) |
| `Qwen3.5-4B-MLX-4bit` (`D=2560`) | 1024 | 83.36 [83.34..83.39] tok/s | **85.33** [85.31..85.34] tok/s | **+2.36%** | Yes | `42c79c18f521` (0-ULP identical) |
| `gemma-3-4b-it-qat-4bit` (`D=2560`) | 1024 | 74.92 [74.85..74.97] tok/s | **76.83** [76.79..76.89] tok/s | **+2.55%** | Yes | `baa1bd0b2d3c` (0-ULP identical) |
| `Qwen3.6-35B-A3B-4bit` (MoE) | 512 | 80.41 [80.34..80.44] tok/s | **82.71** [82.66..82.78] tok/s | **+2.86%** | Yes | `b96df8d3f899` (0-ULP identical) |

## Negative Screens (Kept Off on G16S)

- `MLX_OMARCHY_COMPUTE_BARRIER=1`: `-2.4%` (`53.14 -> 51.85` / `48.56 -> 47.41` on Qwen3-8B).
- `MLX_OMARCHY_SWIGLU_R1S4=1`: `-9.8%` (`54.58 -> 49.24` on Qwen3-8B, `84.66 -> 79.51` on Qwen3.5-4B).
- `MLX_OMARCHY_Q4_UPFRONT=1`: `-0.7%` (`54.58 -> 54.18` / `49.74 -> 49.25`).
- `MLX_OMARCHY_SWIGLU_R2S16=1`, `MLX_OMARCHY_MULTI_R2S16=1`: `-0.4%` to `-1.1%`.

## Verification

- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: PASS
- `PRIVACY_REPO="$PWD" python3 scripts/privacy_check.py origin/main..HEAD`: PASS
