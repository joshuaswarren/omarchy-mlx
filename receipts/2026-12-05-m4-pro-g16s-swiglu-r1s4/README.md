# M4 Pro (G16S): enable QmmVecQ4SwigluBF16R1S4W2Fast (SwiGLU R1S4) decode default

## Summary

Adds `G16S` (Apple M4 Pro, 20 GPU cores) to `qmm_swiglu_r1_default()` and `qmm_swiglu_r1s4_default()` in `overlay/mlx/backend/omarchy/device.h`, routing bf16 4-bit/group-64 dedicated SwiGLU decode dispatches from 256-thread `QmmVecQ4SwigluBF16R2S8W2Fast` (16 cols/WG, 4 live rows/SG across gate+up) to 128-thread `QmmVecQ4SwigluBF16R1S4W2Fast` (4 cols/WG, 2 live rows/SG across gate+up).

The reduction in live per-subgroup row state cuts register pressure in half and gives higher warp-scheduling headroom on G16S while keeping the exact per-lane strided accumulation chain (0-ULP bit-identical). Controllable via `MLX_OMARCHY_SWIGLU_R1=0|1` and `MLX_OMARCHY_SWIGLU_R1S4=0|1`.

## Hardware & Environment

- Device: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64, Honeykrisp Vulkan ICD
- Base commit: `5051e158`

## End-to-End 3-Pair Interleaved ABBA (single build, `A B B A A B`, 64 timed tokens after 4 warmup)

| Model | Context | Baseline (`R1=0, R1S4=0`) median `[min..max]` | Enabled (`R1=1, R1S4=1`) median `[min..max]` | Delta | Disjoint | Greedy SHA1 (64 tok) |
|---|---|---:|---:|---:|:---:|:---:|
| `Qwen3-8B-4bit` | `tg1024` | `56.63 [56.60..56.64]` | `57.18 [57.12..57.21]` | **+0.97%** | Yes | `65794eb6a1` (identical) |
| `Qwen3-8B-4bit` | `tg4096` | `51.75 [51.67..51.76]` | `52.09 [52.04..52.13]` | **+0.66%** | Yes | `65794eb6a1` (identical) |
| `Qwen3.5-4B-MLX-4bit` | `tg512` | `90.21 [90.17..90.31]` | `91.39 [91.32..91.39]` | **+1.31%** | Yes | `65794eb6a1` (identical) |
| `Qwen3.5-4B-MLX-4bit` | `tg1024` | `90.10 [90.07..90.18]` | `91.39 [91.37..91.46]` | **+1.43%** | Yes | `65794eb6a1` (identical) |
| `Qwen3.5-4B-MLX-4bit` | `tg4096` | `86.25 [86.19..86.37]` | `87.50 [87.48..87.53]` | **+1.45%** | Yes | `65794eb6a1` (identical) |
| `gemma-3-4b-it-qat-4bit` (GeGLU control) | `tg1024` | `80.15 [80.06..80.18]` | `80.18 [80.14..80.43]` | `+0.04%` | No (neutral) | `a1751c918b` (identical) |

## Verification

- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: 12/12 PASS
- Updated `overlay/tests/omarchy/test_qmm_geometry.cpp` to pin `qmm_swiglu_r1_default("Apple M4 Pro (G16S B0)")` and `qmm_swiglu_r1s4_default("Apple M4 Pro (G16S B0)")`.
