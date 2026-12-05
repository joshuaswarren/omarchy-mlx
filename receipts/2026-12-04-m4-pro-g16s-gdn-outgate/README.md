# Apple M4 Pro (G16S): SDPA output-gate and coalesced GDN decode defaults

## Summary

Enables four existing GDN and gated-attention decode defaults on Apple M4 Pro (G16S, 20 GPU cores) in `overlay/mlx/backend/omarchy/device.h`, matching the defaults already enabled on G13C, G14C, and G16G:

- `sdpa_outgate_default`: fuses `Reshape(Transpose(SDPA)) * Sigmoid(gate)` into the attention epilogue, deleting `CopyGeneral + Sigmoid + Multiply` and two CDM barriers per gated full-attention layer (`MLX_OMARCHY_SDPA_OUTGATE=0/1` overrides).
- `gdn_conv_coalesced_f32a_default`: coalesced-state fused GDN conv + delta + gated-RMSNorm (`GatedDeltaDecodeConvNormBF16Sg32`) for `f32 A_log` models (`MLX_OMARCHY_GDN_COALESCED=0/1` overrides).
- `gdn_conv_sg32_fast_default`: `GatedDeltaDecodeConvNormBF16Sg32Fast` with hardware `subgroupAdd` and hoisted `vec4` state bursts (`MLX_OMARCHY_GDN_SG32_FAST=0/1` overrides).
- `gdn_decode_coalesced_default`: coalesced-state standalone GDN decode (`GatedDeltaDecodeBF16Sg32`) for native GQA (`hk != hv`, `MLX_OMARCHY_GDN_DECODE_COALESCED=0/1` overrides).

Zero new shaders and zero `ComputeKernel` enum changes.

## Hardware & Environment

- Hardware: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64 (`7.3.0-1-41-ARCH`), Honeykrisp Vulkan ICD (`MESA_SHADER_CACHE_DISABLE=true`)
- Runtime: `mlx-lm 0.31.3` with `scripts/apply-mlx-lm-patches.sh`, G16S calibrated `MLX_OMARCHY_BATCH_WORK` default (`15000`), `MLX_OMARCHY_WAVE_SCHED=1`, `MLX_OMARCHY_CPU_UCLAMP=0`, `MLX_OMARCHY_NORM_APPLE_4096=1`
- Measurement method: single-build 3-pair interleaved ABBA (`A B B A A B`, 128 greedy generated tokens per cell, idle CPU & exclusive GPU lock), toggling only the four flags (`=0` vs `=1`).

## Single-Build ABBA Results (`data/decode-abba.txt`)

| Model | Context | Baseline (`=0`) median [min..max] | Enabled (`=1`) median [min..max] | Delta | Disjoint | Greedy Token SHA1 |
|---|---:|---:|---:|---:|:---:|---|
| `Qwen3.5-4B-MLX-4bit` | 1024 | 80.49 [80.43..80.54] tok/s | **83.34** [83.29..83.43] tok/s | **+3.54%** | Yes | `ecb23fb0af92` -> `42c79c18f521` (see parity below) |
| `Qwen3.5-4B-MLX-4bit` | 4096 | 77.38 [77.36..77.40] tok/s | **79.99** [79.98..80.06] tok/s | **+3.37%** | Yes | `ecb23fb0af92` -> `42c79c18f521` (see parity below) |
| `Qwen3.6-35B-A3B-4bit` | 512 | 79.26 [79.19..79.29] tok/s | **80.41** [80.40..80.50] tok/s | **+1.45%** | Yes | `b96df8d3f899` (0-ULP identical) |

## Accuracy & CPU Reference Parity (`data/nll-parity.txt`)

Because `Qwen3.5-4B-MLX-4bit` flips a greedy tie under coalesced GDN decode (`ecb23fb0af92` -> `42c79c18f521`), teacher-forced token-by-token decode NLL and top-1 agreement were measured against the CPU reference and the unfused GPU baseline:

1. **64-token decode after 128-token prompt vs CPU reference**:
   - `CPU_REF`: NLL `2.675070` (`ppl 14.5134`)
   - `GPU_BASE` (`=0`): NLL `2.676086` (`ppl 14.5281`), top-1 agreement vs CPU `61/64` (`95.31%`)
   - `GPU_OUTGATE` (`SDPA_OUTGATE=1` alone): NLL `2.676086` (`ppl 14.5281`, `0.000000` delta vs `GPU_BASE`), top-1 agreement vs CPU `61/64` (`95.31%`)
   - `GPU_GDN_COAL` (all 4 flags `=1`): NLL `2.678220` (`ppl 14.5592`), top-1 agreement vs CPU **`63/64` (`98.44%`)**
2. **128-token decode after 512-token prompt**:
   - `BASE`: NLL `2.129481` (`ppl 8.4105`)
   - `OUTGATE` alone: NLL `2.129481` (`ppl 8.4105`), `128/128` (`100.0%`) top-1 agreement vs `BASE`
   - `GDN_DEC_COAL` / `BOTH`: NLL `2.127661` (`ppl 8.3952`), `127/128` (`99.22%`) top-1 agreement vs `BASE`

## Verification

- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: PASS
- `PRIVACY_REPO="$PWD" python3 scripts/privacy_check.py origin/main..HEAD`: PASS
