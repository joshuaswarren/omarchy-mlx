# Apple M4 Pro (G16S) zero-barrier width-128 RMSNormGated / RMSNormScaled (`FastNormGated(Only)Sg128BF16`)

Date: 2026-12-05. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S)`, 20 GPU cores, 48 GB unified memory), Linux `7.3.0-1-41-ARCH`, Mesa `26.3.0-devel (git-c3fd4e7df6)` (Honeykrisp Vulkan ICD). All benchmarks executed exclusively one-at-a-time under an exclusive GPU lock on an idle host with `MLX_DISABLE_COMPILE=1`.

## Summary

`RMSNormGated` and `RMSNormScaled` at `row_length == 128` (GDN prefill Q/K scaled RMSNorm and gated output norm in `Qwen3.5` and `Qwen3.6` models, up to `131,072` rows per call at `PP=4096`) previously ran `FastNormGatedOnlyBF16` and `FastNormGatedBF16` (`256` threads/row = 50% idle lanes at width 128, `10` workgroup barriers per row, and double input reads).

`FastNormGatedSg128BF16` and `FastNormGatedOnlySg128BF16` (`shaders/fast_norm_gated_sg128.comp`) assign one 32-lane subgroup per 128-element row (`128` threads = `4` rows/WG), cache all 4 coalesced inputs (`lane + {0, 32, 64, 96}`) in registers, and perform the exact 128-element binary reduction tree (`((x[i]^2 + x[i+64]^2) + (x[i+32]^2 + x[i+96]^2))` followed by `subgroupShuffleXor(16, 8, 4, 2, 1)` and `subgroupBroadcast(0)`) with **zero barriers and zero shared memory**.

- **0-ULP bit-identical** to `FastNormGatedBF16` and `FastNormGatedOnlyBF16` across every tested shape and full-model final-token logits.
- **5.40x faster** on `rms_norm_gated` (`131072x128`: `3.432 -> 0.635 ms`) and **7.04x faster** on `rms_norm_scaled` (`131072x128`: `2.946 -> 0.419 ms`).
- Enabled by default on `G16S` when `!apple_norm && row_length == 128`; `MLX_OMARCHY_NORM_GATED_SG128=0/1` overrides anywhere.

## 1. Isolated Microbenchmark (`(1, 4096, 32, 128)`, bf16)

| Op | `SG128=0` | `SG128=1` | Speedup | 0-ULP bit-exact |
|---|---:|---:|---:|---|
| `mx.fast.rms_norm_gated` (`131072x128`) | `3.432 ms` | `0.635 ms` | **`5.40x`** | Yes (`True`) |
| `mx.fast.rms_norm_scaled` (`131072x128`) | `2.946 ms` | `0.419 ms` | **`7.04x`** | Yes (`True`) |

## 2. End-to-End Single-Build 3-Pair Interleaved ABBA (`A = SG128=0`, `B = default`)

Base commit: `origin/main` `96d93ee6`. Models: `mlx-community/Qwen3.5-4B-MLX-4bit` (`32f3e8ecf65426fc3306969496342d504bfa13f3`), `mlx-community/Qwen3.6-35B-A3B-4bit` (`38740b847e4cb78f352aba30aa41c76e08e6eb46`).

| Model / Prompt | A (`SG128=0`) median [runs] | B (default `Sg128`) median [runs] | Delta | Peak VRAM | Final-logit SHA1 |
|---|---:|---:|---:|---:|---|
| `Qwen3.5-4B` `PP=1024` | `732.88` `[732.88, 733.49, 732.85]` tok/s | `756.93` `[757.05, 756.93, 756.17]` tok/s | **`+3.28%`** (`3/3` disjoint) | `3758.1 -> 3758.1 MB` | `0bd6658922` (0-ULP exact) |
| `Qwen3.5-4B` `PP=4096` | `713.31` `[713.43, 713.00, 713.31]` tok/s | `729.57` `[729.73, 729.57, 729.38]` tok/s | **`+2.28%`** (`3/3` disjoint) | `9377.1 -> 9377.1 MB` | `e8f4bf398d` (0-ULP exact) |
| `Qwen3.6-35B` `PP=1024` | `411.74` `[411.59, 412.18, 411.74]` tok/s | `420.81` `[421.13, 420.77, 420.81]` tok/s | **`+2.20%`** (`3/3` disjoint) | `20188.9 -> 20188.9 MB` | `315e41dbe0` (0-ULP exact) |

## 3. Tests

- `tests/test_norm_gated_sg128.py`: pass (0-ULP raw `uint16` equality for both `rms_norm_gated` and `rms_norm_scaled`, vector and scalar/None weights, across `rows in (1, 3, 4, 17, 256, 4096)`; skips cleanly on mlx-less runners).
- `python3 scripts/check_compute_kernel_wiring.py` and `python3 -m unittest tests/test_g18g_fast_decode.py` (12/12): pass.
