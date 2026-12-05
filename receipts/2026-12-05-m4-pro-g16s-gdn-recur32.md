# Apple M4 Pro (G16S) GDN prefill recurrence default (`gdn_recur32_default_mode = 2`)

Date: 2026-12-05. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S)`, 20 GPU cores, 48 GB unified memory), Linux `7.3.0-1-41-ARCH`, Mesa `26.3.0-devel (git-c3fd4e7df6)` (Honeykrisp Vulkan ICD). All benchmarks executed exclusively one-at-a-time under an exclusive GPU lock on an idle host with `MLX_DISABLE_COMPILE=1`.

## Summary

`gdn_recur32_default_mode()` previously returned `1` (`T >= 64` maskless) on `G14C` (M2 Max) and `2` (masked) on `G13`, leaving `G16S` (Apple M4 Pro) at `0` (chunked coopmat hoist `GatedDeltaPrefillCoopmatHoistBF16` for maskless `T >= 64` and two-pass snapshot scan for short/masked prefills).

On G16S, the single-pass per-token subgroup recurrence route (`GatedDeltaPrefillRecur32BF16` for maskless `2 <= T < 128`, `GatedDeltaPrefillRecur8BF16` for maskless `T >= 128`, and `GatedDeltaPrefillRecur32MaskedBF16` for masked `T >= 2`; mode `2`) beats the prior G16S defaults at every measured length (`T = 4..4096` maskless and masked):
- **1.40x-2.80x faster** at short prompts (`T = 4..32`), **3.05x-3.26x faster** at long prompts (`T = 512..4096`, `29.474 -> 9.661 ms` at `T = 4096`), and **5.47x faster** on masked `T = 512` (`13.059 -> 2.387 ms`).
- **2.14x lower terminal-state max abs error** vs fp64 per-token reference (`hf_max_abs 1.287e-8 -> 6.017e-9`, `y_max_abs = 2.395e-4`).
- `MLX_OMARCHY_GDN_RECUR32=0` and `MLX_OMARCHY_NO_COOPMAT_GDN=1` continue to override back to mode `0`.

## 1. Isolated `mx.fast.gated_delta_update` (`Hv=32, Dk=128, Dv=128`, bf16)

| Shape / Mode | Prior G16S default (`RECUR32=0`) | `RECUR32=2` (G16S default) | Speedup |
|---|---:|---:|---:|
| Maskless `T=4` | `234.7 us` | `167.2 us` | `1.40x` |
| Maskless `T=8` | `298.2 us` | `182.5 us` | `1.63x` |
| Maskless `T=16` | `428.1 us` | `194.5 us` | `2.20x` |
| Maskless `T=32` | `692.6 us` | `247.7 us` | `2.80x` |
| Maskless `T=64` | `663.8 us` | `364.6 us` | `1.82x` |
| Maskless `T=128` | `1165.5 us` | `407.0 us` | `2.86x` |
| Maskless `T=512` | `3.702 ms` | `1.204 ms` | `3.07x` |
| Maskless `T=1024` | `7.354 ms` | `2.331 ms` | `3.15x` |
| Maskless `T=2048` | `14.665 ms` | `4.502 ms` | `3.26x` |
| Maskless `T=4096` | `29.474 ms` | `9.661 ms` | `3.05x` |
| Masked `T=512` | `13.059 ms` | `2.387 ms` | **`5.47x`** |

## 2. End-to-End Single-Build 3-Pair Interleaved ABBA (`A = RECUR32=0`, `B = default`)

Base commit: `origin/main` `96d93ee6`. Models: `mlx-community/Qwen3.5-4B-MLX-4bit` (`32f3e8ecf65426fc3306969496342d504bfa13f3`), `mlx-community/Qwen3.6-35B-A3B-4bit` (`38740b847e4cb78f352aba30aa41c76e08e6eb46`). Each run verifies 16 greedy decode tokens immediately after prefill.

| Model / Prompt | A (`RECUR32=0`) median [runs] | B (default `mode=2`) median [runs] | Delta | Peak VRAM (`A -> B`) | Greedy16 SHA1 |
|---|---:|---:|---:|---:|---|
| `Qwen3.5-4B` `PP=32` | `413.14` `[413.14, 413.55, 412.96]` tok/s | `481.48` `[481.23, 481.48, 481.51]` tok/s | **`+16.54%`** (`3/3` disjoint) | `2448.3 -> 2445.7 MB` (`-2.6 MB`) | `e517d79a4f` (exact) |
| `Qwen3.5-4B` `PP=512` | `719.16` `[719.23, 718.16, 719.16]` tok/s | `798.43` `[798.33, 799.22, 798.43]` tok/s | **`+11.02%`** (`3/3` disjoint) | `3055.6 -> 3055.6 MB` (`0.0 MB`) | `7588954c9e` (exact) |
| `Qwen3.5-4B` `PP=1024` | `735.32` `[735.26, 735.32, 735.35]` tok/s | `812.80` `[812.37, 812.83, 812.80]` tok/s | **`+10.54%`** (`3/3` disjoint) | `3758.1 -> 3758.1 MB` (`0.0 MB`) | `7ca0819d37` (exact) |
| `Qwen3.5-4B` `PP=4096` | `712.96` `[712.96, 712.96, 712.56]` tok/s | `781.30` `[781.13, 781.43, 781.30]` tok/s | **`+9.59%`** (`3/3` disjoint) | `9377.1 -> 9377.1 MB` (`0.0 MB`) | `afe0205622` (exact) |
| `Qwen3.6-35B` `PP=128` | `223.38` `[222.44, 223.38, 224.34]` tok/s | `231.42` `[195.27, 232.26, 231.42]` tok/s | `+3.60%` | `18896.1 -> 18896.1 MB` (`0.0 MB`) | — |
| `Qwen3.6-35B` `PP=1024` | `411.17` `[411.84, 411.17, 410.72]` tok/s | `440.73` `[438.13, 441.09, 440.73]` tok/s | **`+7.19%`** (`3/3` disjoint) | `20188.9 -> 20188.9 MB` (`0.0 MB`) | `1eab109014` (exact) |

## 3. Numerics & Tests

- Teacher-forced NLL on 511 tokens of repo `README.md` (`RECUR32=0 -> RECUR32=2`):
  - `Qwen3.5-4B`: `2.407924 -> 2.407321` (`-0.000603` nats), `top1 = 13928` (exact match).
  - `Qwen3.6-35B`: `2.273599 -> 2.279496` (`+0.005897` nats), `top1 = 13928` (exact match).
- `omarchy_qmm_geometry_tests` and `omarchy_gdn_decode_batch_tests`: pass on Apple M4 Pro (G16S).
