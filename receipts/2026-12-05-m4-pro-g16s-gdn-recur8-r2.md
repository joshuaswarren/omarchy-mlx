# Apple M4 Pro (G16S) 2-row-per-group vectorized GDN prefill (`GatedDeltaPrefillRecur8R2BF16`)

Date: 2026-12-05. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S)`, 20 GPU cores, 48 GB unified memory), Linux `7.3.0-1-41-ARCH`, Mesa `26.3.0-devel (git-c3fd4e7df6)` (Honeykrisp Vulkan ICD). All benchmarks executed exclusively one-at-a-time under an exclusive GPU lock on an idle host with `MLX_DISABLE_COMPILE=1`.

## Summary

`GatedDeltaPrefillRecur8BF16` (`shaders/gated_delta_prefill_recur8.comp`) assigns one `(hv, dv)` row per 8-lane group (`128` threads = `16` rows/WG) and issues `32` scalar `uint16_t` loads (`16` K + `16` Q) per lane per token.

`GatedDeltaPrefillRecur8R2BF16` (`shaders/gated_delta_prefill_recur8_r2.comp`) uses `64` threads (`2` subgroups × `4` 8-lane groups × `2` adjacent `dv` rows = `16` rows/WG, keeping the exact `(Hv, Dv/16)` grid), vectorizes `K` and `Q` loads into two `128`-bit `uvec4` loads each (reused across both `dv` rows), packs adjacent `V` loads and `Y` stores into `32`-bit `uint` accesses, keeps `K` and `Q` live ranges disjoint, and pipelines both 8-lane XOR shuffle trees back-to-back.

- **0-ULP bit-identical** to `GatedDeltaPrefillRecur8BF16` on both `y` (raw `uint16`) and terminal state `hf` (raw `uint32`), and bit-identical full-model final-token logits across every tested prompt.
- **1.19x–1.65x faster** isolated (`Hv=16` and `Hv=32`, `T=128..4096`).
- Selected by default on `G16S` inside the `Recur8` route when `Dk == 128`, `lhs_offset % 8 == 0`, `rhs_offset % 8 == 0`, `aux_size % 2 == 0`, and `output_offset % 2 == 0`; `MLX_OMARCHY_GDN_RECUR8_R2=0/1` overrides anywhere, and unaligned offsets fall back to `GatedDeltaPrefillRecur8BF16`.

## 1. Isolated `mx.fast.gated_delta_update` (`Dk=Dv=128`, bf16, `RECUR32=2`)

| Shape | `RECUR8_R2=0` (`Recur8`) | `RECUR8_R2=1` (`Recur8R2`) | Speedup | Output `y` SHA1 (both arms) |
|---|---:|---:|---:|---|
| `Hv=16, T=128` | `0.251 ms` | `0.211 ms` | `1.19x` | `9a4df7ecd9` (0-ULP exact) |
| `Hv=16, T=512` | `0.672 ms` | `0.495 ms` | `1.36x` | `98da2ac35b` (0-ULP exact) |
| `Hv=16, T=1024` | `1.321 ms` | `0.861 ms` | `1.53x` | `3cbd15f879` (0-ULP exact) |
| `Hv=16, T=2048` | `2.705 ms` | `1.718 ms` | `1.57x` | `fa98641b21` (0-ULP exact) |
| `Hv=16, T=4096` | `5.492 ms` | `3.338 ms` | **`1.65x`** | `f364bb029f` (0-ULP exact) |
| `Hv=32, T=128` | `0.414 ms` | `0.336 ms` | `1.23x` | `b463bf5391` (0-ULP exact) |
| `Hv=32, T=512` | `1.207 ms` | `0.892 ms` | `1.35x` | `2e6f4055df` (0-ULP exact) |
| `Hv=32, T=1024` | `2.354 ms` | `1.664 ms` | `1.41x` | `c994489051` (0-ULP exact) |
| `Hv=32, T=2048` | `4.614 ms` | `3.197 ms` | `1.44x` | `5b7b522400` (0-ULP exact) |
| `Hv=32, T=4096` | `9.669 ms` | `6.340 ms` | **`1.53x`** | `5b83e46072` (0-ULP exact) |

## 2. End-to-End Single-Build 3-Pair Interleaved ABBA (`A = RECUR8_R2=0`, `B = default`, `RECUR32=2`)

Base commit: `origin/main` `96d93ee6`. Models: `mlx-community/Qwen3.5-4B-MLX-4bit` (`32f3e8ecf65426fc3306969496342d504bfa13f3`), `mlx-community/Qwen3.6-35B-A3B-4bit` (`38740b847e4cb78f352aba30aa41c76e08e6eb46`).

| Model / Prompt | A (`Recur8`) median [runs] | B (default `Recur8R2`) median [runs] | Delta | Peak VRAM | Final-logit SHA1 |
|---|---:|---:|---:|---:|---|
| `Qwen3.5-4B` `PP=512` | `798.25` `[798.25, 799.00, 797.74]` tok/s | `808.08` `[809.14, 808.08, 805.72]` tok/s | **`+1.23%`** (`3/3` disjoint) | `3055.6 -> 3055.6 MB` | `90690a5cc4` (0-ULP exact) |
| `Qwen3.5-4B` `PP=1024` | `810.78` `[810.78, 810.77, 811.03]` tok/s | `822.51` `[821.77, 822.56, 822.51]` tok/s | **`+1.45%`** (`3/3` disjoint) | `3758.1 -> 3758.1 MB` | `b13f585723` (0-ULP exact) |
| `Qwen3.5-4B` `PP=4096` | `781.21` `[781.14, 781.30, 781.21]` tok/s | `789.20` `[789.29, 789.20, 789.06]` tok/s | **`+1.02%`** (`3/3` disjoint) | `9377.1 -> 9377.1 MB` | `44bc7d6cc7` (0-ULP exact) |
| `Qwen3.6-35B` `PP=1024` | `434.43` `[434.43, 440.18, 428.31]` tok/s | `444.27` `[436.13, 444.61, 444.27]` tok/s | `+2.27%` | `20188.9 -> 20188.9 MB` | `cc7514b826` (0-ULP exact) |

## 3. Tests

- `tests/test_gdn_recur8_r2.py`: pass (0-ULP raw bit equality on `y` and `hf` across `Hv in (16, 32)`, `T in (128, 137, 512)`, `g` in `(bf16, f32)`, zero and non-zero `h0`; cleanly skips on mlx-less runners).
- `python3 scripts/check_compute_kernel_wiring.py` and `python3 -m unittest tests/test_g18g_fast_decode.py` (12/12): pass.
