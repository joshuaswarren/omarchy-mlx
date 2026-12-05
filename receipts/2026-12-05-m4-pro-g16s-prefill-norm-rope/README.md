# Apple M4 Pro (G16S): Vectorized prefill bf16 RMSNorm (uvec4) and G16S default for FastRopeNormSg128BF16

## Summary

Adds `FastRmsNormBF16Vec4` for prefill bf16 RMSNorm (`rows > 64`) and enables `#1807`'s 0-ULP `FastRopeNormSg128BF16` by default on Apple M4 Pro (G16S, 20 GPU cores), while leaving decode (`rows <= 64`) bit-for-bit untouched:

1. **`FastRmsNormBF16Vec4`** (`overlay/mlx/backend/omarchy/shaders/fast_rms_norm_bf16_vec4.comp`, `MLX_OMARCHY_NORM_BF16_VEC4=0/1`):
   - Mirror of `FastRmsNormF32Vec4` for bf16 prefill (`rows > 64`, where `apple_norm_enabled` falls back to scalar 8-barrier `FastRmsNormBF16`).
   - 256 threads (8 subgroups = 1 row/WG), coalesced `uvec4` loads/stores (8 bf16 / 16 B per thread, 512 B subgroup bursts), 2-barrier hardware `subgroupAdd`, single-pass register caching of 4 explicit `uvec4` values up to `row_length == 8192` (two-pass streaming fallback above 8192), and full unit-offset weight (`flags & 16u`, `(1 + w)`) support matching `FastAddRmsNormBF16Vec4`.
2. **`FastRopeNormSg128BF16` default on G16S** (`device.h` `rope_norm_sg128_default_part`):
   - Adds `G16S` alongside `G13C` for the 0-ULP single-input `FastRopeNormSg128BF16` kernel merged in `#1807`.

## Hardware & Environment

- Hardware: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64, Honeykrisp Vulkan ICD

## Isolated Kernel Microbenchmarks (M4 Pro G16S, 15 runs median on `origin/main` `9e838da19`)

| Operation | Baseline (`=0`) | Default ON (G16S) | Speedup | Parity vs Baseline |
|---|---:|---:|---:|---|
| `rms_norm bf16 [1024, 4096]` | 0.271 ms | **0.196 ms** | **1.39x** | `max_ulp <= 1` (vec, weightless, unit-offset `1+w`) |
| `rms_norm bf16 [4096, 4096]` | 0.732 ms | **0.425 ms** | **1.72x** | `max_ulp <= 1` (vec, weightless, unit-offset `1+w`) |
| `rope(rms_norm) bf16 [1, 32, 1024, 128]` | 0.617 ms | **0.263 ms** | **2.35x** | **0-ULP bit-identical** (`#1807`) |
| `rope(rms_norm) bf16 [1, 32, 4096, 128]` | 2.068 ms | **0.606 ms** | **3.41x** | **0-ULP bit-identical** (`#1807`) |

## End-to-End Prefill ABBA (3-pair interleaved `A B B A A B`)

- **`gemma-3-4b-it-4bit`** (unit-offset `1+w` RMSNorm, rebased on `9e838da19`):
  - `L=1024`: `863.55 [854.17..863.56]` -> **`867.04 [866.19..867.29]` tok/s (`+0.40%`, 3/3 disjoint)**, identical top-1 (`669`)
  - `L=2048`: `864.41 [863.20..867.87]` -> **`866.29 [865.46..866.43]` tok/s (`+0.22%`)**, identical top-1 (`13217`)
- **`Qwen3-8B-4bit`** (prior to `#1751`/`#1759` prefill add-norm/pair-rope merges, `L=1024..4096` ABBA in `data/prefill-abba.txt`): `+0.46%`..`+1.92%`, 4096-token teacher-forced NLL `2.297222 -> 2.298269` (`+0.0010` nats); on `9e838da19` `L=2048` `+0.22%` (`453.22 -> 454.21`, 3/3 disjoint, identical top-1 `315`).

## Verification

- `FastRmsNormBF16Vec4` parity across `W in {256, 2048, 2560, 4096, 8192, 12288}` (vector weight, weightless, and unit-offset `1+w`): PASS (`max_ulp <= 1`).
- `test_sdpa_norm_regression.cpp` covers vector, weightless, and unit-offset `1+w` paths across all 6 widths.
- `glslangValidator -V --target-env vulkan1.3`: PASS
- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: PASS
- `PRIVACY_REPO="$PWD" python3 scripts/privacy_check.py origin/main..HEAD`: PASS
