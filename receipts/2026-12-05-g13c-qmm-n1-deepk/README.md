# Apple M1 Max (G13C): RASTER_GM=1 n-fastest twins of the SG8 K64 prefill qmm for deep-K

## Summary

Adds `RASTER_GM=1` twins (`QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1` / `ShiftMN1`) of the 128-row SG8 K=64 prefill qmm builds, selected by `qmm_k64_n1_requested()` on G13C at `matrix_k >= 8192` on shapes with a FullM/ShiftM twin (`MLX_OMARCHY_QMM_N1=1/0` overrides).

The shipped GM=4 flattened raster spreads each resident workgroup wave across four row bands, keeping `4 * TILE_M * matrix_k * 4` bytes of the f32 A panel live. At `matrix_k` 9728 (4-bit down projections) that is ~20 MB and the streamed A panel thrashes: per-dispatch GPU timestamps show the K=9728 N=2560 GEMM at 2.6 T-MAC/s vs 3.5 for every sibling projection. GM=1 confines a wave to ~1.6 row bands. Same per-output ascending-k chain — bit-identical.

## Hardware & Environment

- Device: Apple M1 Max (G13C, 32 GPU cores, 64 GB unified memory)
- OS / Driver: Arch Linux ARM64, Asahi/Borealis Vulkan ICD (system ICD)
- Host: lab M1 Max (placeholder)
- Base commits: `de408d3d2` (measured), rebased onto `ef292f2b0` (post-#1737)
- Wheel: `0.32.4.dev202612050939+968938bb2`

## Interleaved ABBA x3 (stock N1 vs `MLX_OMARCHY_QMM_N1=0`, greedy 12-token sha identical every arm)

| bench | N1 (default) | `QMM_N1=0` | delta |
|---|---:|---:|---:|
| prefill2048 | 724.4–726.7 tok/s | 677.8–682.2 tok/s | **+6.6%** |
| prefill512 | 745.5–746.5 | 735.8–746.3 | neutral |

prefill512 is a same-path control: at M=512 `m_groups = gm = 4`, so GM=4 and GM=1 produce identical tile ordering; residual delta is harness noise.

## Routing

Dispatch trace (pre-rebase wheel): down_proj dispatches kernel enum 1120 (`FullMN1`); o_proj (K=4096 < 8192) keeps 729 (`FullM`). Post-rebase enum values: `FullMN1` = 1137, `ShiftMN1` = 1138 (appended after #1792's six entries and the merged SdpaMaskFlashCoopmatBF16SteelHd256, before `Count`). Grid count unchanged (gx=1280 both: `n_groups(80) * m_groups(16)`).

## Diagnosis

- `MLX_OMARCHY_NO_COOPMAT=1`: 199 vs 619 tok/s pf2048 — emulated coopmat is 3.1x faster than the plain-ALU fallback; the limiter is inside this kernel.
- Per-projection GPU timestamps (ndjson, grid-bucketed): only the deep-K down projection underperforms; all others run at the ~3.5 T-MAC/s compute rate.
- `MLX_OMARCHY_NO_COOPMAT`, per-shape microbenches, and full variant/env sweep results: G13C variant surface is exhausted at the config level; this is the first inner-dispatch win on the 94%-of-prefill kernel.

## Verification

- Doctest `G13C deep-K n-fastest RASTER_GM=1 twin default and env overrides`: 16/16 assertions (gate defaults, env overrides, FullM/ShiftM picks, ragged-M `SHIFT_FM=0` staged-tail fallback).
- Doctest `QmmPrefillCoopmatSG8 K64 N1 raster twin is bit-identical to GM=4`: runs the same Q4 affine GEMM (m=2048 n=2560 k=9728) under `QMM_N1=0` and `=1`, requires different dispatched kernels, then requires every output element bit-equal.
- Bit-identity also follows by construction: identical shader source, identical per-output ascending-k accumulation chain; only the workgroup→tile assignment changes.
