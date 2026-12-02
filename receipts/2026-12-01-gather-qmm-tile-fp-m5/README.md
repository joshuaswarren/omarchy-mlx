# GatherQmmTileFp + Inkling Shader Spill & Barrier Fixes — Consolidated Receipt

Date: `2026-12-01`  
Base: `origin/main` (`bf2035e0c7`)

## Summary

1. **Direct tiled sorted-expert FP quantized matmul (`GatherQmmTileFpF16` / `GatherQmmTileFpBF16`, `shaders/gather_qmm_tile_fp.comp`)** for `nvfp4` (bits=4, group=16, optional per-expert/scalar `out_global_scale`), `mxfp4` (bits=4, group=32), and `mxfp8` (bits=8, group=32) MoE prefill (`index_count >= max(64, 4 * experts)`), dequantizing each `64x64` weight tile once per sorted expert run across up to 32 rows with zero staging copies.
2. **`GatherQMM::eval_gpu` bugfix (`primitives.cpp`)**: forward `right_sorted_` into `dispatch_gather_qmm` on the `fp_mode = true` path (previously omitted, leaving `right_sorted = false` for all FP MoE calls).
3. **Eliminate scratch-memory spills and barrier storms in 6 Inkling shaders**:
   - `depth_attention.comp`: add `USE_SG32` (`DepthAttentionSg32F32`) reducing 4 states per chunk via `subgroupAdd` in one workgroup barrier instead of 36 shared-memory barriers.
   - `depth_attention_norm.comp`: replace dynamically indexed local `float r_acc[16]` with shared memory `s_acc[3072]` (with safe `D > 3072` recompute fallback) and batched 4-state `subgroupAdd`.
   - `inkling_post_attn_conv_norm.comp` & `inkling_post_mlp_conv_res.comp`: replace local `float vals[16]` with shared memory `s_vals[3072]` (with safe `C > 3072` recompute fallback).
   - `inkling_rms_norm_cast.comp`: add `USE_SG32` (`InklingRmsNormCastSg32BF16`) + shared-memory `s_x[3072]` caching to avoid second global read on `D <= 3072`.
   - `inkling_short_conv.comp`: replace local `w_reg[16]`, `win_raw[16]`, `win_f[16]` arrays with zero-spill register-only `L == 1` and `K == 4` fast paths plus direct-window general fallback.

## Matched Apple M5 Max (`G17C B1`, Borealis) 4-Arm ABBA Benchmark

- **Hardware**: Apple M5 Max (`G17C B1`), `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce)`, Linux `7.3.0-k114c-ARCH-a3m-daily2`, `Device(gpu, 0)`
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (`nvfp4`/`mxfp8` MoE, 128 routed experts, top-8) + `mtp.safetensors` (`q4_qb4_g5`)
- **Harness**: Matched 4-arm ABBA (`A1_before`, `B1_after`, `B2_after`, `A2_before`), identical Python/mlx-lm overlay, swapping only the `mlx_omarchy` wheel (`1a61e9c` before vs `c281eb9` after containing this exact 12-file diff prior to Wave 4 rebase)

### Wheel & Binary Provenance

| Arm | Version | Wheel SHA256 | `libmlx.so` SHA16 |
|---|---|---|---|
| **Before (`A1`, `A2`)** | `0.32.4.dev202612012128+1a61e9c` | `a633be493c325d0de1d89868276d9f81608709b78656a6d9e2e34e10629da473` | `64c2bbb5c5703af5` |
| **After (`B1`, `B2`)** | `0.32.4.dev202612012322+c281eb9` | `38eaed9dc4ab3dff8ebd7526234d90ab6837a0035c7db505ccd29df0d0c43d18` | `49489e0bde1db3f3` |
| **Rebased head (`05b095c17`)** | `0.32.4.dev202612020003+05b095c` | `fe40e7c9f40ebd8579ea72bdd7f63f808d6f3e713d21de7d890dcb2437bc9f9a` | Verified on `bf2035e0c7` |

### ABBA Results (Per-Arm & Mean)

| Workload | `A1_before` | `A2_before` | Mean Before | `B1_after` | `B2_after` | Mean After | Speedup | Exact Token SHA16 (all 4 arms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`long512` prefill (777 tok)** | `42.60 tok/s` (`18240 ms`) | `42.65 tok/s` (`18216 ms`) | **`42.63 tok/s` (`18228 ms`)** | `62.45 tok/s` (`12441 ms`) | `61.85 tok/s` (`12563 ms`) | **`62.15 tok/s` (`12502 ms`)** | **`1.46x` (`+45.8%`)** | `da32accfd06661a9` (100% identical) |
| **`eng_64` plain decode (64 tok)** | `9.074 tok/s` (`108.66 ms`) | `9.082 tok/s` (`108.57 ms`) | **`9.078 tok/s` (`108.62 ms`)** | `9.169 tok/s` (`107.14 ms`) | `9.184 tok/s` (`107.12 ms`) | **`9.177 tok/s` (`107.13 ms`)** | **`1.011x` (`+1.1%`)** | `4e55220c716d2363` (64/64 exact) |
| **`eng_64` MTP `g=5` (64 tok)** | `12.037 tok/s` (`2.765 acc`) | `12.088 tok/s` (`2.765 acc`) | **`12.063 tok/s`** | `12.295 tok/s` (`2.765 acc`) | `12.280 tok/s` (`2.765 acc`) | **`12.288 tok/s`** | **`1.019x` (`+1.9%`)** | `4e55220c716d2363` (`ident=True`, 64/64 exact) |
| **`code_250` decode (16 tok)** | `9.052 tok/s` (`109.63 ms`) | `9.018 tok/s` (`109.62 ms`) | `9.035 tok/s` | `9.144 tok/s` (`107.90 ms`) | `9.127 tok/s` (`108.20 ms`) | `9.136 tok/s` | `+1.1%` | `fdb49e40b0edd988` (100% identical) |
| **`code_250` prefill (250 tok)** | `42.63 tok/s` (`5864 ms`) | `42.53 tok/s` (`5878 ms`) | `42.58 tok/s` (`5871 ms`) | `42.12 tok/s` (`5936 ms`) | `42.32 tok/s` (`5907 ms`) | `42.22 tok/s` (`5921 ms`) | `0.99x` (`-0.8%`) | `fdb49e40b0edd988` (100% identical) |

*Note on `code_250` vs `long512` prefill*: At `250` tokens (`~15.6` routed tokens/expert), a `TM=32` row tile spans ~2–3 experts, leaving tile work balanced against `GatherQmmFpWord`; at `777` tokens (`~48.6` routed tokens/expert), `GatherQmmTileFp` amortizes weight dequantization cleanly for a **`1.46x` (`+45.8%`)** end-to-end prefill speedup (`18,228 -> 12,502 ms`).

## Stability & Vulkan Reopen

- Fresh-process Vulkan reopen after ABBA: `REOPEN_OK 0.32.4.dev202612012322+c281eb9 2.0`.
- Zero device lost, zero timeouts, zero token mismatches (`ALL_M5_ABBA_CHECKS_PASSED`).

## Correctness, Static & Unit Test Verification (at Rebased Head `05b095c17`)

- `python3 scripts/check_compute_kernel_wiring.py`: PASS (`900 declared, 896 referenced, 894 dispatch rows, 893 shader targets`).
- `python3 scripts/ci/omarchy_syntax_check.py --cxx g++`: `33/33 translation units pass`.
- `python3 scripts/ci/omarchy_syntax_check.py --cxx clang++`: `33/33 translation units pass`.
- `PRIVACY_REPO=. python3 scripts/privacy_check.py origin/main..HEAD`: `clean`.
- **Vulkan `sg32` GPU (`omarchy_matmul_family_tests -tc="*gather_qmm*"`)**: `12/12` test cases, `61,972/61,972` assertions PASS (including `gather_qmm_tile_fp` covering `nvfp4` with per-expert `out_global_scale`, `mxfp4`, `mxfp8`, `bf16` & `f16`, plus decode-scale guard `< 4 * experts` staying off the tile route: `66/66` assertions PASS).
- **Vulkan `sg32` GPU (`omarchy_sdpa_split_tests`, full suite)**: `24/24` test cases, `326,515/326,515` assertions PASS (exercises `DepthAttentionSg32F32`, `InklingRmsNormCastSg32BF16`, `DepthAttentionNormSg32BF16`, `InklingPostAttnConvNormSg32BF16`, `InklingPostMlpConvResSg32BF16`, `InklingShortConvBF16`).
- **Lavapipe (software non-`sg32` fallback)**:
  - `omarchy_matmul_family_tests -tc="gather_qmm_tile_fp*"`: `1/1` test case, `66/66` assertions PASS.
  - `omarchy_sdpa_split_tests -tc="*depth_attention*,*inkling*,*Track A*"`: `4/4` test cases, `45,566/45,566` assertions PASS.
