# GatherQmmTileFp + Inkling Shader Spill & Barrier Fixes — Consolidated Receipt

Date: `2026-12-01`  
Base: `origin/main` (`bf2035e0c7`)  
Source commit (rebased): `05b095c17` (ABBA hardware run measured on exact pre-rebase diff `c281eb9` vs `1a61e9c`)

## Summary

1. **Direct tiled sorted-expert FP quantized matmul (`GatherQmmTileFpF16` / `GatherQmmTileFpBF16`, `shaders/gather_qmm_tile_fp.comp`)** for `nvfp4` (bits=4, group=16, optional per-expert/scalar `out_global_scale`), `mxfp4` (bits=4, group=32), and `mxfp8` (bits=8, group=32) MoE prefill (`index_count >= max(64, 4 * experts)`), dequantizing each `64x64` weight tile once per sorted expert run across up to 32 rows with zero staging copies.
2. **`GatherQMM::eval_gpu` bugfix (`primitives.cpp`)**: forward `right_sorted_` into `dispatch_gather_qmm` on the `fp_mode = true` path (previously omitted, leaving `right_sorted = false` for all FP MoE calls).
3. **Eliminate scratch-memory spills and barrier storms in 6 Inkling shaders**:
   - `depth_attention.comp`: add `USE_SG32` (`DepthAttentionSg32F32`) reducing 4 states per chunk via `subgroupAdd` in one workgroup barrier instead of 36 shared-memory barriers.
   - `depth_attention_norm.comp`: replace dynamically indexed local `float r_acc[16]` with shared memory `s_acc[3072]` (with safe `D > 3072` recompute fallback) and batched 4-state `subgroupAdd`.
   - `inkling_post_attn_conv_norm.comp` & `inkling_post_mlp_conv_res.comp`: replace local `float vals[16]` with shared memory `s_vals[3072]` (with safe `C > 3072` recompute fallback).
   - `inkling_rms_norm_cast.comp`: add `USE_SG32` (`InklingRmsNormCastSg32BF16`) + shared-memory `s_x[3072]` caching to avoid second global read on `D <= 3072`.
   - `inkling_short_conv.comp`: replace local `w_reg[16]`, `win_raw[16]`, `win_f[16]` arrays with zero-spill register-only `L == 1` and `K == 4` fast paths plus direct-window general fallback.

## Environment, Hardware & Model Provenance

- **Kernel**: `Linux 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64 GNU/Linux`
- **Vulkan GPU**: `Apple M5 Max (G17C B1)`, driver `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce)` (`apiVersion 1.4.363`, `Device(gpu, 0)`)
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (HuggingFace snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, `nvfp4` group-16 with per-expert `global_scale` + `mxfp8` group-32 routed MoE experts, 128 routed experts, top-8; dense projections 4-bit group-64 affine)
  - `config.json` SHA256: `df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f`
  - `model.safetensors.index.json` SHA256: `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`
  - `mtp.safetensors` SHA256: `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` (`q4_qb4_g5` speculative head)

### Wheel & Binary Provenance

| Arm | Version | Wheel SHA256 | `libmlx.so` SHA16 |
|---|---|---|---|
| **Before (`A1`, `A2`)** | `0.32.4.dev202612012128+1a61e9c` | `a633be493c325d0de1d89868276d9f81608709b78656a6d9e2e34e10629da473` | `64c2bbb5c5703af5` |
| **After (`B1`, `B2`)** | `0.32.4.dev202612012322+c281eb9` | `38eaed9dc4ab3dff8ebd7526234d90ab6837a0035c7db505ccd29df0d0c43d18` | `49489e0bde1db3f3` |
| **Rebased head (`05b095c17`)** | `0.32.4.dev202612020003+05b095c` | `fe40e7c9f40ebd8579ea72bdd7f63f808d6f3e713d21de7d890dcb2437bc9f9a` | Built on `bf2035e0c7` |

## Reproduction Command, Timing & Thermal Procedure

- **ABBA order**: 4 isolated fresh-process arms in `A1 -> B1 -> B2 -> A2` order (`23:32:47Z`–`23:35:44Z`, back-to-back on an idle host with symmetric thermal drift cancellation across `A1/A2` vs `B1/B2`). Each arm unpacks its wheel into an isolated `PYTHONPATH` over the exact same Python 3.14 interpreter and patched `mlx_lm` overlay, runs a 16-token warmup (`eng[:16]`) + `mx.synchronize()` + `mx.clear_cache()`, then times greedy prefill + decode with `time.perf_counter()` bracketed by `mx.synchronize()` and `gc.collect(); mx.clear_cache()` between prompts.
- **Exact commands**:
```bash
# Matched 4-arm ABBA on Apple M5 Max (A1_before, B1_after, B2_after, A2_before):
MLX_OMARCHY_NO_MLXLM_WARNING=1 PYTHONPATH="$WORK/mlx-before:$FAKE_SP:$BASE_SP" \
  /opt/inkling-venv/bin/python bench_tilefp_spill_abba.py --arm A1_before --out out-m5/ab_A1_before.json
MLX_OMARCHY_NO_MLXLM_WARNING=1 PYTHONPATH="$WORK/mlx-after:$FAKE_SP:$BASE_SP" \
  /opt/inkling-venv/bin/python bench_tilefp_spill_abba.py --arm B1_after  --out out-m5/ab_B1_after.json
MLX_OMARCHY_NO_MLXLM_WARNING=1 PYTHONPATH="$WORK/mlx-after:$FAKE_SP:$BASE_SP" \
  /opt/inkling-venv/bin/python bench_tilefp_spill_abba.py --arm B2_after  --out out-m5/ab_B2_after.json
MLX_OMARCHY_NO_MLXLM_WARNING=1 PYTHONPATH="$WORK/mlx-before:$FAKE_SP:$BASE_SP" \
  /opt/inkling-venv/bin/python bench_tilefp_spill_abba.py --arm A2_before --out out-m5/ab_A2_before.json

# Fresh-process Vulkan reopen:
PYTHONPATH="$WORK/mlx-after:$FAKE_SP:$BASE_SP" /opt/inkling-venv/bin/python -c \
  "import mlx.core as mx; a=mx.ones((64,64),dtype=mx.bfloat16); mx.eval(a+a); mx.synchronize(); print('REOPEN_OK', mx.__version__, float((a+a)[0,0].item()))"

# C++ kernel dispatch & numerical parity verification (at rebased head 05b095c17):
./tests/omarchy/omarchy_matmul_family_tests -tc="*gather_qmm*"
./tests/omarchy/omarchy_sdpa_split_tests
```

## Matched Apple M5 Max (`G17C B1`, Borealis) 4-Arm ABBA Results

| Workload | `A1_before` | `A2_before` | Mean Before | `B1_after` | `B2_after` | Mean After | Speedup | Exact Token SHA16 (all 4 arms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`long512` prefill (777 tok)** | `42.60 tok/s` (`18240 ms`) | `42.65 tok/s` (`18216 ms`) | **`42.63 tok/s` (`18228 ms`)** | `62.45 tok/s` (`12441 ms`) | `61.85 tok/s` (`12563 ms`) | **`62.15 tok/s` (`12502 ms`)** | **`1.46x` (`+45.8%`)** | `da32accfd06661a9` (100% identical) |
| **`eng_64` plain decode (64 tok)** | `9.074 tok/s` (`108.66 ms`) | `9.082 tok/s` (`108.57 ms`) | **`9.078 tok/s` (`108.62 ms`)** | `9.169 tok/s` (`107.14 ms`) | `9.184 tok/s` (`107.12 ms`) | **`9.177 tok/s` (`107.13 ms`)** | **`1.011x` (`+1.1%`)** | `4e55220c716d2363` (64/64 exact) |
| **`eng_64` MTP `g=5` (64 tok)** | `12.037 tok/s` (`2.765 acc`) | `12.088 tok/s` (`2.765 acc`) | **`12.063 tok/s`** | `12.295 tok/s` (`2.765 acc`) | `12.280 tok/s` (`2.765 acc`) | **`12.288 tok/s`** | **`1.019x` (`+1.9%`)** | `4e55220c716d2363` (`ident=True`, 64/64 exact) |
| **`code_250` decode (16 tok)** | `9.052 tok/s` (`109.63 ms`) | `9.018 tok/s` (`109.62 ms`) | `9.035 tok/s` | `9.144 tok/s` (`107.90 ms`) | `9.127 tok/s` (`108.20 ms`) | `9.136 tok/s` | `+1.1%` | `fdb49e40b0edd988` (100% identical) |
| **`code_250` prefill (250 tok)** | `42.63 tok/s` (`5864 ms`) | `42.53 tok/s` (`5878 ms`) | `42.58 tok/s` (`5871 ms`) | `42.12 tok/s` (`5936 ms`) | `42.32 tok/s` (`5907 ms`) | `42.22 tok/s` (`5921 ms`) | `0.99x` (`-0.8%`) | `fdb49e40b0edd988` (100% identical) |

*Note on `code_250` vs `long512` prefill & G13 gating*: At `250` tokens (`~15.6` routed tokens/expert), a `TM=32` row tile spans ~2–3 experts, leaving tile work slightly slower than `GatherQmmFpWord` (`-0.8%` on M5 Max, and `-35%` on Apple M1 Max `G13C` per `#1473` where the 25.2 KB scalar tile also measured `-2.5%` on `long512`); at `777` tokens (`~48.6` routed tokens/expert) on Apple M5 Max (`G17C`), `GatherQmmTileFp` amortizes weight dequantization cleanly for **`1.46x` (`+45.8%`)** (`18,228 -> 12,502 ms`). Accordingly, the default route is gated by `gather_qmm_tile_fp_default_part` to Apple `G17C` (M5 Max) only and `index_count >= 24 * tile_experts` (`>= 3,072` for 128 experts), so `G13` (M1), other non-`G17C` parts, and short prefill (`code_250`, decode, verify) keep `GatherQmmFpWord*` unchanged while M5 Max long prefill (`long512`, `6,216 >= 3,072`) takes `GatherQmmTileFpBF16`. `MLX_OMARCHY_GATHER_QMM_TILE=1` forces the tiled route at `>= 4 * tile_experts` for testing.

## Backend Dispatch Trace & Routing Verification

- **Part & shape gate verification (`test_matmul_family.cpp`)**:
  - `gather_qmm_tile_fp_default_part`: unit-tested `false` by default on `G13C`, `G13G`, `G14C`, `G18G`, and `llvmpipe`; `true` only on `G17C`; overridden by `MLX_OMARCHY_GATHER_QMM_TILE=1`/`0`.
  - Sorted FP prefill (`rows >= max(64, 4 * experts)` under `MLX_OMARCHY_GATHER_QMM_TILE=1`): confirmed dispatching `ComputeKernel::GatherQmmTileFpBF16` / `GatherQmmTileFpF16` vs `GatherQmmFpWord*` (`MLX_OMARCHY_GATHER_QMM_TILE=0`) across `nvfp4` (per-expert `out_global_scale`), `mxfp4`, and `mxfp8` (`bf16` and `f16`).
  - Decode-scale guard (`rows < 4 * experts`, `{1,1,1,1,1,1,1,1}`): confirmed staying off `GatherQmmTileFp*` on `GatherQmmFpWord*`.
- **Prefill routing in `Inkling-2-Mini-4bit`**:
  - M5 Max (`G17C`) `long512` (`777` tokens, `top_k=8`, `128` routed experts): `index_count = 6,216 >= 24 * 128 = 3,072`, `K = 2048`/`512` and `N = 1024`/`2048` (all `% 64 == 0`), routing all `96` MoE `gate_up_proj` + `down_proj` calls per prefill pass onto `GatherQmmTileFpBF16`.
  - M1 (`G13*`) all shapes, M5 `code_250` (`index_count = 2,000 < 3,072`), `eng_64` decode (`L = 1`, `index_count = 8`), and `MTP g=5` (`L = 6`, `index_count = 48`): stay on `GatherQmmFpWordBF16`; decode gain (`+1.1%` plain, `+1.9%` MTP) comes from the 6 Inkling scratch-spill and `USE_SG32` barrier reductions (`DepthAttentionSg32F32`, `InklingRmsNormCastSg32BF16`, `DepthAttentionNormSg32BF16`, `InklingPostAttnConvNormSg32BF16`, `InklingPostMlpConvResSg32BF16`, `InklingShortConvBF16`).

## Stability & Vulkan Reopen

- Fresh-process Vulkan reopen after ABBA: `REOPEN_OK 0.32.4.dev202612012322+c281eb9 2.0`.
- Zero device lost, zero timeouts, zero token mismatches (`ALL_M5_ABBA_CHECKS_PASSED`).

## Correctness, Static & Unit Test Verification (at Rebased Head `05b095c17`)

- `python3 scripts/check_compute_kernel_wiring.py`: PASS (`900 declared, 896 referenced, 894 dispatch rows, 893 shader targets`).
- `python3 scripts/ci/omarchy_syntax_check.py`: `33/33` PASS on both `g++` and `clang++`.
- `PRIVACY_REPO=. python3 scripts/privacy_check.py origin/main..HEAD`: `clean`.
- **Vulkan `sg32` GPU (`omarchy_matmul_family_tests -tc="*gather_qmm*"`)**: `12/12` test cases, `61,972/61,972` assertions PASS (including `gather_qmm_tile_fp` covering `nvfp4` with per-expert `out_global_scale`, `mxfp4`, `mxfp8`, `bf16` & `f16`, plus decode-scale guard `< 4 * experts`: `66/66` assertions PASS).
- **Vulkan `sg32` GPU (`omarchy_sdpa_split_tests`, full suite)**: `24/24` test cases, `326,515/326,515` assertions PASS.
- **Lavapipe (software non-`sg32` fallback)**:
  - `omarchy_matmul_family_tests -tc="gather_qmm_tile_fp*"`: `1/1` test case, `66/66` assertions PASS.
  - `omarchy_sdpa_split_tests -tc="*depth_attention*,*inkling*,*Track A*"`: `4/4` test cases, `45,566/45,566` assertions PASS.
