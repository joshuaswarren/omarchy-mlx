# Receipt: Inkling-2 Track A Wave 1 — 11 Fused Vulkan Decode Glue Kernels

- **Date (UTC):** 2026-12-01
- **Source commit tested on hardware:** `834f4fde5a162b5aab1c5092ff2ea50f5083416f` (wheel `mlx_omarchy-0.32.4.dev202612011643+834f4fde5-cp314-cp314-linux_aarch64.whl`; `bb59369ed` adds the 4-line `mlx-lm-inkling2-mtp.patch` hunk offset refresh with identical C++/shader code)
- **Hardware:** Apple M1 Max (G13C C0), 64 GiB unified memory, `apple,j316c apple,t6001`
- **Kernel:** `Linux 7.1.12-2-20261103.2-lab-ARCH #3 SMP PREEMPT_DYNAMIC aarch64`
- **Mesa / Vulkan driver:** `mesa 1:26.2.4-1`, `vulkan-asahi-omarchy 1:26.2.4.git69bde15340-2`, Honeykrisp `Mesa 26.3.0-devel (git-1650fc1a33)`, Vulkan API `1.4.362`
- **Model:** `mlx-community/Inkling-2-Mini-4bit` (`inkling2_loop`, 48 layer visits = 40 sliding + 8 full, 24 looped visits, 128-expert top-8 MoE, NVFP4 weights)

## What Changed

Replaced six unfused Inkling-2 decode glue families with 11 single-dispatch GLSL 460 Vulkan compute kernels (zero subgroup extensions, pure shared-memory reductions, IEEE RNE bf16) exposed as `mx.fast.*` C++ primitives with exact composed fallbacks and a master runtime kill switch (`MLX_OMARCHY_INKLING_FUSE=0`):

1. `mx.fast.depth_attention` (`DepthAttentionF32`) — `BlockAttentionResidual` & `MessageInput` depth softmax attention
2. `mx.fast.inkling_short_conv` (`InklingShortConvBF16`) — depthwise short conv + residual + state shift
3. `mx.fast.inkling_dyn_short_conv` (`InklingDynShortConvBF16`) — dynamic head-wise short conv + residual + state shift
4. `mx.fast.inkling_message_gate_pre` (`InklingMessageGatePreBF16`) — dual unweighted RMSNorm + concat + bf16 cast
5. `mx.fast.inkling_message_gate_post` (`InklingMessageGatePostF32`) — fused forget/message projections + tanh + gated residual mix
6. `mx.fast.inkling_l2_clip` (`InklingL2ClipBF16`) — `L2Clip` / `ScaledL2Clip` + optional scalar `tau` scaling
7. `mx.fast.inkling_gated_mul` (`InklingGatedMulBF16`) — fused attention output sigmoid gate
8. `mx.fast.inkling_swiglu_interleaved` (`InklingSwigluInterleavedBF16`) — softcapped SwiGLU directly on interleaved `gate_up` (`0::2` / `1::2`)
9. `mx.fast.inkling_moe_router` (`InklingMoeRouterF32`) — router matmul + sigmoid + bias + top-K + normalized routing weights
10. `mx.fast.inkling_moe_combine` (`InklingMoeCombineBF16`) — weighted MoE expert reduction
11. `mx.fast.inkling_rel_mask` (`InklingRelMaskBF16`) — single-dispatch causal / rotating sliding-window relative bias attention mask

Wired all 11 ops into both `patches/mlx-lm-inkling2-loop.patch` and `patches/mlx-lm-0.32/mlx-lm-inkling2-loop.patch` (plus updated the `layers.py` hunk offset in both `mlx-lm-inkling2-mtp.patch` series).

## Provenance

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {
      "path": "mlx/core.cpython-314-aarch64-linux-gnu.so",
      "sha256": "c3dd003a2b39074c0c14ef7034d8eb899adeccc3c1442aa6cb2985f554dea2d3",
      "match": true
    },
    {
      "path": "mlx/lib/libmlx.so",
      "sha256": "4523390efbd7b2ae99fe084ac4c820cd39a52db5fffcb80feb911f9229d65458",
      "match": true
    }
  ],
  "dist_version": "0.32.4.dev202612011643+834f4fde5",
  "mx_version": "0.32.4.dev202612011643+834f4fde5",
  "version_match": true
}
```

## Verification Summary

### 1. C++ Unit Tests & Build Gates
- `scripts/check_compute_kernel_wiring.py`: **PASS** (`879` declared, `875` referenced, `873` dispatch rows, `872` shader targets).
- `scripts/ci/omarchy_syntax_check.py`: **PASS** on both `g++` (33/33) and `clang++` (33/33).
- Lavapipe C++ test (`omarchy_sdpa_split_tests -tc='*depth_attention*,*inkling*'`): **2/2 test cases, 44,936/44,936 assertions PASS**.
- Apple M1 Max (G13C) full C++ test (`omarchy_sdpa_split_tests`): **22/22 test cases, 325,883/325,883 assertions PASS, 0 skipped**.
- `scripts/apply-mlx-lm-patches.sh`: zero-fuzz **PASS** on both `mlx-lm 0.31.3` and `mlx-lm 0.32.0`; `pytest tests/test_mlx_lm_inkling2_load.py tests/test_mlx_lm_inkling2_mtp.py`: **4/4 PASS**.

### 2. Single-Token Decode Dispatch Trace (`long512`, `MLX_OMARCHY_TRACE_DISPATCH=1`)

| Arm | Total GPU Dispatches / Decode Token | Unique Kernels | Reduction |
|---|---:|---:|---:|
| `off` (`MLX_OMARCHY_INKLING_FUSE=0`, includes PR #1456) | **9,940** | 37 | baseline |
| `on` (Track A Wave 1, default) | **2,596** | 31 | **-7,344 (-73.9%, 3.83x fewer)** |

Top dispatches in `arm=on` (showing all 11 Track A kernels firing cleanly, plus remaining Wave 2 targets):

```text
total_dispatches_1tok=2596 unique_kernels=31
    388x  [  9] CastBF16F32
    299x  [231] FastRmsNormF32
    248x  [ 10] CastF32BF16
    176x  [868] InklingShortConvBF16
    144x  [871] InklingL2ClipBF16
    120x  [867] DepthAttentionF32
     96x  [ 79] ArangeU32
     96x  [865] GatherQmmFpWordBF16
     96x  [869] InklingMessageGatePreBF16
     96x  [ 29] MatmulVecBF16
     96x  [870] InklingMessageGatePostF32
     90x  [723] BinarySimpleF32
     84x  [732] QmmVecQ4MultiSubgroupBF16R2S8W2
     48x  [ 26] MatmulBF16
     48x  [756] SliceUpdatePairBF16
     48x  [876] InklingRelMaskBF16
     48x  [866] SdpaDecodeOnlineMaskSinksSg32BF16Hd128
     48x  [872] InklingGatedMulBF16
     48x  [793] QmmVecQ4WordSubgroupBF16R2S8W2Fast
     48x  [874] InklingMoeRouterF32
     48x  [ 59] CopyGeneralU32
     48x  [873] InklingSwigluInterleavedBF16
     48x  [875] InklingMoeCombineBF16
     41x  [731] QmmVecQ4WordSubgroupBF16R2S8W2
     24x  [192] TakeF32
     16x  [877] InklingDynShortConvBF16
```

### 3. End-to-End Inkling-2-Mini-4bit Matched ABBA (Single Venv, Single Build, `off` vs `on`)

Four alternating legs (`off`, `on`, `on`, `off`) per prompt from one venv and one wheel (`warmup=4`, `gen=32`, greedy decoding, 5 s cooldown between legs):

| Prompt | Prompt Tokens | `off` (`MLX_OMARCHY_INKLING_FUSE=0`) | `on` (default) | Step Latency (`off -> on`) | Speedup | Token / Logit Check |
|---|---:|---:|---:|---:|---:|---|
| `eng` | 70 | `5.174, 5.212` (med **5.193 tok/s**) | `12.611, 12.672` (med **12.642 tok/s**) | `192.275 -> 78.979 ms/tok` (**-113.30 ms/tok**) | **2.434x** | `off1==off4`, `on2==on3`, top-1 identical (`200001`, `28.093` vs `28.093`), `cos=0.999943`, 32/37 tokens identical (token 32 flips on a near-tie from MoE top-8 float32 accumulation order) |
| `long512` | 632 | `5.252, 5.244` (med **5.248 tok/s**) | `12.587, 12.680` (med **12.633 tok/s**) | `190.020 -> 78.793 ms/tok` (**-111.23 ms/tok**) | **2.407x** | **37/37 identical** (`c47ed93f8c49f047`), top-1 identical (`200001`, `26.871` vs `26.871`), `cos=0.999977` |
| `waw` (CPU ref) | 11 | — | **12.831 tok/s** (`77.633 ms/tok`) | — | — | **32/32 exact bit-for-bit match** vs MLX CPU reference (`4fbb55c6ce4704cc`) |

### 4. Stability, Reopen & Fault Checks
- `omarchy_runtime_tests -tc='*reopen*'`: **1/1 test case, 2/2 assertions PASS** (`fresh process device reopen ok`).
- Python fresh-process Vulkan reopen check: **PASS** (`REOPEN_OK val=64.0 peak_mb=0.02`).
- `dmesg` GPU fault / timeout / reset delta: **0** (`113 -> 113`), `GPU-TIMEOUTS delta=0`, `FOREIGN-GPU-USED count=0`.
- Thermals/power (`waw` leg): `Total System Power 21.99 W -> 39.21 W`, fans ~1,512–1,644 RPM, battery temp `30.8 C`.
