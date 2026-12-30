# Qwen4 decode: output projection + HcInject in one dispatch, and the in-place KV window crash

- **Date:** 2026-12-27 (UTC)
- **Commits:** base `fa3648a`; fold `2ba053cd`; fold + crash fix `b73f32c8`
- **GPU:** Apple M1 Max (G13C C0), Mesa 26.3.0-devel (git-a47a8a6766) Borealis, Linux 7.3.0-6-2-egpu; host `m1max-host`
- **Model:** first 7 layers (6 GDN, 1 attention) of `mlx-community/Qwen4-35B-A3B-4bit`, snapshot `8f55c017`, real 4-bit weights

**Not measured:** tokens per second, the full model, and the M5 Max. The host runs other work around the clock, so a timed
row could not get a quiet machine. The fold therefore stays opt-in (`MLX_OMARCHY_QMM_HC_INJECT=1`).

The slice is not a working model. Its n-gram layer is left out and the final stream mixer takes the last layer's MLP mixer
weights, because their shards were not in the cache. The text means nothing. The per-layer graph, shapes, dtypes and
kernels are the model's.

## Crash on main (`crash.log`)

| Wheel | KV windows at the default | `MLX_OMARCHY_KV_DIRECT=0` |
|---|---|---|
| base `fa3648a` | **SIGSEGV** | ids `3362b5c022afaf44` |
| `2ba053cd` (no fix) | **SIGSEGV** | ids `3362b5c022afaf44` |
| `b73f32c8` (fix) | ids `3362b5c022afaf44` | ids `3362b5c022afaf44` |

The new test case "q4 qkv projections store the k/v rows into owned caches in place" segfaults without the fix on software
Vulkan too.

## Fold: bits and dispatches (`validate.log`)

- Test cases: 6 of 6, 88,514 assertions, in the default geometry and again in `MLX_OMARCHY_QMM_GEOM=2x4am`, the M5 Max's.
- Slice, 48 decode steps on the same ids: 0 of 11,919,360 raw logit words differ. Greedy ids are identical over 96 tokens.
- 238 fewer dispatches over 34 one-row steps: 7 per token, one per layer. Every one is an `HcInjectBF16`.

## Fold: GPU time per kernel (`profile.log`)

GPU timestamps, 64 tokens a leg, order A B B A A B B A (A = fold off), diagnostics wheel. This mode puts a barrier and two
timestamps around every dispatch, so it says what each kernel costs and not how fast the model decodes.

| Per token | Fold off | Fold on | Change |
|---|---:|---:|---:|
| Output projections (7 calls) | 174.4 us | 175.2 us (fused) | +0.8 us |
| `HcInjectBF16` | 44.7 us | 0.8 us (prefill) | -43.9 us |
| **Kernels the fold touches** | 280.7 us | 237.6 us | **-43.1 us** |

43.1 us is 1.5% of the slice's 2,968 us. The epilogue is close to free: the fused kernel costs what the projection alone
cost. The whole token fell in all four pairs (-4.06, -6.14, -7.68, -3.07%), but most of that is drift in kernels the fold
does not touch, so it is not a result.

## Software Vulkan (llvmpipe, 32-lane report)

`omarchy_fused_chain_tests` in one process, without the 87 cases that already fail on the base with this host's Mesa
22.3.6: base 73 of 73, `b73f32c8` 79 of 79. With the product's bf16 rounding taken out of the shader, all four fold cases
fail.

## To turn it on for a part

Run a matched decode ABBA of `MLX_OMARCHY_QMM_HC_INJECT=0` against `=1` in one process on the full model (the flag is read
at every eval), then list the part in `qmm_hc_inject_default_part`. `slice_abba.py` does this for a layer slice.
