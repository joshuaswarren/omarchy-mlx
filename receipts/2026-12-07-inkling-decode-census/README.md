# Inkling-2-Mini-4bit decode dispatch census at #1904 (G13C, and G17C admissions by simulation)

## Summary

Per-kernel dispatch counts of one Inkling-2-Mini-4bit decode token on main at
`2f08f3866` (#1901 through #1904 in), taken on an Apple M1 Max (G13C) twice:
with its own admissions, and with `MLX_OMARCHY_CAPS_SIM=m5-g17c`, which runs
the M5 Max (G17C) device name and capability set through every admission on a
subgroup-32 Apple GPU.

- **1,181 dispatches per decode token in both arms, kernel for kernel the same
  31 kernels and counts.** At this commit the G17C admissions add or remove
  nothing on this model's decode relative to G13C.
- The M5 Max censuses cited in #1903 (1,516/token, `census-232905`) and #1904
  (1,417/token) predate #1901, #1903 and #1904. This census is the first after
  them: 1,181 is what the M5 Max should now run, pending its own census.
- So the remaining M5 Max decode gap to the G13C rate is not a missing fold;
  it is per-dispatch cost or kernel speed on G17C, which only a timed G17C
  profile can split.

These are counts. The simulated arm prints "simulated runs are not hardware
results"; no timing or generated-id digest from it is evidence, and none is
claimed. The first three generated ids agree across arms
(`152717, 13, 68014`); the fourth differs, which this census does not explain
or rely on.

## Per-visit structure (1,181 / 48 layer visits = 24.6 dispatches a visit)

| dispatches/token | per visit | kernel | role |
|---:|---:|---|---|
| 120 + 48 | 3.5 | `QmmVecQ4WordSubgroupBF16R2S8W2` (+ `...Fast`) | dense Q4 projections |
| 96 | 2 | `InklingRmsNormCastVec4Sg32BF16` | input norms |
| 96 + 72 (+8 + 8 X3) | 3.8 | `InklingMessageGatePreDownR2Vec4Sg32BF16`, `InklingMessageGatePostR64Vec2Sg32F32` | loop-core message gates |
| 80 + 16 | 2 | `InklingShortConvBF16`, `InklingDynShortConvBF16` | k/v short convolutions |
| 72 + 48 | 2.5 | `DepthAttentionVec4Sg32F32`, `DepthAttentionNormVec4Sg32BF16` | depth attention |
| 48 | 1 | `InklingQkvrNormSg32BF16` | q/k/v/r norms |
| 48 | 1 | `InklingRelLogitsMask2DBF16` | rel-logits mask |
| 32 + 16 | 1 | `SdpaDecodeSingleMs[Outgate]BF16Hd128` | attention |
| 16 | 0.3 | `InklingGatedMulBF16` | out-gate where not folded into SDPA |
| 48 + 48 | 2 | `TakeRowVec4`, `SliceUpdatePairU128` | KV/cache bookkeeping |
| 48 + 48 + 48 | 3 | `InklingPostAttnConvNormSplitApply`, `InklingMoeRouterFused`, `InklingPostMlpConvResSplitApply` | residual + router |
| 44 + 44 + 8 + 4 | 2.1 | `GatherQmmNvfp4L8S8[Cmb]BF16`, `GatherQmmMxfp8W4R4S8BF16`, `InklingMoeCombineBF16` | experts (#1904 fold live on 44 of 48) |

Reaching 90 tok/s on the M5 Max at the per-dispatch cost the G13C receipt
measured (`2026-12-06-m1-max-inkling-fold-plan-key`: about 18 us a dispatch,
GPU-bound) would take roughly 600 dispatches a token, half of today's. The
largest groups left are the dense projections (3.5 a visit), the message
gates (3.8) and the depth attention pair (2.5).

## Hardware and environment

- 16-inch MacBook Pro, Apple M1 Max (G13C C0), boot `ed6fa379`, Borealis ICD.
- Wheel: w85's staged `mlx_omarchy-0.32.4.dev202612071409+2f08f3866-cp314`
  (release build), unpacked onto `PYTHONPATH`.
- mlx-lm 0.32.0 in a fresh venv with this repository's 0.32 patch series
  (`scripts/apply-mlx-lm-patches.sh`).
- Model: `mlx-community/Inkling-2-Mini-4bit` at
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, the quant map of
  `receipts/2026-12-06-m1-max-inkling-fold-plan-key` (affine g64; nvfp4 g16 +
  global_scale experts on layers 0-19).
- `MLX_DISABLE_COMPILE=1`, `MLX_OMARCHY_TRACE_DISPATCH=1`, `HK_SYSMEM=28000000000`,
  nothing else set. Run as an idle-guard GPU ticket (`wFM-inkling-census-3`).

## Method and files

- `census.py`: loads the model, generates 4 warm tokens, then traces 5 tokens,
  marks token boundaries in the trace, drops the first (prefill) and reduces
  `[rtmod] DISPATCH kernel=N` lines to dispatches per decode token (4 tokens).
- `kernel_names.py`: `ComputeKernel` ordinals to names from `compute.h` at the
  wheel's commit (the census prints the name next to the ordinal).
- `kernel-names.txt`: that table at `2f08f3866`
  (`python3 kernel_names.py compute.h > kernel-names.txt`), which `census.py`
  reads from its own directory; regenerate it for another wheel's commit.
- `run.sh`: the ticket payload; `meta.txt`: start, arms, exit codes.
- `g17c-sim.txt`, `g13c.txt`: the two censuses as printed.
