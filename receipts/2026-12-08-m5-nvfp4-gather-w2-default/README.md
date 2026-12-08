# The M5 Max takes the W2 NVFP4 gather path by default

Date: 2026-12-08 (UTC). Lane w71. Branch `w71/m5-nvfp4-gather-w2-default`.

## What and why

The NVFP4 expert gather had two paths: the lanes kernels (8 or 16 lanes per
row) and the W2 path. The lanes-8 default was set for the M1 Max (G13C) and
the M5 Max (G17C) together, on a 2026-12-04 M1 Max measurement that put
lanes-8 about 12% ahead of the W2 path there. The M5 Max has its own number
now, and it is the other way round: the W2 path is 1.5-1.8% faster than the
lanes-8 default and lanes-16 is 1.4-1.6% slower, so on that part a wider
fetch is not the limiter and the M1 Max number does not carry over.

This change removes the G17C from the lanes-8 set at all three NVFP4 dispatch
sites in `overlay/mlx/backend/omarchy/primitives.cpp` (the fused-chain site,
the direct site, and the Group4 site). The M1 Max (G13C) and G13D keep
lanes-8, and `MLX_OMARCHY_GATHER_NVFP4_LANES=8/16/32` still overrides the
default on any part, so the choice stays escapable without a rebuild.

## Measurement

Host: Apple M5 Max (G17C). Model: mlx-community/Inkling-2-Mini-4bit.
Wheel: main `c43c2c3c6` (`mlx_omarchy-0.32.4.dev202612081600+c43c2c3`,
provenance verified=match, `libmlx.so` sha256 `84c30447f06e9e73`).
Harness: `receipts/2026-12-08-inkling-rel-view/decode_steady.py`
(sha256 `fe0438ebcb9a9860`), six scored rounds, 64 tokens, warm 8, arms
rotated in one process, `--trace`. Guard: free_q 10 at start and end, crashed
0, Darkhorse up.

Arms: A device default, B `MLX_OMARCHY_GATHER_NVFP4_LANES=8`, C `=16`,
D `=0` (W2).

| prompt | A ms/tok | B | C (lanes-16) | D (W2) |
|---|---|---|---|---|
| chat | 46.013 | 46.024 (1.0002) | 46.677 (1.0144) | 45.322 (0.9850) |
| code | 46.019 | 46.057 (1.0008) | 46.671 (1.0142) | 45.185 (0.9819) |
| eng | 46.036 | 45.989 (0.9990) | 46.769 (1.0159) | 45.242 (0.9828) |

Trace: 1270.0 dispatches per decode token in every arm. The only change is
the expert gather kernel: 1100 (96 per token) in A/B, 1101 in C, 999 in D.
A = B, so the M5 Max default was lanes-8.

Separate-process cross-check, 128 tokens, order default, 8, 16, 0, 0, 16, 8,
default (the last leg ran under contention and is excluded):

| lanes | tok/s | token ids |
|---|---|---|
| default | 21.39 | `d2c87f4b8f3373f5` |
| 8 | 21.48, 21.59 | `d2c87f4b8f3373f5` |
| 16 | 20.83, 21.25 | `3c2c0548f321178f` |
| 0 (W2) | 21.66, 21.74 | `1b561d9a503b59d1` |

## Numerical note: the W2 path against a reference route

The reference is the same model with fp32 activations on the GPU (the CPU
cannot run it: `gather_qmm`'s global scale is GPU-only), and that fp32 route
is bit-identical under `LANES=8` and `LANES=0`, so the reference does not
depend on the switch. Teacher-forced on the lanes-8 128-token sequence, one
decode token per step, the metric is the full-logit relative L2 per decode
step against the fp32 route (not the #1791 metric):

| arm | rel L2 vs fp32, median / max | max abs dlogit | top1 == fp32 |
|---|---|---|---|
| lanes-8 (default) | 8.04e-3 / 7.64e-2 | 2.328 | 127/128 |
| W2 | 9.19e-3 / 8.08e-2 | 2.297 | 126/128 |
| lanes-16 | 7.71e-3 / 4.36e-2 | 2.381 | 125/128 |

Arm against lanes-8: W2 rel L2 median 8.07e-3, max 7.90e-2, top1 127/128;
lanes-16 7.77e-3 / 8.38e-2, 126/128. The free-run divergences from lanes-8
are near-tie flips: W2 at token 5, where the fp32 top1-top2 margin is
0.0226 logits and fp32 picks the lanes-8 token; lanes-16 at token 89, margin
0.0050. The median fp32 top1-top2 margin over the run is 3.59. W2 is in the
same bf16 class as the current default (both about 0.8-0.9% rel L2 from
fp32), which is what the token-id difference over 128 tokens (W2
`1b561d9a503b59d1` against lanes-8 `d2c87f4b8f3373f5`) comes from: the two
paths accumulate the same products in a different order.

## What the profiler says about the gather

The same run's profiled census (diagnostics wheels for the same main tip,
`tools/profile_decode_driver.py` plus `tools/analyze_decode_profile.py`, 32
tokens, 28 steady) puts the lanes-8 gather (kernel 1100,
`GatherQmmNvfp4L8S8BF16`) at 15.727 ms per token over 96 calls and the W2
gather (kernel 999, `GatherQmmNvfp4W2R4S8BF16`) at 15.452 ms per token over
the same 96 calls, in a profiled step of 60.158 GPU ms. The gather is 26% of
the profiled step, and the profiled times carry a barrier per dispatch, so
they run 10-30% long and are reads on the shares rather than absolutes.

The profiler records binding ranges rather than bytes read: the NVFP4 gather
binds 27,313 MB per token (284.5 MB per call, the whole stacked expert
tensor), so the analyzer's 1,737 GB/s is bound over time, not achieved
bandwidth. The useful bytes are the active experts' own weights, read from
the model's safetensors headers (snapshot 9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62)
and its config: 128 routed experts, 8 active per token, no shared expert,
intermediate 1152, hidden 2304, and every layer MoE. One expert is
4,478,976 bytes - 3,982,080 bytes of 4-bit weights (gate_up 2,654,208 plus
down 1,327,104) and 497,664 bytes of fp8 scales. The decoder loop visits 48
layer instances per token (core_start 6, core_end 18, num_passes 3, so
6 + 12x3 + 6), and each visit gathers twice (gate_up and down), which is the
96 calls. The bytes per token are therefore 48 x 8 x 4,478,976 =
1,719,926,784 bytes (1.72 GB), and the profiled gather time gives 109 GB/s
(lanes-8) and 111 GB/s (W2) over those bytes - a lower bound, because the
profiled time is inflated.

## NOT CHECKED

- The change was not rebuilt and re-run from this branch on a GPU host: the
  default it selects is the arm D that was measured, and the source change
  only moves which of the two already-measured paths the G17C picks.

