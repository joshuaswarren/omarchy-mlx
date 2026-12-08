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

## Numerical note

Over 128 tokens the W2 path and lanes-16 produce different token ids from
lanes-8 (the 64-token steady runs matched lanes-8 on all three prompts for
lanes-16, and the W2 path differed on the chat prompt). The two paths
accumulate the same products in a different order, so the difference is a
bf16 accumulation-order class difference, and the merge is gated on the
numeric comparison against a reference route; the measured numbers land in
this receipt when that run finishes.

## NOT CHECKED

- The numeric comparison of the W2 path against a reference route (fp32 /
  fp64) is running; the receipt gets its numbers here before the merge.
- The change was not rebuilt and re-run from this branch on a GPU host: the
  default it selects is the arm D that was measured, and the source change
  only moves which of the two already-measured paths the G17C picks.
