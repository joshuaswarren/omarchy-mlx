# G14C multi-matvec R2S4W2Fast3w (128-thread, 4 cols/WG) — FALSIFIED

Lane w7W, 2026-12-22, m2-host (G14C, t6021, 94 GB). Fourth named arm of
the G14C multi sweep and the direct test of the grid-starvation
mechanism: same UPFIFO+MULTI_3W code path and in-slot per-column
reduction tree as R2S8W2Fast3w, so the upgrade is 0-ULP bit-identical;
it keeps R2 per-lane work while halving the workgroup to 128 threads
(4 cols/WG) and quadrupling the joint grid.

## Result: falsified, -1.08% sibling median (8/10 pairs)

10-pair ABBA, A = R2S8W2Fast3w (256 thr), B = R2S4W2Fast3w (128 thr),
both under the Fast3w-reaching env stack on the 2B
(SiddhJagani/Qwen3.8-2B-mlx-4Bit, greedy 32 tokens,
ids_sha256_16 = d2911863770a7bee identical on all 40 legs):

    A median 162.65 tok/s  B median 160.89 tok/s  delta -1.08%
    pairs B<A: 8/10   (wins only where A drew an outlier-low leg)

Context legs vs the shipped default (R2S16W2UpfrontFast3M): 4 pairs,
default ~163.4 vs arm ~160.3, ~-2.0% — consistent with the sibling
number (the Fast3w base itself is a wash vs default, per the R2S19
receipt).

## Exactness

scripts/check-qmm-multi-3w-r2s4-exact.py: 24 randomized trials of the
decode qkv pattern (N = 4096+1024+1024, K = 2560), bf16 compared as
uint16. off gx=384 x24; on gx=1536 x24; elements=147456 bit_diffs=0.
Engagement verified via MLX_OMARCHY_TRACE_DISPATCH gx.

## Interpretation

The arm isolates grid count from per-lane work: R2S4 keeps the R2
per-lane k-chain (unlike R1S8, which halved it) and quadruples the
dispatch grid (384 -> 1536 WGs on the 2B, each 128 threads). If the
multi matvecs were winnable by grid starvation alone, this is the arm
that would show it. It loses instead — halving the workgroup removes
more latency-hiding than the larger grid gains. Combined with R2S19
(-1.5% at 608 thr) and R1S8 (-1.66% at 256 thr/half rows), the
256-thread/16-col R2S8 tile is confirmed the local optimum in all
three directions: fewer threads per WG, fewer rows per slot, and more
columns per WG all lose. The ~146 vs ~272 GB/s multi-vs-lm_head gap is
not a tile-geometry problem; remaining levers are k-split two-stage
reduction or a different access pattern entirely — neither is a
define-level arm.

## Reproduce

env stack (G14C is absent from qmm_fast_only_default_part, so the
Fast3w base is env-forced; sibling-vs-sibling shares it):

    MLX_OMARCHY_MULTI_R2S16=0 MLX_OMARCHY_Q4_UPFRONT=0     MLX_OMARCHY_QMM_FAST_ONLY=1 MLX_OMARCHY_MULTI_3W_R2S4={0,1}

scripts/abba-sibling.sh  (10-pair ABBA)
scripts/default-vs-r2s4.sh (context legs)
scripts/check-qmm-multi-3w-r2s4-exact.py (24-trial bit-exact + gx)

Wheel: mlx_omarchy-0.33.0.dev202612211702+w7w.r2s4 (env-gated, never
default). Bench venv: a probe venv with the wheel installed.
