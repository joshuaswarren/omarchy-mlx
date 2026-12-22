# G14C multi-matvec Fast3w k-split two-pass — FALSIFIED

Lane w7W, 2026-12-22, m2-host (G14C, t6021, 94 GB). Fifth named arm of
the G14C multi sweep and the remaining named lever from the R2S4
receipt: a k-split two-stage reduction on top of R2S8W2Fast3w. Pass 1
dispatches the tile kernel with grid.y = splits (4), each split
covering a contiguous slice of the per-lane k-chain and writing f32
partials; pass 2 runs a 256-thread ascending-k reduce that folds the
partials into the bf16 output (the w8Y EXL3 ksplit contract). The arm
is env-gated (MLX_OMARCHY_MULTI_3W_KSPLIT, 0/1 off, <=64 splits) and
refuses member-store/swiglu shapes.

## Result: falsified, -2.36% sibling median (10/10 pairs)

10-pair ABBA, A = R2S8W2Fast3w single-pass, B = Fast3w ksplit-4
two-pass, both under the Fast3w-reaching env stack on the 2B
(SiddhJagani/Qwen3.8-2B-mlx-4Bit, greedy 32 tokens,
ids_sha256_16 = d2911863770a7bee identical on all 40 legs):

    A median 163.40 tok/s  B median 159.54 tok/s  delta -2.36%
    pairs B<A: 10/10

Context legs vs the shipped default (R2S16W2UpfrontFast3M): 4 pairs,
default 162.43 vs arm 158.86, -2.20% (B<A in 3/4 pairs) — consistent
with the sibling number.

## Exactness

scripts/check-qmm-multi-3w-ksplit-exact.py: 24 randomized trials of
the decode qkv pattern (N = 4096+1024+1024, K = 2560), bf16 compared
as uint16. off gx=384 gy=1 x24; on shows two dispatches — pass1
gx=384 gy=4 x24 plus reduce gx=24 gy=1 x24; elements=147456,
bit_diffs=18, max 1 bf16 ULP. The 18 diffs are the expected
regrouping: partial sums fold in a different order than the in-slot
tree, and bf16 output quantization makes order visible at 1 ULP.

## Interpretation

The arm adds parallelism the grid already had: pass 1 raises the WG
count 4x on the same 256-thread tile, but each split writes f32
partials (16 B/element vs the 2 B bf16 store) and the reduce pass is
a second dispatch + read pass over the full partials plane. On the
2B decode workload the extra memory traffic and dispatch latency cost
more than the added k-parallelism returns — and unlike EXL3 (where
w8Y's ksplit won +2.05x on grid-starved tiles), the Fast3w tile is
not grid-starved: the R2S4 receipt already showed quadruple grids
lose. With R2S19 (-1.5%), R1S8 (-1.66%), R2S4 (-1.08%) and now
ksplit-4 (-2.36%), every geometry direction around the R2S8 tile is
falsified: fewer threads, fewer rows, more columns, and more k-splits
all lose. The ~146 vs ~272 GB/s multi-vs-lm_head gap is not reachable
by dispatch geometry; remaining levers are a different access pattern
entirely or accepting the gap as a bandwidth bound of the layout.

## Reproduce

env stack (G14C is absent from qmm_fast_only_default_part, so the
Fast3w base is env-forced; sibling-vs-sibling shares it):

    MLX_OMARCHY_MULTI_R2S16=0 MLX_OMARCHY_Q4_UPFRONT=0 \
      MLX_OMARCHY_QMM_FAST_ONLY=1 MLX_OMARCHY_MULTI_3W_KSPLIT={0,4}

scripts/abba-ksplit.sh      (10-pair ABBA)
scripts/default-vs-ksplit.sh (context legs vs shipped default)
scripts/check-qmm-multi-3w-ksplit-exact.py (24-trial near-exact + gx/gy)

Wheel: mlx_omarchy-0.33.0.dev202612221217+w7w.ksplit
(sha256 59616f68..., env-gated, never default).
Commits on w7w/env-lever-probes-radv: 29288c16 code, 9c825a9fb parity
gate + doctest, fe4291881 receipt device.h re-pin, cce818e60
verify_pin digests.
