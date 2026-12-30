# G17C (M5 Max) hybrid QMM row-count selector — NAX min-M 16 -> 9 (w70)

Workbook #136 / Joshua #14830. Phase-aware dispatch for the dense affine
QMM path: simdgroup batch kernels own the decode/verify band M<=8, the
NAX 64x64 coopmat tile now takes M>=9 (was >=16). Sources:
`overlay/mlx/backend/omarchy/device.h` (`qmm_prefill_nax_min_m_part`,
`qmm_prefill_nax_min_m_requested`, env `MLX_OMARCHY_QMM_NAX_MIN_M`),
`overlay/mlx/backend/omarchy/primitives.cpp` (both affine NAX gates,
bf16 + f16). Wheel under test:
mlx_omarchy-0.33.0.dev202612210520+1e405cff4 (+ patch) on the live M5
Max host; harness `w70_nax_*_bench.py` (palindromic ABBA, 3 reps x
40 iters per cell, quantized_matmul q4 g64 transposed).

## Crossover ABBA (bf16 out, forced-NAX arm = old env=1 semantics, floor 8)

Median per-cell ms; ratio = nax_forced / default (<1 = NAX faster).

| shape (K x N) | m=8 | m=9 | m=10 | m=12 | m=14 | m=15 | m=16 |
|---|---|---|---|---|---|---|---|
| 2304 x 8600 | 1.00 | 0.675 | 0.680 | 0.687 | 0.695 | 0.664 | 1.00 |
| 3072 x 2304 | 1.01 | 0.865 | 0.870 | 0.857 | 0.844 | 0.851 | 1.00 |
| 2304 x 6144 | 1.13 | 0.895 | 0.858 | 0.854 |  —   | 0.824 | 1.00 |
| 6144 x 2304 | 1.04 | 0.793 | 0.799 | 0.802 |  —   | 0.792 | 0.98 |

NAX wins every cell M=9..15 on all four projections (10..36%); M=8 is a
wash or loss (simdgroup batch-8 keeps it). The f16-out affine arm shows
the same crossover (ratios 0.68..0.72 at M=9..12 on the live selector).

## M16 verify tile (`MLX_OMARCHY_QMM_NAX_VERIFY`) — stays opt-in

Same ABBA protocol, arm `QMM_NAX_VERIFY=1` (min_m=5, window <=32) vs
unset on the pre-change wheel: the M16 tile loses across its whole
window — +21..104% slower than the simdgroup band at M=5..8 and
+46..83% slower than the NaxBF16 64x64 tile at M=16..32. The gate's
comment now records the verdict; default stays 0 (off).

## mxfp4 (fp-mode) — left at 16 (mixed)

Forced `MLX_OMARCHY_QMM_FP_NAX_BF16=1` at M=9..15: loses 6..13% at
K=N=2304, wins 42..46% at K=2304 N=8600. Mixed = no default change; a
shape-aware fp gate is follow-up work, not this PR.

## Post-change live checks (wheel +patch, flock /tmp/m5-gpu.lock)

Selector live: `MLX_OMARCHY_QMM_NAX_MIN_M` unset vs =16 (control arm =
old floor), palindromic legs, same shapes.

- bf16: floor9 wins M=9..15 on all 4 shapes (ratio 0.57..0.92); M=5,8,16
  unchanged (same kernels, ratio ~1.0 within noise).
- f16: floor9 wins 28..31% at M=9..12 (N=8600, N=2304 cells).
- Parity vs float64 host reference: the NAX tile's max_abs error is
  lower than the generic tile's on every changed cell (e.g. 3.99 vs
  5.72..6.14 on 2304x8600); M<=8 and M>=16 bit-exact between arms
  (identical kernels).
- Helper pin on device: qmm_prefill_nax_min_m_part G17C->9,
  G13C/GFX1201/RTX-5060Ti->16; `MLX_OMARCHY_QMM_NAX_MIN_M=16` restores
  the old floor (compile+run smoke, PASS).

## End-to-end (Inkling-2-Mini-4bit, --mtp, greedy, tokens=128)

3 ABBA cycles, arm A = unset (floor 9), arm B = `MLX_OMARCHY_QMM_NAX_MIN_M=16`:

- ids_sha256_16 = `91e03feff5eaac7d` on all 12 legs (0-ULP greedy
  token parity across the changed band).
- decode_tps medians ~75.4 both arms (wash — this model's verify band
  is M<=8; the M=9..15 band serves chunked-prefill boundaries and
  batch>1 decode, measured at op level above).
- prefill_tps ~105 ppts both arms.

Note: `MLX_OMARCHY_QMM_NAX_BF16=0` is a different, broader control — it
pulls the NAX tile at every M including prefill, so its e2e numerics
diverge by design; `MLX_OMARCHY_QMM_NAX_MIN_M=16` is the exact
pre-change control arm.
