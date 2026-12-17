# Arc Pro B60 (BMG G21) decode: fused residual Add + bf16 RMSNorm at decode rows — +1.09% median, below the 1.5% gate; not shipped (receipts-only)

Question: decode runs about 64 pairs per token of `BinaryVecBF16` (residual add, 16 us) followed by
`FastRmsNormBF16` (25 us). The planner already folds Add -> RMSNorm pairs into one dispatch for prefill-sized
row counts, but no bf16 arm is admitted at decode rows (1 row). Does folding them at decode pay?

## Arms measured

Qwen3.8-9B-4Bit, Arc Pro B60, patched mlx-lm, `bench_decode.py` (raw 10-token prompt, 128 greedy tokens, EOS
suppressed), `ids_sha256_16 = 1aef75fdc20bedc6` on every run of every arm (the folds are bit-identical).

1. **Existing zero-barrier kernel force-admitted** (`MLX_OMARCHY_ADD_NORM_BF16_SG=2`,
   `fast_add_rms_norm_bf16_sg.comp`: 4 rows per 128-thread workgroup, one 32-lane subgroup per row): decode
   37.33 / 37.10 / 37.27 tok/s against 44.20 / 44.42 / 44.00 unfused (3 interleaved pairs): **-16%**. One row
   on one subgroup serialises a 4096-element row.
2. **New 256-thread-per-row kernel** (`fast_add_rms_norm_bf16_scalar.comp.txt` here: `fast_norm.comp`'s RMS
   path behind the residual add, same strided partial sums, same shared-memory tree and output expression;
   the rounded residual kept in registers up to 4096 elements per row). Admitted for rows <= 64 on Intel parts.
   Strict interleaved ABBA (`decode_abba.sh`, `decode-abba.log`; 1 warmup + B A A B x3 = 13 legs, one release
   wheel): B (composed pair, `MLX_OMARCHY_ADD_NORM_BF16_DECODE=0`) median 42.91, A (fused) median 43.37 tok/s,
   **+1.09%**, ids identical on all 12 legs, B60 on every leg. One arm B leg read 8.03 tok/s (co-tenant load on
   the host; the median is not affected). A first version without the register cache measured +0.9% and +0.6%
   (44.23 -> 44.61, 44.26 -> 44.53; two pairs).

## Why it is not worth shipping

Diagnostics-wheel profile of the fused build (not a timing claim): 8700 `FastAddRmsNormBF16Scalar` dispatches at
40.6 us mean replace 8700 `BinaryVecBF16` (15.8 us) plus 8700 `FastRmsNormBF16` (25.9 us): 41.7 us composed
against 40.6 us fused, about 1 us per pair by the profile (the ABBA reads about 4 us per pair, +0.25 ms of a
23 ms token). The single-workgroup norm is latency-bound
(one row, 10 barriers, strided 16-bit loads), so the added loads and stores of the residual cost about what the
saved dispatch did. The strided element-to-thread map is part of the bit contract (it fixes the partial-sum
order), so wide vector loads would change the output bits.

Consistent with receipts/2026-12-16-vibe-b60-p0-walltime-breakdown.md: on this part decode is at the Q4 GEMV
row-count bound and the small-kernel floor is dispatch latency, not the arithmetic of the kernels.

## Files

`decode_abba.sh` (strict decode ABBA), `decode-abba.log`, `fast_add_rms_norm_bf16_scalar.comp.txt` (the kernel
that was measured; not built into the repo).
