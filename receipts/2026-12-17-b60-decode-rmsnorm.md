# Arc Pro B60 (BMG G21) decode: lower-barrier register-cached bf16 RMSNorm at decode rows — bit-identical, -1.5% decode; not shipped (receipts-only)

Question: decode runs 65 standalone `FastRmsNormBF16` dispatches per token (D = 4096, one row, 25.9 us each in
the diagnostics profile, about 1.6 ms of a 22.6 ms token). The kernel is `fast_norm.comp`'s 256-thread shared
memory tree: ten barriers and a second global read of the row. Does a kernel with the same element-to-thread map
and tree but fewer barriers and no second read run faster?

## The kernel measured (`fast_rms_norm_bf16_dec.comp.txt`; not built into the repo)

Same strided partial sums (thread t sums elements t, t+256, ... in increasing order) and the same association
of the 256 partial sums, so the output is bit-identical by construction: the row stays in registers for the apply
pass (4096 elements per row), strides 128 and 64 run through shared memory, the stride-32 step leaves 32 values in
subgroup 0, and strides 16..1 run as `subgroupShuffleXor` (floating-point addition is commutative, so the pairing
is the scalar tree's): three barriers instead of ten. Admitted for rows <= 8 on Intel parts.

## Result

- Bits (`check_rmsnorm_bits.py`): 37 cases (widths 256 to 8192 including 4100 and 1000, rows 1 to 8, unit, wide
  and tiny inputs, a mixed large/tiny row), output hashes identical between the new kernel and the scalar kernel
  (`MLX_OMARCHY_NORM_BF16_DEC=0`).
- Decode (`bench_decode.py`, Qwen3.8-9B-4Bit, raw 10-token prompt, 128 greedy tokens, `ids_sha256_16 =
  1aef75fdc20bedc6` on every run), two interleaved pairs, scalar kernel then new kernel, tok/s: 44.24 -> 43.66 and
  44.32 -> 43.59: **-1.3% and -1.6%**. Not run through the full ABBA because the direction was clear and below
  the gate in both pairs.

## Why

A one-row, one-workgroup dispatch on this part is bound by its dispatch and memory-latency floor (a trivial
`BinaryVecBF16` of the same row is 16 us), not by the barriers; the shuffle steps and the register cache add work
to the critical path without removing a dependent memory round trip. Same conclusion as the fused residual
Add + RMSNorm measurement (receipts/2026-12-17-b60-decode-addnorm.md): decode small kernels sit on the dispatch
floor, and the Q4 GEMV is at its row-count bound (receipts/2026-12-16-vibe-b60-p0-walltime-breakdown.md).

## Files

`check_rmsnorm_bits.py`, `fast_rms_norm_bf16_dec.comp.txt` (the measured kernel).
