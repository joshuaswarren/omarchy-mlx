# w8Y: K-split two-pass EXL3 GEMV — RDNA4 grid-starvation fix (env-gated)

## Claim

`fast::exl3_gemv_mr` (merged #2283) is grid-starved on wide-CU parts:
one workgroup per 128-output block gives only `out_f/128` = 32
workgroups at out_f=4096 — half of the RX 9070 (GFX1201, 64 CUs) —
and each WG walks the K dimension serially.

`MLX_OMARCHY_EXL3_MR_KSPLIT=N` splits the trellis walk along K into
`in_split = min(N, in_blocks)` parallel partial sums (grid.y = split
index) plus a small reduce pass that reassembles them in split order —
the same ascending-k f32 accumulation order — then runs the same
post-Hadamard + svh epilogue. Unset or 1 keeps the single-pass kernel.

Measured on a 14-inch M2 Max + RX 9070 eGPU (Mesa/radv, amdgpu bound): **~2.05x
faster than the already-fused kernel** at split=32, ~22.6-22.9x vs
the decomposed path. Parity vs the double-precision host reference
improves to max_rel ~3e-8 (vs ~6e-8 single-pass) — smaller partials
accumulate less rounding drift.

## Numbers

Shape: in_f=4096, out_f=4096, bits=4, window=15 (trellis 8.4 MB u16).
4 row counts x (10-iter warmup + 1600 timed iters), wall around
`eval()` on the GPU stream, clean GPU (keepwarm paused). Same harness
as the 5060 Ti receipt, same trellis/inputs seed.

| split | rows=1 us | rows=2 us | rows=3 us | rows=4 us | vs split=1 |
|-------|-----------|-----------|-----------|-----------|------------|
| 1     | 794.9     | 816.8     | 836.6     | 845.5     | 1.00x      |
| 4     | 484.1     | ~         | ~         | 498.0     | ~1.7x      |
| 8     | 420.3     | ~         | ~         | 431.1     | ~1.9x      |
| 16    | 402.2     | ~         | ~         | 417.5     | ~2.0x      |
| 32    | 393.2     | 391.6     | 397.3     | 398.7     | ~2.05x     |

Decomp side at the same shape: ~8.98 ms/call (split=32 leg measured
8978.7-8992.4 us). Speedup vs decomp at split=32: 22.3-22.9x (vs
10.6-11.2x at split=1).

Why splits help: split=N launches `out_f/128 * min(N, in_blocks)`
workgroups. At 4096x4096 (in_blocks=32): split=32 -> 1024 WGs, each
walking one in-block — fully parallel across all 64 CUs. Returns
diminish above ~16 (FWHT staging + tail bounds the floor).

Correctness (same build, same session; vs sum |terms| double ref):

```
KSPLIT=1:  rows 1-4 max_rel = 5.4-6.4e-08
KSPLIT=4:  rows 1-4 max_rel = 3.8-4.0e-08
KSPLIT=8:  rows 1-4 max_rel = 3.1-3.6e-08
KSPLIT=32: rows 1-4 max_rel = 3.0-3.4e-08
```

doctest `omarchy_exl3_decode_tests` green under KSPLIT=2 (in_blocks=2
test shape) and KSPLIT=1.

## Caveats / scope

- Env-gated, default unchanged: unset/1 dispatches the single-pass
  kernel byte-identically to merged #2283. Auto-enable criteria left
  for review (plausible heuristic: in_blocks >= 16 && out_f/128 < CU
  count).
- Reduce pass adds a second dispatch + a scratch buffer
  (rows x in_split x out_f f32); encoder auto-records a dispatch
  barrier between them.
- Bit-parity statement: outputs differ from single-pass in LSBs
  (re-grouped f32 summation) but sit tighter to the double-precision
  contract than the single-pass path. RADV-exercised only; other
  vendors untested.
- Numbers were taken per-arm on a clean GPU (4 row-counts each =
  4 repeated measurements per arm), not a strict round-robin ABBA.
  Arms were separated by ~2x; keepwarm loop paused for all legs.
