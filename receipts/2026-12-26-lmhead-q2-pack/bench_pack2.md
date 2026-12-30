# lmhead_q2_pack vectorization — ABBA receipt

`scripts/lmhead_q2_pack.py`: the repack tool that turns a quantized MLX
lm_head into the `lmhead_q2_screen` 2-bit layout (the shader's input
format). `pack2` ran a V×G×**128 per-code Python inner loop** — O(V·K)
scalar ops: ~622M iterations on a real 151936×4096 head. `dequant_affine`
and `dequant2` ran per-column loops over K.

## Change

- `pack2`: one vector op per step, row-chunked (~256k-lane intermediates
  stay cache-resident; each 128-code block is independent so the split
  cannot change the math). F64 max→/1.5→f32-cast keeps the exact scale
  rounding; dead blocks (s32 == 0, incl. underflowed scales) divide by a
  stand-in 1.0 and are masked to zero codes — the reference `continue`.
  `blocks / float(s32)` division, rint, clip and the 16-codes-per-word OR
  are element-for-element the scalar loop's ops.
- `dequant_affine` / `dequant2`: the same lane-unpack broadcast
  (`codes[:, :, None] >> shifts & mask`), row-chunked, then fused
  per-element dequant — bit-identical to the per-column loops.
- `_pack2_ref` / `_dequant_affine_ref` / `_dequant2_ref` keep the scalar
  loops as the ABBA legacy arm and the parity oracle; `self_test()` now
  also asserts bit-identical ref parity.

## Bench (Jarvis 6-core, `bench_pack2.py`)

V=8192, K=4096 (33.5M code elements), bit-parity asserted every rep,
ABBA-ordered, median of 3:

| path           | ref        | vector    | speedup   |
|----------------|------------|-----------|-----------|
| pack2          | 23478.5 ms | 2813.8 ms | **8.34x** |
| dequant_affine |  1076.6 ms |  865.4 ms | 1.24x     |
| dequant2       |  1900.9 ms | 1647.6 ms | 1.15x     |

The dequant arms are output-write-bandwidth bound (134-268 MB result
arrays), so their wins are modest; the pack2 repack loop — what the CLI
actually runs — is the target win.
