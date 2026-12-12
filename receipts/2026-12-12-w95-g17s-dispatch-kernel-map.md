# w95: G17S dispatch trace — kernel 1150 is the coopmat QMM prefill GEMM, not a sort

## Claim

`MLX_OMARCHY_TRACE_DISPATCH=1` lines reading
`DISPATCH kernel=1150 count=...` on wheel
`mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5` name
`ComputeKernel::QmmPrefillCoopmatBF16Xbf16FullN` — the shipped 32-row
coopmat QMM prefill GEMM — not `ArgSortRadixWideBF16`. Kernel enum
ordinals shift between commits; a kernel id from a trace must be
mapped at the *wheel's* source commit, never at the worktree's.

An earlier read of the same trace against a worktree
`compute.h` (kernel 1150 = `ArgSortRadixWideBF16` there) produced a
"~1,160 radix argsorts per pf512 inside omarchy lowering" report.
That is falsified: the dispatches are legitimate one-per-QMM coopmat
prefill GEMMs, and the per-token dispatch density is the normal
32-row tile grid, not redundant work.

## Evidence

- Kernel-id map at wheel commit `51ee0bd3c5`
  (`git show 51ee0bd3c5:overlay/mlx/backend/omarchy/compute.h`):
  `1150 = QmmPrefillCoopmatBF16Xbf16FullN`,
  `508 = FastRmsNormAppleBF16`, `724 = GatherDequantBF16`.
- Layer bisect on m5pro14 (G17S B1, Borealis 78d870ebcc, wheel
  `+51ee0bd3c5`), `MLX_OMARCHY_TRACE_DISPATCH=1`,
  `SiddhJagani/Qwen3.8-2B-mlx-4Bit`, x[1,64,2048]:
  - one `linear_attn` (GatedDeltaNet) layer → 3× kernel=1150
    (counts 393216 = 64×6144 qkv-proj out, 131072 = 64×2048 twice)
  - one full-attention layer → 6× kernel=1150 (self_attn qkv/o +
    mlp gate_up/down projections)
  - bare `mx.quantized_matmul(x, qw4g64, transpose=True)` → exactly
    1× kernel=1150, `count=393216` = m×n output elements
  - dense `mx.matmul` on the same shapes → **zero** kernel=1150
    (the unquantized route dispatches different kernels)
- `mx.exporter` dot dump of the `quantized_matmul` graph: a single
  `QuantizedMatmul` node — no ArgSort/ArgPartition op exists in the
  eval graph.
- pf64 forward emits 145 kernel=1150 dispatches ≈ 24 layers × ~6
  QMMs each; pf512 emits ~1,976 ≈ the same QMMs × larger m-group
  grids at the 32-row tile. Linear in prompt length, gen-invariant.

## Why the surface is already exhausted on G17S

`qmm_coopmat_rows128_requested`, `qmm_coopmat_rows64_requested` and
`qmm_coopmat_sg4_requested` all exclude G17S by measured exclusion
(`receipts/2026-12-11-w80-g17s-qmm-prefill-rows.md`: 128-row SG8 K64
lost 5.2% pf512 on Qwen3-4B-4bit and 5.8% on Qwen3.8-2B-4bit,
ids identical). The remaining G17S dispatch bulk is ~450 small
elementwise dispatches per generated token (CastBF16F32 ~55,
UnaryVecBF16 ~67) — fusion territory, but w7X Round 5 found the
env-lever surface flat (all ±0.15%).

## Pitfall to record

When mapping `[rtmod] DISPATCH kernel=<id>` to a `ComputeKernel`
name, resolve the enum at the commit the loaded wheel stamps
(`scripts/mlx_provenance.py` / the version suffix `+<short7>`), not
at the current worktree HEAD. New kernels are appended before
`Count`, so any enum insertion renumbers every later id.
