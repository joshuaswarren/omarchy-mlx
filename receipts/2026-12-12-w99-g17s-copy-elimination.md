# G17S decode: coopmat PV writes dense output views directly — CopyGeneralU128 elimination

2026-12-12 · w99 · m5pro14 (G17S, M5 Pro) · branch w99/sdpa-pv-copy-elim

## Claim

In the chunked coopmat SDPA path, the per-chunk PV result was always written
to a fresh contiguous `result_c` and then `copy_gpu_inplace(..., General)`-ed
into the strided output row view — one standalone `CopyGeneralU128` dispatch
per layer per decode token (profiled: 3467 of 5190 `CopyGeneralU128`
dispatches = 67%, tagged primitive `ScaledDotProductAttention`).

The coopmat PV shader (`matmul_coopmat.comp`) stores flat:
`output_offset + batch_index * (m*n) + row*n + col`. That addressing is
*already correct* for any destination view whose strides are packed
row-major — which is exactly what the single-chunk decode regroup produces:
`(B,KV,rep,1,D)` on a contiguous `(B,H,1,D)` output has strides
`(KV·rep·D, rep·D, D, D, 1)` = packed. `regroup_view` marks its views
`{false,false,false}` unconditionally, so eligibility is checked by walking
the strides, not by `.flags()`.

When the packed check holds, the PV matmul now dispatches into `out_c`
(the view of `out`) directly; `result_c` and the copy are skipped.
Strided destinations (chunked prefill row views: stride[axis-2] = L·D ≠
rows·D) keep the old `result_c` + `General` copy unchanged.

## Mechanism evidence

- Emit site: `primitives.cpp` chunked-PV block, `copy_gpu_inplace(result_c,
  out_c, ..., CopyType::General)`.
- Decode profile (B=1 pf512/gen128, diag wheel `+diag.2041b25`):
  `CopyGeneralU128` = 1228 ms GPU / 5190 dispatches (~8% GPU);
  3467 tagged `ScaledDotProductAttention`.
- Adjacency in dispatch stream: copies sit between `CastBF16F32`/
  `FastRopeNormAppleBF16` and `CopyGeneralU128`/`BinarySimpleF32` —
  the per-layer QK→softmax→PV→scatter chain.

## Verification (m5pro14, GPU-locked, interleaved ABBA)

Workload: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`, B=1, pf512/gen128,
`run_leg.py`, `flock -x /tmp/m5pro14-gpu.lock`.

| arm | gen_tps legs | mean |
|-----|--------------|------|
| base `74870f5` | 169.06, 169.26, 169.40, 169.42, 169.69, 169.33, 169.30, 169.11 | 169.3 |
| `+ce7da58` (copy elim) | 173.37, 173.13, 172.91, 172.98, 173.11, 172.95, 172.76, 172.86 | 173.0 |

- **+2.2% decode tps**; every arm leg beats every base leg.
- **sha `25db0fb3e2e040c0` identical on all 16 legs** — bit-exact.
- Wall unchanged ~1.30s (decode tps is the meaningful metric; wall is
  dominated by fixed prefill).

## Dispatch-count proof (diag arm wheel `+diag.ce7da58`)

Same leg under `MLX_OMARCHY_GPU_PROFILE`:

| | base `+diag.2041b25` | arm `+diag.ce7da58` |
|---|---|---|
| CopyGeneralU128 dispatches | 5190 | **1282 (−75%)** |
| tagged ScaledDotProductAttention | 3467 | **0** |
| tagged Reshape | 1567 | 850 |
| tagged RMSNormScaled | 72 | 288 |
| tagged GatedDeltaUpdate | 36 | 144 |

SDPA-emitted copies are fully gone; the residual `Reshape`-tagged copies are
the follow-up target (different primitive path). The arm's diag leg also
reproduced sha `25db0fb3e2e040c0`.

## Why below the 5% bar

The eliminated dispatches were ~8% of GPU kernel time but decode wall is
partially host-bound; the measured leg gain is +2.2%. Remaining
`CopyGeneralU128` emitters (follow-up targets, not fixed here):

- `Reshape` — 1567 dispatches (~30%): forced-materialization views,
  different primitive path.
- `RMSNormScaled` 72, `Concatenate` 48, `GatedDeltaUpdate` 36.
- `CastBF16F32` (1402 ms, ~9% GPU) is w85's territory (jw16).

## Safety

- Bit-exact by construction: identical kernel, identical values, identical
  destination addresses — only the scatter step is elided.
- Fallback preserved: any non-packed `out_c` (chunked prefill, strided
  parent `out`) takes the original `result_c` + copy path.
- No gate/table/env changes; affects every chip that runs this path.
