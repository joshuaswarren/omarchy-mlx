# w85 structural profile — Inkling-2-Mini decode on G13C (M1 Max): the cast wall

Date: 2026-12-12 01:30-02:20 CST. Owner: omp-lab-local:w85. Box: jw16 M1 Max under `/tmp/m1-gpu.lock` (w7z-5060 held the separate 5060 Ti lock — zero device overlap). Wheel: `0.32.4.dev202612120633+diag.ea2d663be` (FusedChain present, EAGER_CHAIN default-on).

## Measurement (`MLX_OMARCHY_GPU_PROFILE`, decode window, warm)

- **~5,021 dispatches + ~190 submissions per token** (vs ~961 dispatches on G16C — G13C has no coopmat, so Inkling's fused routes compose out).
- Dispatch-time share: `ElementwiseF32` 48%, `CastBoolF32` 43% (~776 calls/tok), remainder small.
- `EAGER_CHAIN` (#2206) is already folding: OFF → ~7,052 dispatches/tok, ON → ~5,021 (**−29%**). Residual is *not* chain-miss; it's the ops the chain cannot span.

## Why the chain stalls

`fused_chain.cpp` chain steps require `x.dtype() == x.inputs()[0].dtype()` (line ~1947): dtype-changing ops terminate a chain. Inkling's layers are saturated with `astype(f32) → math → astype(dtype)` sandwiches (norms, gated GLU, router weights, mask materialization), plus `CastBoolF32` from mask/select lowering. Each cast splits elementwise runs into separate dispatches and each cast is itself a dispatch.

- `CastBoolF32` size histogram: ~115 calls/tok are **n=0 dead casts** (zero-element) — pure dispatch waste.
- The remaining ~660/tok are real bool→f32 mask materializations (`mx.where(visible, bias, -inf)` family, layers.py:313/826/856, conv_mask:138) interleaved with `ElementwiseF32` — adjacent-pair analysis shows CastBool↔CastBool and Elementwise↔CastBool sandwiching.

## Levers, ranked by expected collapse

1. **Cast-edge folding in FusedChain** — leaf-load cast (read bf16/bool, compute f32) and store-edge cast (write bf16) as chain endpoints, not anchors. Targets the ~46/layer ElementwiseF32 runs + their cast bookends. Needs shader leaf-mode extension + planner rule; bit-exactness natural (cast is a pure bit/rounding op at the boundary).
2. **Dead-op elision**: zero-element casts (and any zero-element elementwise) can skip dispatch entirely. ~115/tok, trivial.
3. **Message-gate/mask fused shader** (bigger): collapse `Compare→CastBool→where/mul` into one mask-apply kernel — the 776/tok CastBoolF32 family.

## Arms falsified on G13C this round (4-pair ABBA, ids_sha matched 16/16)

| arm | delta | verdict |
|-----|-------|---------|
| `MLX_OMARCHY_GATHER_QMM_FP4_W2=1` | +0.24% | flat — G13G's +7–48% doesn't transfer to 32-core G13C |
| `MLX_OMARCHY_MG_PREDOWN=pair` | −30.4% | regression — stays G13G-only (matches documented G17C −27%) |

Traces: jw16 `~/scratch/w85-jw16/` (ink-gpu.ndjson, ink-nochain.ndjson, abba2.sh).
