# Next >10% decode win: per-visit wave fusion (Inkling-2)

Data: `receipts/2026-12-07-inkling-decode-census` — 1,181 dispatches per
decode token, 48 layer visits, ~24.6 dispatches/visit, ~18 us per dispatch
GPU-bound on G13C. At ~18 us/dispatch, 1,181 dispatches = ~21 ms/token floor
(~47 tok/s) regardless of kernel speed. Halving dispatches (~600/token)
targets ~11 ms/token (~90 tok/s). This is a **launch-count wall**, the same
shape #1845 (MoE router) and #1936 (K/V conv fold) attack.

## What is already fused (post-#1904, per the census)

- SDPA decode is one fused kernel (+optional split-K at long ctx).
- Greedy head is one dispatch/row (`GREEDY_WORD`).
- QKVR norm + RoPE already fused (`InklingQkvrNormSg32`); #1936 folds the
  K/V short convs into it (−2 dispatches/visit once merged).
- MoE router already fused (`InklingMoeRouterFused`); #1845 makes it
  register-resident (speed, not count).
- Embedding prologue fold, residual-fold into decode QMM live at some widths.

## Remaining launch-count (per visit, post-#1936 landscape)

| dispatches/visit | kernels | fusible? |
|---:|---|---|
| 3.5 | `QmmVecQ4WordSubgroupBF16R2S8W2(+Fast)` dense Q4 projections | 2 of the 3.5 are the QKV-side and down-side GEMVs that sandwich the SDPA — hard to merge across the attention boundary; **but the 2 sibling projections on the same input (e.g. gate+up, or fused q/k/v/r projection) can become one multi-output GEMV** |
| 3.8 | `InklingMessageGatePreDown` + `InklingMessageGatePost` | `InklingMgBatchFold` already exists for the 3-pair batch; the per-pair pre/post remain 2 serial dispatches — **fold pre+post into one dispatch per pair** |
| 2 | `InklingRmsNormCastVec4Sg32BF16` input norms | fold each into the preceding projection/GEMV epilogue (same pattern as `QMM_RESIDUAL_NORM`) |
| 2 | `InklingShortConv` + `InklingDynShortConv` | #1936 takes the static K/V convs; the **dynamic** conv stays — candidate fold into the same QKVR visit |
| 2.5 | `DepthAttention*` + `DepthAttentionNorm` | fold the norm into the attention epilogue |
| 1 | `InklingRelLogitsMask2D` | fold into SDPA prologue or the rel-logits consumer |
| 3 | `PostAttnConvNorm` + `MoeRouter` + `PostMlpConvRes` | the residual/router/residual chain — `PostAttnConvNormSplitApply` → `PostMlpConvResSplitApply` are both conv-norm-residual split-apply kernels; **mergeable into a single "layer epilogue" kernel** (saves 1/visit) |
| 2 | `TakeRowVec4` + `SliceUpdatePairU128` KV bookkeeping | fold into the SDPA kernel's K/V write path |
| 2.1 | MoE expert GEMMs + combine | nvfp4/mxfp8 expert GEMMs are per-group dispatches; **multi-expert grouped dispatch** (one kernel, expert index in push constants) could take 2.1 → ~1.2/visit |

## Recommended >10% target: "layer epilogue + norms + KV bookkeeping" wave

Fuse the **post-attention epilogue chain** into one kernel per visit:

`PostAttnConvNormSplitApply` + `InklingRelLogitsMask2D` consumer-side norms +
`TakeRowVec4`/`SliceUpdatePairU128` KV writes + `PostMlpConvResSplitApply`
→ one `InklingLayerEpilogueSg32` dispatch.

Estimated: ~6-7 dispatches/visit removed of ~24.6 → **~25-28% dispatch
reduction → ~15-20% end-to-end decode gain at 18 us/dispatch** (matches the
>10% bar with margin for measurement variance).

Cheaper intermediate step if the epilogue merge proves too big for one
shader: fuse just `PostAttnConvNorm` + `PostMlpConvRes` + the KV
bookkeeping pair (4.5 → 1, ~14% dispatch reduction, ~8-10% end-to-end —
borderline; pair it with one norm fold to clear the bar).

## Exact kernel/file targets

- New shader: `overlay/mlx/backend/omarchy/shaders/inkling_layer_epilogue_sg32.comp`
  (subgroup-32, bf16, modeled on `inkling_post_attn_conv_norm` +
  `inkling_post_mlp_conv_res` + `take_row`/`slice_update` sources).
- Primitive: `fast::InklingLayerEpilogue` in
  `overlay/mlx/backend/omarchy/primitives.cpp` (next to
  `InklingPostAttnConvNormSplitApply`, ~line 33500s region).
- Fold planner: `fused_chain.cpp` alongside `InklingMgBatchFold` /
  `RopeNormFold` (~line 786+); admission gated on subgroup-32 + bf16 +
  head_dim/stride predicates matching the existing split-apply arms.
- Flag: `MLX_OMARCHY_LAYER_EPILOGUE` (default on where admitted, `0` opt-out
  — same gating rule as the Dec-2 pattern), row in `docs/kernel-flags.md`.
- Unit tests: `overlay/tests/omarchy/test_inkling_epilogue.cpp` — 0-ULP
  bit-identical vs the unfused three-kernel sequence (the standard
  `test_sdpa_split.cpp` block-18 pattern); tape-level dispatch-count test
  asserting 1 dispatch vs 3-4; Python tape test in `tests/` mirroring
  `test_mlx_lm_inkling2_kv_conv_norm.py`.
- ABBA: matched `MLX_OMARCHY_LAYER_EPILOGUE=0/1` interleaved 5-pair run on
  the lab GPU, `MLX_OMARCHY_TRACE_DISPATCH=1` proving both arms route
  differently, greedy digest identical.

## Risks / notes

- The split-apply kernels write residual halves consumed by the next
  dispatch — the epilogue merge must keep identical write order and
  bit-level association; plan 0-ULP only on the same shape set the
  split-apply arms already cover, fallback otherwise.
- Census caveat: counts are at `2f08f3866` (#1904); #1845/#1936 change
  kernel identity not counts for this model. Re-run `census.py` on the
  implementation head before claiming the final number.
- Per-dispatch 18 us is the G13C figure; the G17C (M5 Max) gap is
  per-dispatch cost, not count — wave fusion helps both.
