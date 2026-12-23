# G13G B=4 decode: 1.65x scaling root cause — fused epilogues drop at batch>1

Lane w7W, jwm1 (13-inch M1, G13G Borealis, Linux aarch64), 2026-12-12.
Instrument: +diag.ed606a4 wheel libmlx (MLX_OMARCHY_GPU_PROFILING), Qwen3.8-2B-mlx-4Bit,
run_batch_leg.py (mlx_lm.batch_generate), greedy, profiles at pb4-g13g.jsonl / pb1-g13g.jsonl on jwm1.

## GPU-time census (kernel-name resolution via wheel's baked enum table)

B=4 pf512/gen32, 14818 dispatches, 86.5s GPU-sum:
- QmmVecQ4Batch4W2InlineS8BF16  38.5%  6171d  gx<=256 gy=1
- CopyGeneralU128               16.0%  2565d
- FastAddRmsNormAppleBF16        9.8%  1584d  (B=1: zero — fused into QmmVecQ4ResNormVec4)
- SwigluBF16                     5.0%   815d  (B=1: fused into QmmVecQ4Swiglu)
- GdnConvDecode+FastNormGated+GatedDeltaDecodePfWide  11.2%  1800d (B=1: 2 fused GDN kernels)
- CastBF16F32                    3.1%   206d
- QmmPrefillCoopmatSG8..ShiftM   2.6%   145d  gy=1 — no batch gy-fold on G13G (confirms #2263 out-of-scope)
- FastRopeNormAppleBF16          2.5%   407d

B=1 pf512/gen32, 6209 dispatches, 25.7s GPU-sum: resnorm/swiglu/copies ≈ 0 standalone
(all fused into QmmVecQ4ResNormVec4Fast / MultiSubgroupUpfrontFast / SwigluR1S8W2Fast).

## Mechanism

batch_generate emits x = [B,1,K]: batch in axis 0, shape(-2)==1. The fused-chain
group planner's multi-row route (token_route, primitives.cpp ~17476) requires
x.shape(-2) > 1 (rows 2..8, resnorm epilogue at rows<=4 via
QmmVecQ4MultiToken4ResNormSubgroupBF16) — so batched calls take the plain
batched-QMM dispatch (primitives.cpp ~15430): batch=4 → QmmVecQ4Batch4W2InlineS8BF16
with zero epilogue support. Result: ~45% of B=4 GPU time is standalone ops that
B=1 fuses into GEMV epilogues, +~100 dispatches/step of barrier overhead.
Per-step wall grows 2.4x vs B=1 → aggregate scaling caps at 1.65x.

## Env arms — falsified (kernel-ID verified no-fire)

QMV_BATCH8 / BATCH8_WIDE / R4 / S8, MULTI_4M_R2S15 / MULTI_3M_R2S31 / MULTI_R2S16,
QMM_VEC_TOKEN_MULTI=1, QMM_VEC_TOKEN_FOLD=1 — identical dispatch census
(kernel 1076/1128 unchanged), wall 36.4-37.2 agg tps, sha 4d003989 everywhere.
No env-selectable variant exists on this dispatch path.

## Fix pointer

(a) Fold batched shared-weight x ([B,1,K], broadcast weight) into the token
    column (rows=B) in the group planner → resnorm/swiglu epilogues attach,
    ~75 fewer dispatches/step; or (b) QmmVecQ4Batch4*ResNorm epilogue variants
    on the existing resnorm_ticket machinery. Estimated +5-15% B=4 wall.

## Side validation

#2260 (G13G fence cap 64->512): CONFIRMED via stream_generate abba.py —
pf 271->522 tps ctx512 (+92%), 272->524 ctx2048 (+93%), ids bit-identical.
batch_generate bypasses _omarchy_prefill_step entirely (explicit 512 step).
