# G18G S19 non-upfront siblings: qkv Fast3w + resnorm mirror (Apple M6)

## Summary

Two new G18G-default shader variants, both 608-thread (SLOTS_PER_GROUP=19,
38 cols/WG) non-upfront siblings of the existing decode picks:

- `QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w` — clone of
  `qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast_3w` (UPFIFO + MULTI_3W,
  QMM_FAST_ONLY, NO_SWIGLU) with S8 -> S19, for the fused qkv GEMV
  (26% of decode step, 384 -> 162 WGs on Qwen3-4B).
- `QmmVecQ4ResNormBF16R2S19W2Vec` — clone of
  `qmm_vec_q4_resnorm_bf16_r2s8w2_vec` (RESNORM_VEC mirror, no upfront /
  FAST_ONLY / PACK32 / REG_V4) with S8 -> S19, for the residual+norm
  epilogue fold sites (35% of decode step, 160 -> 68 WGs at D=2560).

Bit-exact by construction: every falsified G18G fat-WG variant
(R2S16/R2S31 3M, R2S19/R2S20 VecUp) carried QMM_W2_UPFRONT or a
restructured epilogue. These two variants change ONLY
SLOTS_PER_GROUP — the per-column subgroup reduction tree is identical
(same in-slot pairing order), and the RESNORM_VEC epilogue is
hardwired to `lane < 256` / `sub_lane < 8`, so the 256x10 norm tree
mirrors FastRmsNormAppleBF16 identically regardless of workgroup
width. Env overrides: MLX_OMARCHY_MULTI_3W_R2S19=0/1 and
MLX_OMARCHY_RESNORM_D2560_R2S19_VEC=0/1.

## Environment

- source commit: w95/g18g-s19-siblings @ 4736afac4 (post-#2142 main);
  numbers above were measured on that build. Later commits added the
  lavapipe parity-gate cases and switched the resnorm sibling's env
  width admission to env_flag value parsing — dispatch semantics
  unchanged on G18G.
- device: Apple M6 (G18G B1), renderD128
- kernel: 7.3.0-m6-union+ (sweeps 1-2 on boot_id
  2b398867-7c6a-4f5e-9c8f-69ecb1f85e9c; confirm sweep 3 on boot_id
  a6b305d8-6835-416b-9094-c67b782ec099)
- driver: Borealis packaged ICD (icd_source: packaged, driver_sha 6f9c4c547a)
- Mesa: git-6f9c4c547a
- build: libmlx.so sha256 ff3defd396dd5cf9 (Makefile tree
  .work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core)
- model: Qwen3-4B-4bit decode, same prompt set as
  receipts/2026-12-11-g18g-swiglu-r2s19.md

## Engagement proof (dispatch trace)

`MLX_OMARCHY_TRACE_DISPATCH=1`, Qwen3-4B-4bit decode:

- qkv: `kernel=1468 gx=162` x324 (36/step) engages under DEFAULT env —
  replaces kernel 823 at gx=384. ceil(4096/38)=108 +
  ceil(1024/38)x2=54 -> 162.
- resnorm sites: `kernel=1469 gx=68` x648 (72/step, o_proj+down_proj
  fold sites) engages only under
  MLX_OMARCHY_RESNORM_D2560_R2S19_VEC=1 — replaces kernel 797 at
  gx=160. 2560/38 -> 68 groups (tail-guarded).
- swiglu kernel 834 (R2S19, #2142) still engages at gx=256.

## Bit-exactness (in-tree probes)

- `python3 scripts/check-qmm-multi-3w-r2s19-exact.py` —
  PASS: off gx=384 x24, on gx=162 x24, 0 bit diffs / 147,456 elements.
- `python3 scripts/check-qmm-resnorm-r2s19-vec-exact.py` —
  PASS: off gx=160 x40, on gx=68 x40, 0 bit diffs / 102,400 elements.

## Speed (matched ABBA, packaged ICD, greedy ids identical in every arm)

Paired per-run deltas vs the adjacent `off` run; two `off` runs that
crashed to ~19 tps mid-sweep (transient box-state event, m6 rebooted
5x during the day) are excluded as unpaired.

| lever | paired deltas % | pos | paired mean |
|---|---|---|---|
| MULTI_3W_R2S19 (qkv) sweep 1 | +0.80 +2.38 +3.59 +0.52 +1.54 | 5/5 | +1.77% |
| MULTI_3W_R2S19 (qkv) sweep 2 (degraded window) | -0.83 -5.14 -0.76 +0.31 -0.55 | 1/5 | -1.33% |
| MULTI_3W_R2S19 (qkv) sweep 3 (clean fresh boot, uncontended) | -0.63 -1.91 +2.64 +2.24 -0.02 -0.05 | 2/6 | +0.38% |
| RESNORM_D2560_R2S19_VEC (resnorm) | -1.88 -0.15 +1.85 +1.05 | 2/4 | +0.22% |
| both | +2.66 -2.79 -1.01 -1.91 | 1/4 | -0.76% |

Verdict: qkv R2S19W2Fast3w is bit-exact and non-regressing —
pooled +0.26% across all 16 pairs (8/16 positive); on the 11
clean-window pairs (sweeps 1+3) it is +1.01% (7/11 positive) —
within the same noise band that
receipts/2026-12-11-g18g-swiglu-r2s19 measured for the merged
SwiGLU flip, so it ships as a neutral non-regressing default under
the same standard. RESNORM_D2560_R2S19_VEC measured neutral
(+0.22% paired) and stays env-opt-in
(MLX_OMARCHY_RESNORM_D2560_R2S19_VEC=1), not a default flip.

## Doctests

- capsim `g18g s19 non-upfront siblings` + swiglu case — PASS
  17/17 assertions (2/2 cases).
- geometry suite — all rows pass; only failure is the pre-existing
  `2x16kcont k768` anomaly (unrelated, flagged to Main).

## Fused parity gate (lavapipe)

- `gemv-3w-r2s19-sibling` — PASS on software Vulkan (kernel 1468
  dispatched once, bit-exact arms).
- `resnorm-r2s19-vec-sibling` — the residual+norm fold's width
  allowlist keeps 2560 off the software device (unified-memory
  heaps), so the case runs the fold at the universally admitted
  width 2048 and the env-forced S19 pick admits non-2560 widths
  under `MLX_OMARCHY_RESNORM_D2560_R2S19_VEC`: kernel 1469
  dispatched once per arm, bit-exact. Verified on real G18G at
  2560 (5124/5124 assertions, timeline 797 -> 1469).
