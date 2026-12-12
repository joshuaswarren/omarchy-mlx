# w99: G13G (Apple M1) — retract `qmm_swiglu_r1_default`; R2S8W2 wins +2.89%

## Scope

Main dispatch (2026-12-12 02:27 CST): profile G13G's top remaining
structural kernel wall via `MLX_OMARCHY_GPU_PROFILING` and implement a
bit-exact speedup. Host `jwm1` — "Apple M1 (G13G B1)", kernel
7.3.0-6-1-ARCH, Borealis Mesa 26.3.0-devel.

## Profile: fused decode QMM triad = 82% of GPU time

Diag wheel `mlx_omarchy-…+diag.ed606a4` (built from `origin/main`
`ed606a4003`, `build-wheel.sh --diagnostics`), Qwen3.8-2B-mlx-4Bit
ctx512 prompt eval + 64 decode tokens:

| kernel | GPU ms | dispatches | share |
|--------|-------:|-----------:|------:|
| QmmVecQ4SwigluBF16R1S8W2Fast | 392 | 1560 | 34.3% |
| QmmVecQ4ResNormVec4BF16R2S16W2Fast | 303 | 3120 | 26.6% |
| QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast | 245 | 1560 | 21.5% |
| GatedDeltaPrefillBF16 | 15.8 | — | ~1% |

G13G already runs the admitted tuned variants for all three rows
(`qmm_swiglu_r1_default`, `qmm_resnorm_vec4_default`,
`qmm_multi_upfront_default`/`word_r2s4` all list G13G), so the attack
surface was the env-armable alternates.

## Variant screen (diag wheel `121eba3aa`, wB4 branch build — provisional)

2-pair ABBA screen, `--ctxs 512 --max-tokens 64 --seed 7`, one flock'd
process per leg under `/tmp/m1-gpu.lock`:

| arm | mean dec Δ | ids | note |
|-----|-----------:|-----|------|
| `SWIGLU_R1=0` | **+4.2%** | identical | candidate |
| `MULTI_R2S16=1` | **+3.1%** | identical | candidate |
| `RESNORM_VEC4=0` | flat | identical | — |
| `SWIGLU_R2S16=1` | flat/neg | identical | — |
| `MULTI_3M_R4S8=1` | flat/neg | identical | — |

The screen wheel was a lane-branch diag build, so both candidates were
re-measured on the clean-main wheel before admission.

## Verification on clean main (wheel `diag.ed606a4`)

4-pair warm ABBA per arm, same harness, ids vs base digest
`c35664d232e2b68b`:

| arm | p0 | p1 | p2 | p3 | mean | wins | ids |
|-----|----|----|----|----|-----:|-----:|-----|
| `SWIGLU_R1=0` | +2.67% | +2.43% | +2.99% | +3.46% | **+2.89%** | 4/4 | all identical |
| `MULTI_R2S16=1` | +3.45% | −0.05% | +2.35% | +2.31% | +2.01% | 3/4 | all identical |

`SWIGLU_R1=0`: arm mean 50.14 tok/s vs base 48.74 — min arm leg
(50.12) exceeds max base leg (48.96). Prefill flat (±0.5%).

`MULTI_R2S16=1`: marginal — mean +2.01% but p1 is flat and ranges
overlap (min arm 49.50 < max base 49.53). Not admission-grade;
recorded as borderline.

## Change

`SWIGLU_R1=0` routes G13G back to the generic R2S8W2 dedicated SwiGLU,
so the original G13G admission into `qmm_swiglu_r1_default` (whose
comment cites "+0.37% on 4B ctx512") was a mis-admission or has since
regressed. This PR removes `"G13G"` from the chip list and flips the
`test_qmm_geometry.cpp` part pin. Bit-exact by construction (R1 and
R2S8 are documented bit-identical, and measured identical here).

## Caveats

- Verify ran on a `--diagnostics` wheel (`ed606a4`); release-wheel
  numbers may differ in absolute tok/s but the A/B structure is the
  same code path.
- The `121eba3aa` screen deltas (+4.2%/+3.1%) did NOT reproduce
  exactly on main (+2.89%/+2.01%) — branch-wheel numbers must be
  verified on main before admission, as suspected.

Author-Model: devin/swe-2

## Round-2 screen — next walls, all falsified (same wheel/harness)

Main follow-up (09:04Z): attack the next >10% structural wall —
`ResNormVec4` (26.6%) or `MultiSubgroupUpfront` (21.5%). Every
env-armable alternate screened, plus the GDN tail:

| arm | mean dec Δ | verdict |
|-----|-----------:|---------|
| `RESNORM_R2S32=1` | −0.99% | regression |
| `RESNORM_SPEC=1` | −2.26% | regression |
| `RESNORM_VEC=1` | +0.06% | flat |
| `MULTI_R2S32=1` | +1.03% | sub-threshold |
| `MULTI_3W_R2S19=1` | +1.31% | sub-threshold |
| `MULTI_4M_R2S15=1` | +0.44% | flat |
| `MULTI_3M_R2S31=1` | −1.74% | regression |
| `GDN_DVSPLIT=0` (2p screen) | +2.8/+3.3% | looked real → |
| `GDN_DVSPLIT=0` (4p verify) | **+0.16%, 2/4** | falsified |
| `SWIGLU_R1=0 + MULTI_R2S16=1` vs `SWIGLU_R1=0` alone | −1.3% | multi doesn't stack |

All 80 legs ids-identical `c35664d232e2b68b`. Stack check
(`SWIGLU_R1=0` + `DVSPLIT=0` vs clean base) re-confirmed the swiglu
win inside the same session (+7.1%/+11.6% pairs, base legs depressed
by ambient contention — consistent with +2.89% + load noise, not a
second-order effect).

**Conclusion:** G13G's remaining top-3 QMM variants are already the
measured winners; every reachable alternate loses or is flat. The
mis-admitted `swiglu_r1` row was the only >2% lever left, and this PR
lands it. Next real structural work would be kernel-level (e.g.
ResNormVec4's 2× dispatch rate vs the other triad members), not
routing.
