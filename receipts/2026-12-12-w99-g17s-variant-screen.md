# w99: G17S (m5pro14) decode variant screen — all env-armable alternates falsified

## Claim

After the batched bf16w admission (receipts/2026-12-12-w99-g17s-bf16w-batch4.md),
G17S has no remaining env-armable >2% decode/prefill lever: every
unadmitted alternate for its top kernels measured flat. The routing
defaults on G17S are already the measured-best variants.

## Profile (diag wheel +diag.2041b25, SiddhJagani/Qwen3.8-2B-mlx-4Bit, B=1 pf512/gen128)

| kernel | GPU ms | dispatches | share |
|---|---|---|---|
| QmmVecQ4MultiSubgroupBF16R2S16 | 3150.6 | 12383 | 20.5% |
| QmmVecQ4ResNormBF16 | 2696.1 | 10835 | 17.5% |
| CastBF16F32 | 1402.4 | 4937 | 9.1% |
| CopyGeneralU128 | 1228.0 | 5190 | 8.0% |
| GatedDeltaDecodeConvNormBF16Sg32 | 1173.4 | 4644 | 7.6% |
| MatmulF32 | 772.5 | 3094 | 5.0% |

Note G17S runs the *generic* resnorm (no Vec4 suffix) and R2S16 multi —
different variants than G13G/G16G.

## Screen — release wheel +2041b25, warm interleaved ABBA, pf512, sha `87c61121d72f46e8`/`8d2b27ea0f618922` identical on every leg

| arm | legs | delta vs base | verdict |
|---|---|---|---|
| RESNORM_VEC4=1 (gen64) | 4 | +1.35% | marginal |
| RESNORM_VEC4=1 (gen128, 8 legs) | 8 | +0.88% | marginal, arm-min 1.12 vs base-max 1.13 — not admission grade |
| MULTI_R2S32 | 4 | -0.04% | flat |
| MULTI_3M_R2S32 | 4 | -0.04% | flat |
| MULTI_3W_R2S19 | 4 | -0.04% | flat |
| MULTI_4M_R2S15 | 4 | -0.04% | flat |
| RESNORM_R2S32 | 4 | -0.04% | flat |
| RESNORM_SPEC | 4 | -0.04% | flat |
| SWIGLU_R2S32 | 4 | -0.04% | flat |
| GDN_SG32_FAST=1 (gen128) | 4 | 0.00% | flat |
| GDN_DVSPLIT=1 (gen128) | 4 | 0.00% | flat |
| LM_R2S16_MIDSB=1 (gen128) | 4 | +0.22% | noise |
| LM_R2S32=1 (gen128) | 4 | +0.44% | noise |

112 legs total across three sweeps. Greedy-word on G17S was already
verified and admitted by this lane (+11.38%,
receipts/2026-12-12-w99-g17s-greedy-word.md).

## Structural candidates for a future lane

- **CastBF16F32 + CopyGeneralU128 (~17%)**: ~38-40 dispatches each per
  generated token — a per-token bf16->f32 cast + u128 copy chain (GDN
  f32 state math). Fusing the cast into producers or the copy into
  consumers is kernel-level work, not routing.
- **QmmVecQ4ResNormBF16 generic (17.5%)**: the Vec4 kernel exists but
  isn't admitted on G17S; measured +0.88% at gen128 — below the >=3%
  bar. A tighter vec4 variant or a fused-resnorm epilogue could change
  that.
