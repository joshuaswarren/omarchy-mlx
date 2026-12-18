# M2 Max (G14C) decode: env-variant sweep measured and not shipped

Receipts-only. Nothing here changes code. Continues the G14C lever hunt whose
positive result shipped as `MLX_OMARCHY_COMPUTE_BARRIER` default-ON
(receipts/2026-12-18-g14c-compute-barrier/, PR #2595). Every arm below ran on
the M2 Max (G14C, Asahi Vulkan) with the `r29-cand` wheel built from `c61f132b`,
the same decode harness as that receipt: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
(snapshot `0867d98b`), raw prompt "What is the capital of France?", greedy 32
tokens, `flock -w 600` on the GPU lock, `MLX_DISABLE_COMPILE=1`. Every leg on
this page produced greedy `ids_sha256_16` `d2911863770a7bee` — bit-identical
token streams on all arms.

Baseline: ~162.8 tok/s decode (~6.14 ms/token, ~191 dispatches, GPU-busy ≈ wall).

## Levers

| Lever | Result | Verdict |
|---|---|---|
| `MLX_OMARCHY_MULTI_3M_R4S8=1` — 4-row/thread 3M MultiSubgroup variant | 10-pair interleaved ABBA (A1 B1 B2 A2): A median 162.9, B median 159.6 tok/s ≈ −2.0%. Engages on 162/378 Multi dispatches (the total_n=8192 / 256-WG 3M shape); per-dispatch ~59 us against ~23 us for R2S16W2. (The 5120-total_n shape does not fit the upfront gates and stays R2S16.) | loses |
| `MLX_OMARCHY_RESNORM_SPEC=0` — drops the `R2S32W2FastD2048` shape specialization to generic `R2S32W2Fast` | 3 alternating legs vs base: 160.3/163.0/163.2 against 162.9/162.6/162.7 | wash |
| `MLX_OMARCHY_RESNORM_R2S32=0` — falls back to `R2S16W2Fast` | 3 alternating legs: 162.2/161.4/162.4 against same base | wash |
| `MLX_OMARCHY_GDN_DVSPLIT=1` — 4-way Dv-split conv+norm pair (admitted on G13C/G13G/G17C only) | 3 alternating legs: 159.6/162.2/162.5 against 163.9/163.8/162.3 ≈ −1%. Matches the G16C finding (215.2 vs 218.9 on the same 2B) — the extra NormApply dispatch costs more than the occupancy recovers on this part | loses |
| `MLX_OMARCHY_GDN_SG32_FAST=0` — plain `Sg32` coalesced GDN kernel in place of `Sg32Fast` | 3 alternating legs: 160.5/159.1/159.9 ≈ −2%. Confirms the existing G14C default (+0.85% was measured for Sg32Fast on this model when admitted) | default stands |

## Notes

- The `R2S31`/`R2S32` 3M MultiSubgroup arms are unreachable on this model
  without code changes: their upfront shape gate admits only total_n=6144 and
  the 2B's 3M groups are 8192/5120.
- The 2B's GDN stack on G14C is already fully fused upstream of these knobs
  (`gdn_conv_coalesced_f32a` + `Sg32Fast` + `Pf` are all default-admitted);
  `ConvNorm` at ~18 dispatches/token is one kernel per layer, not glue.
- First-leg cold effects: pair 1 B1 in the R4S8 run reads 143.5 (wheel/kernel
  warm-up). Excluding it changes the verdict marginally (−1.7%), not the sign.
- Per the compute-barrier receipt's census, the remaining structure is ~191
  serially dependency-bound dispatches/token with QMM matvecs ≈ 93% of GPU
  time. The env-variant surface on this part is now swept: every exposed knob
  is either a wash or a loss. What is left is deeper fusion (folding the
  ~55 small-op dispatches/token into their producer kernels) and small-kernel
  ramp work — both code changes, not env picks.

Author-Model: devin/swe-2
