# Falsification sweep — G15G / G17S / G16G / G17P (lane w85, 2026-12-12)

Negative-result receipt so later lanes do not re-measure these arms.
Method: `calib/abba.py` 4-pair warm interleaved ABBA (env-forced arms vs
defaults, fresh process per leg), `MLX_OMARCHY_DEFER_TOKENS=0`,
`HF_HUB_OFFLINE=1`, greedy digest per leg; release wheel
`0.32.4.dev202612112136+5caa93e7ca` on G16G/G17P and
`0.32.4.dev202612031906+9a89fad90` on G17S. All reported `sha` arms are
greedy-identical unless marked DIFF.

## G17P — Apple A18 Pro (neo, 5-core, ~4 GB heap)

Qwen3.8-2B-mlx-4Bit, pf512/gen64. Ten arms, all flat (|Δ| < 0.5%):
`LM_R2S32`, `LM_B1`, `Q4_UPFRONT`, `MULTI_4M_R2S15`, `MULTI_3M_R2S32`,
`SDPA_ONLINE_ROPE_SPLIT=2`, `SWIGLU_R2S16`, `SWIGLU_R2S19` — every leg
bit-exact, every delta inside the interleaved noise band.

`GDN_RECUR32=2`: pf512 +4.03% (299.8 -> 311.9 pf_tps), decode +0.32%,
sha identical at pf512 — but **pf2048 greedy digest diverges**
(`87d99ea4d84ed869` vs `200edb260f99cca1`). Same boundary effect w9S
recorded on G15G (`receipts/2026-12-11-g15g-m3air-audit.md`): recur32
stays opt-in on small parts. `GDN_RECUR32=1`: pf +2.4%, decode −0.28% —
under the bar.

## G16G — Apple M4 (macbook-air-13-m4-2025, 10-core, 16.5 GB)

Qwen3.8-2B, pf512/gen64, quiet box (83.5-84.5 tok/s band, tight):
`GDN_DVSPLIT` +0.15%, `MULTI_4M_R2S15` −0.19%, `RESNORM_D2560_R2S19`
+0.19% — flat. `LM_R2S16` −0.42% dec / −8.57% pf and `SWIGLU_R2S16`
−2.51% dec / −6.10% pf — regressions, all greedy-identical. 2B is at
the measured optimum on G16G.

Open surface (box went offline mid-run before these could start):
Inkling-2-Mini arms (`GATHER_QMM_FP4_W2` shape-gate transfer like the
merged G16C admission, `MG_PREDOWN`, `INKLING_ROUTER_VEC4`,
`ROUTER_FUSED_BATCH`, `GATHER_QMM_COOPMAT8`) and Qwen1.5-MoE arms
(`MULTI_3M_R2S32`, `COOPMAT8`, `MOE_ROUTER_BATCH`, `GATHER_QMM_TILE`).

## G17S — Apple M5 Pro (m5pro14, ~20-core, ~12 GB heap cap)

Inkling-2-Mini-4bit does not fit: `VK_ERROR_OUT_OF_DEVICE_MEMORY` at
~11.6 GB active heap (needs ≥ ~12 GB). All seven Inkling cells failed
on load; the nvfp4-gather family (`FP4_W2`, `FP4_ROWS2`, router
opt-ins) cannot be measured on this part.

Quiet-window cells (pre-contention): all five Qwen3.8-2B arms flat
(|Δ| ≤ 0.2%): `LM_R2S32`, `Q4_UPFRONT`, `SDPA_ONLINE_ROPE_SPLIT=2`,
`SWIGLU_R2S16`, `RESNORM_D2560_R2S19`. MoE `MULTI_3M_R2S32` flat dec /
−6.7% pf; `MOE_ROUTER_BATCH` flat; `COOPMAT8` flat.

Contended cells (two other lanes on box, bimodal 55-169 tok/s legs):
`KV_DIRECT_MULTITOKEN`, `MULTI_4M_R2S15`, `MULTI_3M_R4S8`,
`RESNORM_SPEC`, `GATHER_QMM_TILE` (leg-fail), `GDN_DVSPLIT` — results
unusable, not evidence either way. Re-measure only under an empty box.

## G15G — m3air backed off to lane wFY mid-round; no w85 measurements
landed. wFY's merged Round-2 row (`{"G15G", 8000}`) already falsified
the prefill_budget hypothesis: "measured flat everywhere".
