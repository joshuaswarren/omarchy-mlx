# Receipt: w9d G15G (Apple M3, m3air) env-gate screen — no new admissions; recur32 +6.9% pf reproduces

Date: 2026-12-12. Hardware: Apple M3 (`Apple M3 (G15G C0)`), Linux aarch64,
kernel 7.3.0-11-1-ARCH, Borealis driver. Host is a lab placeholder; all
bench legs ran on a leased MacLab V2 box one at a time.

## Claim

40 env-gated arms screened on G15G with a warm interleaved 2-pair ABBA on
`SiddhJagani/Qwen3.8-2B-mlx-4Bit` (GDN, hk = hv = 16). Every arm produced
decode id digests identical to its paired base.

No arm clears the >=3%-with-parity admission bar for a new default:

- `MLX_OMARCHY_GDN_RECUR32=1` reproduces w9S's maskless-mode-1 signal at
  **+6.4-7.0% prefill** (arm legs 331.4/330.7 vs base 310.2/309.3 tok/s,
  ids identical on this prompt set) — but the pp2048 arithmetic-prompt
  digest divergence documented in
  receipts/2026-12-11-g15g-m3air-audit.md stands, so it stays opt-in.
- `MLX_OMARCHY_GDN_COALESCED=1`: +1.38% decode (arm 19.08/19.10 vs base
  18.83/18.82), clean but under bar; `+GDN_DVSPLIT` +1.75% decode.
- `MLX_OMARCHY_GREEDY_WORD=1`: -1.6% decode (env slower) — the G17P
  falsification direction holds on G15G; GREEDY_WORD stays
  big-GPU-specific.
- Everything else screened flat (<1%).

## Power-state artifacts (methodological record)

m3air has bimodal power states (~11 vs ~19 tok/s decode, ~168 vs ~310
tok/s prefill; receipts/2026-12-11-g15g-m3air-audit.md). Two screen rows
looked like wins on the aggregate delta and were artifacts:

- `q4-up` first read as +20.7% dec / +34.8% pf: arm leg 0 ran 18.812 ==
  base 18.814, then the final arm leg hit a power drop (12.37 tok/s
  decode, 149.7 prefill). Clean quiet-box re-screen: arm 18.793/18.760
  vs base 18.810/18.808, pf 310.3/309.1 vs 309.3/309.4 — **neutral**.
- `gdn-pf-nax` first read as +42% pf: the whole arm ran in the low state
  (dec ~11.4) and one pf leg caught the state flip (310.7). Clean
  re-screen: arm 18.786/18.787 vs base 18.792/18.804, pf 309.5/309.8 vs
  309.3/310.4 — **neutral**.

Sign convention of the harness (`audit/abba.py`):
`delta_pct = (base_median - arm_median) / arm_median` — a negative print
means the env arm was faster. `pair_wins_B` counts pairs the *base* leg
won. The table below prints the raw harness numbers; "env dec%" is the
negated decode_pct.

## Full screen table (raw harness output; all arms digest-identical)

| arm | env | raw dec% | raw pf% | env dec% | env pf% | base pair wins |
|-----|-----|----------|---------|----------|---------|----------------|
| gw | GREEDY_WORD=1 | +1.61 | -0.08 | -1.61 | +0.08 | 2/2 |
| gdn-bf16a | GDN_BF16A_UNTILED=1 | +0.03 | +0.23 | -0.03 | -0.23 | 2/2 |
| rn-vec4 | RESNORM_VEC4=1 | -0.52 | -0.12 | +0.52 | +0.12 | 0/2 |
| sw-r1 | SWIGLU_R1=1 | -0.03 | -0.02 | +0.03 | +0.02 | 1/2 |
| mult32 | MULTI_R2S32=1 | +0.06 | -0.08 | -0.06 | +0.08 | 1/2 |
| sw-16 | SWIGLU_R2S16=1 | +0.10 | +0.20 | -0.10 | -0.20 | 2/2 |
| sw-r1s4 | SWIGLU_R1S4=1 | -0.14 | +0.13 | +0.14 | -0.13 | 1/2 |
| gdn-recur32 | GDN_RECUR32=1 | -0.10 | -6.58 | +0.10 | +6.58 | 0/2 |
| mult4m | MULTI_4M_R2S15=1 | -0.03 | -0.14 | +0.03 | +0.14 | 0/2 |
| mult3m-r4 | MULTI_3M_R4S8=1 | -0.02 | +0.24 | +0.02 | -0.24 | 0/2 |
| mult16 | MULTI_R2S16=1 | +0.05 | -0.15 | -0.05 | +0.15 | 1/2 |
| rn-vec | RESNORM_VEC=1 | +0.11 | +0.07 | -0.11 | -0.07 | 1/2 |
| q4-top1 | Q4_TOP1_GEMV=1 | +0.05 | +0.04 | -0.05 | -0.04 | 1/2 |
| lm-32 | LM_R2S32=1 | -0.13 | +0.08 | +0.13 | -0.08 | 0/2 |
| qmm-fq4 | QMM_FUSED_Q4=1 | -0.06 | -0.19 | +0.06 | +0.19 | 1/2 |
| sw-19 | SWIGLU_R2S19=1 | +0.02 | +0.26 | -0.02 | -0.26 | 2/2 |
| mult3m-s31 | MULTI_3M_R2S31=1 | -0.11 | +0.03 | +0.11 | -0.03 | 0/2 |
| rn-32 | RESNORM_R2S32=1 | -0.01 | -0.22 | +0.01 | +0.22 | 1/2 |
| lm-midsb | LM_R2S16_MIDSB=1 | +0.03 | -0.32 | -0.03 | +0.32 | 1/2 |
| sw-32 | SWIGLU_R2S32=1 | -0.09 | -0.15 | +0.09 | +0.15 | 0/2 |
| mult3m-s32 | MULTI_3M_R2S32=1 | +0.00 | +0.02 | -0.00 | -0.02 | 1/2 |
| fused-gemv | FUSED_GEMV=1 | -0.02 | +0.07 | +0.02 | -0.07 | 0/2 |
| mult3w | MULTI_3W_R2S19=1 | -0.07 | +0.08 | +0.07 | -0.08 | 1/2 |
| gdn-coal | GDN_COALESCED=1 | -1.38 | -0.00 | +1.38 | +0.00 | 0/2 |
| gdn-pf-wide | GDN_PF_WIDE=1 | +0.10 | -0.08 | -0.10 | +0.08 | 2/2 |
| gdn-sg32 | GDN_SG32_FAST=1 | -0.07 | -0.22 | +0.07 | +0.22 | 1/2 |
| qmm-epi | QMM_EPILOGUE_GEMV=1 | +0.14 | -0.05 | -0.14 | +0.05 | 2/2 |
| gdn-cd2 | GDN_CONV_DELTA=2 | -0.03 | -0.01 | +0.03 | +0.01 | 1/2 |
| gdn-pf-gqa | GDN_PF_GQA=1 | -0.21 | +0.07 | +0.21 | -0.07 | 0/2 |
| fused-trio | FUSED_TRIO=1 | -0.14 | -0.02 | +0.14 | +0.02 | 0/2 |
| q4-up | Q4_UPFRONT=1 | +20.67 | +34.84 | -20.67* | -34.84* | 2/2 |
| gdn-pf-nax | GDN_PREFILL_NAX_BF16=1 | -2.29 | -29.68 | +2.29* | +29.68* | 0/2 |
| rn-spec | RESNORM_SPEC=1 | +0.29 | -0.16 | -0.29 | +0.16 | 2/2 |
| gdn-coal-dv | GDN_COALESCED=1,GDN_DVSPLIT=1 | -1.75 | -0.13 | +1.75 | +0.13 | 0/2 |
| gdn-cd1 | GDN_CONV_DELTA=1 | +0.31 | -0.12 | -0.31 | +0.12 | 2/2 |
| rope-norm | ROPE_NORM_PAIR=1 | +0.00 | +0.10 | -0.00 | -0.10 | 1/2 |
| rope-norm-128 | ROPE_NORM_PAIR_SG128=1 | -0.03 | -0.01 | +0.03 | +0.01 | 1/2 |
| norm-pair-128 | NORM_PAIR128=1 | -0.02 | +0.08 | +0.02 | -0.08 | 1/2 |
| sub-fp | GATHER_QMM_SUB_FP=1 | +0.11 | +0.04 | -0.11 | -0.04 | 1/2 |
| sub-aff | GATHER_QMM_SUB=1 | +0.15 | +0.03 | -0.15 | -0.03 | 2/2 |
| defer-tok0 | DEFER_TOKENS=0 | +0.06 | +0.07 | -0.06 | -0.07 | 2/2 |

*power-state artifact; quiet-box re-screen showed neutral (see above).

## Clean re-screen (quiet box, after aurora-stack-sync job ended)

| arm | raw dec% | raw pf% | verdict |
|-----|----------|---------|---------|
| q4up | +0.18 | -0.10 | neutral |
| pfnax | +0.06 | +0.04 | neutral |
| recur32 | +0.14 | -6.44 | **env +6.9% pf real** (opt-in, parity rule) |

## Provenance

- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`
  (cp314-linux_aarch64, unmodified main at `51ee0bd3c`).
- Harness: `audit/abba.py` (subprocess-isolated warm interleaved ABBA,
  per-arm env, sha digest of generated ids), `audit/score_bench.py`
  legs, `prompts.jsonl`; model `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
  snapshot `0867d98bfb174b042d88461c0e7c97b86b34b381` (4-bit g64),
  mlx-lm 0.31.3 + vendored serve patches.
- Screen legs ran 00:18-02:47 EST; the box shared a co-tenant ABBA
  (w94) mid-run and survived an aurora-stack-sync kernel-test
  interruption before the re-screen on the quiet box 03:30-03:41 EST.
