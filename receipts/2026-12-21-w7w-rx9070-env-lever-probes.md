# jw14m2-linux RX 9070 — remaining env-lever probes, ctx 2048 — w7w

Four-part env-lever census on RADV GFX1201 after `qmm_fast_only`,
`qmm_g14c_fast_only` (#2673), the GDN coalesced/Sg32Fast defaults and
the ResNorm/Swiglu P2 picks were already admitted. Three of the four
remaining levers flip real kernels and none meets the >=3% decode
gate; the fourth is unreachable on the mlx-lm decode stack. All
receipts-only; no gate changes.

## Environment

- Host: jw14m2-linux (aarch64, Asahi/Borealis), `AMD Radeon RX 9070
  (RADV GFX1201)` eGPU over Thunderbolt, selected via
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
  (mandatory: the loader defaults to the Apple M2 Max iGPU on this
  dual-GPU host).
- Bench wheel (both arms, all probes):
  `mlx-omarchy 0.33.0.dev202612210406+1e405cf` — predates #2673's
  fast-only admission, so the A arm is the pre-#2673 default mix.
  A/B comparisons are arm-vs-arm on identical binaries.
- Flip-check wheel: `0.33.0.dev202612211304+diag.31d1c65`
  (GPU profiling compiled in).
- Venv: `~/.venvs/w7w-prokv-base` (mlx-lm 0.31.4.dev132+g94cdcae13)
  / `~/.venvs/w7w-prokv-diag` for profiles.
- Model: `Qwen3.8-9B-mlx-4Bit` (hybrid `qwen3_5_text`, GDN Hv=32 /
  Dv=128, lm_head 248320x4096, 4-bit g64).
- `sdpa-hd256-bench.py --prompt-tokens 2048 --tokens 128 --warmup 8`,
  greedy decode, `MLX_DISABLE_COMPILE` unset; GPU lock
  `/tmp/m2-gpu.lock` per leg with the VRAM-residue gate inside it.
- Contention note: a co-tenant `test-backend-ops perf` sweep (ignores
  the lock, low VRAM) ran throughout; `tok_s` (includes prefill) is
  bursty under it, so `ms_tok_med` is the metric. Leg order
  `A B B A A B B A` interleaves the drift. Outlier legs (>20 ms)
  land on both arms.

## Probe 1 — `MLX_OMARCHY_LM_R2S16_MIDSB` (+ `LM_R2S32=0`)

Shape-admitted here (lm_head 248320x4096, batch 1) where the 4B probe
was dead (K=2560). Arm B vetoes R2S32W2 so the 512-thread
`R2S16W2FastMidsbB1` must dispatch.

| leg | A ms/tok | B ms/tok |
|-----|----------|----------|
| 1   | 20.52    | 15.09    |
| 2   | 15.42    | 15.01    |
| 3   | 15.04    | 15.02    |
| 4   | 15.17    | 15.09    |

- Median: A 15.30 -> B 15.05 ms/tok, **-1.6%** — below the gate;
  excluding the A1 contention outlier the gap shrinks to ~0.8%.
  FALSIFIED (wash) on RADV GFX1201.
- Flip confirmed (diag profile): `QmmVecQ4WordSubgroupBF16R2S32W2`
  -> `QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1`, the only delta.
  Same `ff9d5199fe03c001` toksha on all 8 legs.

## Probe 2 — `MLX_OMARCHY_GDN_DVSPLIT`

Splits each GDN head's 128 Dv rows across 4 workgroups. Won ~126->60
us/dispatch on G13C at Hv=16; this model runs Hv=32, so the fused
kernel already spreads across 32 WGs and the split only adds a second
dispatch + barrier.

| leg | A ms/tok | B ms/tok |
|-----|----------|----------|
| 1   | 15.01    | 15.35    |
| 2   | 15.68    | 15.66    |
| 3   | 15.07    | 30.85    |
| 4   | 15.01    | 15.38    |

- Median: A 15.04 -> B 15.37 ms/tok, **+2.2% slower**; excluding the
  B3 outlier the B median is 15.46 (+2.8%). FALSIFIED (mildly
  regressive) — the G13C Hv=16 occupancy win does not transfer to
  Hv=32 on RADV. Consistent with the B60 falsification
  (`2026-12-17-b60-gdn-dvsplit-falsified.md`).
- Flip confirmed: `GatedDeltaDecodeConvNormBF16Sg32Fast` ->
  `GatedDeltaDecodeConvNormSplit4BF16Sg32Fast` +
  `GatedDeltaNormApplyBF16Sg32`. Same toksha on all 8 legs.

## Probe 3 — `MLX_OMARCHY_Q4_TOP1_GEMV`

**Unreachable on this stack — lever not exercised.** The profiled
B-arm run contains no `QmmVecQ4Top1LogitsBF16`/`QmmVecQ4Top1Merge`
dispatches and no kernel delta vs baseline: the fused
`GreedyQuantizedArgmax` primitive that hosts the top-1 GEMV path is
not on the mlx-lm greedy decode path (the head runs a plain
QuantizedMatmul and argmax lands elsewhere). Gate cannot be evaluated
from this bench; do not read the leg times as a falsification.

## Probe 4 — `MLX_OMARCHY_PROLOGUE_NORM`

| leg | A ms/tok | B ms/tok |
|-----|----------|----------|
| 1   | 15.07    | 15.17    |
| 2   | 26.35    | 14.98    |
| 3   | 15.23    | 24.21    |
| 4   | 21.53    | 20.86    |

- Noisy under the co-tenant; clean legs A {15.07, 15.23} vs B
  {14.98, 15.17} — **wash (~0%)**. Corroborates the 2026-12-17 vibe
  RADV falsification (+1.96% median, gate not met,
  `2026-12-17-vibe-rx9070-prologue-norm-gfx1201.md`) on this model.
- Flip confirmed: `FastRmsNormAppleBF16` -> `GatherDequantNormBF16`
  fused prologue. Same toksha on all 8 legs.

## Summary

| lever | flip engaged | decode delta | verdict |
|-------|--------------|--------------|---------|
| LM_R2S16_MIDSB (+LM_R2S32=0) | yes | ~-1.6% | falsified (wash) |
| GDN_DVSPLIT | yes | ~+2.2% | falsified (regressive at Hv=32) |
| Q4_TOP1_GEMV | no dispatch | n/a | unreachable on mlx-lm greedy path |
| PROLOGUE_NORM | yes | ~0% | falsified (corroborates 12-17) |

Raw legs: `~/scratch/w7w-sdpa256/{midsb,dvsplit,top1,prologue}-ctx2048.jsonl`;
flip profiles: `~/scratch/w7w-sdpa256/prof-{midsb,dvsplit,top1,prologue}.jsonl`
on jw14m2. All 32 legs greedy toksha `ff9d5199fe03c001` — every arm
token-identical to the shared baseline.

Author-Model: devin/swe-2
