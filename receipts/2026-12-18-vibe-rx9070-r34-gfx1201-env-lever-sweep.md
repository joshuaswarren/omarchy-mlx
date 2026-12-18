# 2026-12-18 — vibe-rx9070-r34 (Run #34): GFX1201 env-lever sweep on current main — ResNorm R2S20/R2S19, SDPA_KV_COHERENT, combo — gates NOT met, receipts-only

Run: vibe-rx9070-r34 on the RX 9070 lab host (host name withheld),
AMD Radeon RX 9070 (RADV GFX1201, 0001:05:00.0) ONLY —
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_FOREIGN_ICD=1` + `MLX_OMARCHY_ALLOW_NON_APPLE=1` +
`MESA_VK_DEVICE_SELECT=1002:7550`; the asahi (M2 iGPU) ICD is never
loaded. Every leg reports `device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
GPU turns serialized on `/tmp/m1-gpu.lock` (shared cross-lane lock).
No wt-* worktrees created on the lab host.

Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit (cached snapshot
d3ac95d42bdc150af78561857c7236b3d8520d14; hidden 2560, intermediate 9216).
Prompt: deterministic cycle to exactly N=2048 tokens
(prompt_sha256_16 = 905c8fd5ac72c6e4 on every ABBA leg).
Decode: 256 greedy tokens per leg, EOS suppressed, seed 0.

This run continues the r33 ResNorm D2560 R2S20 evaluation on current main
(56636e18), plus a systematic sweep of the other env-gated kernel levers
that could admit an untried variant on GFX1201 for this model.

## 1. Mandated profile first (diag wheel +diag.56636e1)

`MLX_OMARCHY_GPU_PROFILE`, 64-token prefill + 256-token decode:
54.4 tok/s under profiling, ids 349e7333d4dc9431, 43151 dispatches
(168.5/tok), 3140 ms GPU-busy. Per-kernel ranking:

| share | n/tok | mean | kernel |
|---|---|---|---|
| 24.6% | 63.5 | 47.3 us | QmmVecQ4ResNormBF16R2S8W2VecFastP2 |
| 22.8% | 31.7 | 88.0 us | QmmVecQ4SwigluBF16R2S32W2FastP2 |
| 14.3% | 23.8 | 73.4 us | QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M |
|  9.6% |  7.9 | 148.0 us | SdpaDecodeNativeRopeOutgateBF16Hd256 |
|  9.2% | 23.8 | 47.4 us | GatedDeltaDecodeConvNormBF16Sg32Fast |
|  5.5% |  1.0 | 683.2 us | QmmVecQ4WordSubgroupBF16R2S32W2 (lm_head) |
|  5.2% |  7.9 | 80.1 us | QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M |
|  2.9% |  0.9 | 376.8 us | QmmPrefillQ4Coopmat16NaxV2M128K32BF16 |

Single hottest decode shader: `QmmVecQ4ResNormBF16R2S8W2VecFastP2` at
24.6% — same target as r26/r27b/r31 (all falsified).

## 2. Wheels / provenance

- one diag wheel serves every arm: mlx_omarchy
  0.32.4.dev202612180917+diag.56636e1 (cp314 linux_aarch64),
  libmlx.so md5 034e831845c1d47d6fd85c781fea1b85,
  mlx-lm 0.31.4.dev132+g94cdcae13 (upstream pin).
- arms differ ONLY by env lever on the same wheel
  (same-binary ABBA; every leg's libmlx_md5 is identical).

## 3. Strict interleaved ABBAs — 1 warmup + B A A B x3 each, N=2048, 256 decode

Raw ndjson in receipts dir: abba-r2s20.ndjson, abba-r2s19.ndjson,
abba-sdpakv.ndjson, abba-sdpakv-b.ndjson (pooled: abba-sdpakv-pooled.ndjson),
abba-combo.ndjson.

| candidate | A=env ON | decode med A vs B | prefill | parity |
|---|---|---|---|---|
| RESNORM_D2560_R2S20 (640thr/40col, 64WG) | R2S20W2VecUpFast | +1.68% (66.46/65.37) | ~flat | 0-ULP 13/13 |
| RESNORM_D2560_R2S19 (608thr/38col, 68WG) | R2S19W2VecUpFast | -1.67% (67.37/68.51) | ~flat | 0-ULP 13/13 |
| SDPA_KV_COHERENT block 1 | _coh KV-read twin | +2.33% (68.89/67.32) | ~flat | 0-ULP 13/13 |
| SDPA_KV_COHERENT block 2 | same | -1.11% (65.05/65.78) | ~flat | 0-ULP 13/13 |
| SDPA_KV_COHERENT pooled n=12/side | same | +1.75% med / +1.41% mean | -0.77% | 0-ULP 25/25 |
| R2S20 + KV_COHERENT combo | both | -3.14% (64.77/66.88) | ~flat | 0-ULP 13/13 |


Non-additive interference: the combo (R2S20 upfront resnorm + coherent-KV
sdpa twin) regresses -3.14% despite each lever being positive alone —
larger resnorm WGs + coherent KV loads oversubscribe occupancy/L2.

## 4. Short-probe lever census (32-token decode legs under GPU_PROFILE)

| lever | dispatch change | decode_tps | ids |
|---|---|---|---|
| RESNORM_D2560_R2S10=1 | R2S8P2 -> R2S10W2VecFast | 58.2 | same |
| RESNORM_D2560_R2S19_VEC=1 | none (still R2S8P2) | 61.2 | same |
| GREEDY_WORD=1 | none (still R2S32W2 word) | 60.7 | same |
| SDPA_HD256_FAST=1 | none | 61.9 | same |
| GDN_G18G_FUSED=1 | none | 62.2 | same |
| GDN_CONV_DELTA=1 | none | 62.2 | same |
| MULTI_3W_R2S19=1 | none | 61.9 | same |
| MULTI_3M_R2S31=1 | none | 58.4 | same |
| MULTI_R2S32=1 | FIRED — parity FAIL | 63.1 | DIVERGED |
| MULTI_R2S16=1 | none | 61.9 | same |
| PROLOGUE_NORM=1 | none | 61.3 | same |
| RESNORM_R2S32=1 | none | 58.9 | same |

Shape-gated dead on this model (checked in device.h, no probe needed):
SWIGLU_R2S19 needs N%1216==0 (intermediate 9216 fails); LM_R2S16_MIDSB
needs K>=4096 (K=2560); RESNORM_D4096_* target the 9B fold width.

## Gate decision

Default-ON requires >= +3.0% real decode speedup with 0-ULP parity and
zero prefill regression. Best single lever: SDPA_KV_COHERENT pooled
+1.75% med (+1.41% mean), prefill -0.77% — under gate AND prefill-side
negative. R2S20 +1.68% under gate. Everything else regressing, dead, or
parity-failing -> **gates not met -> receipts-only; no code change lands
on main.** The env levers stay G13G/G14C defaults only.

- `python3 scripts/ci/fused_parity_gate.py check` -> 51 gated kernels, 4 tolerances, exit 0 on origin/main
- `python3 proofs/verify_pin.py` -> 13 source pins match, exit 0 on origin/main
