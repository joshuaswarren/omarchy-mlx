# BMG (Arc Pro B60, ANV/xe): fused GEMV groups default off

Date: 2026-12-09. Machine: Intel Arc Pro B60 Graphics (BMG G21) eGPU on an
aarch64 lab host (placeholder `lab-b60`), kernel `7.3.0-2-20261110.1-lab-ARCH`,
boot `29d59f27-2815-48b5-b3a6-52fa71241dd3`. Vulkan driver: ANV (xe),
`intel_icd.json`. Model: `Qwen3.8-9B-mlx-4Bit` (local snapshot). mlx-lm 0.32.0
with `mlx_omarchy` diag wheel `0.32.4` + branch libmlx.so.

## Question

Per-dispatch GPU profiling (MLX_OMARCHY_GPU_PROFILE, tag `diag.e46f5779`,
ctx512/2048, 48 tokens) puts the fused Q4 GEMV family at ~74% of decode GPU
time. Every fused dispatch ends in a cross-workgroup ticket:
`memoryBarrierBuffer()` + `atomicAdd` on one counter + a last-workgroup serial
norm epilogue. On ANV that tail costs ~150-200us per dispatch; the same
R2S8W2 inner loop unfused (`QmmVecQ4WordSubgroupBF16R2S8W2`, lm_head) streams
weights at ~370-390 GB/s while the fused ResNorm/Swiglu/Multi/OutgateResNorm
columns run 21-143 GB/s effective. Does unfusing the Q4 GEMV groups beat the
fusion on BMG?

## Method

`profile_decode_driver.py` (mlx_lm `generate_step`, greedy, one host
sync/token): 512-token prompt, 8 warmup, 24 decode tokens per arm; tokens 9+
steady. Arms are env-only on one build; token stream hashed per arm.

Sweep (branch lib at e46f5779-class + int8 GEMV squash):

| arm | tok/s med | tok sha |
|---|---|---|
| unset (all fusion) | 29.15 / 29.13 | 7c40f4adfe8b |
| MLX_OMARCHY_FUSED_GEMV=0 | 44.55 | same |
| QMM_RESIDUAL_NORM=0 | 25.83 | same |
| OUTGATE_FOLD=0 | 30.73 | same |
| FUSED_GEMV_SWIGLU=0 | 30.43 | same |
| FUSED_GEMV=0 + QMM_EPILOGUE_GEMV=1 | 35.34 / 35.29 | same |

Only the full unfuse wins; the residual-norm epilogue fold is itself part of
the cost on ANV (epilogue-only 35.3 vs 44.6).

ABBA on the PR-head build (default = unfused on BMG, paired interleaved):

| pair | default (unfused) | FUSED_GEMV=1 (old fused) |
|---|---|---|
| 1 | 44.59 | 29.07 |
| 2 | 43.64 | 29.20 |
| 3 | 44.70 | 29.52 |

QMM_EPILOGUE_GEMV=1 control: 35.18 tok/s. Every arm produced the identical
greedy token stream (`toksha=7c40f4adfe8b`).

## Result

+53% decode tok/s (44.6 vs 29.3 median, 3/3 ABBA pairs), bit-identical
tokens. `fused_gemv_off_default_part` admits "BMG";
`gemv_epilogue_only_part` excludes BMG (its measured epilogue-only number is
worse than fully unfused). `MLX_OMARCHY_FUSED_GEMV=1` opts back in;
`MLX_OMARCHY_QMM_EPILOGUE_GEMV=1` still enables the epilogue route.
Prefill path unchanged (tile/coopmat kernels; prompt numerics verified by the
identical token stream including token 0).

## Profile receipts (raw)

Per-dispatch NDJSON + window files: `lab-b60:~/scratch/w9d-b60-prof/`
(`prof-ctx{512,2048}.ndjson`, `kernels-ctx{512,2048}.txt`,
`sw2-*.jsonl`, `sw3-*.jsonl`, `abba-*.jsonl`, `run-*.sh`).
