# w9Z: RX 9070 GFX1201 decode lever sweep — every remaining lever measured sub-gate or negative; receipts only

Date: 2026-12-18. Host: jw14m2-linux (Asahi Linux `7.3.0-2-20261110.1-lab-ARCH`,
AMD Radeon RX 9070 Navi 48 `0001:05:00.0` 1002:7550 rev c3, RADV GFX1201,
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, USB4 eGPU).
Bench: `scripts/bench_decode.py --raw-prompt --tokens 128 --seed 0 --temp 0`,
`MLX_DISABLE_COMPILE=1`, fresh process per leg, `flock /tmp/m1-gpu.lock`.
Models: `nvythong/Qwen3.8-9B-Distill-mlx-4Bit` (dense control) and
`mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (moe budget calibration model).
Wheel `0.32.4.dev202612170200+diag.56636e18` (clean main `56636e182`); env-only
lever toggles, so every arm pair shares one wheel. 12-leg interleaved ABBA
(1 discarded warmup + `B A A B` x3) unless noted; `ids_sha256_16` identical on
all legs of every run below (9B@128 `a9f180e4240b9dca`, 9B@256
`b09e484e74f4037d`, MoE `3570c03ceba69ac1`) — 0-ULP throughout.

## Dispatch census (decode steady state, 9B)

`MLX_OMARCHY_GPU_PROFILE` over a 128-token decode, kernel-name table join
(`k=d` `e` index). Per token ≈ 168 dispatches:

| /tok | kernel |
|---|---|
| 54.0 | `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2` (fused resnorm+Q4 GEMV) |
| 27.0 | `QmmVecQ4SwigluBF16R2S32W2FastP2` (fused swiglu epilogue) |
| 20.3 | `QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` |
| 20.3 | `GatedDeltaDecodeConvNormBF16Sg32Fast` |
| 6.8 | `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M` |
| 6.8 | `SdpaDecodeNativeRopeOutgateBF16Hd256` |
| 1.1 | `CopyGeneralU128` |
| 0.9 | `BinaryVecBF16` |
| 0.9 | `GatherDequantBF16` + `FastRmsNormAppleBF16` (fused away by PROLOGUE_NORM) |
| 0.8 | `QmmVecQ4WordSubgroupBF16R2S32W2` (untied lm_head GEMV) |
| 0.8 each | `LogSumExpChunk`/`Combine` + `BinarySimple` + `ArgReduceChunk`/`Combine` (argmax tail, 5 dispatches) |
| ~0.5 | `UnaryVecBF16` (sigmoid), `FastAddRmsNormAppleBF16`, `FusedChainF32`, `FastNormGatedBF16`, `CopyGeneralBF16` |

Consistent with the w7p walltime breakdown (`2026-12-16-vibe-rx9070-p0-walltime-breakdown`):
the GPU timeline is ~99% saturated, ~168 waves = 168 serial RAW barriers/token;
remaining headroom is dispatch-count reduction, not scheduling.

## Levers measured this round

| lever | arm vs default | result | verdict |
|---|---|---|---|
| `batch_work` budget 80000 vs 40000 (MoE) | 12-leg ABBA | 49.15 vs 50.22 tok/s = **−2.1%** | falsified — 40000 optimal |
| `batch_work` budget 5000 vs 40000 (MoE) | 12-leg ABBA | 48.91 vs 48.39 tok/s = **+1.1%** | under +2% gate |
| `batch_work` budget 80000 vs 40000 (9B dense) | 12-leg ABBA | 67.89 vs 68.86 tok/s = **−1.4%** | falsified |
| `MLX_OMARCHY_DEFER_COMMIT` on 9B | 12-leg ABBA | 68.92 vs 71.82 tok/s = **−4.0%** | falsified (w7p's +2B result does not transfer) |
| `MLX_OMARCHY_BATCH_FIRST=32` | 12-leg ABBA | 68.46 vs 69.84 tok/s = **−2.0%** | falsified (screening +2.9% was drift) |
| `PROLOGUE_NORM=1` + `GREEDY_WORD=1` joint | 12-leg ABBA | 68.93 vs 67.77 tok/s = **+1.7%** | under +2% gate — closest result |
| `MLX_OMARCHY_Q4_TOP1_GEMV=1` (softcap=0 route, see below) | 8-leg screen | 71.85 vs 73.22 tok/s = **−1.9%** | falsified |

### Q4_TOP1_GEMV detail

The fused top-1 head route is G13C-only by default
(`qmm_q4_top1_gemv_want`), and mlx-lm emits the `QmmQ4Top1` node only for
`final_logit_softcapping > 0` models — the 9B distill is untied with no
softcap, so the route never engaged. To measure it I patched the venv's
`generate.py` gate to `softcap >= 0.0` (shader treats alpha <= 0 as no cap;
probe verified `qmm_q4_top1` output == plain `argmax(qmm)` bitwise), forced
`MLX_OMARCHY_Q4_TOP1_GEMV=1`, and confirmed engagement via profile:
`QmmVecQ4WordSubgroupBF16R2S4W2` + `QmmVecQ4Top1LogitsBF16` +
`QmmVecQ4Top1Merge` replace the head GEMV + 5-dispatch argmax tail (6 -> 3
dispatches). Result ~−1.9%: the 38-workgroup `Top1Logits` scan costs more
GPU time than the three saved dispatches on this part. venv patch reverted
after measurement.

## Already-covered levers (checked, no GFX1201 gap)

`WAVE_SCHED` (on everywhere, w7p measured neutral on this board),
`VOCAB_TAIL_CHUNKED` (on everywhere but G13G), `FUSED_CHAIN`/`FOLD`,
`GATED_BARRIERS`, `PURE_MEMO`, `prefill_budget=10000` (#2316), fence cap 512
(#2528), batch_work row {40000, 10000} (#2119), fused categorical sampler
(#1842/#1844). The `moe_q4_decode_budget` field inherits dense `budget`
(40000): both 5000 and 80000 doses measured worse-or-wash on the MoE model —
the inherited value is already optimal.

## Conclusion

Every default-OFF lever with a GFX1201-reachable path is now measured at this
board/model pair: all sub-gate or negative. Per the w7p breakdown, the
remaining +34% unsafe-no-barrier ceiling is per-dispatch serialization and
needs new multi-dispatch fusion kernels (e.g. a head-GEMV+argmax route that
beats the logits-scan cost, or a second-pass over the ~33 housekeeping
dispatches/token), not budget or scheduling changes. Shipped as receipts only.
