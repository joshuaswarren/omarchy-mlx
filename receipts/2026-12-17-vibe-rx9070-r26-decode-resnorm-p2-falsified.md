# 2026-12-17 RADV GFX1201 decode: profile-first + D=2560 ResNorm P2-twin-off lever — FALSIFIED (-6.75% median, 0-ULP all 12 legs, receipts-only) (RSI-1 #12799/#13295)

RSI-1 #12799/#13295 decode attack on the RX 9070 eGPU (RADV GFX1201, RDNA4,
USB4), lab host name withheld. Model: `nvythong/Qwen3.8-4B-Distill-mlx-4Bit`
(fully cached 2.3 GB snapshot; hidden_size 2560, so the ResNorm fold width
is D=2560). Deciding ABBA: 40-token non-repeating natural-language prompt,
greedy 256-token decode, seed 0, `MLX_DISABLE_COMPILE=1`,
`VK_ICD_FILENAMES`/`MLX_OMARCHY_FOREIGN_ICD` pinned to the Radeon ICD plus
`MESA_VK_DEVICE_SELECT=1002:7550` (the integrated GPU was never enumerated),
`flock` on a private lock, fresh process per leg, host kept >= 15G free, no
worktree named `wt-*`, no kernel/driver/boot changes.

## 1. Mandated profile first (clean `origin/main` @ 6c04d83, diag wheel `+diag.6c04d83`)

`MLX_OMARCHY_GPU_PROFILE=1` + `RADV_DEBUG=shaders,shaderstats`, 256-token
decode: **79.31 tok/s**, `ids_sha256_16 = dd5bc34889097be4`.

Per-kernel decode GPU time (share of 2825 ms GPU-busy over 256 tokens,
45119 dispatches, 176/tok):

| share | n/tok | mean | kernel |
|---|---|---|---|
| 23.2% | 65.5 | 39.1 us | QmmVecQ4ResNormBF16R2S8W2VecFastP2 |
| 22.3% | 32.8 | 75.2 us | QmmVecQ4SwigluBF16R2S32W2FastP2 |
| 14.9% | 24.6 | 66.9 us | QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M |
| 9.2% | 8.2 | 124.2 us | SdpaDecodeNativeRopeOutgateBF16Hd256 |
| 8.3% | 24.6 | 37.4 us | GatedDeltaDecodeConvNormBF16Sg32Fast |
| 7.6% | 1.0 | 815.4 us | QmmVecQ4WordSubgroupBF16R2S4W2 (lm_head) |

The QmmVec q4-GEMV family is ~74% of decode GPU time; the #1 kernel is the
ResNorm fold, dispatched as the pipelined P2 twin
`QmmVecQ4ResNormBF16R2S8W2VecFastP2` because
`qmm_resnorm_r2s8_p2_default_part` defaults ON for RADV GFX1201 at every
width. RADV reports `api_subgroup_size: 64` (wave64); the S8 tiles run as
8-lane slots inside 64-lane waves. No scratch spills in any of the 70 compute
shaders dumped by `RADV_DEBUG=shaderstats` (e.g. top tile: VGPR=24,
SGPR=108, 0 spilled).

## 2. Candidate lever

Width-aware default: on RADV GFX1201 at the D=2560 fold width, keep the
serial-load `QmmVecQ4ResNormBF16R2S8W2VecFast` instead of the P2 twin
(new `qmm_resnorm_r2s8_p2_default_part(device, row_length)` overload in
`device.h`, call site in `primitives.cpp`; env override unchanged; P2 stays
default at all other widths). Rationale: at D=2560 the fold launches
160 WGs; an env-lever screen (`MLX_OMARCHY_RESNORM_R2S8_P2=0` on the clean
wheel, 1 warmup + B A A B x3, 256 tok) read +8.7% median, so the lever was
worth the strict deciding run. The D2560 R2S10W2VecFast alternative was
screened out: its `ids_sha256_16` diverged (bf21ef7d2f9c1601 vs
dd5bc34889097be4), so it is not bit-exact on this part and was discarded.

## 3. Strict interleaved ABBA (deciding): 1 discarded warm-up + `B A A B` x3 = 12 timed legs

Arm B: base venv `r26-base`, wheel `mlx_omarchy-0.32.4.dev202612171319+diag.6c04d83`
(libmlx md5 `0d30478d0efa4afe2f63601f22401061`).
Arm A: cand venv `r26-cand`, wheel `mlx_omarchy-0.32.4.dev202612171410+diag.38619f0`
(libmlx md5 `2e90cd8ec1ca74b7c23f6505d0282b5a`) — stamps asserted distinct;
cand profile confirms the dispatch switched to plain
`QmmVecQ4ResNormBF16R2S8W2VecFast` (20.5% share, no P2).

Decode legs, 256 greedy tokens, non-repeating natural-language prompt:

| leg | arm | tok/s |
|-----|-----|-------|
| warm | A | (discarded) |
| d-b1a | B | 106.663 |
| d-a1x | A | 92.972 |
| d-a1y | A | 105.859 |
| d-b1b | B | 107.372 |
| d-b2a | B | 107.952 |
| d-b2b | B | 103.334 |
| d-a2x | A | 96.958 |
| d-a2y | A | 102.621 |
| d-b3a | B | 107.998 |
| d-b3b | B | 105.803 |
| d-a3x | A | 103.735 |
| d-a3y | A | 94.805 |

- B median 107.018 -> A median 99.790 tok/s = **-6.754% median**
  (mean -6.599%); per-round paired deltas -7.10%, -5.54%, -7.14% (0/3 positive).
- **0-ULP parity: ids_sha256_16 = edebbe1451e4b221 on all 12 decode legs.**

Prefill legs (2048-token prompt, 16 decode tokens): B prefill median ~3115 tok/s
vs A ~3071 tok/s (**-1.4%**, within the +/-3% leg noise; no prefill win
either). 0-ULP on all prefill legs (`e744e2f55a2127ee`).

## 4. Decision

Gate (>= +3.0% real decode speedup, zero prefill regression) NOT met: -6.75%
median decode. The earlier env-lever screen's +8.7% did not reproduce in the
strict two-venv interleaved ABBA — the host's leg-to-leg spread is +/-7%, and
the P2 twin is at worst neutral-to-slightly-worse, not better, at D=2560.
Receipts-only: the code change is NOT shipped; this PR carries the receipt
alone on a fresh `origin/main` branch.
