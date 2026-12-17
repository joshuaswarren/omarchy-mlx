# 2026-12-17 vibe-rx9070 RADV GFX1201 greedy-word route default-on — +8.49% median decode tok/s, 0-ULP all 12 legs

Lane: vibe-rx9070-wave2 (RSI-1 #12799/#13295). Host: jw14m2-linux (AMD Radeon
RX 9070, RADV GFX1201, Mesa RADV, 12-core aarch64). Model: Qwen3.8-9B-Distill
mlx-4Bit (`nvythong/Qwen3.8-9B-Distill-mlx-4Bit`), greedy 256-token decode,
prompt "What is the capital of France?", seed 0.

## Base

Clean #2512 (branch vibe/rx9070-prologue-norm-gfx1201 @ a0eb507446, rebased
onto origin/main @ b17bef9a5c) diag wheel
`mlx_omarchy-0.32.4.dev202612170330+diag.a0eb5074464f5638f4ddad443b1469d9fda34030-cp314-cp314-linux_aarch64.whl`
built on jw14m2-linux, venv `rx9070-p2512` with mlx-lm@94cdcae13b266c337bcaca09b97b9c5a9c0e2cde`
+ omarchy patches.

## Profile-first evidence (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaderstats)

64-token profile on clean #2512 (ids_sha256_16 deea6e6347ce531d, matching the
#2512 receipt): 13569 dispatches, ~207 dispatches/token, 6578/6617 tail
dispatches barrier-separated — decode is launch/barrier-bound, not GPU-bound
(122 ms GPU busy over 64 tokens vs 16.4 ms/token wall in that cold run).
Per-token composed greedy tail confirmed firing: LogSumExpChunkBF16,
LogSumExpCombineBF16, BinarySimpleBF16, ArgReduceChunkBF16, ArgReduceCombineBF16
(~5 dispatches + 5 barriers per token) — the 8-stage/5-dispatch staged path
that `greedy_word_over_staged_part` replaces with the 3-dispatch
QmmVecGreedyWordBF16 route on other parts.

## Candidate

Admit "RADV GFX1201" in `greedy_word_over_staged_part`
(overlay/mlx/backend/omarchy/device.h): 3-dispatch QmmVecGreedyWordBF16 word
route over the composed 5-dispatch tail. Env lever MLX_OMARCHY_GREEDY_WORD=1/0
A/B'd on the clean #2512 wheel first (3-leg probe: +1.15% median, parity
held), then the full matched 12-leg interleaved ABBA below.

## Matched 12-leg interleaved ABBA (b1 a1 ... b6 a6), 256 tokens

Arm b: MLX_OMARCHY_GREEDY_WORD=0 (current default). Arm a: =1 (candidate).
Same wheel, same model/prompt/seed, interleaved, GPU flock-serialized.

| leg | b tok/s | a tok/s | pair delta |
|-----|---------|---------|------------|
| 1 | 74.5403 | 74.6355 | +0.13% |
| 2 | 68.1583 | 69.7712 | +2.37% |
| 3 | 68.3596 | 74.9063 | +9.58% |
| 4 | 68.1583 | 75.3082 | +10.49% |
| 5 | 75.0083 | 74.0244 | -1.31% |
| 6 | 68.6730 | 69.6937 | +1.49% |

- b median 68.5163 tok/s, a median 74.3300 tok/s → **+8.485% median**
  (+3.651% mean).
- **0-ULP parity: ids_sha256_16 = b09e484e74f4037d on all 12 legs.**

## Decision

Default-ON (>= +2.0% median with 0-ULP parity across all 12 legs): add
"RADV GFX1201" to `greedy_word_over_staged_part` in device.h, re-pin
proofs/verify_pin.py and the kvarn-k4v2 parity receipt source_sha256.
MLX_OMARCHY_GREEDY_WORD=0/1 still overrides on any part.
