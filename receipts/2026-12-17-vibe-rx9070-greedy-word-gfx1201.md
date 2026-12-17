# 2026-12-17 RADV GFX1201 greedy-word route — strict true-ABBA +0.72% median (gate NOT met, receipts-only), 0-ULP all 12 legs (RSI-1 #12799/#13295)

RSI-1 #12799/#13295. Host: AMD Radeon RX 9070 eGPU (RADV GFX1201, Mesa RADV,
M2 Max Linux host). Model: Qwen3.8-9B-Distill mlx-4Bit
(`nvythong/Qwen3.8-9B-Distill-mlx-4Bit` snapshot
`e827c31fbd588828f43180a87ab34415a6d8a4bf`), greedy 256-token decode,
prompt "What is the capital of France?", seed 0, `MLX_DISABLE_COMPILE=1`,
`flock /tmp/m1-gpu.lock`, fresh process per leg, host kept >= 15G free.
No worktree named `wt-*`; no kernel/driver/boot changes.

## Base

Clean origin/main @ 9fe37e0c0c diag wheel
`mlx_omarchy-0.32.4.dev202612170200+diag.fe957bca4c` (code-identical to main
for the omarchy backend), venv with mlx-lm@94cdcae13b266c337bcaca09b97b9c5a9c0e2cde
+ omarchy patches. This branch does not depend on #2512: the deciding ABBA
below runs on the clean-main wheel toggling ONLY `MLX_OMARCHY_GREEDY_WORD`.

## Profile-first evidence (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaderstats)

64-token profile (ids_sha256_16 deea6e6347ce531d at 64 tok): decode is
launch/barrier-bound, not GPU-bound; the composed greedy tail fires every
token — LogSumExpChunkBF16, LogSumExpCombineBF16, BinarySimpleBF16,
ArgReduceChunkBF16, ArgReduceCombineBF16 (~5 dispatches + 5 barriers per
token), the staged path that `greedy_word_over_staged_part` replaces with the
3-dispatch QmmVecGreedyWordBF16 route on other parts. Dispatch-count
reduction is real (5 -> 3 dispatches in the argmax tail).

## Candidate

Admit "RADV GFX1201" in `greedy_word_over_staged_part`
(overlay/mlx/backend/omarchy/device.h). Env lever MLX_OMARCHY_GREEDY_WORD=1/0
A/B'd on the clean-main wheel.

## Strict true-ABBA (deciding measurement): 1 discarded warm-up + exact `B A A B  B A A B  B A A B`, 12 legs, 256 tok greedy, SAME wheel toggling ONLY the env flag

Arm B: MLX_OMARCHY_GREEDY_WORD=0 (main default). Arm A: =1 (candidate).

| leg | arm | tok/s | ids_sha256_16 |
|-----|-----|-------|--------------|
| warmup | A(=1) | 66.8156 (discarded) | b09e484e74f4037d |
| 01 | B(=0) | 66.4713 | b09e484e74f4037d |
| 02 | A(=1) | 70.3039 | b09e484e74f4037d |
| 03 | A(=1) | 68.5883 | b09e484e74f4037d |
| 04 | B(=0) | 68.4958 | b09e484e74f4037d |
| 05 | B(=0) | 73.5013 | b09e484e74f4037d |
| 06 | A(=1) | 71.9419 | b09e484e74f4037d |
| 07 | A(=1) | 70.0138 | b09e484e74f4037d |
| 08 | B(=0) | 66.8070 | b09e484e74f4037d |
| 09 | B(=0) | 70.8170 | b09e484e74f4037d |
| 10 | A(=1) | 68.7811 | b09e484e74f4037d |
| 11 | A(=1) | 73.2123 | b09e484e74f4037d |
| 12 | B(=0) | 71.5379 | b09e484e74f4037d |

- B median 69.6564 -> A median 70.1589 tok/s = **+0.721% median**
  (mean +1.248%, paired-leg median +1.238%); pair deltas +5.77, +0.14,
  -2.12, +4.80, -2.88, +2.34% (4/6 positive).
- **0-ULP parity: ids_sha256_16 = b09e484e74f4037d on all 12 legs.**

## Decision

**Receipts-only: true-ABBA median +0.721% < +2.0% gate, so the default-on
device.h admission and its pin updates are reverted on this branch.** The
lever stays available via MLX_OMARCHY_GREEDY_WORD=1 on any part. An earlier
12-leg run on a #2512-based wheel measured +8.49% median (68.52 -> 74.33,
0-ULP, ids b09e484e74f4037d — see git history); the strict same-wheel
true-ABBA on clean main is the deciding measurement and lands below the gate.

## Verification gates

- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `pytest tests/test_fused_parity_gate.py`: 21 passed.
- `proofs/verify_pin.py`: 13 pins match (device.h at the main digest; net
  branch diff is this receipt only).
