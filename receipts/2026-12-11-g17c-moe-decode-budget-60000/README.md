# G17C MoE decode submissions: 60000 work-groups

Date: 2026-12-11. Machine: M5 Max (G17C B1), Borealis Mesa driver, Omarchy Linux.
Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), 128 tokens per leg, `flock /tmp/m5-gpu.lock`.

## Question

The G17C row set only `budget=100000` (initial value matching G14C,
pending calibration), so `moe_decode_budget` fell back to 100000 and
each Inkling-2-Mini decode token split at ~753+240 dispatches into 2
submissions. G13C's earlier calibration showed a *narrower* MoE decode
budget can keep the GPU fed through the host-record window. Which
budget is fastest on G17C?

## Change

`moe_decode_budget` on the G17C row goes from 0 (fallback to budget)
to 60000. It applies only to decode batches that record a `GatherQmm*`
kernel other than `GatherQmmTile*`/`GatherQmmQ4*`. Dense decode
(100000), prefill batches (100000 via prefill fallback) keep their
budgets.

## Results

Wheel: `mlx_omarchy 0.32.4.dev202612110017+411fdc351`
(provenance `verified: match` by the harness; same wheel for every
arm — `MLX_OMARCHY_BATCH_WORK` is a process setting, so each arm is
its own process).

Prompt: "Write a long detailed story about a dragon who learns to
paint, at least 200 words." (36 prompt tokens), 128 greedy tokens.

| Budget | decode tok/s | ids_sha256_16 |
|---|---|---|
| 100000 (default) | 83.58, 82.26, 82.54 | 4ef7c3c89e2ea9d4 |
| 80000 | 83.48 | 4ef7c3c89e2ea9d4 |
| 60000 | 85.25, 85.27, 85.01 | 4ef7c3c89e2ea9d4 |
| 40000 | 85.08 | 4ef7c3c89e2ea9d4 |
| 20000 | 84.04 | 4ef7c3c89e2ea9d4 |

(The cap-off arm was swept earlier in the session on a different
prompt and is not comparable here.)

Leg order (each leg its own process under `/tmp/m5-gpu.lock`,
`MLX_DISABLE_COMPILE=1`): the default legs 83.58 and 82.26 flank an
unrelated `MLX_OMARCHY_INKLING_MG_BATCH` experiment on the same wheel
and prompt earlier in the session; the budget sweep then ran forward
60000 -> 40000 -> 20000, followed by 80000 -> 60000 -> default -> 60000
(second and third 60000 legs). Every 60000 leg
(85.25 / 85.27 / 85.01) exceeds every default leg
(83.58 / 82.26 / 82.54) and every >= 80000 leg, so the ranking does not
depend on ordering or thermal drift within the run.

Median 60000: 85.25 vs 82.54-83.58 at 100000 — **+2.8% decode**, and
every arm emitted the identical 128 token ids
(`ids_sha256_16=4ef7c3c89e2ea9d4`). The knee is broad: 40000-60000 sit
on the same plateau; 80000 falls back to baseline and 20000 loses part
of the gain — the same shape as G13C's 60000 calibration
(receipts/2026-12-05-g13c-moe-decode-budget-60000): splitting once more
mid-eval keeps the GPU fed through the host-record window, while too
many splits pay submit overhead.

Note: G13C's later recalibration (receipts/2026-12-09-g13c-moe-decode-
budget-160000) moved that board to 160000 ≈ one submission per token.
On G17C the opposite direction wins — uncapped/one-submit is slowest
here — so the 60000 row is genuinely board-specific, not a stale copy
of G13C.

## Tests

`overlay/tests/omarchy/test_runtime.cpp` pins the new row:
`batch_work_budget("Apple M5 Max (G17C B1)", false, true) == 60000`
with dense decode and prefill still at 100000. The ceiling loop's
per-board bound on `row.budget` is unchanged (G17C stays 100000);
`moe_decode_budget >= 5000` holds.

## Files

- `overlay/mlx/backend/omarchy/encoder.h`: the G17C row.
- `overlay/tests/omarchy/test_runtime.cpp`: the three new CHECKs.
- Harness: `~/scratch/w7x-abba/scripts/bench_decode.py` on the bench
  host (provenance-stamped, `--wheel` asserts the loaded libmlx.so
  hash against the claimed wheel).
