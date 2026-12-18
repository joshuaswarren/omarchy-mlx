# RTX 5060 Ti prefill: budget 10000 to 3000, +1.8% to +32.1% prefill tok/s on four models, logprobs identical

Date: 2026-12-18. Device: NVIDIA GeForce RTX 5060 Ti 16 GB (ADTLINK UT4G eGPU over Thunderbolt), Vulkan driver 620.73.04, no display attached, one boot. All comparisons are between release wheels built from the same main commit (`56636e1824`, which includes the dense-budget change) that differ only in the RTX 5060 Ti row of `kBatchWorkCalibration`; no environment override is set in them. Every leg printed `verified=match` against its own wheel.

## Result

The prefill field of the RTX 5060 Ti row goes from 10000 to 3000. The dense (30000), nvfp4 MoE (80000) and affine-Q4 MoE (20000) fields and every other board are unchanged.

Row-built confirmation, base wheel (A) against the 3000 wheel (B), 5 rotated rounds per cell after one discarded warm leg, median `prefill_tps`:

| Model (4-bit) | ctx512 B/A | ctx2048 B/A | 5000 instead of 3000, ctx512 / ctx2048 |
|---|---|---|---|
| Qwen3-4B | +7.08% | +1.83% | +5.19% / +0.88% |
| Qwen3.8-9B | +9.48% | +8.59% | +4.65% / +3.25% |
| Qwen3.5-2B | +24.97% | +28.73% | +13.92% / +19.24% |
| Qwen3.5-0.8B | +32.11% | +22.26% | +22.43% / +20.43% |

B is above A in every round of every cell, and 3000 beats 5000 in all eight cells. Two independent reruns reproduce it: a twin-control run (4B +6.77% / +3.83%, 2B +26.79% / +28.42%, 0.8B +32.35% / +29.36%) and a 256-token run (2B +26.77% / +28.46%). In absolute terms the 2B saves about 188 ms of prefill at ctx512 and 604 ms at ctx2048.

## Numerics

Scheduling only: the budget decides where prefill is cut into submissions and into tile pieces, each submission waits on the previous one, and the tile pieces cover disjoint output tiles. Verified on both wheels, not assumed: the hash of the full float32 logprob vector at every one of 128 decode steps is identical for base and 3000 in all 8 cells (`data/parity.txt`), with equal greedy ids. The prefill result feeds every decode step through the KV and state caches, so a prefill difference would show there.

## What it costs: a fixed start-of-decode cost, not a slower decode

Steady-state decode is unchanged, but the first decode steps after a faster prefill cost a fixed ~14 to 17 ms on Qwen3.5-2B. At 64 decode tokens that reads as -4.8% / -5.7% tok/s (ctx512 / ctx2048); at 256 tokens it reads as -1.7% / -1.3%; the extra time is 13.8, 16.7, 16.9 and 14.0 ms in the four measurements, independent of token count (`data/time-accounting.txt`). Against it, prefill saves 188 and 604 ms, a net 170 to 587 ms per request on the 2B. The 4B and 9B show no decode change (4B -0.2% / -1.0%, 9B -0.05% / -0.2% over 64 tokens); the 0.8B moves by -2% to +13% inside a noise floor of about 4% (its identical twin build differs from base by +3.8% at ctx512). An identical twin build of base differs from base by at most 0.7% on the 2B and 0.5% on the 4B, so the 2B deficit is the row and not the wheel. **The cause of the fixed cost is not identified.** The decode profile of the 2B has no prefill-class kernel in decode and cuts decode at the dense budget (`data/profile-2b-*.txt`), so it is not the batch class. A clock-ramp effect fits a fixed cost, but I did not test it.

## Why 3000

Environment doses of `MLX_OMARCHY_BATCH_WORK` on prefill alone (`data/env-dose-*.tsv`, tables in `data/tables.txt`) improve monotonically from 10000 down to a plateau: the 2B and 0.8B peak at 1500 to 3000, the 4B at 2000 to 3000, and the 9B prefers 5000 to 7500 (its 3000 result is noisy there). 3000 is positive on all four models and both prompt lengths when built into the row. The environment arms overstate the gain on the larger models because the override also lowers the dense budget, which acts during prefill too (the explicit-10000 control beats the shipped row by +7% to +11% on the 4B and 9B at ctx512), so the row-built numbers above are the ones to use: the 4B gains +7.1%, not the +15.8% the environment arm showed.

## A finding about the dense-budget change

The wheel with the previous dense budget (15000) prefills faster than main (30000) in 8 of 8 cells, by +1.7% to +11.5% (`data/rowbuilt-4-wheels-64-tokens.tsv`; that run was noisy because other jobs ran on the same host CPUs), and decodes slower (-5.0% on the 9B, -12.5% to -15.4% on the 0.8B), which confirms the decode gain of the dense change. So the dense budget also bites in prefill, and the previous change cost prefill about 8% on average (+1.7% to +11.5% by cell) on main. The mechanism is not identified; the 3000 prefill field here is measured against main as it stands and includes that effect.

## Limits

- Not measured: models smaller than 0.8B, dense models above 9B, MoE models (the prefill field also budgets MoE tile prefill, so this change applies there untested), and prompts beyond 1930 tokens.
- One pinned prompt, a repeated sentence, so greedy ids coincide across the 9B and 0.8B raw-prompt cells; the logprob comparison is the numerics evidence. Decode legs are 64 tokens (256 for one run).
- The mechanism of the dense-budget effect on prefill and of the fixed decode cost is not identified.
- The host shares CPUs with other jobs. The first row-built run was noisy; the confirmation, twin-control and 256-token runs are tight (per-round spreads of a few percent).
- Release wheels were built in a RAM-backed directory from an archive of the base commit with only the row edited; the base and a twin build of it share a build stamp because they were built in the same minute.

## Reproduce

`scripts/make_variant_sources.py` makes the edited source archives, `scripts/build-wheel-ticketless.sh` builds a wheel from one, `scripts/rowbuilt-compare.sh` runs the interleaved comparison (arms and rounds from the environment), `scripts/rowbuilt-parity.sh` the parity runs, and `scripts/env-dose-sweep-*.sh` the environment doses. `scripts/pf_table.py DIR rb 5 prefill|decode` rebuilds the tables from the per-leg logs, `scripts/parity_table.py` the parity table, `scripts/decode_classes.py`, `scripts/token_submits.py` and `scripts/prefill_submits.py` read a `MLX_OMARCHY_GPU_PROFILE` trace. `tests/test_rtx5060ti_batch_work_row.py` (runs in CI) pins the row, its comment and the runtime assertion to one value; `scripts/prefill_budget_row_check.cpp` checks the row against the production `encoder.h` (`g++ -std=c++20`, headers only).
