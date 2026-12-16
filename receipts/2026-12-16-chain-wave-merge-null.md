# Chained replay: one wave schedule per submission (null result), and the head-barrier count

Date: 2026-12-16, 12:26Z to 13:06Z.
Machine: 14-inch M2 Max MacBook Pro (GPU G14C), kernel
`7.3.0-2-20261110.1-lab-ARCH`, system Vulkan driver package
`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`.

## Question

`ddalcu/mlx-serve#1785` adds an offline topological BFS barrier scheduler to
MLX's Metal backend: independent dispatches share one wave and each wave pays
one barrier. The Omarchy encoder already does this for every flush.
`wave_levels_into` (`dep_tracker.h`, `encoder.cpp`) gives each node the
earliest wave after all of its RAW, WAR and WAW sources, and `emit_pending`
records one barrier per wave boundary. It is on for every part
(`wave_sched_default_part`, #915), and `fewest_waves` in `proofs/Replay.lean`
proves no valid assignment needs fewer barriers (#2462).

The open gap was `call_chain`. `replay()` flushes once per chained copy, so
the wave schedule restarts at every copy behind a full head barrier, and work
of copy k+1 can never share a wave with copy k. This receipt measures what
one schedule per submission would save.

## Experiment

Branch `opus/call-chain-merge-experiment`, commit `1e2cd30b7d`:
`replay(cap, inputs, defer_emit)` leaves a copy's nodes buffered when wave
scheduling is on, and `call_chain` defers every copy unless
`MLX_OMARCHY_CHAIN_MERGE=0`. Kicks and the chain tail still emit, so each
submission becomes one greedy wave schedule. The branch also carries the Lean
theorems `merged_order` and `merged_fewest`: the merged schedule orders every
conflicting pair, and its depth is never above the per-copy schedule with head
barriers (0 `sorry`; axioms `propext`, `Quot.sound`).

Workload: `tools/step-shootout/step_cpp` on Qwen3.8-2B-mlx-4Bit, cache length
512, 10 prompt tokens, K=8 copies per `call_chain`. One build for every leg
(`libmlx.so` sha256 `7fbab8e012d8b3626c418d77f4580607c8936edd188f39baf7e40d8d1e19c545`,
`step_cpp` sha256 `bfed58e511845127059193b498862156f6785e090bd92180154bd88ef574ec05`,
`step_pick.mlxfn` sha256 `1a2b78256e999d06f32f90913175b4cf542c1f3fe6e6847ebb8fbb29f63b5519`).
The arms differ only in `MLX_OMARCHY_CHAIN_MERGE`. Graphs were exported with
mlx `0.32.4.dev202612160922+diag.d368394`.

## The barrier counter was one low per mid-submission flush

The first census printed more barriers with the merge (1334.00 against
1341.75 per call at `MLX_OMARCHY_CHAIN_KICK=0`), which `merged_fewest`
forbids. The cause: `emit_pending` records a full barrier at the head of a
mid-submission flush, but never counted it in `barriers_emitted`. Every
per-copy flush of a chain hid one barrier. This branch counts it.
The new test `a mid-submission flush counts its head barrier` fails on
`f8411ea166` (`CHECK( 0 == 1 )`) and passes with the fix.

## Result

Census, 65 tokens, corrected counter:

| regime | arm | barriers per call | submissions per 8 calls | ids |
|--------|-----|-------------------|-------------------------|-----|
| `MLX_OMARCHY_CHAIN_KICK=0` | per copy | 1341.75 | 8 | match |
| `MLX_OMARCHY_CHAIN_KICK=0` | merged | 1341.75 | 8 | match |
| default kicks | per copy | 1348.50 | 62 | match |
| default kicks | merged | 1348.50 | 62 | match |

Matched ABBA, 257 tokens per leg, fresh process per leg. Metric fixed before
the run: mean `wall_ms` over the `"chained":true` rows. Prediction: the arms
overlap. Ids are compared with an eager run of the same graphs.

| leg | regime | arm | ms per chained token | barriers per call | ids |
|-----|--------|-----|----------------------|-------------------|-----|
| 1 | KICK=0 | per copy | 7.4641 | 1374.19 | match |
| 2 | KICK=0 | merged | 7.4665 | 1374.19 | match |
| 3 | KICK=0 | merged | 7.4801 | 1374.19 | match |
| 4 | KICK=0 | per copy | 7.5007 | 1374.19 | match |
| 5 | KICK=0 | per copy | 7.4795 | 1374.19 | match |
| 6 | KICK=0 | merged | 7.4747 | 1374.19 | match |
| 7 | KICK=0 | merged | 7.5067 | 1374.19 | match |
| 8 | KICK=0 | per copy | 7.4857 | 1374.19 | match |
| 9 | default | per copy | 7.3526 | 1381.12 | match |
| 10 | default | merged | 7.3365 | 1381.12 | match |
| 11 | default | merged | 7.3562 | 1381.12 | match |
| 12 | default | per copy | 7.3680 | 1381.12 | match |
| 13 | default | per copy | 7.3662 | 1381.12 | match |
| 14 | default | merged | 7.3610 | 1381.12 | match |
| 15 | default | merged | 7.3882 | 1381.12 | match |
| 16 | default | per copy | 7.3380 | 1381.12 | match |

The arms overlap in both blocks and the barrier counts are equal. The merge
saves nothing on a decode chain. Copy k+1 starts from the token copy k's
argmax wrote, and every copy reuses the recipe's scratch buffers, so the
merged wave boundary lands where the head barrier was. The merge does cut
barriers when copies carry independent work: a synthetic step whose position
branch never reads the token, K=4 in one submission, emitted 53 barriers per
call per copy and 20 merged, with outputs equal to per-token calls. No
`call_chain` graph in use has that shape, so the merge is not on `main`.

## Tests

- Static build on the same machine, sources of this branch: the focused wave,
  chain, replay, kick, barrier and flush cases pass (15 cases).
- Full `omarchy_runtime_tests`: 99 cases, 93 pass, 6 fail. The same build of
  `f8411ea166`: 98 cases, 92 pass, and the same 6 fail at the same lines:
  the board-table check `prefill_budget <= budget`, four allocator cache
  ceilings, and `subs <= kAdds`.
- The shipped build (merge code removed, `libmlx.so` sha256
  `8f94ed78178d4786c0e08a9e4b9a14a5d0f8302850bbb7178cd3f9c0194690d5`), 257
  tokens: 1374.19 barriers per call at `MLX_OMARCHY_CHAIN_KICK=0` and 1381.12
  at default kicks, the per-copy counts above; ids match the eager run.
- `python3 proofs/verify_pin.py` (11 pins match after the `encoder.cpp`
  re-pin), `lake build` in `proofs/`, `python3 scripts/ci/fused_parity_gate.py check`.

## Not measured

- Inkling and other models: `python_step.py` exports `mlx_lm` Qwen graphs only.
- Other boards. Host time of the per-copy wave pass.
