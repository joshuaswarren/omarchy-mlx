# G13C MoE decode submissions: 160000 work-groups

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Vulkan driver: the system
driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`. Model: `mlx-community/Inkling-2-Mini-4bit`,
snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the repository's patch series.

## Question

The G13C row sets `moe_decode_budget` to 60000 work-groups (2026-12-05, when an Inkling-2-Mini decode token took
~29 ms and ~1300 dispatches). A token now takes ~21 ms and 1110 dispatches, and the 60000 budget splits it into 3
submissions. Which budget is fastest now, and does one submission stay under the 33.3 ms per-submission cap?

## Change

`moe_decode_budget` on the G13C row goes from 60000 to 160000. It applies only to decode batches that record a
`GatherQmm*` kernel other than `GatherQmmTile*` and `GatherQmmQ4*`. Dense decode (80000), prefill batches (15000)
and the affine Q4 gather family (`moe_q4_decode_budget`, 20000) keep their budgets.

## Results

Wheel: `mlx_omarchy 0.32.4.dev202612091440+ffc7a50` (`verified=match`), the conv-norm default of #1994.
`MLX_OMARCHY_BATCH_WORK` sets the budget for a whole process, so every arm is its own process: `decode_steady.py`,
3 prompts, 8 warm tokens, then 3 rounds of 64 greedy tokens. Each sweep runs its arms twice, the second pass in
reverse order. Median ms/token per prompt, both passes:

| Budget | chat | code | eng | Submissions per token |
|---|---|---|---|---|
| 60000 (default) | 21.114 / 21.154 | 21.159 / 21.122 | 21.167 / 21.150 | |
| 40000 | 21.240 / 21.292 | 21.291 / 21.301 | 21.289 / 21.321 | |
| 80000 | 20.961 / 20.905 | 20.980 / 20.916 | 20.986 / 20.896 | |
| 120000 | 20.911 / 20.903 | 20.939 / 20.938 | 20.925 / 20.957 | |
| uncapped | 20.733 / 20.761 | 20.714 / 20.727 | 20.749 / 20.764 | |
| 60000 (default), sweep 2 | 21.131 / 21.121 | 21.093 / 21.068 | 21.128 / 21.120 | 3.00 |
| 160000, sweep 2 | 20.687 / 20.708 | 20.697 / 20.701 | 20.753 / 20.728 | 1.00 |
| 200000, sweep 2 | 20.747 / 20.730 | 20.734 / 20.728 | 20.730 / 20.731 | 1.00 |
| uncapped, sweep 2 | 20.708 / 20.688 | 20.707 / 20.690 | 20.741 / 20.722 | 1.00 |

Sweep 1 is `bw-sweep.log`; sweep 2 is `bw-sweep2.log` and `bw2-1.log` to `bw2-8.log`, which also count
submissions per token in a traced decode of the chat prompt. 160000 takes 0.980-0.982 of the default's time per
token. In sweep 2 every process emitted the same tokens for each prompt: `python3 check_digests.py --across
bw2-*.log` checks each run and then requires one digest per prompt across all eight processes, and exits 0. With
one log's digests replaced it exits 1. Sweep 1 logged only each process's summary, in which every process's rounds
agree. `MLX_OMARCHY_WAVE_SCHED=0` in sweep 1 took 21.50-21.58 ms/token, so the wave scheduler stays on.

## Submission GPU time

`bw-anat.sh` profiles one command buffer per tick pair (diagnostics wheel of main ea2f98a, chat prompt, 126
decode tokens) and `buf_spans.py` reads the GPU span of each command buffer in the decode window
(`bw-anat.log`):

| Budget | Command buffers per token | GPU span p50 | p99 | max | GPU busy per token |
|---|---|---|---|---|---|
| 60000 | 2.97 | 7.45 ms | 9.42 ms | 9.47 ms | 21.16 ms |
| 160000 | 0.98 | 21.40 ms | 22.07 ms | 22.21 ms | 20.79 ms |

At 160000 the longest submission took 22.21 ms, under the 33.3 ms cap.

## Tests

`rt-test.sh` runs `omarchy_runtime_tests`, built at 3594509 (this change), on the 16-inch M1 Max with the system
driver. `rt-test.log` is its output and `rt-all.log` is the whole-binary output:

- The two cases that pin the budgets (`submission-cap default resolves per calibrated board` and `work budget
  resolves per device name*`) pass: 2 cases, 104 assertions.
- In the whole binary, 87 of 88 cases pass. The failing case is `dependency-gated barriers keep hazard chains
  correct`, with 5 `barriers_skipped` CHECKs. That case records only fills, copies and `FillF32` dispatches, so the
  MoE decode budget does not apply to it. The same 5 CHECKs failed on main before this change, in the receipts
  `2026-12-05-g13c-moe-decode-budget-60000` and `2026-12-06-g13c-moe-q4-decode-budget-20000`.

## Files

- `bw-sweep.sh`, `bw-sweep.log`: sweep 1. `bw-sweep2.sh`, `bw-sweep2.log`, `bw2-*.log`: sweep 2.
- `bw-anat.sh`, `bw-anat.log`, `buf_spans.py`: the command-buffer spans.
- `rt-test.sh`, `rt-test.log`, `rt-all.log`: the runtime tests.
- `decode_steady.py` (sweep 2's harness), `check_digests.py`. The runners read the work directory from `WORK`; the
  logs show it as `<work>`. `bw-sweep2.sh` as committed stops on a failed decode and ends with the `--across`
  check; the run that produced the logs printed the cross-process digest count instead (last line of
  `bw-sweep2.log`), and its logs pass the committed check.
