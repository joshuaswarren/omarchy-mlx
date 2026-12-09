# Inkling-2 MTP: plain decode while rounds lose

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), Borealis Vulkan `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`.
Wheel: diagnostics build of main ea2f98a, `mlx_omarchy 0.32.4.dev202612090843+diag.ea2f98a` (`verified=match`,
libmlx.so `bb89f9ca1584683f`), profiler off. mlx-lm 0.32.0 with main's patch series. Model:
`mlx-community/Inkling-2-Mini-4bit`, snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, with `mtp.safetensors`.
All runs used one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`).

## Question

On this machine `mtp_generate_step` on main is faster than plain greedy decode only on code (0.84x of plain
decode's time per token). On the other seven prompts it is 1.17x to 1.37x slower. Can MTP mode decode plain steps
where rounds lose, keep plain decode's token ids, and keep most of the code gain?

## Change

- `_DraftLength` times plain steps and rounds. With the gate on (the default; `MLX_OMARCHY_MTP_GATE=0` turns it
  off), decode alternates plain stretches and runs of MTP rounds. The round after a stretch starts a run and is not
  timed, because it also pays for leaving plain decode. A run ends once it has 2 timed rounds and its latest 8
  rounds return fewer tokens per plain-step time than one. The stretch doubles from 8 to at most 64 steps after a
  run that ended at once, and goes back to 8 after a longer run.
- A round's cost in plain steps is a least-squares line through the timed rounds, anchored by this machine's fit
  over the 8 prompts: 1.60 + 0.366 k plain steps for a round that drafts k tokens. The old model was 1 + 0.18 k.
- Plain stretches run `generate_step`'s route: its greedy head (`_greedy_head`) and its pipelining (the next
  step is queued before the host reads the current token). The taps of every fed row go to the draft context
  after the stretch.
- The generator yields Python ints, as `speculative_generate_step` does. On this backend an eval that the caller
  makes between pipelined steps waits for the step in flight. `int(y[0])` on a yielded `mx.array` took plain steps
  from 21.6 to 32.2-32.8 ms/token (`plain-loop.log`).
- `_greedy_head` returns None for a model without `.model` or `.args`. The micro model of the NVFP4 MTP runtime
  check has neither, and the check failed with `AttributeError` once MTP asked for the head (`rt-check.log`).

## Results

`gate_speed.py`, 8 prompts x 256 greedy tokens, plain decode and MTP in each process after one warm pass of each.
Legs A B B A: A is main's MTP (`mtp.py` sha256 `cadcda08...`), B is this branch's (`3d1bb6b1...`, the committed
`mtp.py`), loaded through `PYTHONPATH` over the same venv. MTP ms/token, with that process's plain decode
ms/token in parentheses:

| Prompt | run 1, A | run 2, B | run 3, B | run 4, A | B mean / A run 4 | B plain tokens |
|---|---|---|---|---|---|---|
| code | 19.77 (22.86) | 19.79 (22.37) | 19.48 (22.28) | 18.70 (22.23) | 1.050 | 121, 121 |
| chat | 30.36 (22.29) | 23.70 (22.29) | 23.86 (22.29) | 30.62 (22.21) | 0.777 | 188, 188 |
| sql | 29.58 (24.31) | 23.43 (22.31) | 23.79 (22.38) | 26.39 (22.36) | 0.895 | 153, 145 |
| story | 31.70 (23.83) | 23.63 (22.16) | 23.62 (22.20) | 28.39 (22.25) | 0.832 | 158, 158 |
| facts | 28.67 (22.63) | 23.85 (22.11) | 23.88 (22.18) | 28.15 (22.15) | 0.848 | 200, 200 |
| steps | 29.98 (22.25) | 24.33 (22.12) | 24.25 (22.18) | 29.95 (22.20) | 0.811 | 195, 195 |
| french | 28.33 (22.22) | 23.67 (22.26) | 23.72 (22.27) | 28.28 (22.26) | 0.838 | 198, 198 |
| compare | 28.01 (22.24) | 23.68 (22.17) | 24.16 (22.27) | 28.26 (22.21) | 0.846 | 209, 195 |

Every run of both legs emitted plain decode's token ids on every prompt (`first_divergence` null). Run 1 had a
slow period: its plain decode on sql and story also ran at 24.3 and 23.8 ms/token, against 22.2-22.4 elsewhere.
The sum of the 8 prompts' MTP ms/token is 186.4 with the gate and 218.8 for main in run 4 (0.852x), or 222.6 with
run 1 in the mean (0.838x). Against the plain decode sum (178.1), MTP mode goes from 1.25x to 1.05x. On code the
gate takes 0.88x of plain decode's time, against main's 0.84x (run 4) and 0.86x (run 1).

## Rejected variant: end a run when its first round accepts no draft

`missed-first-round/`: the same A B B A run with `missed-first-round/gate_mtp.py`, which ends a run at once when
its untimed first round accepts no draft. Against the gate above, it took 1.5-4.5% less MTP time per token on six of
the other seven prompts, 0.5% more on french, and 7.7% more on code (21.14 against 19.64 ms/token)
(`missed-first-round/summary.txt`). The offline replay over main's round trace (`round_trace.py`,
`round-trace.log`, `gate_policy.py`, `gate-policy.txt`: rows `keep1` and `keep0` at `MIN2`) predicted no loss on
code. The replay keeps each round's k from main's run, and the gate's k differs.

## Pipelining stall

`plain_loop.py`, 96 tokens of the french prompt, each variant twice, ms/token from the first token to the last.
The MTP rows ran an earlier revision of this branch, which still yielded `mx.array` tokens.

| Log label | Variant | rep 0 | rep 1 |
|---|---|---|---|
| `gen` | `generate_step` | 24.91 | 21.88 |
| `loop` | plain loop, `.item()` per token | 21.65 | 21.79 |
| `loop+cap` | same, tap capture on | 21.68 | 21.75 |
| `loop+st` | same, on `generation_stream` | 21.65 | 21.71 |
| `loop+idx` | same, plus `int(mx.array([t])[0])` per token | 32.65 | 32.20 |
| `mtp-plain` | MTP generator, plain stretches only, `int(y[0])` | 32.79 | 32.32 |
| `mtp-item` | MTP generator, plain stretches only, `y.item()` | 21.93 | 21.94 |

All variants emitted the same ids.

## Runtime check

`rt-check.sh`, `tests/test_mlx_lm_mtp_stream_and_patch_drift.py --require-runtime` on the GPU (`rt-check.log`):

- main's test file and MTP patch, the venv's `mlx_lm`: pass, tokens `[19, 6, 28, 4, 25, 7, 28, 4, 25, 7]`.
- this branch's test file and MTP patch, `mlx_lm` with the guarded `_greedy_head` lines: pass, the same tokens.
- the same without the guard: `'_MiniNvfp4GlobalScaleModel' object has no attribute 'model'`.

## Files

- `gate-speed.sh`: the lab row; `gate_speed.py`: the speed probe (prints the `mlx_provenance.py` line through
  `provenance_gate.py` first); `gate_summary.py`: the per-prompt summary.
- `final/`: the run in the table (`gate-speed.log`, one `runN-LEG.jsonl` per run, `summary.txt`). Its runtime
  check tail failed before the guard existed; `rt-check.log` is the run after it.
- `missed-first-round/`: the rejected variant's run, its `gate_mtp.py`, and its summary. That row ran
  `gate-speed.sh` without the runtime check tail.
- `plain_loop.py`, `plain-loop.log`: the pipelining stall.
- `round_trace.py`, `round-trace.log`, `gate_policy.py`, `gate-policy.txt`: main's per-round trace on code, chat
  and sql, and the offline policy replay.
- `rt-check.sh`, `rt-check.log`: the runtime check.

The logs show the lab user's home directory as `~/`.
