# DEC-33 decode scorecards on the M6 mini (G18G), 2026-11-30

Protocol: `tools/perf-grid/ctx-ab-405.py` on the M6 under the gpu lock,
bare json filenames, one process per row, GPU profile trace beside each run.
M6 boot pin: `48c5034a-bdf9-48ca-a3f5-b0f8d56b01f7` (the post-wAX chainload boot).
Wheel on the M6: `mlx 0.32.4.dev202611181701+83c` - the M6's installed venv is the
Nov 18 build, NOT the Nov 27/30 production wheel the 16-inch rows used. These
numbers are the G18G path's baseline on that older wheel; they are not comparable
to the 16-inch (G13C) numbers without a wheel catch-up on the M6.

## Measured decode medians (tok/s)

| model | ctx | rounds | median | max |
|---|---|---|---|---|
| Qwen3.8-2B mlx 4bit | 512 | 8 (x8 rows) | 6.58-6.61 | 6.63 |
| Qwen3.8-2B mlx 4bit | 2048 | 8 (x8 rows) | 6.43-6.53 | 6.59 |
| Qwen3.5-4B-MLX-4bit | 512 | 14 | 4.07 | 4.11 |
| Qwen3.5-4B-MLX-4bit | 2048 | 14 | 4.02 | 4.04 |
| Qwen3.5-4B-MLX-4bit | 512 | 30 | 4.06 | 4.09 |
| Qwen3.5-9B-MLX-4bit | 512 | 10 | 2.88 | 2.89 |
| Qwen3.5-9B-MLX-4bit | 2048 | 10 | 2.86 | 2.87 |
| Qwen3.5-9B-MLX-4bit | 512 | 22 | 2.87 | 2.89 |

## Two caveats recorded with the numbers

1. Rep counts: the rows labelled r23/r46/r40 ran 8 rounds each, because the
   runner staged on the M6 at that time hard-coded 8 reps and only the label
   carried the intended count (the r30/r22 redo rows and the 4B/9B 512+2048 rows
   ran their real rep counts). The rows that claim 20-minute class are the ones
   with 14/30/22/10 rounds: the 4B 512+2048 (1364 s) and 9B 512+2048 (1662 s)
   pairs plus the two redo rows.
2. Wheel: the M6's venv is the Nov 18 build; a wheel catch-up on the M6 is needed
   before any M6-vs-Mac speed comparison is meaningful.

## Receipts

- Run jsons: this directory (`m6-*.json`, one per row). Each run also has
  a `windows.jsonl`, `prof.ndjson` and `run.log` in the lab evidence store,
  plus a guard receipt log.
- The 16-inch (G13C) counterpart of this series is in the lab receipts index.
