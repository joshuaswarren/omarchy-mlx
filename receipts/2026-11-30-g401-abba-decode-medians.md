# G401 ABBA decode medians: absolute tok/s from the raw logs

Date: 2026-11-30 (runs ~15:50Z). Lane w7H. This receipt records the absolute
decode tok/s medians behind decode-leaderboard row 10 and its candidate-arm
footnote — the committed G401 receipt records only the A/B deltas, so the
medians themselves are quoted here from the raw logs.

## Source

- Host: jwm1 (13-inch M1, G13G B1, 6 GiB), boot
  `3ae1af3f-c8f7-420b-86ef-05fd3f5b0062` (up since 2026-11-30T11:17:12Z).
- Raw logs: `~/scratch/w7H-g401/abba-2B.jsonl` and
  `~/scratch/w7H-g401/abba-4B.jsonl` on that host.
- Command: `bash ~/scratch/w7H-g401/run_abba.sh 2B 3` and
  `run_abba.sh 4B 3` — a 3-pair ABBA prefill/decode run, packaged Mesa
  (69bde15340) as the base arm vs the candidate package build (1650fc1a33)
  as the cand arm, equal token ids per pair, temperature 0. The arms swap
  the active ICD library (`stage/libvulkan_asahi_{base,cand}.so`); nothing
  else moves.
- Each jsonl record carries `arm`, and `results[]` per ctx with
  `generation_tps` (decode tok/s) and `prompt_tps` (prefill tok/s); n=3
  pairs per (arm, ctx) cell.

## Decode medians (generation_tps, tok/s)

| model | arm  | ctx512 | ctx2048 |
|-------|------|--------|---------|
| 2B    | base | 46.67  | 46.01   |
| 2B    | cand | 47.42  | 45.74   |
| 4B    | base | 21.49  | 17.18   |
| 4B    | cand | 21.81  | 17.01   |

The leaderboard row's Linux arm is the 4B base-arm ctx512 median (21.49);
the candidate-arm footnote numbers are the 2B cand ctx512 (47.42) and 4B
cand ctx512 (21.81) medians.

## Prefill medians (prompt_tps, tok/s)

| model | arm  | ctx512 | ctx2048 |
|-------|------|--------|---------|
| 2B    | base | 427.31 | 445.85  |
| 2B    | cand | 414.57 | 428.32  |
| 4B    | base | 178.18 | 152.88  |
| 4B    | cand | 172.51 | 149.37  |
