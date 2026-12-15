# Receipt: GFX1201 (RX 9070) `MLX_OMARCHY_DEFER_COMMIT` — interleaved ABBA, ids identical

Date: 2026-12-15. Hardware: AMD Radeon RX 9070 (RDNA4, 56 CU) on the
jwm2 M2 Max aarch64 host over PCIe, `jwm2-linux`,
kernel `7.3.0-2-20261110.1-lab-ARCH`, boot `3f3c8137`, RADV via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`. Wheel
`mlx-omarchy 0.32.4.dev202612151101+91d2d06` (production venv
`/usr/lib/omarchy-mlx/venv`), `MLX_DISABLE_COMPILE=1`, greedy,
EOS suppressed, 128 decode tokens per leg, fresh process per leg.

## Claim

`defer_commits_enabled` now defaults on for `GFX1201` (previously
`G18G`-only; opt-in everywhere else). On this board the shipped
`{40000, 10000}` `kBatchWorkCalibration` row folds a decode token
into ~7 submissions, so the per-eval commits still cost measurable
time on the host-bound radv emit path — unlike the M5 rows that
already fold a token to a single submit and measured deferral
neutral (0.999x, omarchy-mlx#1615). **The measured advantage below
is provisional: round-1 data does not separate the arms from noise.
A 32-leg round 2 is queued (`w7p-9070-defer-abba2`); if it also
fails to separate, this default reverts to opt-in.**

## Measurement

`scripts/defer_commit_abba.py --arm-env MLX_OMARCHY_DEFER_COMMIT
--a unset --b 1` on `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (snapshot
`0867d98b`), 4 ABBA cycles = 16 legs, run as idle-guard ticket
`w7p-9070-defer-abba` (m2-gpu.queue, dev=9070). Arm A is the shipped
default (`DEFER_COMMIT` unset), arm B sets `=1`.

| leg | arm | decode tok/s |
|-----|-----|--------------|
| 0   | A   | 140.01 |
| 1   | B   | 159.52 |
| 2   | B   | 156.78 |
| 3   | A   | 139.50 |
| 4   | A   | 147.63 |
| 5   | B   | 154.56 |
| 6   | B   | 139.88 |
| 7   | A   | 159.83 |
| 8   | A   | 139.45 |
| 9   | B   | 138.66 |
| 10  | B   | 155.34 |
| 11  | A   | 148.71 |
| 12  | A   | 161.59 |
| 13  | B   | 160.37 |
| 14  | B   | 132.89 |
| 15  | A   | 148.12 |

- `ids_sha256_16` `defc185469ffe2f7` identical on all 16 legs —
  deferral changes submission timing, never arithmetic.
- Provenance identical across legs (`verified=match`,
  `provenance_mixed=false`).

## Statistics (reviewer recompute, omarchy-mlx#2460)

- Medians: A **147.87**, B **154.95** → ratio **1.048**.
- Means: A **148.10**, B **149.75** → ratio **1.011**.
- Per-cycle B/A (two-leg means): 1.132, 0.958, 1.020, 0.947 —
  two of four cycles favor B.
- Exact permutation test on the median difference (12,870 splits):
  one-sided **p = 0.27**; bootstrap 95% CI for the median ratio
  0.93–1.12.
- The board is ambient-load noisy (legs 132.9–161.6, ~20% spread);
  ambient drift between windows, not the arm, explains the size of
  the median gap.

Run log: `m2:/home/joshuawarren/t7/results/w7p-9070-defer-abba/run.log`.

## Notes

- `MLX_OMARCHY_DEFER_COMMIT=0` still opts out; the per-part default
  is the only change.
- Round-2 (`w7p-9070-defer-abba2`, 8 ABBA cycles = 32 legs, same
  wheel/model/window) is queued to tighten the estimate before merge.
