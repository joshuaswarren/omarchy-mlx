# Receipt: GFX1201 (RX 9070) `MLX_OMARCHY_DEFER_COMMIT` — 48-leg interleaved ABBA: measured, not established

Date: 2026-12-15. Hardware: AMD Radeon RX 9070 (RDNA4, 56 CU) on the
jwm2 M2 Max aarch64 host over PCIe, `jwm2-linux`,
kernel `7.3.0-2-20261110.1-lab-ARCH`, boot `3f3c8137`, RADV via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`. Wheel
`mlx-omarchy 0.32.4.dev202612151101+91d2d06` (production venv
`/usr/lib/omarchy-mlx/venv`), `MLX_DISABLE_COMPILE=1`, greedy,
EOS suppressed, 128 decode tokens per leg, fresh process per leg.

## Claim

`defer_commits_enabled` stays `G18G`-only; `GFX1201` remains opt-in.
On this board the shipped `{40000, 10000}` `kBatchWorkCalibration`
row folds a decode token into ~7 submissions, so the per-eval commits
still cost measurable time on the host-bound radv emit path — unlike
the M5 rows that already fold a token to a single submit and measured
deferral neutral (0.999x, omarchy-mlx#1615). **Two rounds of
interleaved ABBA (48 legs total) lean the same direction but do not
exclude a null effect at 95%: measured, not established.**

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

## Round 2 (`w7p-9070-defer-abba2`, 8 cycles = 32 legs)

Same wheel/model/window, identical `ids_sha256_16`
`defc185469ffe2f7` on every leg.

| cycle | A pair mean | B pair mean | B/A |
|-------|-------------|-------------|-----|
| 1 | 150.96 | 159.57 | 1.057 |
| 2 | 161.43 | 159.52 | 0.988 |
| 3 | 154.23 | 156.04 | 1.012 |
| 4 | 150.81 | 160.42 | 1.064 |
| 5 | 153.26 | 159.73 | 1.042 |
| 6 | 156.04 | 147.58 | 0.946 |
| 7 | 143.31 | 158.66 | 1.107 |
| 8 | 156.92 | 148.03 | 0.944 |

- Medians: A **155.75**, B **159.73** → ratio **1.026**.
- Means: A **153.37**, B **156.19** → ratio **1.018**.
- Per-cycle B/A mean **1.020**; five of eight cycles favor B;
  the t-interval on the paired ratios (~0.97–1.07) and a
  permutation test do not exclude 1.0.
- B is consistently ~160 except two low outliers (135.0, 134.2);
  A spans 137.6–161.7 — the arms differ mainly in A's downside
  spread, which ambient load can fully account for.

Run log: `m2:/home/joshuawarren/t7/results/w7p-9070-defer-abba2/run.log`.

## Verdict

Pooled 48 legs: mean ratio ~1.015, median ratio ~1.03, both
consistent with a small real gain *or* ambient noise — the paired
analysis never excludes 1.0. **Default stays opt-in.** Enabling by
default would be shipping the noise bar, not the mechanism.

## Notes

- `MLX_OMARCHY_DEFER_COMMIT=1` opts in on any part; `=0` opts out.
- Re-run on a quieter window (or with the emit path instrumented)
  is the honest path back to a default-on claim.
