# 2026-12-17 vibe-rx9070-r21-finish: RX 9070 GFX1201 GDN recur8-staged TBLK 16->32 candidate — FALSIFIED for default-ON (prefill -1.46% mean / -3.41% median, 0-ULP all 13 legs, receipts-only)

Run #22 finishing Run #21 (`vibe-rx9070-r21-finish`). Candidate `bc79cde6e`
(branch `vibe-rx9070-prefill-nonqmm-r21`, one commit on `dbf760acd` =
origin/main at run time): `gated_delta_prefill_recur8_staged.comp` TBLK
16->32, staging-only, bit-exact claim. Strict isolated-venv interleaved ABBA
against origin/main says the gate is not met, so this PR is receipts-only and
the candidate stays OFF default (origin/main TBLK 16 remains the staged route).

## 0. Setup / hygiene

- Host: `jw14m2-linux` (lab Linux side). GPU: AMD Radeon RX 9070
  [1002:7550] at `0001:05:00.0`, RADV GFX1201, Mesa 26.3.1-arch1.3.
- ICD pinned: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
  + `MESA_VK_DEVICE_SELECT=1002:7550!`; the asahi ICD was never loaded
  (verified: both venvs report `device_name: AMD Radeon RX 9070 (RADV
  GFX1201)`, `device_id: 30032`, `driver: radv`).
- Also set per leg: `MLX_OMARCHY_FOREIGN_ICD=1 MLX_OMARCHY_ALLOW_NON_APPLE=1
  MLX_DISABLE_COMPILE=1`; `flock /tmp/m1-gpu.lock` serializes legs; fresh
  process per leg; no `wt-*` worktrees created; `/` kept >= 14G free during
  the run (14G at start, 14G after).

## 1. Wheels and isolated venvs (distinct libmlx md5)

| arm | wheel | sha256 | venv libmlx.so md5 |
|---|---|---|---|
| B = origin/main | `mlx_omarchy-0.32.4.dev202612171108+diag.dbf760acd-cp314-cp314-linux_aarch64.whl` (source commit `dbf760acd`) | `784517ae8bf36845eb8751dffb7302ed8330ec4dc5be1c5950cafde2c11086fb` | `695e19e99de0e5ba2c538c54846fc324` (`/tmp/r21-venvs/base`) |
| A = candidate | `mlx_omarchy-0.32.4.dev202612171137+diag.bc79cde-cp314-cp314-linux_aarch64.whl` (source commit `bc79cde`) | `1fcd8a10da7c57fe510dfc4e865e27dc9861d0d84369c22599b0b65097e2c05f` | `58e24424bcd1247bc79b2252b38eefd5` (`/tmp/r21-venvs/cand`) |

Both venvs: fresh `python3.14 -m venv`, wheel + `mlx-lm
0.31.4.dev132+g94cdcae13` + repo `apply-mlx-lm-patches.sh`. Build receipts:
`/tmp/r21-build-base.log`, `/tmp/r21-build-cand.log` (backend-presence OK,
wheel-stage verified, worker pinned).

## 2. Benchmark design

- Model: `nvythong/Qwen3.8-4B-Distill-mlx-4Bit`, snapshot
  `d3ac95d42bdc150af78561857c7236b3d8520d14` (fully cached).
- Prompt: non-repeating natural-language, 16 distinct sentences cycled to
  exactly N=2048 token ids, `prompt_sha256_16 = e88dc4a99ad5ec7b`;
  32 greedy tokens, `mx.random.seed(0)`, sampler=None.
- Design: 1 discarded warmup + B A A B x3 = 12 timed legs (6 A + 6 B),
  interleaved order `B A A B B A A B B A A B`, one process per leg.
- `MLX_OMARCHY_GDN_RECUR8_STAGED` unset in both arms, so each wheel runs its
  code default (base: staged TBLK 16; candidate: staged TBLK 32).

## 3. Per-leg results (raw: `/tmp/r21/abba-strict.ndjson`)

| leg | arm | prefill_tps | prefill_s | decode_tps | ids_sha256_16 |
|---|---|---|---|---|---|
| 1 | warmup | 3066.568 | 0.6678 | 81.879 | 1dde94333589d748 |
| 2 | B | 3226.907 | 0.6347 | 83.858 | 1dde94333589d748 |
| 3 | A | 3123.893 | 0.6556 | 89.815 | 1dde94333589d748 |
| 4 | A | 3202.910 | 0.6394 | 80.296 | 1dde94333589d748 |
| 5 | B | 2988.289 | 0.6853 | 80.595 | 1dde94333589d748 |
| 6 | B | 3267.190 | 0.6268 | 91.463 | 1dde94333589d748 |
| 7 | A | 3111.710 | 0.6582 | 82.729 | 1dde94333589d748 |
| 8 | A | 3101.975 | 0.6602 | 80.544 | 1dde94333589d748 |
| 9 | B | 3245.464 | 0.6310 | 83.965 | 1dde94333589d748 |
| 10 | B | 3223.798 | 0.6353 | 81.274 | 1dde94333589d748 |
| 11 | A | 3271.225 | 0.6261 | 89.307 | 1dde94333589d748 |
| 12 | A | 3089.418 | 0.6629 | 91.751 | 1dde94333589d748 |
| 13 | B | 3228.717 | 0.6343 | 81.226 | 1dde94333589d748 |

All 13 legs: `ids_first = [8341, 264, 28628]`, `ids_last = [3790, 383, 264]`,
device `AMD Radeon RX 9070 (RADV GFX1201)` — 0-ULP, bit-identical generations
on every leg.

## 4. Verdict

| metric | A (candidate TBLK 32) | B (origin/main TBLK 16) | delta |
|---|---|---|---|
| prefill tok/s mean | 3150.2 | 3196.7 | **-1.46%** |
| prefill tok/s median | 3117.8 | 3227.8 | **-3.41%** |
| decode tok/s mean | 85.74 | 83.73 | +2.40% |
| decode tok/s median | 86.02 | 82.57 | +4.18% |

Gate: default-ON only if >= +3.0% real wall-clock prefill win with zero decode
regression. Prefill is **-1.46% mean / -3.41% median** — the gate is NOT met
(decode shows no regression, +2.40% mean, but that does not rescue a prefill
loss). Decision: candidate `bc79cde` stays off default; receipts-only PR on a
fresh origin/main branch (no stacked unmerged PRs).

Cross-check — Run #21 staged-toggle ABBA on the candidate wheel alone
(`MLX_OMARCHY_GDN_RECUR8_STAGED=1` vs `=0`, same venv, 13 legs,
`/tmp/r21/abba-staged.ndjson`): flag=1 prefill mean 2827.3 vs flag=0 2837.4
(-0.36%), decode +1.34% mean, `ids_sha256_16 = 1dde94333589d748` on all legs.
Consistent: TBLK 32 staging buys nothing on GFX1201.

## 5. Merge gates run on this branch (current origin/main `0d8d5d3`)

- `python3 scripts/ci/fused_parity_gate.py check` -> exit 0
  (`fused-parity: 51 gated kernels, 4 tolerances, 151 unverified`)
- `python3 proofs/verify_pin.py` -> exit 0 (`13 source pins match`)

Housekeeping: `/tmp/r21*`, `/tmp/pip-*` scratch removed on jw14m2-linux after
this PR; `/` back to >= 15G free.
