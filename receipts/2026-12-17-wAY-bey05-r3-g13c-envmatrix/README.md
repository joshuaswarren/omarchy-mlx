# BEY-05 r3 — G13C 4B@2048 env-matrix re-screen on current main: ship wins again; >100 tok/s falsified twice

Row BEY-05 (M1/M2 beyond parity): push M1 Max (`G13C`) `4B@2048` decode past 100 tok/s
(from 99.39 on `#1135`). r2 (`2026-12-16-wAY-bey05-r2-g13c-envmatrix`, wheel `dc2c5658`)
showed ship wins and >100 is unreachable through the screened env variants. This receipt
re-runs the screen on the current-main wheel `5994386f6b` (46 commits newer, including
the #2481 SDPA decode barrier work and the #2301 BLK=4 default) to confirm the r2 verdict
still holds and to cover the `lm_head` R2S16/R2S32 family the r2 screen skipped.

**Result: negative — `ship` wins again. No arm beats it, no arm is token-identical *and*
faster, and the >100 tok/s target is falsified on this wheel too.**

## Setup

- Host: jw16 (16-inch M1 Max, `G13C`), Linux `7.3.0-6-2-egpu-ARCH` (preflight-enforced),
  `pmp_overlay` absent, no `/etc/lab-pin.off`. Idle-guard ticket submitted 10:24:27Z,
  DONE `clean-completion` after 257 s; FOREIGN-GPU interference none (guard-held lock).
- Wheel: `mlx_omarchy-0.32.4.dev202612171014+5994386f6b` built from the exact
  `origin/main` tip (`MLX_OMARCHY_SOURCE_COMMIT=5994386f6b`), alias `mlx` wheel same
  version; `mlx-lm 0.32.2`. `scripts/bench_decode.py --wheel` provenance gate verified
  the installed wheel on every leg (rc=0 everywhere).
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, greedy (`--temp 0`),
  `scripts/bench_decode.py`, EOS suppressed, prompt `w7b-ab-prompt-ctx2048.txt`
  (`ptok=1921`) / `ctx512.txt` (`ptok=451`).
- Design: `4b2048` = 4 pairs × 4 arms interleaved ABBA; `4b512` and `9b2048`
  (`Qwen3.5-9B-4bit`) = 3 pairs × 2 arms (`ship`,`lm16`) regression cells.
  One fresh subprocess per leg (`run-abba.py`), guard receipt `receipt-r3.log`,
  machine records `results-r3.jsonl` (28 legs, all rc=0).

## Arms and env

| arm | env |
|---|---|
| ship | (none — shipped defaults) |
| blk6 | `MLX_OMARCHY_SDPA_G13C_BLK=6` |
| blk8 | `MLX_OMARCHY_SDPA_G13C_BLK=8` |
| lm16 | `MLX_OMARCHY_LM_R2S32=0` (opt out of the shipped R2S32 `lm_head` path) |

## Results (`results-r3.jsonl`)

4B @ ctx2048 (`ptok=1921`, 63 gen tokens, 4 legs/arm):

| arm | mean tok/s | median | min | max | ids digest |
|---|---|---|---|---|---|
| ship | **88.87** | 88.79 | 88.64 | 89.25 | `ec901b0bb6d7d999` |
| blk6 | 87.89 | 87.88 | 87.35 | 88.45 | `8d16a3902e8f7c05` **DIFFERS** |
| blk8 | 88.20 | 88.21 | 87.96 | 88.44 | identical |
| lm16 | 87.96 | 87.96 | 87.52 | 88.41 | identical |

Regression cells (3 legs/arm):

| cell | arm | mean tok/s | ship mean | ids |
|---|---|---|---|---|
| 4b512 (`ptok=451`, 127 gen) | ship | 97.21 | — | `4e37a371a63d9050` |
| 4b512 | lm16 | 96.72 (−0.5%) | 97.21 | identical |
| 9b2048 (`ptok=1921`, 63 gen) | ship | 56.48 | — | `9ad473b7f1a465e9` |
| 9b2048 | lm16 | 56.32 (−0.3%) | 56.48 | identical |

## Findings

1. **ship wins on current main.** blk6 −1.1%, blk8 −0.7%, lm16 −1.0% vs ship — all
   outside or at the edge of leg noise and all slower. No wiring change is justified;
   shipped defaults stay. This confirms the r2 verdict on a wheel 46 commits newer.
2. **blk6 token-divergence reproduced deterministically.** `MLX_OMARCHY_SDPA_G13C_BLK=6`
   produces ids digest `8d16a3902e8f7c05` on *both* wheel `dc2c5658` (r2) and
   `5994386f6b` (r3) — the same non-ship output across two builds, so the divergence is
   a stable property of the BLK=6 blocked-online-softmax path on G13C, not wheel noise.
   That makes it a correctness-relevant finding, not just a perf null: the env stays
   opt-in and off by default.
3. **lm16 (`MLX_OMARCHY_LM_R2S32=0`) is bit-identical everywhere and consistently
   slower** (−1.0% at 4B@2048, −0.5% at 4B@512, −0.3% at 9B@2048). The shipped R2S32
   `lm_head` default is confirmed on G13C; the row's `device.h` G13C-exclusion worry is
   already resolved on main (`qmm_lm_r2s32_default` covers G13C).
4. **>100 tok/s remains falsified at ctx≈2048.** Ship ceiling here is ~88.9 tok/s at
   `ptok≈1921` (r2 measured 86.98 on the older wheel — same host, same prompt, ~+2%
   cross-session drift). Consistent with the decode bandwidth ceiling for a ~4-bit 4B
   model on M1 Max (~400 GB/s); the 99.39 figure in the row was an 11-token-prompt
   artifact (ptok=11 still reads ~100). The remaining gap is a host-stack question
   (kernel/Mesa/driver), not an env-matrix one.
5. Caveat: `ptok=1921`, not 2048 — the ctx2048 prompt file tokenizes to 1921 tokens;
   same prompt as r2 so the cells are comparable. `blk6`/`blk8` were not carried into
   the regression cells (only the closest-to-ship arm `lm16` was); r2 already showed
   the BLK envs are within noise at 512/9B shapes.

## Artifacts

`run-abba.py`, `run-screen.sh`, `results-r3.jsonl`, `SHA256SUMS`, `receipt-r3.log`
(guard log) in this directory; upstream copies under `~/scratch/wAY-bey05-r3/` on jw16.
