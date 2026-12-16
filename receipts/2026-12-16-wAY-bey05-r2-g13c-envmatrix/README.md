# BEY-05 r2 — G13C 4B@2048 env-matrix screen: no arm beats ship; >100 tok/s falsified on this boot

Row BEY-05 (M1/M2 beyond parity): push M1 Max (`G13C`) `4B@2048` decode past 100 tok/s
(from 99.39 on `#1135`). This receipt is the queued jw16 env-matrix screen that picks the
BLK/R2S winner before wiring. **Result: negative — `ship` wins; no candidate arm beats it,
and the >100 target is not reachable through any screened variant on this boot.**

## Setup

- Host: jw16 (16-inch M1 Max, `G13C`), boot `5fbcc652`, Linux `7.3.0-*-lab-ARCH`,
  `VK_ICD_FILENAMES=asahi_icd.aarch64.json`, FOREIGN-GPU-USED count=0 for the whole run.
- Wheel: `mlx_omarchy-0.32.4.dev202612160929+dc2c5658` (wt checkout `dc2c5658`, post-#2475/#2476).
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, greedy (`--temp 0`),
  `scripts/bench_decode.py`, prompt sized to `ptok=1921`, `gen_tokens=63` per leg.
- Design: 4 pairs × 5 arms interleaved ABBA (`abba.py`, one fresh subprocess per leg,
  `run-screen.sh` guard receipt `screen-4b2048.log`, guard DONE `clean-completion` 175 s).

## Arms and env

| arm | env |
|---|---|
| ship | (none — shipped defaults) |
| blk6 | `MLX_OMARCHY_SDPA_G13C_BLK=6` |
| blk8 | `MLX_OMARCHY_SDPA_G13C_BLK=8` |
| rnvec4 | `MLX_OMARCHY_RESNORM_VEC4=1` |
| rn32 | `MLX_OMARCHY_RESNORM_VEC4=1` + `MLX_OMARCHY_RESNORM_R2S32=1` |

## Results (`screen-4b2048.jsonl`, `analyze.py`)

| arm | n | mean tok/s | median | min | max | ids digest |
|---|---|---|---|---|---|---|
| ship | 4 | **86.98** | 87.28 | 86.03 | 87.32 | `ec901b0bb6d7d999` |
| blk6 | 4 | 86.83 | 86.91 | 86.49 | 87.01 | `8d16a3902e8f7c05` **DIFFERS** |
| blk8 | 4 | 86.67 | 86.70 | 86.40 | 86.88 | identical |
| rnvec4 | 4 | 79.22 | 79.25 | 78.97 | 79.43 | identical |
| rn32 | 4 | 76.04 | 76.22 | 75.43 | 76.29 | identical |

## Findings

1. **ship is the winner.** blk6/blk8 sit inside leg noise (−0.2%/−0.4%); rnvec4 −8.9% and
   rn32 −12.6% are clear regressions on G13C at this shape. No wiring change is justified;
   shipped defaults stay.
2. **blk6 is not token-identical on G13C** (`8d16a390…` vs ship `ec901b0b…`, all 4 legs
   consistent). The BLK=6 blocked-online-softmax build changes decode output here — not token-identical,
   so ineligible as a default even before the (null) speed case. The screen does not show
   which output is right or whether the divergence is a tie-flip. blk8 is bit-identical but no faster.
3. **The >100 tok/s target is falsified for these arms.** Ship ceiling ~87 tok/s at
   `ptok≈1921`, approximately matching the 2026-12-11 receipt's ~86.1 on boot `b8007c71`
   (that cell is ptok=2048 — the match is approximate because the prompts differ by ~6%) — this is the
   current-main G13C ctx-2048 number, not a boot regression (the 99.39 figure in the row was
   an 11-token-prompt artifact; ptok=11 reads ~100.6). The remaining gap to 100 at ctx 2048
   is a host-stack hypothesis (kernel/Mesa/driver), not yet measured here; this screen shows
   only that none of the screened SDPA-block or ResNorm-geometry env variants closes it.
4. Caveat: the ticket's five arms did not include the lm_head family (`lm16`/`lm16raw`,
   `blk6rn32`/`blk8rn32` remain unscreened); the 2026-12-11 receipt already measured
   `MLX_OMARCHY_LM_R2S32=0` at no gain, so expected value is low.

## Artifacts

`abba.py`, `analyze.py`, `run-screen.sh`, `screen-4b2048.jsonl` in this directory;
upstream copies under `~/scratch/wAY-bey05-r2/` on jw16.
