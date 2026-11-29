# DEC-09 re-screen negative — G13G SDPA split PV + BK=64 on current main (wAX, 2026-11-29)

Row: DEC-09 (M1/M2). Re-screen ordered by Main because `origin/main` is ~170
commits past the jwm1 installed wheel (`0.32.4.dev202611271621+aeb462a`) and
carries post-screen G13G decode work (#1175 fused prologue norm +2.66%,
#1176 batch-work 20000→35000 +1.47%). Question unchanged: does
`sdpa_decode_split_pv_max_keys("G13G") = 0` still hold, does PV ± BK64 close
the 0.40–0.62 ms/tok gap?

**Answer: still no.** On a wheel built from `origin/main` `a1f4e4cb`
(`0.32.4.dev202611290153+a1f4e4c`), PV (B) and PV+BK64 (C) never win at
ctx512 or ctx2048 on either model. The `PV = 0` gate stays. Supersedes the
w7H receipt (`receipts/2026-11-27-dec09-g13g-pv-bk64-negative.md`), whose
verdict carries over unchanged — including the loss of its ctx128
micro-window.

## Screen

13-inch M1 (G13G, 8-core, `jwm1`), wheel unpacked to a side dir and armed
via `PYTHONPATH` per leg (installed venv untouched), 5-pair interleaved
arms, greedy 64 tokens, ids digest per leg. Arms: **A** unset,
**B** `MLX_OMARCHY_SDPA_SPLIT_PV=1`, **C** `SPLIT_PV=1 + SPLIT_BK64=1`.
Runner: `jwm1:~/scratch/wAX-dec09/pv-screen.py` (w7H harness + ctx arg);
raw log `jwm1:~/scratch/wAX-dec09/screen.log`.

### Medians (tok/s), `%` = arm vs A

| model | ctx | A | B vs A | C vs A | ids |
|---|---|---:|---:|---:|---|
| 2B | 128 | 56.796 | −1.63% | −0.27% | identical |
| 2B | 512 | 55.45 | +0.29% | −0.05% | identical |
| 2B | 2048 | 56.066 | −1.12% | −1.37% | identical |
| 4B | 128 | 28.364 | +0.14% | +0.22% | identical |
| 4B | 512 | 27.393 | −1.65% | +0.18% | identical |
| 4B | 2048 | 25.637 | −0.35% | −1.14% | identical |

Greedy ids bit-identical across all 90 legs — exact re-plans, pure time.

## Findings

1. **The row's targets fail again**: at ctx512+2048 the best arm result on
   either model is +0.29% (2B/512, B) — inside noise — and C loses at 2048
   on both models (−1.37%, −1.14%). Nothing approaches the 0.40–0.62 ms/tok
   (~1–2% at these rates) the row needs.
2. **The w7H ctx128 micro-window is gone**: w7H measured C +3.35% (2B) /
   +1.68% (4B) at ctx128; on `a1f4e4c` the same arms read −0.27% / +0.22%.
   The #1175 fused prologue norm likely absorbed whatever the 3-block BK64
   split was winning there. The only residual PV signal left in the old
   screen is dead; no cap worth shipping exists at any context length.
3. **Deltas collapsed toward zero overall** (w7H: −0.78..−5.25% at
   ctx≥512; now −1.65..+0.29%) — the baseline moved, not the verdict.
4. `sdpa_decode_split_pv_max_keys("G13G") = 0` is correct on current main.
   No PR, no gate change.

## Run mechanics

Six `gpu-turn` turns on jwm1 (~30 min each, `--lease` to the runner pid),
02:05–02:26Z. Wheel built on-host from `jwm1:~/src/omarchy-mlx-wAX-dec09`
(worktree @ `a1f4e4cb`, `MLX_VERSION=0.32.3`), unpacked via
`python3 -m zipfile` to `~/scratch/wAX-dec09/mlx-new` — the
`jwm1-wheel.sh` unpack target stayed empty, a script gap worth noting for
the next lane. `HF_HUB_OFFLINE=1`, `MLX_DISABLE_COMPILE=1`.
