# Cross-Mac decode leaderboard (2B / 4B, Linux vs macOS)

One table, every Mac's latest paired decode card rows, ranked worst gap first
(`Linux/macOS` decode ratio, ascending; both columns are decode **tok/s**).
macOS columns come from receipts that pair both sides; single-arm newer rows
are footnotes, never silently mixed. Every cell cites a receipt path that
exists in the private receipts repo (`receipts/...`, joshuaswarren/
omarchy-mplus-private) or, for the two audit-card paths, the studio scratch
file the audit card itself records. Regenerate with
`scripts/refresh_decode_leaderboard.py` (rows: `scripts/leaderboard_rows.tsv`;
`--check` verifies receipts and numbers without writing). Models: 2B = Qwen3.8-2B-mlx-4Bit, 4B =
Qwen3-4B-Instruct-2507-4bit unless the cell says otherwise.

<!-- LEADERBOARD:BEGIN -->
| Rank | Mac | Linux dec tok/s | macOS dec tok/s | ratio | 2B or 4B | ctx | Receipt path |
|---|---|---|---|---|---|---|---|
| 1 | M6 | 3.38 | 128.17 | **0.026** | 2B | 512 | receipts/2026-11-24-m6-linux-macos-gpu-table.md (same-box pair) |
| 2 | M5 Max | 41.665 | 220.36 | **0.189** | 2B | 512 | receipts/2026-11-23-m5-macos-mlx.md (the receipt's own method-matched wall pair (line 60: macOS 220.36 vs Linux 41.665); was a ~220 backlog reference for macOS) |
| 3 | M2 Max 14" | 61.61 | 99.87 | **0.617** | 4B | 512 | receipts/2026-11-24-gapo-m2max-9b-cells.md (rel38 cells) |
| 4 | M3 (base, J615) | 23.32 | 37.48 | **0.622** | 4B | - | receipts/2026-11-24-m3-j613-j615-parity.md (J615 prompt length not recorded; cross-board pair: the receipt itself flags J615 as "a different board than the macOS baseline", so treat as a board-level signal, not a verdict) |
| 5 | M1 Max 16" | 128.45 | 182.97 | **0.702** | 2B | 2048 | receipts/2026-11-24-gapo-m2max-9b-cells.md (same-site method pair) |
| 6 | M3 Air (J613) | 27.39 | 37.48 | **0.731** | 4B | 23 | receipts/2026-11-24-m3-j613-j615-parity.md (J613 Linux coopmat-off vs J613 macOS - same board; 23-token prompt on both sides (43.72 tok/s x 0.526 s, 178.08 tok/s x 0.129 s), not the receipt's "512-class") |
| 7 | M4 Pro (J616s) | 75.71 | 94.29 | **0.803** | 4B | - | receipts/2026-11-21-pr537-j616s-parity.md (source: the #537 comment of 2026-11-21; Linux arm is stock mlx-lm 0.31.3 and predates the r4/r5 fixes) |
| 8 | M1 Max 16" | 95.54 | 104.53 | **0.914** | 4B | 512 | receipts/2026-11-26-par45-matched-abba/;receipts/2026-11-26-jw16-macos-4b/ (matched-cell ABBA on wheel eface08, PAR-45 method-exact with DEFER_TOKENS=0 (median-of-medians; supersedes the Nov-24 row and the retracted pre-correction 107.16)) |
| 9 | M1 13" | 44.13 | 48.018 | **0.919** | 2B | 2048 | receipts/2026-12-05-r70-g13g-2b-card-row-refresh.md (same stock-driver run; three bounded dips (21.38/33.71/34.37) recorded with the GPU lock held through cooldowns, no collapse) |
| 10 | M2 Max 14" | 119.888 | 124.5 | **0.963** | 2B | 512 | receipts/2026-12-20-p27-score-q2b-prod-venv/;receipts/2026-12-15-m2-2b-macos-parity.md (score-q2b one_load_5_rounds pair on prod wheel 91d2d06; macOS arm is the window-6 same-box scorecard anchor (Dec-15 same-wheel read 122.78, scratch +25588e2 hit 124.50 = exact parity); supersedes the Nov-24 rel38 method-exact pair 106.40/211.76) |
| 11 | M1 13" | 49.20 | 49.062 | **1.003** | 2B | 512 | receipts/2026-12-05-r70-g13g-2b-card-row-refresh.md (R70 refresh on wheel 891a9d0c4 (2026-12-05), SYSTEM driver - the packaged Honeykrisp pin is still broken after the Dec-3 mesa 26.3.x ABI upgrade; pinned-driver row was 49.905/50.030 (12-03)) |
| 12 | M1 13" | 24.374 | 23.172 | **1.052** | 4B | 512 | receipts/2026-11-27-jwm1-final-parity-d56f6af03f/README.md (the receipt's own matched pair (macOS 23.172 vs Linux 24.374, +5.19% macOS-faster, pinned Mesa); supersedes the mixed-receipt pairing) |
| 13 | M5 Max | 16.04 | - | — | 4B | - | receipts/2026-11-28-wb4b3-m5-pstate-remaining-diffs.md (before: 16.2-16.3; macOS 4B pair pending, so unranked) |
<!-- LEADERBOARD:END -->

Row 5 compares two different Macs, and its receipt doesn't say how long the
prompt was, so the ratio is only a rough hint. Row 7 used the same Mac on both
sides with a 23-token prompt. This page used to list both rows at 512 tokens,
and that was wrong.

## Footnotes

- **M6 2B rerun**: the shader-audit receipt's lvPRp4b2 rerun read 5.3208 tok/s
  median (receipts/2026-11-22-m6-g18g-shader-audit-and-decode.md) on a later
  boot and protocol; the ranked row keeps the same-method pair (3.38) that the
  macOS 128.17 was recorded against. The newest 2B single-arm read is the
  Nov-30 DEC-33 scorecard on the M6 mini: 6.58-6.63 @ ctx512 and
  6.43-6.59 @ ctx2048 (receipts/2026-11-30-dec33-m6-g18g/).
- **M6 4B**: no 2B/4B-scope pair is on file — the 1.81/32.70 pair in the same
  receipt is labeled Qwen3.5-9B 4-bit, so it stays out of this table. The
  newest Linux-side 4B measurement is on this table's own
  Qwen3-4B-Instruct-2507-4bit at ctx512: **35.87 tok/s** stock / **36.26**
  shipped-default (env=64) / **40.90** on the batch-256 bump
  (mesa-1#97, filed, not yet merged) — the Dec-18 R19 ABBA,
  bit-exact across arms
  (receipts/w7Y/2026-12-18-r19-g18g-batch256-decode-abba.md). Earlier
  single-arm reads for the record: 4.07 (Nov-30 DEC-33,
  Qwen3.5-4B-MLX-4bit) and 32.28 on wheel `897feb83d` (Dec-14 fused-GDN
  default, also Qwen3.5-4B; receipts/2026-12-14-w99-g18g-gdn-raw-decode.md).
  All unranked — no macOS pair on file.
- **M1 13" candidate arm**: the same G401 run's candidate arm (dev Mesa
  line at 1650fc1a33) decoded 47.42 tok/s (2B) and 21.81 tok/s (4B), both
  ctx512 medians quoted from the raw ABBA logs in
  receipts/2026-11-30-g401-abba-decode-medians.md; the dev
  Mesa line ships today only as a lane-staged library, so the packaged arm is
  the ranked number. Prior paired rows on file
  (receipts/beat-macos/scoreboard.md, 2026-11-05): 2B 43.68/49.0 (0.891),
  4B 20.4/23.51 (0.868) — the R70 refresh on wheel v0.7.55 supersedes both
  as the latest 2B card.
- **M1 Max 16" drift is named, not resolved**: the 2026-11-26 wheel-drift check
  read 124.72 (2B, current main) with a named digest DRIFT, and the same-day
  decode census on the newer boot read 4B at 18.16 median — far off every
  later measurement; the Dec-7 wAY verify read 4B at 94.0 @ ctx512 /
  82.4 @ ctx2048 (Linux single-arm, receipts/wAY-bey05-g13c-4b2048-verify-20261207.md),
  consistent with the ranked par45 pair. Newer 2B single-arm reads: the
  Dec-1 P21 Linux leg banked 170.13 @ ctx512 (parity anchor
  `843b1ebeead23a`, macOS leg still unlanded;
  receipts/2026-12-01-p21-jw16-linux-leg-and-window-state.md) and the
  Dec-1 DEC-33 context curve read 2B flat at 108.42-110.94 @ ctx<=1024 and
  104.61-106.56 @ ctx2048 on the production-venv wheel
  (receipts/2026-12-01-dec33-jw16-2b-context-curve/). The ranked 2B row
  keeps the 2026-11-24 method-exact pair; these single-arm lines are the
  drift record, not a parity claim.
- **M2 Max 14" 2B: the fused-GatedDelta wheel closed most of the score
  gap.** The ranked cell is now the score-q2b `one_load_5_rounds` pair —
  119.888 vs the window-6 same-box macOS scorecard anchor 124.5 (0.963)
  on prod wheel `91d2d06`
  (receipts/2026-12-20-p27-score-q2b-prod-venv/,
  receipts/2026-12-15-m2-2b-macos-parity.md,
  receipts/w9C/2026-11-13-window6-summary.md). Same-wheel Dec-15 read:
  122.78 (0.986); the scratch `+25588e2` build hit 124.50 = exact 1.00×
  parity. The 4B cell keeps the Nov-24 rel38 method-exact pair (0.617);
  a fresher same-box 4B pair exists on the lvPRp4b fixture — 91.15 vs
  122.79 = 0.742, greedy ids bit-identical across the OS boundary — but
  its receipt lives on ane-linux-experiments branch `w93/par1-census`
  (receipt `2026-11-29-m2-macos-4b-decode-pair.md`, wAX OPEN-ne-7), not
  in the receipts repo, so it is a footnote, not a row. Historical
  method-exact anchors: Nov-24 rel38 2B pair 106.40/211.76 (0.502) and
  the par30 same-runner 4B pair ~80.5 vs ~119.6 (~0.67)
  (receipts/2026-11-24-gapo-m2max-9b-cells.md,
  receipts/2026-11-24-par30-m2-4b-prefill.md). The residual 2B gap is
  per-dispatch launch overhead, not bandwidth — ~12 µs fixed cost per
  Honeykrisp dispatch, ~35 % of the 2B GPU span
  (receipts/2026-12-21-w7w-g14c-dispatch-launch-floor.md). The 9B story
  inverts (gap closes to ~4-8%); outside this table's 2B/4B scope.
- **P21 legs, macOS arm pending**: the Dec-19 P21 matrix banked fresh
  Linux reads on the card model — jw16 (M1 Max) 160.05 / 159.49 decode
  @ pf512/pf2048 and jwm1 (M1) 48.95 / 49.56 — digest-anchored, macOS
  Metal arm blocked on SSH at run time, so these stay unranked until
  the same-box digest match lands
  (receipts/2026-12-19-p21-matrix/).

Method: paired rows share the harness (greedy, temp 0, fixed seed, digest
recorded) across Linux (Honeykrisp/Aurora Vulkan) and macOS (Metal) unless a
note says otherwise. A ratio of 1.0 is parity. As of the 2026-12-05 refresh the
M1 13" 2B@512 row is still >= 1.0 (1.003) but now measured on the system
driver — the packaged Honeykrisp pin has been broken since the Dec-3 mesa
26.3.x ABI upgrade; the pinned-driver row read 49.905-50.030 vs 49.062
(receipts/2026-12-05-r70-g13g-2b-card-row-refresh.md). The 2026-12-26 refresh
re-verified every ranked arm against its cited receipt and scanned the
2026-12-17..26 receipts — the one ranked-row change is the M2 Max 2B cell
moving to the score-q2b pair (above); `r8-9b-decode-abba` is out of scope
(9B), `w7w-g14c-dispatch-launch-floor` is the profile behind the M2 footnote,
`p21-*` legs lack their macOS arm, and the rest of the window is
non-card-model or non-decode traffic.
