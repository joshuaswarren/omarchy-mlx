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
| 2 | M5 Max | 38.9 | ~220 | **0.177** | 2B | 512 | receipts/2026-11-29-m5-g17c-decode-gap-levers.md (the ~220 macOS figure is this receipt's backlog reference) |
| 3 | M2 Max 14" | 106.40 | 211.76 | **0.502** | 2B | 512 | receipts/2026-11-24-gapo-m2max-9b-cells.md (rel38, method-exact pair) |
| 4 | M2 Max 14" | 61.61 | 99.87 | **0.617** | 4B | 512 | receipts/2026-11-24-gapo-m2max-9b-cells.md (rel38 cells) |
| 5 | M3 (base, J615) | 23.32 | 37.48 | **0.622** | 4B | 512 | receipts/2026-11-24-m3-j613-j615-parity.md (cross-board pair: the receipt itself flags J615 as "a different board than the macOS baseline", so treat as a board-level signal, not a verdict) |
| 6 | M1 Max 16" | 128.45 | 182.97 | **0.702** | 2B | 2048 | receipts/2026-11-24-gapo-m2max-9b-cells.md (same-site method pair) |
| 7 | M1 Max 16" | 74.15 | 105.16 | **0.705** | 4B | 512 | receipts/2026-11-24-gapo-m2max-9b-cells.md (same receipt) |
| 8 | M3 Air (J613) | 27.39 | 37.48 | **0.731** | 4B | 512 | receipts/2026-11-24-m3-j613-j615-parity.md (J613 Linux coopmat-off vs J613 macOS - same board) |
| 9 | M4 Pro (J616s) | 75.71 | 94.29 | **0.803** | 4B | - | receipts/2026-11-21-pr537-j616s-parity.md (source: the #537 comment of 2026-11-21; Linux arm is stock mlx-lm 0.31.3 and predates the r4/r5 fixes) |
| 10 | M1 13" | 21.49 | 23.51 | **0.914** | 4B | 512 | receipts/beat-macos/scoreboard.md;receipts/2026-11-30-g401-abba-decode-medians.md (macOS arm: scoreboard row; Linux arm: 4B base-arm ctx512 median from the G401 3-pair ABBA raw logs (second cite)) |
| 11 | M1 13" | 49.905 | 49.062 | **1.017** | 2B | 512 | receipts/2026-12-03-r70-jwm1-2b-refresh.md (R70 refresh on wheel 5fef97a6 (2026-12-03): 49.905-50.030 vs 49.062, the only over-parity row; receipt transcribes the committed r9 cross-Mac leaderboard numbers) |
| 12 | M5 Max | 16.04 | - | — | 4B | - | receipts/2026-11-28-wb4b3-m5-pstate-remaining-diffs.md (before: 16.2-16.3; macOS 4B pair pending, so unranked) |
<!-- LEADERBOARD:END -->

Row 5 carries a cross-board pair and its ratio is weaker evidence than the
number alone suggests: the receipt itself flags the board mismatch. The
same-board M3 Air row (8) is the clean M3 comparison.

## Footnotes

- **M6 2B rerun**: the shader-audit receipt's lvPRp4b2 rerun read 5.3208 tok/s
  median (receipts/2026-11-22-m6-g18g-shader-audit-and-decode.md) on a later
  boot and protocol; the ranked row keeps the same-method pair (3.38) that the
  macOS 128.17 was recorded against.
- **M6 4B**: no 2B/4B-scope pair is on file — the 1.81/32.70 pair in the same
  receipt is labeled Qwen3.5-9B 4-bit, so it stays out of this table. The
  newest Linux-side 4B measurement is Qwen3.5-4B-4bit at 32.28 tok/s median
  on wheel `0.32.4.dev202612142320+897feb83d` (fused GDN decode default,
  Borealis `git-6f9c4c547a`/`git-3f330c9770`;
  receipts/2026-12-14-w99-g18g-gdn-raw-decode.md) — a different model than
  this table's Qwen3-4B-Instruct-2507-4bit rows, with no macOS pair on file,
  so it stays unranked.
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
  decode census on the newer boot read 4B at 18.16 median — far off the
  105.16-band macOS pair. The table keeps the 2026-11-24 method-exact pair;
  the drift receipts supersede it for any parity claim.
- **M2 Max 14" 2B/4B cells are the Nov-6 wheel (rel38)** — the only
  method-exact pairs on file. The current-wheel scorecard reads 2B at 123.34
  (different harness, not method-identical; ~0.58 ratio if taken at face
  value). The 9B story inverts (gap closes to ~4-8%); outside this table's 2B/4B
  scope.

Method: paired rows share the harness (greedy, temp 0, fixed seed, digest
recorded) across Linux (Honeykrisp/Aurora Vulkan) and macOS (Metal) unless a
note says otherwise. A ratio of 1.0 is parity. As of 2026-12-03 the M1 13" 2B row is the
first >= 1.0 paired row on file (1.017; receipts/2026-12-03-r70-jwm1-2b-refresh.md).
