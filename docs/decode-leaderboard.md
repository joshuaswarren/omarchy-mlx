# Cross-Mac decode leaderboard (2B / 4B, Linux vs macOS)

One table, every Mac's latest paired decode card rows, ranked worst gap first
(`Linux/macOS` decode tok/s ratio, ascending). macOS columns come from the same
paired receipts where the method is identical on both sides; single-arm newer
rows are footnoted, never silently mixed. Refreshed from dated receipts in the
private receipts repo (`receipts/YYYY-MM-DD-*.md`), not from memory. Models:
2B = Qwen3.8-2B-mlx-4Bit, 4B = Qwen3-4B-Instruct-2507-4bit unless the cell says
otherwise.

| Rank | Mac | Linux dec tok/s | macOS dec tok/s | ratio | 2B or 4B | ctx | Receipt (date) |
|---|---|---|---|---|---|---|---|
| 1 | M6 | 5.35 | 128.17 | **0.042** | 2B | 512 | 2026-11-22-m6-g18g-shader-audit-and-decode (lvPRp4b2 med; macOS = backlog-ranked item 14 target) |
| 2 | M6 | 1.81 | 32.70 | **0.055** | 4B | 512 | card-queue sources line (R1/R2 wave); no newer 4B m6 row on file |
| 3 | M5 Max | 38.9 | ~220 | **0.177** | 2B | 512 | 2026-11-28-m5-mlx-before-cells + 2026-11-29-m5-g17c-decode-gap-levers (macOS figure is the backlog reference) |
| 4 | M5 Max | 16.04 | — | — | 4B | — | 2026-11-28-wb4b3-m5-pstate-remaining-diffs (before: 16.2-16.3); macOS 4B row pending |
| 5 | M2 Max 14" | 106.40 | 211.76 | **0.503** | 2B | 512 | 2026-11-24-gapo-m2max-9b-cells (rel38, method-exact pair) |
| 6 | M2 Max 14" | 61.61 | 99.87 | **0.617** | 4B | 512 | same receipt († rel38 cells) |
| 7 | M3 (base) | 23.32 | 37.48 | **0.622** | 4B | 512 | 2026-11-24-m3-j613-j615-parity (J615, coopmat ON, 5 reps x 64) |
| 8 | M1 Max 16" | 128.45 | 182.97 | **0.702** | 2B | 2048 | 2026-11-24-gapo-m2max-9b-cells (same-site method pair) |
| 9 | M1 Max 16" | 74.15 | 105.16 | **0.705** | 4B | 512 | same receipt |
| 10 | M3 Air (base) | 27.39 | 37.48 | **0.731** | 4B | 512 | 2026-11-24-m3-j613-j615-parity (J613 Linux coopmat-off vs J613 macOS) |
| 11 | M1 13" | 21.49 | 23.51 | **0.914** | 4B | 512/2048 | 2026-11-30 G401 card row (package arm, 3-pair ABBA med) |
| 12 | M1 13" | 46.67 | 49.00 | **0.952** | 2B | 512 | same receipt |

## Notes the ranking needs

- **M1 13" 2B crosses 1.0 with the cooperative-matrix line**: the G401 row used
  the packaged Mesa arm (46.67); the same day's candidate arm (dev Mesa line at
  1650fc1a33) decoded 47.42, and the 2026-11-24 five-pair card row on the dev
  Mesa line read 53.25 median — 1.087 vs the 49.00 macOS figure. Decode parity
  on this Mac is a packaging question, not a kernel question (G401 PR).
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
- **M4 Pro has no paired decode row on file** (the 2026-11-30 audit carries
  prefill only: 69.95 Linux vs 401.10 macOS). Its cell lands with card R5.
- **M5 Max 4B** has a Linux row (16.04) but no macOS pair yet.
- M6 rows predate the 2026-11-22 shader audit; the audit's qual battery is the
  current state of record for that Mac's decode path.

Method: paired rows share the harness (greedy, temp 0, fixed seed, digest
recorded) across Linux (Honeykrisp/Aurora Vulkan) and macOS (Metal) unless a
note says otherwise. A ratio of 1.0 is parity; the M1 13" 2B dev-lib cell is the
only >= 1.0 measurement on file.
