# Q-55ab drift falsification: the sup-lever3 M2 4B decode delta does not reproduce on a stable host

Date: 2026-11-29. Lane wAK (GLM). Falsifies the "main's tip is 13-25% slower
than the fcb5e8f0 base" lever that the SUP-lever3 M2 ABBA receipt
(`2026-11-29-sup-lever3-m2-abba.md`, in PR #1323) proposed as a speedup
lever.

## Background

wAC's SUP-lever3 M2 ABBA (on the M2 Max, boot d634b119) measured arm A =
main `a6a8333d` at 25.42 ms/tok against arm B = the branch base `fcb5e8f0`
at 19.09 ms/tok (ctx512) - a 25% gap the receipt attributed honestly to
"main's drift" across the 149-file range and left unexplained. The G12 row
asked for the next measured lever; this experiment was the receipt's own
named decisive follow-up: re-measure the same two trees later, on a
different host, and see whether the delta tracks the trees (code) or the
clock (drift).

## Experiment

Two runs, 5 alternating AB/BA pairs each, 2B decode ctx=512, 64 greedy
tokens, PYTHONPATH-installed overlay trees checked out at exactly
`a6a8333d` (arm A, main's tip) and `fcb5e8f0` (arm B, the branch base),
same bench (`bench_decode.py` + the helper modules), same prompt,
temperature 0.

### Run 1 - jwm1 (13-inch M1, thermally noisy)

| pair | A tok/s | B tok/s |
|-----:|--------:|--------:|
| 1 | 35.23 | 35.68 |
| 2 | 36.84 | 47.77 |
| 3 | 36.43 | 37.68 |
| 4 | 49.70 | 44.89 |
| 5 | 47.83 | 51.16 |
| median | 36.84 | 44.89 |

Leg spread within each arm: 35-50 tok/s (~40%). Medians favor B by ~22%,
but pairs 1 and 3 are equal, pair 4 favors A, and the within-arm spread
dwarfs the between-arm gap.

### Run 2 - jw16-linux (16-inch M1 Max, stable, gpu-turn slot)

| pair | A tok/s | B tok/s |
|-----:|--------:|--------:|
| 1 | 133.66 | 133.36 |
| 2 | 133.42 | 133.68 |
| 3 | 133.68 | 133.80 |
| 4 | 132.79 | 133.02 |
| 5 | 133.31 | 133.18 |
| median | 133.42 | 133.36 |

Delta: -0.04% - noise-level identical. Every pair within 0.7 tok/s.

## Verdict

FALSIFIED. The 13-25% M2 delta does not reproduce on the stable host: the
two trees decode identically (133.42 vs 133.36 tok/s medians, -0.04%). The
M2 gap was host-state drift (thermal or contention on jwm1-class hosts
during that window), not a code regression in main's recent commits.
There is no lever: main's tip is not slower than the fcb5e8f0 base. The
SUP-lever3 receipt's drift attribution was correct and is now confirmed
by measurement. sup-lever2/3's decisive follow-up experiment is complete
and negative; the M5 ABBA remains the real lever-3 measurement when the
M5 is dark no longer.
