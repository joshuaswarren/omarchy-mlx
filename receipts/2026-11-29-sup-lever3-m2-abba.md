# SUP-lever3 receipt: M2 ABBA — 4B decode, main vs this branch

Lane wAC, 2026-11-29. The M2 leg of the lever-3 run, as ordered while the
M5 is dark. 5 alternating AB/BA pairs per cell, 4B
Qwen3-4B-Instruct-2507-4bit decode (64 greedy tokens), wheels built on the
build box and PYTHONPATH-installed on the M2 Max (G14C B1, boot d634b119):
arm A = main `a6a8333d`, arm B = this branch (the G17C 2x8w2 admission).

| cell | A (main) median ms/tok | B (branch) median ms/tok | B tok/s delta | digests |
|---|---|---|---|---|
| ctx512 | 25.42 | 19.09 | +33.2% tok/s for B | identical 10/10 (`a6fad159dfa9`) |
| ctx2048 | 60.66 | 51.79 | +17.0% tok/s for B | identical 10/10 (`9115b5280c1d`) |

The honest reading: the G17C admission is a no-op on G14C —
`select_qmm_apple_2x8w2` admits G14C on both sides of this diff — so this
delta measures main's drift across the 149 files between `fcb5e8f0` and
`a6a8333d` on the M2 4B decode (the branch base is the faster tree by
13-25%). The one-line admission itself is output-neutral on G14C as
constructed; all 20 legs are digest-identical across both arms and both
cells. The lever's real measurement stays the M5 run (lever 1's
per-kernel capture is its prerequisite; the M5 is dark).
