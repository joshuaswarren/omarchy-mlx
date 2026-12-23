# G17S (Apple M5 Pro): admit gdn_conv_coalesced_f32a — +3.0% Qwen3.5-9B decode, bit-exact

2026-12-12, w7W lane. Board: `m5pro14`, Apple M5 Pro (G17S, T6050),
kernel 7.3.0-17.v272-28-ARCH, Borealis. Model:
`mlx-community/Qwen3.5-9B-MLX-4bit` (snapshot 938d8919; f32 A_log GDN
hybrid — the gate's target shape). Wheel
`mlx_omarchy-0.32.4.dev202612120111+diag.f7c556d`, provenance
`verified=match` on every leg.

Harness: `scripts/defer_commit_abba.py --arm-env MLX_OMARCHY_GDN_COALESCED
--a 0 --b 1 --tokens 64 --cycles 5` — 20 interleaved A/B/B/A legs, whole
run serialized inside `flock -x /tmp/m5pro14-gpu.lock` (box shared with
w7X's Strata lane). Env=1 forces the f32a coalesced route on the part
(primitives.cpp `gdn_coal_want`), so one wheel satisfies the
matched-wheel rule.

## Result

| arm | median decode tok/s | rates (10 legs) |
|-----|--------------------:|-----------------|
| A (COALESCED=0) | 51.31 | 51.16–51.39 |
| B (COALESCED=1) | 52.83 | 52.45–52.98 |

**speedup 1.030x; ids_sha256_16 `71fae1dc070d91b3` identical on all 20
legs; zero arm overlap (min-B 52.45 > max-A 51.39).**

Consistent with the family: BMG +6.7% (9B), G16C +3.1% (9B-distill),
and the part's own equal-head coalesced admission +5.4% (2B,
receipts/2026-12-11-w80-g17s-gdn-coalesced.md). The G17S test block
documented f32a as "stays off — only the measured gate moves"; this is
the missing measurement, so the gate now admits G17S and the test's
f32a CHECK flips to on.

Sibling gates on this part unchanged: `sg32_fast` measured +0.26–0.4%
(10c + 5c env-forced ABBAs, ids identical — consistent direction, under
the +2% bar, stays off); `dvsplit` measured 1.000x neutral bit-exact
(stays off); `q4_upfront` measured 1.001x flat (stays off —
receipts/2026-12-12-w7w-g17c-dvsplit-q4upfront.md).
