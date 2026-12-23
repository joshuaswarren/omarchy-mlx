# M2 Max (G14C) decode: last Multi arms — R2S31 at non-native shapes loses ~1%, R2S16=0 is a wash

Receipts-only; no code change. Fifth and closing falsification receipt of the
G14C decode sweep. The first two siblings are on main via #2601
(`2026-12-18-g14c-decode-variant-sweep-falsified.md`,
`2026-12-18-g14c-inproj-ba-fold-sg32fast-falsified.md`); the other two
(`2026-12-18-g14c-multi-upfast-p2-falsified.md`,
`2026-12-18-g14c-multi-r2s32-wrong-results.md`) were committed to the #2601
branch after it merged and land here instead. This closes the CARD-QUEUE
row "G14C multi-matvec kernel efficiency" at the env-variant level: every
schedule arm is now measured.

Same harness: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (`0867d98b`), raw prompt
"What is the capital of France?", greedy 32 tokens, `flock -w 600` GPU lock,
`MLX_DISABLE_COMPILE=1`, release wheel `+57cb4069`, box on
`7.3.0-2-20261110.1-lab-ARCH`.

## `MLX_OMARCHY_MULTI_3M_R2S31=1` — −1.0% at 2B's shapes

The 992-thread/62-col tile is G14C-default only at `total_n == 6144` (the
QKV shape where it gives ~100 WGs inside the 3-wave ceiling). Forcing it on
the 2B's `total_n` 5120/8192 groups (133+ WGs, no clean wave multiple):

| leg | arm | base | ids |
|---|---|---|---|
| 1 | 165.65 | 166.91 | identical `d2911863770a7bee` |
| 2 | 162.88 | 164.96 | identical |
| 3 | 165.10 | 166.79 | identical |

−0.8 to −1.3% — the wave-packing win does not transfer off its native shape.
Falsified.

## `MLX_OMARCHY_MULTI_R2S16=0` — wash (confirms the default)

Disables the `R2S16W2UpfrontFast(3M)` picks → falls back to
`R2S8W2UpfrontFast` on the same groups:

| leg | arm | base |
|---|---|---|
| 1 | 165.49 | 166.69 |
| 2 | 166.23 | 164.67 |

Opposite-sign legs (−0.72%, +0.95%) on a 2-leg spot check, ids identical —
a wash at n=2, too coarse to resolve the documented +0.22%/+0.42% origin
numbers. The default is confirmed only in the weak sense that disabling it
buys nothing measurable; not evidence of a regression to fix.

## Env-variant screen, final state

| arm | result |
|---|---|
| `MULTI_3M_R4S8=1` | −1.7% (10-pair ABBA) |
| `MULTI_3M_R2S32=1` | −1.1% |
| `MULTI_3M_R2S31=1` | −1.0% (non-native shapes) |
| `MULTI_R2S32=1` | **wrong results** (all-zero tokens; GFX1201 probe arm) |
| `MULTI_UPFAST_P2=1` | −4.2% (10-pair ABBA) |
| `MULTI_R2S16=0` | wash — default confirmed |
| `QMM_GEOM` probes | −5 to −8% or wash |
| `GDN_INPROJ_BA_FOLD` (fast twin) | −2.6% (structural) |
| `GDN_DVSPLIT` / `SG32_FAST=0` | −1.2% / −2.1% |
| ResNorm / Swiglu / word arms | wash |

The remaining ~146 GB/s vs 272 GB/s (lm_head) efficiency gap on the Multi
tile is a kernel redesign question, not a variant pick — no env arm moves
it. Left as open card work.

Lane: w7W | Model: devin/swe-2-high
