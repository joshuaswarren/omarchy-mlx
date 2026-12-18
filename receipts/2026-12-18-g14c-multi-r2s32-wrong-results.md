# M2 Max (G14C) decode: MULTI_R2S32 opt-in emits all-zero tokens — not shipped, correctness hazard

Receipts-only; no code changed on main. Fourth falsified lever of the G14C
decode sweep (siblings: `2026-12-18-g14c-decode-variant-sweep-falsified.md`,
`2026-12-18-g14c-inproj-ba-fold-sg32fast-falsified.md`,
`2026-12-18-g14c-multi-upfast-p2-falsified.md`). One of the two arms below is
a correctness finding, not just a perf result.

Same harness: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (`0867d98b`), raw prompt
"What is the capital of France?", greedy 32 tokens, `flock -w 600` GPU lock,
`MLX_DISABLE_COMPILE=1`, release wheel `+57cb4069`.

## `MLX_OMARCHY_MULTI_3M_R2S32=1` — measured, loses ~1.1%

`R2S32W2UpfrontFast3M` (1024 threads, 64 cols/WG) on the ≤3-member groups
(total_n 8192 qualifies: `all_n64 && total_n % 2048 == 0`, 1024-lane
workgroups admitted). Per-row fma order is unchanged from the R2 arms, so
identical ids is consistent with engagement:

| arm | tok/s | ids_sha256_16 |
|---|---|---|
| base | 166.98 / 166.85 | `d2911863770a7bee` |
| `MULTI_3M_R2S32=1` | 165.07 / 164.81 (−1.1%) | `d2911863770a7bee` |

Consistent with the documented G13C result (R2S16 over R2S32 10/10 pairs,
`docs/kernel-flags.md` `MLX_OMARCHY_MULTI_3M_R4S8` row). Falsified.

## `MLX_OMARCHY_MULTI_R2S32=1` — wrong results: all-zero token stream

`R2S32W2UpfrontFast` (1024 threads, 64 cols/WG) on the generic-path groups
(4-member / epilogue-view; the ≤3-member plain groups leave earlier via the
trim3 pick). Apparent speedup is real but the output is garbage — the whole
greedy stream is token 0:

| arm | tok/s | ids_sha256_16 | token ids |
|---|---|---|---|
| base | 166.4–167.0 | `d2911863770a7bee` | `[271, 760, 6511, ...]` |
| `MULTI_R2S32=1` | 179.1 / 180.0 / 180.0 (+7.5%) | `8a86dd30276a7f38` | `[0] x 32`, diverges at position 0 |

Root cause (static): `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast` was added
in `bc43fe65e` as a **RADV GFX1201 wave64-exact probe** — its own commit
message says "fused_parity unverified", and the RX 9070 sweep receipts
(#2596/#2597) show it stayed sub-gate there, so the variant has never been
verified correct on any part. The gate
`qmm_multi_r2s32_default_part` (device.h ~1843) is env-only outside
G18G/G13C: `MLX_OMARCHY_MULTI_R2S32=1` admits it on any part with
sg32-or-admitted + 1024-lane workgroups — including G14C, where it computes
wrong. Not an admission-shape bug: `multi_r2s32_active` adds no shape
preconditions beyond the R2S16 gate it sits inside (the trim3 siblings do
check `all_n64 && total_n % 2048`; the plain pick doesn't even do that).

Options, cheapest first: tighten `qmm_multi_r2s32_default_part` to admit
only the part it was authored for, or verify-and-fix the shader on sg32
before any further cross-part probing. Left unshipped either way — the
author should decide.

Lane: w7W | Model: devin/swe-2-high
