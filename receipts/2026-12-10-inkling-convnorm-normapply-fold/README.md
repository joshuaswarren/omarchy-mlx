# Inkling-2 conv-norm NormApply folded into the depth-attention row load

Date: 2026-12-10. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`), firmware OS 13.5, system
firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d. Vulkan driver: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`
(Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with each tree's own patch series.

## Change

On the split route the Inkling-2 post-attention and post-MLP conv-norms run their split pass and then a separate
`InklingNormApply` dispatch that scales the normed row in place, and a `DepthAttention` or `DepthAttentionNorm` reads
that row next. When the normed output is private and only that depth attention reads it, the split pass now skips
the NormApply, and the vec4 depth-attention kernel applies the RMS scale from the split's per-chunk partials as it
loads the row, with `InklingNormApplyVec4F32`'s arithmetic. This change sits on the MoE combine fold
(`receipts/2026-12-10-inkling-moe-combine-conv-res-fold/`).

## Builds

| Side | Commit | Wheel |
|---|---|---|
| main | 07508f38 | `mlx_omarchy-0.32.4.dev202612100034+07508f3` (`fc7e925f18d86536`) |
| combine fold | f097d970 (07508f38 + the combine fold) | `mlx_omarchy-0.32.4.dev202612100102+f097d97` (`8900626799d79ff7`) |
| NormApply fold | 0a48ad39 (f097d970 + this change) | `mlx_omarchy-0.32.4.dev202612100228+0a48ad3` (`0b9c64a5d50f18d1`) |

The PR head adds and removes the same library lines as 0a48ad39 adds to f097d970. `nd-build.sh` built the
0a48ad39 wheel and `omarchy_fused_chain_tests` at 0a48ad39.

## Timing

The three-build rows `f3d` and `f3e` (`receipts/2026-12-10-inkling-moe-combine-conv-res-fold/fold3-perf.sh`,
`f3d.log`, `f3e.log`, `f3?-i-*-n.log`) timed this change as n. Medians of 4 processes per build, ms per token
(range in brackets):

| Prompt | combine fold | NormApply fold | NormApply / combine | NormApply / main |
|---|---|---|---|---|
| chat | 19.306 (19.268-19.396) | 19.120 (19.049-19.198) | 0.9904 | 0.9810 |
| code | 19.350 (19.294-19.384) | 19.157 (19.105-19.218) | 0.9901 | 0.9864 |
| eng | 19.328 (19.286-19.390) | 19.109 (19.065-19.204) | 0.9887 | 0.9805 |

The 4 adjacent combine and NormApply process pairs give 12 per-prompt comparisons; the NormApply fold ran faster in
all 12, with ratios 0.9875 to 0.9936.

## Results (`nd-val.sh`, `nd-val.log`)

- The fold cases pass: the three conv-norm NormApply cases and the two MoE combine cases, 357229 assertions
  (`nd-fold-tests.log`).
- The whole `omarchy_fused_chain_tests` suite fails 8 of 112 cases (`nd-fused-chain-tests.log`), with the same
  failing case names as the combine fold's run
  (`receipts/2026-12-10-inkling-moe-combine-conv-res-fold/cb3-fused-chain-tests.log`), which fails the 8 that fail
  at main.
- `probe_gbits.py` (the revision in the combine receipt, which records each dump's build): 0 of 24 op cases and 0 of
  25 logits steps differ between main and this change and between the combine fold and this change, and the greedy
  tokens are equal (`nd-bits-m.json`, `nd-bits-c.json`, `nd-bits-n.json`).
- `seq_census.py` (one decode token): 1006 dispatches against the combine fold's 1094. 88 conv-norms hand their
  NormApply to `DepthAttentionNormVec4ApplyFoldSg32BF16` or `DepthAttentionVec4ApplyFoldSg32F32`. 8
  `InklingNormApplyVec4F32` remain, each after a post-MLP conv-res: the planner keeps the NormApply when the normed
  row has a reader other than one depth attention, and 3 of the 8 are followed by a `CastBF16F32`
  (`nd-census-n.log`).
- `decode_steady.py --trace-only`: 1094.0 dispatches and 1.00 submissions per decode token for the combine fold,
  1006.0 and 1.00 for this change (`nd-trace-c.log`, `nd-trace-n.log`). The Vulkan device reopened after the run
  (`nd-reopen.log`).

## Helpers

`nd-val.sh` runs the helpers of `receipts/2026-12-10-inkling-moe-combine-conv-res-fold/`. It stops with exit 1 when
the fold cases, a dump, a bits compare, the census or a trace fails; the recorded run logged exit 0 for each.
