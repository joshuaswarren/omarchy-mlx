# Inkling-2 MoE combine folded into the post-MLP conv-res split

Date: 2026-12-10. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`), firmware OS 13.5, system
firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d. Vulkan driver: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`
(Borealis, API 1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with each tree's own patch series.

## Change

Each Inkling-2 MoE layer runs `InklingMoeCombine` (the routing-weighted sum of the top-k expert rows) and then
`InklingPostMlpConvRes`, which reads the combine output as its x. The eager fusion planner now skips a private
combine node that only the conv-res reads, and the conv-res split kernels form each channel's x from the expert
rows and routing weights with the combine kernel's loads, products and adds. Inkling-2-Mini runs 48 dispatches fewer
per decode token, and every output keeps its bits.

## Builds

| Side | Commit | Wheel |
|---|---|---|
| main | 07508f38 | `mlx_omarchy-0.32.4.dev202612100034+07508f3` (`fc7e925f18d86536`) |
| fold | f097d970 (07508f38 + the fold) | `mlx_omarchy-0.32.4.dev202612100102+f097d97` (`8900626799d79ff7`) |

The PR head adds and removes the same library lines as f097d970 adds to 07508f38. It also adds the fused-parity table
entry and makes the fold test force each conv-res route.

`cb-build.sh` built the main wheel, `cb2-build.sh` the fold wheel and `omarchy_fused_chain_tests` at f097d970.

## Results (`cb3-val.sh`, `cb3-val.log`)

- The two fold cases pass: `eager moe combine folds into the post-mlp conv-res split` and `eager moe combine fold
  replays or declines off its contract`, 62352 assertions (`cb3-fold-tests.log`).
- The whole `omarchy_fused_chain_tests` suite fails 8 cases (`cb3-fused-chain-tests.log`). Main fails the same 8
  cases (`receipts/2026-12-09-inkling-mtp-greedy-exact/row-e2e2.log`).
- `probe_gbits.py`: 0 of 24 op cases and 0 of 25 logits steps (prefill and 24 decode steps) differ between main and
  the fold, and the greedy tokens are equal (`cb3-bits-m.json`, `cb3-bits-h.json`).
- `seq_census.py` (one decode token): main runs 1142 dispatches, 48 of them `InklingMoeCombineBF16`. The fold runs
  1094 dispatches, with 48 `InklingPostMlpConvResSplitCombineSg32BF16` in place of the 48
  `InklingPostMlpConvResSplitSg32BF16` and no combine (`cb3-census-m.log`, `cb3-census-h.log`). The trace process
  for main counts 1142.0 dispatches and 1.00 submissions per decode token (`cb3-trace-m.log`); the fold's trace
  process stopped at model load with `VK_ERROR_OUT_OF_DEVICE_MEMORY` while another process held 40 GB of the
  host's memory (`cb3-trace-h.log`).

## Timing (`fold3-perf.sh`, `f3d.log`, `f3e.log`)

Two rows, one decode process per build in each row position: `m,c,n,n,c,m` (`f3d-i-*.log`) and `n,c,m,m,c,n`
(`f3e-i-*.log`), where m is main, c is the fold and n is 0a48ad39, the conv-norm NormApply fold on top of this one.
Each process decodes three prompts, 8 warm-up tokens and then 3 rounds of 64 tokens per prompt, after a wait of up to
240 s for the SoC die to cool to 80 C. Medians of the 4 processes per build, in ms per token (range in brackets):

| Prompt | main | fold | fold / main |
|---|---|---|---|
| chat | 19.490 (19.357-19.674) | 19.306 (19.268-19.396) | 0.9905 |
| code | 19.422 (19.331-19.506) | 19.350 (19.294-19.384) | 0.9963 |
| eng | 19.490 (19.336-19.698) | 19.328 (19.286-19.390) | 0.9917 |

The 4 adjacent main and fold process pairs give 12 per-prompt comparisons. The fold ran faster in 11 of them, with
ratios 0.9821 to 0.9979; in the twelfth (`f3d` positions 5 and 6, code) it ran at 1.0002. Each prompt produced one
token digest across all 12 processes, and the Vulkan device reopened after each row. During `f3d` a llama-server
process held a file descriptor on an Intel GPU in the same host.

## First run (`cb-test.sh`, `cb-test.log`)

The first fold build (67692c3) failed its fold cases with `CHECK_EQ(folded + 1, unfused)`: a tape with only the
combine and the conv-res has none of the fusion prescan gate's anchor primitives, so the planner never ran. f097d970
adds `fast::InklingMoeCombine` to the anchors. The bits matched in that run too (0 of 24 op cases, 0 of 25 logits
steps). Its first decode process stopped at model load with `VK_ERROR_OUT_OF_DEVICE_MEMORY` while another process held
GPU memory (`cb-i-1-m.log`).

## Helpers

`decode_steady.py`, `probe_gbits.py`, `seq_census.py`, `grid_census.py`, `mlx_provenance.py`, `check_digests.py`.

`probe_gbits.py` here writes the loaded build (`mx.__version__` and the `libmlx.so` sha256) into each dump, and
`compare` exits 2 without comparing when both arguments name one file, a dump has no build, or both dumps hold the
same `libmlx.so`. `cb-test.sh` and `cb3-val.sh` ran the revision before that check (`71971e93`, the copy in
`receipts/2026-12-09-nvfp4-gather-two-rows-per-lane/`), whose dumps carry no build. `cb3-val.sh` dumps arm m in
`venv-cbm` and arm h in `venv-cbh2`, and `cb3-val.log` shows their wheels: `+07508f3` and `+f097d97`.
