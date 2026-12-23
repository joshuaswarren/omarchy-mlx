# M2 Max (G14C) decode: software-pipelined Multi upfront tile — measured and not shipped

Receipts-only. Nothing here changes code on main; the variant kernels exist
on branch `w7W/g14c-multi-upfast-p2` @ `57cb4069a` for reproduction. This is
the third falsified lever of the G14C decode sweep (siblings:
`receipts/2026-12-18-g14c-decode-variant-sweep-falsified.md`,
`receipts/2026-12-18-g14c-inproj-ba-fold-sg32fast-falsified.md`) and the
first entry of the CARD-QUEUE card "G14C multi-matvec kernel efficiency".

Same decode harness as the sibling receipts: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
(snapshot `0867d98b`), raw prompt "What is the capital of France?", greedy 32
tokens, `flock -w 600` on the GPU lock, `MLX_DISABLE_COMPILE=1`, release wheel
`+57cb4069` built from the branch. Every leg produced greedy `ids_sha256_16`
`d2911863770a7bee` — bit-identical on all arms, as the schedule is 0-ULP by
construction.

## Why the Multi tile

`MLX_OMARCHY_QMM_GEOM=2x4` (both word and multi matrices on the plain serial
tiles) costs **−7.1%** (154.55 / 154.98 vs 166.37 / 166.14 baseline, same
harness). The `2x4am` arm (multi stays on `R2S8W2`, word drops to plain 2x4)
is a wash (165.5 vs 165.4) — so the word tiles are already near their
roofline and the Multi tile carries essentially all of that −7%. On G14C
the Multi pick is `R2S16W2UpfrontFast3M` (≤3-member groups, 512 threads)
with `R2S16W2UpfrontFast` for the 4-member remainder.

## Change under test (branch `w7W/g14c-multi-upfast-p2`)

`QMM_W2_PIPE` twins of the Multi upfront fast tiles —
`QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFastP2`, `...UpfrontFast3MP2`, and
`R2S8W2UpfrontFastP2` — reusing the existing software-pipelined upfront
uvec2 loop already shipped for the word/resnorm/swiglu tiles: iteration
wi+1's weight/scale/bias/x loads issue before the wi fma block so two
iterations of DRAM requests stay in flight. Identical geometry and
per-iteration fma order (0-ULP by construction). Opt-in via
`MLX_OMARCHY_MULTI_UPFAST_P2=1` wherever the serial UpfrontFast pick is
reached; =0 vetoes. Three new `omarchy_shader` lines, enum entries
appended before `Count`, dispatch gates in `primitives.cpp`; all variants
compile clean under `glslc`/`spirv-val`.

## Measurement

10-pair interleaved ABBA (A B B A per round), same wheel, same model:

| Pair | A (serial) | B (P2) | Diff |
|---|---|---|---|
| 1 | 166.70 | 159.87 | −6.84 |
| 2 | 166.61 | 158.93 | −7.68 |
| 3 | 165.83 | 159.48 | −6.35 |
| 4 | 165.78 | 159.40 | −6.38 |
| 5 | 166.25 | 158.67 | −7.58 |
| 6 | 166.63 | 160.30 | −6.34 |
| 7 | 166.18 | 158.88 | −7.30 |
| 8 | 166.33 | 158.22 | −8.10 |
| 9 | 166.61 | 160.01 | −6.61 |
| 10 | 165.99 | 159.75 | −6.24 |

**Mean paired diff −6.94 tok/s (−4.17%), sd 0.67, paired t = −32.7,
10/10 pairs negative.** All 40 legs `ids_sha256_16 d2911863770a7bee`.

## Verdict

**Loses.** The pipelined schedule costs a clean −4.2% on the G14C Multi
tile — consistent direction with the word-tile P2 prior (jw16 B60 matched
ABBA −1.3% kernel GPU, and the word-tile `MLX_OMARCHY_WORD_R2S8W2_P2` leg
on this host was a wash), but larger. The upfront loop's DRAM-first load
order is already tuned for this part; double-buffering adds register
pressure without buying latency cover the serial order lacked.
`MLX_OMARCHY_MULTI_UPFAST_P2` stays opt-in and default-off.

## What this rules out

With this result the cheap schedule-variant space on the G14C Multi tile
is exhausted: geometry arms `2x16w2`/`2x16` lose, `1x8w2`/`2x4am` wash
(sibling receipt), `MULTI_3M_R4S8` loses (−1.7%), the member-specialized
`MLX_OMARCHY_QMM_MULTI_MEMBER` dispatch is unreachable on this part
(requires the base `R2S8W2` pick), and the FIFO/upfront/pipelined
schedule family is now measured in all directions. The remaining gap to
the word tile's ~272 GB/s is structural — per-member weight bases break
the single-matrix coalescing the word tile gets — not a schedule tweak.

## Reproduce

- Branch `w7W/g14c-multi-upfast-p2` @ `57cb4069a` carries the variants
  (CMake `qmm_vec_q4_multi_subgroup_bf16_r2s{8,16}w2_up_fast{,_3m}_p2`,
  enums appended before `Count`, gates `qmm_multi_upfast_p2_want` in
  `device.h`, picks in `primitives.cpp`). All three variants compile
  clean under `glslc -O --target-env=vulkan1.3` and `spirv-val`.
- Wheel `mlx_omarchy-0.32.4.dev202612181233+57cb4069` (sha256
  `ea2a5da1f39abb617407277c08ecfd89d931ee1921924919ec6e7f494921ef1e`).
- ABBA arms: A unset, B `MLX_OMARCHY_MULTI_UPFAST_P2=1`.
