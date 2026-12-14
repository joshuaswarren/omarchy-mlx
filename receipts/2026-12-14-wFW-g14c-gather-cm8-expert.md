# G14C expert-aligned coopmat8 affine gather tile

Change: `GatherQmmTileAffineCoopmat8Exp{BF16,F16}` (`-DEXPERT_ALIGNED=1` build of
`shaders/gather_qmm_tile_affine_coopmat8.comp`). Workgroup `j` runs every
per-expert 32-row chunk whose start falls in sorted rows `[32j, 32j + 32)`, so
no block straddles two experts. Same grid as the fixed-block build. Default on
G14C; `MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT=0` restores the fixed 32-row blocks.

Scope: only where the coopmat8 tile already runs (sorted affine gather, G14C
admits at >= 24 average rows per expert, i.e. Qwen3.8-35B-A3B prefill >= 768
tokens). Shorter prefills and decode are unchanged.

## Setup

- Device: Apple M2 Max (G14C B1), Mesa 26.3.0-devel Borealis (Honeykrisp-derived),
  `libvulkan_asahi.so` sha256 `d85408e6e7fbcb6a01d2ad1ed265412304dd0f3e26ed997f3378d109824767b0`,
  kernel 7.3.0-6-1-egpu-ARCH.
- Wheel: `mlx_omarchy-0.32.4.dev202612142312+f1bbfd2` built from `f1bbfd2`
  (based on `897feb8`, before #2418 merged). The PR was then rebased onto
  #2418; conflicts were append points only (`compute.h`, `device.h`,
  `test_matmul_family.cpp`), and this change's shader, dispatch and test
  payload is unchanged. #2418's rows kernel takes 4-24 rows per expert and
  the coopmat8 tile >= 24, so the measured routes are disjoint from it. The
  kvarn-k4v2 parity receipt was re-run at the rebased head `4fccf23`.
- Arms: one wheel; before = `MLX_OMARCHY_GATHER_QMM_COOPMAT8_EXPERT=0`, after = default.
- Model: Qwen3.8-35B-A3B distill, affine Q4 group 64 (MoE gates Q8), bf16.

## Bit exactness

- `tests/test_gather_qmm_coopmat8_expert.py --require-runtime` on the M2 Max:
  5/5 cases (bf16 and f16; Q4 g32/g64/g128 and Q8 g32/g64; one hot expert with
  40% of rows, empty experts, runs not multiples of 8 or 32) dispatch the
  expert-aligned kernel and produce output bytes (sha256) equal to the
  fixed-block kernel; the trace shows neither kernel in the other arm.
- Every op-level ABBA case below: identical output sha256 across all legs of both arms.
- E2E: greedy 24-token digests equal across arms at every prefill length.
- The default (non-`EXPERT_ALIGNED`) builds compile to SPIR-V byte-identical
  to main (glslangValidator, bf16 and f16).
- `tests/test_gather_qmm_coopmat8.py` (fp64 reference) passes with the new
  default and with the tile forced.

## Op level: 4-pair interleaved ABBA

Each leg is a fresh process running all cases (2 warm-ups, median of 9 timed
calls). Pair i runs (new, old) when i is odd and (old, new) when even.
Command: `python3 wfw_cm8x_abba.py <venv> <compute.h> "" 9`.
Shapes: Qwen3.8-35B-A3B (E=256, top-8; gate K=2048 N=512, down K=512 N=2048)
and Qwen1.5-MoE (E=60; K=2048 N=1408 / K=1408 N=2048). `skew` draws experts
from a Zipf(1.0) law (hottest expert ~16% of rows).

| case | before (us) | after (us) | speedup | paired wins | bytes |
|---|---|---|---|---|---|
| q35_gate_pf768 | 5995.9 | 3937.3 | 1.52x | 4/4 | identical |
| q35_down_pf768 | 5550.2 | 3661.2 | 1.52x | 4/4 | identical |
| q35_gate_pf1024 | 6519.1 | 5204.7 | 1.25x | 4/4 | identical |
| q35_down_pf1024 | 6394.1 | 4791.5 | 1.33x | 4/4 | identical |
| q35_gate_pf2048 | 9862.8 | 7982.4 | 1.24x | 4/4 | identical |
| q35_down_pf2048 | 9514.9 | 7781.9 | 1.22x | 4/4 | identical |
| q35_gate_pf4096 | 16045.5 | 13677.1 | 1.17x | 4/4 | identical |
| q35_down_pf4096 | 15807.6 | 13887.2 | 1.14x | 4/4 | identical |
| q35_gate_pf1024_skew | 7492.5 | 6089.6 | 1.23x | 4/4 | identical |
| q35_down_pf1024_skew | 6376.1 | 5412.1 | 1.18x | 4/4 | identical |
| q35_gate_pf2048_f16 | 9003.0 | 7439.6 | 1.21x | 4/4 | identical |
| q35_down_pf2048_f16 | 8598.8 | 7287.4 | 1.18x | 4/4 | identical |
| q35_gate_pf2048_q8 | 13910.2 | 11535.0 | 1.21x | 4/4 | identical |
| q15_gate_pf1024 | 6848.7 | 5804.6 | 1.18x | 4/4 | identical |
| q15_down_pf1024 | 6691.7 | 5639.2 | 1.19x | 4/4 | identical |

Raw per-pair medians (us, before / after), in table order:

```
q35_gate_pf768        old=[6006.8, 5970.3, 5984.9, 6114.3]    new=[3908.1, 3984.7, 3927.5, 3947.1]
q35_down_pf768        old=[5593.7, 5545.7, 5554.7, 5539.6]    new=[3638.4, 3678.2, 3667.0, 3655.5]
q35_gate_pf1024       old=[6506.5, 6485.2, 6531.7, 6602.5]    new=[5192.1, 5227.9, 5207.8, 5201.6]
q35_down_pf1024       old=[6376.7, 6389.2, 6399.0, 6438.6]    new=[4798.0, 4805.6, 4785.0, 4768.9]
q35_gate_pf2048       old=[9912.3, 9871.9, 9844.8, 9853.6]    new=[7977.4, 7946.7, 8049.6, 7987.3]
q35_down_pf2048       old=[9492.5, 9522.8, 9507.0, 9549.2]    new=[7782.7, 7781.1, 7778.0, 7784.1]
q35_gate_pf4096       old=[16071.6, 15999.5, 16051.5, 16039.5] new=[13666.5, 13687.8, 13716.2, 13665.8]
q35_down_pf4096       old=[15808.2, 15806.3, 15809.6, 15807.0] new=[13878.0, 13873.1, 13947.3, 13896.4]
q35_gate_pf1024_skew  old=[7612.1, 7458.9, 7526.1, 7400.5]    new=[6080.8, 6250.4, 6098.4, 6067.6]
q35_down_pf1024_skew  old=[6317.8, 6384.0, 6368.3, 6393.2]    new=[5396.4, 5407.5, 5416.8, 5425.3]
q35_gate_pf2048_f16   old=[9009.5, 8996.5, 8951.5, 9034.5]    new=[7402.3, 7441.2, 7456.5, 7438.0]
q35_down_pf2048_f16   old=[8590.3, 8603.2, 8626.9, 8594.4]    new=[7285.4, 7275.3, 7289.5, 7292.3]
q35_gate_pf2048_q8    old=[13874.4, 13847.1, 13946.1, 13966.4] new=[11552.8, 11569.8, 11489.6, 11517.2]
q15_gate_pf1024       old=[6854.9, 6785.0, 6873.1, 6842.5]    new=[5816.6, 5792.6, 5788.3, 5849.5]
q15_down_pf1024       old=[6673.2, 6695.9, 6687.5, 6737.8]    new=[5636.4, 5626.3, 5642.1, 5653.1]
```

## End to end: Qwen3.8-35B-A3B prefill, 4-pair interleaved ABBA

Each leg is a fresh process: load, 1 warm prefill, median of 3 timed prefills,
then a 24-token greedy decode whose token digest must match across arms.
Command: `python3 wfw_cm8x_e2e.py <venv> <model> <pf> 3 24`.

| prefill | before (tok/s) | after (tok/s) | change | paired wins | greedy digest |
|---|---|---|---|---|---|
| 768 | 718.3 | 798.2 | +11.1% | 4/4 | 6db7e09aea15e029 (both) |
| 1024 | 779.0 | 861.7 | +10.6% | 4/4 | 99aedf81573d7ed1 (both) |
| 2048 | 886.2 | 957.3 | +8.0% | 4/4 | 391b068a1437846c (both) |

```
pf768   old=[718.4, 718.3, 718.7, 716.8] new=[798.2, 795.4, 799.3, 798.3]
pf1024  old=[779.0, 779.5, 778.7, 779.0] new=[862.5, 860.1, 862.9, 860.9]
pf2048  old=[885.7, 886.4, 887.5, 886.0] new=[957.4, 956.9, 958.0, 957.3]
```

Not measured end to end: pf4096. Its before arm fails on this host with
`VK_ERROR_OUT_OF_DEVICE_MEMORY` on a 1 GiB allocation (44.7 GB already active:
the 19 GB model staged in a RAM-backed /tmp plus another resident server). The
op-level pf4096 rows above cover that shape.

## Design note

A first version mapped grid y to (expert, slot) with avg-chunks + 1 slots per
expert. It won 1.06x-1.51x on uniform routing but lost 0.78x-0.88x (0/4) on
the Zipf-skewed cases: a hot expert's ~41 chunks ran serially on two
workgroups. The shipped mapping (chunks owned by the window their start falls
in) spreads a hot expert's chunks one per window and keeps the original grid.
