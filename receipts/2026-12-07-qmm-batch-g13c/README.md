# Dense 4-bit batch GEMV cost per row count on the 16-inch M1 Max (G13C)

Question: what does a dense q4/g64 GEMV cost at M = 2..8 rows compared with
M = 1, on Inkling-2-Mini's projection shapes, and why. LoopAhead v2 batches
rows across loop passes, so its step cost is this ratio.

Hardware: 16-inch M1 Max MacBook Pro (G13C), Borealis Vulkan driver.
Harness: `qmm_batch_bench.py` in this directory. Each (N, K) shape gets enough
distinct weights that one pass reads about 100 MB, so the system cache cannot
hold them. One sample runs x[M, K] @ W.T against every weight in one eval.
Every (shape, M, arm) cell runs once per round in a rotated order; the median
of the rounds is reported. Every row of an M-row call is compared with the same
row run alone (`rowinv`). The dispatch trace names the kernel each cell runs.
Each `--ab NAME=VALUE` adds an arm that sets a route variable, run against arm
A in the same rounds; route variables are re-read on every eval.

The experiment builds (commits 3dee92c and 2c6e6bb) are on branch
`wFK/qmm-batch-p2`. What shipped is the 2-3 row R4S4 build, the default on
G13C (`MLX_OMARCHY_QMV_BATCH_R4`).

## Run identity

- Host: 16-inch M1 Max MacBook Pro (`apple,j316c`, `apple,t6001`). Vulkan device
  `Apple M1 Max (G13C C0)`, Borealis driver, Vulkan 1.4.363.
- Kernel: `Linux 7.3.0-2-20261110.1-lab-ARCH #2 SMP PREEMPT_DYNAMIC Thu Nov 12 03:29:12 UTC 2026 aarch64`.
- Firmware: OS firmware 13.5, `iBoot-8422.141.2`, m1n1 `1.0.0b18-g3f0fcc9d`.
- Each run held the GPU as one lab scheduler job, with `VK_ICD_FILENAMES` set to the
  Borealis ICD. The four-column job recorded no other GPU use and no GPU timeouts.
  During the quad-outer job another inference process used the GPU (the scheduler
  counted about 127 M GPU cycles); its arms alternate inside the run, so they shared
  that load. Each A/B compares its arms inside one run, on one driver build and one
  wheel. `vulkan-aurora` changed between runs (the pacman log upgrades it at
  2026-12-07T23:16:03Z):

| Run | Wheel | Harness | Vulkan driver (`vulkan-aurora`) |
|---|---|---|---|
| Baseline, x stage | `0.32.4.dev202612072043+0eb8e3ca4ab` | `cc168610`, `8d0515fc` | `1:26.3.0_devel.20261201.234660.a47a8a6766b-1` |
| Quad-outer | `0.32.4.dev202612072315+3dee92ca` | `b2099a95` | `1:26.3.0_devel.20261207.236187.ea19aab59df4-3` |
| Four columns | `0.32.4.dev202612072345+2c6e6bb6` | `2c6e6bb` | `1:26.3.0_devel.20261207.236187.ea19aab59df4-3` |

Commands, run from this directory. The `MLX_OMARCHY_QMV_BATCH_QO` arms exist only in
the experiment builds:

```
# Four columns (the default-enabling A/B)
python3 -u qmm_batch_bench.py --rounds 12 --ms 1,2,3,4,5,6,7,8 \
  --ab MLX_OMARCHY_QMV_BATCH_QO=r4s4 --ab MLX_OMARCHY_QMV_BATCH_QO=r4s8
# Quad-outer
python3 -u qmm_batch_bench.py --rounds 9 --ms 1,2,3,4,5,6,7,8 --ab MLX_OMARCHY_QMV_BATCH_QO=1
# Register use and threads per route
MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaderdb python3 -u shaderdb_probe.py 2 3 4 5 6 7 8
```

The baseline and x-stage logs were not kept; those tables name their wheel and
harness commits.

## Test battery

The doctest suites that run 2-3 row 4-bit QuantizedMatmul, the 16-profile capability
simulation matrix and the Vulkan device reopen check ran on the 16-inch M1 Max on
2026-12-08 (02:08-02:20Z), built from this PR's tree, `vulkan-aurora`
`1:26.3.0_devel.20261207.236187.ea19aab59df4-3`, one lab scheduler job each. The same
binaries then ran every failing suite and profile again with
`MLX_OMARCHY_QMV_BATCH_R4=0`:

| Suite | Route on (default) | Route off, same binaries |
|---|---|---|
| `omarchy_primitive_tests` | 117 of 117 pass | - |
| `omarchy_qmv_batch_tests` (holds the 2-3 row route case) | 8 of 10 pass | the same 2 cases fail |
| `omarchy_qmm_geometry_tests` | `2x16kcont k768` differs from `2x4` (10 values, max 19 ULP) | the same failure |
| `omarchy_fused_chain_tests` | 96 of 104 pass | the same 8 cases fail |
| `omarchy_matmul_family_tests` | 116 of 120 pass | the same 4 cases fail |
| `omarchy_capability_sim_tests`, 16 profiles | 8 profiles pass all 23 cases; 8 fail 1-2 | see below |
| `omarchy_runtime_tests` reopen | the device reopens in a fresh process | - |

No case fails only with the route on. In the four suites, the full runs with the route
off fail exactly the same cases; some of them pass when they run alone with either
setting, so they fail only inside their suite. In the capability matrix, `bf16 q4 g64
prefill routes per the profile` (nvidia-c16-coopmat) and the two `apple norm width`
cases (no-16bit-storage) fail with the route off too. `split-p2 dynamic fold matches the
composed route per profile` changes result between runs with either setting: it failed
with the route on in 7 profiles; with the route off it failed in 6 of them (4 alone, 2
inside the suite), and it passed alone with the route on in 3 of them, among them
m1-honeykrisp-fork, the one profile where it passed with the route off. The shader
changes outside the `QMM_BATCH_R4` guards are two `#error` checks, so the other
`qmm_vec.comp` builds compile as before. Harnesses: `qmv-tests-3.sh` (route on, each
failing case rerun alone with the route off) and `qmv-tests-4.sh` (route off over the
failing suites and profiles, the cases that passed alone rerun alone with the route on);
per-case logs stay with the lab run.

## Routes

2-D `(M, K)` x takes the small-T block path. One dispatch per call:

| M | Kernel | Grid at N = 3072 |
|---|---|---|
| 1 | `QmmVecQ4WordSubgroupBF16R2S8W2` (`...W2Fast` at K = 3072) | 192 |
| 2-4 | `QmmVecQ4Batch{2,3,4}W2S4BF16` (128 lanes, 8 columns) | 384 |
| 5-8 | `QmmVecQ4WordSubgroupBatch{5..8}R2S8BF16` (256 lanes, 16 columns) | 192 |

## Baseline (wheel +0eb8e3ca4ab, 75 C)

Median us per call; ratio to M = 1. Every row of every cell is bit-identical
to the row run alone.

| Shape (N x K) | M=1 | M=2 | M=3 | M=4 | M=6 | M=8 |
|---|---|---|---|---|---|---|
| 3072 x 2304 | 42.0 (94.8 GB/s) | 1.12 | 1.357 | 1.591 | 2.139 | 2.645 |
| 1024 x 2304 | 14.76 (89.9 GB/s) | 1.197 | 1.413 | 1.648 | 2.116 | 2.678 |
| 2304 x 3072 | 32.14 (123.9 GB/s) | 1.337 | 1.618 | 1.905 | 2.476 | 3.121 |
| 384 x 2304 | 7.36 (67.6 GB/s) | 1.174 | 1.337 | 1.502 | 1.883 | 2.324 |

## Shared-memory x stage does not help

`MLX_OMARCHY_QMV_B8_XSTAGE=1` stages each x window in shared memory once per
workgroup instead of once per slot (bit-identical). Interleaved A/B, 72-78 C,
harness 8d0515fc:

| Shape | M=8 shipped (us) | M=8 x-stage (us) | B/A |
|---|---|---|---|
| 3072 x 2304 | 91.32 | 104.58 | 1.145 |
| 1024 x 2304 | 32.42 | 36.50 | 1.126 |
| 2304 x 3072 | 83.05 | 97.49 | 1.174 |
| 384 x 2304 | 14.02 | 15.67 | 1.118 |

Both arms row-exact. Reading x is not what an extra row costs.

## Occupancy

`AGX_MESA_DEBUG=shaderdb` with `MESA_SHADER_CACHE_DISABLE=true`, N = 3072,
K = 2304. GPRs are 16-bit registers; threads is the per-core thread count the
register use allows.

| M | Kernel | Instructions | GPRs | Threads |
|---|---|---|---|---|
| 1 | R2S8W2 | 429 | 79 | 1024 |
| 2 | Batch2W2S4 | 366 | 123 | 832 |
| 3 | Batch3W2S4 | 479 | 135 | 768 |
| 4 | Batch4W2S4 | 587 | 143 | 704 |
| 6 | Batch6R2S8 | 813 | 159 | 640 |
| 8 | Batch8R2S8 | 1033 | 167 | 576 |

Threads x GPRs stays near 100k: the register file sets occupancy. The batch
loop keeps all 32 dequantized nibble floats of an iteration live while it
walks the rows, on top of two accumulators per row.

The single-row kernel fits t = 2.3 us + bytes / 137 GB/s across the three
K = 2304 shapes, so it runs at a fixed streaming rate. A batch build with
fewer resident threads has fewer loads in flight.

## Quad-outer batch: more threads, no speedup

Commit 3dee92c adds `QmmVecQ4WordSubgroupBatch{2..8}R2S8QoBF16`
(`MLX_OMARCHY_QMV_BATCH_QO=1`). The row loop runs inside each nibble quad,
so one quad's 8 nibbles stay live instead of 32; each row carries its dot
pair and input_sum across quads and reads x one quad (`uvec2`) at a time.
Every row keeps the shipped chain. Wheel +3dee92ca, harness b2099a95,
72-75 C, 9 rounds; `qo-ab.sh` ran the probe and the A/B as one guard ticket.

| M | Shipped GPRs / threads | Quad-outer GPRs / threads |
|---|---|---|
| 2 | 123 / 832 | 95 / 1024 |
| 3 | 135 / 768 | 103 / 1024 |
| 4 | 143 / 704 | 127 / 832 |
| 5 | 159 / 640 | 135 / 768 |
| 6 | 159 / 640 | 159 / 640 |
| 7 | 159 / 640 | 183 / 576 |
| 8 | 167 / 576 | 183 / 576 |

Shipped routes, ratio to M = 1 (arm A):

| Shape | M=1 us | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
|---|---|---|---|---|---|---|---|---|
| 3072 x 2304 | 33.02 | 1.277 | 1.714 | 1.712 | 2.002 | 2.710 | 3.028 | 2.788 |
| 1024 x 2304 | 12.93 | 1.166 | 1.418 | 1.626 | 1.890 | 2.111 | 2.309 | 2.543 |
| 2304 x 3072 | 28.76 | 1.342 | 1.565 | 1.793 | 2.093 | 2.380 | 2.595 | 2.756 |
| 384 x 2304 | 6.58 | 1.250 | 1.364 | 1.584 | 1.717 | 1.910 | 2.328 | 2.300 |

Quad-outer over shipped (B/A). At M = 1 both arms run the same kernel:

| Shape | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
|---|---|---|---|---|---|---|---|---|
| 3072 x 2304 | 0.992 | 0.897 | 0.855 | 1.022 | 1.198 | 1.116 | 0.911 | 1.075 |
| 1024 x 2304 | 0.898 | 0.947 | 0.975 | 1.001 | 1.027 | 1.065 | 1.083 | 1.061 |
| 2304 x 3072 | 0.934 | 0.923 | 1.027 | 1.118 | 1.176 | 1.211 | 1.221 | 0.981 |
| 384 x 2304 | 0.849 | 0.863 | 0.930 | 0.948 | 0.980 | 1.029 | 0.918 | 1.004 |

Every row of both arms is bit-identical to the row run alone. The M = 1
column shows an order bias of up to 15% in favor of B: in this harness
revision arm B always ran directly after arm A on the same weight bank.

At M = 5, where both arms use the same R2S8 structure, the quad-outer build
holds 768 threads against 640 and is still 3-18% slower; it issues twice
the x load instructions. More resident threads do not buy speed here. What
each extra row costs is per-slot work: every 32-lane slot reads and unpacks
the whole x row for only two output columns.

## Four columns per slot wins at M = 2-3

Commit 2c6e6bb gives each 32-lane slot four output columns (`QMM_BATCH_QR4`):
every x load, bf16 unpack and input_sum serves four columns, a row's x word
loads once as a `uvec4`, and weights load as `uvec2` pairs. R4S4 runs 128-lane
workgroups (16 columns, the single-row grid); R4S8 runs 256 lanes (32 columns).
Wheel +2c6e6bb6, harness 2c6e6bb, 73-77 C, 12 rounds with the arm order rotating
every round, `r4-ab.sh` as one guard ticket. All 84 row checks (3 arms, 4
shapes, M = 2..8) are bit-identical to the row run alone.

| M | R4S4 GPRs / threads | R4S8 GPRs / threads |
|---|---|---|
| 2 | 133 / 768 | 133 / 768 |
| 3 | 159 / 640 | 159 / 640 |
| 4 | 183 / 576 | 183 / 576 |
| 5 | 207 / 512 | 207 / 512 |
| 6 | 231 / 448 | 231 / 448 |
| 7-8 | 255 / 384 | 255 / 384 |

Time over the shipped routes (B/A). At M = 1 all arms run the same kernel, so
that column is the noise floor:

| Shape | Arm | M=1 | M=2 | M=3 | M=4 | M=5 | M=6 | M=7 | M=8 |
|---|---|---|---|---|---|---|---|---|---|
| 3072 x 2304 | R4S4 | 1.017 | 0.910 | 0.905 | 0.927 | 0.937 | 0.912 | 1.105 | 1.212 |
| 3072 x 2304 | R4S8 | 1.030 | 0.903 | 0.924 | 0.922 | 0.953 | 0.987 | 1.029 | 1.396 |
| 1024 x 2304 | R4S4 | 1.033 | 0.878 | 0.910 | 1.063 | 1.011 | 0.818 | 1.138 | 1.273 |
| 1024 x 2304 | R4S8 | 0.974 | 0.870 | 0.900 | 0.942 | 0.965 | 0.915 | 0.952 | 1.194 |
| 2304 x 3072 | R4S4 | 1.054 | 0.886 | 0.822 | 1.069 | 0.783 | 1.108 | 1.143 | 1.240 |
| 2304 x 3072 | R4S8 | 1.051 | 0.908 | 0.964 | 1.021 | 0.917 | 0.998 | 1.160 | 1.252 |
| 384 x 2304 | R4S4 | 0.946 | 0.964 | 0.913 | 1.011 | 1.019 | 0.936 | 1.063 | 1.222 |
| 384 x 2304 | R4S8 | 0.945 | 0.941 | 0.895 | 0.993 | 1.055 | 0.975 | 1.026 | 1.264 |

Shipped routes in this run, us per call (ratio to M = 1):

| Shape | M=1 | M=2 | M=3 | M=4 |
|---|---|---|---|---|
| 3072 x 2304 | 31.26 | 41.20 (1.318) | 49.41 (1.581) | 56.79 (1.817) |
| 1024 x 2304 | 10.69 | 14.32 (1.339) | 17.73 (1.658) | 17.58 (1.645) |
| 2304 x 3072 | 24.66 | 37.43 (1.518) | 42.70 (1.731) | 45.10 (1.829) |
| 384 x 2304 | 5.96 | 7.16 (1.202) | 8.09 (1.359) | 8.62 (1.446) |

R4S4 is 4-18% faster at M = 2-3 on every shape, past the M = 1 noise floor
(0.95-1.05). From M = 4 its per-row state (four dot sums, input_sum, four
accumulators and the waiting x half per row) pushes occupancy down and the
shipped kernels hold even; at M = 7-8 R4 loses 3-40%.

## The floor for exact rows

A bit-identical row runs the single-row chain for every column: per four
elements one multiply, three fmas and one add (1.25 operations per element and
column), plus the bf16 unpack and input_sum shared by the slot's columns. With
four columns that is about 1.9 operations per element and column, or 13.3 M
operations per extra row at 3072 x 2304: 2.6 us at the M1 Max's peak ALU rate.
R4 spends about 6-7 us per extra row, about 40% of peak. At 70% of peak the
ratios would be about 1.1 (M = 2), 1.2 (M = 3), 1.35 (M = 4) and 1.8 (M = 8).
With exact rows, M = 3 and up cannot run close to M = 1 on this GPU.
