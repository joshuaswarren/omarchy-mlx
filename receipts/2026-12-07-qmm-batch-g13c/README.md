# Dense 4-bit batch GEMV cost per row count on the 16-inch M1 Max (G13C)

Question: what does a dense q4/g64 GEMV cost at M = 2..8 rows compared with
M = 1, on Inkling-2-Mini's projection shapes, and why. LoopAhead v2 batches
rows across loop passes, so its step cost is this ratio.

Hardware: 16-inch M1 Max MacBook Pro (G13C), Borealis Vulkan driver.
Harness: `qmm_batch_bench.py` in this directory. Each (N, K) shape gets enough
distinct weights that one pass reads about 100 MB, so the system cache cannot
hold them. One sample runs x[M, K] @ W.T against every weight in one eval.
Every (shape, M, arm) cell runs once per round in a rotated order; the median
of 9 rounds is reported. Every row of an M-row call is compared with the same
row run alone (`rowinv`). The dispatch trace names the kernel each cell runs.
`--ab NAME=VALUE` runs a route variable on (B) and off (A) inside the same
rounds; route variables are re-read on every eval.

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
