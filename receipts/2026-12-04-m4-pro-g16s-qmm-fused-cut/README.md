# G16S: pick the one-pass Q4 prefill kernel by its 128-row tile fill

Stacked on #1729 (vectorized dequantize) and #1728 (one-pass kernel). With
the vectorized dequantize the two-pass route costs about 3.49 ms per 64 rows
plus 3.1 ms of dequantize per Qwen3-8B layer, and the one-pass kernel about
7.3 ms per 128 rows. The one-pass kernel runs 128-row tiles, the dense
matmul of the two-pass route 64-row tiles, so whenever the last 128-row tile
is at most half full the one-pass kernel computes up to 64 extra rows and
loses; when it is more than half full it wins by the dequantize it skips.

Rule (`omarchy::qmm_fused_q4_use`, unset): G16S, at most 1408 rows, and
`rows % 128` is 0 or above 64. Previously: G16S below 1536 rows. `0` and
other values behave as before.

## Setup

- Apple M4 Pro (G16S), kernel 7.3.0-1-41-ARCH, Aurora Mesa.
- One build per comparison; arms differ only in `MLX_OMARCHY_QMM_FUSED_Q4`.
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000`
  (prefill also `MLX_OMARCHY_CPU_UCLAMP=0`). No progress callback, no cool-down waits.

## Layer qmm (`tools/qmm_layer.py`, `data/qmm-layer.txt`)

Sum over the Qwen3-8B projections, ms, mean of two runs.

| rows | rows % 128 | two-pass | one-pass | new rule picks |
| --- | --- | --- | --- | --- |
| 576 | 64 | 36.4 | 37.9 | two-pass |
| 704 | 64 | 43.3 | 44.6 | two-pass |
| 768 | 0 | 45.4 | 44.9 | one-pass |
| 832 | 64 | 50.4 | 51.9 | two-pass |
| 960 | 64 | 57.2 | 58.6 | two-pass |
| 1023 | 127 | 58.8 | 58.6 | one-pass |
| 1056 | 32 | 62.2 | 66.1 | two-pass |
| 1088 | 64 | 63.5 | 65.9 | two-pass |
| 1152 | 0 | 66.8 | 66.1 | one-pass |
| 1216 | 64 | 70.4 | 73.1 | two-pass |
| 1280 | 0 | 73.8 | 73.3 | one-pass |
| 1344 | 64 | 77.7 | 80.0 | two-pass |
| 1408 | 0 | 81.0 | 80.0 | one-pass |
| 1536 | 0 | 86.2 | 87.3 | two-pass |
| 2048 | 0 | 113.2 | 114.8 | two-pass |

## End to end (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths whose prefill chunk lands in a half-full
128-row tile (T = two-pass, the new choice; F = one-pass, the old one),
T F F T, median of the last two of three reps per visit.

| prompt tokens (rows) | T visits | F visits | change |
| --- | --- | --- | --- |
| 833 (832) | 432.9 / 431.3 | 414.4 / 414.4 | +4.2 % |
| 961 (960) | 436.0 / 430.3 | 424.3 / 425.5 | +1.9 % |
| 1057 (1056) | 442.4 / 431.0 | 415.3 / 415.6 | +5.3 % |

Every T visit is above every F visit. Rows the rule keeps on the one-pass
kernel are unchanged.

## Accuracy

Both routes are bit-identical (#1728), so outputs do not change.

## Tests

`test_matmul_family.cpp` "bf16 Q4 one-pass prefill: rule, kernel and
bit-equal to the two-pass route": the rule checks now cover 1024, 1217 and
1408 rows (one-pass) and 576, 1025, 1088, 1409, 1535 and 1536 rows
(two-pass). The device part is unchanged and passes.
