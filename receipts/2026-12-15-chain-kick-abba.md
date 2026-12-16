# Chained replay: submit at the flush budget (matched ABBA)

Date: 2026-12-15 (local), 2026-12-16T00:28Z to 00:31Z.
Machine: 14-inch M2 Max MacBook Pro (GPU G14C), kernel
`7.3.0-2-20261110.1-lab-ARCH`, system Vulkan driver package
`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`.
Build: ONE build for every leg, commit `343f2abd5`
(`libmlx.so` sha256 `80ad5707a1ceab0ad189354ffc9545f3e01afbc7856a9a143192016b5ea0f1d5`,
`step_cpp` sha256 `dcef733b5380bfb7064061bf912cd5a45f4e44cf7662c6f70b8eafc00ac7b583`).
The arms differ only in one environment variable.

## Workload

`tools/step-shootout/step_cpp` on Qwen3.8-2B-mlx-4Bit, cache length 512,
10 prompt tokens, 257 greedy tokens per leg. Each leg is one fresh process.
`ImportedFunction::call_chain` runs 8 copies of the step per call. 254 of
the 257 tokens come from chained calls.

| arm | setting | mid-chain submissions per 8-copy call |
|-----|---------|---------------------------------------|
| A | `MLX_OMARCHY_CHAIN_KICK=0` | 0 |
| B | unset (submit at the eager flush budget) | 7 |
| C | `MLX_OMARCHY_CHAIN_KICK=1` | 7 |

One copy is 256 nodes and 63251 work-groups on this graph. That is over the
default flush budget, so arm B submits at every copy boundary, the same as
arm C. A debug run of 30 chained tokens (calls of 8, 8, 8 and 6 copies)
printed 0 kick lines in arm A and 26 in each of arms B and C.

## Metric

Fixed before the run: per leg, the mean of `wall_ms` over the rows with
`"chained":true` in the leg output. The runner writes the wall time of one
`call_chain` call divided by 8 into each chained row. Token ids of every
leg are compared with the ids of an eager run of the same graphs.

Prediction: in each block every kick leg is below every A leg, and all ids
match. Falsifier: any overlap between the arms of a block, or any id
mismatch.

## Result

Order A B B A A B B A, then A C C A A C C A. The job ran alone on the GPU.

| leg | arm | ms per chained token | ids |
|-----|-----|----------------------|-----|
| 01 | A | 7.4748 | match |
| 02 | B | 7.4096 | match |
| 03 | B | 7.3096 | match |
| 04 | A | 7.4652 | match |
| 05 | A | 7.4991 | match |
| 06 | B | 7.3792 | match |
| 07 | B | 7.3736 | match |
| 08 | A | 7.4953 | match |
| 09 | A | 7.5467 | match |
| 10 | C | 7.3609 | match |
| 11 | C | 7.3629 | match |
| 12 | A | 7.5020 | match |
| 13 | A | 7.5207 | match |
| 14 | C | 7.3386 | match |
| 15 | C | 7.3632 | match |
| 16 | A | 7.5185 | match |

| block | arm | legs | mean ms | min | max | tok/s |
|-------|-----|------|---------|-----|-----|-------|
| 1 | A | 4 | 7.4836 | 7.4652 | 7.4991 | 133.63 |
| 1 | B | 4 | 7.3680 | 7.3096 | 7.4096 | 135.72 |
| 2 | A | 4 | 7.5220 | 7.5020 | 7.5467 | 132.94 |
| 2 | C | 4 | 7.3564 | 7.3386 | 7.3632 | 135.94 |

The arms do not overlap in either block. Arm B is 1.5% below arm A and
arm C is 2.2% below arm A. All 16 legs match the eager ids. The driver
reported 0 GPU timeouts during the job.

## Limits

- 4 legs per arm in each block. One machine, one model, one chain length.
- An earlier run with 129 tokens per leg used the whole-leg tok/s as its
  metric. One 471 ms first call is a third of such a leg, and that metric
  did not separate the arms (arm A alone ranged from 83.7 to 107.7 tok/s).
  The chained-token means of that run gave the same order: A 7.534, B 7.397,
  then A 7.560, C 7.402.
- The GPU time each submission holds the queue was not measured.
