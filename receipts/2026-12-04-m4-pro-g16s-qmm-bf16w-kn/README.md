# G16S: K x N transposed bf16 weight layout for two-pass Q4 prefill (`DequantQ4BF16T`)

In the two-pass `MLX_OMARCHY_QMM_BF16W` route, dequantizing the `[N, K]` 4-bit weight
as a row-major `[N, K]` bf16 temporary and contracting it as a transposed (`NT`) right
operand causes each lane's cooperative-matrix B-fragment load (a pair of adjacent `n`
values along the column axis) to issue two separate 16-bit loads `K` elements apart.

This change adds `DequantQ4BF16T` (`shaders/dequant_q4_bf16_t.comp`), which dequantizes
each 64(n) x 64(k) tile through shared memory directly into a row-major `[K, N]` bf16
temporary. The dense cooperative-matrix matmul then consumes it as a plain
non-transposed (`NN`) right operand, loading each lane's pair of `n` values as one
contiguous 32-bit word.

- Arithmetic and round-to-nearest-even bf16 packing match `dequant.comp` and
  `dequant_q4_bf16_v.comp`; outputs are **bit-identical** to the `[N, K]` route.
- Controlled live by `MLX_OMARCHY_QMM_BF16W_KN` (unset or any non-`0` value enables
  `[K, N]` when `n % 64 == 0`, `k % 64 == 0`, row-contiguous weights/scales/biases,
  bf16 scales/biases, and even weight offset; `0` restores `[N, K]`).
- Because `[K, N]` two-pass beats the one-pass `QmmDirectQ4BF16` kernel (`#1728`) at
  every measured row count from 576 to 2048 (and ties within 0.7 % at 512),
  `omarchy::qmm_fused_q4_use` now defaults to `false` (still opt-in via
  `MLX_OMARCHY_QMM_FUSED_Q4=1`).

## Setup

- Apple M4 Pro (G16S), kernel 7.3.0-1-41-ARCH, Aurora Mesa.
- Single build from this branch (on top of `39d36442`, including `#1729` `DequantQ4BF16V`
  in the `[N, K]` baseline arm); arms differ only in `MLX_OMARCHY_QMM_BF16W_KN` and
  `MLX_OMARCHY_QMM_FUSED_Q4`.
- `MESA_SHADER_CACHE_DISABLE=true`, `MLX_OMARCHY_WAVE_SCHED=1`,
  `MLX_OMARCHY_BATCH_WORK=40000`, `MLX_OMARCHY_CPU_UCLAMP=0`,
  `MLX_OMARCHY_NORM_APPLE_4096=1`.

## Layer QMM sweep (`tools/qmm_layer_kn.py`, `data/qmm-layer.txt`)

Sum over Qwen3-8B projection shapes (`2x 4096x4096`, `2x 4096x12288`, `1x 12288x4096`,
`2x 4096x1024`), two full passes, ms (`nk` includes `#1729` `DequantQ4BF16V`):

| rows | `[N, K]` two-pass (`#1729`) | one-pass fused (`#1728`) | `[K, N]` two-pass (this PR) | vs `[N, K]` | vs fused |
| --- | --- | --- | --- | --- | --- |
| 512 | 31.38 / 31.33 | 30.48 / 30.57 | 30.68 / 30.84 | -1.9 % | +0.7 % |
| 576 | 34.92 / 35.09 | 37.72 / 37.78 | **34.12 / 34.10** | -2.6 % | **-9.6 %** |
| 768 | 45.24 / 45.19 | 44.58 / 44.41 | **44.14 / 44.01** | -2.5 % | -1.0 % |
| 1023 | 58.54 / 58.62 | 58.19 / 58.20 | **57.32 / 57.27** | -2.2 % | **-1.6 %** |
| 1152 | 65.48 / 65.36 | 65.56 / 65.65 | **63.91 / 63.89** | -2.3 % | **-2.6 %** |
| 1280 | 72.24 / 72.35 | 72.52 / 72.31 | **70.61 / 70.43** | -2.5 % | **-2.6 %** |
| 1408 | 79.40 / 79.40 | 79.47 / 79.52 | **76.98 / 76.97** | -3.0 % | **-3.2 %** |
| 1536 | 85.68 / 85.79 | 86.52 / 86.61 | **83.78 / 83.90** | -2.2 % | **-3.1 %** |
| 2048 | 112.79 / 112.79 | 113.80 / 114.01 | **110.07 / 110.17** | -2.4 % | **-3.3 %** |

Note: pairing this route with `MatmulDirectBF16NnK6S8` (PR #1735) drops 2048-row layer
qmm further to ~108 ms and 512 rows to ~30.1 ms.

## End-to-end ABBA: Qwen3.5-4B-MLX-4bit (`tools/qwen35_abba.py`, `data/qwen35-abba.txt`)

Single build from this branch, M K K M order, 3 reps per visit (`M`: `KN=0, FUSED=0`;
`K`: `KN=1, FUSED=0`), greedy 8-token digest identical across every visit and rep:

| prompt tokens | `[N, K]` tok/s (warm reps) | `[K, N]` tok/s (warm reps) | change | greedy 8-tok sha |
| --- | --- | --- | --- | --- |
| 1024 | 675.4 - 679.2 (median 678.7) | 687.3 - 691.1 (median 689.3) | **+1.6 % (disjoint)** | `65f92ae167d1` (identical) |
| 2048 | 701.7 - 708.6 (median 703.7) | 713.3 - 718.4 (median 716.3) | **+1.8 % (disjoint)** | `aa9ee4394b8e` (identical) |
| 4096 | 681.8 - 686.7 (median 684.9) | 690.6 - 698.2 (median 694.6) | **+1.4 % (disjoint)** | `97cdd44eb79c` (identical) |

## End-to-end ABBA: Qwen3-8B-4bit (`tools/prefill_probe.py`, `data/qwen3-8b-abba.txt`)

Exact prompt lengths, V B B V order, 3 reps per visit (measured on the same
`DequantQ4BF16T` shader on M4 Pro; at 1024 tokens both arms in that prototype still ran
the one-pass kernel before `qmm_fused_q4_use` was turned off by default):

| prompt tokens | `[N, K]` tok/s (clean visit) | `[K, N]` tok/s (both visits) | change |
| --- | --- | --- | --- |
| 2048 | 451.2 - 453.0 (median 452.1) | 462.8 - 464.4 (median 463.5) | **+2.5 % (disjoint)** |
| 4096 | 427.6 - 428.7 (median 428.2) | 435.0 - 437.4 (median 436.2) | **+1.9 % (disjoint)** |

## Tests

- `overlay/tests/omarchy/test_matmul_family.cpp`:
  - `bf16 Q4 two-pass prefill: K x N weight layout equals the N x K route`: verifies
    default unset `MLX_OMARCHY_QMM_FUSED_Q4` + `MLX_OMARCHY_QMM_BF16W_KN=1` dispatches
    the NN dense matmul kernel and matches both the explicit dense `matmul(x, deq_kn)`
    reference and the `[N, K]` route bit for bit across `{1, 1024, 384}`,
    `{1, 600, 384}`, `{700, 384}`, and batched `{2, 520, 384}`.
  - `bf16 Q4 one-pass prefill: rule, kernel and bit-equal to the two-pass route`:
    updated default-unset assertions to `false`; explicit `=1` opt-in and bit-equal
    checks unchanged.
- Both test cases pass on G16S (2/2, 59/59 assertions).
