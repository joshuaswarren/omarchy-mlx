# G13G: Q4 GEMV + residual + RMSNorm at width 2560 (Qwen3-4B), bit-identical

2026-12-23. Apple M1 (G13G B1), 16 GB, kernel 7.3.0-6-1-ARCH, vulkan-aurora
1:27.0.0_devel.20261216.243640.bd50f401232-1. SPIR-V and wheel built with glslc
2026.3. Base `8cb4ac4d6`. Other programs were running on the machine (load 2 to
3), so every comparison is paired inside one process.

## Problem

`QmmVecQ4ResNormVec4BF16R2S32W2` multiplies, adds the residual and, in the last
workgroup to finish, runs the RMSNorm of the row. That last step runs alone.
Widths 2048 and 4096 fetch the row there in one or two uvec4 per lane. Width 2560
was not in that branch and took the scalar path: per lane ten 16-bit loads for
the squares, ten for the values, ten for the weights and ten 16-bit stores. The
fast-only build of the kernel was limited to 2048 and 4096 as well (#1068).

Qwen3-4B has width 2560 and runs this kernel 72 times per token on G13G.

## Change

`QmmVecQ4ResNormVec4BF16R2S32W2FastD2560` (`qmm_vec.comp -DQMM_RESNORM_D2560`),
for this width only. Each lane keeps its own ten elements in the same order, and
the same tree over eight subgroups. Two uvec4 always cover the five 32-bit words
of a lane, so only the fetch changes. The build also uses the fast-only loop,
packed stores, and skips the GEMV output when nothing reads it.

On by default on G13G, the only part measured.
`MLX_OMARCHY_RESNORM_D2560_FAST=0` restores the old kernel. `=1` turns the new
one on for any part that runs the R2S32W2 route at this width; no other part was
tested.

## Kernel time

GPU timestamps, `rn_bench.c`, 6 processes with 20 rounds each, 40 dispatches per
sample, arms interleaved. Percent is the median of the paired ratios.

| N x K | Old | New norm step only | New kernel | Old again |
|---|---:|---:|---:|---:|
| 2560 x 4096 | 119.5 us | -5.8% (112/120) | **90.4 us, -22.6% (118/120)** | -0.5% (71/120) |
| 2560 x 9728 | 295.7 us | -3.2% (92/120) | **267.7 us, -10.0% (105/120)** | -1.3% (68/120) |

The paired saving is 27 to 28 us per call at both shapes. The norm step alone
gives 7 to 10 us of it. The rest comes from the fast-only build; which part of it
was not separated.

`QmmVecQ4ResNormVec4BF16R2S32W2` compiles to 1641 instructions and 87 registers
on G13G, the new kernel to 543 and 69. Neither spills.

## Decode

Not measured yet. This receipt is a draft until it is.

## Bits

- GEMV output, sum and norm: 0 of 7,680,000 elements differ in each, at both
  shapes, 3000 input seeds per shape, including infinities and NaN.
- A first run of this check was invalid. A kernel that adds the squares of a lane
  in reverse order passed 600 of 600 cases: with ordinary values one lane is about
  1/256 of the sum, and a changed last bit is lost in the bf16 rounding.
  `order_sensitivity.py` models this. The inputs now include rows whose energy
  sits in one lane, as one value near 1 and nine near 2^-12.
- With them, two broken kernels are caught at both shapes: the reversed order (40
  and 36 seeds) and the grouping of the sibling kernel `...R2S10W2VecFast`, one
  uvec4 per lane (20 and 18 seeds).
- The new unit test in `omarchy_fused_chain_tests` uses such inputs. On the M1 it
  ran the fused kernels in 40 of 40 rounds and passed.
- All 171 other `qmm_vec.comp` builds are byte-identical SPIR-V to `main`.

## Limits

- The planner folds width 2560 only on listed Apple parts. On lavapipe the new
  unit test runs the composed path in both arms and says so (0 of 40 rounds). CI
  does not check this kernel's output; the M1 runs above do.
- Only Qwen3-4B-4bit was run as a model.
