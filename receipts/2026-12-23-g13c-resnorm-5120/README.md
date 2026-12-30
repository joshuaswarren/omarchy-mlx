# G13C: Q4 GEMV + residual + RMSNorm in one dispatch at width 5120 (Qwen3.8-27B)

2026-12-23. **Draft: no GPU run yet.** The order of additions is checked on a
CPU driver. Bits on the M1 Max, kernel time and decode speed are not measured.

## Problem

Each layer of a decode step ends two projections with a residual add and an
RMSNorm. At widths 2048 and 4096 the norm is folded into the Q4 GEMV: the last
workgroup to finish runs it. Width 5120 is not folded, so the norm is a second
dispatch, up to 128 times per token in a 64-layer model.

| Model | Width | Before this change |
|---|---:|---|
| Qwen4-35B-A3B | 2048 | folded, has a fast build |
| Qwen3.5-9B | 4096 | folded, has a fast build |
| Qwen3.8-27B, Qwen3.5-27B | 5120 | not folded |

Widths are `hidden_size` from the published configs. Qwen's own Qwen4-27B config
is not public; one third-party dense build lists 5120.

## Change

`QmmVecQ4ResNormVec4BF16R2S32W2FastD5120` (`qmm_vec.comp -DQMM_RESNORM_D5120`),
selected on G13C (M1 Max) only.

The standalone norm at 5120 is `fast_norm.comp`, not the Apple-tree norm of 2048
and 4096. Lane `l` of 256 sums the squares of elements `l, l + 256, ...`, then a
halving tree adds the lanes. The fold does the same additions in the same order,
with one uvec4 load per eight elements. Strides 128, 64 and 32 read shared
memory; strides 16 to 1 are subgroup shuffles.

The out-gate and multi-row routes stay unfolded at 5120: they were not checked.
`MLX_OMARCHY_QMM_RESIDUAL_NORM=0` turns the fold off.

## Checked

| Check | Result |
|---|---|
| Order of additions, 200 seeds, 5120 x 512, llvmpipe | 0 of 1,024,000 norm elements differ from `fast_norm.comp` |
| Control: additions inside a lane reversed | caught, 11 elements in 6 seeds |
| Control: lane tree regrouped | caught, 1 element in 1 seed |
| Control: `mean + eps` contracted to an fma | caught, 3 elements in 1 seed |
| The other 171 `qmm_vec.comp` builds against `main` | byte-identical SPIR-V |

llvmpipe runs at most 16 lanes, and this kernel needs 32. The order check
therefore runs a scratch copy (`emulate_shuffles.py`) with the five shuffles done
through shared memory. It tests the source's order of additions. It does not test
the shipped SPIR-V, or how the Apple driver contracts multiply-adds. Without the
emulation the comparison fails on llvmpipe, as expected for 16 lanes.

## Not measured

- Bits on the M1 Max, 1000 seeds at 5120 x 6144 and 5120 x 17408, for this kernel
  and for the generic builds the host falls back to.
- Kernel time and Qwen3.8-27B decode, fold off against on in one wheel.

## Files

- `rn5120_bench.c`: bit check and GPU timing. It accepts only an Apple GPU; the
  order check used a copy that accepts only llvmpipe.
- `emulate_shuffles.py`, `controls.diff`: the emulated copies and the three
  controls, as differences from the control to `qmm_vec.comp`.
- `spirv_identity.py`: compiles every `qmm_vec.comp` target of two trees.
- `raw/`: logs.
