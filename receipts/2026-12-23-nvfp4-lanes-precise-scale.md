# nvfp4 lanes gather: `precise` output scale, so the composed and fused builds round alike

2026-12-23. The CI case `experts-conv-res-fold` failed once and passed on a
repeat of the same commit (run 51358888373, attempts 1 and 2). It compares the
composed expert gather, combine and conv-res with the fused kernel
`GatherQmmNvfp4L8S8R2ConvResEpiBF16`, bit for bit.

## Cause

The case drew its inputs without a seed, and MLX seeds from the clock, so every
run tested other numbers. For some inputs the two builds of
`gather_qmm_nvfp4_lanes.comp` rounded an expert row to different bf16 values on
lavapipe.

The rows are scaled by `gs / 2688.0`. Making that one value `precise` removes
the difference. Making the combine's running sum `precise` does not.

## Failing seeds on lavapipe

Mesa 25.2.8, 1024-bit vectors as in CI, arm64 host, one process per seed.

| Shader | Seeds | Failing |
|---|---|---:|
| before | 1 to 400 | 22 (5.5%) |
| before | 1001 to 3000 | 92 (4.6%) |
| combine sum `precise` | 1 to 400 | 22, the same seeds |
| scale `precise` (this change) | 1 to 400 | 0 |
| scale and its product `precise` | 1001 to 6000 | 0 |

The new test uses four of the failing seeds (4, 5, 34, 35). With the old shader
11554 of its 420992 comparisons fail, with the new one none.

The other parity cases of `omarchy_fused_chain_tests` (36 in all) ran 40 times
each with new random inputs and never failed.

## Apple GPUs

Compiled offline for the M1 (G13G) with mesa-1 `bd50f4012`, all four builds of
this file give the same machine code before and after the change. Output and
speed there stay as they are. Other Apple GPUs were not compiled, and nothing
was run on Apple hardware for this change.

## Replay

    export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
    export MLX_OMARCHY_ALLOW_NON_APPLE=1 LP_NATIVE_VECTOR_WIDTH=1024
    omarchy_fused_chain_tests "-tc=eager expert output GEMM folds the post-mlp combine conv-res split"
