# M2D-1 FastRmsNormAppleBF16: packed uvec4/word IO, tail-barrier elision, 128-lane screen

Date: 2026-11-28. Part: Apple M2 Max (G14C B1), Honeykrisp Mesa
26.2.2-arch1.1, kernel 7.3.0-2-20261110.1-lab-ARCH, lab host `<m2-max>`.
Branch `w7Z/m2d1-rmsnorm-vecio`, head `e4af5d7` over `0042c7c`.
Row M2D-1: vectorize `FastRmsNormAppleBF16` IO on D={2048,2560,4096},
drop the trailing `barrier()` when `output_size == 1`, screen a
128-thread workgroup.

## Code changes

`shaders/fast_norm_apple.comp`: workgroup size parametrized
(`-DNORM_WG=`, 256 default / 128 variant). Each thread's contiguous
chunk reads as one `uvec4` per 8 elements when the row offsets are
8-element aligned and `n_reads % 8 == 0`, else as `uint` pairs when the
offsets are even, else the original `uint16` element loads
(`params.flags` bit 0 forces the element path; set from
`MLX_OMARCHY_NORM_VECIO=0`). All three fill `reg_x` in element order so
the reduction is bit-identical. The weight row reads through the same
three modes independently. Output stores pack to `uvec4`/`uint` under
the same alignment rules. The row-loop tail `barrier()` is skipped when
the workgroup has no next row (`output_size <= gl_NumWorkGroups.x`).
`compute.h`: `FastRmsNormAppleBF16WG128` enum appended before `Count`.
`CMakeLists.txt`: `fast_rms_norm_apple_bf16_wg128` variant.
`primitives.cpp`: `MLX_OMARCHY_NORM_WG128` selects the 128-lane build
(opt-in screen, default off). Both files compile under `glslc` and
`glslangValidator --target-env=vulkan1.3` at both NORM_WG values.

## Test gate

`tests/omarchy/omarchy_fast_ops_tests` at `e4af5d7` on the G14C under
gpu-turn, norm filter (`*rms_norm*,*norm apple*,*packed*`): 9/9 cases,
443,090 assertions, 0 failures. New cases: packed-vs-element IO
bit-exact across D {2048,2560,4096} x row-offset {0,1,2,4,8}, and
WG128 vs host math (reduction order differs, tolerance-checked).

## Wheels

A `+0042c7c` (baseline parent), B `+e4af5d7` (head). Both venvs
`mlx_provenance.py` verified `match`; `libmlx.so` sha256 prefixes
A `ef3d928a`, B `4083c8e6`. `import mlx` + `mlx_lm` load in both arms.

## Op-level chain bench

`mx.fast.rms_norm`, bf16, rows=1, 64 chained calls per rep, median of
48 reps. us/call. Run-to-run drift on this host measured +-38% at
D=4096 across arm batches, so arm-batch medians are indicative only:

| D | A (base) | B (packed) | B VECIO=0 | B WG128 |
|---|---|---|---|---|
| 2048 | 19.39 | 25.81 | 25.30 | 41.09 |
| 2560 | 22.85 | 21.45 | 16.82 | 29.30 |
| 4096 | 25.61 | 33.78 | 21.28 | 57.16 |

WG128 is uniformly ~1.5-2x slower (same three barriers, half the
lanes, double the per-lane reads) and stays opt-in off.

## Whole-model decode ABBA (4-bit weights, greedy, 64 tokens, 5 pairs)

Arm A vs B, production defaults (identical greedy token-id sha on
every leg):

| sweep | A tok/s | B tok/s | gain | pair wins | ids |
|---|---|---|---|---|---|
| 4B ctx512 | 85.68 | 85.76 | +0.10% | 4/5 | equal |
| 4B ctx2048 | 72.38 | 72.35 | -0.04% | 3/5 | equal |
| 2B ctx512 | 147.21 | 147.56 | +0.24% | 4/5 | equal |
| 2B ctx2048 | 145.58 | 145.13 | -0.31% | 1/5 | equal |

Attribution: same venv B, default (packed) vs `MLX_OMARCHY_NORM_VECIO=0`
(element IO), 2B ctx512, 5 pairs: element 147.49 vs packed 147.32
(+0.11% element, 5/5 wins) -- packed IO is not a decode win, but not a
measurable regression either.

## Verdict

Packed IO plus the tail-barrier elision is neutral on whole-model
decode (-0.31%..+0.24%, 12/20 pair wins for B) and keeps greedy output
bit-identical on every leg; ship as IO hygiene. WG128 stays
default-off behind `MLX_OMARCHY_NORM_WG128` (clearly slower op-level).
`MLX_OMARCHY_NORM_VECIO=0` remains as a fallback escape hatch.
