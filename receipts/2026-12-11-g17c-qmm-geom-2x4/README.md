# G17C decode QMM geometry: 2x4 default on Apple M5 Max

Date: 2026-12-11. Machine: M5 Max (G17C B1), Borealis Mesa driver, Omarchy Linux.
Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), 128 tokens per leg, `flock /tmp/m5-gpu.lock`.

## Question

G17C rode the 2x8w2 decode QMM geometry via `select_qmm_apple_2x8w2` as
the SUP-lever3 calibration hypothesis — the entry's own comment names it
a hypothesis pending a 2x8w2-vs-wide A/B that was never run on the part.
The QmmVecQ4 cluster is the second-largest decode consumer on G17C
(~2.7-2.9 ms/token, ~15% of decode busy). Which geometry wins?

## Change

`select_default_qmm_geometry_name` returns `"2x4"` on G17C and the part
leaves `select_qmm_apple_2x8w2`. Inside `qmm_geometry()`, the G17C 2x4
default keeps the `make_2x8w2()` fused SwiGLU/ResNorm/OutgateResNorm aux
kernels (`dedicated_swiglu`, `swiglu`, `resnorm`, `outgate_resnorm`
fields unchanged; `word_w2` cleared since the plain word kernel needs no
even-offset alignment) so fused-op sites that were not re-measured keep
the proven builds. The per-N R2S16 word carve-out (N=1024/6552,
`qmm_g17c_wide_word_n`) now also fires when the resolved word kernel is
the plain `QmmVecQ4WordSubgroupBF16`, preserving w80's measured R2S16
wins under the new default. `MLX_OMARCHY_QMM_GEOM` still overrides.

## Results

Wheel: `mlx_omarchy 0.32.4.dev202612110340+diag.411fdc3` (diagnostics
build; geometry is a process setting, so each arm is its own process on
the same wheel). `MLX_OMARCHY_GATHER_NVFP4_LANES=16` held set to match
the #2125 default direction.

Prompt: "What is the capital of France?" (22 prompt tokens), 128
greedy tokens.

| Geometry | decode tok/s | ids_sha256_16 |
|---|---|---|
| 2x8w2 (old default) | 86.11, 86.72, 86.45 | acd8e11094e21822 |
| 2x4 | 87.62, 87.68, 87.51 | acd8e11094e21822 |
| 1x8w2 | 86.39 | acd8e11094e21822 |
| 2x16 | 85.55 | acd8e11094e21822 |

Leg order: kernel sweep (2x8w2 -> 1x8w2 -> 2x4 -> 2x16) then the
confirming pairs (2x4 -> 2x8w2 -> 2x4 -> 2x8w2). Every 2x4 leg
(87.62 / 87.68 / 87.51) exceeds every 2x8w2 leg (86.11 / 86.72 / 86.45),
so the ranking does not depend on ordering or thermal drift.

Medians 87.62 vs 86.45 — **+1.4% on medians, +1.4% on means** (87.60 vs
86.43) — and every arm emitted the identical 128 token ids
(`ids_sha256_16=acd8e11094e21822`). All default-eligible geometries keep
the strided per-lane summation order, so outputs are bit-identical to
2x4 by construction; the ids contract confirms it end to end.

## Measured on Inkling-2-Mini-4bit only

The flip is justified by one model on one part. The fused-aux retention
bounds the blast radius for models that exercise the dedicated
SwiGLU/ResNorm/Outgate sites; the plain word/multi kernels changed are
exactly the decode GEMV traffic measured here. Other models on G17C
were not re-measured.

## Tests

`tests/test_qmm_geom_g17c.py` pins the contract: G17C absent from
`select_qmm_apple_2x8w2`, `select_default_qmm_geometry_name` returns
`"2x4"` for G17C before the 2x8w2 branch, the G17C geometry is built
from `make_2x8w2()` (aux kernels survive), and the R2S16 carve-out
condition covers the plain word kernel.

## Files

- `overlay/mlx/backend/omarchy/device_local_activations.h`: G17C removed
  from the Apple 2x8w2 list (SUP-lever3 comment rewritten), explicit
  G17C -> `"2x4"` in `select_default_qmm_geometry_name`.
- `overlay/mlx/backend/omarchy/primitives.cpp`: G17C 2x4 hybrid geometry
  (2x4 word/multi + 2x8w2 fused aux), R2S16 carve-out extended to the
  plain word kernel.
- `tests/test_qmm_geom_g17c.py`: the four source-grep pins.
- Harness: `~/scratch/w7x-abba/scripts/bench_decode.py` on the bench
  host (provenance-stamped, `--wheel` asserts the loaded libmlx.so hash
  against the claimed wheel).
