# G17C decode QMM geometry: pure 2x4 default on Apple M5 Max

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
(~2.7-2.9 ms/token, ~15% of decode busy). Which bundle wins?

## Change

`select_default_qmm_geometry_name` returns `"2x4"` on G17C and the part
leaves `select_qmm_apple_2x8w2`. G17C takes the exact same `QmmGeometry`
`MLX_OMARCHY_QMM_GEOM=2x4` selects — plain `QmmVecQ4WordSubgroupBF16` /
`QmmVecQ4MultiSubgroupBF16`, no fused aux kernels, and the R2S16 per-N
carve-out (`qmm_g17c_wide_word_n`, which fires only on the R2S8W2 word
kernel) does not apply. `MLX_OMARCHY_QMM_GEOM` still overrides
everything.

A hybrid variant — 2x4 word/multi over `make_2x8w2()`'s fused aux
kernels plus the R2S16 carve-out — was built and rejected on
measurement: it lost to both the pure bundle and current main (below),
because the carve-out's R2S16 picks were tuned against 2x8w2 and regress
under the 2x4 base.

## Results

### Leg set 1 — geometry sweep on the diag wheel

Wheel: `mlx_omarchy 0.32.4.dev202612110340+diag.411fdc3` (geometry is a
process setting; each arm is its own process).
`MLX_OMARCHY_GATHER_NVFP4_LANES=16` held set to match the #2125 default
direction. Prompt: "What is the capital of France?", 128 greedy tokens.

| Geometry | decode tok/s | ids_sha256_16 |
|---|---|---|
| 2x8w2 (old default) | 86.11, 86.72, 86.45 | acd8e11094e21822 |
| 2x4 | 87.62, 87.68, 87.51 | acd8e11094e21822 |
| 1x8w2 | 86.39 | acd8e11094e21822 |
| 2x16 | 85.55 | acd8e11094e21822 |

Leg order: kernel sweep (2x8w2 -> 1x8w2 -> 2x4 -> 2x16) then confirming
pairs (2x4 -> 2x8w2 -> 2x4 -> 2x8w2). Every 2x4 leg exceeds every 2x8w2
leg — **medians 87.62 vs 86.45 (+1.4%), means 87.60 vs 86.43 (+1.4%)**,
bit-exact ids.

### Leg set 2 — branch wheel vs origin/main wheel, env unset

Two wheels built on the bench host:
`mlx_omarchy 0.32.4.dev202612110437+ddefede8d` (branch, default resolves
to the hybrid bundle at this head) and
`mlx_omarchy 0.32.4.dev202612110441+23845680c` (origin/main incl.
#2125). Same prompt and procedure; no geometry env on the *unset* legs.

| Arm | decode tok/s | ids_sha256_16 |
|---|---|---|
| main env-unset (2x8w2 + R2S16 carve-out) | 85.26, 85.19 | acd8e11094e21822 |
| branch env-unset (hybrid 2x4 + aux + carve-out) | 84.64, 85.49 | acd8e11094e21822 |
| branch `MLX_OMARCHY_QMM_GEOM=2x4` (pure bundle) | 86.46, 86.40 | acd8e11094e21822 |

Means: pure 2x4 **86.43** vs main **85.23** (**+1.4%**) vs hybrid
**85.07**. The pure bundle is strictly fastest, so the PR ships the
exact bundle the env arm measured — no hybrid, no carve-out under the
new default. Every leg emitted the identical 128 token ids
(`ids_sha256_16=acd8e11094e21822`).

## Measured on Inkling-2-Mini-4bit only

The flip is justified by one model on one part. Other models on G17C
were not re-measured; the pure bundle drops the dedicated
SwiGLU/ResNorm/OutgateResNorm aux builds at fused-op sites on this part.

## Tests

`tests/test_qmm_geom_g17c.py` pins the contract: G17C absent from
`select_qmm_apple_2x8w2`, `select_default_qmm_geometry_name` returns
`"2x4"` for G17C before the 2x8w2 branch, the default branch of
`qmm_geometry()` carries no G17C special-case, and the R2S16 carve-out
does not cover the plain word kernel.
`overlay/tests/omarchy/test_vram_activations.cpp` expects `"2x4"` for
the Apple G17C GeomCase row.

Built and run on the bench host: `omarchy_vram_activations_tests` all
assertions passed at head `bf3c6134b` (pure-2x4 head, carve-out
deleted); `omarchy_runtime_tests` 88/88 cases, 53004 assertions, SUCCESS
at `ddefede8d` (the geometry-selection code path is unchanged between
the two heads).

## Files

- `overlay/mlx/backend/omarchy/device_local_activations.h`: G17C removed
  from the Apple 2x8w2 list (SUP-lever3 comment rewritten), explicit
  G17C -> `"2x4"` in `select_default_qmm_geometry_name`.
- `overlay/tests/omarchy/test_vram_activations.cpp`: G17C GeomCase
  expectation `"2x4"`.
- `tests/test_qmm_geom_g17c.py`: the four source-grep pins.
- Harness: `~/scratch/w7x-abba/scripts/bench_decode.py` on the bench
  host (provenance-stamped, `--wheel` asserts the loaded libmlx.so hash
  against the claimed wheel).
