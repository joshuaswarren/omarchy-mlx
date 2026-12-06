# Eager Sigmoid→Multiply fold — G13C (jw16) receipt

Measured binary: `libmlx.so` sha256 `59d5286e5093c513…` (worktree `w99-sigmul`,
branch `w99/eager-sigmul`, base `d8b02cf84`). Device: Apple M1 Max (G13C),
asahi ICD. Model: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`.

## What ships

New scan in `EagerFusionScope` (`fused_chain.cpp`): a tape `Multiply` whose one
operand is a single-use `Sigmoid` (and has no outside refs) registers
`{sigmoid → tail, tail → output_mul}` so the pair dispatches as one
`FusedChainBF16`. Covers silu `x*σ(x)` and gate `a*σ(b)`. Runs last among the
planning passes so swiglu/out-gate/GDN/grouped-norm scans claim their members
first. Gate: `MLX_OMARCHY_EAGER_SIGMUL=0` disables (default ON); the flag is
mixed into the fold-plan cache key.

## Dispatch census (8 generated tokens, same prompt)

| arm | total `d` records | Sigmoid | Multiply | FusedChainBF16 |
|-----|------------------:|--------:|---------:|---------------:|
| off | 27,514 | 3,265 | 5,540 | 0 |
| on  | 24,764 |   535 | 2,808 | 2,726 |

−2,750 dispatches/run ≈ −344/token. Remaining ~535 Sigmoids are tape
outputs / multi-use / prefill-phase (outside the fold's guards).

## Correctness

- Greedy decode output byte-identical off vs on.
- Synthetic silu + gate pairs bit-exact off vs on (bf16 memcmp).
- Sigmoid that is also an eval output materializes correctly (bit-exact).
- Fold-plan cache: env=0 then env=1 on identical tape folds correctly
  (regression found during verification; fixed by mixing the env flag into
  `hash_fold_config`).

## Matched ABBA timing (48 tokens, in-process env toggle, order 0-1-1-0)

| run | env | wall | tok/s |
|-----|-----|------|-------|
| 0 | 0 | 2.695 s | 17.81 |
| 1 | 1 | 2.302 s | 20.85 |
| 2 | 1 | 2.216 s | 21.66 |
| 3 | 0 | 2.224 s | 21.58 |

off mean 2.460 s, on mean 2.259 s (~8% faster; noisy box — w8Z llama-server
resident). Outputs identical across all four arms.

## Doctests

Static test build (mirrors CI config, `MLX_BUILD_TESTS=ON`, bindings off):
3 new cases pass — `sigmoid-mul pair folds to one dispatch (gate, bit-exact)`,
`(silu, bit-exact)`, `keeps a retained sigmoid materialized`.
Full `omarchy_fused_chain_tests`: 88/96 pass; the 8 failures are identical
with `MLX_OMARCHY_EAGER_SIGMUL=0` — pre-existing/environmental on G13C
(device-gated defaults e.g. `sdpa online rope default: G13G is off`,
rope-epi vd>128, broadcast-identity count pins), disjoint from this diff.
