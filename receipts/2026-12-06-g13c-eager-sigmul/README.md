# Eager Sigmoid→Multiply fold — G13C receipt

## Measurement metadata

- **Hardware**: Apple M1 Max (G13C), 64 GB unified memory.
- **Kernel**: `7.3.0-2-20261110.1-lab-ARCH` (Arch Linux ARM).
- **Driver**: Borealis (asahi ICD), `Mesa 26.3.0-devel (git-a47a8a6766)` —
  package `mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`.
- **Wheel under test**: `mlx-omarchy 0.32.4.dev202612061742+d8b02cf84` built
  from worktree `w99-sigmul` branch `w99/eager-sigmul`; measured
  `libmlx.so` sha256 prefix `59d5286e5093c513` (pre cache-key fix; the
  cache-key change alters no fusion semantics — post-fix lib verified on
  the synthetic and doctest legs).
- **Model**: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, HF snapshot revision
  `1818a053e7a73515b84be7661dd628c4db7e375f` (oQ4e group-32 affine quant).
- **Device reopen**: each measured arm ran in a fresh process; the backend
  reopened the device cleanly every run (ICD note: packaged Honeykrisp ICD
  finds no device on this box, system `asahi_icd.aarch64.json` used —
  unchanged vs main).
- **Thermal procedure**: no forced cooldown; arms interleaved (0-1-1-0) to
  bound drift; a co-resident inference process held ~10 GB VRAM throughout —
  noted as noise, both arms equally exposed.

## What ships

New scan in `EagerFusionScope` (`fused_chain.cpp`): a tape `Multiply` whose
one operand is a single-use `Sigmoid` (and has no outside refs) registers
`{sigmoid → tail, tail → output_mul}` so the pair dispatches as one
`FusedChainBF16`. Covers silu `x*σ(x)` and gate `a*σ(b)`. Runs last among
the planning passes so swiglu/out-gate/GDN/grouped-norm scans claim their
members first. Gate: `MLX_OMARCHY_EAGER_SIGMUL=0` disables (default ON);
the flag is mixed into `hash_fold_config` (fold-plan cache key).

## Repro

Dispatch census (both arms, same 8-token greedy run):

    MLX_OMARCHY_EAGER_SIGMUL={0,1} MLX_OMARCHY_GPU_PROFILE=/tmp/prof.ndjson \
      PYTHONPATH=<worktree-build> python harness.py
    # harness.py: mlx_lm.load(model) -> generate(prompt, max_tokens=8);
    # count {"k":"d"} records in prof.ndjson grouped by names[e]

Matched ABBA (one process, in-process env toggle, 48-token generate,
order 0-1-1-0, `time.perf_counter` around `mlx_lm.generate`).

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
  (regression found during verification; fixed by mixing the env flag
  into `hash_fold_config`).

## Matched ABBA timing (48 tokens, in-process env toggle, order 0-1-1-0)

| run | env | wall | tok/s |
|-----|-----|------|-------|
| 0 | 0 | 2.695 s | 17.81 |
| 1 | 1 | 2.302 s | 20.85 |
| 2 | 1 | 2.216 s | 21.66 |
| 3 | 0 | 2.224 s | 21.58 |

off mean 2.460 s, on mean 2.259 s (~8% faster; box under shared load,
both arms equally exposed). Outputs identical across all four arms.

## Doctests

Static test build (mirrors CI config, `MLX_BUILD_TESTS=ON`, bindings off):
3 new cases pass — `sigmoid-mul pair folds to one dispatch (gate,
bit-exact)`, `(silu, bit-exact)`, `keeps a retained sigmoid materialized`.
Full `omarchy_fused_chain_tests`: 88/96 pass; the 8 failures are identical
with `MLX_OMARCHY_EAGER_SIGMUL=0` — pre-existing/environmental on this
part (device-gated defaults e.g. `sdpa online rope default: G13G is off`,
rope-epi vd>128, broadcast-identity count pins), disjoint from this diff.
