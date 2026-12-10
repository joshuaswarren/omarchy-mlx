# Greedy lm_head: mirror composed wr2s4/Fast picks (RADV GFX1201)

## Gap

`lm_head_gemv_pick` (the fused `GreedyQuantizedArgmax` / `QmmQ4Top1` head
GEMV pick, primitives.cpp) returned `geometry.word` untouched, while the
composed `QuantizedMatmul` head runs the wr2s4 upgrade ladder
(`qmm_word_r2s4_default` → `R2S4W2`/`R2S4W2Fast`/`R2S4W2FastB1`) and the
`R2S8W2 → R2S8W2Fast` fast-tile upgrade (`qmm_fast_only_default_part`).
The fused head's own contract says it dispatches "the same vec kernel the
composed QuantizedMatmul picks" — untrue on every part listed by either
predicate (G13C/G13G/G14C/G16G/G16S/G17C/G18G/RADV GFX1201).

On RADV GFX1201 the N=151936 head ran plain `QmmVecQ4WordSubgroupBF16R2S8W2`
at 9496 workgroups; composed would pick `R2S4W2`. The sg32-pinned midsb/
R2S32 lm_head builds stay unreachable on wave64 (both admission clauses
require `hardware_capabilities().subgroup_size == 32`).

## Change

`lm_head_gemv_pick` applies the composed ladder after the geometry pick,
before the midsb/R2S32 overrides: `MLX_OMARCHY_WORD_R2S4` /
`MLX_OMARCHY_G14C_FAST_ONLY` / `MLX_OMARCHY_WORD_B1` /
`MLX_OMARCHY_QMM_FAST_ONLY` env overrides preserved, same semantics.

## Measurement — RX 9070 (RADV GFX1201), Qwen3-4B-4bit, ctx512, greedy

Head kernel (lm_head GEMV inside GreedyQuantizedArgmax), per-call:

| arm | kernel | med_us |
|---|---|---|
| pre-patch | R2S8W2 (9496 wg) | 599.4 |
| post-patch default | R2S4W2 (18992 wg) | 602.4 |
| `G14C_FAST_ONLY=1` | R2S4W2FastB1 | 591.0 |
| `WORD_R2S4=0` | R2S8W2Fast | 592.8 |

toksha identical across all arms (`5d89f056865052bc` @48 tok) — every
variant in the ladder is the 0-ULP same-FMA-order build.

Head is DRAM-bound (~325 GB/s effective on the 4-bit weight stream), so
the picks are within ~1.5% of each other on this part. The change ships
the documented parity: the fused head now takes the measured composed
pick rather than the always-plain build; on g14c_fast_only parts it gains
the FastB1 build the composed head already prefers.

## Provenance

`scripts/mlx_provenance.py` on the bench venv after installing the
w9d-followup build (clean `prepare-mlx.sh` tree, shared build):

    "verified": "match", lib built from this branch's primitives.cpp on
    base fba8d5cd6, mx_version 0.32.4, version_match true

Profile: `MLX_OMARCHY_GPU_PROFILE` NDJSON per dispatch; kernel table via
`prof_top.py`. Bench: `g13c-bench.py --model mlx-community/Qwen3-4B-4bit
--tokens 48 --prompt-tokens 512`.
