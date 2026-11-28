# G14C split-K SDPA: p1v_bk64 occupancy shrink, p2 store vectorization, p1kv/merge screens

Date: 2026-11-28. Part: Apple M2 Max (G14C B1), Honeykrisp Mesa
26.2.2-arch1.1, kernel 7.3.0-2-20261110.1-lab-ARCH, lab host `<m2-max>`.
Branch `w7Z/m2d5-sdpa-occupancy`, head `7a4c9363d` over `d079d54`.
Row M2D-5: shrink `p1v_bk64` shared memory, vectorize `p2`, screen `BK=32`,
`P1KV` block sizes and the single-dispatch `p1m` merge prototype.

## Code changes

`shaders/sdpa_decode_split_p1v_bk64.comp`: `s_part` aliased into `s_o` and
`s_p` into `s_q` behind the existing barrier ordering (13.4 KB to ~10.1 KB
shared per workgroup), `s_max`/`s_sum` shrunk to `SPLIT_R*2`, the Q load
vectorized to one `uvec4` per 8 dims (guarded by a new `bk64_q_aligned`
check in `primitives.cpp` so the route falls back when the query element
offset or head stride is not a multiple of 8).
`shaders/sdpa_decode_split_p2.comp`: output store vectorized to one 8-byte
`uvec2` store per 4 bf16 lanes. Both files compile under `glslc` for all six
variants (`-DHD=128/256`, `-DBK_KEYS=32/64`, `-DSDPA_OUTGATE=1`).

## Float64 parity gate

`tests/omarchy/omarchy_sdpa_split_tests` on the G14C under gpu-turn, three
heads (`c63f246`, `99d11dc`, `7a4c936`): 18/18 cases, 240,067 assertions,
0 failures each. The test forces `SPLIT_BK64=1`, `SPLIT_MERGE=1` and the
`P1KV` block sizes and bounds the error against a float64 reference.

## Wheels

A `+d079d54` (baseline parent), B `+c63f246` (shaders), C `+99d11dc`
(p1kv64 default window on), D `+7a4c936` (final head, default off). All
four venvs `mlx_provenance.py` verified `match`, `libmlx.so` sha256
prefixes differ per arm (A `f0614da8`, B `26c5fa91`, C `abf66eff`,
D `7affc89e`). `import mlx` + `mlx_lm` load in every arm.

## Op-level chain bench

`mx.fast.scaled_dot_product_attention`, random bf16, one decode query,
36 back-to-back calls per rep, median of 24 reps, `ONLINE=0` to hold the
split-K route. us/call; A and B medians of two runs.

HD=128, 32 query / 8 KV heads (Qwen3-4B shape):

| keys | A (base) | B (shaders) | p1kv32 | p1kv64 | merge |
|---|---|---|---|---|---|
| 512 | 43.6 | 44.4 | 38.58 | 42.36 | 70.78 |
| 768 | 58.2 | 52.2 | 59.18 | 45.17 | - |
| 1024 | 47.6 | 49.3 | 61.13 | 49.26 | - |
| 1536 | 65.4 | 64.9 | 99.37 | 76.41 | - |
| 2048 | 69.4 | 71.1 | 118.3 | 81.47 | 109.37 |

HD=256, 8 query / 2 KV heads (Qwen3.5/3.8 shape):

| keys | A (base) | B (shaders) | p1kv64 | p1kv128 | p1kv32 |
|---|---|---|---|---|---|
| 512 | 130.1 | 128.5 | 129.2 | - | 129.8 |
| 1024 | 90.2 | 90.1 | 57.87 | 63.68 | - |
| 1536 | 91.0 | 91.1 | 52.71 | 63.59 | - |
| 2048 | 91.8 | 91.9 | 55.22 | - | 75.14 |
| 3072 | 97.6 | 97.7 | 63.43 | 69.02 | - |
| 4096 | 100.3 | 101.6 | 75.47 | 71.53 | - |

The merge screen at HD=256 ctx 512 reads 129.7 because the prototype gate
is HD=128-only, so the flag was a no-op there.

## Whole-model decode ABBA (4-bit weights, greedy, 64 tokens, 5 pairs)

Arm A vs B, `ONLINE=0` on both (isolates the shader delta; identical
greedy token-id sha on every leg):

| sweep | A tok/s | B tok/s | gain | pair wins | ids |
|---|---|---|---|---|---|
| 4B ctx512 | 78.59 | 78.35 | -0.30% | 1/5 | equal |
| 4B ctx2048 | 74.25 | 74.36 | +0.14% | 3/5 | equal |
| 2B ctx512 | 176.12 | 176.15 | +0.02% | 2/5 | equal |
| 2B ctx2048 | 190.94 | 190.55 | -0.21% | 0/5 | equal |

Arm A vs C, production defaults (`MLX_OMARCHY_SDPA_ONLINE` unset), the
p1kv64 default window engaged on C:

| sweep | A tok/s | C tok/s | gain | pair wins | ids |
|---|---|---|---|---|---|
| 2B ctx2048 | 205.70 | 204.32 | -0.68% | 1/5 | equal |
| 2B ctx512 | 208.54 | 208.69 | +0.07% | 2/5 | equal |
| 4B ctx512 | 88.04 | 88.05 | +0.01% | 2/5 | equal |
| 4B ctx2048 | 74.22 | 73.91 | -0.43% | 2/5 | equal |

Attribution at 2B ctx2048 (smaller pair counts, same harness): C default
vs C with `P1KV=0` reads 204.08 vs 203.60; A vs C with `P1KV=0` reads
203.89 vs 204.04 (+0.07%). The p2 change does not regress HD=256; the
-0.68% is the p1kv64 engagement cost, inside a ~1 tok/s drift band but
with no upside anywhere.

## Verdict

The shared-memory shrink and the vectorized stores are neutral on decode
(-0.30%..+0.14%) and keep f64 parity, so they ship as occupancy headroom.
The p1kv chain-bench win does not survive real decode: the chain reuses
the same hot KV 36 times and flatters the coalesced K+V read, while model
decode reads each layer's cache cold. `sdpa_split_p1kv_default` returns 0
(every part, every head width); the route stays opt-in behind
`MLX_OMARCHY_SDPA_SPLIT_P1KV`. The merge prototype is slower op-level
(+56%..+61%) and was not taken to decode; `sdpa_split_merge_max_keys`
stays 0. Wheel D at the final head re-verified the route is off
(94.46 us/call at HD=256 keys 2048, equal to the A baseline).
