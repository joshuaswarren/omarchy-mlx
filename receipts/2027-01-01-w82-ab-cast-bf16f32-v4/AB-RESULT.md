# A-b: CastBF16F32 vec4 twin (MLX_OMARCHY_CAST_V4) — 2027-01-01

Target: **CastBF16F32** — next-worst kernel in the w7W A-a census after
multi3M (done, flat-negative 0.9752x, kept env-gated). CastBF16F32: 1307
SPIR-V instrs, 99 gprs, 350,208 dispatch elements — hottest remaining
worst kernel (GatherDequantBF16 ranks higher on instrs at 2318 but is
~236x colder at 2,304 dispatches).

Rewrite: `overlay/mlx/backend/omarchy/shaders/cast_vec.comp` — vec4 /
4-elements-per-thread twin of `cast.comp` (same SSBO triple-alias, same
bf16→f32 bit-shift widening, element order preserved ⇒ 0-ULP
bit-identical). SPIR-V: 75 instrs per 4 elements vs 45 per 1 ⇒ ~2.4x
fewer per element. Env-gated `MLX_OMARCHY_CAST_V4=1`, never default-on;
enum `ComputeKernel::CastBF16F32V4`; dispatch swaps at 5 sites
(copy.cpp, fused_chain.cpp, primitives.cpp x3 incl. InklingMoeRouter).

Harness: w7W leg scorer (ctx=512, 128 greedy tokens, 5 rounds, median
tok/s + sha256-16 of ids; Qwen3.8-2B-mlx-4Bit @0867d98b), ABBAABBAAB
10 legs under /tmp/m2-gpu.lock on jwm2 (M2 Max, asahi vk ICD).

## Result

| arm | median decode tok/s | legs |
|---|---:|---|
| A (shipped scalar) | 102.4158 | 104.98, 102.42, 103.66, 97.30, 97.47 |
| B (MLX_OMARCHY_CAST_V4=1) | 103.9061 | 106.60, 106.33, 103.91, 100.15, 97.31 |

**speedup 1.0146x (+1.5%) — ids_identical: true** (sha256-16
`78bee077563e2985`, all 10 legs, 640 ids/leg).

Verdict: small positive, ~1.5% decode. Cast is bit-exact either way; the
vec4 twin is keepable env-gated for the probe stream. Branch:
`w82/ab-cast-vec4` head 7e20f78; wheel
`mlx_omarchy-0.34.0.dev202701011919+7e20f78-cp314-linux_aarch64.whl`.
