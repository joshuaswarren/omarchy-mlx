# BMG (Arc Pro B60, ANV/xe): apple row-reduction norms default off

Date: 2026-12-13. Machine: Intel Arc Pro B60 Graphics (BMG G21) eGPU on an
aarch64 lab host (placeholder `lab-b60`). Vulkan driver: ANV (xe),
`intel_icd.json`, Mesa 26.3.1. Wheel
`mlx_omarchy-0.32.4.dev202612130233+afd660bbab` (source commit afd660bba
plus this overlay change). mlx-lm with omarchy serve patches
(PYTHONPATH tree). Models: `Qwen3.5-2B-MLX-4bit` (GDN hybrid),
`Qwen3-4B-4bit` (local snapshots).

## Question

Do the deployed norm kernels beat the *NormApple* subgroup-row reduction
on ANV? Earlier per-dispatch GPU profiling (diag wheel, 2026-12-07 wheel
line) put standalone `FastRmsNormAppleBF16` at ~110-180us/dispatch
(gx=8, n=2048) vs ~21-22us for the composed fallback at the same shape;
the fallback is constructed bit-identical.

## Result

+7.5-8% decode on the current unfused-BMG route (Qwen3.5-2B), and the
gate keeps the one apple build that IS faster on ANV on
(FastRopeNormAppleBF16W128): the part rule covers `apple_norm_enabled`
sites only; `apple_norm_128_allowed` keeps its own admission.

## Method and numbers

`mlx_lm.generate`, 20-token prompt, 128 generated, greedy, interleaved
pairs on the provenance wheel; arms are env-only.

| arm | runs (tok/s) |
|---|---|
| default (part rule: apple norms off) | 76.8, 78.3, 77.5 |
| MLX_OMARCHY_NORM_APPLE=1 (all apple on) | 72.2, 71.4 |

(Earlier interleaved pairs in the same session read 8-52 tok/s under a
co-tenant CUDA job; discarded. A separate 4-pair ABBA on the same build
before wheel packaging read 77.0-78.6 vs 72.0-72.9 — same +7.5-8%
direction.)

Dispatch evidence (TRACE_DISPATCH histograms, real B60): NORM_APPLE=1
lights `FastRmsNormAppleBF16` (~8/token), `FastAddRmsNormAppleBF16`
(~54/token) and non-128 `FastRopeNormAppleBF16` (~7/token) on
Qwen3.5-2B; under the rule those sites take `FastAddRmsNormBF16Sg`/
composed kernels instead.

Qwen3-4B check: `FastRopeNormAppleBF16W128` fires ~80/token by default —
kept on by design. Forcing it off (`NORM_APPLE_128=0`, composed
`FastRopeNormBF16W128`) measured ~10-20% slower (51-64 vs 57-66 tok/s,
2/2 pairs), so the 128 rope+norm site is deliberately outside the part
rule.

Env contract verified on the B60: unset = rule; `NORM_APPLE=0` =
composed; `NORM_APPLE=1` = apple route restored; the per-width force
flags (`NORM_APPLE_2560/4096/128`) keep their documented meaning on the
off-default part.

Earlier evidence on the 2026-12-07 wheel line (unfused path, standalone
apple norms at ~6+/token): +13.5-14.4% (66.2-66.6 -> 75.1-76.5, 3/3
clean pairs, bit-identical tokens). Superseded by the current-main
numbers above, same direction.

## Tests

- `omarchy_fused_chain_tests` case "norm apple default: the part rule"
  (4/4) plus the pre-existing "rope norm pair D=128 picks the Apple
  build on admitted parts" — 2/2 on the B60.
- `omarchy_capability_sim_tests` apple-norm cases green across
  m1-honeykrisp-fork, subgroup-size-64, radv-rdna-subgroup64-pin32,
  nvidia-c16-coopmat, m6-g18g on B60 hardware. The forced width-env
  expectations hold because an explicit env setting skips the part rule.
- The 18 other fused_chain failures on this host are pre-existing
  fold-count/part-drift on ANV (greedy_word, sdpa, sigmoid-mul folds);
  none touch the norm path.

## Raw receipts (host paths)

- ABBA run logs: `lab-b60:/tmp/w93-*.log` (generate stdout greps above).
- Dispatch histograms: TRACE_DISPATCH captures from the same session.
- Earlier-wheel profile NDJSON: `lab-b60:/tmp/w93-cbfprof.ndjson`.
