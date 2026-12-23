# R65 re-run: 13-inch (G13G, <m1-host>) elementwise chain audit at f77c0e71 — the updated chain table

Date: 2026-12-18. Host: <m1-host> (13-inch M1, G13G B1). Workload: Qwen3.8-2B-4bit
(`SiddhJagani/Qwen3.8-2B-mlx-4Bit`, snapshot `0867d98b`, hybrid qwen3_5:
24 layers = 18 linear-attention (GDN) + 6 full-attention, hd 256),
greedy decode, 32 tokens, `--raw-prompt`, MLX_DISABLE_COMPILE=1, HF cache
local. mlx-lm pinned at `94cdcae13` (same pin as the 2026-12-08 run) with the
HEAD serve-patch series applied via `scripts/apply-mlx-lm-patches.sh` into a
private venv — `venv-b63` and other shared census environments were not
mutated.

Same audit as `receipts/2026-12-08-wAY-g13g-chain-census-b918d04`, re-run at
head `f77c0e712` — 568 commits after the Dec-8 census head, including
changes under `overlay/mlx/backend/omarchy/` (`fused_chain.cpp`,
`primitives.cpp`, `compute.h`, shaders), which is why a fresh census was
required rather than carrying the Dec-8 table forward.

## Measured numbers (diagnostics wheel, GPU_PROFILE census)

| Wheel (stamped commit) | Dispatches/token | ms/token (median) |
|---|---|---|
| `+diag.bf2035e` (2026-12-01, w7W) | 155 | 25.81 |
| `+diag.b918d04` (2026-12-08, wAY) | 155 | 24.78 |
| `+diag.f77c0e7` (this run) | **155** | **25.58** |

Release wheel `0.32.4.dev202612181043+f77c0e71` on the same workload:
**19.69 ms/token = 50.8 tok/s** (2026-12-08 release: 19.49 ms = 51.3 tok/s).

`chain_census.py` chain result: **chains>=2: 0** — fourth consecutive head
with zero dependent elementwise runs under the strict definition.

## Per-token kernel census, decode median (token 16, 155 dispatches)

| Kernel | /tok | b918d04 /tok | what changed |
|---|---|---|---|
| QmmVecQ4ResNormVec4BF16R2S16W2Fast | 48 | 48 | unchanged |
| QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast | 24 | 24 | unchanged |
| QmmVecQ4SwigluBF16R2S8W2Fast | 24 | 24 | **variant bump** — was `QmmVecQ4SwigluBF16R1S8W2Fast` at b918d04 |
| GatedDeltaDecodeConvNormSplit4BF16Sg32Fast | 18 | 18 | unchanged |
| GatedDeltaNormApplyBF16Sg32 | 18 | 18 | unchanged |
| FastRopeNormAppleBF16 | 12 | 12 | unchanged |
| SdpaDecodeNativeOutgateBF16Hd256 | 6 | 6 | unchanged |
| tail: GatherDequantNorm + lm_head QMM + LogSumExp + BinarySimple + ArgReduce | 5 | 5 | unchanged |
| **Total** | **155** | **155** | same count; only the Swiglu subgroup variant moved R1S8 → R2S8 |

## Whole-run composition deltas vs b918d04 (prefill-side)

The decode median token is unchanged except the Swiglu variant. The
whole-run table (prefill + decode, 5,946 dispatch events) shows the
prefill path continued to fold:

| Kernel | b918d04 | f77c0e7 | note |
|---|---|---|---|
| ElementwiseLiteF32 | 72 | 0 | **gone** |
| FusedChainF32 | 0 | 36 | **new**: prefill elementwise runs now dispatch through the fused-chain path |
| FusedChainBF16 | 5 | 0 | gone |
| SwigluBF16 | 23 | 0 | gone — prefill SwiGLU folded |
| SiluBF16 | 18 | 0 | gone — folded with it |
| CopyGeneralU128 | 154 | 100 | fewer bulk copies in prefill |
| CastBF16F32 | 90 | 54 | fewer casts |
| BinaryVecBF16 | 30 | 99 | up — see note |
| UnaryVecBF16 | 30 | 76 | up — see note |

The UnaryVec/BinaryVec growth is in the prefill one-shots, not the decode
steady state — the decode median token carries zero eager elementwise
dispatches at both heads.

## Elementwise chain share — the row's question

| Cut | b918d04 | f77c0e7 |
|---|---|---|
| strict census class (Elementwise/Cast/Copy/Select/Compare/LogicalOr/Fill) | 0/155 = 0% | **0/155 = 0%** |
| broad chain-member class (eager norm + residual + gate + copy) | 0/155 = 0% | **0/155 = 0%** |
| dependent runs of >=2 elementwise dispatches | 0 | 0 |

The 60-74% chain-share premise the row names does not hold — and at this
head it still cannot: every decode dispatch is a fused or sampling-path
kernel; no elementwise-class dispatch appears in the median token at all.
568 commits after the last audit, the claim remains falsified.

## Provenance

- host `<m1-host>`: 13-inch M1 (device-tree `apple,j293`, SoC `apple,t8103`)
- model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381` (same snapshot as the Dec-1 and
  Dec-8 runs; HF cache local)
- wheels: `mlx_omarchy-0.32.4.dev202612181031+diag.f77c0e7` (GPU_PROFILE arm),
  `mlx_omarchy-0.32.4.dev202612181043+f77c0e71` (STEP_TIMELINE arm); both
  built on `<m1-host>` from the mlx-omarchy worktree @ `f77c0e712` via
  `scripts/build-wheel.sh` with `MLX_OMARCHY_WHOLE_BUNDLE_WHEEL` (bundle
  staged from the mlx_omarchy wheel — it is not in the `mlx` wheel);
  `scripts/mlx_provenance.py` under each arm's venv reports
  `verified: match` for both — output in `provenance-diag.json` and
  `provenance-rel.json`
- run: `scripts/profile_generate.py --model <2B snapshot> --prompt "Write a
  short story about a lighthouse keeper." --max-tokens 32 --temp 0 --seed 0
  --raw-prompt` with `MLX_OMARCHY_GPU_PROFILE` (diag) /
  `MLX_OMARCHY_STEP_TIMELINE` (release); analysis
  `chain_census.py --compute-h overlay/mlx/backend/omarchy/compute.h` at
  `f77c0e712`
- run isolation: single `/tmp/m1-gpu.lock` flock turn on an otherwise idle
  host; both arms inside one guard turn
- artifacts: `profile.jsonl` (6,072 lines, 5,946 dispatch events, 31 decode
  tokens), `steps-rel.ndjson`, `markers-diag.jsonl`, `markers-rel.jsonl`,
  `census.txt` (full census output including per-token dispatch sequences),
  `provenance-diag.json`, `provenance-rel.json`
