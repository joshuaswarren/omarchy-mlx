# R65 re-run: 13-inch (G13G, <m1-host>) elementwise chain audit at b918d04 — the updated chain table

Date: 2026-12-08. Host: <m1-host> (13-inch M1, G13G B1). Workload: Qwen3.8-2B-4bit
(`SiddhJagani/Qwen3.8-2B-mlx-4Bit`, snapshot `0867d98b`, hybrid qwen3_5:
24 layers = 18 linear-attention (GDN) + 6 full-attention, hd 256),
greedy decode, 32 tokens, `--raw-prompt`, MLX_DISABLE_COMPILE=1, HF cache
local. mlx-lm pinned at `94cdcae13` (same as the 2026-12-01 run) with the
HEAD serve-patch series applied via `scripts/apply-mlx-lm-patches.sh` —
the profiler refuses an unpatched mlx_lm (SC-11/SC-12 counts would be wrong).

Same audit as `receipts/2026-12-01-w7W-g13g-chain-census`, re-run at head
`b918d0459` — the folds that receipt named as the next candidates have
landed (out-gate fold of the attention gate pair, KV write into the
value producer).

## Measured numbers (diagnostics wheel, GPU_PROFILE census)

| Wheel (stamped commit) | Dispatches/token | ms/token (median) |
|---|---|---|
| `+diag.bf2035e` (2026-12-01, w7W) | 155 | 25.81 |
| `+diag.b918d04` (this run) | **155** | **24.78** |

Release wheel `0.32.4.dev202612090033+b918d04` on the same workload:
**19.49 ms/token = 51.3 tok/s** (2026-12-01 release: 19.84 ms = 50.4 tok/s).

`chain_census.py` chain result: **chains>=2: 0** — third consecutive head
with zero dependent elementwise runs under the strict definition.

## Per-token kernel census, decode median (token 16, 155 dispatches)

| Kernel | /tok | bf2035e /tok | what changed |
|---|---|---|---|
| QmmVecQ4ResNormVec4BF16R2S16W2Fast | 48 | 48 | unchanged |
| QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast | 24 | 24 | unchanged |
| QmmVecQ4SwigluBF16R1S8W2Fast | 24 | 24 | unchanged |
| GatedDeltaDecodeConvNormBF16Sg32Fast | 0 | 18 | split into the two dispatches below |
| GatedDeltaDecodeConvNormSplit4BF16Sg32Fast | 18 | 0 | **new**: conv+norm half of the bf2035e combined GDN kernel |
| GatedDeltaNormApplyBF16Sg32 | 18 | 0 | **new**: apply half of the same split (+18 dispatches, offset by the out-gate/KV-copy folds) |
| FastRopeNormAppleBF16 | 12 | 12 | unchanged |
| SdpaDecodeNativeOutgateBF16Hd256 | 6 | 0 | **new**: out-gate kernel folds the sigmoid+mul gate pair into the SDPA dispatch (1/full-attn layer) |
| SdpaDecodeNativeBF16Hd256 | 0 | 6 | replaced by the Outgate variant |
| CopyGeneralBF16 | 0 | 6 | **gone**: KV write now lands in the value producer (no decode-time copy) |
| UnaryVecBF16 + BinaryVecBF16 | 0 | 6+6 | **gone**: folded into the out-gate kernel |
| tail: GatherDequantNorm + lm_head QMM + LogSumExp + BinarySimple + ArgReduce | 5 | ~5 | unchanged |
| **Total** | **155** | **155** | same count, different mix: the last eager elementwise members folded |

## Elementwise chain share — the row's question

| Cut | bf2035e | b918d04 |
|---|---|---|
| strict census class (Elementwise/Cast/Copy/Select/Compare/LogicalOr/Fill) | 6/155 = 3.9% | **0/155 = 0%** |
| broad chain-member class (norm + residual + gate + copy) | 18/155 = 11.6% | **0/155 = 0%** |
| dependent runs of >=2 elementwise dispatches | 0 | 0 |

The 60-74% chain-share premise the row names does not hold — and at this
head it cannot: the last broad-class members the Dec-1 receipt flagged as
fold candidates (the 6-token gate sigmoid+mul pair, the 6-token KV copy)
are now inside fused kernels. Every decode dispatch is a fused or
sampling-path kernel; no elementwise-class dispatch appears in the median
token at all.

## Provenance

- host `<m1-host>`: 13-inch M1 (device-tree `apple,j293`, SoC `apple,t8103`),
  kernel `7.3.0-6-1-ARCH`, mesa `mesa-aurora
  1:26.3.0_devel.20261201.234660.a47a8a6766b-1`
- Vulkan device reopen: the packaged Honeykrisp ICD
  (`/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`) found no
  supported device; the system ICD
  (`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`) reopened
  `Apple M1 (G13G B1)` — the profile meta line records that device
- model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`; `model.safetensors` sha256
  `b0d5de688567bf4acd5e421027acd410dabcdc255a5bd46fdbf06c75dc2e6863`,
  `config.json` sha256
  `6834d47a6e13a1ac135f27be825abfa0fa54b9e33980599a5575e2f298503a34`;
  quantization `{"group_size": 64, "bits": 4, "mode": "affine"}`
- wheels: `mlx_omarchy-0.32.4.dev202612090018+diag.b918d04` (GPU_PROFILE arm,
  PYTHONPATH install `<diagnostics wheel dir>`),
  `mlx_omarchy-0.32.4.dev202612090033+b918d04` (STEP_TIMELINE arm);
  `scripts/mlx_provenance.py` under each arm's own PYTHONPATH reports
  `verified: match` for both — full output in `provenance-diag.json` and
  `provenance-rel.json`
- both wheels built on `<m1-host>` from the mlx-omarchy checkout @ `b918d0459` via
  `scripts/build-wheel.sh` with `MLX_OMARCHY_WHOLE_BUNDLE_DIR` (the runtime
  pin at this head refuses a wheel without the parakeet-encoder-whole bundle)
- thermal procedure: one idle-guard `<m1-host>` GPU ticket (`05d88e3c1024`),
  both arms back-to-back in a single guard turn on an otherwise idle host;
  no thermal data is sampled — the two arms compare only against each other
  and against the Dec-1 numbers taken under the same procedure
- run: `scripts/profile_generate.py --model <2B snapshot> --prompt "Write a short
  story about a lighthouse keeper." --max-tokens 32 --temp 0 --seed 0
  --raw-prompt` with `MLX_OMARCHY_GPU_PROFILE` (diag) /
  `MLX_OMARCHY_STEP_TIMELINE` (release); analysis
  `chain_census.py --compute-h overlay/mlx/backend/omarchy/compute.h` at
  `b918d0459`
- artifacts: `profile.jsonl` (6,228 lines, 6,003 dispatch events, 31 decode
  tokens), `steps-rel.ndjson`, `markers-*.jsonl`, `census.txt` (full
  census output including per-token dispatch sequences),
  `provenance-diag.json`, `provenance-rel.json`
