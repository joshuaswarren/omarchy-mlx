# GatherQmmTileFp on G13 (16-inch M1 Max) — the lever does not fire; the rest of the patch regresses short prefill

Port check for the w9D `GatherQmmTileFp` prefill lever (PR #1470, +45.8% on the M5 Max)
on the G13 path. Result: **no port is possible — the tile kernel never dispatches on
G13 — and the rest of the patch regresses `code_250` prefill by 35%**. G13 keeps the
current routes; this receipt is the "why G13 gains nothing" arm of the row.

## Setup

- **GPU**: `Apple M1 Max (G13C C0)`, driver `Honeykrisp`, `Mesa 26.3.0-devel
  (git-69bde15340)` (`apiVersion 1.4.354`, `Device(gpu, 0)`)
- **Kernel**: `7.1.12-2-20261103.2-lab-ARCH`, aarch64, the 16-inch M1 Max
- **Model**: `mlx-community/Inkling-2-Mini-4bit` (nvfp4, 128 routed experts, top-8),
  snapshot `9c0e2960609b`
- **Venv**: single venv, wheels force-reinstalled per arm; `mlx_lm` Inkling-2 stack
  with the MTP row-SDPA + conv-state pins verified before the run
- **Wheels** (one delta between them: PR #1470's diff on the same `173c486f0`/`1a61e9c`
  base):
  - BEFORE `mlx_omarchy-0.32.4.dev202612012128+1a61e9c`, sha256
    `a633be493c325d0de1d89868276d9f81608709b78656a6d9e2e34e10629da473`,
    `libmlx.so` sha16 `64c2bbb5c5703af5`
  - AFTER `mlx_omarchy-0.32.4.dev202612012322+c281eb9`, sha256
    `38eaed9dc4ab3dff8ebd7526234d90ab6837a0035c7db505ccd29df0d0c43d18`,
    `libmlx.so` sha16 `49489e0bde1db3f3`
- **Harness**: `bench_tilefp_spill_abba.py` (w9P's staged copy of the w9D ABBA harness),
  4 arms `A1 B1 B2 A2`, stamps asserted different and equal to the intended commits;
  `ALL_ABBA_CHECKS_PASSED`, `REOPEN_OK`, dmesg fault delta 1 over the run.

## Matched 4-arm ABBA on Apple M1 Max (G13C), tokens identical everywhere

| Measure | before (A1+A2) | after (B1+B2) | ratio | token sha |
|---|---|---|---|---|
| `code_250` prefill | 73.1 tok/s (3419 ms) | 47.5 tok/s (5269 ms) | **0.65x** | `fdb49e40b0edd988` |
| `long512` prefill (777 tok) | 73.3 tok/s (10606 ms) | 71.5 tok/s (10873 ms) | 0.98x | `da32accfd06661a9` |
| `eng_64` decode | 12.29 tok/s | 12.35 tok/s | 1.005x | `4e55220c716d2363` |
| `eng_64` MTP γ5 | 19.26 tok/s | 19.10 tok/s | 0.992x | 64/64 identical |

## Dispatch trace (`code_250`, `MLX_OMARCHY_TRACE_DISPATCH=1`)

- `GatherQmmTileFpF16`/`BF16` (enum 897/898): **0 dispatches** — the tile route never
  fires on G13 at this shape (250 tokens × top-8 → `index_count` 2000 ≥ 4 × 128).
- BEFORE: `GatherQmmFpWordBF16` ×96, `DepthAttentionF32` ×72,
  `InklingRmsNormCastBF16` ×48.
- AFTER: `GatherQmmFpWord*` drops to **0 dispatches**, while
  `InklingMessageGatePreDownBF16` ×96, `InklingRelLogitsMaskBF16` ×72 and
  `InklingMoeRouterTopKF32` ×96 appear — the sorted-MoE work moved to the fused
  Inkling kernels.
- The PR's Sg32 spill-fix kernels (`InklingMoeRouterSg32F32`,
  `DepthAttentionNormSg32BF16`, `InklingMessageGatePostSg32F32`) dispatched in **both**
  builds (32-lane pin admitted on G13), so the Sg32 conversions are not the regression
  source; the reroute off `GatherQmmFpWord*` is what short prefill pays for.

## Reading

- The tile gate is capability-only (`storage_buffer_16bit_access`, shared-memory
  25 216 B, binding limit ≥ 7, K/N `% 64`, dtype bf16/f16) — all hold on G13C — so a
  shape/primitive-level clause kept the tile kernel off: this MoE call never reached
  `GatherQmmTileFp*` on either arm. The most likely trigger is the PR's `right_sorted_`
  forwarding fix exposing a fused-route branch ahead of the FP gather on this call
  chain; the trace shows the effect, not the exact line.
- On G13 the whole PR nets **−35%** on `code_250` prefill, **−2%** on `long512`, and
  decode is flat. The M5's +45.8% does not transfer; keeping the patch off the G13
  Inkling path (or gating the reroute) is the required change if #1470 lands as-is.

Raw ABBA JSONs, the two dispatch traces, and the run log live on the bench host under
`scratch/w9P/lever-tilefp/out-16m1/` (real-machine logs stay off the repo).
