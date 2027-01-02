# BEY-02: R2S32W2 lm_head MIDSB screen arm — matched ABBA on G13G (0-ULP, perf-neutral)

- **Date**: 2026-12-31
- **Hardware**: Apple M1 (`G13G`, T8103), Asahi Linux `7.3.0` lab kernel, honeykrisp Vulkan ICD
- **Model**: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (pinned snapshot)
- **Base commit**: `dd1f2086e` (`w7w/bey-02`, this PR head)
- **Arms**: `MLX_OMARCHY_LM_R2S32_MIDSB=0` (plain `R2S32W2FastB1`) vs `=1` (MIDSB screen arm), same wheel
- **Protocol**: per leg — prompt padded to ctx, 5+1 warm tokens, 64 timed greedy decode tokens; ABBA-interleaved `A B B A B A A B` x2 contexts under the host GPU lock

## Results (median of 4 legs per arm)

| ctx | A tok/s | B tok/s | B/A | greedy ids_sha16 (all legs) |
|---|---|---|---|---|
| 512  | 28.093 | 28.282 | +0.67% | `7007360a70c440c7` (both arms) |
| 2048 | 11.832 | 11.797 | -0.30% | `3c733db49d739a13` (both arms) |

- **0-ULP**: greedy token ids identical on every leg in both contexts.
- **Perf-neutral**: inside run-to-run spread at both contexts — no gain on G13G.
- **Verdict**: keep the arm env-opt-in (`MLX_OMARCHY_LM_R2S32_MIDSB=1` arms, `=0`/unset keeps the plain pick). No device default.

## Reproduce

Same wheel, host GPU lock held around each leg:

```
MLX_OMARCHY_LM_R2S32_MIDSB=<0|1> python bey02-leg.py <model-snapshot> <ctx>
```

Leg JSONs (16 total): `{"tps", "wall_s", "ids_sha16"}` per run; arm legs alternate A B B A B A A B per context.
