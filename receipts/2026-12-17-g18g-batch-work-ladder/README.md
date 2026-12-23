# G18G (Apple M6): MLX_OMARCHY_BATCH_WORK ladder on Qwen3-8B-4bit, 2026-12-17

Question: does coalescing decode into fewer submissions cut the ~37 ms per-token `submit()` time seen on G18G? Answer: no. The G18G row is already `UINT64_MAX` (uncapped), which already submits once per decode token; raising the budget cannot merge anything further, and the only finite arm that changes behaviour (40000) splits each token in two and is slower. No code change, receipts only.

## Result

Qwen3-8B-4bit, 512-token prompt (one sentence repeated), 64 greedy decode tokens, one fresh process per leg, 1 discarded warm-up leg, then 4 rounds with the arm order rotated each round (16 legs, 4 per arm). Medians; the range is min to max of the 4 legs.

| `MLX_OMARCHY_BATCH_WORK` | decode tok/s (median, range) | vs default | prefill tok/s (median, range) | vs default | `ids_sha256_16` (all 4 legs) |
|---|---|---|---|---|---|
| unset (row = uncapped) | 25.287 (24.920-25.387) | | 106.203 (106.058-106.411) | | `153011f716b92a5d` |
| 40000 | 23.304 (23.227-23.455) | -7.84% | 103.127 (102.978-103.322) | -2.90% | `153011f716b92a5d` |
| 150000 | 25.733 (25.348-25.901) | +1.76% | 107.127 (106.787-107.342) | +0.87% | `153011f716b92a5d` |
| 1000000 | 25.544 (25.445-25.788) | +1.02% | 106.290 (106.146-106.796) | +0.08% | `153011f716b92a5d` |

All 16 legs produced the same ids (0-ULP at the token level on this prompt; 64 greedy tokens). Raw legs: `legs.jsonl`. Leg script: `bw_leg.py`.

150000 and 1000000 are "set but large", and they behave like the uncapped default: their gains (+1.76%, +1.02%) are inside the spread of the default arm itself (24.92 to 25.39, a 1.9% range) and far under the +3.0% bar. They are not claimed as wins.

## Why: submissions per token

Diagnostics wheel (per-submission counter; this board cannot carry GPU timestamps, so host costs only), one 64-token decode per arm, `scripts/profile_generate.py` + `scripts/profile_analyze.py`:

| Arm | submissions for prefill + 64 tokens | per decode token | `submit()` p50 |
|---|---|---|---|
| unset | 66 | 1.0 | 36.98 ms |
| 40000 | 135 | 2.1 | 21.20 ms |
| 150000 | 67 | 1.0 | 36.77 ms |
| 1000000 | 66 | 1.0 | 37.60 ms |

The default is already one submission per token (66 = 64 tokens + 2 for the prompt). `submit()` p50 of ~37 ms against a ~39 ms median inter-token interval means the host blocks in `submit()` for nearly the whole token. Every submission waits on the stream's previous completion (`encoder.h`), so this is consistent with the 37 ms being the GPU's time for the token (about 25.7 tok/s), not host overhead that coalescing could remove; without GPU timestamps on this board that is an inference, not a measurement. At 40000 each token is split into two submissions; the first returns early (p50 21 ms) but the total is longer (decode -7.84%), the mid-token boundary cost the `UINT64_MAX` row was set to avoid (`receipts/2026-11-23-g621-batch-budget-submits`).

## Conclusion

The G18G host-side submission floor is the GPU's own time per token. The lever for this board is the kernels, not the batching. Row unchanged.

## Setup

| Item | Value |
|---|---|
| Board | Apple M6 (G18G B1), Honeykrisp (Mesa 26.3.0-devel git-6f9c4c547a, Borealis), Vulkan 1.4.363, Linux 7.3.0 union kernel |
| Wheels | decode legs: `mlx_omarchy-0.32.4.dev202612170403+9fe37e0c0` (sha256 `b417d1dbbfbcd1954ce90c0389ea6247c390a8229599d2319efc580524578f0f`); submission counts: `0.32.4.dev202612170322+diag.b17bef9a5` (sha256 `ef956be14de54f5bfba95eb755ca2003b2ae702cef77760ea540001e15689ccf`) |
| Model | Qwen3-8B 4-bit MLX, `model.safetensors` sha256 `f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8`; mlx-lm 0.31.3 |
| Run | each leg under an exclusive GPU lock; `VK_ICD_FILENAMES` pinned to the Honeykrisp ICD; `MLX_DISABLE_COMPILE=1` for the diagnostics runs only |

## Limits

4 legs per arm; the default arm's own spread is about 1.9%, so differences under about 2% are not resolved. One model (dense 8B), one prompt, decode at ctx 512+64. A 2B or 4B model on the same board and the MoE gather budgets were not run. Perplexity or text quality was not measured; ids are compared at the token level on this prompt only. The prefill figure is the 512-token prompt in 64-token chunks at the board's fence-cap default (see `receipts/2026-12-17-g18g-prefill-fence-knee`), so the prefill column shows only that the budget does not change it.
