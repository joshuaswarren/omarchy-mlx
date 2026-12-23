# M2 Max (G14C): two-row GDN prefill by default, +0.8% to +2.7% prefill, bit-identical

Date: 2026-12-23. Author-Model: anthropic/claude-opus-5-6

## Change

`gdn_recur8_r2_default` now returns true for G14C, as it already does for G16S (M4 Pro) and G13G (M1).
Maskless GDN prefill of 128 or more tokens runs `GatedDeltaPrefillRecur8R2BF16` instead of
`GatedDeltaPrefillRecur8BF16`. No shader changes. `MLX_OMARCHY_GDN_RECUR8_R2=0` restores the old kernel, and
`MLX_OMARCHY_GDN_RECUR8_STAGED=1` still selects the staged one.

## Whole-prompt prefill speed

Median tok/s over 6 rounds. Each round runs recur8, staged, two-row, two-row, staged, recur8 in one process
(`abba.log`). "Rounds" counts rounds where two-row beat recur8.

| Model | Tokens | recur8 | staged | two-row | two-row vs recur8 | Rounds |
|---|---:|---:|---:|---:|---:|---:|
| nvythong/Qwen3.8-9B-Distill-mlx-4Bit | 512 | 563.7 | 564.1 | 571.4 | +1.4% | 5/6 |
| nvythong/Qwen3.8-9B-Distill-mlx-4Bit | 2048 | 514.5 | 517.4 | 521.7 | +1.4% | 6/6 |
| nvythong/Qwen3.8-4B-Distill-mlx-4Bit | 512 | 914.4 | 921.8 | 938.8 | +2.7% | 6/6 |
| nvythong/Qwen3.8-4B-Distill-mlx-4Bit | 2048 | 909.5 | 920.4 | 922.7 | +1.4% | 6/6 |
| mlx-community/Qwen3.5-9B-4bit | 512 | 479.2 | 482.8 | 488.7 | +2.0% | 4/6 |
| mlx-community/Qwen3.5-9B-4bit | 2048 | 499.3 | 501.2 | 503.4 | +0.8% | 6/6 |

Two-row won 33 of 36 rounds. The ranges of single legs overlap in every row, so read the median, not one run.
The gain is small because GDN prefill is a small part of the work: 4.9% of GPU time in the profile below. The
`QmmPrefillCoopmat*` kernels take 85%.

## Bit-exactness and route (`exact.log`)

The three kernels give the same final logits and the same cache, bit for bit, in 12 of 12 cases: the three models
above at 128, 137, 512 and 2048 tokens. The profiler shows each arm ran only its own kernel, 288 dispatches each. The
timed run hashed every leg too, and all matched.

GPU time per dispatch from those profiles, median of 24 layers, range over the three models. This is one run per arm
on a busy host, so use it to explain the result, not as a speed claim.

| Tokens | recur8 | staged | two-row |
|---:|---:|---:|---:|
| 128 | 324-325 us | 340 us | 220-221 us |
| 512 | 1318-1322 us | 1265-1266 us | 804-815 us |
| 2048 | 6048-6229 us | 5023-5920 us | 3220-3482 us |

## The older -49.8% result

`docs/kernel-flags.md` warned that this flag halves speed on the M2 Max, from
`receipts/2026-12-05-g14c-lane-screening.md`. That was a decode-speed census with one run per flag, and
`MLX_OMARCHY_LM_R2S16`, an unrelated flag, "halved" speed in the same session. This kernel only runs on prefills of 128 or
more tokens. The result does not reproduce here, and its cause is unknown.

## How it was run

- Apple M2 Max (G14C B1), kernel 7.3.0-2-20261110.1-lab-ARCH, Asahi Vulkan ICD, `MLX_DISABLE_COMPILE=1`.
- Speed: release wheel `0.32.4.dev202612181808+53062f88`. Exactness: diagnostics wheel
  `0.32.4.dev202612180900+diag.c61f132b`. Both predate this change, so every arm sets both flags explicitly.
- Both wheels also predate #2625, which taught all three shaders to read `beta` as float32 as well as bf16. The rest of
  each shader is the same on `main` (`71db8e8a43`).
- Speed ran under the exclusive GPU lock after the host settled (runnable load 0.4856), with no other GPU work and no
  GPU timeouts.
- Prompts are seeded random token ids.

```sh
PY=<release wheel python>     bash run.sh abba  MODEL...
PY=<diagnostics wheel python> bash run.sh exact OUT_DIR MODEL...
```

## Not checked

- A wheel built from this commit. The policy function and its test were compiled and run on their own.
- Masked or batched prefill (it uses a different kernel), prompts over 2048 tokens, the base M2, or MoE models.
