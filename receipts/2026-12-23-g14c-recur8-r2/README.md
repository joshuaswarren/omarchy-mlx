# M2 Max (G14C): two-row GDN prefill by default, +0.7% to +2.5% prefill, bit-identical

Date: 2026-12-23. Author-Model: anthropic/claude-opus-5-6

## Change

`gdn_recur8_r2_default` now returns true for G14C, as it already does for G16S (M4 Pro) and G13G (M1).
Maskless GDN prefill of 128 or more tokens runs `GatedDeltaPrefillRecur8R2BF16` instead of
`GatedDeltaPrefillRecur8BF16`. No shader changes. `MLX_OMARCHY_GDN_RECUR8_R2=0` restores the old kernel, and
`MLX_OMARCHY_GDN_RECUR8_STAGED=1` still selects the staged one.

## Whole-prompt prefill speed

Median tok/s over 6 rounds. Each round runs recur8, staged, two-row, two-row, staged, recur8 in one process.
"Rounds" counts rounds where two-row beat recur8. The table is the run on `main`'s shaders
(`abba-current-shaders.log`). The last column is the same test on an older wheel (`abba.log`).

| Model | Tokens | recur8 | staged | two-row | two-row vs recur8 | Rounds | Older wheel |
|---|---:|---:|---:|---:|---:|---:|---:|
| nvythong/Qwen3.8-9B-Distill-mlx-4Bit | 512 | 558.8 | 564.3 | 569.2 | +1.9% | 6/6 | +1.4% |
| nvythong/Qwen3.8-9B-Distill-mlx-4Bit | 2048 | 515.3 | 520.0 | 520.0 | +0.9% | 6/6 | +1.4% |
| nvythong/Qwen3.8-4B-Distill-mlx-4Bit | 512 | 914.7 | 927.9 | 931.3 | +1.8% | 6/6 | +2.7% |
| nvythong/Qwen3.8-4B-Distill-mlx-4Bit | 2048 | 911.4 | 925.0 | 934.1 | +2.5% | 6/6 | +1.5% |
| mlx-community/Qwen3.5-9B-4bit | 512 | 486.3 | 488.2 | 489.6 | +0.7% | 4/6 | +2.0% |
| mlx-community/Qwen3.5-9B-4bit | 2048 | 501.3 | 502.5 | 506.9 | +1.1% | 5/6 | +0.8% |

Two-row won 33 of 36 rounds in each run, and its median was higher in all 12 cells. Single legs overlap, so read the
medians. Staged ties two-row on the 9B Distill at 2048 tokens and is slower elsewhere.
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
- Speed: release wheel `0.33.0.dev202612221018+2e5158e`, whose three GDN prefill shaders are byte-identical to `main`
  (`71db8e8a43`). Older run: release wheel `0.32.4.dev202612181808+53062f88`.
- Exactness and route: diagnostics wheel `0.32.4.dev202612180900+diag.c61f132b`.
- The two older wheels predate #2625, which taught all three shaders to read `beta` as float32 as well as bf16. The
  defaults also differ between wheels, so every arm sets both flags explicitly.
- Speed ran under the exclusive GPU lock after the host settled (runnable load 0.42 and 0.49), with no other GPU work and no
  GPU timeouts.
- Prompts are seeded random token ids.

```sh
PY=<release wheel python>     bash run.sh abba  MODEL...
PY=<diagnostics wheel python> bash run.sh exact OUT_DIR MODEL...
```

## Not checked

- A wheel built from this commit. The policy function and its test were compiled and run on their own.
- Masked or batched prefill (it uses a different kernel), prompts over 2048 tokens, the base M2, or MoE models.
