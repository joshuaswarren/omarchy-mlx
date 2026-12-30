# M1 Max (G13C): two-row GDN prefill by default, +0.8% to +2.5% prefill, bit-identical

Date: 2026-12-23. Author-Model: anthropic/claude-opus-5-6

## Change

`gdn_recur8_r2_default` now returns true for G13C, as it already does for G16S (M4 Pro), G13G (M1) and G14C (M2 Max).
Maskless GDN prefill of 128 or more tokens runs `GatedDeltaPrefillRecur8R2BF16` instead of
`GatedDeltaPrefillRecur8BF16`. No shader changes. `MLX_OMARCHY_GDN_RECUR8_R2=0` restores the old kernel, and
`MLX_OMARCHY_GDN_RECUR8_STAGED=1` still selects the staged one.

## Speed

Whole-prompt tokens per second, median of 6 rounds. Each round runs recur8, staged, two-row, then the same in reverse,
in one process. "Rounds" counts rounds where two-row beat recur8.

| Model | Tokens | recur8 (today) | staged | two-row | two-row vs recur8 | Rounds |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-9B-mlx-4Bit | 512 | 440.9 | 443.8 (+0.7%) | 446.0 | +1.1% | 6/6 |
| Qwen3.8-9B-mlx-4Bit | 2048 | 488.8 | 491.4 (+0.5%) | 495.0 | +1.3% | 6/6 |
| mlx-community/Qwen3.5-4B-MLX-4bit | 512 | 760.1 | 770.1 (+1.3%) | 776.2 | +2.1% | 6/6 |
| mlx-community/Qwen3.5-4B-MLX-4bit | 2048 | 830.5 | 843.2 (+1.5%) | 851.2 | +2.5% | 6/6 |
| SiddhJagani/Qwen3.8-2B-mlx-4Bit | 512 | 1771.7 | 1812.1 (+2.3%) | 1785.6 | +0.8% | 5/6 |
| SiddhJagani/Qwen3.8-2B-mlx-4Bit | 2048 | 2072.7 | 2131.2 (+2.8%) | 2091.0 | +0.9% | 6/6 |

## What this says about #2625

#2625 turned the staged kernel off on every part without an Apple measurement. On the M1 Max, staged is 0.5% to 2.8%
faster than what `main` runs now. Two-row beats staged on the 9B and 4B models. On the 2B model staged is still about
2% faster than two-row; this change does not add a per-model choice for that.

## Exactness

`exact.log`: the final logits and every cache array have the same hash for all three kernels in 12 of 12 cases (three
models, 128, 137, 512 and 2048 tokens). Each arm dispatched only its own kernel, 264 times. The speed run repeats the
hash check on every leg (`bit_exact: true` in all six result rows of `abba.log`).

## How it was run

- Apple M1 Max (G13C C0), kernel 7.3.0-6-2-egpu-ARCH, Asahi Vulkan ICD, `MLX_DISABLE_COMPILE=1`.
- Speed: release wheel `0.33.0.dev202612222254+9cb5c63ea`, whose three GDN prefill shaders are byte-identical to `main`.
- Exactness: diagnostics wheel at `d8a0937`, whose M1 Max default route matches `main`.
- Every arm sets both flags explicitly, because the defaults differ between wheels.
- Speed ran under the exclusive GPU lock after the host settled (load 0.54), with no other GPU work and no GPU timeouts.
  The lock wrapper logged exit code 75 for the turn although the job itself logged 0, because its own closing report
  line was missing. The job's foreign-GPU and timeout counters are both 0.
- Prompts are seeded random token ids.

```sh
PY=<release wheel python>     bash run.sh abba  MODEL...
PY=<diagnostics wheel python> bash run.sh exact OUT_DIR MODEL...
```

## Not checked

- A wheel built from this commit. The policy function and its test were compiled and run on their own.
- Masked or batched prefill (it uses a different kernel), prompts over 2048 tokens, M1 Pro, M1 Ultra, or MoE models.
