# M1 Max: norm, residual add and next norm of Gemma-4 in one dispatch

2026-12-24. Apple M1 Max (G13C C0, 32 cores), `mlx-community/gemma-4-e2b-it-4bit`,
mlx-lm 0.31.3 with the serve patches.

Gemma-4 norms the output of every sub-layer before the residual add, and most
sums go into another norm. At width 1536 those were three dispatches:
`FastRmsNormBF16`, `BinaryVecBF16`, `FastRmsNormBF16`. `NormAddNormBF16` does all
three, `NormAddBF16` the first two. The bits do not change.

| | Before | After |
|---|---|---|
| Decode, chat prompt | 67.5 tok/s | +10.0% (95% interval +9.8 to +10.1), 14 of 14 blocks faster |
| Decode, plain prompt | 68.0 tok/s | +10.1% (95% interval +9.9 to +10.2), 20 of 20 blocks faster |
| Norm, add, norm, one row (kernel) | 18.5 us | 5.1 us |
| Dispatches per token | 1514 | 1409 |

Blocks that compare the old path with itself gave +0.1% (-0.2 to +0.3) and
-0.0% (-0.2 to +0.1). Raw data: `results.txt`, `decode-chat.json`,
`decode-plain.json`.

## Profile before the change

`MLX_OMARCHY_GPU_PROFILE` and `profile_steps.py`, two runs of 128 tokens. Per
token, all at width 1536:

| Steps | Count | Share of GPU time |
|---|---|---|
| all `FastRmsNormBF16` | 176 | 12.9% |
| norm, add, norm | 35 | 6.0% |
| norm, add, then a matmul | 35 | 3.5% |
| norm, then a chain of add and multiply | 35 | not separated |

The profile mode adds a barrier and two timestamps to every dispatch, so it
makes small dispatches look larger than they are.

## Why it is faster

`fast_norm.comp` reduces 256 partial sums with one barrier per tree level, about
ten a norm. `norm_add_norm.comp` keeps the same tree, but the partial sums meet
in shared memory once and every 32-lane subgroup finishes the tree itself: one
barrier a norm. The sum and the first norm stay in registers.

The third group in the table gets faster too: the fold takes its norm and add,
and the multiply that was chained to the add runs alone.

## Bits

- Model: 0 of 75,497,472 raw logit words differ over three chat prompts of 96
  steps, checked twice. Moving one norm weight by one bf16 step changes
  15,446,439 words, so the check sees small changes.
- Tokens are identical in every decode leg. Only the chat runs count as evidence:
  without the chat format two unrelated prompts gave the same 48 tokens.
- Backend, on this GPU: the doctest compares raw words at widths 513, 1000, 1152
  and 1536, both operand orders, NaN, infinity and -0.0, and through the plan
  cache.
- Kernel: 0 of 44,439,840 words differ, and all 32 bits of the norm factor match
  at six widths. Six broken versions are caught.

A first version differed in a few words on this GPU although the CPU driver
(lavapipe) showed none. `fast_norm.comp` lets the compiler fuse `sum / n + eps`
into one multiply-add with one rounding. In the first version GLSL `precise`
reached that expression and forbade the fusion. lavapipe fuses neither form, so
it cannot show this. `two_roundings` in `results.txt` is that version.

## Files

- `kernel_bench.c`: three dispatches against one, on bare Vulkan. It timed the
  version with two unused flag branches for unit-offset weights; the shipped
  shader has no such branches and was measured in the decode runs.
- `logits_check.py`, `decode_abba.py`: `PYTHONPATH=WHEEL python logits_check.py MODEL 96 prompts.txt`,
  `python decode_abba.py --model MODEL --blocks 14 --null-blocks 7 --json out.json`.

## Not measured

- Other chips. The fold is on by default only on G13C at width 1536;
  `MLX_OMARCHY_NORM_ADD_NORM=1` turns it on for one row of 513 to 1536 elements.
- Other models. Wider Gemma-4 models and Gemma-3, whose weights are stored as
  an offset from one, do not take this path.
- Prefill and batches: more than one row keeps the separate kernels.
- How the gain splits between GPU time and the 105 dispatches less per token.
- The machine was not idle: another process kept a load of about 3. Old and new
  path ran in alternation in one process.
