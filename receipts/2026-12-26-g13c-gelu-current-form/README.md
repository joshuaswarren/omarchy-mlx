# M1 Max: the current nn.gelu_approx in one dispatch, Gemma-4 GPU time per token down by a third

2026-12-26. Apple M1 Max (G13C C0), `mlx-community/gemma-4-e2b-it-4bit`, mlx-lm 0.31.3 with the serve patches, kernel
7.3.0-6-2-egpu-ARCH.

MLX changed `nn.gelu_approx`. It now clips its input for tanh and adds a term that only the gradient needs. The default
GELU/GeGLU fold (`GegluBF16`) matched the older form only, so it had stopped firing: Gemma-4 E2B ran 15 dispatches for the
activation of every MLP and 8 for every per-layer gate. The fold now matches both forms. The shader is unchanged.

| Gemma-4 E2B decode | Fold off | Fold on |
|---|---|---|
| GPU time per token, GPU timestamps | 18.8 ms | 12.4 ms (-34%) |
| GELU and element-wise kernels | 7.37 ms | 1.06 ms |
| Q4 matmuls | 6.32 ms | 6.25 ms |
| Dispatches per token | 1,352 | 631 |

**Tokens per second are not measured.** Another job used about one CPU core of this machine all day, so the two registered
decode runs could not pass the lab's quiet-host check. The table is GPU time in the profile mode, which adds a barrier and
two timestamps to every dispatch and so makes small dispatches look larger than they are.

## GPU time

Two A B B A rounds of 64 tokens, each leg its own process, same build and weights:

| Pair | GPU time per token | Q4 matmuls |
|---|---|---|
| 1 | -34.8% | -3.2% |
| 2 | -33.2% | -0.3% |
| 3 | -34.5% | -1.6% |
| 4 | -32.8% | +0.5% |

The bars were set before the run: the time falls in every pair, and the matmuls, which the fold does not touch, change by
less than 3%. They change by 1.1% on average, but pair 1 alone is just over. No other work used this GPU during the run.

## Bits

- All 65,536 bf16 inputs give the same words with the fold on and off, alone, times a second operand and in either order,
  counting every NaN as the same value. Each case is one dispatch. A wrong coefficient, another clip bound, a clipped value
  that something else reads, and a size that is not a multiple of 8 do not fold. 920,216 assertions pass on this GPU, and
  the test runs in CI on software Vulkan.
- Model: 0 of 75,497,472 raw logit words differ over three chat prompts of 96 steps, checked twice. Moving one norm weight
  by one bf16 step changes 15,446,439 words.
- Tokens are identical in every leg.

## Files

- `results.txt`: tests, logits, route and profile legs. In the route lines arm A has the fold off, arm B on.
- `profile.txt`: GPU time per kernel over the eight legs, and the Coreglass diff of the first pair.
- `profile_kernels.py`: makes the first part of `profile.txt`.

## Limits

- One GPU and one model. The fold is on everywhere, as it already was for the older form.
- Prefill and training were not measured.
- The older test, `tests/test_geglu_bf16.py`, compares fold on with fold off through `nn.gelu_approx`. Since MLX changed
  the formula neither side folded, so it passed without testing the kernel. The new test also counts dispatches.
