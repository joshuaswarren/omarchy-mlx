# 13-inch M1: norm, residual add and next norm of Gemma-4 in one dispatch

2026-12-26. Apple M1 (G13G B1), `mlx-community/gemma-4-e2b-it-4bit`, mlx-lm 0.31.3 with the serve patches,
driver package vulkan-aurora 27.0.0_devel.20261216.243640.bd50f401232, kernel 7.3.0-6-1-ARCH.

`NormAddNormBF16` and `NormAddBF16` came with receipts/2026-12-24-g13c-norm-add-norm, where they made Gemma-4 E2B
decode 10% faster on the M1 Max. That receipt lists other chips as not measured. This one covers the 13-inch M1 at the
same width, 1536.

**The timing is void under the lab's rule.** A desktop display program used the GPU during both runs: 101 s of
the first 447 s and 83 s of the second 450 s. The fold on and off ran in alternation and shared that load, and
both runs agree, but no run without other GPU work exists yet. Treat the speed as a direction, not a result.

| | Fold off | Fold on |
|---|---|---|
| Decode, prompt 1 (void) | 30.5 tok/s | +2.7% (95% interval +2.4 to +3.0), 14 of 14 blocks faster |
| Decode, prompt 2 (void) | 30.5 tok/s | +2.6% (95% interval +2.3 to +2.8), 14 of 14 blocks faster |
| Norm and add kernels, GPU time per token | 3.03 ms | 2.14 ms |
| Dispatches per token | 1520 | 1413 |

Blocks that compare the fold-off path with itself gave -0.0% (-0.5 to +0.5) and +0.2% (-0.4 to +0.8).

The bars were set before the runs: the same bits, both kernels in use, and a 95% interval above +1% in two separate GPU
turns. The guess written down beforehand was +4% to +10%, so the gain is smaller than expected. There is less to win
here: `FastRmsNormBF16` took 12.9% of the GPU time on the M1 Max and takes 4.5% on this chip.

## Bits

- Model: 0 of 75,497,472 raw logit words differ over three chat prompts of 96 steps, checked twice. Moving one norm
  weight by one bf16 step changes 15,446,439 words.
- Backend: the norm+add doctests pass on this GPU, 4 cases and 836,751 assertions.
- Tokens are identical in every decode leg.
- Route: with the fold off neither kernel runs. With it on, 48 tokens run `NormAddBF16` 3,430 times and
  `NormAddNormBF16` 1,715 times.

## Where the time goes

`MLX_OMARCHY_GPU_PROFILE`, 64 tokens, order off, on, on, off; `profile.txt` has every leg and the Coreglass diff.

- The four norm and add kernels take 3.05 and 3.02 ms a token with the fold off, 2.13 and 2.15 ms with it on.
- The multiply that was chained to the add now runs alone: `FusedChainBF16` loses 0.36 ms, `BinarySimpleBF16` gains 0.16 ms.
- The decode runs saved 0.8 to 0.9 ms a token. The profile mode adds a barrier and two timestamps to every dispatch, so
  it makes small dispatches look larger than they are.
- Three Q4 matmul kernels take 63% of the GPU time, and the fold does not touch them.

## Files

- `results.txt`: the output of the runs.
- `decode-1.json`, `decode-2.json`: every leg. The gain of a block is (off + off) / (on + on) - 1 from the median ms per
  token of its four legs; the interval is a bootstrap over the blocks. The scripts are those of the M1 Max receipt,
  except that the fold-on arm sets `MLX_OMARCHY_NORM_ADD_NORM=1`, because unset meant off on this chip.
- `profile.txt`, `profile_kernels.py`: GPU time per kernel.

## Limits

- The timing build is the one of the M1 Max receipt (7c49ecf8), and the profile build is 2a2fe1b4. The two shaders
  have not changed since. The build with the new default was not run on an M1.
- One model. Other widths, prefill and batches keep the separate kernels.
