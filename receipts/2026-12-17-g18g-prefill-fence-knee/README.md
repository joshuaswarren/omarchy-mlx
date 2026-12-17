# Apple M6 G18G prefill: the 64-token chunk is already 55% of the fence budget, so there is no cap ladder to climb

Date: 2026-12-17 (UTC). Hardware: Apple M6 Mac mini, internal GPU `Apple M6 (G18G B1)`, packaged
Honeykrisp ICD (the Vulkan loader was held to that one ICD for every run; the other GPU in the box
was never selected), kernel `7.3.0-m6-union+`. Wheels: release build of `origin/main` at `9fe37e0c0`
(sha256 `b417d1db...78f0f`) for the timing legs; diag build at `b17bef9a5` (sha256 `ef956be1...89ccf`)
for the submission profile. mlx-lm 0.32.0 with the vendored patches applied. Model: Qwen3-8B-4bit
(dense; the hybrid Qwen3.8 weights are not on this board). `MLX_DISABLE_COMPILE=1`. Every GPU run
went through the lab's GPU lock. No kernel, driver, boot or source change.

## Question

`patches/mlx-lm-fence-step-cap.patch` caps the prefill chunk at 64 tokens for every part that has no
measured entry, and G18G has none. RX 9070 (#2528) gained +130% to +163% prefill by listing its own rung and
G17C (#2516) was listed at 256. Is there an equivalent rung for G18G?

## 1. The default on G18G is 64, and it is what the patch says

With no explicit `prefill_step_size`, a 256-token prefill on G18G produced five prefill-sized GPU
submissions of 558-568 ms (the 64-token warm-up chunk and four 64-token chunks), 107.9 tok/s, and
the same greedy ids as an explicit step 64 (`0d6ded56c4ea6c78`). So "unlisted part" really is the
64-token rung here.

## 2. A chunk's submission time grows with the chunk, and 64 tokens already costs 0.56 s

Diag wheel, `MLX_OMARCHY_GPU_PROFILE`, 256-token prompt, one warm-up chunk of 64 tokens, then 16
decode tokens. `submit-durations.json` has every submission. Prefill-sized submissions (> 100 ms):

| step | prefill submissions | min / median / max ms |
|---|---|---|
| 16 | 17 (16-token chunks + the 64-token warm-up) | 283.0 / 286.3 / 568.7 |
| 32 | 9 | 290.7 / 299.0 / 569.4 |
| 64 | 5 | 549.5 / 562.9 / 568.4 |

The 568 ms outlier in the first two rows is the 64-token warm-up chunk. The decode-sized
submissions are 37.6-37.7 ms median in all three runs (the token is one submission).

A 16 or 32-token chunk costs about 0.29-0.30 s, a 64-token chunk about 0.56 s: between 32 and 64 the
marginal cost is (562.9 - 299.0) / 32 = 8.2 ms per token, and the fixed part is about 35 ms. That is
the whole story for G18G prefill: it is compute-bound at about 8 ms per token.

## 3. The drm_sched fence timeout is 1000 ms, so the ladder stops at 64

The fence timeout the patch's own header cites is 1000 ms per submission. With the line above,
a 96-token chunk extrapolates to about 0.83 s and a 128-token chunk to about 1.09 s, past the timeout.
These two figures are an extrapolation, not a measurement: I did not run 96 or above. A fence timeout
can reset the GPU stack, and this board is not to be rebooted without the lab owner, so the 64-token
submission (55-57% of the budget) is where the measurement stops; going further needs a different split
of the chunk into submissions.

## 4. Chunk sizes below 64 are strictly worse, and not every size is equal

Two interleaved passes (forward then reverse over the steps), 512-token prompt, one fresh process
per leg, `prefill-step-sweep.jsonl`:

| step | prefill tok/s, pass 1 / pass 2 | mean | vs 64 |
|---|---|---|---|
| 24 | 77.47 / 77.28 | 77.37 | -27.7% |
| 32 | 101.51 / 101.88 | 101.69 | -5.0% |
| 40 | 71.92 / 71.80 | 71.86 | -32.9% |
| 48 | 85.07 / 84.78 | 84.92 | -20.7% |
| 56 | 94.02 / 93.89 | 93.95 | -12.2% |
| 64 | 106.96 / 107.13 | 107.05 | 0.0% |

Every leg produced the same 16 greedy ids (`ids_sha256_16` `0cb1def8a7dd272e`), so chunk size is
0-ULP identical on this part across the sweep. Chunks that are multiples of 32 are the cheap ones: 24 and 40 run at 76% and 71% of step 32's rate,
which looks like a padded tile (an inference from the numbers, not something I profiled).
The two passes agree to within 0.4% on every row, so the ordering is not drift.

Decode over the sweep legs was 26.2-27.0 tok/s on this wheel; it is not what this receipt is about.

## 5. What this leaves

- No code change is proposed: the default (64) is the best size that is safe to measure, and the
  upside above it (about +9% by extrapolation at 96) sits within 17% of the hard timeout.
- A G18G entry in `_OMARCHY_FENCE_STEP_CAP_BY_DEVICE` at 64 would change nothing today and is not
  worth a table row. If a future change splits one chunk across several submissions, the same sweep
  can be rerun at 96 and 128 with the per-submission time as the safety readout.
- The decode side is bounded by the existing receipts: #2524 puts the per-dispatch launch latency at
  17-20 us (187 dispatches per token on this model, about 3.2 ms of a 38 ms token), so removing one
  dispatch per layer (36) would buy about 0.6 ms, 1.6% of the token, below the +3.0% bar.
- The open prefill question is why a 16- to 32-token chunk costs 0.29 s, about eight decode tokens.
  That is a kernel question for the small-M prefill matmul on G18G, not a scheduler cap.

## Reproduce

`prefill_probe.py` runs one leg in a fresh process:
`python prefill_probe.py --model <Qwen3-8B-4bit dir> --n 512 --step 64 --warm`
(`--step 0` uses the patched default for the device). Run it under the board's GPU lock with the
Vulkan loader restricted to the Honeykrisp ICD.
