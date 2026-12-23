# G18G (Apple M6): the 4096-wide Apple norm at every row count makes 128 to 512-row prefill chunks bit-identical to 64, at no speed cost

Date: 2026-12-17 (UTC). Hardware: Apple M6 Mac mini, internal GPU `Apple M6 (G18G B1)`, kernel `7.3.0-m6-union+`, boot
`64fcdda3`, 32 GB. Baseline wheel: release build of `origin/main` at `0d8d5d3276`
(`mlx_omarchy-0.32.4.dev202612171214+0d8d5d3276`, sha256 `8a4ca7c3...a058018bc`). Candidate wheel: the same tree with this
change (`mlx_omarchy-0.32.4.dev202612171539+97d2f10c7c`, sha256 `732d1e55...054e45`), built from a work-in-progress commit that
differs from the PR head only in its message and this receipt. Every GPU run went through the lab's GPU queue.

## Result

On G18G the 4096-wide Apple RMSNorm reduction now applies at every row count, not only up to 64 rows. Qwen3-8B-4bit has hidden
size 4096, and its prefill first-token logprobs, which differ today between a 64-row chunk and any larger chunk, become
**bit-identical at 64, 128, 256 and 512 rows**, and bit-identical to what main produces today at 64 (the default):

| Qwen3-8B-4bit, 2048-token prompt | wheel | step | first-token logprobs sha256_16 | entries differing from main's step 64 |
|---|---|---|---|---|
| main today (default) | baseline | 64 | `7db1b4e6fffc12de` | 0 (reference) |
| main | baseline | 256 | `5d3554411856bfac` | 61,467 of 151,936, largest 0.5 |
| this change | candidate | 64 | `7db1b4e6fffc12de` | 0 |
| this change | candidate | 128 | `7db1b4e6fffc12de` | 0 |
| this change | candidate | 256 (ABBA legs 1 and 12) | `7db1b4e6fffc12de` | 0 and 0 |
| this change | candidate | 512 | `7db1b4e6fffc12de` | 0 |

Greedy ids over 16 tokens are `350fa051a349b1f2` in every run. Nothing changes today: the shipped G18G default is 64-token
chunks, where the norm already ran in the Apple order. The change matters once a larger chunk is used, for example the G18G
`("G18G", 256)` fence-cap row in #2558, which this makes bit-exact on this model.

Speed at step 256 is unchanged. Strict interleaved ABBA (B A A B, three rounds, a fresh process per leg, each arm in its own
venv with its own wheel), 2048-token prompt, 2 reps per leg:

| | A (baseline wheel) | B (candidate wheel) | B / A |
|---|---|---|---|
| prompt tok/s, median of 6 legs | 113.51 | 113.68 | 1.0015 |
| mean of 6 legs | 113.30 | 113.18 | 0.9989 |
| per round (B A A B) | 113.54, 112.25, 114.13 | 113.60, 111.71, 114.23 | 1.0005, 0.9952, 1.0009 |

Zero DRM scheduler timeouts in all 13 legs. Peak allocator 6.49 to 6.63 GiB (A) and 6.31 to 6.60 GiB (B). The legs record the
wheel and venv they loaded. A reference leg of the baseline at step 64 ran at 95.68 and 95.51 tok/s, so step 256 on the
candidate (113.68) against main's step 64 is about 1.19x; that is arithmetic across separate legs, not a matched ABBA. The
matched ABBA for the step change itself is #2558's.

## Cause (measured before the change was written)

The 8B's logprobs differ between step 64 and 128 and up, and the 14B's do not
(`receipts/2026-12-17-g18g-fence-ladder.md`). `apple_norm_shape_selected` serves widths 256, 2048, 2560 and 4096, and for
widths of 2048 and up only at `rows <= 64`. At 64 rows a 4096-wide norm therefore uses the Apple row-reduction order and
above 64 it uses the standard norm, and the two reductions round differently. The 14B's hidden size is 5120, which no list
serves, so it never changes order. This was tested before any code changed, with one ticketed run of four prefills
(`cause-probe-result.txt`), pinning the existing `MLX_OMARCHY_NORM_APPLE_4096=0`:

| step | 4096-wide Apple norm | prompt tok/s (2 reps) | first-token logprobs |
|---|---|---|---|
| 64 | default (on, 64 rows) | 95.66 | `7db1b4e6fffc12de` |
| 256 | default (off above 64) | 118.70 | `5d3554411856bfac` |
| 64 | forced off | 95.71 | `5d3554411856bfac` |
| 256 | forced off | 116.61 | `5d3554411856bfac` |

Forcing the norm off at step 64 reproduces the step-256 bits exactly (0 of 151,936 entries differ), so the norm's row cutoff is
the only source of the difference on this model. Forcing it off is not the fix, since it would change main's step-64 and decode
bits. The fix goes the other way and keeps main's bits.

## Change

`omarchy::norm_apple_all_rows_part(device_name, row_length)` in `gather_tile_policy.h`: true for width 4096 on G18G;
`MLX_OMARCHY_NORM_APPLE_ALL_ROWS=1/0` pins it on or off on any part (width-blind). `omarchy::norm_apple_shape_selected(
row_length, rows, all_rows)` is the old shape predicate moved there so it is testable, with `all_rows` lifting the 64-row cap.
`apple_norm_enabled` passes the part rule into it. All eleven norm call sites go through `apple_norm_enabled`, so the fused and
composed paths still pick the same reduction order, which the source requires.

Only width 4096 is admitted, because it is the only width measured. 2048 and 2560 (for example Qwen3-4B) keep their 64-row
cutoff on G18G until measured. The old comment in `primitives.cpp` records that the 2048-wide Apple norm loses from 128 rows up
on G13C, which is why a speed measurement was required. On G18G at 4096 and 256 rows there is no loss (ABBA above).

It lives in `gather_tile_policy.h`, not `device.h`: the G14C KV-cache parity receipt pins the whole digest of `device.h`, and my
first version, which edited it, made `fused_parity_gate.py check` fail (exit 1) while `origin/main` passes. Moving the policy
left `device.h` byte-identical to main and the gate at exit 0.

## Tests and verification

- Written first: a standalone C++ test of the real `gather_tile_policy.h` (one stub header for `mlx/api.h`): 19 checks, G18G and
  width 4096 only, other widths, other parts (G17C, G13C, G18P), the env pin both ways, an empty env, and the shape predicate.
  It failed to compile before the functions existed and passes after. 8 of 8 one-line breaks of the header fail it
  (`scripts/mutate_norm.py`). The same checks are added to `overlay/tests/omarchy/test_runtime.cpp` beside the #2547 pins; that
  file was not compiled by me, CI's backend syntax gate covers it.
- `proofs/verify_pin.py`: 13 pins match, with the `primitives.cpp` digest re-stamped (and `device.h` unchanged).
  `fused_parity_gate.py check`: exit 0.
- The candidate wheel built from this tree compiled `primitives.cpp` for real.
- Control: the 14B (width 5120, not served by the Apple norm) at step 256 is bit-identical between the two wheels
  (`6dc8912fc6c0ae92`), at 64.15 and 65.67 tok/s (one rep each).

## Not covered

- One prompt shape (2048 tokens of repeated text) and one model with hidden size 4096. Only first-token logprobs were saved, not
  every position, and decode was not re-measured; decode runs at one row, where the Apple order already applied, so it is
  unchanged by construction.
- Widths 2048 and 2560, other G18 parts (they keep the 64-row cutoff), and prefill with prompts that leave a tail chunk below 64
  rows (the tail runs the Apple order before and after).
- The matched ABBA is at step 256 only. Steps 128 and 512 were one rep each, for bits, not speed.
- To get the old behavior back on a G18G, set `MLX_OMARCHY_NORM_APPLE_ALL_ROWS=0`.
