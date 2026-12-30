# DFlash2 suffix drafting (G24)

Date: 2026-12-27

## What landed

`omarchy_mlx/dflash2_suffix.py` drafts a suffix of 3–5 tokens from a small model in one call per decode step. The target scores `[anchor] + drafts` in one forward. The matching prefix is accepted and the target's prediction at the first mismatch is the bonus token. Rejected drafts are rolled back. Emitted tokens match greedy target decode.

`dflash2_generate_step` (both mlx-lm series) calls `propose_suffix` when `suffix_model` is passed or attached with `attach_suffix_model`. Prompt-copy still wins when it has a hit. A missing `omarchy_mlx` import leaves the neural block path unchanged.

## Synthetic gate

Order-2 Markov drafter fitted on the same rule as the target (`(left * 3 + right + 1) % 64`). Prompt `[4, 9, 12]`, `k=4`, 81 tokens.

Emitted tokens are not all drafts. One prefill token, then each round emits 4 accepted drafts plus 1 bonus from the same target forward: `1 + 16 * (4 + 1) = 81`. Drafted tokens are the 4 proposals per round, not the bonus:

- 16 decode steps, each drafting 4 tokens (inside 3–5)
- 16 `propose` calls, one per step
- 64/64 draft tokens accepted (100%), pinned by `test_small_model_acceptance_is_at_least_95_percent_and_lossless`
- token-identical to plain greedy decode

A drafter that flips every 40th candidate (prompt `[4, 9, 12]`, 51 tokens, `k=4`): `1 + 10 * (4 + 1) = 51` emitted, so 40 drafts, not 48. The 40th draft misses.

- 39/40 draft tokens accepted (97.5%), pinned by the same test
- still token-identical to plain greedy decode

The drafter sees at most `SUFFIX_CONTEXT` (512) tokens. A `block_size` whose verify width is under 3 tokens stays on the neural path.

## Latency

Synthetic cost model: each target prefill or verify costs 1, independent of the window length (decode-bound forward). 31 tokens, `k=4`:

| Loop | Target forwards | Latency |
|---|---:|---:|
| Plain | 31 | 31 |
| Suffix draft | 7 | 7 |

Speedup: 31/7 = 4.43×. Six rounds draft 4 tokens and take the bonus; one prefill emits the first token.

Wall clock on the same loop, 120,000-iteration burn per target forward, CPython 3.11, five paired runs (prompt `[2, 5, 7]`, 31 tokens, `k=4`):

| Run | Plain | Suffix | Speedup |
|---:|---:|---:|---:|
| 0 | 1112.31 ms | 274.02 ms | 4.06× |
| 1 | 1118.39 ms | 256.99 ms | 4.35× |
| 2 | 1090.89 ms | 264.91 ms | 4.12× |
| 3 | 1082.08 ms | 259.49 ms | 4.17× |
| 4 | 1106.28 ms | 261.21 ms | 4.24× |

Minimum 4.06×, median 4.17×. Plain used 31 target forwards; suffix drafting used 7. Each of those runs drafted 4 tokens on all 6 steps (24/24 accepted).

`python3 -m pytest tests/test_dflash2_suffix.py tests/test_inkling2_dflash2_patch.py tests/test_w192_dflash2_warpgrid.py`: 29 passed. The wall-clock test requires every paired repeat above 2×.
