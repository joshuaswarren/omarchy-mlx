# Receipt: batched stochastic verify wired into live omlx spec decode (#12667)

Branch: wG1/12667-batch-verify-wire
Patch: packaging/omlx-linux/patches/0014-omlx-batch-stochastic-verify.patch
Backport: jundot/omlx#6203 (upstream f6f8c5190) onto pinned engine c0b1056b4.

## What was wired

Upstream's batched sampled draft verification, backported semantically:
- `omlx/utils/sampling.py`: `fused_topk_logprobs` + `top_k_indices_wide`
  (plain-MLX path; the pin has no Metal top-k kernel — identical output
  contract).
- `batch_generator.py`: `_sparse_support`, `_verify_on_support`,
  `_verify_on_support_batch`, `_verify_stochastic_batch`; signature of
  `_stochastic_verify_tokens_sparse` extended with `normalize`/`limit`
  (upstream #5883 prerequisite folded in).
- `fused_batch.py`: the all-stochastic shared-verify branch routes through
  `bg._verify_stochastic_batch` — the live `_advance_group` path.
- `tests/test_sampling.py`: upstream's 7 verify-batch tests; foreign-feature
  tests requiring absent pin helpers (shared sampler #4376, logprobs API
  #4859, logit_bias #6285, no-repeat-ngram) dropped.

## Live verification (Mac Studio M1 Ultra, mlx venv)

Gate: `PYTHONPATH=. pytest tests/test_sampling.py -k 'batched or fused_topk
or nucleus_support or stochastic_verify'`

Result: **7/7 passed on Apple GPU AND Linux CPU** (mlx-cpu 0.32.5 venv on
CT 230) — includes `test_batched_sparse_support_matches_per_row_mixed_params`
and `test_batched_nucleus_support_matches_per_row_and_flags_inexact_row`
(batched-vs-per-row contract).

Review fixes folded in (w71 CHANGES): `can_batch_predraft`/`_predraft_rows`/
`batch_predrafted`/`drafter.discard_predraft` dropped from fused_batch.py
(upstream's DFlash predraft machinery is absent on the pin; ruff --select
F821 clean on the patched tree); the sparse-support test now asserts
tie-interchangeable member selection instead of argpartition order
(bf16 tie-order is backend-dependent; logp rows stay exact).

## Matched ABBA (seeded logits, B rows x K+1 pos x 248320 vocab bf16, 40
rounds each arm; per-row = `_verify_stochastic` serial loop, batched =
`_verify_stochastic_batch`)

| B | per-row ms | batched ms | speedup |
|---|-----------|------------|---------|
| 2 | 4.136 | 3.139 | 1.32x |
| 4 | 6.391 | 3.594 | 1.78x |
| 8 | 12.532 | 4.845 | 2.59x |

Speedup scales with batch exactly as upstream reported (verify calc 34-44%
at 2 req, 68-80% at 8 req upstream; ours measures the full packet assembly
path on identical inputs).

Receipt host: macstudio, venv ~/scratch/wG1/venv, worktree
~/scratch/wG1/omlx-c0b @ c0b1056b4 + 0014 patch.
