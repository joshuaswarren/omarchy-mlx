# 2027-01-01 — G27: hardware-aware auto-sizing for 16 GB hosts (zero-OOM KV budget)

Software change and its checks. No hardware result is claimed: nothing ran
on a 16 GB machine in this session and no model was loaded.

## Existing work checked first

- #3062 (`receipts/2026-12-28-g27-hybrid-offload-kv-budget.md`), merged: the
  discrete-GPU KV cap in `serve/mlx_omarchy_serve/vram_kv.py`. It answers for
  the VRAM heap only.
- #980 (`receipts/2026-11-26-qwen35-4b-8192-16gb/`), merged: the 16 GB M1 run
  whose `MemAvailable` baseline is reused below.
- No PR (open or merged) and no `origin` branch carried a RAM-side tier rule:
  `gh pr list --search "G27 in:title,body"` returns #3062 and #3137; the only
  `origin` branches matching G27 or 16 GB are `g27-hybrid-offload-kv-budget`
  and `w88/compact-8192-16gb`, both merged.

## What changed

- **`serve/mlx_omarchy_serve/autosize.py`** (new). `select_tier(entries,
  memory_bytes)` returns the largest model tier with a candidate whose
  `budget.entry_estimate` at the minimum context (4096 tokens, or the
  entry's own lower limit) fits the host's memory minus the 2 GiB safety
  reserve. A tier is a memory class of the checkpoint by weights bytes:
  compact up to 4 GiB, standard up to 8 GiB, large up to 16 GiB, extended
  above. Only a known `kv_bytes_per_token` is eligible: an unknown rate is
  budgeted as a flat guess elsewhere and is never named zero-OOM here. The
  result carries the context cap the budget allows, bounded by the catalog
  schema ceiling for an entry that declares no limit. It does not pick a
  model to serve; qualification and the `recommended` flags still decide
  that.
- **`budget.py`**: `max_fitting_context()` is the fit table's context search
  moved here unchanged, including main's measured context-tier step (a tier
  whose measured worker peak exceeds the budget is skipped whole). The fit
  table keeps a private alias, so its export is unchanged.
- **`__main__.py`**: `recommend` prints one read-only `auto-size:` line for
  the live host. No pick changes. On a host with no `/proc/meminfo` (macOS)
  or an unparsable one the line says it was skipped and nothing else
  changes. The first cut caught only `BudgetError` and would have raised
  `FileNotFoundError` out of `recommend` on macOS; found before merge by
  probing the missing-file case, pinned by a test.
- **`install.sh`**: ships `autosize.py` (the per-file list the contract test
  compares against the directory).
- Tests: `tests/test_serve_autosize.py` (new, 20 tests), three `recommend`
  tests in `tests/test_serve_cli.py`, one member in
  `tests/test_install_sh_contract.py`. Docs: one paragraph in
  `docs/serve.md` under "Memory and context".

## Review

An independent read-only review of the first commit found no blocking
issue and reproduced the 16 GiB numbers. Its follow-ups:

- applied: an entry with no declared context limit reported a 4096-token
  cap (the admission default). It now reports the cap the budget allows,
  bounded by the catalog schema ceiling (156,842 on the 9B-shaped fixture).
- applied as wording only: the catalog floor (`min_mem_gib`) is held
  against the same memory figure `pick_recommended` holds it against
  (live `MemAvailable` on a host). The review suggested `MemTotal`; one
  semantic in two places was worth more than the cleaner label, so the
  behavior stays and the docstring now says so.
- declined: the moved search's comment was called stale. The recheck it
  describes is the outer loop's next pass; the comment now names it.
- found here before the review, on the macOS-parity track: the first cut
  raised `FileNotFoundError` out of `recommend` on a host without
  `/proc/meminfo` (see the `__main__.py` bullet above).

Rebased onto `origin/main` `3332ae170` (the worktree base `0921bd2c1` was
132 commits behind, and main had already added `budget.entry_estimate` and
the measured-tier search; this change reuses both rather than duplicating
them).

## The 16 GiB profile on the bundled catalog (generated_at 2026-12-25T04:45:57Z)

| memory | budgetable | tier | entry | at 4096 tokens | context cap |
|---|---|---|---|---|---|
| 16 GiB (nominal) | 14.00 GiB | large | bonsai-2-27b-mlx-2bit, 8.01 GiB weights | 10.26 GiB | 65,430 |
| 11.46 GiB (the 16 GB M1's measured baseline) | 9.46 GiB | standard | qwen3.5-9b-mlx-4bit, 5.54 GiB weights | 7.72 GiB | 14,292 |

- `qwen3.8-27b-4bit` (14.95 GiB weights, large) fits at no context on
  14 GiB: weights plus the 1 GiB workspace floor already exceed the budget.
  Its catalog floor (`min_mem_gib` 19) is not what refuses it.
- bonsai's 10.26 GiB carries no prefill scratch: the entry routes to the
  module backend, which launches no mlx-lm prefill chunk. The same weights
  as an mlx-lm entry estimate at 10.93 GiB (pinned in the fixture tests).
- The 9B's cap of 14,292 tokens at the measured baseline clears the
  8192-token context qualified for that host in #980.
- Both 16 GB rows have no measured worker peak in the catalog, so main's
  peak rule does not move them. Where peaks exist they bind: an 8 GiB host
  (6 GiB budgetable) lands on `qwen3-4b-instruct-2507-4bit` with a 4,096
  cap, because that entry's measured peak above 4096 tokens is 18.1 GB.

## Commands and results (this session, rebased tree `origin/main` + this change)

```
$ python3 -m pytest -q tests/test_serve_autosize.py tests/test_serve_cli.py \
    tests/test_serve_export_fit_table.py tests/test_serve_export_fit_table_bounds.py \
    tests/test_vram_kv_budget.py tests/test_serve_budget.py tests/test_install_sh_contract.py \
    tests/test_trained_horizon.py tests/test_serve_bootstrap.py \
    tests/test_serve_catalog_refresh.py tests/test_serve_catalog.py
512 passed, 1 xfailed, 364 subtests passed in 45.67s

$ python3 -m pytest -q tests/test_serve_autosize.py
20 passed in 0.14s

$ PYTHONPATH=serve python3 -m mlx_omarchy_serve.export_fit_table -o fit.json   # vs origin/main's export
e9a39ec25c912ea42e6a5a97b53cdd1605d7dd83f4829993b4fc8ed75c8bd8df  both, 32556 bytes: byte-identical

$ PYTHONPATH=serve python3 -m mlx_omarchy_serve recommend --offline --kind chat | tail -2
auto-size: 17.78 GiB memory, 15.78 GiB budgetable -> tier large (weights <= 16 GiB): bonsai-2-27b-mlx-2bit fits from 4096 tokens (10.26 GiB); zero-OOM context cap 94660 tokens [not recommended]
pick: none — no entry passes the auto-serve gate; name a target explicitly to serve something unqualified
```

$ python3 -m pytest -q <every tests/*.py that imports mlx_omarchy_serve or reads
    install.sh: git grep -l -E "mlx_omarchy_serve|install\.sh|export_fit_table|autosize">   # 61 files
41 failed, 1732 passed, 71 skipped, 3 xfailed, 18 xpassed, 1256 subtests passed in 404.12s

The `recommend` line above is from this session's build host (`worker-j1`),
not a 16 GB machine; its budgetable figure moves with live `MemAvailable`.
The pick line is the same as before the change.

The 41 failures are pre-existing in this environment, not from this change.
How that was established: a first run of the same 61 files failed 34 test
ids plus 8 subtests (of three `BoundedManagedLogTests` functions).
Re-running exactly those 34 ids on a pristine `origin/main` `3332ae170`
checkout failed the same 34; nothing passes on main and fails here. The
final run on this tree failed 33 ids plus the same 8 subtests, all inside
that set. 32 of the 33 are in `tests/test_assistant_pairs.py`, all reading
`PairError: qwen3-4b-instruct-2507-4bit: no complete local snapshot and
downloads are disabled (offline mode)`; the last is `test_mlxlm_managed.py`
through the same path. The one id that failed on the first run and passed
on the final run
(`test_mlx_dist_alias_bounds.py::PipedInlineStamperBoundsTests::test_bash_stamp_mlx_alias_empty_root_happy_stale_and_adversarial`)
failed while another full test run shared this host's CPU and passed on the
final run, with no other change near it; the cause was not investigated.

Mutation checks (copies of the tree under `/tmp`, the worktree untouched):

| mutation | `tests/test_serve_autosize.py` |
|---|---|
| smallest tier wins instead of the largest | 6 failed, 13 passed |
| unknown KV rate admitted to the zero-OOM claim | 1 failed, 18 passed |

## Not verified here

- No 16 GB machine was run. The two 16 GB rows are the budget's estimate
  (workspace is an unmeasured 25%-of-weights or 1 GiB floor), not a measured
  peak. In particular `bonsai-2-27b-mlx-2bit` at 16 GiB is an estimate only:
  the catalog holds no 16 GB measurement of that entry.
- Not run on macOS. The missing-`/proc/meminfo` path is covered by a test
  that raises `FileNotFoundError`, not by a macOS run.
- Pre-existing and left alone: with an entry that passes the auto-serve
  gate, `recommend` calls `budget.admit`, which reads `/proc/meminfo`
  unguarded, so it raises on a host without one. That is `origin/main`
  behavior before this change (it is reached before the `auto-size:` line)
  and is not changed here.
- The installer was exercised through its contract tests and the bootstrap
  suite, not by a user-style install on a fresh machine.
- `pytest tests` as a whole does not complete on this build host: four
  modules fail to collect for missing optional dependencies
  (`google.protobuf` in `tests/coreml/test_fp16_activations.py`,
  `test_mil_numpy.py`, `test_pinned_component.py`; `huggingface_hub` in
  `tests/test_omarchy_drafter.py`). None is touched by this change.
