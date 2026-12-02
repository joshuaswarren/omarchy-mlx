# Test quarantine

A test that goes red twice inside seven days without a code cause lands
here and comes with a tracking issue. A quarantined test is skipped in
CI until its issue is resolved and the row is removed; a deterministically
red test gets fixed or reverted instead — quarantine is for flakes only.

| test | workflow | first red | second red | issue | notes |
| ---- | -------- | --------- | ---------- | ----- | ----- |

## Audit 2026-12-02 (window 2026-11-25 → 2026-12-02)

All workflows scanned at job level (collectors, omarchy-syntax,
openblas-e2e, upstream-compat, community-data, contributors,
serve-catalog-refresh). One test went red twice or more:

- `tests/test_tools_suite_reachability.py::test_every_test_function_is_reachable`
  — 43 red runs on ubuntu legs. **Not quarantined**: deterministic, not
  flaky — #1511 added four `test_dtype_sweep_*` functions to
  `tools/torch-mlx-vulkan/test_deferrals.py` without calling them from
  `__main__`. Fixed in the same commit that adds this list.
