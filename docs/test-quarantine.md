# Test quarantine list

Policy (the CI lane's R23 row): any **verified flaky** test — the same commit
passing and failing on rerun, or an infra/timing failure reproducible without
a code change — that goes red **twice within 7 days** on this repository's
default branch is quarantined: it is listed here, an issue tracks its root
cause, and the test is skipped or excluded from the default CI invocation
until the cause is fixed.

**Deterministic correctness regressions are never quarantined and never
leave the required gates.** A test failing deterministically on the same code
is a correctness regression: it stays blocking in CI until the change that
broke it is reverted or fixed (this policy does not remove a failing workload
to make a gate pass).

## Quarantined

(none — sweep of main failures from 2026-11-30 through 2026-12-07 found no
verified flake. Community collectors on main is green at `2f08f3866d`,
run 47836519971.)

## Watch list

| date | test | where it failed | status |
|---|---|---|---|
| 2026-12-04 | `tests/test_assistant_http.py::VoiceChoiceRouteTests::test_set_voice_persists_and_next_status_shows_new_choice` | run 47253328045, main commit `6a7fe87fef`, 1 failure | expired — no second strike by 2026-12-11 or in the 2026-12-15 → 12-22 sweep |
| 2026-12-21 | fused-parity `experts-conv-res-fold` doctest (native gate, 16 assertions) | run 50882625141, main commit `5607e38f`, 1 failure | first strike; quarantined only if it goes red again by 2026-12-28 |

## Notes

- Community-PR failures whose tests live only on the PR's branch (the PR's own
  new tests) are the PR's own work and are not counted here; the list tracks
  failures that can reach the default branch.
- The 2026-12-05 branch-failure burst (the g13d-parity split-K part-rule
  mismatch, repeated 3x) was traced to that branch's own rule-vs-test
  inconsistency and fixed on the branch, not a default-branch flake.
- `tests/test_tools_suite_reachability.py::TestToolsSuiteReachability::test_every_test_function_is_reachable`
  failed on 8 main commits on 2026-12-02 (runs 46870375623 through 46874660410).
  Each commit failed once. Later main runs are green. That is a fixed
  regression, not a flake, so it is not quarantined.
- The syntax gate failed on two main commits the same day (runs 46934978016
  and 46935576788). That job is not a test, so it is not on this list.
- Sweep 2026-12-15 → 2026-12-22 (issue #2717): no new quarantines.
  `test_pristine_wheel_stale_mtp_refusal_end_to_end` and
  `test_prefill_cache_between_chunks_only[0.31.3]/[0.32.0]` were red on
  exactly two consecutive main commits `3ed90edc` + `31bc7c92` on
  2026-12-19 (runs 50503084620, 50507693695) and green at `2432141498`
  the same evening — a deterministic regression fixed the same day, not
  a flake, so it is not quarantined. The
  `test_malformed_content_length_is_refused` SUBFAILEDs on PR-branch
  reruns that week were the already-known runner CPython-3.14.11 skew
  on trees predating the #2520 fix (merged 2026-12-17), not a
  same-tree flake. Attempt-1 logs for runs 50644598154 and 50974689631
  were unavailable; recorded as a limitation, not a clean sweep.
