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
| 2026-12-04 | `tests/test_assistant_http.py::VoiceChoiceRouteTests::test_set_voice_persists_and_next_status_shows_new_choice` | run 47253328045, main commit `6a7fe87fef`, 1 failure | first strike; quarantined only if it goes red again by 2026-12-11 |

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
