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

(none — no test went red twice on main in the trailing 7 days as of
2026-12-05)

## Watch list

| date | test | where it failed | status |
|---|---|---|---|
| 2026-12-04 | `tests/test_assistant_http.py::VoiceChoiceRouteTests::test_set_voice_persists_and_next_status_shows_new_choice` | run 47253328045 (a community PR branch, 1 failure in 3,825 tests) | first strike; quarantined only if it goes red again by 2026-12-11 |

## Notes

- Community-PR failures whose tests live only on the PR's branch (the PR's own
  new tests) are the PR's own work and are not counted here; the list tracks
  failures that can reach the default branch.
- The 2026-12-05 branch-failure burst (the g13d-parity split-K part-rule
  mismatch, repeated 3x) was traced to that branch's own rule-vs-test
  inconsistency and fixed on the branch, not a default-branch flake.
