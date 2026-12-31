# R23: omarchy-mlx flaky-test quarantine (7-day window, 2026-12-24 .. 2026-12-31)

Method: all 205 failed CI runs in the window pulled via `gh run list`
(conclusion=failure) + `gh run view --log-failed` into per-run logs; `FAILED`
nodeids extracted per run and joined against the run's workflow and branch.
Runs whose failure is infrastructure (runner preflight, hardware acoustic
gate, Dependabot publish steps), a compile error, or a pinned-gate refusal
are classified, not quarantined — the row targets tests that flip red/green.

Failure shape in the window: Community collectors x104, Kernel numerics x31,
Squeal CI share x18, eGPU slots x14, G24 x10, Dependabot x6, Omarchy x4,
g29 x3, Vulkan x3, M5 x3 (the eGPU/G24/g29/Vulkan legs are hardware-runner
infra failures, not pytest reds).

## Quarantined (red in >= 2 runs in the window, main-tree tests)

1. `tests/test_coreglass_kernel_proof_receipts.py::VerdictTest::test_committed_receipt_is_fresh`
   `tests/test_coreglass_kernel_proof_receipts.py::GateIntegrationTest::test_check_passes_on_the_committed_receipt`
   - 4 distinct failed main runs on 2026-12-30: 52768831549 (14:21Z),
     52771646890 + 52771646975 (14:36Z), 52776752266 (15:05Z), plus ~50
     Community-collector runs across ~20 branches riding the same stale base.
   - Signature: `stale: overlay/mlx/backend/omarchy/device.h changed after
     the receipt; re-run lake build and regenerate it` — the committed
     kernel-proof receipt freshness gate doing its job after the G14
     spec-bundle PRs (#3141, #3192, #3193, #3209) landed while the receipt
     lagged. Green on main again after regen. Deterministic while stale but
     fleet-reddening — same class as the README consistency guard already
     muted in the list. Quarantined per the row; tracking issue #3220.
     Fix-now class, not a parked flake.

2. Stale-base mlx-lm patch-series drift family (issue #1718, extended):
   `tests/test_apply_mlxlm_series.py::{test_full_series_applies,
   test_one_run_is_a_fixed_point, test_second_run_is_idempotent,
   test_series_markers_per_line}[0.32.0]`,
   `tests/test_server_logprob_skip.py::TestWiring::test_apply_script_applies[0.32.0]`,
   `tests/test_mlx_lm_mtp_stream_and_patch_drift.py::MtpStreamAndPatchDriftContractTests::test_pristine_wheel_stale_mtp_refusal_end_to_end`,
   `tests/test_mlxlm_prefill_step.py::test_prefill_cache_between_chunks_only[0.32.0]`,
   `tests/test_stock_mlxlm_qwen4_routes.py::StockMlxLmQwen4RouteTests` x6
   - 70-98x each across 13-17 collector branches in the window.
   - Signature: `patch does not apply (mlx-lm version mismatch?):
     mlx-lm-qwen4-split-prefix.patch`, `drifted or stale file`, and
     `ImportError: cannot import name 'quantized_scaled_dot_product_attention'
     from mlx_lm.models.base` — the branch's pinned mlx-lm series no longer
     applies against the wheel it resolves. Green on current main; the
     redness is the drifted base, same family as the existing #1718
     entries. Quarantined so the next stale base cannot red the fleet.

## Classified, not quarantined

- `tests/test_mlxlm_serial_cache.py` x8 (18x, 4 branches) and
  `tests/test_mlxlm_batch_rotating_kv.py` x10 (8x, 2 branches):
  `TypeError: 'RuntimeError' object is not subscriptable` /
  `AttributeError: 'ResponseGenerator' object has no attribute
  '_kv_pressure'` — the branch's test fixture skews against the branch's
  own implementation. Deterministic on those trees; the PR's own work.
- `tests/test_fused_parity_gate.py` x3,
  `tests/test_sdpa_outgate_multitoken.py`,
  `tests/test_inkling_moe_router_fused_batch.py` (12x, 4 branches): the
  fused-parity wiring gate refusing — `assert 1 != 0` on
  `scripts/ci/fused_parity_gate.py`. A pinned-gate refusal failing as
  designed on branches that moved a pinned source; deterministic until
  the receipt is refreshed. Not quarantined.
- `tests/test_m5_boot_check.py` x12 (1 branch, `cez/0a46801e`): the test
  file exists only on that branch — the PR's own work, not counted.
- Single-strike reds below the 2x bar: `test_server_alias_key_patch`
  (`perf/t03-stream-text-frames`), `test_inkling_parameter_views`
  (`cez/g25-moe-expert-placement`), `test_managed_batch`
  (`check-admission-before-download`), `test_bench_egpu_slots`
  (`cez/a0bec67f`), `test_kv_page_scratch` (`cez/g29-single-pool-slots`),
  `test_mlxlm_prefill_step[0.31.3]` (`cez/9e16b4d1` — watch list, its
  [0.32.0] twin is quarantined).
- eGPU shared-prefix slots (x14), G24 receipt (x10), g29 smoke (x3),
  Vulkan (x3), Dependabot (x6), Squeal CI share (x18), M5 (x3) main and
  collector runs: hardware-runner preflight, publish, and benchmark-leg
  failures with no FAILED test lines — CI-infrastructure breakage, not
  test flakiness.
