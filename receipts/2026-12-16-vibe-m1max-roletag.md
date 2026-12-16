# M1 Max (G13C): O(1) role-tag `fusion_check` — 0-ULP parity, +0.95% median end-to-end (below the +1.5% gate), host tape-walk delta not resolvable on this GPU-bound host

Date: 2026-12-16. Host: 16-inch Apple M1 Max (G13C C0) lab laptop, built-in GPU
only (Borealis Vulkan device `Apple M1 Max (G13C C0)`; the PCIe eGPUs on the
same host were not touched). Kernel `7.3.0-6-2-egpu-ARCH` (aarch64), Mesa
`mesa-aurora 1:26.3.0_devel.20261201` — Borealis driver `26.3.1 (109064193)`,
`driverInfo Mesa 26.3.1-arch1.3`. Model: `Qwen3.8-9B-mlx-4Bit` (local dir),
`config.json` sha256 `96eb65adc3846c87e175e2ad3bc97dea4337fc31dc8a6ad5aea6e5ee3d6d509b`.

Candidate: role-tag patch (commit `ff977ca` in the validation worktree,
`overlay/mlx/backend/omarchy/fused_chain.cpp` + `tape_index.h` only —
replaces the `role_members` presence index with a min-wins `role_tag`
index so each role-bearing tape node probes exactly 1 table instead of up to
53; `MLX_OMARCHY_ROLE_PREFILTER=0` restores the full walk via
`kRoleTagAny`). Base: `origin/main` `a6cc4f06b1`.

## Builds and provenance

Diag wheels built on the host with
`MLX_OMARCHY_WHOLE_BUNDLE_DIR=~/w7w-bundle ./scripts/build-wheel.sh --diagnostics`:

| arm | commit | wheel version stamp |
|---|---|---|
| A (base) | `a6cc4f06b1` | `0.32.4.dev202612161609+diag.a6cc4f0` |
| B (role-tag) | `ff977ca` | `0.32.4.dev202612161617+diag.ff977ca` |

Stamps equal the commits each arm was meant to be and differ (A/B rule).
Per-leg `bench_decode.py --wheel` hash-compare and `mlx_provenance.py`
`version_match: true` in both venvs; `bench_decode.py --self-test` OK.

## Gates (patched tree, jw16)

- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `pytest tests/`: 4044 passed, 46 failed — all 46 are pre-existing serve-lane
  failures, reproduced identically on pristine `origin/main`
  (`tests/test_assistant_pairs.py`: 40 failed on base too). Patch-relevant
  `tests/test_fused_parity_gate.py tests/test_defer_tokens_guard.py`: 30 passed.
- llvmpipe/lavapipe ctest (`VK_ICD_FILENAMES=lvp_icd.json
  MLX_OMARCHY_ALLOW_NON_APPLE=1 ctest --test-dir .work/mlx/build-omarchy
  --parallel 2`): 94% passed, 109/1858 failed. All failures are lavapipe
  device-limit artifacts (`maxStorageBufferRange` 128 MiB throws,
  `subgroup_size 4` vs required 32). The decisive suite
  `omarchy_fused_chain_tests` was rerun on pristine base under identical
  conditions: base 81/150 cases passed (11 assertion failures), patched
  84/150 (same 11 assertion failures, same error classes — the differing
  kernel names are just which random case hit the 128 MiB limit first).
  No patch-induced failure.
- `proofs/verify_pin.py`: flags `fused_chain.cpp` only — expected; the pin
  update belongs to a code PR, this PR is receipts-only.

## Matched 12-leg interleaved ABBA (A B B A x3), 64 tok/leg, greedy

`scripts/bench_decode.py --model ~/models/Qwen3.8-9B-mlx-4Bit --raw-prompt
--prompt "The capital of France is" --tokens 64 --temp 0 --seed 0 --wheel <arm wheel>`
with `MLX_DISABLE_COMPILE=1 MLX_OMARCHY_DEFER_TOKENS=0 HK_SYSMEM=28000000000`,
each leg under `flock /tmp/m1-gpu.lock` on the built-in G13C GPU.

| leg | arm | tok/s | leg | arm | tok/s |
|---|---|---|---|---|---|
| 1 | A | 57.94 | 7 | B | 56.33 |
| 2 | B | 58.57 | 8 | A | 55.84 |
| 3 | B | 56.48 | 9 | A | 55.06 |
| 4 | A | 56.97 | 10 | B | 56.78 |
| 5 | A | 55.90 | 11 | B | 55.81 |
| 6 | B | 56.06 | 12 | A | 55.67 |

Median A 55.87 -> B 56.40 tok/s = **+0.95%**; paired-leg median **+0.59%**
(paired deltas +3.13, +0.24, +0.88, +0.29, -0.86, +1.08%). All 12 legs plus
all profiling legs share `ids_sha256_16 fdd18bb8763289e5` — **0-ULP bit-exact**,
including the `MLX_OMARCHY_ROLE_PREFILTER=0` kill-switch arm.

## Host `fusion_check` profile (MLX_OMARCHY_STEP_TIMELINE, 64-tok runs)

Summary totals include one large prefill step; ring-tail event sums cover the
decode tail. Two runs per arm; the shared lab host (load ~11 from unrelated
lanes, no GPU contention) makes host times noisy run to run:

| run | arm | fusion_check total (summary) | ring-tail event sum |
|---|---|---|---|
| 1 | A | 297.05 ms (mean 3.15 us/call) | 117.93 ms |
| 1 | B | 298.59 ms (mean 3.17 us/call) | 104.35 ms |
| 1 | B0 (prefilter=0) | 386.79 ms (mean 4.11 us/call) | 147.27 ms |
| 2 | A | 167.92 ms (mean 1.78 us/call) | 51.47 ms |
| 2 | B | 201.24 ms (mean 2.14 us/call) | 76.41 ms |

The kill-switch arm is consistently ~+30% over base, confirming the tag gate
removes the multi-table walk when enabled. The default-on B-vs-A host delta
is not statistically resolvable on this host (run 1: +0.5% summary,
-11% ring-tail; run 2: +20% summary, +48% ring-tail — noise-dominated).

## Verdict

0-ULP parity everywhere; end-to-end median +0.95% on the M1 Max, below the
+1.5% shipping gate. Consistent with the 2026-12-06 G13C audit: decode on this
chip is GPU-bound (~17.6 ms/tok, ~56 tok/s), so a host tape-walk reduction does
not reach wall-clock here — the lever matters on host-bound targets (RX 9070
receipt: fusion_check ~0.40 ms/tok of a 14.3 ms/tok serial critical path).
Receipts-only PR; the code stays staged at `ff977ca` in the validation
worktree for a host-bound re-run.
