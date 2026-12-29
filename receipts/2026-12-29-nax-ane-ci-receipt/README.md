# MLX/NAX + ANE decode/prefill receipt in CI: assembler, gate and the self-test receipt

Date: 2026-12-29 (UTC).

A CI job now produces one JSON receipt with decode tok/s and prefill tok/s
for both execution paths (MLX/NAX on the M5 Max GPU, ANE on an M1/M2-family
host), and a gate fails the job when the receipt is missing or when the ANE
path is not flagged default-enabled. This directory carries the tooling's
own verification on a runner with no Apple hardware and no `mlx`, plus the
synthetic receipt that verification assembles. No hardware leg has run.

- Branch `cez/4d1ded52`, on top of `cez/8d284b16` (the harness commit
  `b7b85655274820d9c5f9a2a6cbf452a9c4c2b35b` and its receipt
  `receipts/2026-12-27-m5-max-nax-decode-prefill/`).
- Runner: an x86_64 Linux development box, Python 3.11, PyYAML for the
  workflow test. Provenance line beside every number below:
  `provenance: mlx-omarchy None mx=None verified=no-mlx harness=03fff764f-dirty files=unresolved`.

## Files

| path | role |
|---|---|
| `scripts/ci/nax_ane_receipt.py` | `leg` (self-hosted runner: run one path, write the leg artifact), `assemble` (hosted: fold two legs into the receipt), `gate` (hosted: the verdict), `--self-test`, `--negative-controls`. Stdlib only; `mlx` is imported only by the harness subprocess. |
| `tests/test_nax_ane_receipt.py` | 40 tests: the rate rule, the ANE flag as a function of its facts, the assembler's refusals, the gate's exit codes in-process and through the real CLI, the leg's host/model facts, the workflow's job graph. |
| `.github/workflows/nax-ane-bench.yml` | `receipt gate tests` (hosted, every PR/push touching the tooling), `MLX/NAX leg` and `ANE leg` (self-hosted, dispatch only), `receipt + gate` (hosted, `if: always()`). |
| `self_test_receipt.json` | `data_kind: synthetic_self_test`. Built by the real `assemble` from two synthetic legs. The production gate refuses it (exit 3). |
| `self_test.log` | The verification transcript on this runner. |

## The receipt

```json
{"schema": "omarchy-mlx/nax-ane-decode-prefill-receipt.v1",
 "data_kind": "hardware",
 "source_commit": "<sha or [sha, sha]>",
 "paths": {
   "mlx_nax": {"ran": true, "decode_tok_s": 47.31, "prefill_tok_s": 200.44,
               "nax_verified": true, "default_enabled": true,
               "provenance": "provenance: ... verified=match ...",
               "rows": [ ...one harness row per context... ],
               "host": {...}, "command": [...], "env_knobs": {...}},
   "ane":     {"ran": true, "decode_tok_s": ..., "prefill_tok_s": ...,
               "default_enabled": false,
               "default_enabled_basis": ["placed_env=unset", "ane_smoke='match'",
                                         "ane_busy_ns_delta=0"],
               "facts": {"placed_env": null, "ane_smoke": "match",
                         "ane_busy_ns_delta": 0},
               "ane": { ...the smoke answer, busy_ns before/after, stats path... },
               "rows": [...], ...}}}
```

Headline rates are the median over a leg's rows; every row keeps its
context, prompt-token count, ids digest, dispatch counts and load average.
The workflow pins one context per run, so each headline is one measurement.
Hosts are placeholders (`mlx_nax-runner`, `ane-runner`): chip class, kernel
release and machine only, never a hostname. The model is a public label
(`org/name` plus snapshot revision from a hub cache layout, or the
`--model-label`); the recorded command carries `<model>` in place of the
path.

## The gate

| exit | meaning |
|---:|---|
| 0 | complete: both paths ran, each rate is a positive finite number, the MLX/NAX path is NAX-verified, every provenance line is `verified=match`, the ANE path is flagged default-enabled and the flag is substantiated. |
| 2 | receipt missing or unreadable. |
| 3 | malformed: wrong schema, a path that produced no accepted measurement (leg artifact missing, nonzero harness exit, a row whose rate is not a positive finite number), a missing / null / bool / non-finite / non-positive rate, an unverified MLX/NAX path, a provenance line that is not `verified=match`, or a synthetic receipt without `--allow-synthetic`. |
| 4 | the ANE path is not flagged default-enabled, or the flag is true without its facts. |

A bool is not a number here (`True` is refused as a rate), a string never
is, and the assembler writes with `allow_nan=False`, so a NaN cannot enter a
receipt; a row carrying one refuses its whole path by row name instead.

## The ANE default-enabled flag

`paths.ane.default_enabled` is recomputed from three facts, on the leg and
again in the gate, so a hand-set `true` fails with 4:

1. `placed_env` — `MLX_OMARCHY_PLACED` was unset in the leg's environment,
   so the runtime's own default placement was in force. The workflow never
   sets it; a test holds that.
2. `ane_smoke` — `tools/ane_smoke.py` answered `match`: node present,
   driver bound, packaged program bit-exact.
3. `ane_busy_ns_delta` — the driver's
   `/sys/class/accel/accelN/device/ane_stats` `busy_ns` rose across the
   measurement window. The window opens after the smoke (the smoke runs the
   device, and its own work must stay out of the delta) and closes after the
   harness. The counter is host-global: a positive delta proves the Neural
   Engine executed during the window, not that the measured process
   submitted. Every row carries the load average beside it so a reader can
   judge attribution.

On today's tree the LLM evaluator places no graph region on the ANE, so an
honest ANE leg on a quiet host reads `ane_busy_ns_delta: 0`, the flag is
false, and the gate exits 4. That is the tripwire the goal asks for; the
job turns green when the ANE path is default-enabled for decode/prefill with
the facts to show it. Until then every dispatch leaves the receipt artifact
(`nax-ane-receipt`, 90 days) as the record.

## The workflow

- `receipt gate tests` — `ubuntu-24.04` and `macos-15`: the self-test, the
  negative controls through the real CLI, and the unit tests. This is where
  the failure semantics are proven; the hardware jobs add no surprises.
- `MLX/NAX leg` — `[self-hosted, linux, arm64, omarchy-nax]`: an M5 Max.
  `leg --path mlx_nax` adds `--require-nax`; the harness keeps its own
  `Apple M5 Max` device pin. The leg artifact uploads on failure too.
- `ANE leg` — `[self-hosted, linux, arm64, omarchy-ane]`: an M1/M2-family
  host with the omarchy-ane driver bound. `leg --path ane` turns the device
  pin off (no NAX kernels exist there) and records the three facts.
- `receipt + gate` — `needs` both legs, every step after checkout
  `if: always()`. Downloads both artifacts (`continue-on-error`: a leg that
  never ran leaves no artifact, and that is a receipt which says so), assembles,
  uploads, gates. The gate is the last step and cannot be skipped.

Inputs reach the shell through `env:` only; a test holds that no `run:`
interpolates `${{ inputs.`. `concurrency.cancel-in-progress` is false: a
benchmark leg is never cancelled midway. Runners need the omarchy-mlx venv,
the model already in the hub cache (`HF_HUB_OFFLINE=1` is pinned), and a
quiet GPU for the NAX leg.

## Verified on this runner

From `self_test.log`:

```
python3 scripts/ci/nax_ane_receipt.py --self-test            51 checks passed, rc=0
python3 scripts/ci/nax_ane_receipt.py --negative-controls    13/13 cases as documented, rc=0
python3 scripts/bench_nax_decode_prefill.py --self-test      ok (incl. --require-device fails closed)
python3 -m unittest tests.test_nax_ane_receipt tests.test_bench_nax_decode_prefill   Ran 58 tests, OK
python3 -m pytest -q tests/test_nax_ane_receipt.py tests/test_bench_nax_decode_prefill.py   58 passed
bash -n bench/macos/m5-macos-baseline.sh                     rc=0
gate --receipt self_test_receipt.json                        rc=3 (synthetic refused)
gate --allow-synthetic --receipt self_test_receipt.json      rc=0
gate --receipt <absent>                                      rc=2 (receipt missing)
```

On GitHub, from the pull request event (run 52536680569): `receipt gate tests
(ubuntu-24.04)` and `receipt gate tests (macos-15)` both `success`; the three
hardware jobs `skipped` as designed. The push also ran the Community
collectors suite (run 52531422114, all four legs `success`; the Linux leg's
full `pytest tests -q`: 5596 passed).

## Review findings fixed (Kilo Code Review, PR #3119)

Two warnings, both in the harness files this branch carries from
`cez/8d284b16`:

1. `scripts/bench_nax_decode_prefill.py` skipped `--require-device` whenever
   no device name could be read, emitting rows with `"device": "unknown"`
   under a pin nobody had checked — and making the macOS baseline's
   `"Apple M5 Max"` pin a no-op. `--require-device` now fails closed: an
   unread device refuses with exit 3 (`device_requirement_refusal`), and off
   Linux the device name is read from Metal in a child process so the pin is
   enforced there too. `--require-device ''` still disables the check (the
   CI ANE leg uses that).
2. `bench/macos/m5-macos-baseline.sh` masked the harness exit with
   `|| true`, so a partial replicate run still produced a "successful"
   `m5-macos-result.json`. Each replicate's pipeline status is now recorded
   under `pipefail` (`|| rc=$?` into `out/m5-macos-rep.rc`), the summary
   writes `harness_rc` and `reps_wanted` into the JSON, and exits 1 with
   `harness_exit_nonzero_rep<i>` or `ctx<ctx>_reps_short` after writing it.
   The harness pin is now a content pin (sha256 of the harness) served from
   `main`; the Linux reference digests are greedy token ids and do not depend
   on the harness bookkeeping.

Tests: `DevicePinTests` and `M5BaselineSummaryTests` (the summary heredoc
run as code against fixtures: complete run 0; nonzero exit, short reps and
digest mismatch each flag and exit 1; the content pin equals the harness in
the tree).

The negative controls plant, one per case: a complete receipt (0), the
missing receipt (2), truncated JSON (3), the synthetic receipt in production
mode (3), a null decode rate (3), a NaN prefill rate (3), a bool rate (3),
a path that did not run (3), the ANE flag false (4), the flag true with no
facts (4), with a zero busy delta (4), with `placed_env` set (4), and with
the smoke answering absent (4).

The self-test and the tests found three defects before any commit: a leg
row carrying NaN crashed the assembler instead of refusing the path; the
hub-cache model label read `snapshots` as the repository; and the busy_ns
baseline was first sampled before the smoke, which would have counted the
smoke's own ANE work as evidence.

## Not done here

The hardware legs. They need a self-hosted runner registered with each
label, a pre-registered notebook entry, and a `workflow_dispatch` run; the
first receipt from them is the point where the gate's verdict on today's
tree (exit 4) becomes a measured fact instead of the design's consequence.

`SHA256SUMS` covers every file in this directory.
