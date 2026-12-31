# Ops triage 2026-12-31: PRs #3135, #3004, #3003, #3002, #3001

Verified against GitHub state and local measurement on 2026-12-31 08:15-09:40Z
(`gh` CLI, origin refs at joshuaswarren/omarchy-mlx).

## Report claims vs verified state

| Report claim | Verified state |
| --- | --- |
| #3135 waiting for review 24.1h (SLA 12h) | Open, created 2026-12-30T00:42:43Z (~31.7h at check); `reviewDecision` empty, no reviews of any kind. Age exceeds the 12h SLA; the 24.1h figure does not match the creation time. |
| #3004 merge conflicts | FALSE at check time: GitHub `mergeable=MERGEABLE`; the conflict flagged 2026-12-30 was resolved by the 08:08-08:12Z rebase sweep (head re-pushed). Checks green or pending, 0 failing at 09:40Z. |
| #3003 merge conflicts | FALSE: `mergeable=MERGEABLE` post-rebase; 0 failing checks at 09:40Z. |
| #3002 merge conflicts | FALSE: `mergeable=MERGEABLE` post-rebase; but Kilo Code Review FAILS on head 015c2a94e (see below). |
| #3002 waiting for review 99.5h | No reviews since creation 2026-12-26T21:18:36Z (~111h). The 99.5h figure does not reconcile with the creation time. |
| #3001 merge conflicts | FALSE: `mergeable=MERGEABLE`; the rebase comment on the PR records the resolution ("took main's versions of the two stale-base files; memoize commits content-identical"). |
| #3001 failing CI (Kilo Code Review) 29.5h | Stale: Kilo Code Review PASSES on the current head (1m36s, run at 08:08Z); remaining checks green or pending, 0 failing at 09:40Z. |
| #3001 waiting for review 99.5h | No reviews since creation 2026-12-26T21:18:35Z (~111h). |

All five PRs have zero human reviews at any point in their history; the four
2026-12-26 PRs are ~111h old. The report's per-PR hour figures (24.1h, 99.5h)
do not reconcile with creation times or with each other; the qualitative
"unreviewed beyond SLA" reading holds for all five.

## #3135 root cause and remediation (the one actionable red)

- `coreglass-spec-gate` failed on head 04e56e899 (run 52929156584, job
  163867455549): the sidecar pinned `source_sha256 233e80ff`, which matches no
  shader in the post-rebase tree. Cause: the 08:12Z rebase resolved an add/add
  conflict on `sdpa_decode_split_q8_ms_p1.comp.spec-evidence.json` by keeping
  the pre-rebase pin (stated in the rebase comment on the PR).
- Measured on the M1 Max leg (Apple M1 Max G13C C0, subgroup 32, Borealis
  driver 109060195, device forced with `MESA_VK_DEVICE_SELECT=10005:6001`,
  every submit under `flock /tmp/m1-gpu.lock`):
  - `tests/test_sdpa_split_affine_bits.sh`: 75/75 PARITY on Apple (twice,
    exit 0) and 75/75 on an Intel Arc Pro B60 as a cross-check.
  - Q4/Q8 observation-config A/B: PARITY; candidate-vs-candidate PARITY x5;
    P1 output dumps hash-identical between baseline and candidate
    (Q4 `53d75d12…`, Q8 `d8699c14…`).
  - Provenance chain: observation-config P1 outputs byte-identical across
    1e9b26f1 / e1f21dae1 / 04e56e899; `sdpa_decode_split_ms_p2.comp`
    byte-identical (`f249d65b…`) since the 2026-12-29 measurement, so the
    recorded arrays are the measured values for the current head.
  - Two early MISMATCH readings were fixture error (baseline SPV compiled with
    `-DSPLIT_BITS=4` against a candidate compiled with `-DSPLIT_BITS=8`);
    same-flag runs pass everywhere.
- Fix: `7db9a41e0` re-pins `source_sha256` 233e80ff → 81119c32 and adds
  `receipts/2026-12-31-sdpa-affine-sg32-evidence-refresh.json`; no shader
  bytes change. `coreglass-spec-gate` green (run 52933681055, pass 19s).
  PR comment: issuecomment-8249223130.
- Fleet notebook entry with artifacts and SHA256SUMS:
  `apple-silicon-lab/entries/squawk/20261231T084500Z-worker-j11-pr3135-sdpa-p1-evidence.md`.

## Finding the report missed

- #3002 (qwen4_exp GDN): Kilo Code Review FAILS on head 015c2a94e (18m47s,
  comment 08:41Z). The review's verdict: patch logic in good order, patch
  script idempotent on mlx-lm 0.32.0 and 0.31.3, 3 unit tests pass, but the
  PR's exact-greedy claim is not backed by a run of the real kernels. Owning
  lane per the review thread: w71.

## Handoffs

- #3001, #3003, #3004: mergeable and green-or-pending after the rebase sweep;
  no action from this triage.
- #3135: gate green; re-review can proceed on the re-pinned evidence.
- #3002: real-kernel run needed to satisfy the Kilo review, per its comment.
