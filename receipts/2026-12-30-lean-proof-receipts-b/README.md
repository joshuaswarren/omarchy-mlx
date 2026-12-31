# Lean 4 kernel proof receipt (2026-12-30, second refresh)

History of the second receipt. Its `lean-proof-receipt.json` and
`lake-build.log` were removed the same day, after
`overlay/mlx/backend/omarchy/device.h` moved in #3160 (three added
capability-report bookkeeping fields) and made every recorded kernel digest
stale; exactly one live receipt may exist, and the live one is in
[`../2026-12-31-lean-proof-receipts-finite-attention/`](../2026-12-31-lean-proof-receipts-finite-attention/README.md).
The first receipt's history is in
[`../2026-12-30-lean-proof-receipts/`](../2026-12-30-lean-proof-receipts/README.md).
The text below describes the receipt as written.

Tooling receipt, no runtime change and no speed claim. The first receipt went
stale within a minute of landing: #3131 moved `overlay/mlx/backend/omarchy/device.h`
just before #3141 merged, so every `coreglass-kernel-proof-receipts` check on
main and on open pull requests failed. `lake build` passed on the then-current
kernel bytes, so this directory was the delete-and-regenerate refresh the
first README prescribes.

This directory held
the live **Lean 4 proof receipt** (`lean-proof-receipt.json`, schema
`omarchy/lean-proof-receipt/v1`) that the `coreglass-kernel-proof-receipts`
CI job requires on every pull request, plus the full `lake build`
transcript behind it (`lake-build.log`).

## What it proved

`proofs/` carries four Lean 4 models of omarchy overlay behavior:
`Replay.lean` (encoder/dep-tracker replay ordering), `Dispatch.lean` (the
QMM/SDPA dispatch predicates), `Barrier.lean` (race, deadlock and
convergence of barrier-separated kernels) and `SchurEulerWy.lean`. The
kernel registry is the pin table of `proofs/verify_pin.py` — the sources
those models assert properties of — so a model that drifts from its source
fails `verify_pin.py`, and a source that drifts after the proof fails this
receipt as **stale**.

## Provenance

Rebuilt 2026-12-30 on `zane-apple-macbookpro` (Linux aarch64) with the pinned
toolchain `leanprover/lean4:v4.35.0` at omarchy-mlx commit
`b4e69ea9a65bbe0f5dfb4e006c50cb4d88b5b86b`; coreglass pinned to
`945c2ea542bfe1e6d2eb7935bab711382cc64553`, the same ref the
`coreglass-spec-gate` job uses.
