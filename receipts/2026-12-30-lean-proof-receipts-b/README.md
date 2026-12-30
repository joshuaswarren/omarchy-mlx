# Lean 4 kernel proof receipt (2026-12-30, second refresh)

On Vulkan attention PR #3106, this same receipt directory held a
locally rebuilt Lean 4.35.0 transcript and digest record for the PR's
updated `primitives.cpp`. That receipt was superseded when the sparse
texture-page follow-up changed `overlay/mlx/backend/omarchy/allocator.cpp`;
its `lean-proof-receipt.json` and `lake-build.log` were removed here, and the
live receipt is now in
[`../2026-12-30-lean-proof-receipts-c/`](../2026-12-30-lean-proof-receipts-c/README.md).
The text below describes the receipt as written.

Tooling receipt, no runtime change and no speed claim. The first receipt went
stale within a minute of landing: #3131 moved `overlay/mlx/backend/omarchy/device.h`
just before #3141 merged, so every `coreglass-kernel-proof-receipts` check on
main and on open pull requests failed. `lake build` passes on the current
kernel bytes, so this directory is the delete-and-regenerate refresh the
README prescribes; the first one's README stays as history in
[`../2026-12-30-lean-proof-receipts/`](../2026-12-30-lean-proof-receipts/README.md).

This directory held the live **Lean 4 proof receipt**
(`lean-proof-receipt.json`, schema `omarchy/lean-proof-receipt/v1`) that the
`coreglass-kernel-proof-receipts` CI job requires on every pull request,
plus the full `lake build` transcript behind it (`lake-build.log`).

## What it proves

`proofs/` carries four Lean 4 models of omarchy overlay behavior:
`Replay.lean` (encoder/dep-tracker replay ordering), `Dispatch.lean` (the
QMM/SDPA dispatch predicates), `Barrier.lean` (race, deadlock and
convergence of barrier-separated kernels) and `SchurEulerWy.lean`. The
kernel registry is the pin table of `proofs/verify_pin.py` — the sources
those models assert properties of — so a model that drifts from its source
fails `verify_pin.py`, and a source that drifts after the proof fails this
receipt as **stale**.

Freshness is digest equality: the receipt records the sha256 of every
registered kernel and proof module as the bytes `lake build` judged. A
pull request that moves kernel or proof bytes after the receipt makes it
stale even when the change is a fix, because the proof never judged those
bytes. A registered kernel the receipt does not cover fails as **missing**.

## What CI does with it

`.github/workflows/kernel-numerics.yml`, `coreglass-kernel-proof-receipts`
job, every pull request (the workflow has no `paths:` filter):

1. `coreglass_kernel_proof_receipts.py check` — exactly one live receipt
   exists, its schema is v1, its kernel set equals the `verify_pin.py`
   registry exactly (no uncovered kernel, no unregistered extra), its proof
   set equals the `[[lean_lib]]` entries of `proofs/lakefile.toml`, and
   every recorded digest matches the live bytes.
2. `tests/test_coreglass_kernel_proof_receipts.py` — offline rules tests
   that also hold this committed file to the rules, so it cannot rot past
   the suite.
3. `coreglass_kernel_proof_receipts.py negative-control` — planted copies
   with no receipt, a stale kernel digest, a stale proof digest, a dropped
   kernel and an unregistered kernel must each be rejected. The negative
   control mutates copies in memory; the tree is never touched.

Exit contract: 0 pass, 1 gate failure, 2 usage error.

## Refreshing after a kernel or proof change

The receipt is a delete-and-regenerate, never an edit: exactly one live
receipt may exist, and keeping an old one beside a new one fails the gate
as ambiguous. The README of each refresh stays behind as the history.

```sh
rm -rf receipts/<old>-lean-proof-receipts
python3 scripts/ci/coreglass_kernel_proof_receipts.py emit \
  --out receipts/<date>-lean-proof-receipts
```

`emit` runs the real `lake build` in `proofs/`, refuses to write anything
when the build fails, and records the transcript, host, toolchain pin and
proven commit.

## Provenance

Rebuilt 2026-12-30 on `zane-apple-macbookpro` (Linux aarch64) with the pinned
toolchain `leanprover/lean4:v4.35.0` at omarchy-mlx commit
`b4e69ea9a65bbe0f5dfb4e006c50cb4d88b5b86b`; coreglass pinned to
`945c2ea542bfe1e6d2eb7935bab711382cc64553`, the same ref the
`coreglass-spec-gate` job uses. `lake build` summary:

```
✔ [2/9] Built Replay (533ms)
✔ [4/9] Built Dispatch (619ms)
✔ [6/9] Built SchurEulerWy (622ms)
✔ [8/9] Built Barrier (3.5s)
Build completed successfully (9 jobs).
```

Coverage: 13 registered kernels (`mlx.lock` and the twelve pinned omarchy
overlay sources) and 4 proof modules, every digest matching the bytes this
commit carries. The Lean build is CPU-only and offline after the toolchain
install; no GPU and no model weights are involved.
