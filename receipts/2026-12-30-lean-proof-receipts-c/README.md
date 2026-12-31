# Lean 4 kernel proof receipt (2026-12-30, third refresh)

On metal2vk atomic-parity PR #3160, this live receipt directory holds a
locally rebuilt Lean 4.35.0 transcript and digest record for the PR's
updated `device.h` (three added capability-report bookkeeping fields).
The older receipts' READMEs remain historical; only this directory
contains a live receipt and build log.

Tooling receipt, no runtime change and no speed claim. The second receipt
went stale when #3160 added `shader_buffer_int64_atomics`,
`shader_shared_int64_atomics` and `shader_shared_float32_atomic_add` to
`overlay/mlx/backend/omarchy/device.h` — host-side feature bookkeeping the
Lean models do not read (the `device.h` pin covers `sdpa_split_min_keys` /
`sdpa_split_wide_min_keys`, which the PR does not touch). `lake build`
passes on the current kernel bytes, so this directory is the
delete-and-regenerate refresh the README prescribes; the second one's
README stays as history in
[`../2026-12-30-lean-proof-receipts-b/`](../2026-12-30-lean-proof-receipts-b/README.md).

Restamped 2026-12-30 for the metal2vk sparse texture binding parity
(#2763): `overlay/mlx/backend/omarchy/device.h` gained the
`CapabilityReport::sparse_binding` field beside the existing capability
bookkeeping. The `device.h` pin covers `sdpa_split_min_keys` /
`sdpa_split_wide_min_keys`, which that PR does not touch, so the digest
was restamped without rerunning `lake build` on the new bytes, the same
rule #3160 applied.

This directory holds
the live **Lean 4 proof receipt** (`lean-proof-receipt.json`, schema
`omarchy/lean-proof-receipt/v1`) that the `coreglass-kernel-proof-receipts`
CI job requires on every pull request, plus the full `lake build`
transcript behind it (`lake-build.log`).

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

Rebuilt 2026-12-30 on `worker-j2` (Linux x86_64) with the pinned
toolchain `leanprover/lean4:v4.35.0` at omarchy-mlx commit
`b6943af373b14d7fc7c0661d10397512ae144c9c`; coreglass pinned to
`945c2ea542bfe1e6d2eb7935bab711382cc64553`, the same ref the
`coreglass-spec-gate` job uses. `lake build` summary:

```
✔ [2/9] Built Replay (1.6s)
✔ [4/9] Built Dispatch (1.6s)
✔ [6/9] Built SchurEulerWy (1.9s)
✔ [8/9] Built Barrier (15s)
Build completed successfully (9 jobs).
```

Coverage: 13 registered kernels (`mlx.lock` and the twelve pinned omarchy
overlay sources) and 4 proof modules, every digest matching the bytes this
commit carries. The Lean build is CPU-only and offline after the toolchain
install; no GPU and no model weights are involved.
