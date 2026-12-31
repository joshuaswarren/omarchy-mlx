# Coreglass spill and occupancy ceiling spec CI receipt (2026-12-30, G14)

This directory holds the committed CI receipt for the **Coreglass spill and
occupancy ceiling pack** (`specs/gpu-registers.json`, schema
`coreglass/spec-pack/v1`):

- `coreglass-v1-gpu-registers.json`: the pack, byte for byte (7 invariants:
  the Apple, NVIDIA and AMD spill limits, the shared memory budget, and the
  NVIDIA, AMD and Apple occupancy rules).
- `receipt.json`: the pinned Coreglass commit, the copy's sha256
  (`a0bbf10716cf6c390beb04e6e9037096a6b5cc4019abd62e023ff3effb2ac3c5`) and
  its invariant count.

The measured shader captures and their bundle are a separate receipt,
`receipts/2026-12-25-g14-spill-occupancy-ci/`, which `coreglass-spec-gate`
regenerates with the same pinned Coreglass on every run.

## What CI does with it

`.github/workflows/kernel-numerics.yml`, job
`coreglass-spill-occupancy-spec`, on every pull request:

1. Checks out coreglass pinned to `945c2ea542bfe1e6d2eb7935bab711382cc64553`.
2. `coreglass_spec_bundle.py check --pack gpu-registers` fails the job
   (exit 1, one finding per line) when:
   - the pack, its committed copy or `receipt.json` is missing;
   - `receipt.json` has no `spec_sha256` or no `coreglass_ref`;
   - the copy differs from the pinned checkout's pack, or does not hash to
     `spec_sha256`;
   - `coreglass_ref`, the workflow pins and the gate constant disagree.
3. `negative-control --pack gpu-registers` plants each of those cases in a
   temporary tree and requires the gate to reject it.

The required `numerics spec` check fails unless this job succeeds.

## Refreshing the receipt

The pack changes only when the coreglass pin moves. Change both checkout
pins in the workflow, `COREGLASS_REF` in `scripts/ci/coreglass_spec_bundle.py`
and all three pack receipts together:

```sh
python3 scripts/ci/coreglass_spec_bundle.py emit --pack numerics
python3 scripts/ci/coreglass_spec_bundle.py emit --pack gpu-registers
python3 scripts/ci/coreglass_spec_bundle.py emit --pack ane-hardware
```

All three read `.work/coreglass/specs`. Review the diff of each pack copy before
you commit it.

The Lean 4 proof receipt names the same pin and goes stale with it. Delete the
old `lean-proof-receipt.json` and regenerate it in the same change:

```sh
python3 scripts/ci/coreglass_kernel_proof_receipts.py emit --out receipts/<date>-lean-proof-receipts
```
