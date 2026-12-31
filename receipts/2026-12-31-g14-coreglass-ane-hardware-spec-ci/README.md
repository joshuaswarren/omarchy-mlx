# Coreglass ANE hardware address spec CI receipt (2026-12-31, G14)

This directory holds the committed CI receipt for the **Coreglass ANE hardware
address pack** (`specs/ane-hardware.json`, schema `coreglass/spec-pack/v1`):

- `coreglass-v1-ane-hardware.json`: the pack, byte for byte (40 invariants:
  the engine, `reg` and ADT window addresses of each chip).
- `receipt.json`: the pinned Coreglass commit, the copy's sha256
  (`db6a439235f50b27dda11eddf256b205bc441c9b7f4c8295938eae2f99e420f1`) and
  its invariant count.

## Why

`coreglass check-specs` judges whatever packs are in the checkout. With
`specs/ane-hardware.json` deleted from the pinned tree it still exited 0.

## What CI does with it

`.github/workflows/kernel-numerics.yml`, job `coreglass-spec-gate`, on every
pull request, runs `coreglass_spec_bundle.py` with `--pack ane-hardware`:

1. `check` fails when the pack, its committed copy or `receipt.json` is
   missing, or when any of them does not match the pinned Coreglass commit.
2. `negative-control` plants those cases in a temporary tree and requires the
   gate to reject each one.

The required `numerics spec` check fails unless this job succeeds.

## Refreshing the receipt

Move the pin and all three pack receipts together, as described in
`receipts/2026-12-30-g14-coreglass-spill-occupancy-spec-ci/README.md`.
