# Coreglass numerics and rounding spec CI receipt (2026-12-30, G14)

This directory holds the committed CI receipt for the **Coreglass numerics
and rounding spec pack** (`specs/numerics.json`, schema
`coreglass/spec-pack/v1`): the pack copy the gate judges
(`coreglass-v1-numerics.json`, 8 invariants, spec_sha256
`af633aeed295cf457b15b6f4f65eed84336f4fec8a2dc83dd1ebbdf037ab8267`) and
`receipt.json`, which records the pinned Coreglass commit, the copy's
sha256 and its invariant count.

## What CI does with it

`.github/workflows/kernel-numerics.yml`, `coreglass-spec-gate` job, each run:

1. Checks out coreglass pinned to `945c2ea542bfe1e6d2eb7935bab711382cc64553`.
2. `coreglass_spec_bundle.py check` — the checkout's `specs/numerics.json`
   must be byte-identical to `coreglass-v1-numerics.json`, the receipt's
   `coreglass_ref` must equal the workflow pin, and the recorded
   `spec_sha256` and invariant count must match the copy. A pin that moved,
   a pack that is deleted or edited, a receipt whose digest no longer
   matches, or a pack that stops being the v1 numerics pack fails the job,
   one finding per line, exit 1.
3. `tests/test_coreglass_spec_bundle.py`, then the gate's own
   `negative-control`, which plants the missing and stale cases in
   temporary trees and requires the same verdict logic to reject them.

Exit contract: 0 pass, 1 gate failure, 2 usage error. Offline and standard
library only: the pack is judged by receipt equality, not by importing
coreglass.

## Refreshing the receipt

The pack changes only when the coreglass pin moves (`specs/numerics.json`
lives in coreglass). Bump the pin in the workflow, the gate constant
(`scripts/ci/coreglass_spec_bundle.py`) and this receipt in the same
change:

```sh
python3 scripts/ci/coreglass_spec_bundle.py emit --pack numerics --specs .work/coreglass/specs
```

Review the copy diff, update the date in this README, commit
`coreglass-v1-numerics.json` and `receipt.json`. `check` then holds the new
pack to the new receipt; `check-specs` in the same job still judges the
pack's content against the Coreglass CI evidence.
