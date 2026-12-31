# Lean 4 kernel proof receipt (2026-12-31, fourth refresh)

Tooling receipt, no runtime change and no speed claim. The third receipt went
stale when this branch changed `overlay/mlx/backend/omarchy/device.h` and
`overlay/mlx/backend/omarchy/primitives.cpp` for the R2S32W2 lm_head MIDSB
screen arm (BEY-02); the Dispatch pin covers those bytes, so the gate asked
for a full `lake build` and a regenerate. The prior refresh READMEs stay as
history in
[`../2026-12-30-lean-proof-receipts/`](../2026-12-30-lean-proof-receipts/README.md),
[`../2026-12-30-lean-proof-receipts-b/`](../2026-12-30-lean-proof-receipts-b/README.md)
and
[`../2026-12-30-lean-proof-receipts-c/`](../2026-12-30-lean-proof-receipts-c/README.md).

This directory holds the live **Lean 4 proof receipt**
(`lean-proof-receipt.json`, schema `omarchy/lean-proof-receipt/v1`) required by
the `coreglass-kernel-proof-receipts` CI job, plus the full `lake build`
transcript behind it (`lake-build.log`).

## What it proves

`proofs/` carries four Lean 4 models of omarchy overlay behavior:
`Replay.lean` (encoder/dep-tracker replay ordering), `Dispatch.lean` (the
QMM/SDPA dispatch predicates), `Barrier.lean` (race, deadlock and convergence
of barrier-separated kernels) and `SchurEulerWy.lean`. The kernel registry is
the pin table of `proofs/verify_pin.py`; freshness is digest equality for every
registered kernel and proof module.

## Provenance

Built 2026-12-31 with the pinned toolchain `leanprover/lean4:v4.35.0` at
omarchy-mlx commit `dd1f2086e101ccfb811635ea9e0e6827429428b2`; coreglass
pinned to `945c2ea542bfe1e6d2eb7935bab711382cc64553`. `lake build` summary:

```
Build completed successfully (9 jobs).
```

Coverage: 13 registered kernels (`mlx.lock` and the twelve pinned omarchy
overlay sources) and 4 proof modules, every digest matching the bytes this
commit carries. The Lean build is CPU-only; no GPU and no model weights are
involved.
