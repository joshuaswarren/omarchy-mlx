# Lean 4 kernel proof receipt (2026-12-31, PR 3054 refresh; superseded)

PR #3236 changed the pinned `device.h` and `primitives.cpp`. The
[merged-tree receipt](../2026-12-31-lean-proof-receipts-d/README.md)
replaces this directory's JSON and build log. The original description follows.

Tooling receipt, no runtime change and no speed claim. PR #3054 rebased the
opt-in B60 Vulkan flash tile-reuse change onto main and changed the pinned
`overlay/mlx/backend/omarchy/primitives.cpp`, so the prior proof receipt in
[`../2026-12-30-lean-proof-receipts-c/`](../2026-12-30-lean-proof-receipts-c/README.md)
went stale. This directory is the delete-and-regenerate refresh the receipt
README prescribes. The prior README stays as history; its JSON and build log
were removed because exactly one live receipt may exist.

This directory previously held the **Lean 4 proof receipt**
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
omarchy-mlx commit `baab24df1e09581c9382d8284cf3de17e2726372`; coreglass
pinned to `945c2ea542bfe1e6d2eb7935bab711382cc64553`. `lake build` summary:

```
Build completed successfully (9 jobs).
```

Coverage: 13 registered kernels (`mlx.lock` and the twelve pinned omarchy
overlay sources) and 4 proof modules, every digest matching the bytes that
commit carries. The Lean build is CPU-only; no GPU and no model weights are
involved.
