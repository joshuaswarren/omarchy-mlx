# Lean 4 kernel proof receipt (2026-12-31, PR 3236 refresh)

The [current receipt](../2026-12-31-lean-proof-receipts-finite-attention/README.md)
includes the attention change in #3161. Only one receipt can be live.
The earlier JSON and build log were removed when the pin changed.

This build combines [PR #3054's SDPA tile reuse](../2026-12-31-lean-proof-receipts/README.md)
with the R2S32W2 lm_head MIDSB option. The latter changes `device.h` and
`primitives.cpp` without changing the SDPA split predicates or cooperative
prefill ordering modeled in `Dispatch.lean`.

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
omarchy-mlx commit `55371198ce5daaf89d9ba9804acde4e6b75d47cd`; coreglass
pinned to `945c2ea542bfe1e6d2eb7935bab711382cc64553`. `lake build` summary:

```
Build completed successfully (9 jobs).
```

Coverage: 13 registered kernels (`mlx.lock` and the twelve pinned omarchy
overlay sources) and 4 proof modules, every digest matching the bytes this
commit carries. The Lean build is CPU-only; no GPU and no model weights are
involved.
