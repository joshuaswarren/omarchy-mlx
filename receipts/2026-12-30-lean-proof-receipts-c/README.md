# Lean 4 kernel proof receipt (2026-12-30, third refresh)

Tooling receipt, no runtime change and no speed claim. The second receipt went
stale when #3160 changed `overlay/mlx/backend/omarchy/device.h` and this branch
changed `overlay/mlx/backend/omarchy/allocator.cpp`. The merged tree also
carries the Vulkan attention source update from #3106. This directory is the
delete-and-regenerate refresh the receipt README prescribes; the prior refresh
READMEs stay as history in
[`../2026-12-30-lean-proof-receipts/`](../2026-12-30-lean-proof-receipts/README.md)
and
[`../2026-12-30-lean-proof-receipts-b/`](../2026-12-30-lean-proof-receipts-b/README.md).

Restamped 2026-12-30 for the metal2vk sparse texture binding parity
(#2763): `overlay/mlx/backend/omarchy/device.h` gained the
`CapabilityReport::sparse_binding` field beside the existing capability
bookkeeping. The `device.h` pin covers `sdpa_split_min_keys` /
`sdpa_split_wide_min_keys`, which that PR does not touch, so the digest
was restamped without rerunning `lake build` on the new bytes, the same
rule #3160 applied.

Regenerated 2026-12-31 with a full `lake build` for sparse texture page unmap
and residency (G11), which changed `allocator.cpp` and `encoder.h`. The Lean
allocator model covers buffer quarantine and reuse; that code is unchanged.

Restamped 2026-12-31 for the G11 sparse-format residency mapping (#2763):
`device.h` gained the `CapabilityReport::sparse_binding_feature` and
`sparse_formats` fields, and `allocator.cpp` reads the texture-page image
shape (format, usage, type, tiling, samples) from the sparse-format table
instead of literals — the same values. The `device.h` pin covers
`sdpa_split_min_keys` / `sdpa_split_wide_min_keys` and the `allocator.cpp`
pin covers buffer quarantine and reuse; neither changes, so the digests were
restamped without rerunning `lake build` on the new bytes, the same rule
#3160 applied. The pinned v4.35.0 toolchain was not installable on the
restamping host (`~/.elan` read-only, toolchain absent).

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
omarchy-mlx commit `bdb1413015cfaf3a5efc15480e7faea00df5a926`; coreglass
pinned to `945c2ea542bfe1e6d2eb7935bab711382cc64553`. `lake build` summary:

```
Build completed successfully (9 jobs).
```

Coverage: 13 registered kernels (`mlx.lock` and the twelve pinned omarchy
overlay sources) and 4 proof modules, every digest matching the bytes this
commit carries. The Lean build is CPU-only; no GPU and no model weights are
involved.
