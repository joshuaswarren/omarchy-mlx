# Lean 4 kernel proof receipt · 30 December 2026

The attention change in #3161 composes finite scores and biases in `primitives.cpp`. The split dispatch predicates modeled by `Dispatch.lean` stay the same. The [third refresh](../2026-12-30-lean-proof-receipts-c/README.md) covers the atomic capability changes in #3160. This build uses both sets of changes.

Lean 4.35.0 built all four models on Linux aarch64 at `1dd9d60ba53aba39fc918f0832d5af51af5817ed`. The [receipt](lean-proof-receipt.json) records all 13 source pins and four model digests. The [build log](lake-build.log) covers nine jobs. The attention tests check the floating-point results separately.

Run `python3 scripts/ci/coreglass_kernel_proof_receipts.py check` to verify the digests. Follow the [refresh instructions](../2026-12-30-lean-proof-receipts-c/README.md#refreshing-after-a-kernel-or-proof-change) when a pinned file changes.
