# Lean 4 kernel proof receipt for the causal prefill gate refresh

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `11b6b922fa7ab8042ebb0aa60650f86f8b7c1e77`. PR #2757 rebased the
causal prefill size-gate extraction onto current main, so the pinned
`overlay/mlx/backend/omarchy/primitives.cpp` bytes changed while current main
also carried the #2762 `encoder.h` and `allocator.cpp` refresh. The prior
[g11-merge receipt](../2026-12-31-lean-proof-receipts-g11-merge/README.md)
therefore went stale. That directory and the older finite-attention directory
keep their READMEs as history; their JSON and build logs are removed because
exactly one live receipt may exist.

On Linux x86-64 the generator ran `lake build` with the pinned Lean 4.35.0
toolchain. The Lean sources and build configuration were unchanged. Lake
completed all nine jobs before the receipt was written; the full transcript is
the [build log](lake-build.log).

`Dispatch.lean` covers dispatch decisions. The proof build is CPU-only: no
GPU, Vulkan device, model weights or inference workload are involved.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
