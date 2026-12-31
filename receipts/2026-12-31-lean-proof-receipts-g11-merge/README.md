# Lean 4 kernel proof receipt for the #2762 main merge (superseded)

PR #2757 rebased the causal prefill size-gate extraction onto current main
and changed the pinned `overlay/mlx/backend/omarchy/primitives.cpp`, so this
receipt went stale. The
[causal-prefill-gate receipt](../2026-12-31-lean-proof-receipts-causal-prefill-gate/README.md)
is the live replacement. This directory's JSON and build log were removed
because exactly one live receipt may exist.

The superseded receipt covered 13 source pins and four Lean modules at
`a6413bf9a661920df7814ff306156675ce6f5f06`, the merge of main into
`j4/binding-requested-size` (PR #2762). The merge combined main's sparse
texture page work with the branch's `storage_bind_size` binding in `encoder.h`
and `allocator.cpp`, moving both files past the bytes the
[finite-attention receipt](../2026-12-31-lean-proof-receipts-finite-attention/README.md)
recorded.

On Linux x86_64 the generator ran `lake build` with Lean 4.35.0
(`leanprover/lean4:v4.35.0`). All nine jobs built successfully. The merge did
not touch the proof modules: `encoder.h`'s binding change keeps the
dispatch-refusal contract `Dispatch.lean` models (an array whose hazard window
reaches past the bound range takes the whole over-limit block and is refused),
and the allocator's `bind_size` is recomputed per owner on every cached reuse.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
