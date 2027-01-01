# Lean 4 kernel proof receipt for the subgroup-32 affine Q4 gather (PR #3132)

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `b1ab909b1`, the rebased head of PR #3132
(Vulkan: reduce register pressure in the subgroup-32 affine Q4 gather).
That rebase lands main's head-select host block in the pinned
`overlay/mlx/backend/omarchy/primitives.cpp` and then moves the pinned bytes
again with a comment-only line, so the prior
[head-select receipt](../2027-01-01-lean-proof-receipts-head-select/README.md)
is stale for this tree; its refresh supersedes it. The shader the PR edits,
`shaders/gather_qmm_q4_w2.comp`, is not in the pin table, and the Lean
modules are untouched by the PR.

On Linux x86-64 the generator ran `lake build` with the pinned Lean 4.35.0
toolchain (elan, session-local `ELAN_HOME`). Lake completed all nine jobs
before the receipt was written; the full transcript is the
[build log](lake-build.log). The proof build is CPU-only: no GPU, Vulkan
device, model weights or inference workload are involved. The receipt's
`host` field records the neutral platform label since
`scripts/ci/coreglass_kernel_proof_receipts.py` was changed to stop writing
machine hostnames.

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
