# Lean 4 kernel proof receipt for the #3067 + #3132 post-merge tree

Superseded by the
[g13c-rebase receipt](../2027-01-01-lean-proof-receipts-g13c-rebase/README.md):
the rebase of PR #3066 (`feat/g13c-gather-qmm-prefill`) onto main moved the
pinned source bytes again, so this directory's JSON and build log were
removed because exactly one live receipt may exist.

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `e51e9379e`, the squash merge of PR #3132 (Vulkan: reduce register
pressure in the subgroup-32 affine Q4 gather) onto the tree that already
carried PR #3067 (standalone F16 F16 F32 8x8x8 coopmat dense Q4 prefill for
G13C). The two merges landed minutes apart and their `verify_pin.py` re-pin
lines collided: the #3132 squash carried its branch's stale dict line, so
`main` briefly had two live receipts whose `primitives.cpp` pins both missed
the post-merge bytes and `verify_pin.py` failed. This receipt is the refresh
that resolves that state; it supersedes both the
[f16c8-rebase](../2027-01-01-lean-proof-receipts-f16c8-rebase/README.md) and
the [q4-sg32](../2027-01-01-lean-proof-receipts-q4-sg32/README.md) receipts.

The only delta against the f16c8-rebase world is the #3132 comment-only edit
to `overlay/mlx/backend/omarchy/primitives.cpp` (one stale comment line
removed; the pin moves `3da4f22d…` to `bf58461d…`). That file is host
dispatch code the Lean modules do not model, and the proof modules
themselves are unchanged, so the proof content is byte-identical to the
previous receipts' builds.

On Linux x86-64 the generator re-ran `lake build` with the pinned Lean
4.35.0 toolchain (elan with a session-local `ELAN_HOME`). Lake completed all
nine jobs before the receipt was written; the full transcript is the
[build log](lake-build.log). The proof build is CPU-only: no GPU, Vulkan
device, model weights or inference workload are involved. The receipt's
`host` field records the neutral platform label; `proof_commit` records the
pre-refresh main head `e51e9379e`, whose certified kernel and proof bytes
are identical to the refresh commit (the refresh itself touches only
`proofs/verify_pin.py` and these receipt files).

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
python3 scripts/ci/coreglass_kernel_proof_receipts.py mute-audit
```
