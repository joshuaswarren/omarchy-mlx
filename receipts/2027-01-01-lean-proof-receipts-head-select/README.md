# Lean 4 kernel proof receipt for the head-select GPU-evidence merge (superseded)

The rebase of PR #3066 (`feat/g13c-gather-qmm-prefill`) onto main moved the
pinned `fused_chain.cpp`, `primitives.cpp`, `allocator.cpp`, `device.h`,
`encoder.h`, `qmm_prefill_select.h` and `qmm_coopmat.comp` bytes, so this
receipt went stale. The
[g13c-rebase receipt](../2027-01-01-lean-proof-receipts-g13c-rebase/README.md)
is the live replacement. This directory's JSON and build log were removed
because exactly one live receipt may exist.

The superseded receipt covered 13 source pins and four Lean modules at
`b64e17529`. That commit landed the measured Coreglass numerics evidence for
`argpartition_head.comp` (PR #2761) on the rebased head, which moves the
pinned `primitives.cpp` bytes (the additive head-select host block), so the
prior qmm-load-ahead receipt is stale for this tree. The Lean model covers
`split_wanted`, which the head-select block does not touch. PR #3132 then
rebased over it: the subgroup-32 affine Q4 gather work moves the pinned
`primitives.cpp` bytes again (a comment-only line), making this receipt
stale for that tree as well.

On Linux x86-64 (worker-j15) the generator ran `lake build` with the pinned
Lean 4.35.0 toolchain (elan, session-local `ELAN_HOME`). Lake completed all
nine jobs before the receipt was written; the full transcript was the
[build log](lake-build.log), removed with the JSON on supersession. The
proof build is CPU-only: no GPU, Vulkan device, model weights or inference
workload are involved.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
