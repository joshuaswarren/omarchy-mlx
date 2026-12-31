# Lean 4 kernel proof receipt for the QMM load-ahead merge

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `99f5aa4a88cb5711e2aa8f36711e10df8e7f4e68`. That commit merges
current main into the M2/M1 QMM load-ahead prefill stack. The merge changes the
pinned host routing bytes (`primitives.cpp`, `qmm_prefill_select.h`,
`fused_chain.cpp`) and carries the pinned `qmm_coopmat.comp` load-ahead shader,
so the prior causal-prefill-gate receipt is stale for this tree.

On Linux x86-64 the generator ran `lake build` with the pinned Lean 4.35.0
toolchain. Lake completed all nine jobs before the receipt was written; the
full transcript is the [build log](lake-build.log). The proof build is CPU-only:
no GPU, Vulkan device, model weights or inference workload are involved.

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
