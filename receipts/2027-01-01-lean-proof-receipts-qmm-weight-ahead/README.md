# Lean 4 kernel proof receipt for the QMM weight-ahead rebase onto main

The [receipt](lean-proof-receipt.json) covers 14 source pins and four Lean
modules on PR #2755 rebased onto `main` (`d809b9967`): `qmm_prefill_select.h`
adds PR #2755's opt-in `Early` rows alongside `main`'s `f16c8` rows,
`qmm_coopmat.comp` carries PR #2755's opt-in `EARLY_LOADS` build, and
`gather_qmm_prefill_select.h`, `primitives.cpp`, and `fused_chain.cpp` stay at
their `main` digests. Neither superseded receipt covers that combined tree.
Refreshed after the review-comment pass on the two pinned files (comment-only;
every `qmm_coopmat.comp` build still compiles to the same SPIR-V).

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
