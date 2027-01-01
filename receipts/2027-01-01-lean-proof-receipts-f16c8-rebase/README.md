# Lean 4 kernel proof receipt for the F16C8 prefill rebase

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `505d235b7`. That tree rebases PR #3067 onto current `main`; the
rebase merges the standalone `qmm_coopmat_f16c8.comp` prefill route into the
pinned `encoder.cpp`, `encoder.h`, `primitives.cpp`, and
`qmm_prefill_select.h` bytes, so the prior head-select receipt is stale for
this tree. The proof modules themselves are unchanged.

On Linux x86-64 the generator ran `lake build` with the pinned Lean 4.35.0
toolchain in a session-local UTS namespace whose host label is the placeholder
`worker-local`. Lake completed all nine jobs before the receipt was written;
the full transcript is the [build log](lake-build.log). The proof build is
CPU-only: no GPU, Vulkan device, model weights or inference workload are
involved.

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
