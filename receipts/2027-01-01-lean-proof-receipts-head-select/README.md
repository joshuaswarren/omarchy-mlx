# Lean 4 kernel proof receipt for the head-select GPU-evidence merge

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `b64e17529`. That commit lands the measured Coreglass numerics
evidence for `argpartition_head.comp` (PR #2761) on the rebased head, which
moves the pinned `primitives.cpp` bytes (the additive head-select host block),
so the prior qmm-load-ahead receipt is stale for this tree. The Lean model
covers `split_wanted`, which the head-select block does not touch.

On Linux x86-64 (worker-j15) the generator ran `lake build` with the pinned
Lean 4.35.0 toolchain (elan, session-local `ELAN_HOME`). Lake completed all
nine jobs before the receipt was written; the full transcript is the
[build log](lake-build.log). The proof build is CPU-only: no GPU, Vulkan
device, model weights or inference workload are involved.

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
