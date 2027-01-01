# Lean 4 kernel proof receipt for the #3066 G13C rebase onto main

The [receipt](lean-proof-receipt.json) covers 14 source pins and four Lean
modules at `65f80f812`, the pre-refresh head of the rebase of PR #3066
(`feat/g13c-gather-qmm-prefill`) onto main; the refresh commits themselves
touch only `proofs/verify_pin.py` and these receipt files, so the certified
kernel and proof bytes are identical. That rebase onto the newer main tip combines
the branch's
sorted-expert gather_qmm prefill and f16 coopmat8 kernels with main's
head-select, load-ahead and composed-attention work, moving the pinned
`fused_chain.cpp`, `primitives.cpp`, `allocator.cpp`, `device.h`,
`encoder.cpp`, `encoder.h`, `qmm_prefill_select.h` and `qmm_coopmat.comp` past
the bytes the
[head-select receipt](../2027-01-01-lean-proof-receipts-head-select/README.md)
and the [pr3067 receipt](../2027-01-01-lean-proof-receipts-pr3067-pr3132-postmerge/README.md)
recorded. The pin table also gained
`overlay/mlx/backend/omarchy/gather_qmm_prefill_select.h`, the split gather
admission selector, which no prior receipt covered.

On Linux x86-64 the generator ran `lake build` with the pinned Lean 4.35.0
toolchain (elan, `leanprover/lean4:v4.35.0`). Lake completed all nine jobs
before the receipt was written; the full transcript is the
[build log](lake-build.log). The proof build is CPU-only: no GPU, Vulkan
device, model weights or inference workload are involved. The rebase did not
touch the proof modules: the gather admission split keeps the
dispatch-refusal contract `Dispatch.lean` models, and the coopmat8 tiles are
additive kernels appended before `Count` so earlier kernel ids stay stable.

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
