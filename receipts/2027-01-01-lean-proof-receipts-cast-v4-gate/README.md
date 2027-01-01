# Lean 4 kernel proof receipt for the #3281 cast-v4 gate fix

The [receipt](lean-proof-receipt.json) covers 14 source pins and four Lean
modules at `2096a0c17`, the #3281 (`w82/ab-cast-bf16f32`) head after the
w70 CHANGES fix. The fix moves `primitives.cpp` (four dispatch sites) and
`fused_chain.cpp` (one dispatch site) past the bytes the
[q4-gather-binding receipt](../2027-01-01-lean-proof-receipts-q4-gather-binding/README.md)
proved; the changed lines pick between `CastBF16F32` and `CastBF16F32V4` on
the host, host kernel-selection the Lean modules do not model — `Replay`'s
`call_chain` loop, `Dispatch`'s shift/coopmat model and `Barrier` are
unchanged.

The `cast_bf16_f32_v4_default_part()` gate itself moved from `device.h` to
`env.h` in the same fix: `device.h` is pinned by the kvarn G14C parity
receipt, and env.h exists so leaf env-gates do not churn that digest.
`device.h` is therefore byte-identical to the receipted pin again.

Built with `lake build` on the pinned `leanprover/lean4:v4.35.0` toolchain;
log in [lake-build.log](lake-build.log). This build needs no GPU, model
weights or inference workload.

Exactly one live receipt may exist. The older receipt directories keep their
READMEs as history; their JSON and build logs are removed when superseded.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
