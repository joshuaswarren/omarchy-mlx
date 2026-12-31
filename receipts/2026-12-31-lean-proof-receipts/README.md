# Lean 4 kernel proof receipt for the attention update

The [receipt](lean-proof-receipt.json) covers all 13 pins and four Lean
modules at `937c644737deb9d5f8c3988a49ca0f0d799af097`. The
[previous refresh](../2026-12-30-lean-proof-receipts-c/README.md) includes
the sparse texture changes to `device.h`, `allocator.cpp` and `encoder.h`.
Those pins stay intact. Only the `primitives.cpp` pin changes for #3161.

The receipt generator ran `lake build` with Lean 4.35.0 on Linux arm64.
Lake reused the read-only build cache for the unchanged Lean sources and
configuration. All nine jobs were up to date. Two emissions produced the
same JSON and [build log](lake-build.log).

`Dispatch.lean` covers dispatch decisions. The floating-point change is
tested separately. The [G13C comparison](../2026-12-31-g13c-finite-attention/README.md)
records the earlier binaries used for the numerical test.

To check the committed files from the repository root, run

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
