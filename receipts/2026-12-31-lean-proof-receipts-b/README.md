# Lean 4 kernel proof receipt for the attention update

The [receipt](lean-proof-receipt.json) covers 13 source pins and four Lean
modules at `d001874be6fa3980ad7e4da9c9044c28dfd3f8cb`.
It includes the [flash tile reuse change](../2026-12-31-lean-proof-receipts/README.md)
from #3054. Only the `primitives.cpp` pin changed for #3161.

On Linux arm64, the generator ran `lake build` with Lean 4.35.0 against
a read-only cache. The Lean sources and build configuration were unchanged.
Lake reported all nine jobs up to date before generating the
[build log](lake-build.log).

`Dispatch.lean` covers dispatch decisions. The earlier
[G13C runs](../2026-12-31-g13c-finite-attention/README.md) test numerical
behavior separately and identify the binaries they used.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
