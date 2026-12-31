# Lean 4 kernel proof receipt for the attention update (superseded)

The merge of main into PR #2762 first superseded this receipt through the
[g11-merge receipt](../2026-12-31-lean-proof-receipts-g11-merge/README.md),
because `encoder.h` and `allocator.cpp` moved past the bytes recorded here.
PR #2757 then changed the pinned `overlay/mlx/backend/omarchy/primitives.cpp`
again. The current
[causal-prefill-gate receipt](../2026-12-31-lean-proof-receipts-causal-prefill-gate/README.md)
is the live replacement; this directory's JSON and build log were removed
because exactly one live receipt may exist.

The superseded receipt covered 13 source pins and four Lean modules at
`08958546d3a12fd23a8b3e7fb70083296a0d0284`. This included the
[MIDSB kernel](../2026-12-31-lean-proof-receipts-d/README.md) from #3236 and
the earlier tile reuse change from #3054. Only the `primitives.cpp` pin changed
for #3161 in that refresh.

On Linux arm64 the generator ran `lake build` with Lean 4.35.0 against a
read-only cache. The Lean sources and build configuration were unchanged.
Lake reported all nine jobs up to date before generating the since-removed
build log.

`Dispatch.lean` covers dispatch decisions. The earlier
[G13C runs](../2026-12-31-g13c-finite-attention/README.md) test numerical
behavior separately and identify the binaries they used.

Run these checks from the repository root.

```sh
python3 proofs/verify_pin.py
python3 scripts/ci/coreglass_kernel_proof_receipts.py check
python3 scripts/ci/coreglass_kernel_proof_receipts.py negative-control
```
