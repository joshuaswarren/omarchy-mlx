# Lean 4 kernel proof receipt for the q4 gather binding work (superseded)

This receipt covered the registered kernel sources at its `proof_commit`;
it went stale when #3281's w70 CHANGES fix moved `primitives.cpp` and
`fused_chain.cpp` (host kernel-selection lines the Lean modules do not
model). Its JSON and build log are removed; the live receipt is
[2027-01-01-lean-proof-receipts-cast-v4-gate](../2027-01-01-lean-proof-receipts-cast-v4-gate/README.md),
which re-proved all 14 pins and four proof modules on `lake build` under
the pinned v4.35.0 toolchain.
