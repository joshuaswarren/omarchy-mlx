# Lean 4 kernel proof receipt for the subgroup-32 affine Q4 gather (PR #3132) (superseded)

The [pr3067-pr3132-postmerge receipt](../2027-01-01-lean-proof-receipts-pr3067-pr3132-postmerge/README.md)
is the live replacement. This directory's JSON and build log were removed
because exactly one live receipt may exist.

The superseded receipt covered 13 source pins and four Lean modules at
`b1ab909b1`, the rebased head of PR #3132 (Vulkan: reduce register pressure
in the subgroup-32 affine Q4 gather); the merged squash commit `e51e9379e`
carries the same shader and proof bytes. It is superseded because #3067
merged concurrently: the post-merge tree moves the pinned
`overlay/mlx/backend/omarchy/primitives.cpp` bytes again, and the merged
`verify_pin.py` carried both PRs' re-pin lines, so the refresh regenerates
one receipt for the merged state.
