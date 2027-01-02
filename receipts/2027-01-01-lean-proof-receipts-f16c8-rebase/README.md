# Lean 4 kernel proof receipt for the F16C8 prefill rebase (superseded)

The [pr3067-pr3132-postmerge receipt](../2027-01-01-lean-proof-receipts-pr3067-pr3132-postmerge/README.md)
is the live replacement. This directory's JSON and build log were removed
because exactly one live receipt may exist.

The superseded receipt covered 13 source pins and four Lean modules at
`505d235b7`, the F16C8 prefill rebase tree of PR #3067. PR #3132 then merged
over it: its squash landed a comment-only `primitives.cpp` edit alongside a
`proofs/verify_pin.py` override line, and the merge dropped this receipt's
re-pin of `primitives.cpp`, leaving two live receipts whose pins both missed
the post-merge bytes. The postmerge receipt resolves that state.
