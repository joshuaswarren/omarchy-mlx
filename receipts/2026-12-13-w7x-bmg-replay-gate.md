# BMG replay gate — import_replay refuses on Intel Arc Pro B60

Lane w7X, 2026-12-13. Host: 16-inch M1 Max (Linux, xe/ANV), Intel Arc
Pro B60 (BMG G21). Companion to PR #2297 (replay() stale-recipe
guards) — full evidence there:
`receipts/2026-12-13-w7x-replay-lazy-input.md`.

## Why

Recipe replay on BMG/ANV produces **nondeterministically wrong
tokens** — every replayed leg diverged from eager AND from every other
replayed leg at 512–20K ctx, with a 10–70% slowdown vs eager:

| ctx | replay=0 digest | replay=1 digests |
|----:|-----------------|------------------|
|   512 | d2a3838d94 | e80e047f40, 3cd43cacdc |
|  4000 | 2af1e5ceb5 | e60c837319 |
|  8000 | 2af1e5ceb5 | 10ff56b2a4 |
| 16000 | 2af1e5ceb5 | 7864b955db, 6dcba25c40 |
| 20000 | 2af1e5ceb5 | 346dc88666 |

(Qwen3-4B-4bit, 128 greedy tokens per leg, fresh process per leg.)

## Root cause (REPLAY_AUDIT, AUDIT_STEP=0)

Every live-vs-recipe mismatch is `leaf-wf=3` — the `tracked_end` of a
churned write binding, off by exactly +256B on the per-layer K/V write
leaves (nodes 10,27,44,… = 17-node layer stride, bindings 1-2). The
recipe's captured windows are fixed at capture length; each decode
step's live KV window ends 256B later. Replay rebinds the buffer but
keeps the captured span → stale/truncated KV reads → garbage logits.

## Change

`import_replay::call` — the only replay entry point that exists on
main (decode_replay.h lives on a lane branch) — now refuses on
`device_name` containing "BMG" unless
`MLX_OMARCHY_IMPORT_REPLAY=2` force-opts in for debugging. Refusal
returns the same `{}` the caller already handles as "run eager".

## Verification (B60, +dcreplay53 staging wheel with the sibling
decode_replay BMG gate)

- `MLX_OMARCHY_DECODE_REPLAY=1`: eager-correct — 56.6 t/s, digest
  `2af1e5ceb5` (identical to replay=0)
- `=2`: replay still engages for debug (40.9 t/s, divergent digest —
  unchanged, as intended)

The main-side gate added here is compile-level defense for the same
code path; `import_replay` is not exercised by the mlx_lm decode path
so no new runtime measurement is claimed for it.
