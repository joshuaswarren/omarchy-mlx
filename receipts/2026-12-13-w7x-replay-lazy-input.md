# CommandEncoder::replay — stale-recipe / lazy-input segfault

Lane w7X, 2026-12-13. Host: 16-inch M1 Max (Linux, xe/ANV), Intel Arc Pro
B60 (BMG G21). Wheel under test: `mlx-omarchy 0.32.4.dev202612121906+dcreplay51`
(decode_replay dev build) + rebuilt `+dcreplay52` with the fix.

## Symptom

`generate()` on Qwen3-4B-4bit with `kv_bits=8` (QuantizedKVCache) and
`MLX_OMARCHY_DECODE_REPLAY=1` SIGSEGVs on the first replayed decode step:

```
#0 CommandEncoder::replay(Capture const&, vector<array> const&, long)
#1 decode_replay::on_plan_hit(...)
#2 EagerFusionScope::EagerFusionScope(deque<array> const&)
#3 eval_impl -> async_eval
```

Faulting instruction (gdb): `inputs[leaf.input_idx]` loads the array's
shared_ptr, then `[impl+272]` (the Data pointer) is **null** and the next
load dereferences it. The leaf's input slot lands on a *lazy* array — an
external tape input with no evaluated storage — and `buffer()` crashes
before the existing `vb == nullptr` check can run.

## Root cause

`CommandEncoder::replay` trusted recipe indexes and input eval state:

- `inputs[leaf.input_idx].buffer().ptr()` — no bound on `input_idx`,
  no `data_shared_ptr()` check. A lazy array has `data_shared_ptr() ==
  nullptr`; `array::buffer()` dereferences the null Data before `.ptr()`
  can ever return nullptr.
- `nodes[leaf.node_idx]` — unchecked.
- `node.bindings[leaf.slot]` on a Dispatch node — unchecked; the
  transfer-node sentinels (`kReplaySrcSlot`/`kReplayDstSlot`) are only
  valid on non-dispatch nodes.
- `inputs[d.input_idx]` / `nodes[patch.node_idx]` in the patch passes —
  unchecked.

On bf16-KV tapes every leaf input happens to be evaluated, so the hole
never fires. The QuantizedKVCache step graph feeds a lazy external input
into the captured recipe (the packed uint32 K/V state materializes inside
the step eval), and replay's count-only inputs check
(`inputs.size() != pr.inputs_count`) cannot see the eval-state change.

`import_replay` on main pre-filters inputs via `materialized()` so the
same latent hole is unreachable there — but `replay()` is shared
machinery and the unstaged `decode_replay` caller hits it.

## Fix (this PR)

`replay()` now aborts (`return false` → caller falls back to eager) when:

- `leaf.node_idx >= nodes.size()` or `leaf.input_idx >= inputs.size()`
- `inputs[leaf.input_idx].data_shared_ptr() == nullptr` (lazy input)
- `node.kind == Dispatch && leaf.slot >= node.binding_count`
- `d.input_idx >= inputs.size()` or `patch.node_idx >= nodes.size()`

A stale recipe degrades to eager for that step instead of crashing.

## Regression test

`test_runtime.cpp` gains `replay refuses a stale recipe instead of
dereferencing bad inputs`: hand-built Captures with an OOB input_idx,
a lazy input, an OOB node_idx, a transfer sentinel on a dispatch node,
and OOB patch indexes — every one must return false, not crash. Pre-fix
each of the first four SIGSEGVs or writes out of bounds.

## B60 verification

- `+dcreplay52` wheel (built from the staging overlay with these
  guards): the kv_bits=8 + `MLX_OMARCHY_DECODE_REPLAY=1` repro that
  SIGSEGV'd in `replay()` now completes end-to-end.
- ABBA legs at 20K ctx (one fresh process per leg, ABBA order
  bf16/q8/q8/bf16, 128 greedy tokens, Qwen3-4B-4bit, xe/ANV), then a
  replay=0 reference pass:

| order | leg | replay | decode t/s | digest |
|------:|-----|--------|-----------:|--------|
| 1 | bf16 | 1 | — | leg lost to VK_ERROR_DEVICE_LOST |
| 2 | q8   | 1 | 34.0 | 2af1e5ceb5 |
| 3 | q8   | 1 | 34.2 | 2af1e5ceb5 |
| 4 | bf16 | 1 | 23.6 | 346dc88666 (diverges) |
| ref | bf16 | 0 | 13.5 | 2af1e5ceb5 |
| ref | q8   | 0 | 35.0 | 2af1e5ceb5 |

  Leg 1 died before decoding (GPU recovery after an earlier
  host-memory OOM), so the replay=1 comparison is one bf16 leg vs two
  q8 legs, not a completed pair. The digest story stands on all six
  legs.

- q8+replay=1 digest equals q8+replay=0 — the guarded abort lands on
  the eager path and preserves exact greedy tokens.
- **New finding, pre-existing**: bf16+replay=1 produces a *different*
  token stream than eager — and it is nondeterministically wrong at
  every depth, not a long-ctx effect:

| ctx | replay=0 digest (t/s) | replay=1 digests (t/s) |
|----:|---------------------|------------------------|
|   512 | d2a3838d94 (62.1) | e80e047f40, 3cd43cacdc (50.1-50.3) |
|  4000 | 2af1e5ceb5 (53.8) | e60c837319 (41.3) |
|  8000 | 2af1e5ceb5 (50.0) | 10ff56b2a4 (34.3) |
| 16000 | 2af1e5ceb5 (44.5) | 7864b955db (12.1), 6dcba25c40 (26.2) |
| 20000 | 2af1e5ceb5 (13.5) | 346dc88666 (23.6) |

  Every replayed leg diverges from eager AND from every other replayed
  leg — wrong-result that varies per run, plus a 10-70% slowdown at
  all depths. Prior "replay engages cleanly, zero gain" measurements
  on B60 were scoring corrupted output.
- **Root cause (REPLAY_AUDIT, AUDIT_STEP=0 live-vs-recipe diff)**:
  every mismatch is `leaf-wf=3` — the `tracked_end` field of a churned
  write binding — off by exactly +256B (`live=8824320 exp=8824064`),
  on nodes 10,27,44,… (17-node stride = one per layer), bindings 1-2.
  The recipe's captured K/V write windows are fixed at capture length;
  the live step's windows end 256B later (one token's append). Replay
  rebinds the buffer but keeps the captured span, so replayed
  attention reads a stale/truncated KV window → systematically wrong
  logits; divergence varies per leg with replay timing.
- **BMG safety gate (staging `decode_replay.h`, +dcreplay53 wheel)**:
  `on_plan_hit` refuses on `device_name` containing "BMG" unless
  `MLX_OMARCHY_DECODE_REPLAY=2` force-opts in. Verified on B60:
  `=0`/`=1` both run eager (56.0/56.6 t/s, digest `2af1e5ceb5`);
  `=2` still engages replay for the decode lane (40.9 t/s, divergent
  digest as before). `decode_replay.h` is staging-only — not on main —
  so this gate lives in the w7z lane tree, not this PR.
- Absolute rates are noisy across sessions (heap-pressure +
  DEVICE_LOST recovery in this sweep); use in-run comparisons only.

## Eager decode profile (8K ctx, bf16, 51.5 t/s, STEP_TIMELINE)

Per-token wall ~19.4ms. Host-side event kinds per step: wait 21.5ms
(event_wait 10.8ms GPU drain + timeline_wait 10.6ms), overlapping host
work: wave_emit 5.6ms + desc_write 5.3ms + tape_iter 1.9ms + eval_node
1.5ms. ~570 dispatches/step. Levers ranked by host cost: descriptor
write reuse, dispatch-count reduction, then a *correct* replay.
GPU-side timestamps are refused on BMG (#526: timestamp submits cause
VK_ERROR_DEVICE_LOST) so kernel-level GPU attribution is unavailable
on this board.

## Remaining gap (handed back to the decode_replay lane)

The guard makes the failure graceful, not fast: on the q8 tape the
recipe's leaf still lands on a lazy/mismatched live input, so every
replay aborts and the step runs eager — `decode_replay` is effectively
off for quantized-KV decode. The recipe-matcher fix (re-key leaves on
input identity/eval state, not position) belongs to the decode_replay
lane's own branch — `decode_replay.h` is not on main yet.

## Addendum: q8-KV eager decode is dispatch-bound, not bandwidth-bound

STEP_TIMELINE with kv_bits=8 (fused QuantizedSdpaDecode engaged,
DECODE_REPLAY=0, token-exact `2af1e5ceb5` at every ctx):

| ctx | bf16 t/s | q8 t/s | bf16 desc/step | q8 desc/step |
|----:|---------:|-------:|---------------:|-------------:|
|   8K | ~50 | 43.7 | ~570 | ~725 |
|  20K | 41.1 | 36.5 | ~540 | ~725 |

All legs token-exact `2af1e5ceb5`. q8 emits ~155-185 extra
dispatches/step — per-layer Quantize + unpacked SliceUpdate nodes —
and the count is ctx-invariant, so the penalty never amortizes. q8 emits ~155 extra
dispatches/step — per-layer Quantize + unpacked SliceUpdate nodes —
and the count is ctx-invariant, so the penalty never amortizes. q8 is
slower at every depth measured (8K: 43.7 vs ~50; 25K earlier: 32.5 vs
37.3). On B60 decode is host-dispatch-bound: halving KV read bytes
cannot win against +27% dispatches. The fused fix is a
quantize+append kernel writing packed K/V (bf16 already merges K+V
updates via SliceUpdatePairDispatch; q8 falls out on the
f16/bf16-only dtype gate at `dispatch_slice_update_pair`).
