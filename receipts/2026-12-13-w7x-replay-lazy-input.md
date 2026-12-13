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

- `+dcreplay52` wheel: `q8_repro.py` (kv_bits=8, DECODE_REPLAY=1) —
  generation completes end-to-end; replay aborts the mismatched recipe
  and runs eager (see "remaining gap" below).
- Matched ABBA (B60, 2 reps interleaved, replay ON for both arms,
  ~25K ctx): see table — Q8 KV and BF16 digests identical
  (`c4f05023df`), decode 32.5 vs 37.3 t/s.

| ctx | arm | decode t/s | digest |
|----:|-----|-----------:|--------|
| 24 991 | bf16 | 37.3 | c4f05023df |
| 24 991 | q8   | 32.5 | c4f05023df |
| 12 496 | bf16 | 39.6 | c4f05023df |
| 12 496 | q8   | 27.0 | c4f05023df |

## Remaining gap (handed back to the decode_replay lane)

The guard makes the failure graceful, not fast: on the q8 tape the
recipe's leaf still lands on a lazy/mismatched live input, so every
replay aborts and the step runs eager — `decode_replay` is effectively
off for quantized-KV decode. The recipe-matcher fix (re-key leaves on
input identity/eval state, not position) belongs to the decode_replay
lane's own branch — `decode_replay.h` is not on main yet.
