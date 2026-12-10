# M4 Arm 2: static Vulkan dispatch-replay cache for imported step graphs — ABBA

Date: 2026-12-09. Branch `w91/10805-m4-dsu-kv` (stacked on #2028 /
`w91/10749-step-runner-shootout`).

## What changed

`ImportedFunction::operator()` (export.cpp patch) now routes through an
omarchy replay cache:

1. `import_replay::maybe_capture` (fused_chain.cpp): on the second call of a
   given `(fun, input-signature)` key, wraps the tape eval in
   `encoder.begin_capture/end_capture`. Every `PendingNode` the tape emits is
   copied into a `Capture` (bindings, params, group counts, hazard ranges).
   Bindings that match a caller-input `VkBuffer` are recorded as leaves
   `(node, slot, input_index)`; `DynamicSliceUpdate`'s host-resident arm also
   registers an `output_offset` patch spec so the strided-copy dispatch
   re-derives its offset from the *current* index words at replay.
2. `import_replay::call`: rebinds every leaf binding to the current call's
   `inputs` (`binding(array)` keeps view offsets), recomputes patch offsets,
   pushes all nodes into `pending_`, emits them in wave order, replays the
   output copy nodes for non-donated outputs, then emits + **commits** the
   batch. The commit is required: returned outputs are leaf arrays with no
   event, so a consumer's cross-stream wait would never flush the
   caller-thread encoder and the replayed work would sit unsubmitted (the
   stale-token bug this fixes).
3. Captured `VkDescriptorSet` handles are not reused — pools retire with the
   capture submission. `replay()` acquires a fresh set per dispatch node and
   rewrites its bindings.
4. Gate: `MLX_OMARCHY_IMPORT_REPLAY` (default on; `0` = eager path). Two
   failed captures for a key give up and stay eager.

## Hardware / environment

- Host: fleet lab aarch64 box (placeholder), Linux 7.3.0-2-20261110.1-lab-ARCH
- GPU: Intel Arc Pro B60 (BMG G21), Mesa 26.3.1, driverID INTEL_OPEN_SOURCE_MESA
- Binary: `libmlx.so` sha256 `2bf3d9ed8214b4e0...`, built locally from the
  branch head (venv override; RECORD mismatch expected, documented).
- Graphs: `prefill-cap.mlxfn` sha256 `c6e560de...`, `step-cap.mlxfn` sha256
  `1d07fedf...` (cap=512 fixed-capacity KV state, same export as the Arm-1
  receipt).
- Thermal/procedure: `/tmp/m1-gpu.lock` held; replay/eager legs interleaved
  ABBA, 24 tokens each, steady-state = back-half median.

## Command

```
LD_LIBRARY_PATH=<venv>/lib/python3.14/site-packages/mlx/lib \
  out/step_cpp out/prefill-cap.mlxfn out/step-cap.mlxfn out/prompt_ids.txt 24 /tmp/arm2-replay-N.ndjson
# eager leg adds MLX_OMARCHY_IMPORT_REPLAY=0
```

## Result — back-half median ms/tok

| leg | replay | eager |
|-----|--------|-------|
| 1   | 7.755  | 9.182 |
| 2   | 9.138  | 8.978 |
| 3   | 9.193  | 8.611 |
| 4   | 7.562  | 8.525 |

Median: replay 8.45 vs eager 8.80 ms/tok. **8/8 legs bitwise-match** the
reference token ids (24/24 each). Capture fires once at step 2 (one ~400 ms
call, amortized); all subsequent calls replay.

## Debug trail

The correctness bug that froze token ids after the capture call: replayed
nodes were recorded into the *caller thread's* `CommandEncoder` for the tape
stream index, but the runner's argmax/`item()` eval submits the *eval
thread's* encoder for the default stream. Nothing ever submitted the replay
batch. `emit_pending()` + `commit()` at the end of `call()` closes the loop
(verified: `match: True`, 24/24).
