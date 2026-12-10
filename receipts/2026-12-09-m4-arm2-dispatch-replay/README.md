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

## Post-review fixes (wB5+w7Z+Codex round) — commit-pending verification

Five capture/replay correctness fixes on top of the original commit:

1. encoder.cpp: `capture_note` now precedes the `wave_sched()` early
   return at all four record sites (update/copy/fill/dispatch), so
   wave-mode nodes are never dropped from a recipe.
2. fused_chain.cpp `signature()`: input strides and the contiguous flag
   are mixed into the key — a same-shape, different-layout call is a
   different recipe.
3. fused_chain.cpp: `held_outputs` stays cache-private; the capture
   call's returned arrays are replaced by fresh copies before
   `operator()` returns, so later replays cannot mutate caller-held
   outputs.
4. fused_chain.cpp: a leaf-bound output is only donated when it is
   layout-identical to the input (shape/strides/offset); a view-aliased
   output rejects the capture.
5. fused_chain.cpp: `leaf_map` is built with `emplace`; two inputs
   sharing one VkBuffer (f(a,a) or disjoint views) rejects the capture
   instead of collapsing to one slot.

Additionally every non-leaf output must have a unique buffer and a
captured writer node; an output produced host-side (no writer) rejects
the capture instead of replaying stale content.

Regression tests: `tests/test_import_replay.py` — 4 tests covering
replay bitwise parity + capture-output privacy, same-shape/different-
strides signature separation, view-aliased output rejection, and
aliased-input rejection. 4/4 PASS on B60.

### Re-verification (B60, fixed build 3ffa5a02)
- cap leg: 24/24 bitwise-match, steady-state median **8.05 ms/tok**
- concat leg: 0 replays fired (shape-varying keys never capture), ids match
- 4/4 regression tests pass

### M2 Max (m2-linux-lan, G14C B1, Borealis Mesa 26.3.0-devel)
- cap replay: **8.01 ms/tok** steady-state median
- cap eager (MLX_OMARCHY_IMPORT_REPLAY=0): **8.72 ms/tok** steady-state
- concat: 9.40 ms/tok, ids match prior leg
- replay vs eager ids: bitwise equal, 24/24 vs the prior receipt leg

## Provenance correction (wB4 review, head 11c881512)

The numbers above were produced at earlier branch heads and record
abbreviated artifact hashes; the producing commit for the M2 Max row was
never recorded, and `3ffa5a02` is a wheel build stamp, not a commit. They
stay in this file as historical receipts only — the publishable claim is
the matched measurement below.

### Matched replay/eager ABBA at 11c88151249b0a1070076c68d61c644356741f9e (B60)

- Producing head: `11c88151249b0a1070076c68d61c644356741f9e` — the
  commit whose C++ built the timed binary. `785b50d1b` differs only in
  `tests/` and this receipt, so the same binary serves both heads.
- Binary: `libmlx.so` sha256
  `eb7fe245734a2bdb9f795831323b0638ff5316bc066d63b147a838170d32279b`.
- Timed-runtime provenance (printed in the locked run before a timed
  leg): `scripts/mlx_provenance.py` reports a source install
  (`no-metadata`), `mx_version 0.32.4.dev202612091734+w91.deb4f0dc5`;
  the runner-loaded `libmlx.so` re-hashes to `eb7fe245…` above, tying
  the loaded library to this build.
- Graphs: `prefill-cap.mlxfn` sha256
  `c6e560de05bbe54e47506c7035eae6c43e8c795c0f60e86fb45b67845e36bfe1`,
  `step-cap.mlxfn` sha256
  `1d07fedfb638940ba6df830ba88533ae78f020ce9c7df42b8e5d0d63d7b8dd03`.
- Command: `step_cpp out/prefill-cap.mlxfn out/step-cap.mlxfn
  out/prompt_ids.txt 24`, eager leg adds `MLX_OMARCHY_IMPORT_REPLAY=0`,
  under `/tmp/m1-gpu.lock`, interleaved R E E R R E E R.
- Replay fired: debug leg shows capture ok=1 then 21 replay events over
  24 decode calls.

| leg | replay | eager |
|-----|--------|-------|
| 1   | 8.053  | 8.042 |
| 2   | 8.409  | 8.558 |
| 3   | 8.457  | 8.705 |
| 4   | 8.210  | 8.127 |

Median: replay 8.31 vs eager 8.34 ms/tok (+0.4% tok/s — within leg-to-leg
noise). All 8 legs bitwise-match the reference ids (24/24). On this host
and graph the replay cache is decode-neutral: its cost is eval
bookkeeping, not per-token kernel time, and the cap graph's dispatch
floor dominates. The win measured elsewhere (M2 Max) is scoped to that
binary and is not a property of this build.
