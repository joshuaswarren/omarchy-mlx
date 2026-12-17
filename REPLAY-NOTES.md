# decode_replay port notes (p0/13446-decode-replay, base 39ea395a8d)

Goal: cut Inkling-2-Mini decode host wall (75-80% tape walk, ~2100 nodes/tok,
934 dispatches, 638 barriers/tok on G17C; receipt
receipts/2026-12-16-vibe-m5max-p0-13099) via per-step plan capture + replay
(the David Tai mlx-serve#1785 pattern; w7X proved capture engages cleanly:
582 nodes / 1131 leaves on B60, `[decode_replay] key=... cap=3`).

## Mechanism facts (verified by reading main)

- Claim/hollow: the fold planner claims nodes and leaves them hollow
  (status evaluated, no data); the fold dispatch fills them
  (fused_chain.cpp:735 set_data + :907 set_status(evaluated)). A whole-tape
  replay can claim every node hollow, then fill the tape's output arrays
  from replayed copy-out nodes.
- Capture API: `CommandEncoder::begin_capture(leaf_map)` /
  `end_capture() -> unique_ptr<Capture>` (encoder.h:1063-1066); Capture
  carries nodes/leaves/patches/held/recipe_bufs;
  `plan_write_sinks(out_src, pin_inputs)` sinks write leaves to pinned
  scratch (merged #2282) except in-place-donated inputs (inputs the graph
  returns rebind normally - the KV cache case).
- Replay API: `replay(cap, inputs)` rebinds leaf slots to the current
  call's buffers, re-derives ReplayPatch offsets from current index words,
  pushes nodes, emits; returns false -> caller runs eager.
  `replay_preflight` is the up-front gate set. Fresh descriptor sets per
  dispatch (captured VkDescriptorSets are never reused).
- Leaf keys: VkBuffer alone is not enough (arena packing); the binding's
  tracked byte window must equal the input's (ReplayLeafInput{offset,end}).
- Usage template to copy: `import_replay::maybe_capture`
  (fused_chain.cpp:17585) and `import_replay::call` (same file).
- Hook point: `EagerFusionScope::EagerFusionScope` (fused_chain.cpp:5852)
  right after the fold-plan-cache block; plan key =
  `compute_fold_plan_key_impl(tape, key_id_map)` + tape size; capture on
  the cap-th repeat (w7X used cap=3), replay from hit #1 afterward.
- Gate: `MLX_OMARCHY_DECODE_REPLAY` (default off; w7X also had =8 and =2
  debug modes). Kill-switch interplay documented at fused_chain.h:44-52.

## Known hazards (from w7X receipts - all guarded on main now)

- Lazy input arrays: `data_shared_ptr()==nullptr` crashes `buffer()`;
  #2297 stale-recipe guards refuse instead of dereferencing.
- KV window churn: captured write windows go stale (+256B/step on quantized
  KV); #2282 sinks write leaves to pinned capture buffers; donation
  contract covers returned inputs. BMG (ANV) recipe replay is device-gated
  off (#2303); G17C/Asahi is not gated.
- Replay must commit the batch: returned outputs are leaf arrays with no
  event, so a cross-stream consumer wait would never flush (stale-token
  bug, m4-arm2 receipt step 2).

## Integration finding (from the reverted first attempt, 2026-12-17)

A replay hit CANNOT simply early-return from the EagerFusionScope ctor:
with `eager_state == nullptr` every tape node falls through
`try_eval_eager_fusion(array&, stream)` (fused_chain.h) to the ordinary
eval_gpu path, recording all ~934 dispatches AGAIN on top of the replayed
plan. The correct shape: after `encoder.replay(...)` + fresh-output
copy-outs + commit, install an EagerFusionState that marks every tape
node claimed (the same claim store try_eval_eager_fusion consults) so
the per-node path defers, and set_status(evaluated) per node. Tape
OUTPUT identification must be conservative (missing a real output means
a hollow read crash, the #2323 class); classify via desc_use_count
minus tape-internal uses minus self minus siblings - but desc_use_count
is declared in build-time MLX patches absent from this checkout, so
verify its semantics from the materialized build (meson setup here
fetches upstream MLX and applies the overlay) before trusting it. The
first edits were reverted; the tree is clean except these notes.

## Verified facts (2026-12-17, final - the write is now mechanical)

1. `desc_use_count()` = `array_desc_.use_count()` (patches/mlx-array-desc-use-count.patch).
   Tape OUTPUT test, matching the ctor's own decomposition
   (is_priv_sibling): with U = tape-internal input-edge count (the
   `uses` map), a node is an output iff
   `desc_use_count > U + 1 /*tape handle*/ + siblings().size()`.
   Interior iff equal. Conservative bias: over-classifying an interior
   as output only wastes a copy; NEVER under-classify.
2. Per-node interception order (omarchy/eval.cpp:253):
   `fused = fold_gate_cached() && try_eval_eager_fusion(arr, stream);`
   and `if (!fused) { ...ordinary eval_gpu... }`. With everything marked
   evaluated before processing, the evaluator's own status checks skip
   nodes; try_eval_eager_fusion is the belt-and-suspenders gate.
3. Deferred-node mechanism: `EagerFusionState::chain_dead_casts`
   (TapeIndex<size_t>, fused_chain.cpp:1641) - try_eval_eager_fusion
   returns true (defers, no dispatch) when `find(node.id()) != nullptr`
   (:15659). Final recipe: after encoder.replay + fresh-output
   copy-outs + Event signal + commit, obtain a pooled EagerFusionState
   (fusion_state_pool / new, exactly as the ctor does at :5918-5930
   pre-2026 edit), `state->prepare(tape.size())`, copy the
   chain_dead_casts wiring shape from :1821 and :13055 (track_ against
   role_members, put_if_absent per tape node id), assign eager_state =
   state, and mark every tape node evaluated (outputs: fresh-filled
   arrays with attach_event(done) or donated inputs with the event;
   interiors: hollow). Then the ctor returns; ~EagerFusionScope
   restores previous_ and pools the state. env gate default off:
   MLX_OMARCHY_DECODE_REPLAY=1 enables; thread-local busy flag guards
   the leaf-materialization eval() calls against recursion.

## Gate status (2026-12-16 22:05 CST)

- **Compile gate: GREEN.** The full port compiles into libmlx and
  omarchy_fused_chain_tests (doctest tree, .work/build-doctest). Three
  fix rounds: std::array<array,2>/Stream/array default-construct
  (aggregate-init everything), the orphaned EagerFusionScope signature
  (my placeholder edit had eaten it), and namespace qualification in
  the test.
- **llvmpipe gate: BLOCKED on this host.** The runtime enumerates ZERO
  Vulkan devices here (mlx-omarchy-info: "no Vulkan physical devices
  found") despite vulkaninfo seeing lavapipe 1.3.230. Not the version
  gate. No docker/podman on this box, so the repo's Debian-12
  lavapipe container path (ANY-GPU.md, PR #150 receipts) is also out.
  Every GPU-gated case in every test binary skips hollowly here,
  including pre-existing suites. The decode_replay test
  (test_fused_chain.cpp, "decode replay: bit-exact across the capture
  boundary") is committed and will run on the first qualifying host:
  three evals per iteration (pure eager -> capture -> replay) with
  expect_bit_exact plus stats-counter engagement proof.
- **Real gates remain the M2 Max ABBA (m2.go) and the w7C M5 run
  (M5_WORD=13446)** - which the plan always said were the release
  gates; llvmpipe was a correctness start only (differential_compile
  llvmpipe caveat).

## Open design questions for implementation

1. Tape-output copy-out: capture explicit copy nodes from pinned staging
   to per-step output buffers (allocate + set_data on the fresh arrays at
   replay, mirroring FusedChain::evaluate:735).
2. Per-step varying scalars inside bindings (position ids) - verify they
   ride as buffer inputs (leaf-rebound), not baked params; if baked, the
   tape needs a ReplayPatch-style word re-derivation.
3. Whether mlx_lm's decode tape is truly structure-stable across steps for
   the Inkling graph (SliceUpdate KV appends + GDN state rolls). Verify
   with two consecutive captures' node dumps before trusting the key.

## Capture template facts (import_replay::maybe_capture, fused_chain.cpp:17585-17866)

- Sightings per key: capture attempted at seen>=2; abandoned eager after
  seen>4 (two failed captures). Dead keys (expired graph owner) reclaimed
  before enforcing kMaxKeys; already-tracked live keys keep counting.
- Before capture: materialize lazy inputs (eval them) so leaf_map names
  real VkBuffers; refuse capture if two inputs share one VkBuffer
  (arena aliasing) - leaf_map is keyed by buffer with the tracked window
  as the tiebreaker.
- Wrap: begin_capture(leaf_map) -> eval(output arrays) -> end_capture;
  capture_abort + rethrow on exception.
- Output classification per output j: leaf-bound output = donated input,
  replayable only when shape/strides/offset all equal that input;
  otherwise needs a unique buffer with a captured writer (any node.wr or
  Copy dst); else reject. entry.out_src[j] = input idx or -1;
  entry.held_outputs[j] pins the capture-time output arrays.
- Accept: cap->plan_write_sinks(out_src, sink_pins) must return true;
  pin each sink input's data into cap->held. State-carry edges
  (in_state) map Copy(src=leaf -> dst=held output) chains for call_chain.
- Handout contract: on every replay, non-donated outputs get FRESH
  arrays (allocator().malloc + copy_gpu from the held output) so the
  caller never holds a buffer the next replay mutates; emit_pending,
  signal Event done, commit("import_replay_capture"), attach_event +
  set_status(evaluated) on the fresh outputs.
- For the tape version: replace `eval(outputs)` with the scope's normal
  tape processing under capture, claim nodes hollow, and reuse this
  exact handout/commit contract for the tape's output arrays.

## Measurement gates

- 0-ULP: greedy ids must equal eager, digest-stable across legs
  (P0 Inkling digest f310dfc6130b8d54 on G17C).
- ABBA >= +1.5% ship gate; M2 Max (jw14m2-linux, G14C Asahi) first, needs
  Main's m2.go for lane wFQ; then w7C M5 run with M5_WORD=13446.
- Target context: >90 tok/s decode, >=1670 tok/s prefill, <19 GB peak
  (Joshua #13446/#13457).
