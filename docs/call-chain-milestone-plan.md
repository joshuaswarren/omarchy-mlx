# call_chain / import_replay eager-tape wiring — recon + milestone plan

Lane wG3, 2026-12-15. Target: kill the ~1700 submits/token eager-decode
dispatch fallback on Intel Arc Pro B60 and Apple Silicon by engaging the
import_replay / call_chain mechanism on the decode step.

## Root cause (confirmed, evidence-grounded)

`import_replay::{call, call_chain, maybe_capture}` is wired into
`ImportedFunction::operator()` (`mlx/export.cpp`, via
`patches/mlx-export-import-replay.patch`). The mechanism keys on the
`.mlxfn` imported Function pointer (`fun`) + the graph `owner` (ftable).
It requires a *stable, repeatedly-called* function object so the second
call captures a recipe and later calls replay.

mlx-lm's `stream_generate`/`generate_step` decode loop is **eager**: the
per-token `_step` calls `model()` directly, which builds a fresh tracing
graph every token. There is no `Function*`, no `Compiled` primitive, and
no stable signature — so `import_replay` can never see the same `fun`
twice and never captures. The ~1700 SUBMIT/dispatch lines per token
(measured on B60, Qwen1.5-MoE-A2.7B-4bit, wheel e4bec30) are per-primitive
`eval_gpu` dispatches on that eager tape.

So the gap is not "add a call site" — it is that **the decode step is not
an imported `.mlxfn` graph**, and `import_replay`/`call_chain` are only
reachable through one.

## What already exists (no re-derivation needed)

- `tools/step-shootout/python_step.py export-pick` — emits
  `step_pick.mlxfn`: `step(tok, pos, *state) -> (next_tok, *state)` with
  the greedy argmax **inside** the graph (device-side token feedback).
  Shapeless export so KV growth replays; `_StepKV` fixed-cap buffer.
- `tools/step-shootout/runner.cpp` chain mode — calls
  `step.call_chain(args, tok_in=0, pos_in=1, tok_out=0, K)`, falls back to
  `operator()` per-token when the recipe isn't captured or preflight
  declines. Writes per-token NDJSON with `chained` flag + wall/host ms.
- `tools/step-shootout/run-m1.sh` — GPU-locked (`/tmp/m1-gpu.lock`)
  build+smoke+chain ABBA driver, provenance gated.
- The `chain_smoke.cpp` + `abba.sh` harness, `chain-verify-ids.txt` parity.

So M1 is not building a harness — it is *running* the existing one and
proving the mechanism engages on the current wheel.

## Prior receipts that bound this work

- `2026-12-12-m1-chain-replay-alias-race.md` — alias race on carried
  conv_state; copy k≥1 aliased a written descriptor. FIXED (bounce).
  Teaches: in-place state aliasing is the classic failure class.
- `2026-12-13-w7x-bmg-replay-gate.md` — BMG/ANV recipe replay emits
  nondeterministically wrong tokens: captured KV write `tracked_end`
  goes stale by +256B per layer. `import_replay::call` REFUSES on
  `device_name` containing "BMG" unless `IMPORT_REPLAY=2`.
- `2026-12-13-w7x-replay-lazy-input.md` — replay() stale-recipe guards
  (#2297).
- `2026-12-12-w7x-b60-decode-screen.md` — decode wall ~17.5ms/token,
  QMM GEMV dominates enqueue (121 GB/s effective vs 456 spec).

## Milestones (each = own PR, failing-first test, 0-ULP ids_sha receipt)

- **M1 (this)**: recon + engage proof. Run step-shootout chain mode on
  Apple Silicon (Honeykrisp): confirm `call()` captures + K-chain replays
  with exact token-ID parity vs `operator()` legs. Deliverable: the
  decode-graph dump + a diagnostic PR showing the engage gate.
- **M2**: recipe-capture robustness on Apple Silicon — drive
  `maybe_capture` from the step's real eager eval, ensure the argmax
  token lands as `held_outputs[tok_out]` (captured writer, not donated).
  0-ULP ids_sha eager-vs-replay, first speed ABBA.
- **M3 (BMG)**: window-tracking fix — captured KV write leaves must track
  the growing `tracked_end` span (+256B/layer drift) so BMG replay is
  correct, then ungate `import_replay` on B60. Parity, then speed ABBA.
- **M4**: K-step `call_chain` in production — wire a `.mlxfn` decode-step
  into the mlx-lm `generate_step` loop (or a native decode driver) so the
  eager per-token path is replaced by chained replay.

## M1 RESULTS (2026-12-15, jw16 M1 Max / asahi Honeykrisp, wheel ee8bd5f62c)

**`call()`/`call_chain` ENGAGE on Apple Silicon with exact token parity.**

Qwen3.8-2B-mlx-4Bit (parity hybrid model), N=48, K=8, STEP_CAP=512:
- Legs a1/a2 (eager operator() logits path), b1/b2 (K=1 per-token replay
  on step_pick.mlxfn), c1/c2 (K=8 call_chain) — all 6 BITWISE-MATCH the
  Python verify reference. `chained_rows=90` — replay really engaged,
  not just fallback.
- Speed: K=8 chain 11.79–12.02 ms/tok vs eager-path 14.00–14.06 ms/tok →
  ~15% faster; K=1 12.4–14.4 ms/tok (single-copy replay already helps).

**MoE question — ANSWERED (empirically + structurally).**
Qwen1.5-MoE-A2.7B-Chat-4bit, N=48, K=8: b1/b2 and c1/c2 all BITWISE-MATCH
the stock eager `generate_step` reference; `chained_rows=90`. A baked or
stale expert index would diverge tokens — none did, so **expert indices
are interior tape values recomputed on each replayed copy, not baked
constants.** Structurally confirmed: `dispatch_gather_qmm` binds the
index array (`rhs`) as a VkBuffer leaf/interior binding, and the router
→ top-k → gather chain lives inside the captured recipe, so it
re-executes with fresh per-copy inputs. Fixed-recipe replay is valid for
MoE decode.

(Note: MoE imported-graph tok/s (22.9) is currently slower than stock
eager Python (60.6) on M1 Max — the chain path's win is dispatch-count
reduction, largest where submits dominate, i.e. B60's 1700/token case.
Parity is the M1 gate; B60 speed comes in M3 once ungated.)

## Open risk — RESOLVED for M1 scope

(see MoE answer above)

## M2/M3 — mlx-serve#1785 pattern port (measured 2026-12-15, jw16 M1 Max / asahi Honeykrisp)

Audit of @TheDavidTai's Metal PrecompiledGraph PR #1785 three patterns against
our Vulkan encoder + call_chain — **we already had 2 of 3**:

1. **Persistent output buffer pooling** — already ours: `held_outputs` /
   `cap->held` pin write targets for the recipe lifetime, fenced by
   `Event done` + `replay_mu` (fused_chain.cpp:16928). No add needed.
2. **Coalesced lazy CB chaining / early_kick hardware-fence split** — the
   one genuinely-new piece; **implemented** (env `MLX_OMARCHY_CHAIN_EARLY_KICK`,
   default OFF, commit `dbf28d974`). Per-copy `emit_pending()` + `commit()`;
   the next copy's submission waits on this one's device-completion-timeline
   value (`submit()` pushes `last_completion_` into `wait_sems`) — a hardware
   fence split, zero CPU wait, ordering exact.
3. **Offline topological BFS wave barrier minimization** — already ours:
   `wave_levels()` / `wave_levels_into()` BFS (encoder.cpp:73-125) +
   `gated_barriers()` dependency tracker (encoder.cpp:885).

**Measured ABBA** (Qwen3.8-2B `step_pick`, N=64, chain_k=8, paired
a/b/a/b/a/b): 0-ULP — all legs BITWISE-MATCH. Wall: OFF 10.86/13.38/10.85
(mean ~11.7 ms/tok) vs EARLY_KICK=1 12.22/13.11/10.57 (mean ~12.0) — within-leg
noise ~±2.5ms dominates; early_kick ~+2% (wash to slightly negative). **No win**:
the recipe is GPU-bound (host records ~570 replayed nodes/copy fast), so the
fence split adds submission overhead with no host-record overlap to hide.
`early_kick` stays OFF by default; kept env-gated + 0-ULP-verified for any
future host-record-bound path.

**B60 blocker (below the replay layer):** even *eager* imported-graph emits
all-zero tokens at ~3 tok/s with `GPU heap 50GB > 33GB client_limit`
OOM-corruption on the 24GB card — a memory-fit issue, not a replay bug. The
+256B leaf_wf write-binding window drift can't be measured until B60 heap-fit
is healthy; that fix is the real lever (1700→fewer submits/token).

## 2026-12-15 addendum - B60 heap-fit premise corrected (commit c534dc859)

The "50GB > 33GB client_limit" B60 warning was a **false positive**:
`kernel_client_limit_bytes()` returns the first `renderD*` node's `client_limit`
regardless of which Vulkan device is active. On jw16 (aurora + xe/B60 +
nvidia) it read aurora's ~31.1 GiB cap and compared the B60 heap against it.
The `client_limit` file is an aurora/Asahi kernel-driver feature; xe/nvidia
render nodes do not expose it.

Fix: gate `note_heap_above_kernel_limit` and the allocator heap clamp on
`is_apple_driver_id(active device)`. Verified on jw16 - intel_icd no longer
warns and eager decode emits real tokens; asahi_icd unchanged.

**Reframed blocker:** eager `model()` decode works on B60, so heap-fit was
never the call_chain gate. The all-zeros on the imported `.mlxfn` is a
*decode-graph-specific* imported-eval bug on ANV (a trivial `2*x+3`
imported function works on both B60 and asahi). Unblock = per-node
`eval_compiled_tape` tensor dump on ANV to find the first divergent node.

## 2026-12-15 addendum 2 - B60 zeros = dispatch race on in-place GDN state writes (isolated)

Evidence chain (all on jw16, intel_icd / ANV vs asahi_icd):
- `client_limit` warning was a false positive: `kernel_client_limit_bytes`
  returns first renderD node's cap regardless of active device -> aurora's
  ~31.1 GiB was compared against B60's heap. Scoped to is_apple_driver_id
  (commit c534dc859 -> branch wG3/client-limit-scope @ 4e52a7df9).
- Imported prefill produces NONDETERMINISTIC partial/zero f32 [1,16,128,128]
  GDN recurrent-state outputs on ANV (zero set shifts run-to-run); logits
  (out0) themselves flip zero/nonzero. On asahi all populated.
- Not heap-fit: eager model() decode emits real tokens on B60.
- Not the fused routes or replay path: persists with IMPORT_REPLAY=0 and
  GDN_CONV_DELTA/GDN_RECUR32/RECUR32_VEC4 all forced to stock(0).
- NOTE: imported graphs eval via the eager `omarchy::eval` node walk
  (`import_replay::call`), NOT `eval_compiled_tape` - the TAPE_CENSUS /
  TAPE_DUMP census hooks in compiled.cpp do not fire for them.
- MECHANISM: MLX_OMARCHY_BATCH_NODES=1 (one command-buffer submission per
  node -> timeline drain between) collapses almost all zeros to full
  262144. MLX_OMARCHY_COMPUTE_BARRIER=1 (lighter pipeline barrier for
  *detected* hazards) does NOT fix it. Conclusion: the dependency tracker
  emits NO barrier for the in-place iterative state-write edge (delta-scan
  writes state[i] in place; successive scans race). Submission-boundary
  serialization masks it; a pipeline barrier for an edge that was never
  registered does nothing. asahi's scheduler happens to serialize these
  dispatches, masking the latent bug; ANV's more-parallel scheduler exposes it.
- FIX DIRECTION: register the in-place (read+write same buffer) access as a
  RAW/WAW hazard so record_dependency_barrier fires between scan dispatches,
  on ANV/discrete. Real driver-scheduler correctness fix.
