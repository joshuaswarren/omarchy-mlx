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
