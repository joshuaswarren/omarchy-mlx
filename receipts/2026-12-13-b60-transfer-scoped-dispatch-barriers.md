# Receipt: transfer-scoped dispatch barrier kind (Arc Pro B60 / BMG G21)

Date: 2026-12-13
Lane: w92
Device: Intel(R) Arc(tm) Pro(tm) B60 Graphics (BMG G21), xe driver, jw16mbp1-linux
Worktree head: `w92/transfer-scoped-barriers` (`0208201f3` on `7bd0680d2`)

## Question

The decode convoy identified in `receipts/2026-12-13-b60-gather-nvfp4-group4-lanes16.md`
(~961 dispatches/token, ~658 wave-boundary drains/token on the wave scheduler's own
`MLX_OMARCHY_WAVE_DIAG` census — 1.5 nodes/wave, all-RAW edges) pays a drain per
serial position. One avoidable share: `transfer_since_barrier_` promoted **every**
dispatch barrier following any copy/fill/`CmdUpdateBuffer` to the full
`ALL_COMMANDS` form (~15.6 copies/token), regardless of whether the dispatch's
hazard touched the transfer work.

Barrier-kind is a first-order cost on BMG, measured this session:

| knob | decode t/s |
|---|---|
| default (wave sched on, compute barrier on) | 17.39 |
| `MLX_OMARCHY_WAVE_SCHED=0` | 13.02 (−25%) |
| `MLX_OMARCHY_COMPUTE_BARRIER=0` (all barriers full) | 9.30 (−46%) |

## Change

`overlay/mlx/backend/omarchy/encoder.{cpp,h}`:
`transfer_since_barrier_` replaced by `transfer_accesses_`, a log of
`{TrackedRange, write}` recorded per copy src-read + dst-write, fill write, and
inline-update write, in both the direct paths and wave replay.
`record_dispatch_barrier(bool hazard_with_transfer)` takes the full
`record_dependency_barrier()` only when `!compute_barrier() || !head_synced_ ||
hazard_with_transfer`; a compute-scoped barrier re-adds the still-unordered
transfer ranges to `tracker_` (it does not order them). `hazard_involves_transfer`
applies the same RAW/WAW/WAR overlap semantics as `DependencyTracker::needs_barrier`.
`record_dependency_barrier()` and `reset_dependency_tracking()` clear the log.
New counter `barriers_compute_scoped`, exported through the size-probe-guarded
`MlxOmarchyTraceSnapshot` ABI (`trace.h`, `eval.cpp`, `tools/coreml/trace_abi.py`).

## Test

New case `dispatch barriers stay compute-scoped unless the hazard touches
transfer work` in `omarchy_runtime_tests` pins the contract on both the direct
and wave-replay paths: disjoint-copy → compute-scoped; WAW on a copy dst → full;
WAR on a copy src → full; surviving transfer access past a compute barrier →
next touching boundary full. 13/13 assertions green on the internal GPU with
`MLX_OMARCHY_COMPUTE_BARRIER=1` (the case self-skips on parts where
`select_compute_barrier` keeps the full barrier). The suite is not B60-clean
(`bytes_of`/`all_floats` dereference device-local memory; several unrelated
cases SIGSEGV there), so the B60 gate is the decode bench below.

## Measurement

`scripts/bench_decode.py`, model `mlx-community/Inkling-2-Mini-4bit`,
prompt "The capital of France is", `--tokens 16`, env:
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
MLX_OMARCHY_FOREIGN_ICD=1 MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_DEVICE_INDEX=0`.

Wheels: A = `0.32.4.dev202612132109+diag.78f5ae3` (clean `78f5ae3`),
B = `0.32.4.dev<stamp>+diag.76e582aa` (patch). Provenance verified with
`scripts/mlx_provenance.py` per side.

ABBA legs:

| leg | wheel | decode t/s | ids_sha256_16 |
|---|---|---|---|
| P1 | patched (78f5ae3-tree wheel, pre-commit) | 16.98 | 4ecb57dfe7043d2b |
| A1 | baseline 2109 | 17.00 | 4ecb57dfe7043d2b |
| A2 | baseline 2109 | 17.00 | 4ecb57dfe7043d2b |
| B1 | patched +diag.76e582a | 16.94 | 4ecb57dfe7043d2b |
| B2 | patched +diag.76e582a | ~17.06 (58.6 ms/tok) | 4ecb57dfe7043d2b |
| A3 | baseline 2109 | ~16.98 (58.9 ms/tok) | 4ecb57dfe7043d2b |

Means: A ≈ 16.99, B ≈ 16.99 — a wash (drift band this session is ±0.5 t/s).
Every leg is bit-identical (`4ecb57dfe7043d2b`) — the transfer-scoped
barrier choice preserves decode output exactly.

## Mechanism verification

`barriers_compute_scoped` read through the trace snapshot ABI around a
48-token decode on the patched wheel: emitted=33909, skipped=17079,
compute_scoped=32950 — **97.2% of emitted barriers take the narrow
compute→compute form**. The mechanism is engaged as designed; the t/s
delta is ~0 because the flag-era promotions were already rare — the
~15.6 copies/token cluster at submission head (weight/param uploads),
so few of the ~706 boundary barriers/token ever promoted. Forcing
*every* barrier full (`MLX_OMARCHY_COMPUTE_BARRIER=0`, 9.30 t/s) is a
much coarser perturbation — it also defeats the wave-0 batch-head skip
and compacts the tracker differently — so the −46% bound does not
linearly price the flag-era promotions.

## Verdict

Correct, engaged, bit-exact — and a wash on the B60 Inkling-2-Mini
decode workload. The change is a strict refinement (boundaries that do
not hazard on transfer work keep the narrow form; hazards on transfer
work still get the full barrier) and can only reduce over-ordering, but
the convoy cost on this model+part is dominated by serial drain depth,
not barrier access-mask width. Shipped as a precision fix +
observability (`barriers_compute_scoped`) rather than a measured
speedup; the dispatch-serialization finding stands as the real target:
fewer serial positions, not narrower barriers.
