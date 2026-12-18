# G14C (Apple M2 Max, Borealis): compute-scope dispatch barriers are a small win

**Result.** Routing G14C through `select_compute_barrier` — a COMPUTE_SHADER to COMPUTE_SHADER barrier for
dispatch-only hazards instead of the full ALL_COMMANDS memory barrier — is a verified positive on the M2 Max, but a
small one: **+0.44% mean / +0.33% median** decode tok/s on the canonical Qwen3.8-2B-4Bit recipe, 8 of 10 interleaved
ABBA pairs positive, greedy ids identical in all 40 legs (`d2911863770a7bee`).

This is nothing like the precedent that motivated it. The same switch took the RTX 5060 Ti (Qwen3-4B) from 98.76 to
124.22 tok/s and was admitted for G18G pending its staged ABBA. On G14C the barrier *command* was never the cost: the
profiled record stream shows dependent dispatches ~29us slower than independent ones, but consecutive
bottom-of-pipe deltas measure kernel duration, not barrier overhead — the bar=1 records are simply the big QMM
matvecs that carry real dependencies. The full-barrier command adds a small fixed cost that the narrower barrier
removes; the serial dependency drain remains either way.

## What changed

- `overlay/mlx/backend/omarchy/device_local_activations.h`: `select_compute_barrier` now admits device names
  containing `G14C` alongside discrete GPUs and G18G. Comment records this receipt. `MLX_OMARCHY_COMPUTE_BARRIER`
  still overrides in both directions.
- One-line gate change; no shader, encoder, or planner code touched.

## Environment

- Host: m2-host (Apple M2 Max, G14C B1) on Linux, Borealis AGX Vulkan driver (Mesa 26.3.0-devel, Honeykrisp-derived).
- Wheel: `mlx_omarchy-0.32.4.dev202612180823+diag.b022b97` (diag build of `b022b97c`); the two arms differ only by
  `MLX_OMARCHY_COMPUTE_BARRIER` unset vs `=1` — the `=1` arm is exactly what the new default produces.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot `0867d98b`, prompt "What is the capital of France?",
  `--raw-prompt --tokens 32`, `MLX_DISABLE_COMPILE=1`, under `flock /tmp/m2-gpu.lock`.

## Data

`data/abba.out` — 10 pairs in `A1 B1 B2 A2` order per pair (ABBA inside each pair), each leg printing
`decode_tps` and `ids_sha256_16`.

| | tok/s |
|---|---|
| A (full barrier), median of 20 | 162.37 |
| B (compute barrier), median of 20 | 162.91 |

Per-pair B-A diffs (tok/s): -1.98, +0.90, +0.28, +1.93, +3.17, +0.20, +0.27, +1.53, -0.30, +1.14;
median pair diff +0.59. All 40 ids digests `d2911863770a7bee`.

## Falsified along the way (this lane)

- **CastBoolF32 "wall"**: profiler records showed 5492 records labeled `CastBoolF32` at ~88% of record time. Column
  misread — `op` is `params.operation` (a QMM mode code), `e` is the kernel index; the true kernel histogram is
  `QmmVecQ4*` matvecs and zero real bool-to-float casts exist in decode. A `MLX_OMARCHY_CAST_TRACE` diag build
  confirmed: traced casts on a direct astype, zero lines during decode.
- **Swiglu variant R2S32** (`MLX_OMARCHY_SW_R2S32=1`): single leg +1.1%, proper 8-pair ABBA a wash (~160.8 vs
  ~161.4). P2 twin clearly worse (141 vs 161). R1S8 worse. The G14C defaults in `device.h` were already ABBA-tuned.
- **Per-kernel variant space**: exhausted for this workload; `QmmVecQ4ResNormVec4`, `QmmVecQ4Swiglu`,
  `QmmVecQ4MultiSubgroup`, `Batch6R2S8` and the lm_head B1 tile all run at their selected defaults.

## What remains open

- Decode is serially dependency-bound: ~210 dispatches/token, each gated by a real buffer-range dependency;
  GPU busy time approximately equals wall time. Remaining levers are fewer dispatches (deeper fusion across the
  QMM/elementwise boundary) or faster small-kernel ramp — both larger projects than a gate change.
- Four `AnyAllBool And` host-visible stalls (~1.4 ms each) fed by `Abs` + `CompareBF16 Less` on a ~7.9M-element
  tensor: the one-time greedy-embedding finiteness check in `mlx_lm/generate.py` (`_greedy_high_bits` init), not
  per-token work.
- The 2276 `CastBoolF32` profile *records* in the diag wheel (imported-graph/pending-node flush emit `d` records
  without re-running the C++ dispatch sites) remain a profiler-attribution artifact worth a profiler fix, not a
  decode cost.
