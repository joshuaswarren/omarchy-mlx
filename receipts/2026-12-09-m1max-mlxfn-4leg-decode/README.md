# Imported-graph step runners vs stock Python decode — 4-leg ABBA on G13C

Decode comparison for P0 #10749: the same two `mx.export_function` graphs
(prefill + position-free step, `step(tok, pos, *state)`) replayed by four
runners — stock `mlx_lm` Python (`generate_step`), C++ `mx.import_function`,
Zig, and Rust (the last two through `ffi/mlx_step.cpp`) — on
Qwen3.8-2B-mlx-4Bit, 32 greedy tokens.

- Source commit: `w91/10749-step-runner-shootout` @ `b974bdf51`
  (+ `c46cbe1a9` for `abba.sh`, timing harness only)
- Build: `scripts/prepare-mlx.sh` tree, incremental `libmlx.so`
  sha256 `d07b75eab97561f83768f728ac5ec52ebdcf49c47a22e2f29b3d24f6924011b1`
  (venv RECORD does not cover the hand-installed .so — provenance
  "mismatch" is the point: the .so carries the two new patches)
- Chip: Apple M1 Max (G13C C0), 16-inch, Omarchy Linux
- Driver: Borealis (Honeykrisp lineage), Mesa 26.3.0-devel; subgroup 32
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (plan's pinned Qwen reference),
  snapshot under `~/.cache/huggingface/hub`
- Harness: `tools/step-shootout/abba.sh` — legs interleaved
  P,C,Z,R then R,Z,C,P under `flock /tmp/m1-gpu.lock`; graphs exported once
  (`out/prefill.mlxfn`, `out/step.mlxfn`, 48 state arrays)

## Command

```
cd tools/step-shootout && bash abba.sh
```

## Result

All 8 legs emit bitwise-identical token ids (argmax stream identical to the
`python_step.py verify` imported-graph reference; `verify-ids.txt`, and the
per-leg ndjson `id` sequences hash identically).

Per-step `wall_ms` is GPU-synced in every leg (token id is materialized each
step). Steady-state is the median of steps i>=2; warmup is the first
outlier step (prefill + imported-graph compile for natives, prompt prefill +
eager compile for stock python inside `next(gen)`).

| leg    | steady med ms/tok (A / B) | warmup ms | decode-loop wall ms/tok |
|--------|---------------------------|-----------|--------------------------|
| python | 5.516 / 5.470             | 464 / 455 | 19.69 / 19.35            |
| cpp    | 8.620 / 8.901             | 415 / 330 | 21.42 / 18.80            |
| zig    | 8.558 / 9.142             | 614 / 238 | ~27.7 / ~16.5            |
| rust   | 8.017 / 8.343             | 520 / 518 | 24.31 / 24.34            |

## Reading

- The graphs are functionally equivalent: four independent drivers replay
  the imported step function bit-for-bit for 32 tokens.
- Steady-state the imported replay is ~3.1-3.6 ms/tok slower than stock
  eager Python — the gap is host-side replay cost (per-call tape planning +
  per-node dispatch through `ImportedFunction`), not GPU throughput. The
  pre-PR numbers that led here: imported tape 728 nodes (48 gemv folds,
  0 swiglu) -> 524 nodes / 96 folds / plan-cache hit after the
  identity-broadcast collapse + concat-KV key mask; stock eager tape is 534.
- Warmup is one-shot: ~250-600ms per native process for first
  `ImportedFunction` call (deserialised graph compile) vs ~450ms inside
  stock python's first `next(gen)`.
- Decode-loop wall (mean incl. the warmup token) is warmup-dominated; the
  honest per-token comparison is the steady-state median column.
