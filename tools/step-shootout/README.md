# step-shootout — zero-Python-per-token step runners (C++ / Zig / Rust)

Contract (issue #10749): three native step runners call the SAME omarchy-mlx
Vulkan model/weights as stock Python, produce bitwise-identical token IDs, and
report matched A/B wall ms/token, host overhead ms/token, and tok/s.

## Design

- `python_step.py` loads the plan's Qwen reference model via stock `mlx`, wraps
  the one-token decode step in `mx.compile`, and serializes it with
  `mx.export_function` to `out/step.mlxfn`. It also runs the stock-Python
  greedy decode leg (the A side) and writes `out/python-*.ndjson`.
- `ffi/mlx_step.{h,cpp}` builds `libmlxstep.so`, a thin C ABI over
  `mx::core::import_function` + greedy argmax/sampling. One exported step call
  per token: inputs `(token_id, pos)` (plus KV-cache state arrays), output next
  logits. Zig and Rust link this shim; C++ may call mx:: directly.
- `runner.cpp`, `runner.zig`, `runner.rs` — the three native drivers: identical
  greedy loop, identical timing instrumentation, NDJSON out.
- `run-m1.sh` — `flock -w 2400 /tmp/m1-gpu.lock`, provenance line
  (`scripts/mlx_provenance.py`), wheel-stamp A/B assert, builds all runners,
  runs all four legs, writes `out/`.

Because every native runner replays THE SAME serialized compiled graph,
token-ID equality is a property of the artifact, not of each runner's math.
Host-side differences are isolated to loop/FFI/timing — exactly the "outer
Python graph-building and dispatch loop" cost the issue targets.

## Graph-replay prototype (item 4)

CUDA-Graphs-style command-buffer replay inside `libmlx.so`, transparent to
user code: record the Vulkan submission stream for a repeated decode-step
shape in the omarchy backend and re-submit the recorded buffer, patching only
changing inputs. Lives in `overlay/mlx/backend/omarchy/` (reuses the imported
`.mlxfn` graph as the record key first, then generalizes).

## Queue discipline

GPU legs run ONLY under the host queue on the target machine:
`flock -w 2400 /tmp/m1-gpu.lock`. Never unqueued. Same physical host for all
legs of a comparison; never mix M1 vs M1 Max denominators.
