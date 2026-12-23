# call_chain persistent token pool (default-on) + opt-in fence-driven early kick

Date: 2026-12-16. Host: jw14m2-linux (M2 Max 96 GB, Asahi Linux
`7.3.0-2-20261110.1-lab-ARCH`), devices: `AMD Radeon RX 9070 (RADV GFX1201)`
(RADV, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`,
PCI 0001:05:00.0 1002:7550) and `Apple M2 Max (G14C B1)` (Honeykrisp,
`asahi_icd.aarch64.json`). Build: fresh worktree off `origin/main`
`3b0e814ec` (#2462); before = release wheel
`0.32.4.dev202612160320+3b0e814ec`, after = same tree +
`6cd69bc9d` (this change), release wheels
`0.32.4.dev202612160325+3b0e814ec`. The two sides' `libmlx.so` sha256
differ (`f1aaa07b…` vs `c890687b…`), so the A/B proves two builds.

## Profiling first (RSI-1 #12799 rule)

`MLX_OMARCHY_GPU_PROFILE` NDJSON from the built-in Vulkan harness on
RX 9070, Qwen3.8-9B-Distill-mlx-4Bit, 64 greedy tokens
(`scripts/bench_decode.py`, wheel `…+diag.3b0e814`): decode region
= 13662 dispatches / 112 submissions, GPU busy 1.284 s of 1.487 s span
(86.4% — decode is GPU-bound, not host-bound). Kernel census by GPU
time: QmmVec family ≈ 64% (`QmmVecQ4ResNormVec4…D4096P2` 22.6%,
`QmmVecQ4Swiglu…` 21.7%, `QmmVecQ4MultiSubgroup…` 15.1%,
`QmmVecQ4WordSubgroup…` 5.1%). Submission counters: 1942 submits total,
~1.75/token in decode; join waits dominate the load phase only.

## Change

`import_replay::call_chain` (`overlay/mlx/backend/omarchy/fused_chain.cpp`):
1. Persistent per-entry token snapshot pool (`Entry::tok_pool`,
   `chain_len` buffers) replaces one `allocator().malloc()` per copy
   per call. Reuse is ordered by the stream's in-order timeline wait.
2. Early kick: when the completion timeline (hardware fence) shows the
   queue drained (`drained_value() >= last_submitted_completion()`), the
   open copies commit immediately instead of waiting for the flush
   budget. Scheduling-only like every kick (proofs/Replay.lean
   kick_order), so token parity is structural. Default-on, no env flag.

## Matched ABBA (step-shootout `step_cpp`, K=8 chained call_chain,
Qwen3.8-2B-mlx-4Bit snapshot 0867d98b, cap 512, 257 greedy tokens,
8 interleaved legs per device, mean wall_ms over `chained:true` rows)

| device | before tok/s (4 legs) | after tok/s (4 legs) | delta |
|--------|----------------------|---------------------|-------|
| RX 9070 GFX1201 | 138.81 (138.90/138.96/138.72/138.65) | 138.53 (138.88/138.14/139.04/138.05) | -0.2% |
| M2 Max G14C | 135.64 (135.86/135.96/136.07/134.69) | 135.80 (136.05/135.41/136.42/135.32) | +0.1% |

Kick census (`MLX_OMARCHY_REPLAY_DEBUG=1`, 64 tokens, K=8, RX 9070):
53 kicks before, 53 after — the chain already commits at the GFX1201
budget boundary on every copy, so the fence-driven early kick adds no
kick in steady state; the pool removes the per-copy host allocations.
Both deltas are inside leg noise (±0.5%).

## Parity

M2 Max (deterministic path): all 8 legs identical generated ids,
sha256 `e8461514d051…` — exact token parity before/after.
RX 9070: the exported-graph replay path is nondeterministic across
processes on RADV at baseline (two before-wheel legs diverge from token
0), so cross-process id comparison there is not meaningful; the stock
`bench_decode.py` path is deterministic on the same host
(ids sha256 `8a093bdaab75c683` twice). The change is
scheduling/allocation-only, so it cannot alter values.

## Verdict

Shipped as a default-on allocation-hygiene fix: the persistent
token pool (two alternating pools per entry after review) removes the
per-copy host allocations. The fence-driven early kick is opt-in via
MLX_OMARCHY_CHAIN_KICK_EARLY=1 — the census above shows it fired zero
times on RX 9070 and no regime has measured a gain, so it stays off
until one does. The measured #1 RX 9070
decode bottleneck remains GPU kernel time in the QmmVec family (86%
GPU busy, ~64% QmmVec) — that needs a shader-level RDNA4 qmm_vec change,
not a scheduling patch; follow-up.

## Revision (wAY, review fixes)

- Token snapshots now come from two alternating pools per entry, so a
  call's returned token arrays stay valid until the second following
  `call_chain` on the same entry (previously they were overwritten by
  the very next call). Documented in `fused_chain.h`; regression test
  `chained replay token outputs survive the next call` in
  `test_runtime.cpp`.
- The fence-driven early kick is now opt-in via
  `MLX_OMARCHY_CHAIN_KICK_EARLY=1` (off by default): the receipt above
  shows it fired zero times on RX 9070 and no regime has measured a
  gain. The allocation pool stays default-on.
- `proofs/verify_pin.py` re-pinned for `fused_chain.cpp` and
  `fused_chain.h`, then rebased onto main f40b5615 where the pin set
  had already moved (`primitives.cpp`, `device.h` ff238c83 via
  #2466/#2467) — conflict resolved keeping main's digests for files
  this branch does not touch. `lake build` in proofs/: 5 jobs, clean — the Lean model
  (`kick_order`/`kicked_tape`, arbitrary segmentation) was re-read and
  still covers the loop; the early kick is scheduling-only and the
  pool change does not alter the recorded tape.
