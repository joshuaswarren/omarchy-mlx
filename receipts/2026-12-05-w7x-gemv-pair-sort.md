# w7X: GEMV split-pair width-ordering — decode −2.2%, ids identical (PR #1816)

Change: `fused_chain.cpp` sorts each ≤4-member GEMV window by descending
output width before the balanced stride-2 pair split, so a tape-ordered
`[2048, 16, 16, 6144]` GDN in_proj window pairs as `[6144,2048] + [16,16]`
instead of failing both stride-2 probes and dispatching all four singly.

## Environment

- Host: `jwm2-linux` (Apple M2 Max, G14C B1), kernel `7.3.0-6-1-egpu-ARCH`
- Vulkan device: Apple M2 Max (G14C B1) via Borealis/honeykrisp,
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`
- Wheels (A/B rule satisfied — stamps asserted distinct, provenance `match`
  against RECORD on both arms):
  - base: `mlx_omarchy 0.32.4.dev202612051431+433b2dc` (parent of PR head)
  - pairsort: `mlx_omarchy 0.32.4.dev202612051425+049f483` (PR #1816 head)
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`
- Harness: `~/scratch/w7x-par96arms/probe2.py` — 512 random ids (seed 292),
  `prefill_step_size=512`, 32 decode tokens, sha256 of emitted ids, real
  wall timings, no GPU profiler. Cloned production venvs swapped per wheel.

## Method

`run-ps-ab.sh`: 3 rounds × {base, ps} interleaved under `/tmp/m2-gpu.lock`,
each arm running 3 reps in-process. rep0 carries first-process shader
compile; warm cells (rep1, rep2) are the steady state.

## Results

| round | base decode (ms/32tok) | ps decode (ms/32tok) | Δ |
|---|---|---|---|
| r1 med | 107.5 | 104.9 | −2.6 |
| r2 med | 107.8 | 105.2 | −2.6 |
| r3 med | 107.3 | 105.6 | −1.7 |

- decode median: base **107.5** → ps **105.2 ms/32tok** = **−2.2%**
  (~72µs/token; ~34 fewer serialized tiny dispatches/token)
- warm prefill median: base 478.6 → ps 475.3 ms — noise (change is in the
  decode GEMV path only)
- `ids_sha`: `3eb8025d80c0` in every cell of both arms (18/18 identical) —
  pure dispatch-planning change, no numeric drift

## Interpretation

Buffer-mode (`MLX_OMARCHY_GPU_PROFILE_DISPATCH=0`) census on the same host
measures decode at 91% GPU-execution-bound (782ms device-busy of 861ms
wall, ~6.34ms contiguous device span/token, 28ms inter-submission idle).
Dispatch-count reduction therefore yields a small wall win — the removed
kernels were ~11µs of work each plus intrinsic serialization — matching the
measured ~2%. Earlier per-dispatch-mode "41% idle" was a profiler
instrumentation artifact (the mode inserts a barrier + 2 timestamps per
dispatch; corrected and reported separately).

## Command

```bash
# on jwm2-linux
bash ~/scratch/w7x-par96arms/mk-ps-venvs.sh   # clone prod venv ×2, install each wheel via `python -m pip`
bash ~/scratch/w7x-par96arms/run-ps-ab.sh     # interleaved A/B under /tmp/m2-gpu.lock
```

Raw log: `~/scratch/w7x-par96arms/out-psab.log` (jwm2).
Buffer-mode census: `~/scratch/w7x-par96arms/out-prof/profile-buf.jsonl` +
`markers-buf.jsonl`; wave diag `census3-wave.err`.
