# NVFP4 gather_qmm + Inkling SwiGLU dispatch-fold — receipt

Pair-fusion of the lanes gather kernel: one
`GatherQmmNvfp4L8S8SwigluBF16`/`L16S8SwigluBF16` dispatch (id 1136)
replaces `GatherQmmNvfp4L*S8BF16` + `InklingSwigluInterleavedBF16` for
decode-shaped (m==1) MoE gate_up projections. Each lane-group owns one
(gate,up) row pair on a shared x stream; `bf16_round_f32` on both
accumulators before the epilogue gives 0-ULP parity with the deleted
bf16 boundary. Epilogue is byte-identical to
`inkling_swiglu_interleaved.comp` (`g_cap=tanh(g/α)*α`,
`u_cap=tanh(u/β)*β`, `sig=1/(1+exp(-g))`, `out=g_cap*sig*u_cap`).

- Source commits (ancestors of PR head `0dbb90e28`): `858b6c337` (fold),
  `f0f6433c8` (route test + anchor fix), `3ba2e65f8` (receipt),
  `86f875650` + `e7b3a6ca3` (review fixes: replay/plan-cache, fold-attr
  hashing, receipt scrub), merge `0dbb90e28` onto main `1b05880a6`.
  Timings/profiles were taken at pre-rebase `6c3dd53e3` — the rebase
  and review fixes touch plumbing, tests, and plan-cache keying only;
  the shader and dispatch contract are unchanged.
- Route gate: tail `fast::InklingSwigluInterleaved` (1-input, bf16);
  producer `GatherQMM` single-use bf16 same-stream; nvfp4 bits=4 gs=16
  transpose; 5–6 inputs (has_gs); x bf16 m==1; lhs/rhs uint32; scales
  uint8; k%64==0, k≥64; n even; lanes mode ∈ {8,16}; sb16/int16/shuffle
  caps; binding_limit ≥ 7. Default ON; `MLX_OMARCHY_INKLING_SWIGLU_FOLD=0`
  vetoes.
- Chip: Apple M1 Max (G13C C0) via asahi ICD, Borealis driver
  (Mesa 26.3.0-devel git-a47a8a6766), kernel 7.3.0-2-20261110.1-lab-ARCH,
  subgroup 32. Device confirmed by profiler meta record.
- Model: `inkling-mini-trimmed` (Inkling-2-Mini
  bf16 / nvfp4 MoE), index sha256
  `6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5`.

## Fix found by the route test

The eager-fold prescan gate requires an anchor op; a bare
`GatherQMM → InklingSwigluInterleaved` tape had none, so the fold never
engaged outside model-sized tapes. `fast::InklingSwigluInterleaved`
added to the anchor list (`fused_chain.cpp`).

## Tests (on-device, ctest `omarchy_sdpa_split_tests`)

- `omarchy inkling fused convres/router route contract`: PASS at
  default budget, `MLX_OMARCHY_BINDING_LIMIT=8`, `=6` (convres fused
  apply 9 bindings, router fused topk 7, gather+swiglu fold 7; all take
  unfused routes under shrunken budgets; veto envs verified).
- Whole binary: 33/33 cases, 374,388 assertions. Includes fixes to 7
  pre-existing assertions written before the fused-apply landed
  (split route is 1 dispatch at blimit≥9, 2 below) — they only failed
  on a real-GPU host; CI profiles run `convres_split=false`.

## Generation A/B (32 tokens, same prompt)

Fused vs `MLX_OMARCHY_INKLING_SWIGLU_FOLD=0`: **token-identical**
output, coherent. Decode 60.9 vs 62.3 tok/s single runs; earlier
interleaved 128-token ABBA: 47.73 vs 47.68 avg — parity within noise.

## Dispatch + GPU profile

`MLX_OMARCHY_TRACE_DISPATCH` (32-token generate): 48,876 vs 50,387
dispatches (−1,511, −3.0%). Kernel 1136 fired 1,496×;
`InklingSwigluInterleaved` dropped 1,632 → 136 (residual =
prefill-shaped m≠1, correctly gated out); unfused `GatherQmmNvfp4` halved
2,992 → 1,496 (down-proj gathers unaffected).

`MLX_OMARCHY_GPU_PROFILE` ndjson (diag wheel `+diag.f0ec2f8`, fold code
identical to the commits above), summed GPU ticks per kernel over one
32-token run:

| kernel | fused run | unfused run |
|---|---|---|
| `GatherQmmNvfp4L8S8SwigluBF16` | 1,408× 207.78ms (147.6µs) | — |
| `GatherQmmNvfp4L8S8BF16` | 1,408× 115.00ms | 2,816× 304.06ms |
| `InklingSwigluInterleavedBF16` | 128× 0.82ms | 1,536× 10.14ms |
| run total | 1,219.4ms | 1,209.9ms |

Honest read: the fused kernel costs ~148µs vs ~115µs for the unfused
gather+swiglu pair on G13C (+29% GPU ticks on that op) — the
pair-accumulator layout pays for itself in dispatches (−3.0%) and the
eliminated bf16 gate_up round-trip, not in GPU time. Net wall-clock:
parity, same profile as #1792.

## Reproduction

Environment: Python 3.14 venv, installed
`libmlx.so` built from the pushed branch head (incremental build,
installed by copy); diag profiles from extracted wheel
`mlx_omarchy-0.32.4.dev202612051133+diag.f0ec2f8` via PYTHONPATH
overlay (extracted wheel dir).

```bash
# A/B generation (token-identical check)
python -m mlx_lm generate --model inkling-mini-trimmed \
    --prompt "Write a haiku about autumn rain" --max-tokens 32
MLX_OMARCHY_INKLING_SWIGLU_FOLD=0 python -m mlx_lm generate --model ... (same args)

# dispatch histograms (stderr "[rtmod] DISPATCH kernel=<id>")
MLX_OMARCHY_TRACE_DISPATCH=1 python -m mlx_lm generate ... (same args)

# per-dispatch GPU ticks
PYTHONPATH=<diag-wheel-dir> MLX_OMARCHY_GPU_PROFILE=w85-prof-fused.ndjson \
    python -m mlx_lm generate ... (same args)
MLX_OMARCHY_GPU_PROFILE=w85-prof-unfused.ndjson \
    MLX_OMARCHY_INKLING_SWIGLU_FOLD=0 python -m mlx_lm generate ... (same args)

# route contract (three binding budgets; build: .work/build-doctest)
omarchy_sdpa_split_tests \
    --test-case="omarchy inkling fused convres/router route contract"
MLX_OMARCHY_BINDING_LIMIT=8 omarchy_sdpa_split_tests \
    --test-case="omarchy inkling fused convres/router route contract"
MLX_OMARCHY_BINDING_LIMIT=6 omarchy_sdpa_split_tests \
    --test-case="omarchy inkling fused convres/router route contract"

# whole-binary regression on device
omarchy_sdpa_split_tests   # 33/33 cases
```

Artifacts in this directory: `w85_final_fused.txt`,
`w85_final_unfused.txt` (raw per-dispatch ndjson omitted from the
tree; the summary table above holds the aggregate).
`w85_final_unfused.txt`.

## Device reopen

Vulkan device reopened cleanly after the runs: a fresh
`python -c "import mlx.core; ones(4x4).sum()"` on the asahi ICD
evaluated without error. The A/B used four back-to-back fresh
processes (separate VkInstance each) with no degradation and no
fence/reset observed. Thermal procedure: short runs (<=~30 s each),
ambient lab, ticks are device nanoseconds (period_ns=1.0).

## Firmware identity

asahi kernel driver (kernel 7.3.0-2-20261110.1-lab-ARCH) + Mesa
26.3.0-devel Borealis userspace; conformanceVersion 0.0.0.0;
deviceUUID 85590052-6545-5131-7ee3-ec4cac275e70.
