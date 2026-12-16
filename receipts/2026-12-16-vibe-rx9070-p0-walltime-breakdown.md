# RX 9070 (GFX1201) decode wall-time breakdown: GPU timeline saturated by the serial dispatch chain; buffer-scoped barrier lever falsified

Date: 2026-12-16. Host: jw14m2-linux (Asahi Linux `7.3.0-2-20261110.1-lab-ARCH`,
AMD Radeon RX 9070 Navi 48 `0001:05:00.0` 1002:7550 rev c3, RADV GFX1201,
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`, USB4 eGPU).
Model: `models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit`, 64 greedy tokens via
`scripts/bench_decode.py --raw-prompt --tokens 64`, `MLX_DISABLE_COMPILE=1`,
`MLX_OMARCHY_DEFER_TOKENS=0`. Worktree `rx9070-p0-wall` off `origin/main`
`99906ea3c`; diag wheels `+diag.99906ea` (before `...1152`, after `...1223`).

## Per-token wall breakdown (the #2483 hypothesis, measured)

Steady-state decode: **65.6-72.5 tok/s (13.8-15.2 ms/tok)** across runs. Host step
timeline (`MLX_OMARCHY_STEP_TIMELINE`) over the 52 steady decode steps plus GPU
profile (`MLX_OMARCHY_GPU_PROFILE`), per token:

| component | ms/tok | share |
|---|---|---|
| host command/tape walk (tape_iter+eval_node+fusion_check ~2.0, wave_emit 0.2, desc_write 0.05, vkQueueSubmit 0.02) | ~3.5 | ~24% |
| host wait on the token's timeline event (event_wait/vkWaitSemaphores) | ~10.3 | ~72% |
| misc (drain_through, noncoherent flush, Python) | ~0.5 | ~4% |

Inside the 10.3 ms wait the GPU timeline is **saturated**: per-dispatch GPU
timestamp brackets sum to ~**14.46 ms/tok** against a ~14.57 ms/tok period —
**~99.2% GPU-occupied**, ~0.106 ms/tok of true inter-dispatch gap. The host is
blocked on a busy GPU, not an idle one. (Correction: an earlier draft reported
1.34 ms/tok = 8.4% GPU-busy / ~91% of wall outside kernel execution. The
profiler emits raw timestamp ticks and GFX1201's `period_ns` is 10.0 — the
kernel-sum treated tick deltas as nanoseconds, understating kernel time ~10x.
The host-side table above is unaffected; the #2483 "86% non-GPU wall"
framing measured host-observed wait, which is real but is wait *on* GPU work.)
168 dispatches/token; the wave scheduler degenerates to **168 waves** (every
node its own wave, all RAW: `[wave-diag] nodes=168 waves=168 ... raw=167`),
i.e. one compute-scoped barrier per dispatch (12641 emitted / 13639 dispatches).
Submissions: 1/token in decode, vkQueueSubmit host cost 15-19 us, inter-submit
GPU gap p50 1.13 ms. No per-token copies/fills/readbacks beyond the token item.

## Levers measured this session (all on the 64-token greedy bench)

| lever | result | verdict |
|---|---|---|
| `MLX_OMARCHY_DEFER_TOKENS` 0/8/16 (deeper generate-loop pipelining) | total wall 15920/15752/15770 ms; 72.5/66.7/70.1 tok/s | falsified — the per-token wait is not hidden by lookahead; ids identical |
| `MLX_OMARCHY_WAVE_SCHED` 0 vs 1 | 65.0 vs 65.3 tok/s | neutral |
| `MLX_OMARCHY_COMPUTE_BARRIER=0` (full ALL_COMMANDS barriers) | 66.2 vs 71.4 tok/s | compute-scoped barrier already worth ~7%; default correct |
| diagnostic `MLX_OMARCHY_NO_BARRIERS=1` (UNSAFE, wrong ids `fd39b846…`) | 95.8 tok/s (10.4 ms/tok) = **+34% ceiling** | barrier execution cost ~3.6 ms/tok is real but not safely removable |
| **buffer-scoped compute barriers** (VkBufferMemoryBarrier on tracker hazard ranges, default-on candidate) | 12-leg interleaved ABBA: before 69.66 vs after 69.37 tok/s = **-0.41%**, all 12 legs ids sha256 `deea6e6347ce531d` (0-ULP) | **falsified — not shipped**; barrier cost is execution-dependency drain, not memory-scope flush |

## Conclusion

Decode wall is a saturated GPU timeline: ~14.5 ms/tok of dispatch brackets
containing ~3.6 ms/tok of barrier execution drain (168 serial RAW barriers)
plus kernel execution and per-dispatch launch/serialization, while the host
contributes ~3.5 ms/tok of tape walk and ~10.3 ms/tok blocked on the token's
timeline event. None of the host-side/scheduling levers
tried (pipelining depth, wave sched, barrier scoping) moves wall clock >= +2% at
0-ULP on GFX1201; the unsafe no-barrier ceiling (+34%) shows the remaining head
room is GPU-side per-dispatch serialization, which needs dispatch-count
reduction (fusion), not scheduling. Shipped as receipts only.

## Gates

`proofs/verify_pin.py`: 11 source pins match (clean `99906ea3c` tree).
`scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
`pytest tests/test_defer_tokens_guard.py tests/test_fused_parity_gate.py
tests/test_mlx_provenance.py tests/test_bonsai2_admission_pin.py`: 47 passed.
`bench_decode.py --self-test`: OK. 0-ULP: all 12 ABBA legs + baseline runs share
ids sha256 `deea6e6347ce531d`.
