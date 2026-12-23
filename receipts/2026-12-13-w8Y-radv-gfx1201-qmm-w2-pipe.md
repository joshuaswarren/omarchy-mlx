# w8Y: W2 software-pipelined Q4 GEMV loads — RDNA4 latency-bound fix

## Claim

The fused-epilogue Q4 GEMV W2 kernels (`QMM_W2_UPFRONT`) issue each
iteration's weight/scale/bias/x loads, wait on them, then run the fma
block — a serial load→wait→math chain with no cross-iteration
pipelining. At ~8 serial iterations per row each lane hides at most one
DRAM latency at a time: measured effective bandwidth ~130 GB/s
(ResNorm D4096) vs ~300 GB/s on the "Upfront" multi-load kernels, with
lanes-in-flight conserved (~64k). The binding constraint is
loads-in-flight per lane, not occupancy or dispatch geometry — the
R2S16 geometry falsification (same 64k lanes, slower) already proved
that.

`QMM_W2_PIPE` double-buffers the loop: iteration 0's loads are primed
before the loop; iteration wi_+1's loads issue BEFORE iteration wi_'s
fma block, so two iterations of DRAM requests stay in flight. The
dot_*/acc_* accumulation order, input_sum, and all fma operands are
identical to the serial loop — 0-ULP by construction; only load issue
timing moves.

New instantiations:
- `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2` — **default ON for
  RADV GFX1201** (env `MLX_OMARCHY_RESNORM_D4096_P2=0` veto, =1 opt-in
  elsewhere).
- `QmmVecQ4SwigluBF16R2S32W2FastP2` — **removed from this PR**:
  falsified for perf AND the serial R2S32 tile is never admitted on
  lavapipe, so no CI runner can enforce its dispatch (a `kernels=[]`
  gate would be hollow). The arm stays in branch history / on
  `w8y/qmm-swiglu-r2s32-p2`-style side branches, env-gated off.

## Numbers (RX 9070 RADV GFX1201, Mesa 26.3.1, aarch64)

Paired same-process ABBA — one process, 16 interleaved rounds
(0,1,1,0 ×4), env toggled via putenv per round, greedy sampling,
per-round output sha. Model: Qwen3.8-9B-mlx-4Bit, 96-token decode,
clean GPU.

ResNorm D4096 arm (`MLX_OMARCHY_RESNORM_D4096_P2`):

| metric | serial (819) | pipelined (1490) |
|--------|--------------|-------------------|
| calls  | 49664        | 49664             |
| avg ticks/call | 6800.4 | 6406.7 (−5.79%)   |
| wall tps (per-round) | ~49.3 | ~50.2 (+1.8%) |
| interleaved pairs | — | 8/8 positive |
| greedy digest | 64783d4475f8 | 64783d4475f8 (identical) |

Earlier arm on the same method: +2.45% wall, 8/8, identical digests.
ResNorm is ~25.6% of decode GPU time; SwiGLU ~24.3%.

SwiGLU arm (`MLX_OMARCHY_SWIGLU_P2`) — FALSIFIED for perf: kernel
dispatches and digests are identical, but per-call ticks go the wrong
way (P2 12610 vs serial 12491, ~+1%). The gate+up double prefetch set
(~24 regs/lane vs ~14 for ResNorm) likely costs register
pressure/occupancy at 1024 lanes; latency-hiding doesn't pay for
itself. Variant was dropped from this PR after the falsification -
a kernel no CI runner can enforce only adds unverifiable surface. Scope note: the serial swiglu build lacks
`QMM_W2_UPFRONT`, so this variant pipelines the strided k-walk only -
the row-level `Q4_ROWS` loads are not double-buffered.

## Methodology notes

- Same-process env-toggle ABBA only (process-per-leg ABBA is
  untrustworthy — clock banding), greedy digests as parity proof.
- Per-kernel attribution via MLX_OMARCHY_GPU_PROFILE ndjson byte-offset
  slicing per round (offsets recorded pre-round, parsed post-exit —
  mid-process truncation leaves sparse holes).

## Falsified siblings this sweep

- `RESNORM_D4096_R2S31` (T512, 62-col): divergent digest on all
  on-rounds — same class as the MIDSB falsification (RADV codegen
  doesn't preserve the G14C 0-ULP claim). Do not admit.
- `Q4_TOP1_GEMV` (fused lm_head top-1): identical digests, neutral
  wall (4/8). Falsified for perf.
- `SWIGLU_P2`: identical digests, ~+1% per-call. Falsified for perf;
  removed from this PR (not lavapipe-admissible, so unverifiable).
- `LM_R2S32` (lm_head R2S32W2FastB1): +1.35%, 8/8, identical —
  measured win, NOT in this diff (separate arm; kernel routing change,
  not pipelining).

Author-Model: devin/swe-2-high
