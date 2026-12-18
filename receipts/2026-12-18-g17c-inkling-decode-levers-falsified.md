# M5 Max (G17C) Inkling-2-Mini decode: levers measured and not shipped

Receipts-only. Nothing here changes code. Baseline and every arm below were
measured on the M5 Max (G17C) with release wheels built from main
(`6f25127099` code, wheel sha256 prefixes `898bccb1` and `a9209712`), the
plain greedy haiku harness (raw prompt, 64 tokens, ids `f310dfc6130b8d54`),
ABBA, one quiet engine, kernel log free of GPU lines.

## Baseline and the gap to 90 tok/s

- Pipelined step: 11.81 ms (84.7 tok/s). Plain haiku ABBA: 84.81 and
  85.05 tok/s; 85.38 median in the MessageGate arm below.
- 90 tok/s is 11.11 ms per step, so about 0.7 ms (6%) off the step.
- The 74 tok/s figure that appears in earlier prefill-bench decode legs is
  decode after a 2048-token prompt, where attention runs over a long
  context. It is not this baseline.
- Dispatch floor: 3.78 us per dependent 1-element dispatch (1000-dispatch
  chain, ABBA in separate processes, median of 20 synced evals). 953
  dispatches per token at that floor is 3.6 ms of the step. The floor does
  not predict savings from removing a dispatch, see the MessageGate row.
- Host side of one pipelined step: graph build 3.03 ms for 947 dispatches,
  `async_eval` 8.80 ms (the host waits for the GPU there).

## Levers

| Lever | Result | Verdict |
|---|---|---|
| Fused MessageGatePost + RmsNormCast (`MLX_OMARCHY_INKLING_FUSE_MGNORM=1`, last-workgroup tail) | ids `6353f2e84f8d65d5` against `f310dfc6130b8d54` in 6 of 6 legs; decode 83.21 against 85.38 tok/s (0.9745x); 953 to 857 dispatches per token; profiled kernel time 16001 to 15186 us per token but the pipelined run is about 0.3 ms per token slower | not exact, slower |
| Decode nvfp4 gather next-K-step prefetch (`MLX_OMARCHY_GATHER_FP4_W2_PREFETCH`) | 742 against 695 instructions, 123 against 97 registers, 832 against 1024 threads per core; K=1152 call 164.3 against 164.9 us, K=2304 call 3 to 9% slower; outputs bitwise identical | no win, not built into main |
| Decode nvfp4 gather R2S8 in place of R4S8 (`MLX_OMARCHY_GATHER_FP4_R2=1`) | bitwise identical at both K; release micro gate_up 55.42 to 55.01 us (0.9926), down 36.09 to 37.16 us (1.0297); profiled timestamps show R2 faster (0.968 and 0.948), release does not; haiku ABBA x3 85.30 against 84.77 tok/s (0.9937) | no win |
| Graph node removal (parameter views, StopGradient, packed qkvrg check) | 1.0068x and 1.0003x on the M5; host build savings are absorbed by `async_eval` | no win |

Profiled per-dispatch GPU timestamps serialize the GPU and add two
timestamps and a barrier to each dispatch. Three of the four rows above
looked better under the profiler than in the release run. Release ABBA
decides.

## MTP draft-verify on M5 (after the row-exactness fix)

Every leg identical to greedy: haiku 0.824x, chat 0.815x, code (199 tokens)
1.008x. One fixed-length-1 round is 22.41 ms: draft call 0.12 ms,
`async_eval(draft)` 0.58 ms, verify graph build 3.24 ms (mostly hidden behind
the draft), `mx.eval` 17.96 ms, post-sync host work 0.35 ms. The host exposes
about 1.3 to 1.8 ms per round. A 2-row verify GPU step is about 5.4 ms
(profiled) above a 1-row step: expert gather 3983 to 5988 us, router 712 to
2664 us over 240 more dispatches (six kernels in place of one fused router),
dense Q4 2680 to 4015 us.

## Not measured

Whether fewer, larger gather workgroups help the K=1152 call (untested); the
q/k/v message-gate triple batching in the 8 full layers (not built); a
multi-row fused router for MTP verify (not built).
