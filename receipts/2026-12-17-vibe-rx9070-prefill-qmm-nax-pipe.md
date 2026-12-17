# GFX1201 prefill: software-pipelined NAX V2 q4 bf16 kernel (2 wg/CU, LDS 28672 B) FALSIFIED (RSI-1 #12799/#13295)

Part: `AMD Radeon RX 9070 (RADV GFX1201)` eGPU on aarch64 Linux, Mesa RADV
26.3.1, Vulkan apiVersion 1.4.363, `maxComputeSharedMemorySize=65536`,
`maxComputeWorkGroupInvocations=1024`, `subgroupSize` 32..64. Model:
`nvythong/Qwen3.8-9B-Distill-mlx-4Bit` (qwen3_5, hidden 4096, inter 12288,
32 layers = 24 GDN + 8 full, head_dim 256, q4 affine group 64), fixed prompt
= one seed sentence repeated to exactly N tokens, greedy, 16 decode tokens.

Setup: base arm omarchy-mlx `7bc2eac15c` diagnostics wheel
`0.32.4.dev202612170527+diag.7bc2eac`; candidate wheel
`0.32.4.dev202612170743+diag.a0aee84e02` (this branch, commit `aa701640f6`)
with `MLX_OMARCHY_QMM_NAX_V2_PIPE=1`; mlx_lm pinned `94cdcae13` + repo patch
series, `MLX_DISABLE_COMPILE=1`, GPU lock per leg, `FENCE_CAP_OVERRIDE=512`
on both arms of every leg, profile env `MLX_OMARCHY_GPU_PROFILE=<ndjson>` +
`RADV_DEBUG=shaderstats` for the profiled legs.

## Profile at cap=512 (re-measured this run)

Per-dispatch GPU profile, 3 reps per N, Qwen3.8-9B-4Bit, base wheel:

- N=512: `QuantizedMatmul` (the NAX V2 q4 coopmat16 M128K32 BF16 GEMM) =
  50.5% of dispatch busy time (183.2 ms of 362.6 ms, 5883 dispatches,
  mean 31.1 us).
- N=2048: 58.6% (710.7 ms of 1213.8 ms, 23379 dispatches, mean 30.4 us).

RADV shaderstats on the lab part, base K32 build: VGPR=120, SGPR=108, 0
spills, LDS=24576 B, code 12692 B, wg 256 -> 2 workgroups/CU by both
registers (65536/(256*120)=2.1) and LDS (65536/24576=2.7).

## Lever: software-pipelined build, 2 wg/CU preserved (opt-in, default OFF)

`QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16` =
`shaders/qmm_prefill_coopmat16_nax_v2_pipe_bf16.comp`, selected only by
`MLX_OMARCHY_QMM_NAX_V2_PIPE=1` (q4 bf16, shared mem >= 28672 B, K64 env
takes precedence). The K loop stages 16 k-elems per step into DOUBLE
buffers (sX/sW ping-pong): the global loads + q4 dequant of step s+1 are
issued before the coopmat compute of step s, with a single barrier per
16-k step, so load latency overlaps compute instead of serializing behind
a barrier. LDS = sX 2*128*24 + sW 2*128*24 bf16 + 4 KiB drain = 28672 B
<= 32 KiB, so 64 KiB-LDS CUs still fit 2 workgroups/CU. The per-16-k
accumulation order and staged values are identical to the K32 build, so
output bits are unchanged.

RADV shaderstats for the pipe build: VGPR=96, SGPR=108, 0 spills,
LDS=28672 B, code 13564 B, wg 256 -> 2 workgroups/CU by both registers
(65536/(256*96)=2.7) and LDS (65536/28672=2.3).

## Strict interleaved ABBA (1 warmup + B A A B x3, 13 legs per N)

Both arms: candidate wheel `a0aee84e02` at `FENCE_CAP_OVERRIDE=512`;
B = `MLX_OMARCHY_QMM_NAX_V2_PIPE=0`, A = `=1`. Legs in protocol order
(warm, then B A A B x3):

| N | B med | A med | true-ABBA median | ids_sha256_16 (all 13 legs) |
|---|---|---|---|---|
| 512 | 742.18 | 581.03 | **-21.71%** | `d9ae916329303124`, 0-ULP |
| 2048 | 808.80 | 653.27 | **-19.23%** | `13a235656a13a1d2`, 0-ULP |

N=512 leg tps (protocol order): warm 485.74; 693.05, 526.60, 605.15,
765.44, 743.92, 618.23, 554.77, 740.44, 757.13, 556.92, 627.82, 657.96.
Per-round deltas vs the leading B: -24.02 / -12.68 / +10.44,
-16.90 / -25.43 / -0.47, -26.44 / -17.08 / -13.10%.

N=2048 leg tps (protocol order): warm 778.34; 824.86, 655.14, 655.74,
753.14, 814.49, 643.14, 651.40, 815.74, 803.10, 668.70, 641.12, 800.77.
Per-round deltas vs the leading B: -20.58 / -20.50 / -8.69,
-21.04 / -20.02 / +0.15, -16.74 / -20.17 / -0.29%.

## Decision

Receipts-only: the lever stays opt-in (`MLX_OMARCHY_QMM_NAX_V2_PIPE=1`,
default off). The true-ABBA median is -21.71% at N=512 and -19.23% at
N=2048 — a large, consistent regression at both lengths, far from the
>= +3.0% default-on gate. 0-ULP parity holds on every leg of both runs
(structural: identical per-16-k accumulation order and staged values;
confirmed by the ids digests). The negative result is informative: with
2 workgroups/CU already resident, the base kernel's barrier-separated
stage/compute phases overlap ACROSS workgroups (one wg stages while the
other computes), so removing the intra-workgroup serialization buys no
overlap and the ping-pong buffers only add LDS pressure (28672 vs
24576 B) and per-step addressing overhead. The pipelined variant remains
compiled in and env-selectable for future re-measurement on parts where
occupancy is 1 wg/CU by registers.

## Gates

- `python3 scripts/check_compute_kernel_wiring.py`: ok (1664 declared /
  1660 referenced / 1658 dispatch rows / 1657 shader targets).
- `python3 scripts/ci/fused_parity_gate.py check`: exit 0.
- `python3 proofs/verify_pin.py`: 13 source pins match, exit 0
  (primitives.cpp pin re-stamped for this change).
