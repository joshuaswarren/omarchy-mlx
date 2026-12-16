# jw16 M1 Max (G13C) Inkling-2-Mini decode: #1 non-gather kernel (R2S4W2 word GEMV) variant sweep — four variants falsified; the mid-N R2S32W2 reroute is a wall-clock wash and is NOT shipped

Lane: vibe-m1max (RSI-1 #12799). Host: jw16mbp1-linux (Apple M1 Max G13C C0,
32 GPU cores, 64 GB), Borealis/asahi ICD (system Honeykrisp-lineage driver),
Linux 7.3.0-6-2-egpu-ARCH. All runs under `flock /tmp/m1-gpu.lock`,
`VK_DRIVER_FILES`/`VK_ICD_FILENAMES` unset, `MLX_DISABLE_COMPILE=1`, model
`mlx-community/Inkling-2-Mini-4bit` @ `9c0e2960`, raw prompt
`/tmp/w7b-ab-prompt-ctx512.txt` (508 tokens), 128 greedy tokens,
`scripts/bench_decode.py` / `scripts/profile_generate.py` +
`scripts/profile_analyze.py`.

## Mandatory first profile (origin/main aade0d7, diag wheel 0.32.4.dev202612160557+diag.aade0d7)

Decode window: 122,484 dispatches over 127 inter-token intervals, 24.58 ms/tok
GPU busy (diag per-dispatch timestamps). Top kernels per token:

| kernel | ms/tok | share | shape |
|---|---:|---:|---|
| GatherQmmNvfp4L8S8R2BF16 | 4.42 | 18.0% | gather (excluded: #2468 local optimum) |
| **QmmVecQ4WordSubgroupBF16R2S4W2** | **2.16** | **8.8%** | **#1 non-gather: gx=819 (N=6552) 1.15 + gx=1075 (N=8600) 1.01** |
| GatherQmmNvfp4L8S8R2ConvResEpiBF16 | 2.14 | 8.7% | gather cluster |
| SdpaDecodeSplitMsP1R3BF16Hd128 | 1.68 | 6.9% | |
| InklingMessageGatePreDownR2Vec4Sg32BF16 | 1.42 | 5.8% | |
| InklingMoeRouterFusedVec4Sg32F32 | 1.34 | 5.4% | |
| QmmVecQ4WordSubgroupBF16R2S4W2FastB1ConvResEpi | 1.19 | 4.8% | word (o_proj fused) |
| QmmVecQ4WordSubgroupBF16R2S8W2 | 1.07 | 4.3% | word N<2048 |
| GatherQmmMxfp8W4R4S8BF16 | 1.00 | 4.1% | gather cluster |

Clusters: nvfp4 gather 7.57 ms/tok (30.8%), dense Q4 word GEMV 5.29 (21.5%),
GDN gates 2.39, SDPA 2.38, MoE router 1.34. The mid-N word shapes run
~230-246 GB/s of weight traffic per dispatch — weight-bandwidth-bound
like the gather cluster.

Baseline leg (same wheel, no profile env): `decode 49.79 tok/s over 128
tokens`, `generated_ids sha256:a19b0c68da4c5a43`.

## Variants screened (all on G13C, 0-ULP: identical ids digest on every leg)

Steady-state in-process screen (`decode_steady.py`, 64 tokens, 3-5 rounds
x 3 prompts, medians ms/token; arm serial = MLX_OMARCHY_WORD_R2S4_PIPE=0
on the probe wheel):

| arm | chat | code | eng | vs serial |
|---|---:|---:|---:|---:|
| serial R2S4W2 (PIPE=0) | 18.66-18.69 | 18.65-18.69 | 18.66-18.69 | — |
| R2S4W2P upfront-pipelined twin | 19.46-19.49 | 19.45-19.51 | 19.45-19.51 | +4.2% slower |
| R2S4W2L lowreg twin (LOWREG=1) | 18.87-18.89 | 18.87-18.89 | 18.87-18.89 | +1.1% slower |
| ConvResEpi P2 pipe twin (CONVRES_PIPE=1) | 19.17-19.21 | 19.17-19.21 | 19.17-19.21 | +2.7% slower |
| R2S4=0 + GEOM 2x16 | 19.07 | 19.09 | 19.15 | +2.2% slower |
| R2S4=0 + GEOM 2x16w2 | 19.10 | 19.06 | 19.07 | +2.1% slower |
| R2S4=0 + GEOM 2x8w2 | 19.10 | 19.06 | 19.11 | +2.1% slower |
| **R2S32W2 mid-N reroute (MID=1)** | **18.54-18.59** | **18.54-18.55** | **18.54-18.59** | **-0.6..-0.9% faster** |

Diag kernel ticks (128-token profile, same wheels): R2S4W2P 2.768 ms/tok vs
serial R2S4W2 2.160 (+28% — the second in-flight load wave crosses G13C's
register cliff on the upfront tile); mid-N R2S32W2 dispatches 2.424 vs 2.160
ms/tok under per-dispatch diag barriers (barrier cost scales with the
1024-lane workgroup; wall clock is the deciding metric).

Matched 8-leg interleaved ABBA (bench_decode, 128 tokens, wheel
diag.4c6cbce, arms A=serial MID=0 / B=MID=1, order ABBAABBA):
run 1 (each arm carries one contended leg — A 40.09, B 44.94):
A 47.80/40.09/49.47/49.69 median 48.64, B 49.26/44.94/49.60/49.67
median 49.43 (+1.6%); run 2 (quiescent): A median 49.65, B median
49.65 (wash). Every leg both runs:
`ids_sha256_16 a19b0c68da4c5a43` — identical to the origin/main baseline.

## Rejected change (review omarchy-mlx#2472, w71)

The mid-N reroute candidate measured is: the plain R2S4W2 pick's
2048 <= N < 65536 shapes to the existing 1024-lane
QmmVecQ4WordSubgroupBF16R2S32W2 tile (64 cols/WG) on G13C — same
strided per-lane pair chain and fma order, so 0-ULP. It was NOT
shipped, even opt-in, because the evidence does not support any
default:

- The quiescent end-to-end ABBA is a wash (49.65 vs 49.65 tok/s);
  run 1's +1.6% has one contended leg on EACH arm, so it does not
  carry the claim either.
- Under per-dispatch diag barriers the rerouted kernel is +12%
  slower (2.424 vs 2.160 ms/tok); the only faster signal is the
  in-process steady-state screen (-0.6..-0.9% ms/token), which does
  not survive to process wall time.
- The default would bind every 2048 <= N < 65536 word GEMV on G13C —
  dense q/k/v/o/gate/up/down shapes of any Qwen/Llama-class model —
  but only Inkling-2-Mini's N = 6552/8600 was measured.

The three shader twins (upfront-pipelined, lowreg, convres-pipe) and
the geometry screens are falsified above and were never shipped. All
code for the reroute (device.h part resolver, primitives.cpp pick,
capsim + geometry tests, pin updates) is dropped from this PR; the
receipt is what is banked. Path back to a default: an end-to-end win
on a dense 4B/8B model plus a longer context on G13C.

## Verification

- `python3 proofs/verify_pin.py` — passes on the unchanged source
  tree (no pin touched by this PR).
- `python3 scripts/ci/fused_parity_gate.py check` — exit 0.
- `python3 scripts/check_compute_kernel_wiring.py` — ok.
- On-device: 0-ULP ids digest a19b0c68da4c5a43 on all ABBA legs and
  screens; the falsification tables above recompute from the legs.
