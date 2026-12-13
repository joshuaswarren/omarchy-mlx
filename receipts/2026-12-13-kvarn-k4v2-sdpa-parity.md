# KVarN K4V2 fused decode SDPA — parity receipt

Kernel: `SdpaDecodeKvarnK4V2Sg{8,16,32}BF16Hd128`
(sdpa_decode_kvarn_k4v2.comp, SUBGROUPS=8/16/32 builds).
Gate: `kvarn-k4v2-decode-sg` in
`tests/omarchy/fused_parity.json` -> case "fused kvarn k4v2 decode sdpa
matches the composed fallback per workgroup variant" in
`omarchy_sdpa_decode_fused_tests`.

## Claimed tolerance

Output within 0.02 max-abs of the composed fallback (unpack + dense
SDPA in the Hadamard frame). The kernel folds online-softmax partials
through subgroup reductions whose lane count differs from the composed
path's dense softmax; not bitwise — hence the declared bound. The
case evaluates the composed fallback on the CPU backend and
materializes operands there too, so a software Vulkan stack with
broken shift or cast kernels (the Mesa <26.2.4 warning class) cannot
poison the reference; the fused kernel itself still dispatches and
writes on the device under test.

## Why the gate runs on g14c, not lavapipe

llvmpipe advertises `subgroupSize=32` (at LP_NATIVE_VECTOR_WIDTH=1024)
with arithmetic + shuffle ops, but every cross-lane op resolves over
the aligned 16-lane half only — a spec violation, directly probed in
the shipped shader: `subgroupAdd(float(lane))` returns 120 (lanes
0-15) / 376 (lanes 16-31) instead of 496, `subgroupMax` returns 15/31
instead of 31, `subgroupShuffleXor(v,16)` returns 0. Reproduced on
Mesa 22.3.6 and CI's 25.2.8. `kvarn_sdpa_sg_fit_part` therefore refuses
any runtime device whose name contains "llvmpipe" (capability-simulated
profiles are exempt so capsim coverage still exercises the picker);
the parity case skips before any GPU-stream eval there because the
composed fallback itself is not safe on the software rasterizer.
Real execution coverage runs on a conforming driver instead:
`receipts/2026-12-13-g14c-kvarn-k4v2-sdpa-parity.json` — all three
variants dispatched and all 9252 assertions passed on Apple M2 Max
(G14C B1), Borealis/Honeykrisp Mesa 26.3.0-devel.

## Hardware evidence (Apple M4 Pro, G16S)

Synthetic parity vs the C++ composed fallback (max |kernel - ref|):

| SUBGROUPS | T=256 | T=2048 |
|-----------|-------|--------|
| 8         | 3.1e-5 | 3.1e-5 |
| 16        | 3.1e-5 | 3.1e-5 |
| 32        | 3.1e-5 | 3.1e-5 |

All three variants produce identical outputs at every measured length
(kernel-vs-kernel diff 0). Error is dominated by the K4V2 quantization
itself (deterministic), not by the kernel.

## Token parity (real model)

Qwen3-8B (36 attention layers, kv_heads=8, head_dim=128), mlx-lm
0.32.0 + kvarn patch, prompt 2048 + 128-token decode, ABBA legs:

- fused (MLX_OMARCHY_KVARN_SDPA=1) vs unfused (=0): identical token
  ids in every leg (digest `c6c8bcd9` at p2048; `bbd07799` at p512).
- Dispatch trace: kernel id fires exactly once per attention layer
  per decode step (144 dispatches / 4 steps), so the parity above is
  measured on the real kernel, not the fallback.
