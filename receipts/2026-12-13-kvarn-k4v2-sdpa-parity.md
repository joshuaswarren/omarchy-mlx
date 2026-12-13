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
path's dense softmax; not bitwise — hence the declared bound. On
lavapipe the case evaluates the same composed fallback on the CPU
backend and materializes operands there too, so a software Vulkan
stack with broken shift or cast kernels (the Mesa <26.2.4 warning
class) cannot poison the reference; the fused kernel itself still
dispatches and writes on the device under test.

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
