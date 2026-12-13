# Allotrope KV slab — matched ABBA + parity (2026-12-13, macstudio M-series, mlx 0.29.3 GPU)

Port of arXiv:2612.14202's unified mixed-precision KV storage layer:
`omarchy_mlx/allotrope.py`. One chunked byte arena (MLX caps arrays at
2**31 elements) shares pages across precisions; a virtual page table maps
(layer, kv, block) to spans; `dense_view` stages each layer back to the
contiguous dense tensors fused SDPA already consumes — the same contract
as mlx-serve's `KVCache.denseView`.

## Shape

36 layers x 8 GQA KV heads x 128 head_dim x 16384 tokens, bfloat16,
64-token pages. Arm order fp16, q8, q4, q4, q8, fp16. Policy: first/last
2 layers + first block of every layer dense (anchors/sink), middle Q8 or
Q4 affine group-64 — the production `mx.quantize` triple layout.

## Results (deterministic across both ABBA repeats)

| arm  | slab KV bytes | vs fp16 | fill s  | readout s | sdpa s |
|------|---------------|---------|---------|-----------|--------|
| fp16 | 2,415,919,104 |    —    | 2.78/1.39 | 0.266/0.177 | 0.094/0.019 |
| q8   | 1,413,218,304 | -41.5%  | 2.26/1.70 | 0.362/0.370 | 0.017/0.019 |
| q4   |   878,444,544 | -63.6%  | 1.90/1.67 | 0.369/0.358 | 0.016/0.019 |

## Parity

`parity.q8.bit_exact` and `parity.q4.bit_exact` are true: all 36 layers'
K and V dense views SHA-256-match the naive LayeredCaches reference at
the same policy. fp16 view SHAs are identical across both ABBA repeats
(the fill is deterministic). The quant arms' ~0.13 s readout premium is
the dequantize staging the composable backend pays once per layer;
SDPA over the staged views is identical (0.016-0.019 s every arm).

Raw per-arm data: `abba.json`. Tests: `python3 -m unittest discover -s
tests -p test_allotrope.py` — 11/11 pass on GPU.
