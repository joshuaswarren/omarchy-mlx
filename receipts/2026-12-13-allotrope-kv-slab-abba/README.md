# Allotrope KV slab — matched ABBA + parity (2026-12-13, M-series Mac Studio lab machine, mlx 0.29.3 GPU)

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

| arm  | slab KV bytes | vs fp16 | fill s  | readout s | sdpa s | peak mem |
|------|---------------|---------|---------|-----------|--------|----------|
| fp16 | 2,415,919,104 |    —    | 2.14/1.43 | 0.170/0.174 | 0.020/0.019 | 6.53/6.55 GB |
| q8   | 1,413,218,304 | -41.5%  | 2.02/1.84 | 0.476/0.362 | 0.019/0.019 | 5.44/5.44 GB |
| q4   |   878,444,544 | -63.6%  | 3.39/1.82 | 0.359/0.362 | 0.016/0.017 | 5.44/5.44 GB |

(`peak_mem_bytes` is `mx.reset_peak_memory()` + `mx.get_peak_memory()` per
arm — process peak including fill/readout transients, not just slab pages.)

## Parity

`parity.q8.bit_exact` and `parity.q4.bit_exact` are true: all 36 layers'
K and V dense views SHA-256-match the naive LayeredCaches reference at
the same policy. fp16 view SHAs are identical across both ABBA repeats
(the fill is deterministic). The quant arms' ~0.13 s readout premium is
the dequantize staging the composable backend pays once per layer;
SDPA over the staged views is identical (0.016-0.019 s every arm).

Raw per-arm data: `abba.json`. Tests: `python3 -m unittest discover -s
tests -p test_allotrope.py` — 12/12 pass on GPU.
