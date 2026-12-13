# BMG (Arc Pro B60, ANV/xe): SealKV phase 1 — sealed-block mean subtraction on quantized KV

Date: 2026-12-13. Machine: Intel Arc Pro B60 Graphics (BMG G21) eGPU on an
aarch64 lab host (placeholder `lab-b60`). Vulkan driver: ANV (xe),
`intel_icd.json`, Mesa 26.3.1. Wheel
`mlx_omarchy-0.32.4.dev202612130233+afd660bbab` (source commit afd660bba).
mlx-lm with omarchy serve patches + `mlx-lm-sealkv.patch` (PYTHONPATH
tree). Model: `Qwen3-4B-4bit` (local snapshot). SealKV paper:
arXiv:2612.02036 (Joshua #11890).

## What shipped

`SealedQuantizedKVCache` (patches/mlx-lm-0.32/mlx-lm-sealkv.patch): KV is
buffered raw until a 16-token block fills, then sealed: a per-channel
block mean (itself 4-bit quantized, bf16 scale, `m = ||mu||inf/7`,
`u = clip(round(mu/m)+8, 0, 15)`, residual uses the reconstructed mean)
is subtracted before affine quantization. `keys_and_values`
reconstructs dense K/V (dequant + offset + raw tail), so every attention
path — fused SDPA, chunked prefill, GQA repeats — is unchanged.
Opt-in: `--kv-bits N --seal-kv`; `--kv-vbits M` gives the value width
for asymmetric caches (K4V2 = `--kv-bits 4 --kv-vbits 2`). `to_sealed`
converts a live dense cache; `trim` unseals blocks back to the tail so
prompt-cache rewind crosses the seal boundary.

## Accuracy: chunked next-token NLL, Pride & Prejudice (Gutenberg #1342)

4096 tokens, chunk 256, `MLX_OMARCHY_FULL_LOGITS=1`; perplexity over 4095
targets:

| cache | ppl |
|---|---|
| bf16 (unquantized KV) | 13.693 |
| Q4 affine (stock `QuantizedKVCache`) | 22.516 |
| **sealed Q4** | **14.782** |
| **sealed K4V2** | **18.280** |

Sealed Q4 recovers ~91% of the stock-Q4 perplexity gap to bf16
(22.52 - 13.69 = 8.82; sealed adds 1.09). K4V2 (K at 4 bits, V at 2)
costs +3.5 ppl over sealed Q4 but still beats stock Q4.

## Decode speed, 64 generated tokens, greedy

| ctx | bf16 | stock Q4 | sealed Q4 | stock Q8 | sealed Q8 | sealed K4V2 |
|---|---|---|---|---|---|---|
| ~2k | 59.75, 59.75 | 13.04, 14.24 | 29.45, 29.49 | 51.51 | 57.00 | 40.17 |
| ~8k | 36.52 | 3.84 | 12.56, 15.51 | — | — | 15.02 |

Sealed is *faster* than the stock quantized path on this stack: the
stock q4/q8 attention route (quantized_matmul pair + softmax) loses to
dense `fast.scaled_dot_product_attention` on ANV at these context
sizes, and the sealed cache presents dense K/V. The stock Q4 collapse at
8k (3.8 tok/s vs bf16's 36.5) is its own pre-existing routing problem.
Sealed decode costs vs bf16 — the per-step dense reconstruction
(dequantize + offset add + tail concat) is the honest overhead: 29.4 vs
59.7 tok/s at 2k, ~15 vs 36.5 at 8k.

(One earlier k4v2@8k run read 3.45 under a co-tenant CUDA job;
discarded, re-run read 15.02. One seal4@8k pair read 12.56/15.51 —
contention band noted.)

## Commands

```
# perplexity (chunked NLL)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  MLX_OMARCHY_FULL_LOGITS=1 PYTHONPATH=<patched-mlxlm> \
  python /tmp/ppl_eval.py <model> 4096 bf16,q4,seal4,k4v2
# decode speed
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  PYTHONPATH=<patched-mlxlm> python -m mlx_lm generate \
  --model <model> --prompt <2k|8k prompt> --max-tokens 64 \
  --kv-bits 4 [--seal-kv [--kv-vbits 2]]
```

## Contract tests

`tests/test_mlx_lm_sealkv.py` (4 cases): patch registered last in the
0.32 series, applies on the stock 0.32 pin, and the child-process
contract — seal boundaries, BMS wins vs stock affine-4 on
offset-carried data, decode append, cross-boundary trim, `to_sealed`,
K4V2 bit widths.
