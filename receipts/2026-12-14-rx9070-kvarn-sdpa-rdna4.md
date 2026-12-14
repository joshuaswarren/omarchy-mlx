# KVarN quantized-KV SDPA (fused) vs fallback on RDNA4: matched ABBA, bit-exact

Machine: 14-inch M2 Max (G14C) Linux host, AMD Radeon RX 9070 eGPU
(RADV GFX1201). Every leg pins VK_ICD_FILENAMES to the RADV json; the
Apple iGPU is untouched.

Provenance: runtime wheel mlx-omarchy
0.32.4.dev202612141439+79474f41ebb8 (DEV stamp = this commit), fresh
venv, bench provenance gate passed before any number was emitted.

Model: Qwen3-4B-Instruct-2507-4bit with --kv-bits 8 (quantized KV cache,
group-size default), decode 128 tokens (127 sampled), pinned prompt,
seed 0, 8 warm interleaved legs. A = default (fused KVarN SDPA decode,
device-caps gated), B = MLX_OMARCHY_KVARN_SDPA=0 (fallback SDPA path on
the same quantized KV).

| leg | tok/s | ids sha256 |
|-----|-------|------------|
| A1  | 46.17 | dc6407542e83f168 |
| B1  | 42.74 | dc6407542e83f168 |
| A2  | 47.31 | dc6407542e83f168 |
| B2  | 47.14 | dc6407542e83f168 |
| A3  | 52.37 | dc6407542e83f168 |
| B3  | 50.70 | dc6407542e83f168 |
| A4  | 50.82 | dc6407542e83f168 |
| B4  | 46.85 | dc6407542e83f168 |

Arms: A mean 49.17 tok/s, B mean 46.86 tok/s - the fused path is
+4.9 percent on matched interleaved legs, 4 of 4 pairs favor it, and
every leg is bit-exact (identical generated-ids sha256), matching the
primitive's identical-output contract on a third vendor.

Reading: the fused KVarN quantized-KV SDPA decode wins on RDNA4 Vulkan
just as it does on Apple GPUs, with no correctness cost; the shipped
device-caps default engages on this card and should stay on. KV-quant
decode itself runs ~47 tok/s vs ~110 at bf16 KV on this context length -
the dequant cost dominates at 128 tokens, so the KVarN win is measured
within the quantized-KV regime only.
