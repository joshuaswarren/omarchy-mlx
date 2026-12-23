# MLX_OMARCHY_SDPA_SPLIT_Q8 on RDNA4: matched ABBA, bit-exact

Machine: 14-inch M2 Max (G14C) Linux host, AMD Radeon RX 9070 eGPU
(RADV GFX1201), amdgpu 1002:7550. The Apple iGPU is untouched: every leg
pins VK_ICD_FILENAMES to the RADV json, and the bench's device string
names "AMD Radeon RX 9070 (RADV GFX1201)".

Provenance: the runtime wheel is built from this exact tree
(mlx-omarchy 0.32.4.dev202612141439+79474f41ebb8, DEV stamp =
this commit), installed into a fresh venv, and the bench's provenance
gate passed before any number was emitted.

Model: Qwen3-4B-Instruct-2507-4bit, decode 128 tokens (127 sampled after
the warm token), pinned prompt, seed 0, 8 warm interleaved legs
(A = default MLX_OMARCHY_SDPA_SPLIT_Q8 on, B = =0).

| leg | tok/s | ids sha256 |
|-----|-------|------------|
| A1  | 111.28 | fc83e5e6c6c99fba |
| B1  |  90.37 | fc83e5e6c6c99fba |
| A2  | 117.57 | fc83e5e6c6c99fba |
| B2  | 106.02 | fc83e5e6c6c99fba |
| A3  | 103.36 | fc83e5e6c6c99fba |
| B3  | 116.48 | fc83e5e6c6c99fba |
| A4  | 113.10 | fc83e5e6c6c99fba |
| B4  | 101.09 | fc83e5e6c6c99fba |

Arms: A mean 111.33 tok/s, B mean 103.49 tok/s - the default-on arm is
+7.6 percent on matched interleaved legs, and every leg is bit-exact
(identical generated-ids sha256). Three of four pairs favor the default.

Reading: the quantized-KV SDPA split route, calibrated on Apple GPUs,
transfers to RDNA4 Vulkan decode on this card - the shipped default is
the right default here too, with no correctness cost.
