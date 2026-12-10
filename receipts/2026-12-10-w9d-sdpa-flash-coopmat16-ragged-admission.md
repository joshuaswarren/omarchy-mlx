# RADV GFX1201: ragged-tail admission for SdpaCausalFlashCoopmat16BF16

Part: `AMD Radeon RX 9070 (RADV GFX1201)` (Mesa RADV 26.3.1-arch1.3, RDNA4,
eGPU on aarch64 Thunderbolt, kernel `7.3.0-6-1-egpu-ARCH`, amdgpu at PCI
`0001:05:00.0`, Vulkan `apiVersion 1.4.363`, `subgroupSize=64`).
Model: `mlx-community/Qwen3-4B-4bit` (36 layers, hd=128, GQA, no outgate);
snapshot `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`, `model.safetensors`
sha256 `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`.
Producing lib: `libmlx.so` sha256 `4dac921166b6d1520b9c88008b029681f6207f26c871d6684367b0fdf6e12dfe`
(0.32.4 + this change, `MLX_OMARCHY_GPU_PROFILING=ON`).
Thermal: amdgpu edge/junction ~45 C at probe; no limiting.
Vulkan device reopen: clean.

## Change

The `SdpaCausalFlashCoopmat16BF16` route requires `q_len % 16 == 0` and
`k_len % 16 == 0`, which real prompts essentially never satisfy — chat-
templated prompt rows land at any m, so causal prefill on RADV fell to the
dense `MatmulBF16` + `Softmax` composition. Measured at ctx 2048:
`MatmulBF16` 1095 ms over 140 calls (28.9% of GPU time).

The ragged-tail twin stages q, k and v through 16-padded contiguous
temporaries (zeroed pads), dispatches the same kernel with the padded
grid, then copies the real output rows back per (batch, head) plane.

Contract details honored (from
shaders/sdpa_prefill_flash_causal_coopmat16.comp):

- `matrix_n - matrix_m` is the causal key offset, so `matrix_n` is set to
  `q_len_pad + (k_len - q_len)`, preserving `koff = k_len - q_len`
  exactly.
- The output address is `(batch * numWG.y + head) * lq * HD` contiguous,
  so the padded `op` buffer supplies that layout and the copy-back lands
  rows on the real (possibly strided) `out` planes.
- 16-key block loads can reach up to 15 rows past the last visible key,
  so staged k/v rows get one extra zeroed tile of slack.
- Masking is positional only (`key > row + koff` -> NEGINF); pad rows are
  zero-filled so `exp(-inf) * 0` stays 0 and unmasked pad keys can never
  feed a real accumulator.

Admission gates all pre-existing clauses (shape advertised, wave64,
shared-mem, causal, no sinks, no lse, bf16 hd128, `inputs.size()==3`,
`k_len >= q_len`, `q_len >= 16`) plus plane-contiguous source rows
(`strides[2] == head_dim`, positive head/batch strides) and
`(q_len % 16 != 0 || k_len % 16 != 0)` — the aligned route still wins on
already-aligned calls. Kill switch:
`MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD=0`; the parent
`MLX_OMARCHY_SDPA_CAUSAL_FLASH` env still gates the kernel itself.

## Measured

GPU profile, `--tokens 32 --prompt-tokens 2048` (q_len = k_len = 2047,
ragged), VkQueryPool timestamps, patched lib:

| kernel | n | total |
|---|---|---|
| `SdpaCausalFlashCoopmat16BF16` | 70 | 104.2 ms |
| `MatmulBF16` | 0 | — |

vs the same model/prompt on the prior lib where the route refused:
`MatmulBF16` n=140, 1095 ms (+ `SoftmaxBF16` work the fused kernel also
folds away). Staging overhead (padded copies + zero fills) rides in the
copy/fill records, ~10 ms.

Matched unprofiled ABBA, `--tokens 64 --prompt-tokens 2048`:

| arm | tok/s | ms/tok med | toksha |
|---|---|---|---|
| pad on | 35.96 | 16.78 | 5341e6b2646979a7 |
| pad off (`_PAD=0`) | 26.82 | 17.00 | 5341e6b2646979a7 |
| pad on | 35.64 | 16.95 | 5341e6b2646979a7 |

+34% total throughput at ctx 2048, generated ids identical in all arms.

## Commands

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  [MLX_OMARCHY_GPU_PROFILE=<path>.ndjson] \
  [MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD=0] \
  ~/.venvs/w9D-matrix/bin/python ~/scratch/g13c-bench.py \
  --model mlx-community/Qwen3-4B-4bit --tokens 64 --prompt-tokens 2048
```

## Provenance (`scripts/mlx_provenance.py`)

The producing lib `4dac9211…` was superseded in place by the stacked
resnorm lib during the same session. `scripts/mlx_provenance.py`
verifies `match` for both the surviving baseline profiling lib
(`a47d88e2`, cmat16 receipt) and the merged descendant `91712d9e`
below, which carries this change (compiled `0.32.4`,
`dist_version "0.32.4"`, all file hashes `match: true`):

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {
      "path": "mlx/lib/libmlx.so",
      "label": "mlx/lib/libmlx.so",
      "sha256": "91712d9e00d989045d1c1f6bbe20ea86900c0967378def5a54f66479b7aa3cbd",
      "record_sha256": "91712d9e00d989045d1c1f6bbe20ea86900c0967378def5a54f66479b7aa3cbd",
      "match": true
    }
  ],
  "dist_version": "0.32.4",
  "mx_version": "0.32.4",
  "version_match": true
}
```
