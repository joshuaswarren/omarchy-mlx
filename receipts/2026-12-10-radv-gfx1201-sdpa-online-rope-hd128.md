# RADV GFX1201: fused online-RoPE decode SDPA at HD=128

Part: `AMD Radeon RX 9070 (RADV GFX1201)` (Mesa RADV, RDNA4, eGPU on aarch64,
Thunderbolt). Model: `mlx-community/Qwen3-4B-4bit` (36 layers, hd=128, GQA,
no outgate). Producing lib: `libmlx.so` sha256 `a47d88e259c8…` built from
`d920c62b8` + `MLX_OMARCHY_GPU_PROFILING=ON` (env-forced arms) plus a
rebuilt lib carrying this header change for the default-on confirmation.

## Change

`sdpa_online_rope_max_keys` RADV GFX1201 block: admit `head_dim == 128 &&
!has_outgate` at `max_keys = 1792` (the measured-clean regime). Kill switch
`MLX_OMARCHY_SDPA_ONLINE_ROPE=0` unchanged; `…_MAX_KEYS` env overrides the
bound as before.

## Why

The RADV block admitted HD=256+outgate only (#2078); HD=128 — the common
dense-model shape — fell back to `SdpaDecodeNativeBF16Hd128` plus a
separate `FastRopeNormAppleBF16W128` dispatch per layer. Per-dispatch
VkQueryPool profile (`MLX_OMARCHY_GPU_PROFILE`, gpu_profiler.h) on
Qwen3-4B-4bit, 512-token prompt + 56 decode tokens, RADV:

| kernel | n | med µs | total ms | share |
|---|---|---|---|---|
| SdpaDecodeNativeBF16Hd128 | 2660 | 135 | 356 | 12.6% |
| FastRopeNormAppleBF16W128 | 5320 | 61 | 331 | 11.7% |

With `MLX_OMARCHY_SDPA_ONLINE_ROPE=1 MLX_OMARCHY_SDPA_KV_COHERENT=1`:
`SdpaDecodeOnlineRopeSg32BF16Hd128Coh` n=2660 med 38µs, 116ms; the
rope-norm kernel disappears and the surviving QmmVecQ4 kernels also drop
~20% (fewer dispatches/barriers per token).

## Matched ABBA (unprofiled wall, same build, env-forced)

Qwen3-4B-4bit, `--tokens 64 --prompt-tokens 512`, RADV GFX1201:

| arm | ms/tok med | tok/s | toksha |
|---|---|---|---|
| base1 | 19.09 | 34.26 | e8340de374a11908 |
| onrope+coh1 | 10.63 | 51.01 | e8340de374a11908 |
| onrope+coh2 | 10.77 | 50.42 | e8340de374a11908 |
| base2 | 17.91 | 35.90 | e8340de374a11908 |
| onrope (non-coh) | 10.70 | 50.42 | e8340de374a11908 |

≈ +73% decode tok/s; coherent and non-coherent variants bit-identical.

## Parity bound (k_len bisection, 32-token decode)

| prompt | baseline toksha | onrope+coh toksha | match |
|---|---|---|---|
| 512 | e8340de374a11908 | e8340de374a11908 | yes |
| 1024 | 653710cb07a37037 | 653710cb07a37037 | yes |
| 1536 | ddde0b43bc697e38 | ddde0b43bc697e38 | yes |
| 1792 | 52872ce8fb1157fd | 52872ce8fb1157fd | yes |
| 1920 | 50877d5434954c07 | 1a59574a460b49bb | NO |
| 2048 | 430ee9141b0fe99c | 933d163dc13b9d27 | NO |

Coherent and non-coherent arms agree with each other at 2048 — the
divergence is not the #1365 KV-coherence defect; it is a ULP-level
numerical difference between the fused and unfused bf16 compositions on
this driver past ~1824 keys. Admission therefore caps at 1792, inside the
verified-clean edge (last measured clean k_len ≈ 1824).

## Commands

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ~/.venvs/w9D-matrix/bin/python ~/scratch/g13c-bench.py \
  --model mlx-community/Qwen3-4B-4bit --tokens 64 --prompt-tokens 512
# fused arms: + MLX_OMARCHY_SDPA_ONLINE_ROPE=1 [MLX_OMARCHY_SDPA_KV_COHERENT=1]
# profiles:   + MLX_OMARCHY_GPU_PROFILE=<path>.ndjson
```
