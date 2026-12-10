# RADV GFX1201: fused online-RoPE decode SDPA at HD=128

Part: `AMD Radeon RX 9070 (RADV GFX1201)` (Mesa RADV, RDNA4, eGPU on aarch64,
Thunderbolt). Kernel `7.3.0-6-1-egpu-ARCH`, `amdgpu` at PCI `0001:05:00.0`.
Driver `radv`, `driverInfo = Mesa 26.3.1-arch1.3` (mesa-aurora
`26.3.0_devel.20261201.234660.a47a8a6766`), Vulkan `apiVersion 1.4.363`,
`subgroupSize=64`, `min/maxSubgroupSize=32/64`.
Model: `mlx-community/Qwen3-4B-4bit` (36 layers, hd=128, GQA, no outgate);
snapshot `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`, `model.safetensors`
sha256 `e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d`
(4-bit affine, group_size 64).
Producing lib: `libmlx.so` sha256 `a47d88e259c8…` built from
`d920c62b8` + `MLX_OMARCHY_GPU_PROFILING=ON` (env-forced arms) plus a
rebuilt lib carrying this header change for the default-on confirmation.
Thermal: amdgpu `edge`/`junction` 45 C at probe time (crit 110 C); fan 0 RPM,
card is in a ventilated eGPU dock — no thermal limiting observed across the
ABBA runs (steady ~10.7 ms/tok across repeated fused arms).
Vulkan device reopen: post-bench process re-opened the device and evaluated
compute twice in one process — clean (no wedge, no leaked VM allocations).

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

Median step-time 18.5 -> 10.7 ms/tok (-42.2%, i.e. 1.73x faster steps);
measured generation throughput 35.08 -> 50.72 tok/s (+44.6%).
Coherent and non-coherent variants bit-identical.

## Default-on vs kill switch (stock build, NO route-forcing env)

Installed `libmlx.so` sha256
`dbe8c9e964a6abbc28ac4f1fea491e6e5eee36b65422de6cf30b1d24286f41f2`
(ninja-installed wheel `0.32.4`, this header change on `d920c62b8`,
`MLX_OMARCHY_GPU_PROFILING=ON`), Qwen3-4B-4bit
`--tokens 64 --prompt-tokens 512`, RADV GFX1201. Arms differ ONLY by
`MLX_OMARCHY_SDPA_ONLINE_ROPE=0` vs unset:

| arm | tok/s | ms/tok med | toksha |
|---|---|---|---|
| default-on | 51.30 | 10.59 | e8340de374a11908 |
| kill switch | 40.29 | 15.20 | e8340de374a11908 |
| kill switch | 40.25 | 15.24 | e8340de374a11908 |
| default-on | 50.20 | 10.69 | e8340de374a11908 |

Default-on produces the fused route with no env help (+~27% tok/s vs the
kill-switch arm here; the forced-env ABBA above is the tighter match),
bit-identical tokens. Fallback trace at the cap: ctx 2048 default-on
emits `430ee9141b0fe99c`, byte-identical to the unfused baseline — the
fold refuses past 1792 keys and the native path composes.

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
