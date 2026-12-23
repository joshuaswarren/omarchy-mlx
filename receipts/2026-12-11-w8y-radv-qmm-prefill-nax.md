# RADV GFX1201: fused qmm prefill on the bf16 16x16x16 coopmat (NAX) kernel

Part: `AMD Radeon RX 9070 (RADV GFX1201)` (Mesa RADV 26.3.1, RDNA4,
eGPU on aarch64 Thunderbolt, `subgroupSize=64`,
`min/maxSubgroupSize=32/64`, `shaderBFloat16CooperativeMatrix=true`,
20 coopmat shapes incl. `M16xN16xK16 bf16->f32` subgroup shape).
Model: `Qwen3.8-9B-mlx-4Bit`. Wheel `0.32.4.dev202612111829+diag.c83dce48f`.
Thermal: cool, no limiting. Device reopen clean.

## Change

`device.h` `qmm_prefill_nax_bf16_default_part`: admit `RADV GFX1201`
alongside `G17C`. `MLX_OMARCHY_QMM_NAX_BF16=1/0` still overrides.

## Why

The fused single-pass NAX qmm prefill arm was device-name-gated to G17C
even though GFX1201 advertises the same bf16 16x16x16 subgroup coopmat
shape and the pin32 path the kernel needs. On RADV it out-runs the
GFX1201-tuned CMAT16 two-pass arm (TILE_N=64, M128K32).

## Evidence

Dispatch verified via per-dispatch VkQueryPool profile:
`QmmPrefillQ4Coopmat16NaxV2M128K32BF16` n=243 (~800-token prompt),
all QuantizedMatmul prefill calls routed NAX.

E2E 4-pair ABBA (`mlx_lm generate`, ~2400-token prompt, 32 gen):
on  {1875.9 1872.6 1968.0 1969.1 1977.0 1970.6 1968.5 1969.2} = 1946.4 ppts
off {1550.7 1481.6 1512.0 1477.0 1478.2 1475.0 1474.2 1553.9} = 1500.3 ppts
= +29.7% e2e prefill. Greedy text fingerprint `6ddded7026ed` identical
in all 16 legs — bit-exact vs the CMAT16 route. Decode unchanged
(63.4 vs 63.7 tps, noise).
