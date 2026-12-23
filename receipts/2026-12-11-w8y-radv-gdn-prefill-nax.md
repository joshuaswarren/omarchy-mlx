# RADV GFX1201: GDN prefill on the bf16 16x16x16 coopmat (NAX) kernel

Part: `AMD Radeon RX 9070 (RADV GFX1201)` (Mesa RADV 26.3.1, RDNA4,
eGPU on aarch64 Thunderbolt, Vulkan `subgroupSize=64`,
`min/maxSubgroupSize=32/64`, `shaderBFloat16CooperativeMatrix=true`,
20 coopmat shapes incl. `M16xN16xK16 bf16->f32` subgroup shape).
Model: `Qwen3.8-9B-mlx-4Bit` (24 GDN layers, Dk=Dv=128, hf/h0 f32).
Wheel: `0.32.4.dev202612111829+diag.c83dce48f` (MLX_OMARCHY_GPU_PROFILING=ON).
Thermal: cool, no limiting. Device reopen clean.

## Change

`device.h` `gdn_prefill_coopmat16_nax_default_part`: admit `RADV GFX1201`
alongside `G17C`. `MLX_OMARCHY_GDN_PREFILL_NAX_BF16=1/0` still overrides.

## Why

The other GDN prefill coopmat arm gates on
`cooperative_matrix_f32_8 && subgroup_size == 32` — GFX1201 exposes no
f32x f32 coopmat shape and runs subgroupSize=64, so GDN prefill always
fell to scalar `GatedDeltaPrefillBF16` (~14% of prefill GPU-ms in a
per-dispatch VkQueryPool profile). The NAX bf16 16x16x16 arm only needed
a device-name admission: its 32-lane-subgroup WG runs under the
requiredSubgroupSize=32 pin (`gdn_nax_sg32` admits pin32 at wg >= 32;
the pipeline create path passes required_subgroup_size_ through).

## Evidence

Kernel-level (per-dispatch timestamps, ~800-token prompt):
`GatedDeltaPrefillCoopmat16NaxBF16` n=24 5.31ms vs scalar
`GatedDeltaPrefillBF16` n=96 ~10.0ms at equal token work (~1.9x kernel).

E2E 4-pair ABBA (`mlx_lm generate`, ~2400-token prompt, 64 gen):
on  {1621.9 1637.2 1713.6 1625.9 1714.2 1694.1 1624.3 1627.6} = 1657.3 ppts
off {1483.7 1396.0 1554.6 1551.5 1482.6 1555.0 1552.8 1478.9} = 1506.9 ppts
= +10.0% e2e prefill. Greedy text fingerprint sha256 `6ddded7026ed`
identical in all 16 legs — bit-exact vs the scalar route.
Decode legs unchanged (63.2 vs 63.6 tps, within noise).

Commands: `MLX_OMARCHY_GDN_PREFILL_NAX_BF16=1` arm vs unset arm,
identical prompts, ABBA pairing /tmp/abba_nax.sh.
