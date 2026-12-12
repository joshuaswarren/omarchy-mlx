# BMG (Arc Pro B60, ANV/xe): GDN conv+delta+norm coalesced + Sg32Fast defaults

Date: 2026-12-11. Machine: Intel Arc Pro B60 Graphics (BMG G21) eGPU on an
aarch64 lab host (placeholder `lab-b60`), kernel `7.3.0-6-2-egpu-ARCH`, Arch
Linux ARM. Vulkan driver: ANV (xe), Mesa `26.3.1-arch1.3`,
`intel_icd.json`, api 1.4.363. Model: `mlx-community/Qwen3.5-9B-4bit`
(index.json sha256 `dd023913fb87cfda`). Wheel
`0.32.4.dev202612112153+diag.62bade8` + branch libmlx.so carrying the BMG
admission rows in `gdn_conv_coalesced_f32a_default` and
`gdn_conv_sg32_fast_default`.

## Question

The coalesced Sg32 GDN decode (#2174) leaves the per-layer conv and the
gated RMSNorm as separate dispatches. The `GatedDeltaDecodeConvNorm
BF16Sg32Fast` kernel folds conv + delta + norm into one dispatch
(hardware `subgroupAdd` tree, hoisted s_in burst, deferred lane-0 shared
writes). Does the fused arm win on BMG?

## Method

`scripts/bench_decode.py --model <9B snapshot> --prompt "Hello" --tokens 64
--temp 0 --warmup-tokens 8` under `flock /tmp/b60-gpu.lock`,
`VK_DRIVER_FILES=intel_icd.json MLX_OMARCHY_ALLOW_NON_APPLE=1
MLX_OMARCHY_FOREIGN_ICD=1`, greedy; token stream sha256-16 logged per leg.
OFF = default (coalesced Sg32 delta only); ON =
`MLX_OMARCHY_GDN_COALESCED=1 MLX_OMARCHY_GDN_SG32_FAST=1` (the two envs
select exactly the two routes the device.h rows admit). 4-pair interleaved
ABBA; kernel means from `MLX_OMARCHY_GPU_PROFILE` ndjson (GPU-busy ticks).

## Result

| Arm | Legs (tok/s) | Mean |
|---|---|---|
| OFF | 44.60 / 45.08 / 44.98 / 45.14 | 44.97 |
| ON | 48.29 / 47.85 / 48.29 / 47.93 | 48.00 (+6.7%) |

Greedy ids sha `394624c59cb39633` identical on all 8 legs; every pair
positive (+3.7 / +2.8 / +3.3 / +2.8).

GPU-busy kernel means (ON arm, n=1776 dispatches):
`GatedDeltaDecodeConvNormBF16Sg32Fast` 50.7 us vs plain-fused `Sg32`
74.3 us vs the composed chain it replaces — `GdnConvDecodeBF16` 25.6 +
`GatedDeltaDecodeBF16Sg32` 53.6 + `FastNormGatedOnlyBF16` 24.0 = 103.2 us
(-51% on the GDN decode segment). Default-route profile leg with no env
vars confirms `Sg32Fast` fires by default after the admission, sha clean.

DVSPLIT arm measured and rejected on BMG: `ConvNormSplit4BF16Sg32Fast`
49.2 us + `GatedDeltaNormApplyBF16Sg32` 19.3 us = 68.5 us > single
`Sg32Fast` 50.7 us — the split's extra dispatch + partials buffer cost
more than the occupancy gain at this B*Hv; `gdn_conv_dvsplit_default`
stays G13C/G13G/G17C-only.

## Notes

A sibling NVIDIA eGPU job shares the Thunderbolt chain; legs that hit its
contention waves inflate all kernels together (~3-7x). Interleaved ABBA
with greedy-sha matching keeps the comparison honest; the ON arm won in
every same-window pair.
