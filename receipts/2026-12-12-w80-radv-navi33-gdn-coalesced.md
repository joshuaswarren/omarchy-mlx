# RADV NAVI33 equal-head GDN decode coalesced admission

## Platform

- GPU: AMD Radeon RX 7600 (Navi 33, RDNA3), Vulkan deviceName
  `AMD Radeon RX 7600 (RADV NAVI33)`, eGPU over Thunderbolt on an
  aarch64 host (lab machine, name withheld). vendorID 0x1002,
  deviceID 0x7480, rev cf.
- Driver: Mesa RADV 26.3.1-arch1.3 (VK_DRIVER_ID_MESA_RADV),
  vulkan-radeon 1:26.3.1-3.
- OS/kernel: Arch Linux ARM, kernel 7.3.0-m6-union+.
- Build: `mlx_omarchy-0.32.4.dev202612111650+7912b2b`
  (source `7912b2b1c`, on main; provenance `verified=match`).
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` local snapshot,
  config.json md5 `e0fe86a093b4069efa103c117e02b4d1`,
  model.safetensors sha256 `b0d5de688567bf4a…`.
  GDN geometry: `linear_num_key_heads = linear_num_value_heads = 16`
  (equal-head route), head_dim 256, linear dims 128.
- mlx-lm: 0.31.4.dev132+g94cdcae13 with the vendored omarchy serve
  patches applied (w95-sweep-venv).
- Device selection: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
  (host also exposes an Apple G18G Borealis ICD; without the pin the
  other device wins).

## Method

`bench_decode.py` harness, `MLX_OMARCHY_DEFER_TOKENS=0`, temp 0,
prompt p512.txt (418 tokens), 32 generated tokens. ABBA: 4 pairs
interleaved, then 4 more pairs with arm order swapped (8 legs each
side). Baseline env carries only a dummy var; arm carries
`MLX_OMARCHY_GDN_COALESCED=1`.

## Result

| side | decode tok/s (8 legs) | median | ids_sha256_16 |
|---|---|---|---|
| default | 58.63 58.53 58.93 58.53 60.33 59.65 58.60 58.85 | 58.66 | `af411f7ea6d79150` |
| COALESCED=1 | 61.90 60.53 60.91 60.50 60.91 60.48 60.81 60.91 | 60.81 | `af411f7ea6d79150` |

**+3.7% decode, bit-identical greedy ids on all 8 legs.**

## Gate

`gdn_conv_coalesced_default` gains a `RADV NAVI33 && hk == hv` clause.
Only the equal-head route is admitted: the GQA (hk != hv) route is
unmeasured on NAVI33 and stays off. RADV GFX1201 keeps its wider
unconditional row.

## Sweep context (2B decode, same session, ids diverge = rejected)

- Rejected on ids: `SDPA_ONLINE_ROPE` (+2.5% but digest flips).
- Below bar or flat: `SDPA_ONLINE` (+3.3% ids-identical — candidate
  not yet ABBA'd, follow-up), `SDPA_HD256_FAST` +2.3%,
  `SDPA_SPLIT_MERGE` +2.0%, `GDN_SG32_FAST`, `GDN_DVSPLIT`,
  `GDN_DECODE_COALESCED`, `GDN_BF16A_UNTILED`, `GDN_GQA_DECODE`,
  `GDN_EAGER_CONV_FUSE`, `EAGER_SIGMUL`, `OUTGATE_FOLD`,
  `GROUPED_RMSNORM_FUSE`, `GREEDY_WORD` all flat.
- Regression documented: `GDN_DECODE_TILE=8` −16% (49.11 vs 58.62).

## Stability note

The host hard-wedged and watchdog-reset twice during this session's
sweeps (~00:52 and ~00:56), both times while a 4B decode sweep leg
was running and the ANE lane was concurrently active. The leg log
shows `MLX_OMARCHY_CATEGORICAL_FUSED=1` (Qwen3-4B) was in flight at
the second wedge; attribution is correlational, not proven. The
verified legs above all completed cleanly. See
`legs.log` in the bench dir on the host.
