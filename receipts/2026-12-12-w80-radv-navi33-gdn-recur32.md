# RADV NAVI33 maskless GDN prefill recur32 mode 2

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
  GDN geometry: hk = hv = 16 (equal-head), head_dim 256.
- mlx-lm: 0.31.4.dev132+g94cdcae13 with the vendored omarchy serve
  patches applied (w95-sweep-venv).
- Device selection: `VK_ICD_FILENAMES=…/radeon_icd.json` (the host's
  G18G Borealis ICD is untouched).

## Method

`bench_decode.py`, `MLX_OMARCHY_DEFER_TOKENS=0`, temp 0. Prefill is
reported per-leg as `prefill_tps`. ABBA: 4 pairs interleaved + 4 pairs
arm-swapped, arm `MLX_OMARCHY_GDN_RECUR32=2`. Parity checked at both
prompt lengths because M3-family parts pass pf512 and diverge at
pf2048 (w9S/w80 audits): NAVI33 is identical at both.

## Result

### pf512 (418 prompt tokens, 8 legs/side)

| side | prefill tok/s | median | ids_sha256_16 |
|---|---|---|---|
| default | 685.5 679.3 678.6 683.9 683.8 675.4 674.4 686.1 | 681.1 | `4f044590d34332ab` |
| RECUR32=2 | 729.1 724.6 726.4 723.7 724.0 726.9 727.7 724.8 | 725.7 | `4f044590d34332ab` |

**+6.6% prefill, identical ids all legs.**

### pf2048 (1642 prompt tokens, screen legs)

| mode | prefill tok/s | ids_sha256_16 |
|---|---|---|
| default | 741.3 | `a9d3559b33a4c804` |
| RECUR32=1 | 797.1 (+7.5%) | `a9d3559b33a4c804` |
| RECUR32=2 | 803.5 (+8.4%) | `a9d3559b33a4c804` |

**+8.4% at pf2048, digest identical at all three modes.**

Mode 2 beats mode 1 on this part at both lengths, same ordering as
G16S/G16C. Masked prefill is unmeasured → stays 0.

## Gate

`gdn_recur32_default_mode` gains `!has_mask && RADV NAVI33 → 2`,
placed after the G16C clause and before the maskless mode-1 row.

## Sweep context (2B prefill, same session)

- `GDN_RECUR32=1` also wins (+6.5% pf512) but mode 2 dominates.
- Below bar/flat: `GDN_RECUR8`, `GDN_PF`, `GDN_PF_GQA`,
  `GDN_PREFILL_NAX_BF16`, `QMM_COOPMAT_ROWS` 32/64/128,
  `GATHER_QMM_COOPMAT16`, `QMM_XBF16`, `FUSED_QMM_PREFILL_SWIGLU`;
  `GDN_PF_WIDE` +2.2%.
- `QMM_CMAT16_MIN_M=1` +2.7% but ids diverge (`abbfe7af`) — rejected.

## Stability note

Same session wedged the host twice on unrelated 4B sweep legs
(watchdog reset; see the sibling receipt
`2026-12-12-w80-radv-navi33-gdn-coalesced.md`). These prefill legs all
completed cleanly with identical digests.
