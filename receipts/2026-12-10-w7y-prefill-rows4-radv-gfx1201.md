# RADV GFX1201 QmmPrefillFmaRows4BF16 short-prefill arm

## Platform

- GPU: AMD Radeon RX 9070 (Navi 48, RDNA4), Vulkan deviceName
  `AMD Radeon RX 9070 (RADV GFX1201)`, eGPU over Thunderbolt on an
  aarch64 host (lab machine, name withheld). vendorID 0x1002,
  deviceID 0x7550.
- Driver: Mesa RADV 26.3.1-arch1.3 (VK_DRIVER_ID_MESA_RADV).
  `subgroup_size = 64` (wave64).
- OS/kernel: Arch Linux ARM, kernel 7.3.0-6-1-egpu-ARCH,
  boot `dc6658a5-f4cb-4d03-8030-8d58b7bf899d`.
- Build under test: `mlx_omarchy-0.32.4.dev202612101313+diag.3e3ed7ea3`
  (source `3e3ed7ea3`, this PR; diagnostics wheel built on the same
  host from the synced tree). Provenance line: stamp
  `0.32.4.dev202612101313+diag.3e3ed7ea3`.
- Model: `Qwen3.8-9B-mlx-4Bit` local snapshot (same hashes as
  receipts/2026-12-10-radv-gfx1201-sg32-pin-decode.md), greedy
  decode, 96-token rounds.

## What changed

New shader instantiation `qmm_fma_bf16_rows4`
(`shaders/qmm_fma.comp -DUSE_BF16=1 -DROWS=4` →
`QmmPrefillFmaRows4BF16`, 128 lanes, 16 rows per workgroup vs 32 for
Rows8). The scalar-FMA per-output ascending-k chain is unchanged —
bit-identical per output to `QmmPrefillFmaRows8BF16` and
`QmmPrefillFmaBF16`.

Pick: inside the existing `matrix_m <= R8_MAX_M` small-m arm, m
<= `qmm_fma_rows4_max_m` takes Rows4 first. Default on RADV GFX1201
is 32 (covers the whole small-m arm); `MLX_OMARCHY_QMM_FMA_R4_MAX_M`
overrides and `=0` restores Rows8.

## Evidence

- Probe `/tmp/w7y-omx-bench/prof/prefill-fma-r4-072114` on the test
  host (`MLX_OMARCHY_QMM_FMA_R4_MAX_M=32` vs `0`):
  - Dispatch legs: flag=32 fires `QmmPrefillFmaRows4BF16`
    (13232.5us/243 dispatches) and flag=0 restores
    `QmmPrefillFmaRows8BF16` (18858.2us/243) — −29.8%; digest
    `9d814bdde8a7fdcc` identical both legs.
  - Paired kernel trace (`paired_vals.py MLX_OMARCHY_QMM_FMA_R4_MAX_M=32`,
    8 rounds alternating): Rows4 side 32551.6us/972 vs Rows8 side
    55983.2us/972 — −41.8% on the prefill stage.

Mechanism: for m in the small-m arm (<=32) Rows8's single 32-row
workgroup wastes up to 16 dead rows and uses half the CU occupancy;
Rows4's 16-row workgroups double occupancy with equal-or-fewer dead
rows for every m <= 32.

## Reopen

`vkEnumeratePhysicalDevices` + create-device reopen exercised by the
probe's dispatch legs both directions; no device loss, no GPU
timeouts (probe log `GPU-TIMEOUTS delta=0`).
