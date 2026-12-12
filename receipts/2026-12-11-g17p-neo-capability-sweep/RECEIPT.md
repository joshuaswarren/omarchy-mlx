# G17P (Apple A18 Pro, MacBook Neo) — first Vulkan capability + knob sweep

First-ever omarchy-mlx Vulkan capability and hill-climbing pass on MacBook
Neo (J700 / t8140 / H17), the A18 Pro part. Result: **no admissions** —
every measured lever is flat (within ±0.5%) or regressive, and every arm is
digest-identical. Current defaults are already the measured optimum on this
5-core part.

## Machine / driver / wheel

- Device: `Apple A18 Pro (G17P B1)` — vendorID `0x10005`, deviceID `0x8140`,
  `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`, api 1.4.363, driverVersion 26.2.99
- Driver: Borealis, `Mesa 26.3.0-devel (git-78d870ebcc)`, derived from
  Honeykrisp; conformanceVersion 0.0.0.0
- Kernel `7.3.0-11-1-ARCH`; 5 GPU cores, 8 GB unified memory
- subgroup: `subgroupSize=32`, `subgroupSizeControl=true`,
  `subgroupQuadOperationsInAllStages=true`, 14 supported stages
- `VkPhysicalDeviceCooperativeMatrixPropertiesKHR`:
  `cooperativeMatrixSupportedStages = SHADER_STAGE_COMPUTE_BIT`
- `maxComputeWorkGroupInvocations = 1024`
- Wheel: `mlx_omarchy 0.32.2.dev20261211*+5caa93e7ca` (Dec-11 main build)
- mlx-lm 0.31.3 + omarchy patch series (same stack as the other lane sweeps)

## ANE status

`/dev/accel/accel0` present; `ane_t6021` bound (H17) read-only. J700/T8140/H17
is already in the omarchy-ane ID tables — no driver PR needed. Stage-4 wake
remains quarantined for this part (machine hang,
`receipts/2026-10-30-j700-h17-hang`); the in-tree read-only binding is the
correct state and was not disturbed.

## Method

4-pair warm interleaved ABBA, fresh process per leg, alternating arms;
greedy decode digest = sha256[:16] of generated ids; `HF_HUB_OFFLINE=1`,
`MLX_OMARCHY_DEFER_TOKENS=0`. Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
snapshot `0867d98bfb174b042d88461c0e7c97b86b34b381`. Baseline ~301 pp_tps /
~42–47 gen_tps.

## Round 1 — GDN family + batch work (pf512 gen64 unless noted)

| Lever (env arm B) | gen Δ | pp Δ | parity |
|---|---|---|---|
| `GDN_COALESCED=1` | +0.09% | 0.0% | identical |
| `GDN_COALESCED=1` + `GDN_SG32_FAST=1` | −0.31% | −0.03% | identical |
| `GDN_COALESCED=1` + `GDN_DVSPLIT=1` | +0.09% | +0.37% | identical |
| `GDN_DECODE_COALESCED=1` | +0.05% | +0.10% | identical |
| `BATCH_WORK=15000` | −0.44% | +0.10% | identical |
| `BATCH_WORK=30000` | −1.32% | −0.78% | identical |
| `BATCH_WORK=15000` (pf512 gen8) | −2.22% | +0.17% | identical |
| `BATCH_WORK=15000` (pf2048 gen8) | −1.02% | −0.07% | identical |
| `BATCH_WORK=30000` (pf512 gen8) | −5.38% | −0.94% | identical |
| `GDN_RECUR32=1` (pf512 gen32) | +0.31% | +2.19% | identical |
| `GDN_RECUR32=1` (pf2048 gen32) | −0.05% | +1.35% | identical |

Batch work: the shipped `{"G17P", 5000}` row is confirmed correct — every
higher dose regresses. Recur32 mode 1 (already admitted, maskless surface)
holds bit-exact parity at pf512 AND pf2048 on this wheel.

## Round 2 — QMM/SDPA env opt-in levers (pf512 gen64)

Every arm produced the identical digest `1e385cade3627c34`:

| Lever | gen Δ |
|---|---|
| `QMM_FAST_ONLY=1` | +0.43% |
| `RESNORM_VEC4=1` | +0.36% |
| `WORD_R2S4=1` | +0.21% |
| `G14C_FAST_ONLY=1` | +0.18% |
| `QMM_MMA_ROWS=1` | +0.07% |
| `RESNORM_SPEC=1` | +0.05% |
| `SDPA_HD256_FAST=1` | +0.02% |
| `RESNORM_VEC=1` | +0.02% |
| `SWIGLU_R2S32=1` | 0.00% |
| `SDPA_G13C_FAST=1` | −0.07% |
| `SWIGLU_R1=1` | −0.09% |
| `SWIGLU_R1=1` + `SWIGLU_R1S4=1` | −0.07% |
| `MULTI_R2S16=1` | −0.12% |
| `RESNORM_VEC4=1` + `RESNORM_R2S32=1` | −0.36% |
| `GATHER_QMM_ROWS=4` | −0.3% |

## Round 3 — prefill-axis QMM twins (gen8, pp_tps medians)

All bit-exact:

| Lever | pp Δ |
|---|---|
| `QMM_TWON=1` pf512 | −0.07% |
| `QMM_RASTER=swap` pf512 | −0.10% |
| `QMM_RASTER=8` pf512 | −0.16% |
| `QMM_PERSIST=256` pf512 | −0.07% |
| `QMM_CHUNK=1` pf512 | −0.16% |
| `QMM_TWON=1` pf2048 | −0.10% |

## Capability limits

- `mlx-community/Inkling-2-Mini-4bit` does not fit: `vkAllocateMemory` fails
  (`VK_ERROR_OUT_OF_DEVICE_MEMORY`, 738 MB request on top of 3.6 GB active)
  on the 8 GB box. Qwen3.8-2B-4bit is the largest practical model on neo.
- Raw logs: `suite.log`, `suite2.log`, `suite3.log` on the host under
  `/root/calib/` (harness `run_leg.py` + `abba.py`).

## Parity datapoint for the recur32 divergence case

This host runs the **same** Borealis build `78d870ebcc` as the G16G host
where `GDN_RECUR32` diverges at pf1035 on this wheel, yet G17P recur32 mode 1
stays bit-exact through pf2048. Same driver build, different chip, different
parity outcome — the G16G divergence is chip-specific, not driver-build
specific.
