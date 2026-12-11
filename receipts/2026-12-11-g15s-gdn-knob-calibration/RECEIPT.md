# G15S (Apple M3 Pro) GDN knob calibration — MacLab V2 volunteer Mac

- Source commit: this PR's head on `joshuaswarren/omarchy-mlx` (branch `w95/g15s-gdn-calibration`, off main).
- Host: `macbook-pro-14-m3-pro-nov-202-2` (MacLab V2 volunteer Mac, on battery, lab lease).
- Chip: `Apple M3 Pro (G15S B1)`, J514s/T6030, **18 GPU cores** (driver `apple_gpu_cores`=18, AGX core-mask `0x7fdff`).
- Kernel: `7.3.0-11-1-ARCH` (linux-aurora `7.3.0.aurora11-1`). Mesa: Borealis `26.3.0-devel` (git-a47a8a6766). Vulkan 1.4.363.
- mlx `0.32.4.dev202612031906+9a89fad90` (v0.7.56 aarch64 wheel), mlx-lm `0.31.3` + `patches/` series.
- Models: Qwen3.8-2B-4bit, Qwen3-4B-4bit — pinned HF revisions, identical to prior calibration receipts.
- Method: warm interleaved 4-pair ABBA, identical prompt set, `DEFER_TOKENS=0`, greedy decode; cold/JIT first legs excluded; per-arm generated-token SHA must match (bit-exact warm-state parity gate).

## Kernel caveat (disclosure)

The volunteer's installed kernel `7.3.0.aurora2-2` had a deterministically broken G15 GPU path (`aurora-g15` probe deferred forever on "PMP supplier not ready" while `apple_pmp` reported ready — no render node). Upgrading the installed `linux-aurora` package to `7.3.0.aurora11-1` (the distro's own update channel, also refreshed the m1n1 image) restored the GPU: `renderD128` bound, "T6030 G15S admitted". This touched the volunteer's installed kernel and is disclosed here and in the lane report.

## Results (medians; all digests bit-identical within each model — warm-state parity held)

| Knob | Model | Default arm | Knob arm | Delta | Verdict |
|---|---|---|---|---|---|
| `MLX_OMARCHY_GDN_COALESCED=1` | 2B decode | 99.3 tok/s | 102.6 tok/s | **+3.3%**, 4/4 disjoint pairs | **ADMIT** |
| `MLX_OMARCHY_GDN_RECUR32=2` | 2B prefill (pf512) | 869.5 pp_tps | 915.8 pp_tps | **+5.3%**, 4/4 disjoint pairs | **ADMIT** |
| `MLX_OMARCHY_GDN_SG32_FAST=1` (stacked on coalesced) | 2B decode | 102.9 | 102.7 | ~0% | reject |
| `MLX_OMARCHY_GDN_DVSPLIT=1` (stacked) | 2B decode | 103.0 | 102.9 | ~0% | reject |
| `MLX_OMARCHY_BATCH_WORK=20000` | 2B prefill | 877.2 | 867.7 | +1.1% | keep 15000 |
| `MLX_OMARCHY_BATCH_WORK=20000` | 4B prefill | 388.9 | 390.6 | −0.4% | keep 15000 |

4B decode baseline ~49.5 tok/s, 4B prefill ~388–392 pp_tps (unchanged by tested knobs).

`apple_gpu_cores`: driver-reported **18** — no override needed; noted because earlier M3 Pro receipts logged a 14-core part. This Mac is the full 18-core variant.

## Admission

- `device.h` `gdn_conv_coalesced_default`: added `G15S` to the equal-head (hk == hv) group.
- `device.h` `gdn_recur32_default_mode`: added `G15S` to mode-2 parts (maskless + masked), matching G16S.

Both are device-name substring gates; env overrides unchanged. Not bit-identical routes (documented in-function), parity proven by identical greedy decode digests on every leg.
