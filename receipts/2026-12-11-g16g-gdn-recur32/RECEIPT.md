# G16G (Apple M4) GDN recur32 calibration — MacLab V2 m4base14

- Host: `m4base14` (MacLab V2 volunteer Mac, lab lease, mains powered).
- Chip: `Apple M4 (G16G B0)`, t8132/j604, **10 GPU cores** (driver-reported).
- Kernel: `7.3.0-11-1-ARCH` (linux-aurora `7.3.0.aurora11-1`). Mesa: Borealis `26.3.0-devel` (git-78d870ebcc). Vulkan 1.4.363. Driver sha `78d870ebcc`.
- mlx `0.32.4.dev202612031906+9a89fad90` (v0.7.56 aarch64 wheel), mlx-lm `0.31.3` + `patches/` series.
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot `0867d98b`.
- Method: warm interleaved ABBA (A,B,B,A × pairs), fresh process per leg, `DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`, pf512 maskless prefill + 64-token greedy decode; cold JIT warmups excluded; parity = identical generated-text sha across arms.

## recur32 (arm A = default 0, arm B = `MLX_OMARCHY_GDN_RECUR32=2`)

Two ABBA runs; the volunteer's host had a transient load spike mid-run (visible as halved throughput on both arms of the affected pairs). Clean legs only (wall ≤ ~2.2 s):

| arm | pp_tps legs (clean) | gen_tps | sha |
|---|---|---|---|
| default | 389.9 389.1 391.8 394.4 389.9 399.0 387.0 397.5 397.6 (med ~391.8) | ~89 | `1e385cade3627c34` |
| recur32=2 | 408.1 409.1 414.0 415.2 413.0 417.3 405.2 413.6 413.6 416.6 (med ~413.6) | ~89 | `1e385cade3627c34` |

**+5.6% prefill, every recur32 leg above every default leg, bit-exact digest → ADMIT mode 1** (maskless only — masked prefill unmeasured, so G16G joins the `!has_mask` mode-1 group with G14C/G13G/G13C rather than the mode-2 G16S/G15S group).

## dvsplit (stacked on `GDN_COALESCED=1` + `GDN_SG32_FAST=1`, quiet host, 4 pairs)

| arm | pp_tps med | gen_tps med | sha |
|---|---|---|---|
| coalesced+sg32fast | 398.6 | 89.4 | `1e385cade3627c34` |
| + `GDN_DVSPLIT=1` | 398.0 | 89.4 | `1e385cade3627c34` |

~0% → **not admitted** (consistent with G16C's regressive measurement).

## Other levers

- `gdn_conv_coalesced_default`, `gdn_conv_sg32_fast_default`: G16G already admitted.
- `batch_work`: G16G already calibrated (row `60000`, receipts/2026-11-24-m4-g16g-batch-work).
- `apple_gpu_cores`: driver reports **10** — no override needed.

## Same-session chip-sweep notes (no code change)

- **G17S** (m5pro14, M5 Pro, kernel 7.3.0-17.v272-28, mesa 78d870ebcc): recur32=2 prefill ABBA +1.9% (med 724.2 vs 710.8 pp_tps, bit-exact) — below the 3% gate, **rejected**. G17S is fully swept (w80 covered decode knobs + batch_work=5000).
- **G15C/G15D** (naeems-m3-max, M3 Max T6031): bring-up blocked — m1n1 pins PMP image `07FF4C5B-...` but this Mac's staged PMP firmware is `5135AF78-...`; `apple-t6031-display` refuses the PMP → `aurora-g15` probe defers forever (no render node). Kernel already aurora11-1; likely needs the volunteer's vendored/macOS firmware refreshed. Flagged to Main; lease released.
- **mac-mini-m2-pro-2023** (M2 Pro): Qualification-level lab access only — no `lab exec`; lease released unused.
