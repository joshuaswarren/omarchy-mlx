# G51: Top-3 Aurora Vulkan Decode Kernel Latency Ranking & M5 Max Per-Kernel Cycle Counts (Post-Q4 Gather)

- **Date:** 2026-12-31 (UTC)
- **Baseline source commit:** `ac4fc647` (`origin/main`)
- **Latest committed Vulkan decode profile analyzed:** [`receipts/2026-12-27-qmm-hc-inject-fold/profile.log`](../2026-12-27-qmm-hc-inject-fold/profile.log) (2026-12-27, Apple M1 Max `G13C C0`, Mesa 26.3.0-devel Borealis, `Qwen4-35B-A3B-4bit` 7-layer slice = 6 GDN + 1 full-attention layer, 8 ABBA legs x 64 decode tokens)
- **Hardware cycle capture device:** Apple M5 Max (`G17C B1`, 40 GPU cores, 128 GB unified memory, 560 GB/s calibrated DRAM roof)
- **Driver / Kernel:** `Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis`, Vulkan API `1.4.370`, `timestampPeriod = 1.0 ns/tick`, Linux `7.3.0-k114c-ARCH-m5-3in1r2` (`loadavg 0.80 1.26 2.04`)
- **Live GPU clock during bursts:** `1,620,000,000 Hz` (`1.62 GHz`, `pstate 13`, sampled from `/sys/class/drm/card1/device/agx_stats` `achieved_frequency_hz`)

## Exclusions

1. **Already-fixed Q4 gather path** (PRs `#2624`, `#2639`, `#2933`, `#2999`, `#3132`):
   - `GatherQmmQ4W2R2S8SwigluBF16` — 325.0 us/tok (Arm A) / 311.2 us/tok (Arm B), 7.00 calls/tok
   - `GatherQmmQ4W2R2S4MoeEpiBF16` — 279.8 us/tok (Arm A) / 272.8 us/tok (Arm B), 7.10 calls/tok
2. **`stop_scan` window** (PR `#2945`, merged 2026-12-31):
   - Pure-Python incremental streaming stop-sequence scanner (`omarchy_mlx/stop_scan.py`) — 0 Vulkan GPU dispatches.

## Top-3 Remaining Aurora Vulkan Decode Kernels (with M5 Max Hardware Cycle Counts)

The ranking below is identical on both Arm A (default `main`) and Arm B (`MLX_OMARCHY_QMM_HC_INJECT=1`) of the latest committed Vulkan decode profile (`2026-12-27`), paired with direct cold-bank Vulkan hardware measurements on Apple M5 Max (`G17C B1`) at exact `Qwen4-35B-A3B-4bit` M=1 decode shapes:

| Rank | Kernel | Latest Profile (`2026-12-27`, 7L slice) Arm A / Arm B | M5 Max Cold-Bank Latency (med, p10–p90) | M5 Max GPU Cycles / Call (@ 1.62 GHz) | Full 40L Calls/Tok & Cycles/Tok | Effective BW (vs 560 GB/s) | AGX Shaderdb (`G17C B1`, `coreglass agx-stats`) |
|---:|---|---:|---:|---:|---:|---:|---|
| **1** | **`HcMixDownGateQ4BF16`** (`hc_mix_down_gate_q4.comp`) | **465.5 us/tok** (15.7%) / **434.7 us/tok** (15.5%), 14.21 calls/tok | **10.208 us** (10.178–10.242) | **16,537 cycles** | 80 calls · **1,322,932 cycles/tok** (816.6 us) | **122.2 GB/s** (21.8% — **4.6x headroom**) | 2,626 instrs, 2,765 ALU, 103 GPRs, 1024 threads, 0 spills, 8 KiB shared |
| **2** | **`QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M`** (`qmm_vec.comp`, GDN 4M `in_proj`) | **381.3 us/tok** (12.9%) / **364.2 us/tok** (13.0%), 6.00 calls/tok | **28.021 us** (27.956–28.151) | **45,394 cycles** | 30 calls · **1,361,815 cycles/tok** (840.6 us) | **508.8 GB/s** (90.9% of roof) | 317 instrs, 333 ALU, 95 GPRs, 1024 threads, 0 spills |
| *2-sib* | *`QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast`* *(G17C 32-col sibling, same 4M shape)* | *60.6 us/tok (1.00 call on attn layer)* | *29.258 us* *(29.172–29.406)* | *47,398 cycles* | *30 calls · 1,421,930 cycles/tok (877.7 us)* | *487.3 GB/s (87.0%)* | *504 instrs, 477 ALU, 95 GPRs, 1024 threads, 0 spills* |
| **3** | **`HcMixUpCombineQ4BF16`** (`hc_mix_up_combine_q4.comp`) | **281.3 us/tok** (9.5%) / **271.9 us/tok** (9.7%), 14.21 calls/tok | **5.531 us** (5.518–5.566) | **8,961 cycles** | 80 calls · **716,850 cycles/tok** (442.5 us) | **217.1 GB/s** (38.8% — **2.6x headroom**) | 1,126 instrs, 1,072 ALU, 103 GPRs, 1024 threads, 0 spills, 0 shared |

### Runner-Up Context Kernels (Ranks #4 and #5, Verified on M5 Max)

| Rank | Kernel | Latest Profile (`2026-12-27`, 7L slice) Arm A / Arm B | M5 Max Cold-Bank Latency (med, p10–p90) | M5 Max GPU Cycles / Call (@ 1.62 GHz) | Full 40L Calls/Tok & Cycles/Tok | Effective BW | AGX Shaderdb (`G17C B1`) |
|---:|---|---:|---:|---:|---:|---:|---|
| 4 | `QmmVecQ4WordSubgroupBF16R2S4W2FastB1` (`K=4096, N=2048, g64`) | 236.0 us/tok (8.0%) / 61.6 us + 175.2 us fused `HcInjectEpi` | 10.927 us (10.904–11.014) | 17,702 cycles | 40 calls · 708,076 cycles/tok | 432.9 GB/s | 269 instrs, 83 GPRs, 1024 threads, 0 spills |
| 5 | `Qwen4RouterFusedTopkRenormBF16` (`K=2048, E=256, top_k=8`) | 156.4 us/tok (5.3%) / 153.4 us/tok (5.5%), 7.10 calls/tok | 7.155 us (7.119–7.184) | 11,591 cycles | 40 calls · 463,624 cycles/tok | 147.1 GB/s | 566 instrs, 101 GPRs, 1024 threads, 0 spills |

## Key Bottleneck Findings

1. **`HcMixDownGateQ4BF16` (#1 latency, #1 headroom — 122.2 GB/s, 21.8% of DRAM roof):**
   - Dispatches 130 workgroups (2 output rows/WG) across 40 M5 Max cores = 3 full waves + a 10-WG tail wave (30 cores idle on wave 4).
   - Every single workgroup independently executes 4-group RMSNorm with 2 workgroup barriers and re-reads the 8,192-element `hyper` + `norm_w` vectors in Phase A and Phase B (`130x` redundant input reads per dispatch).
   - Compiles to 2,626 AGX instructions (19,792 bytes code size, 103 GPRs, 7 loops) because both the Qwen4 fast path and generic fallback paths live in one shader. Splitting a specialized Qwen4-only fast shader (`d=2048, hc=4, m=260`) or computing the 4 group RMSNorm scales once (or in a small prologue) removes redundant input reads and barrier stalls.
2. **`QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` (#2 latency — 508.8 GB/s, 90.9% of DRAM roof):**
   - Already DRAM-bandwidth-bound on M5 Max (minimal shader headroom left).
   - **Actionable routing finding:** On M5 Max (`G17C B1`), the trimmed 17-binding `R2S15W2UpfrontFast4M` (317 instrs, 28.021 us, **45,394 cycles/call**) beats the 25-binding `R2S16W2UpfrontFast` (504 instrs, 29.258 us, **47,398 cycles/call**) by **-4.2% (-2,004 cycles/call, -60,115 cycles/tok across 30 GDN layers)** on the exact same cold weight banks. Currently `qmm_g13c_multi_4m_r2s15_default_part` only enables `R2S15W2UpfrontFast4M` on `G13C`/`G13D`/`RADV GFX1201`.
3. **`HcMixUpCombineQ4BF16` (#3 latency — 217.1 GB/s, 38.8% of DRAM roof):**
   - 0 shared memory, 0 barriers, 1024 threads/core, 0 spills, but `1,126` instrs / `8,666` B code size (compiled with generic fallback) and 256 WGs on 40 cores (6.4 waves = 16-WG tail wave) over a small 1.20 MB weight footprint.

## Reproducibility & Scope Limits

- **Command:** `bash receipts/2026-12-31-g51-vulkan-decode-top3-profile/run_profile.sh`
- **Artifacts:**
  - `bench_cycles.c` — standalone Vulkan 1.3 cold-bank timestamp + `agx_stats` clock harness (compiles cleanly with `gcc -O2 -Wall -Wextra`, asserts finite non-zero outputs and valid router softmax sum).
  - `m5max-cycles.json` — raw hardware timing, tick counts, live `peak_freq_hz`, `pstate`, and cycle counts.
  - `shaderdb.log` — raw cold `AGX_MESA_DEBUG=shaderdb` compiler output from Borealis `Mesa 27.0.0-devel (git-d3ab9bb2a0)`.
  - `agx-stats.json` — `coreglass agx-stats --expect 6 --json` verification (`ok: true`, 0 spills, 1024 threads across all 6 kernels).
  - `shaderstats-summary.json` — `scripts/ci/shaderstats.py` strict parsed summary.
  - `SHA256SUMS` — SHA-256 digests of all receipt files.
- **Not measured / scope limits:**
  - Full end-to-end 40-layer `Qwen4-35B-A3B-4bit` MLX decode capture was not run in this session (installed system wheel `0.32.4.dev202612031906+9a89fad90` predates `MLX_OMARCHY_GPU_PROFILE`, and model shards are outside the sandbox). Per-token ranking is sourced directly from the latest committed Vulkan decode profile (`receipts/2026-12-27-qmm-hc-inject-fold/profile.log`, 7-layer Qwen4 slice), which reports the top 12 kernels by `|Arm B - Arm A|` delta (covering 78.7% of total GPU time; the remaining 631 us/tok is split across 40.9 smaller dispatches averaging 15.4 us/call).
  - M5 Max cycle counts are isolated cold-bank Vulkan dispatches (`>= 80–208 MiB` weight working set per kernel) multiplying measured hardware GPU timestamp nanoseconds (`timestampPeriod = 1.0 ns`) by firmware-reported live GPU clock (`achieved_frequency_hz = 1.62 GHz`, `pstate 13`).
  - Post-run Vulkan reopen check passed cleanly (`Apple M5 Max (G17C B1)`, Borealis `git-d3ab9bb2a0`).
