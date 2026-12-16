# Arc Pro B60 (BMG G21) decode wall-time breakdown: unfused word GEMV is 67% of kernel span at its weight-stream bound; every fusion lever is negative on ANV (ticket epilogue) — no >= +1.5% 0-ULP lever found

Date: 2026-12-16. Lane vibe/b60-p0. Host: jw16mbp1-linux (Asahi Linux aarch64),
Intel Arc Pro B60 (BMG G21, `8086:e211`, PCI `0001:05:00.0`, xe, ANV Mesa,
apiVersion 1.4.363), pinned via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` +
`MLX_OMARCHY_ALLOW_NON_APPLE=1` + `MLX_OMARCHY_FOREIGN_ICD=intel_icd.json`.
Apple M1 Max and RTX 5060 Ti untouched. PCIe runtime PM pinned `on` on the
whole TB chain (`0001:01:00.0`..`0001:05:00.0`) for every leg; `/tmp/b60-gpu.lock`
held per leg.

Worktree `wt-vibe-b60-p0` off `origin/main` `8c22148b7f`; diag wheel
`0.32.4.dev202612161402+diag.8c22148` in `~/.venvs/vibe-b60-p0` (mlx-lm 0.32.0,
`apply-mlx-lm-patches.sh` applied, `MLX_DISABLE_COMPILE=1`).
Model `~/models/Qwen3.8-9B-mlx-4Bit` (Qwen3.5 hybrid GDN, HD=256, 32 layers),
801-token raw prompt, 8 warmup + 48 decode tokens, greedy, `scripts/bench_decode.py`.
Token digest `ids_sha256_16=8a48d53658656eb1` identical on every leg of every
arm below (0-ULP).

## Baseline

Clean steady decode **44.04 tok/s median** (22.72 ms/tok), legs
44.04/44.04/44.07/43.90. Matches the 2026-12-15 geometry receipt's 43.6 regime.

## Per-token wall breakdown (MLX_OMARCHY_GPU_PROFILE + STEP_TIMELINE + WAVE_DIAG, 50 steady 560-dispatch submissions)

| component | per token | share |
|---|---|---|
| dispatches | 560 | — |
| waves (wave-diag: nodes=560 waves=416 raw=551) | 416 | — |
| dispatch barriers (bar=1 records) | 415 | — |
| kernel-span sum (profiled; spans include intra-submission stall) | ~25.9 ms | ~90% of profiled wall |
| intra-submission gaps p50 | 1.1 us | — |

Whole-run GPU busy fraction is 7.99% only because the span includes model load;
during decode the kernel spans dominate the wall (86-90%), i.e. B60 decode is
**kernel-span bound, not host-wait bound** (contrast RX 9070's 8.4% busy,
receipts/2026-12-16-vibe-rx9070-p0-walltime-breakdown.md).

### Kernel census per decode token (profiled ms/tok; profile inflates spans ~13%)

| kernel (shape) | /tok | ms/tok | share | eff. BW |
|---|---:|---:|---:|---:|
| QmmVecQ4WordSubgroupBF16R2S16 gx=128 n=4096 | 88 | 6.26 | 24% | ~118 GB/s |
| QmmVecQ4WordSubgroupBF16R2S16 gx=384 n=12288 | 64 | 5.89 | 23% | ~272 GB/s |
| QmmVecQ4WordSubgroupBF16R2S16 gx=256 n=8192 | 32 | 2.19 | 8.5% | ~244 GB/s |
| QmmVecQ4WordSubgroupBF16R2S16 gx=1 n=32 (GDN in_proj_a/b) | 48 | 1.28 | 5.0% | latency (1 WG) |
| QmmVecQ4WordSubgroupBF16R2S16 gx=32 n=1024 | 16 | 0.44 | 1.7% | latency |
| QmmVecQ4WordSubgroupBF16R2S16 gx=7760 n=248320 (lm_head) | 1 | 1.30 | 5.0% | ~390 GB/s |
| **QMM word subtotal** | **249** | **17.36** | **67.2%** | |
| BinaryVecBF16 (n=4096 x72, n=12288 x64) | 136 | 2.13 | 8.2% | latency |
| GatedDeltaDecodeConvNormBF16PfGqa | 24 | 2.11 | 8.1% | latency (87.7 us each) |
| FastRmsNormBF16 gx=1 n=4096 | 65 | 1.64 | 6.4% | latency (25.3 us each) |
| UnaryVecBF16 | 40 | 0.64 | 2.5% | latency |
| FastRopeNormBF16 | 16 | 0.52 | 2.0% | latency |
| SdpaDecodeOnlineSg32BF16Hd256 | 8 | 0.38 | 1.5% | — |
| ArgReduce/LogSumExp argmax chain | 4 | 0.52 | 2.0% | — |
| CopyGeneralU128 + SliceUpdatePairU128 | 16 | 0.34 | 1.3% | — |
| GatherDequantBF16 | 1 | 0.16 | 0.6% | — |

## #1 bottleneck and why it is stuck

The #1 item is the unfused Q4 word GEMV (`QmmVecQ4WordSubgroupBF16R2S16`,
2x16w2 BMG default): 249 dispatches/tok, 67% of kernel span. Its effective
bandwidth scales with output rows (118 GB/s at N=4096/gx=128 up to ~390 GB/s
at lm_head N=248320) — the row-count/MWP ceiling already characterized in
receipts/2026-12-14-b60-word-gemv-occupancy.md (82 vs 323 GB/s is row count).
Geometry (2x8w2/2x16/2x4), W2, PIPE, K-split, FAST_ONLY were all measured
wash/negative there and re-confirmed below.

The #2 structural fact: **on ANV every fused GEMV column (multi / swiglu /
resnorm / outgate / in_proj_a/b fold) ends in a cross-workgroup ticket
(memoryBarrierBuffer + atomicAdd + last-WG serial epilogue) costing
~150-200 us/dispatch** (receipts/2026-12-09-b60-fused-gemv-off). Re-confirmed
on current main below: `MLX_OMARCHY_FUSED_GEMV=1` is **-25.3%**. So the
dispatch-count-reduction route that paid on GFX1201 is unavailable on BMG —
the 48 single-WG n=32 in_proj_a/b GEMVs (1.28 ms/tok) and the 136 BinaryVec
cannot be folded without paying the ticket.

## Levers measured this session (matched interleaved ABBA, `scripts/defer_commit_abba.py`, all legs ids `8a48d53658656eb1`)

| lever (arm A vs B) | legs | A med tok/s | B med tok/s | delta | verdict |
|---|---:|---:|---:|---:|---|
| `MLX_OMARCHY_QMM_GEOM` 2x16w2 vs 2x8w2 (2x8w2 carries the dedicated swiglu epilogue) | 8 | 44.10 | 44.25 | +0.33% | wash |
| `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS` 0 vs 2304 (admit fused rope+norm+KV+SDPA on BMG) | 12 | 43.97 | 43.98 | ~0 | wash |
| `MLX_OMARCHY_GDN_INPROJ_BA_FOLD` 0 vs 1 (fold n=32 a/b GEMVs into GDN kernel) | 8 | 44.02 | 44.08 | +0.12% | wash |
| `MLX_OMARCHY_QMM_FAST_ONLY` unset vs 1 | 8 | 43.49 | 44.03 | +1.23% | not reproducible: repeat 12-leg run A 44.00 vs B 44.00 — falsified |
| `MLX_OMARCHY_FUSED_GEMV` unset vs 1 | 8 | 44.04 | 32.88 | **-25.3%** | confirms unfused default; fusion ticket cost on ANV |

Prior B60 receipts already falsified: geometry sweep (2026-12-15), PIPE/W2
twins (2026-12-15 wb2), FAST_ONLY bandwidth curve (2026-12-14), K-split
(2026-12-14), apple norms (2026-12-13), int8/gather defaults (2026-12-14),
transfer-scoped barriers (2026-12-13), SealKV (2026-12-13), sdpa_online HD128
admission (shipped, 2026-12-08), GDN conv+norm coalesced Sg32Fast (shipped,
2026-12-11). Compute-scoped barriers are already default on discrete parts and
the wave-merge question closed null in #2487.

## Conclusion

No lever reached the shipping gate (matched 8-leg interleaved ABBA, >= +1.5%
end-to-end wall-clock at 0-ULP) on Arc Pro B60. Decode wall is kernel-span
bound; the dominant word-GEMV is at its row-count bandwidth ceiling; every
dispatch-fusion lever that could cut the 560 dispatches/tok pays the ANV
cross-workgroup ticket epilogue and is net-negative. Shipped as receipts only.

## Gates

`python3 proofs/verify_pin.py`: 11 source pins match (clean `8c22148b7f` tree).
`python3 scripts/ci/fused_parity_gate.py check`: pass (no kernel changes).
