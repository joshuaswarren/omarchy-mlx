# Arc Pro B60 P0: ticket-free `QmmVecQ4WordSubgroupBF16R2S16` variants (R1S16 / R4S8 / R2S32 / R2S16W2+PIPE) all wash-to-negative at 0-ULP — no shipping lever (RSI-1 #12799)

Date: 2026-12-16. Lane vibe-jw16-b60-2. Host: jw16mbp1-linux, Intel Arc Pro
B60 (BMG G21, `8086:e211`, PCI `0001:05:00.0`, xe/ANV Mesa 26.3.1,
apiVersion 1.4.363), pinned via `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`
+ `MLX_OMARCHY_ALLOW_NON_APPLE=1` + `MLX_OMARCHY_FOREIGN_ICD=intel_icd.json`.
Apple M1 Max and RTX 5060 Ti untouched. `/tmp/b60-gpu.lock` held per leg.

Worktree `wt-vibe-b60-p0` off `origin/main` `84c64afae5`. Baseline diag wheel
`0.32.4.dev202612161526+diag.84c64af`; variant wheel
`0.32.4.dev202612161602+diag.84c64af` (adds four env-gated word-geometry
variants of the R2S16 tile selected by `MLX_OMARCHY_WORD_X`; **no default
path changed**, llvmpipe/non-32-lane untouched — the lever only fires when
the env var is set and the R2S16 tile was picked). venv `~/.venvs/vibe-b60-p0`
(mlx-lm 0.32.0 + `apply-mlx-lm-patches.sh`, `MLX_DISABLE_COMPILE=1`).
Model `~/models/Qwen3.8-9B-mlx-4Bit`, raw prompt, 8 warmup + 48 decode tokens,
greedy, `scripts/bench_decode.py`. Token digest `ids_sha256_16=0d9088d544d016d1`
identical on every leg of every arm below (0-ULP).

## Profile-first findings (this session, current main)

- `INTEL_DEBUG=cs` (Mesa shader cache disabled) on the word kernel: **SIMD32,
  1015 instrs, 16 sends, 3 loops, 128 GRF registers (the SIMD32 ceiling),
  0:0 spills:fills, 0 scratch, 0 workgroup memory**. No SIMD16 compile, no
  spills — there is no register-spill lever left inside the tile, and at 128
  GRF the compiler cannot hoist more K-loop loads without spilling.
- `MLX_OMARCHY_GPU_PROFILE` steady-decode census (48 tokens) confirms the
  #2492 breakdown: `QmmVecQ4WordSubgroupBF16R2S16` is the dominant kernel;
  hot shapes gx=128/n=4096 (~118 GB/s), gx=384/n=12288 (~272 GB/s),
  gx=1/n=32 (single-WG latency), gx=7760 lm_head (~390 GB/s).
- Geometry is compile-time only: R1S16/R4S8/R2S32/R2S16W2Pipe compile to the
  *same* 1015-instr SIMD32 body as R2S16 (identical cs line); only the dispatch
  grid changes. That is why geometry cannot move the per-thread stream.

## Variants measured (matched legs, same wheel; dispatch verified per arm via
`MLX_OMARCHY_GPU_PROFILE` kernel census)

| arm (`MLX_OMARCHY_WORD_X`) | what it is | legs | med tok/s | delta vs base | verdict |
|---|---|---|---|---|---|
| (unset) base R2S16 | 512-lane, 32 cols/WG | 2+3 | 44.48 / 44.11; 43.33-43.58 | — | — |
| `r1s16` | 512-lane, 16 cols/WG (256 WGs at N=4096, 2x threads) | 2 screen + 8-leg ABBA | 44.00 / 44.22; ABBA A 35.42/35.74/39.40/34.91 vs B 34.85/9.36/38.21/34.97 (host load avg 6-8 from co-tenants) | wash to ~-1.9% under load | falsified |
| `r4s8` | 256-lane, 32 cols/WG, 4 rows/slot | 2 | 44.30 / 43.79 | wash | falsified |
| `r2s32` | 1024-lane, 64 cols/WG (64 WGs at N=4096) | 2 | 43.59 / 43.17 | ~-1.5% | falsified |
| `r2s16w2p` | R2S16 + uvec2 (W2) weight loads + double-buffered K-unroll (QMM_W2_PIPE+FAST_ONLY) | 3 | 42.35 / 42.53 / 42.78 vs base 43.33/43.58/43.41 | **-1.7%** | falsified |

All legs `0d9088d544d016d1` (0-ULP). The load-widening/pipelining arm
(r2s16w2p) is net-negative end-to-end on BMG, consistent with the R2S16W2 twin
(-1.3% kernel GPU) and the R2S8W2 PIPE twin: on ANV the extra uvec2/pipe
instructions cost more than the extra memory-level parallelism buys at the
118 GB/s narrow-row shapes.

## Conclusion

The #1 decode bottleneck on B60 is the unfused Q4 word GEMV at its
row-count bandwidth ceiling; the tile is SIMD32/128-GRF/0-spill, so neither
geometry re-splits (R1S16/R4S8/R2S32), nor uvec2 load widening, nor
software-pipelined K-unroll reaches the >= +1.5% matched-ABBA 0-ULP gate.
Combined with the 2026-12-16 walltime receipt (fusion pays the ANV
cross-workgroup ticket, -25.3%) and the 2026-12-14/15 occupancy + geometry
receipts, no ticket-free lever remains. **Receipts-only PR; no kernel or
default changes.**

## Gates

- `python3 scripts/check_compute_kernel_wiring.py`: ok (1666 declared,
  1662 referenced, 1660 dispatch rows, 1659 shader targets) on the variant
  tree; the PR itself touches only `receipts/`.
- `python3 scripts/ci/fused_parity_gate.py check`: 51 gated kernels pass
  (no fused-kernel changes).
- `python3 proofs/verify_pin.py`: clean on the PR tree (receipts-only).
