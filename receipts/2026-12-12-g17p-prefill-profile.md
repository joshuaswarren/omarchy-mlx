# w80: G17P (Apple A18 Pro, t8140, MacBook Neo) GPU-time profile + coopmat prefill tile screen

## Claim

The single largest GPU-time consumer on G17P is the coopmat prefill GEMM
the capability ladder already picks: `QmmPrefillCoopmatSG8BF16X32FullN
LdsPadK64FullM` (128-row SG8, STEP_K=64, FullM) at **59.1% of all GPU
time**. Every shipped tile variant of the family was screened against it
on the part; none beats it. The structural prefill wall on G17P is the
kernel itself, not a dispatch-pick defect.

Measured on MacLab V2 `neo` ("Apple A18 Pro (G17P B1)", MacBook Neo
t8140, Borealis Mesa 26.3.0-devel git-78d870ebcc, kernel 7.3.0-11-1-ARCH)
with `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (GDN, hk = hv = 16).

## Profile

`MLX_OMARCHY_GPU_PROFILE` on diag wheel
`mlx_omarchy-0.32.4.dev202612120111+diag.f7c556d`
(`pip install` of the wheel produces a libmlx.so without the profiler;
the wheel's `mlx/lib/libmlx.so` was copied over site-packages per its
RECORD hash). Benchmark: `score_bench.py`, decode 39.94 tok/s, prefill
439.17 tok/s, decode_digest `b13eb239f4e4b2d3`.

9,979 dispatch events, 3,414.3 ms total GPU time. Top kernels:

| kernel | GPU ms | share | n |
|--------|-------:|------:|--:|
| QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM | 2016.9 | 59.1% | 298 |
| QmmVecQ4MultiSubgroupBF16R2S16                 |  426.8 | 12.5% | —   |
| QmmVecQ4ResNormBF16                            |  198.0 |  5.8% | —   |
| QmmVecGreedyBF16                               |  191.2 |  5.6% | —   |
| QmmPrefillCoopmatM16BF16Xbf16FullN             |  153.6 |  4.5% | —   |
| GatedDeltaPrefillRecur8StagedBF16              |   78.5 |  2.3% | —   |

Wall-kernel time by dispatch grid (op=4 in all cases):

| grid | shape (M×N outputs) | GPU ms | n | ms/dispatch |
|-----:|---------------------|-------:|--:|------------:|
| 768  | 512×6144 (4×192 tiles) | 1218.3 | 131 | 9.30 |
| 256  | 512×2048 (4×64 tiles)  |  704.6 | 131 | 5.38 |
| 512  | 512×4096               |   74.7 |  12 | 6.23 |
| 64   | 128×2048               |   19.2 |  24 | 0.80 |

93% of the wall sits in the two per-layer GEMM streams (~9.3 and ~5.4 ms
per dispatch). At K=2048 the 512×6144 dispatches run ~1.4 TFLOP/s.

## Variant screen (same-wheel env-forced, pf512 unless noted)

All arms digest-identical to base.

| arm | env | result vs base |
|-----|-----|----------------|
| rows64      | `MLX_OMARCHY_QMM_COOPMAT_ROWS=64`      | +0.11% (2-pair ABBA) — flat |
| rows32      | `MLX_OMARCHY_QMM_COOPMAT_ROWS=32`      | **-11.28%** (2-pair ABBA) |
| rows64-sg4  | `MLX_OMARCHY_QMM_COOPMAT_ROWS=64sg4`   | -1.83% (2-pair ABBA) |
| staged-x    | `MLX_OMARCHY_QMM_XBF16=1`              | 352.0 vs ~400 tok/s, -12% |
| N1 raster   | `MLX_OMARCHY_QMM_N1=1`                 | pf2048 389.5 vs 421.4, **-7.6%** |
| cheap-deq   | `MLX_OMARCHY_QMM_CHEAP_DEQ=1`          | 372.2 vs ~400, -7% |
| cores=6 (occupancy step-down) | `MLX_OMARCHY_GPU_CORES=6` | diag single-leg +10%; **release-wheel 4-pair ABBA: +1.52% pf512 (1/4 pair wins), -1.4% pf2048 — noise, not a win** |

The cores=6 screening leg on the diag wheel showed +10% pf512 but did
not replicate under interleaved ABBA on the release wheel
(`+5caa93e7ca`, `--pf-reps 4`); the single-leg reading was a
warmup/rep-count artifact.

## Fence-step-cap ladder (mlx-lm `_OMARCHY_FENCE_STEP_CAP`)

w95's G17S win (#2240, +26% pf512 / +63% pf2048 at cap 2048) was
transfer-tested here on the same release wheel. G17P submits 2048-token
chunks with **zero drm_sched fence events** (dmesg count 0 before and
after every cap leg) — the part never nears the 1000 ms fence the cap
exists to avoid, so lifting it buys nothing.

Matched ladder (`sed` on the installed `_OMARCHY_FENCE_STEP_CAP`, then
a 3-pair interleaved ABBA of the env-expressible endpoints
`MLX_OMARCHY_FENCE_CAP` on vs `=0` (= cap 2048), pf2048, release wheel
`+5caa93e7ca`; all legs digest-identical `b356e8c98b75`):

| cap | pf512 tok/s | pf2048 tok/s (median per leg) |
|----:|------------:|------------------------------|
| 64 (base) | 415.87 / 416.00 | 338.4 / 307.4 / 304.7 |
| 2048 (or `FENCE_CAP=0`) | 416.18 / 415.59 | 316.0 / 313.0 |

pf2048 pair deltas: -6.6%, +1.8%, (base-only leg 304.7) — mixed noise,
no consistent direction; pf512 flat ±0.3 tok/s. Mid-rungs 512/1024
landed inside the same thermal noise band (398.7 cold-start / 347.4).
**G17P does not join `_OMARCHY_FENCE_STEP_CAP_BY_DEVICE`.**

## Verdict

G17P reaches the 128-row SG8 K64 tile through the unlisted-part
capability ladder (`qmm_coopmat_rows128_requested`), and that pick is
the measured best on the part — opposite of G17S, which needs its
rows-32 exception. No env-gated variant clears the bar; the next
structural prefill win on G17P requires kernel work (a tile/staging
variant that lifts the ~1.4 TFLOP/s dispatch rate), not a gate
admission. Selector annotated with this measured verdict.

4B-class surface could not be exercised on this box: Inkling-2-Mini-4bit
OOMs at vkAllocateMemory (738 MB request against 3.6 GB active) and the
`SiddhJagani/Qwen3-4B-mlx-4Bit` repo requires auth.

## Provenance

- Worktree main `7537036cc` (post-#2189); diag wheel `+diag.f7c556d`,
  release verify wheel `+5caa93e7ca`; `scripts/mlx_provenance.py`
  shape verified by wheel stamp in each leg's `env` field.
- Profile file `/home/g17p/w80/prof1.ndjson` on the bench box
  (device "Apple A18 Pro (G17P B1)", period_ns=1.0, 951 submissions,
  8,188 barriers / 3,129 skipped).
- Exact commands: `score_bench.py --model SiddhJagani/Qwen3.8-2B-mlx-4Bit
  --prompts prompts.jsonl --out <file> --decode-new 8 --decode-limit 1
  --decode-passes 1 --pf-tokens <512|2048> --pf-reps <3|4>` under each
  arm env; `abba.py --pairs 2|4` for interleaved runs.
