# jw14m2-linux RX 9070 — Multi-4M R2S15 arm isolation: admission verified, no headroom — w7y

RSI-1 sprint probe (Joshua #12799/#12812). Profile-first, one concrete
hypothesis, 0-ULP token parity, matched interleaved timing. Receipts-only;
no code changes.

## Environment

- Host: jw14m2-linux (aarch64), `AMD Radeon RX 9070 (RADV GFX1201)` eGPU,
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` (mandatory —
  the loader otherwise picks the Apple M2 iGPU on this dual-GPU host).
- Wheel: `mlx-omarchy 0.33.0.dev202612211702+diag.9ff3f62` (GPU profiling
  compiled in); venv `~/.venvs/w7w-prokv-diag`, mlx-lm
  `0.31.4.dev132+g94cdcae13`.
- Model: `/home/joshuawarren/models/Qwen3.8-9B-mlx-4Bit` (the w7w census
  model; hybrid GDN, lm_head 248320x4096 q4 g64).
- GPU lock `/tmp/m2-gpu.lock`; `MLX_DISABLE_COMPILE=1`, `HF_HUB_OFFLINE=1`,
  greedy temp=0.

## Fresh decode profile (xray-ingested, 64 tokens, ctx~70)

`MLX_OMARCHY_GPU_PROFILE` NDJSON -> `coreglass xray` ranked bottlenecks.
Decode window 2364.7 ms wall, 1992.98 ms GPU-busy (84%): the remaining ~16%
is inter-dispatch gap on a serial dependent chain (see "open lever" below).

| share | kernel | n | avg |
|---|---|---|---|
| 30% | `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2` | 4032 | 149 us |
| 26% | `QmmVecQ4SwigluBF16R2S32W2FastP2` | 2016 | 255 us |
| 15% | `QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` | 1512 | 198 us |
| 9%  | `QmmVecQ4WordSubgroupBF16R2S32W2FastB1` (lm_head) | 63 | 2880 us |
| 5%  | `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M` | 504 | 211 us |
| 5%  | `SdpaDecodeNativeRopeOutgateBF16Hd256` | 504 | 190 us |
| 8%  | GDN trio (ConvDecode + GatedDeltaSg32 + FastNormGatedOnly) | 4536 | ~35 us |

## Hypothesis under test

`QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M` — the fused 4-member
30-cols/WG tile — reached RADV GFX1201 as a passenger of #2673
(`qmm_g14c_fast_only_default_part` admission); its on/off was never
isolated on this part. The Dec-22 falsified-arm table says multi-tile
geometry is residency-bound, so a G13C-tuned 30-col pick could plausibly
be wrong on RADV's wave64 scheduler. `MLX_OMARCHY_MULTI_4M_R2S15=0`
re-routes the 4-member group to the generic multi fallback
(`R2S16W2UpfrontFast`, 32 cols/WG).

**Hypothesis:** the 4M arm might cost decode time on RADV.
**Result: FALSIFIED — the arm is the better pick; keep it.**

## Method (same-stream interleaved, banding-proof)

Per-token lever toggling: `MLX_OMARCHY_MULTI_4M_R2S15` is read live per
eval, so alternating it *every token inside one 96-token decode stream*
makes both arms see identical host clock banding (round-level ABBA on
this host drifts ~2x between rounds — the resnorm-d4096 receipt's same
problem). GPU_PROFILE spans attributed to per-token windows by host-side
CLOCK_MONOTONIC markers (same clock as the profiler submission stamps).

## Result

Identical dispatch counts each arm (the 4-member group fuses either
way; only the tile differs). Per-dispatch GPU time over ~48 token
windows/arm:

| arm | kernel | n | total | per-dispatch |
|---|---|---|---|---|
| ON  | `R2S15W2UpfrontFast4M` | 1152 | 152.2 ms | **132.1 us** |
| OFF | `R2S16W2UpfrontFast` | 1176 | 181.3 ms | **154.2 us** |

The R2S15-4M tile runs the same 4-weight group **~14% faster** than the
32-col generic multi (~0.53 ms/token saved, ~1.7% of decode GPU-busy).
Flip verified: the `4M` kernel is absent from OFF-arm spans and vice
versa — the delta is the named pair only.

**0-ULP parity:** an 8-round process probe (4 ON / 4 OFF full rounds,
ctx 512, 48 tokens each) produced greedy toksha `7e122cc5a5c00c51` on
every round of both arms — token-identical streams, confirming the
established rule that slot/column geometry changes are 0-ULP (the
per-lane K accumulation order is unchanged).

## Verdict

Falsified dead-end for a speedup sprint: the shipped default is already
the better arm on RADV; there is nothing to change. ~1.7% of decode GPU
is already banked by the admission.

## Remaining open lever (for the next sprint)

~16% of the decode window is GPU-idle between dispatches (~240
dispatches/token, ~25 us submission turnaround each on this eGPU path).
That exceeds every per-kernel gap left in the profile. The only past
attempt at the dispatch layer (`rx9070-coalesce`, submission batching)
regressed ~35% e2e and its tree is gone — a correctly-shaped submission
pipelining experiment is the only remaining lever sized to clear a 3%
e2e bar, but it is host-queue work, not a shader arm.

Probe scripts and raw NDJSON: m2 `/tmp/w7y_probe_4m*.py`,
`/tmp/w7y_4m*_prof.ndjson`, `/tmp/w7y_4mt_marks.jsonl`.
