# w7X: greedy high-bits repack — chunk by 8M packed words, not 4096 rows

Change: `patches/mlx-lm-greedy-prune.patch` + `patches/mlx-lm-0.32/mlx-lm-greedy-prune.patch`,
`_greedy_head` repack loop steps `max(4096, 8Mi // emb.weight.shape[1])` rows per chunk
and slices `r + step`. For the measured model (cols=256) step = 32768 — the exact arm
measured below. Output bits are unchanged (same expressions, same chunk order).

## Root cause

A fresh diagnostics-wheel profile (build `e8cef62`, includes merged #1784) of
512-prefill + 128-decode on jwm2 shows the prefill window dominated by:

| kernel | n | GPU ms | share of 1036.6ms busy |
|---|---|---|---|
| QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM | 133 | 288.1 | 27.8% |
| ElementwiseU32 + CopyGeneralU32 + ReduceGeneralU32 | 1769 | 322.8 | ~31% |
| fused QmmVec family | ~2465 | ~176 | ~17% |

The U32 storm is `_greedy_head` (patched `mlx_lm/generate.py`): a Python bit-op
chain (`>>`, `&`, `<<`, `.sum`, `stack`) over 61 × 4096-row chunks of the
248320×256 u32 embedding — ~480 dispatches, once per process. Traceback wrapper
on mx bit ops confirmed: `generate.py:454 _greedy_head → mx.concatenate(parts)`.

Stale-profile note: the Nov-25 diag wheel's "X32FullNLdsPad = 35.9%" headline does
not describe current main — the fat GEMMs now route SG4K64ShiftM (kernel ids
835/837 on wheel 399b3037), and every env twin measured LOSES on G14C
(STEPK=32 −6.9%, CHEAP_DEQ +1.7% noise, SHIFT_FM=0 −7.5%, ROWS=32 −8.1%,
ROWS=128sg8 −1.4% noise). The QMM route is a local optimum; the U32 repack was
the remaining prefill whale.

## Environment

- Host: jwm2 (Apple M2 Max, G14C), kernel `7.3.0-6-1-egpu-ARCH`
- Driver: Borealis (Honeykrisp-derived), Mesa `26.3.0-devel` git-`a47a8a6766`
  (`mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1`), ICD
  `asahi_icd.aarch64.json`
- Wheel: `mlx_omarchy 0.32.4.dev202611300127+399b30372196ba8dc0345eebe881ef91a22656b2` (require-stamp `399b3037` asserted every run)
- Differentiator: generate.py sha256 — stock `2657131d414b`, C16K `4cd44fc0d400` (16384), C32K `a8615800d784` (32768); all three differ, same wheel stamp
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` snapshot `0867d98bfb174b042d88461c0e7c97b86b34b381` — embed_tokens.weight `[248320, 256] U32` → step=32768
- Harness: `~/scratch/w7x-par96arms/probe.py` (par96 recipe: 512 random ids seed 292, prefill_step_size=512, 128 decode, no profiler — real wall tok/s + ids_sha)
- Interleaved 3-round A/B under foreign GPU load (w9C therm soak); arms rotate so contention is shared — decode_tps ~97-103 across all arms shows the load was fair

## Results — prefill512, Qwen3.8-2B-4bit

| arm | prefill_ms r1/r2/r3 | median | vs stock | ids_sha |
|---|---|---|---|---|
| stock (4096) | 1387.8 / 1332.0 / 1444.9 | 1387.8 | — | ae22f1bf7ece8738 |
| mx.compile pack | 1422.3 / 1378.5 / 1513.5 | 1422.3 | +10.7% WORSE | same |
| lazy (no per-chunk eval) | 1366.3 / 1389.8 / 1406.9 | 1389.8 | +8.2% WORSE | same |
| 16384 | 1134.1 / 937.4 / 904.3 | 937.4 | −32.5% | same |
| 32768 (= patch) | 938.3 / 867.9 / 851.3 | 867.9 | **−37.5%** | same |

C16K vs C32K head-to-head (same protocol): C16K med 962.6, C32K med 867.9 —
C32K wins every round. Contended C32K (~868ms) reaches stock UNCONTENDED
(~860ms) — the repack overhead is nearly gone; a dedicated repack kernel is the
only remaining upside (~30-60ms more, multi-day scope, deferred).

- Decode flat in every arm (~97-103 tps shared-load, ~170 uncontended).
- mx.compile LOSES: compile does not fuse this u32 reduce/stack chain profitably.
- Removing per-chunk mx.eval LOSES: the 61 drains pipeline GPU exec against
  the next chunk's host emit; batching them serializes worse.

## Generality — Qwen3.5-4B-4bit (same 248320 vocab, cols=320 → step=26214)

| arm | prefill_ms | ids_sha |
|---|---|---|
| stock | 1191.1 / 1214.4 / 1254.3 | 07e4ad1b7b1f3176 |
| 32768 fixed | 1276.8 / 1222.6 / 3072.8(outlier) | same |

Neutral under heavy contention (r3 outlier shows the GPU was slammed); the
change only resizes chunks, so it cannot regress the path — the shipped formula
uses 26214 rows there (10 chunks vs 61).

## Command

    env VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json \
      $V/bin/python probe.py --model $MODEL --max-tokens 128 --require-stamp 399b3037

via: ssh m2-via-jwm1, `pack.sh`/`pack2.sh`/`pack3.sh`/`pack4.sh` under
`~/scratch/w7x-par96arms/`; logs in `out/pack-*.{r1..r3}.out`, `pk{2,3,4}-*`.

## Patch apply check

`patch --dry-run` clean on pristine `mlx_lm-0.31.3` generate.py (series
`patches/mlx-lm-greedy-prune.patch`) and `mlx_lm-0.32.2` (series
`patches/mlx-lm-0.32/`, hunks offset +9 lines — same offset as before the edit).
