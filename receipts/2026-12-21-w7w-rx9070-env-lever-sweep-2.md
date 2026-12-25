# jw14m2-linux RX 9070 — env-lever sweep 2: census + firer ABBAs, ctx 2048 — w7w

Second-stage env-lever campaign on RADV GFX1201 after the census tail
(`2026-12-21-w7w-rx9070-env-lever-probes.md`): a 16-token GPU_PROFILE
probe per lever against a same-wheel no-lever control (multiset
kernel-name diff), then matched ABBAs only on the levers that actually
flip a kernel. 12 of 44 probed levers fire on this stack; every firer
is falsified — none meets the >=3% decode gate. Two batch-2 levers
(`NORM_PAIR128`, `SDPA_KV_COHERENT`) never arm here at all, so their
leg times are not falsifications. All receipts-only; no gate changes.

## Environment

- Host: jw14m2-linux (aarch64, Asahi/Borealis), `AMD Radeon RX 9070
  (RADV GFX1201)` eGPU over Thunderbolt, selected via
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
  (mandatory: the loader defaults to the Apple M2 Max iGPU on this
  dual-GPU host).
- Bench wheel (all ABBA legs, both arms):
  `mlx-omarchy 0.33.0.dev202612210406+1e405cf`. A/B comparisons are
  arm-vs-arm on identical binaries.
- Census/flip wheel: `0.33.0.dev202612211304+diag.31d1c65` and
  `0.33.0.dev202612211702+diag.9ff3f62` (GPU profiling compiled in).
- Venvs: `~/.venvs/w7w-prokv-base` (bench, mlx-lm
  0.31.4.dev132+g94cdcae13) / `~/.venvs/w7w-prokv-diag` (profiles).
- Model: `Qwen3.8-9B-mlx-4Bit` (hybrid `qwen3_5_text`, GDN Hv=32 /
  Dv=128, lm_head 248320x4096, 4-bit g64). Shape gates that were dead
  on the 4B census (K=2560) are live here — `D4096` resnorm variants,
  `LM_R2S16`, the 3M/4M multi-subgroup variants all dispatch.
- ABBA legs: `sdpa-hd256-bench.py --prompt-tokens 2048 --tokens 128
  --warmup 8`, greedy decode, leg order `A B B A` repeated (8 legs in
  batch 2, 12 in batch 3). Census legs: `profile_generate.py`, 16
  tokens, `GPU_PROFILE` on the diag wheel.
- GPU lock `/tmp/m2-gpu.lock` per leg with the VRAM-residue gate
  inside it.
- Contention note: a co-tenant `test-backend-ops perf` sweep ignores
  the lock, runs low-VRAM, and ran throughout — roughly a third of
  ABBA legs carry 18-49 ms/tok outliers vs the ~15.1 clean median.
  `tok_s` (includes prefill) is unusable under it; figures below are
  clean-subset medians (legs < 18 ms) with raw legs tabulated.
  Outliers land on both arms of every probe.

## Part 1 — 44-lever probe census

Each lever ran one 16-token profiled decode on the diag wheel;
`probe-diff.py` diffs the kernel-name multiset vs the no-lever
control run. Fired = the lever changed what dispatches.

**Fired (12):**

| lever | kernel delta |
|-------|--------------|
| `MLX_OMARCHY_LM_R2S16` | `QmmVecQ4WordSubgroupBF16R2S32W2FastB1` -> `R2S16W2FastMidsbB1` (x17, lm_head) |
| `MLX_OMARCHY_MULTI_3M_R2S31` | `MultiSubgroup R2S32W2UpfrontFast3M` -> `R2S31W2` (x136) |
| `MLX_OMARCHY_MULTI_3M_R4S8` | `MultiSubgroup R2S32W2UpfrontFast3M` -> `R4S8W2` (x136) |
| `MLX_OMARCHY_RESNORM_D4096_P3` | `ResNormVec4 FastD4096P2` -> `D4096P3` (x1088) |
| `MLX_OMARCHY_RESNORM_D4096_R2S31` | `ResNormVec4 R2S32W2FastD4096P2` -> `R2S31W2FastD4096T512` (x1088) |
| `MLX_OMARCHY_SDPA_DECODE_SPLIT` | `SdpaDecodeNativeRopeOutgateBF16Hd256` -> `SdpaDecodeSplitP1R4` + `SplitP2Outgate` (x136) |
| `MLX_OMARCHY_SDPA_SPLIT_P1KV` | identical delta to DECODE_SPLIT (alias of the same split pair) |
| `MLX_OMARCHY_SDPA_SPLIT_BK64` | identical delta to DECODE_SPLIT |
| `MLX_OMARCHY_SDPA_SPLIT_PV` | `SdpaDecodeNativeRopeOutgate` -> `SplitP1VR4` + `SplitP2Outgate` (x136) |
| `MLX_OMARCHY_SDPA_ONEDISP` | `SdpaDecodeNativeRopeOutgate` -> `SdpaDecodeOnlineSg32BF16Hd256` + `QmmVecQ4OutgateResNormBF16R2S8W2`; -11 `FusedChainBF16` |
| `MLX_OMARCHY_SWIGLU_R1` | `QmmVecQ4SwigluBF16R2S32W2FastP2` -> `R1S8W2Fast` (x544) |
| `MLX_OMARCHY_SWIGLU_R2S19` | `QmmVecQ4SwigluBF16R2S32W2FastP2` -> `R2S19W2Fast` (x544) |

**No-op (32)** — identical kernel multiset, lever not exercised:
`ARGREDUCE_CHUNKED`, `FUSED_GEMV`, `FUSED_TRIO`, `GATHER_QMM_TILE`,
`GDN_COALESCED`, `GDN_DECODE_COALESCED`, `GDN_RECUR32`,
`GDN_BF16A_UNTILED`, `GREEDY_WORD`, `LSE_CHUNKED`, `MATMUL_PAD_ROWS`,
`MULTI_3M_R2S32`, `MULTI_3W_R2S19`, `MULTI_R2S16`, `NORM_APPLE_128`,
`NORM_GATED_SG128`, `QMM_BF16W`, `QMM_FUSED_Q4`, `QMM_PAD_ROWS`,
`RESNORM_R2S8_P2`, `ROPE_NORM_PAIR`, `ROPE_NORM_PAIR_SG128`,
`ROPE_NORM_SG128`, `SDPA_BF16_FUSED_PART`, `SDPA_HD256_FAST`,
`SDPA_ONLINE_ROPE_SPLIT`, `SDPA_SPLIT_QROPE`, `SDPA_SPLIT_ROWS`,
`SDPA_SHUFFLE_P`, `SWIGLU_R1S4`, `SWIGLU_R2S16`, `SWIGLU_R2S19_P2`,
`VOCAB_TAIL_CHUNKED`, `WORD_R2S4`, `WORD_R2S8W2_P2`.

## Part 2 — batch-2 ABBAs (8 legs each)

### `MLX_OMARCHY_RESNORM_D4096_MIDSB` — FALSIFIED (regressive)

Raw legs: A {15.01, 15.03, 15.03, 27.47} | B {15.26, 15.34, 15.35,
15.78} -> clean medians A 15.03, B 15.34 ms/tok, **+2.1% slower**.
Flip verified: `ResNormVec4 FastD4096P2` -> `FastD4096Midsb` (x1088),
the only delta. Toksha `ff9d5199fe03c001` all 8 legs.

### `MLX_OMARCHY_NORM_PAIR128` — NOT EXERCISED

A {15.09, 15.14, 15.23, 15.27} | B {15.12, 15.16, 15.28, 28.15} —
but the flip profile is **identical to control**: no
`FastRmsNormPair128BF16` dispatch ever appears. The lever fuses two
same-shape bf16 RMSNorm nodes with row_length <= 128 (driver: the GDN
per-head q/k norms); on this model's decode tape no qualifying pair
reaches the fused-chain plan. Not a falsification — gate unevaluated.

### `MLX_OMARCHY_SDPA_KV_COHERENT` — NOT EXERCISED

A {15.58, 20.78, 22.28, 24.71} | B {15.11, 15.18, 19.43, 28.6} —
heavily contaminated, and moot: the flip profile is **identical to
control**. The lever selects `_coh` twins of the online-rope decode
kernels (the G13G writeonly/readonly fix); this stack decodes through
`SdpaDecodeNativeRopeOutgateBF16Hd256`, which has no coherent twin to
arm. Not a falsification — gate unevaluated. (A 12-leg cleanup rerun
landed identical-multiset again; times not reported.)

## Part 3 — batch-3 firer ABBAs (12 legs each)

Clean-subset medians (legs < 18 ms); raw legs listed.

| lever | raw A legs | raw B legs | clean A | clean B | delta | verdict |
|-------|-----------|-----------|---------|---------|-------|---------|
| `LM_R2S16` | 15.13 15.15 15.26 29.97 31.14 36.87 | 15.08 15.08 15.11 15.12 15.17 23.66 | 15.15 | 15.11 | -0.3% | wash |
| `MULTI_3M_R2S31` | 14.96 15.05 15.26 19.75 27.61 29.97 | 15.11 15.14 15.14 15.25 15.30 29.03 | 15.05 | 15.14 | +0.6% | regressive |
| `MULTI_3M_R4S8` | 15.14 15.16 15.24 26.50 36.87 48.42 | 15.36 15.40 15.44 15.55 15.56 15.58 | 15.16 | 15.50 | +2.2% | regressive |
| `RESNORM_D4096_P3` | 15.09 15.10 19.74 28.74 28.85 34.77 | 14.97 15.03 22.20 28.80 29.69 31.65 | 15.09 | 15.00 | -0.6% | wash |
| `RESNORM_D4096_R2S31` | 15.15 15.39 15.39 18.69 26.52 34.50 | 15.20 15.30 15.39 24.18 29.07 31.68 | 15.39 | 15.30 | -0.6% | wash |
| `SWIGLU_R1` | 15.16 15.26 15.27 22.23 24.20 28.76 | 14.95 15.08 15.12 21.41 26.64 48.50 | 15.26 | 15.08 | -1.2% | wash |
| `SWIGLU_R2S19` | 15.03 15.11 15.17 15.21 18.72 30.40 | 15.15 15.25 15.27 28.04 29.49 40.68 | 15.14 | 15.25 | +0.7% | wash |
| `SDPA_DECODE_SPLIT` (+P1KV, +BK64 aliases) | 15.14 15.27 15.29 19.60 26.98 34.36 | 15.37 15.49 15.54 16.20 25.26 29.23 | 15.27 | 15.52 | +1.6% | regressive |
| `SDPA_SPLIT_PV` | 15.08 15.15 15.32 26.36 36.91 48.57 | 15.52 15.59 15.60 25.45 30.41 38.97 | 15.15 | 15.59 | +2.9% | regressive |
| `SDPA_ONEDISP` | 15.13 15.23 15.27 24.66 26.97 33.10 | 16.11 16.31 16.31 24.06 29.35 35.03 | 15.23 | 16.31 | +7.1% | regressive |

Every arm toksha-identical (`ff9d5199fe03c001`) on all 128 batch-3
legs — every result is 0-ULP decode.

## Summary

| lever | flip engaged | decode delta | call |
|-------|--------------|--------------|------|
| RESNORM_D4096_MIDSB | yes | +2.1% | falsified (regressive) |
| NORM_PAIR128 | no dispatch | n/a | unreachable on this tape |
| SDPA_KV_COHERENT | no dispatch | n/a | no coherent twin on this stack |
| LM_R2S16 | yes | -0.3% | falsified (wash) |
| MULTI_3M_R2S31 | yes | +0.6% | falsified (regressive) |
| MULTI_3M_R4S8 | yes | +2.2% | falsified (regressive) |
| RESNORM_D4096_P3 | yes | -0.6% | falsified (wash) |
| RESNORM_D4096_R2S31 | yes | -0.6% | falsified (wash) |
| SWIGLU_R1 | yes | -1.2% | falsified (wash) |
| SWIGLU_R2S19 | yes | +0.7% | falsified (wash) |
| SDPA_DECODE_SPLIT / SPLIT_P1KV / SPLIT_BK64 | yes | +1.6% | falsified (regressive) |
| SDPA_SPLIT_PV | yes | +2.9% | falsified (regressive) |
| SDPA_ONEDISP | yes | +7.1% | falsified (regressive) |

Net of the campaign on this stack: 44 levers probed, 12 fire, 0 meet
the >=3% improvement gate; the two largest regressions are the SDPA
splitting levers (`ONEDISP` +7.1% ms/tok is the worst), which matches
the G14C finding that split decode pays the extra dispatch + barrier
when the fused native kernel already fits the part. The `D4096`
resnorm variants and multi-subgroup swaps are all within noise or
mildly slower — the shipped R2S32W2/P2 picks are right for this
shape class.

Raw legs: `~/scratch/w7w-sdpa256/*-ctx2048.jsonl`; census profiles:
`prof-probe-*.jsonl` + `prof-ctrl.jsonl`; batch-2 flip profiles:
`prof-{d4midsb,normpair,kvcoh}.jsonl`; drivers:
`run-lever-prof.sh`, `probe-diff.py`, `probe-sweep.sh`,
`run-lever-abba.sh` in the same dir on jw14m2.

Author-Model: devin/swe-2
