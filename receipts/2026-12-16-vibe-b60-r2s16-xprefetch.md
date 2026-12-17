# B60 (BMG G21) R2S16 word-GEMV x-quad prefetch: FALSIFIED at -1.22% decode tok/s, 0-ULP, 12-leg ABBA (RSI-1 #12799/#13295)

Wave 2 of the B60 Vulkan decode series after PR #2506 (R2S8W2 x-quad prefetch,
+3.10% default-ON). Gate: default-ON only if matched 12-leg interleaved ABBA proves
>= +2.0% decode tok/s with 0-ULP parity on all 12 legs. Result: **-1.22%, gate not
met -> receipts-only; the shader change is NOT merged** (branch
`wG1/b60-r2s16-xprefetch` @ `d8a09377b1` kept for reference only).

## Mandatory pre-patch profile (profile-first gate, #13295)

Host jw16mbp1-linux, Intel Arc Pro B60 (BMG G21, `0001:05:00.0 xe`, ANV Mesa
26.3.1), Intel ICD only (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`,
RTX 5060 Ti untouched). Base = `fb0adb9ac9` (wG1/b60-r2s8w2-xprefetch tip, includes
wave-1), diag wheel `0.32.4.dev202612162322+diag.fb0adb9` built on spark (cp314),
installed in fresh `~/.venvs/wave2-a`. Model `~/models/Qwen3.8-9B-mlx-4Bit`,
`bench_decode.py --prompt 'What is the capital of France?' --raw-prompt
--tokens 64 --seed 0`, mlx-lm 0.32.0 + `apply-mlx-lm-patches.sh`,
`MLX_DISABLE_COMPILE=1`, `flock /tmp/b60-gpu.lock` per leg. Captured with
`MLX_OMARCHY_GPU_PROFILE` (Vulkan timeline) + `INTEL_DEBUG=cs`; coreglass
`xray --summary` on the profile stream confirms the ranking below.

Clean baseline this session: 44.36 tok/s median (ABBA arm-A), profile run
33.03 tok/s cold, `ids_sha256_16=deea6e6347ce531d`.

Decode kernel ranking, last 64 submissions (25.79 ms/tok kernel span, 558
dispatches/tok):

| share | kernel | ms/tok | n/tok |
|---|---|---:|---:|
| 67.4% | `QmmVecQ4WordSubgroupBF16R2S16` (n=4096 6.26, n=12288 5.89, n=8192 2.19, n=248320 1.30, n=32 1.29, n=1024 0.45) | 17.38 | 248 |
| 8.3% | `BinaryVecBF16` (Add n=4096, Mul n=12288, Mul n=4096) | 2.14 | 136 |
| 8.1% | `GatedDeltaDecodeConvNormBF16PfGqa` (n=128 gx=32) | 2.09 | 24 |
| 6.4% | `FastRmsNormBF16` (n=4096) | 1.64 | 65 |
| 2.6% | `UnaryVecBF16` (Sigmoid n=12288) | 0.66 | 40 |
| 2.1% | `FastRopeNormBF16` | 0.55 | 16 |
| 1.1% | `SdpaDecodeOnlineSg32BF16Hd256` | 0.28 | 8 |

#1 is still the Q4 word GEMV, now the **R2S16** variant (SLOTS_PER_GROUP=16,
512-lane WGs) — wave-1's prefetch landed on the R2S8W2 (W2) body only. The
non-W2 `Q4_ROWS` fast-tile loop (qmm_vec.comp `#else` at ~line 1813) loads
`xa`/`xb` x-quads after the weight/scale/bias loads and before the FMA block —
the same exposed-load structure wave-1 fixed. Hence the wave-2 candidate.

## Change (0-ULP by construction, load-order only)

`overlay/mlx/backend/omarchy/shaders/qmm_vec.comp`, non-W2 `Q4_ROWS` fast-tile
loop: prime iteration 0's `xa`/`xb`, and inside the loop prefetch iteration
`wi_+1`'s `xa`/`xb` before the current FMA block (guarded by
`wi_+1 < Q4_FAST_ITERS(words_per_row) && w_next < words_per_row`, no OOB read).
`dot[]`/`acc[]` FMA chain and `input_sum` order untouched. glslangValidator-clean
for both the R2S16 and R2S8W2 define sets.

ANV/Xe compiler stats (`INTEL_DEBUG=cs`, fresh `MESA_SHADER_CACHE_DIR`): all
decode shaders SIMD32 / 128 GRF / 0:0 spills:fills in BOTH arms — the dominant
word-GEMV tile is 558 instrs / 9088 code / 61 sends / 149242 est. cycles (base)
vs 549 instrs / 7088 code / 22 sends / 82179 cycles (patched) — no register
cliff, so the regression is issue-timing, not spills.

## Matched 12-leg interleaved ABBA (A,B,B,A x3 pairs), B60 lock held per leg

A = base wheel `diag.fb0adb9` (`~/.venvs/wave2-a`), B = patched wheel
`diag.d8a0937` (`~/.venvs/wave2-b`), both built on spark (cp314).

| leg | tok/s | ids_sha256_16 |
|---|---|---|
| p1A | 44.417 | deea6e6347ce531d |
| p1B | 43.658 | deea6e6347ce531d |
| p1B | 43.920 | deea6e6347ce531d |
| p1A | 44.461 | deea6e6347ce531d |
| p2A | 44.301 | deea6e6347ce531d |
| p2B | 43.942 | deea6e6347ce531d |
| p2B | 43.490 | deea6e6347ce531d |
| p2A | 44.237 | deea6e6347ce531d |
| p3A | 44.535 | deea6e6347ce531d |
| p3B | 43.830 | deea6e6347ce531d |
| p3B | 43.807 | deea6e6347ce531d |
| p3A | 44.212 | deea6e6347ce531d |

A median 44.359 (n=6, range 44.21-44.54); B median 43.818 (n=6, range
43.49-43.94); **delta -1.22%**, zero overlap between arms, **0-ULP on all 12
legs** (`ids_sha256_16=deea6e6347ce531d` everywhere).

## Gate decision

-1.22% < +2.0% gate -> **receipts-only, NOT default-ON, code not merged**.
The x-quad prefetch pays on the W2 hoisted body (R2S8W2, +3.10%) but is
net-negative on the non-W2 fast-tile body (R2S16): the extra live xa/xb quads
plus the per-iteration guard branch cost more than the hidden x-load latency
in the 512-lane/S16 geometry. Next-lever note: after QMM (67%), the
latency-bound tail is BinaryVecBF16 (8.3%) + GatedDeltaDecodeConvNormBF16PfGqa
(8.1%, 87 us/dispatch) + FastRmsNormBF16 (6.4%); ANV cross-WG ticket epilogue
(~150-200 us) still blocks GEMV-column fusion (receipts/2026-12-16-vibe-b60-p0-wordx-ticketfree.md).

## Gates

- `scripts/ci/fused_parity_gate.py check`: pass (51 gated kernels, 4 tolerances, 151 unverified).
- pytest (local, no Apple GPU): collection errors are environmental
  (`[omarchy] refusing ...` without the backend), identical on base — shader-only
  change cannot affect host-side collection.
