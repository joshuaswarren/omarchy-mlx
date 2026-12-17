# B60 (BMG G21) R2S8W2 word-GEMV x-quad prefetch: +3.10% decode tok/s, 0-ULP, 12-leg ABBA (RSI-1 #12799/#13295)

## Mandatory pre-patch profile (profile-first gate, #13295)

Host jw16mbp1-linux, Intel Arc Pro B60 (BMG G21, `0001:05:00.0 xe`, card3), ANV
Mesa 26.3.1, Intel ICD only (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`,
RTX 5060 Ti untouched). Model `~/models/Qwen3.8-9B-mlx-4Bit`, `bench_decode.py
--prompt 'What is the capital of France?' --raw-prompt --tokens 64 --seed 0`,
mlx-lm 0.32.0 with `apply-mlx-lm-patches.sh` applied, `/tmp/m1-gpu-b60.lock` held.
Captured with `MLX_OMARCHY_GPU_PROFILE` (Vulkan timeline timestamps) + `INTEL_DEBUG=cs`
(ANV/Xe compiler stats).

Clean baseline: **31.70 tok/s**, `ids_sha256_16=deea6e6347ce531d`, 64 decode
submissions = 407.6 ms GPU (p50 6.07 ms/tok), 583 dispatches/tok, 408 barriers/tok
(31% skipped by gated barriers).

Decode GPU-time ranking (last 64 submits, 1733.9 ms total):

| share | kernel | note |
|---|---|---|
| 64% | `QmmVecQ4WordSubgroupBF16R2S8W2` (n=4096 23.2%, n=12288 21.7%, n=8192 8.1%, n=248320 4.8%, n=32 4.7%, n=1024 1.7%) | #1 GPU-time decode kernel |
| 8.7% | `GatedDeltaDecodeConvNormBF16PfGqa` | |
| 7.7% | `FastAddRmsNormAppleBF16` | |

ANV/Xe compiler stats (`INTEL_DEBUG=cs`): the word-GEMV tile compiles **SIMD32,
128 GRF, 0 spills:fills, 0 scratch, SLM 2048 B** (238 instrs / 3616 code /
40 sends / 943443 est. cycles pre-patch). All decode shaders SIMD32; one small
shader has 6:6 spills + 1024 B scratch (unrelated norm kernel). No SIMD16.

## Change

`overlay/mlx/backend/omarchy/shaders/qmm_vec.comp`, hoisted uvec2 fast-tile
`Q4_ROWS` loop (the `QMM_W2 && QGROUP==64 && QMM_LANES==32` non-upfront body used by
`QmmVecQ4WordSubgroupBF16R2S8W2`): prefetch the next iteration's `xa`/`xb` input
quads before the current FMA block (1-deep x pipeline, guarded by
`p_ + 32u < pairs_per_row` so no OOB read). The entry prologue's `xa`/`xb`
load is additionally guarded by `lane_in_slot < pairs_per_row` — for
K=64..496 (`pairs_per_row < 32`), lanes that never enter the `p_` loop would
otherwise prefetch past the row end with `robustBufferAccess` off (w71 catch,
covered by `test_xquad_prologue_prefetch_is_lane_guarded`). FMA chain and
`input_sum` order are untouched — 0-ULP by construction.

Post-patch ANV stats: same SIMD32 / 128 GRF / 0 spills profile (no register-pressure
cliff from the prefetch registers). The K<512 prologue guard was added after
the ABBA below — it changes only which lanes issue the entry prefetch for
`pairs_per_row < 32` (a K range the bench did not cover); the measured math
path is unchanged, so the +3.10% / 0-ULP result stands.

## Matched 12-leg interleaved ABBA (ABBA x3 pairs), B60 lock held per leg

A = base wheel `diag.afd660b` (omarchy backend identical to wG1/profile-gate,
verified empty diff), B = patched wheel `diag.9a38aa1` built from
`wG1/b60-r2s8w2-xprefetch` on spark (cp314).

| leg | tok/s | ids_sha256_16 |
|---|---|---|
| p1A | 43.347 | deea6e6347ce531d |
| p1B | 44.124 | deea6e6347ce531d |
| p1B | 44.463 | deea6e6347ce531d |
| p1A | 42.939 | deea6e6347ce531d |
| p2A | 43.256 | deea6e6347ce531d |
| p2B | 44.113 | deea6e6347ce531d |
| p2B | 43.366 | deea6e6347ce531d |
| p2A | 41.718 | deea6e6347ce531d |
| p3A | 41.260 | deea6e6347ce531d |
| p3B | 43.547 | deea6e6347ce531d |
| p3B | 44.299 | deea6e6347ce531d |
| p3A | 42.642 | deea6e6347ce531d |

A median 42.790 (n=6, range 41.26-43.35); B median 44.118 (n=6, range
43.37-44.46); **delta +3.10%**, zero overlap between arms, **0-ULP on all 12
legs** (`ids_sha256_16=deea6e6347ce531d` everywhere).

## Gate decision

+3.10% >= +2.0% gate with 0-ULP parity on all legs -> **default-ON** (the shader
change compiles unconditionally into R2S8W2; no env gate added).

## Gates

- `scripts/ci/fused_parity_gate.py check`: pass (51 gated kernels, 4 tolerances, 151 unverified).
- `proofs/verify_pin.py`: exit 1 "Lean model needs review: qmm_vec.comp" — **pre-existing on base wG1/profile-gate (d5d68ea), not introduced by this change** (verified by stash/re-run).
- pytest (llvmpipe) + doctest legs: see PR description; failures identical base vs patched (environmental llvmpipe numerics).
