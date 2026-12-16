# Receipt: GFX1201 (RX 9070) QMM_W2_PIPE on the 4M multi R2S15W2 upfront-fast decode tile — 0-ULP

Date: 2026-12-16. Hardware: AMD Radeon RX 9070 (RDNA4 GFX1201, 1002:7550,
64 CUs, wave64, 0001:05:00.0 amdgpu) on the RX 9070 lab host (placeholder per
repo receipt rules), kernel 7.3.0-2-20261110.1-lab-ARCH, Mesa 26.3.1-arch1.3
RADV (Vulkan API 1.4.363), `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`,
greedy, EOS suppressed. Worked from a fresh git worktree `rx9070-p0-next2`
off origin/main (4f23a77c9) on the RX 9070 host, branch `vibe/rx9070-p0-next2`.

Model: nvythong/Qwen3.8-9B-Distill-mlx-4Bit snapshot
e827c31fbd588828f43180a87ab34415a6d8a4bf (hidden 4096, hd 256, 24 GDN +
8 full-attention layers).

Builds (diag wheels, MLX_OMARCHY_GPU_PROFILING=ON):
- before = origin/main 4f23a77c9 clean, wheel `0.32.4.dev202612161048+diag.4f23a77`
  (venv rx9070-next2-before)
- after  = 4f23a77c9 + one commit 48b86cdd1 (CMakeLists-only define), wheel
  `0.32.4.dev202612161057+diag.48b86cd` (venv rx9070-next2-after)

## Change

`overlay/mlx/backend/omarchy/CMakeLists.txt` only: the
`qmm_vec_q4_multi_subgroup_bf16_r2s15w2_up_fast_4m` shader variant
(`QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M`, 480 threads = 15 subgroups
x 32 lanes, 4-member fused decode GEMV) gains `-DQMM_W2_PIPE=1`. The PIPE macro
in `shaders/qmm_vec.comp` software-pipelines the upfront uvec2 loop: iteration
wi_+1's weight/scale/bias/x loads issue before iteration wi_'s fma block, so
two iterations of DRAM requests stay in flight. The `dot[]`/`acc[]` fma
sequence and `input_sum` order are identical to the serial upfront loop, so
the output is bit-exact by construction. No pinned file touched:
`python3 proofs/verify_pin.py` -> "11 source pins match" (exit 0),
`python3 scripts/ci/fused_parity_gate.py check` -> exit 0
(51 gated kernels, 4 tolerances, 151 unverified). The variant is
USE_SUBGROUP and is only dispatched when `subgroup_ready`
(subgroup_size == 32 or admitted 32-lane max WG), so llvmpipe and other
non-32-lane devices keep their shared-memory path untouched. No capsim
change, no new env var, no setenv anywhere.

## Why this kernel

64-token decode profile of Qwen3.8-9B on RX 9070 (MLX_OMARCHY_GPU_PROFILE +
RADV_DEBUG=shaders, wheel diag.4f23a77, `scripts/bench_decode.py --tokens 64`),
top kernels by GPU time: QmmVecQ4ResNormVec4...D4096P2 26.9% (untouchable:
#2478 in review), QmmVecQ4SwigluBF16R2S32W2FastP2 23.3% (already PIPE'd by
#2467), **QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M 12.4-12.8%** <- next
untouched, then WordSubgroupBatch6 7.6%, SdpaDecodeNativeRope 6.3-7.0%
(untouchable: #2479 in review), GatedDeltaDecodeConvNorm 5.1-5.7%.

## 0-ULP parity (RX 9070, Qwen3.8-9B-Distill-mlx-4Bit)

- `scripts/token_parity_digest.py` greedy 64 ids: ctx 512
  `96dbd4421361af4643f9de49a10dff7bcd893fc2016ca48c29af118d58ee905f` and
  ctx 2048 `4107274daa809d635b0c1d5ab5586a006937929a21736b11d82437c608c4ad55`
  — identical before/after and identical to the pinned receipt values
  (#2476).
- All 12 interleaved 256-token ABBA legs: `ids_sha256_16`
  `b09e484e74f4037d` on every leg, both arms. All six 64-token profile legs:
  `deea6e6347ce531d` on both arms.

## Numbers (RX 9070, 64-token decode profile runs, identical n=1680 4M
## dispatches per run)

QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M total GPU ticks, interleaved
legs (ms): before 165.086, 144.828, 158.879, 140.206, 158.968
(median 158.88, per-call mean median 94.6 us); after 150.946, 152.446,
151.698, 170.367 (median 152.17, per-call mean median 90.5 us) —
**-4.2% median kernel ticks (-4.3% per-call mean median)**; run-to-run
spread on the same build is +/-8%, so the median-of-legs estimator is the
honest one. Whole-run GPU busy medians: 1246.8 ms -> 1149.2 ms (-7.8%,
same noise caveat). 64-token profile-leg decode_tps: before
56.64/59.55/65.37/59.56 (median 59.55) -> after 65.19/64.13/65.25/59.79
(median 64.66), +8.5% median (noisy, small n).

Matched interleaved ABBA, 6 cycles x (before, after), 256-token legs,
Qwen3.8-9B, both venvs (release metric, EOS suppressed):

| cycle | before | after |
|-------|--------|-------|
| 1 | 72.47 | 73.02 |
| 2 | 71.05 | 65.91 |
| 3 | 74.31 | 70.52 |
| 4 | 74.24 | 72.90 |
| 5 | 67.42 | 72.86 |
| 6 | 72.74 | 69.78 |

Means 72.04 -> 70.83 tok/s, medians 72.61 -> 71.69 (-1.7%, inside leg noise:
both arms span 65.9-74.3; GPU is ~14% of wall on this bench, so a ~-0.5%
GPU-window delta lands below leg noise — same disclosure as #2474/#2467,
where the kernel-tick A/B is the strong evidence).

Gates: `python3 proofs/verify_pin.py` exit 0 (11/11 pins, no pinned file
touched); `python3 scripts/ci/fused_parity_gate.py check` exit 0; pytest
tests/ (GPU host venv, diag.48b86cd) — see PR description.
