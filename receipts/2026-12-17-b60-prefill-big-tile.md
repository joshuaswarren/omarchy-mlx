# Arc Pro B60 (BMG G21) prefill: 128x128 / 256x128 Intel qmm tiles, bit-identical, +66% at N=512 and +95% at N=2048 on top of #2535

Prefill of Qwen3.8-9B-4Bit on the Intel Arc Pro B60, on top of the cap-1024 plus tail-alignment
change (#2535): **+66.33% at N=512 (477.67 -> 794.52 tok/s) and +95.40% at N=2048
(562.31 -> 1098.77 tok/s)** in a strict interleaved ABBA (1 warmup + B A A B x3 = 13 legs per N),
one release wheel built from the PR's code commit (installed `libmlx.so` checked by hash against the
wheel), `ids_sha256_16` identical on every leg, device `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`
on every leg. Gate: default-ON at >= +3.0%.

## Profile first (diagnostics wheel, not valid for timing)

After #2535 the number one prefill kernel was `QmmPrefillIntelBF16M32`: 5.56 s of 8.22 s of GPU
busy time at N=2048 (67.7%), about 10 TFLOP/s (the 512 x 12288 x 4096 gate/up projection takes 4.9 ms).
Per-dispatch ablation of a first 64x64 version (removing one piece at a time, raw Vulkan, same inputs)
located the cost: activation loads gathered row by row straight from global memory (47% of the time),
the per-element weight dequant and its 2-byte shared stores (36%), and workgroup barriers every 16 K.
A 32x32 output tile also makes the grid re-stream every weight once per 32 rows.

## The kernel (`shaders/qmm_intel_bf16_big.comp`)

Same operands, same dequant expression (`bf16(scale * q + bias)`), same ordered 8x16x16 matmad chain per
output element as `qmm_intel_bf16.comp`, so the output bits are identical; only the work split changes:

- one workgroup is 8 x 4 subgroups (256 x 128 output tile, 1024 lanes) or 4 x 4 (128 x 128, 512 lanes),
  each subgroup owning a 4 x 2 block of 8x16 accumulators;
- a 64-wide K group (one scale/bias per column) is staged at a time: weights dequantised into one shared
  tile, activations copied with wide coalesced loads into another (they were gathered from global memory per
  matmad before);
- the next group's global loads are issued before the current group's matmads, two workgroup barriers per
  64 K instead of two per 16 K;
- the accumulator drain reuses the (by then dead) activation tile, so the static shared-memory footprint is
  49,152 bytes at 256 x 128 and 32,768 at 128 x 128.

Shared memory: the B60 advertises `maxComputeSharedMemorySize` = 49,152 bytes. A first version with a
separate drain slice used 69,632 bytes and ran in the raw harness without error, which is beyond the
advertised limit; it was restructured to fit, and the fitted kernel is also faster (256 x 128: 2.15 -> 1.55 ms
on the gate projection, more workgroups per core). The host gate checks the advertised limit and the lane
count (1024 and 512) and falls back to the 128x128 and 32x32 builds.

Pick (`intel_qmm_tile`, pure, unit-tested): 192 rows and up take 256 x 128, 64 to 191 rows take 128 x 128,
below that or under 256 output columns the 32 x 32 build runs. `MLX_OMARCHY_QMM_INTEL_BIG=0` restores the
previous behaviour.

## Bit identity and per-call speed (raw Vulkan, `qmm_tile_bench`)

`run_tile_bench.sh M N K` runs the 32x32 build and both new builds on the same random Q4 group-64 weights and
bf16 activations in device-local memory, compares every output element bit for bit, and times back-to-back
dispatches (4 interleaved rounds, best kept). Every shape below was bit-identical on every element.

| M x N x K | 32x32 us | 128x128 us | 256x128 us |
|---|---|---|---|
| 1024 x 12288 x 4096 | 9748 | 3206 | 3027 |
| 512 x 12288 x 4096 | 4901 | 1666 | 1547 |
| 256 x 12288 x 4096 | 2480 | 904 | 835 |
| 192 x 12288 x 4096 | 1884 | 925 | 831 |
| 128 x 12288 x 4096 | 1290 | 539 | 840 |
| 64 x 12288 x 4096 | 718 | 553 | 857 |
| 512 x 4096 x 12288 | 5423 | 1969 | 1991 |
| 512 x 8192 x 4096 | 3250 | 1155 | 1117 |
| 512 x 4096 x 4096 | 1682 | 619 | 630 |
| 128 x 4096 x 4096 | 465 | 257 | 343 |
| 64 x 4096 x 4096 | 258 | 261 | 345 |
| 512 x 2048 x 4096 | 865 | 349 | 325 |
| 512 x 1024 x 4096 | 397 | 255 | 231 |
| 512 x 128 x 4096 | 185 | 185 | 222 |
| 512 x 32 x 4096 | 180 | 174 | 206 |

Also bit-identical: ragged row counts (240, 496, 208, 336, 176, 1008), columns that are not a multiple of
the tile or of 16 (1040, 1000, 100), a vocabulary-wide 176 x 248320 x 4096, and a grid shrunk so every
workgroup loops over several tiles (`QB_GRID_DIV=3`). The selector thresholds above are read off this table.

## Gate run: strict interleaved ABBA (`abba.sh`)

A = default (large tiles); B = `MLX_OMARCHY_QMM_INTEL_BIG=0` (the 32x32 build). Same wheel, same venv with the
full mlx-lm patch series (cap 1024, tail alignment), default chunking, one process per leg (1 in-process warm
prefill, then the measured prefill; 16 greedy tokens hashed). One warmup leg, then B A A B x3.

| N | B median tok/s | A median tok/s | delta | pair deltas | ids (all 12 legs) |
|---|---|---|---|---|---|
| 512 | 477.67 | 794.52 | **+66.33%** | +66.5 / +66.2 / +66.4% | `4938cba0a457972c`, identical |
| 2048 | 562.31 | 1098.77 | **+95.40%** | +95.2 / +95.3 / +95.4% | `c3f56a0529a0f6fa`, identical |

Spread inside an arm: B 0.4% / A 0.9% at N=512, B 0.1% / A 0.4% at N=2048. Per-leg values: `pf-abba.log`.
The ids are the same as the #2535 ABBA's and as every chunk-size rung there.

## What is the number one kernel now (diagnostics wheel, N=2048, chunk 1024, aligned)

| kernel | GPU time | share |
|---|---|---|
| `QmmPrefillIntelBF16T256` | 1,807 ms | 42.5% |
| `GatedDeltaPrefillBF16` | 896 ms | 21.1% |
| `QmmVecQ4WordSubgroupBF16R2S16` (decode steps and the 15-row tail chunk) | 347 ms | 8.2% |
| `QmmPrefillCoopmat16XeBF16` (small and ragged calls) | 193 ms | 4.5% |
| `MatmulBF16CoopmatXe16` | 191 ms | 4.5% |

GPU busy time 4.25 s against 8.22 s in the earlier chunk-512 profile. Longest single dispatch 6.0 ms (the 1024-row gate projection takes
3.03 ms), longest single submission 155 ms (the small tail chunk, 1,193 dispatches), against the 1000 ms
drm_sched timeout. Next lever: `GatedDeltaPrefillBF16` (21%), then the tile itself (33 TFLOP/s on the gate
projection).

## Caveats

- Qwen3.8-9B-4Bit only. Qwen3-8B is not on the test host and the Qwen4-35B-A3B checkpoint was not run; the
  change is in the dense Q4 group-64 bf16 prefill route, so MoE gather paths are untouched.
- The ids probe is one repeated-sentence prompt at two lengths, 16 greedy tokens; the kernel-level
  bit-identity bench is the stronger evidence (every element, many shapes).
- Decode is not touched (it does not reach this route); the decode ids are part of each leg's hash.
- Other BMG parts that take the Intel route get the same kernels if their advertised limits admit them
  (shared memory >= 32,768 for 128x128, >= 49,152 and 1024 lanes for 256x128); only the B60 was measured.

## Gates

- `qmm_tile_bench` bit-identity as above; `test_intel_qmm_tile.cpp` (selector rows, columns, device limits,
  kill switch; the selector header was also compiled and run against the real headers).
- `python3 proofs/verify_pin.py`: 13 source pins match after updating the digests of `primitives.cpp` and
  `qmm_prefill_select.h`. Reviewed against `proofs/Dispatch.lean`: its model of this route is the ordered
  matmad chain per element (no associativity), unchanged here, and the shift-M drain rule, untouched.
- `python3 scripts/ci/fused_parity_gate.py check`: exit 0.

Reproduce: build the release wheel from the code commit, apply the series to the venv's mlx-lm, then
`receipts/2026-12-17-b60-prefill-big-tile/abba.sh` (needs `VENV`, `MODEL`, `BENCH` = `prefill_bench.py`,
`GUARD_DIR` = the directory holding `defer_tokens_guard.py`) with the Intel ICD pinned by exact path
(`VK_ICD_FILENAMES` and `MLX_OMARCHY_FOREIGN_ICD` = `/usr/share/vulkan/icd.d/intel_icd.json`), the GPU lock held
per leg and the device name checked in each leg's JSON. Without the pin, mlx runs on the integrated GPU.
Install the wheel with the venv's own `python -m pip` and compare the installed `libmlx.so` hash with the wheel's.

Author-Model: anthropic/claude-sonnet-5-5
