# Arc Pro B60 prefill: Coreglass xray + Intel CS shader stats (2026-12-17)

Profile-only receipt (CONTRIBUTOR-GUIDE: xray before the patch). No code change, no speed claim. Purpose: rank what is left in
a B60 prefill after #2542 / #2549 / #2552 / #2564 and say which levers are closed or open.

## Setup
- Device: Intel Arc Pro B60 (BMG G21), Mesa 26.3.1 `vulkan-intel` (new "Jay" compiler backend).
- Model: Qwen3-4B-4bit, `prefill_bench.py --step 0` at N=512 and N=2048, mlx-lm with the cap-1024 chunking and 16-row tail
  alignment patch. Wheel: diagnostics build of `origin/main` `8c5fbad1fe` (before #2576's softmax gate widening).
- Dispatch profile: `MLX_OMARCHY_GPU_PROFILE=<file>` ndjson, summarised with `coreglass xray --summary`
  (`xray-prefill-n2048.json`, `xray-prefill-n512.json`). The profiled run has per-dispatch overhead; shares are the claim,
  absolute milliseconds are not timings.
- Shader stats: same model at N=2048 with the release wheel, `INTEL_DEBUG=cs MESA_SHADER_CACHE_DISABLE=true`. Mesa 26.3
  writes the dump (about 5 MB) to stdout; the 23 `CS SIMD32 shader:` lines are in `cs_shader_stats.txt`, summarised in
  `xray-shader-stats.json` and tabulated with `shader_table.py` (`shader_table.txt`, in compile order, with workgroup size,
  SSBO count, shared memory). Coreglass from `origin/main` parses this format; an older checkout does not.

## Where prefill time goes (N=2048, share of profiled GPU busy time, busy 925 ms)

| Kernel | Share | Spans x avg |
|---|---|---|
| QmmPrefillIntelBF16T256 (q4 projections) | 53.5% | 494 x 1.00 ms |
| MatmulBF16CoopmatXe16T256 (QK^T and PV) | 15.2% | 140 x 1.00 ms |
| SoftmaxBF16 (attention, 513+ element rows) | 7.8% | 70 x 1.03 ms |
| FastRopeNormBF16W128 | 4.9% | 213 x 0.21 ms |
| QmmPrefillIntelBF16S16 (ragged tail) | 3.3% | 247 x 0.12 ms |
| SwigluBF16 | 2.7% | 177 x 0.14 ms |
| everything else (14 kernels) | each <= 2.4% | |

At N=512 the order is the same with softmax already on the Sg kernel (2.9%).

## Shader stats (Mesa Jay, 23 compute shaders)
- Every compute shader compiles SIMD32. The two heavy ones are workgroup 1024, 48 KiB shared memory, ~1700-1800 instructions:
  shader 8 (6 SSBOs, 160 `dpas`; QmmPrefillIntelBF16T256 by position, workgroup size and shared size) and shader 12 (4 SSBOs,
  40 `dpas`; most likely MatmulBF16CoopmatXe16T256, whose workgroup is 8x4x32 = 1024 in source). The mapping is inferred, not
  named by the driver: the dump has no kernel names, and first-use order from the dispatch profile gives 22 kernels against
  23 compiled shaders. The spill and register statements below hold for both shaders regardless of which kernel each is.
- Both report `9:9 spills:fills`, 2048 B scratch. The allocator table shows these are uniform-register spills into GRF 126-127;
  every reference to r126/r127 in the final assembly sits in the prologue, before the first hot loop (instruction 685 of 1865
  in shader 8, 745 of 1980 in shader 12). The K loops carry no spill code. Spills are therefore not a lever here.
- Both use GRF 6..125 (32-bit GPR 0..55 and a 16-bit range), i.e. the full 128-GRF file at SIMD32. There is no register head-
  room for more accumulators or deeper buffering without losing occupancy, which consistent with earlier
  experiments on these kernels (double buffering, wide accumulators and direct-A loads were slower or spilled); those runs
  are not part of this receipt.
- `grf registers` in the stat line is the allocated file size (128 for all 23), not usage; use the allocator table.

## What this closes and leaves open (for a default-ON 0-ULP prefill lever, gate >= +3% per N)
- Closed: spill removal in the two T256 kernels (none in the loops). RoPE+norm: 4.9% of the run, so even halving it is under 3%.
- Open, size is an upper bound, not a measurement: a single-read softmax. The wide Sg kernel (#2576) reads each row three times
  and writes once; softmax is about 6.6% of N=2048 after that PR (7.8% x 1.49/1.76 from the kernel micro, assumption), so a
  1-read-1-write kernel could save at most about half of it (~3%) at N=2048 and more at longer N. The two on-chip caching variants
  tried for #2576 (register cache 180 ms, shared-memory cache 4.75 ms vs 1.76 ms scalar per 32768x2032 call) were much slower
  and are not a basis for expecting it to work.
- Open, large, not 0-ULP-trivial: a native fused SDPA prefill primitive. Attention is composed today as Matmul -> Softmax ->
  Matmul with a materialised score matrix, so the Matmul and Softmax rows (~23% together) move and re-read that matrix. Any fusion changes accumulation order unless it reproduces the current tree exactly.
- Not addressed: the q4 projections themselves (53.5%): ~30 TFLOPS effective by a rough count (model weights x 2 x tokens over
  profiled qmm time), no measurement of the XMX peak on this card was made here.

Reproduce: `first_use_order.py <profile.jsonl>` prints compile order from a dispatch profile; `shader_table.py <dump>` pairs each
`NIR right before from_nir` block with its stat line.
