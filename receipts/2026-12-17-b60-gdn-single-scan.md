# Arc Pro B60 (BMG G21) prefill: GDN prefill scan as one single pass instead of two chunked passes, bit-identical, +4.51% at N=512, +5.79% at N=2048, +6.13% at N=4096

Prefill of Qwen3.8-9B-4Bit on the Intel Arc Pro B60, on top of the ragged-row qmm tiles (#2552): the GDN
prefill scan (`GatedDeltaPrefillBF16`, 15 to 16% of prefill GPU time at every prompt length) now runs the whole
chunk as one pass per head (chunk = T) instead of the 64-token chunked two-pass scan. **N=512 955.04 -> 998.08
tok/s (+4.51%), N=2048 1326.89 -> 1403.73 (+5.79%), N=4096 1369.17 -> 1453.14 (+6.13%)** in a strict
interleaved ABBA (1 warmup + B A A B x3 = 13 legs per N), one release wheel built from the PR's code tree (installed
`libmlx.so` checked by hash against the wheel), `ids_sha256_16` identical on every leg of every N
(`4938cba0a457972c`, `c3f56a0529a0f6fa`, `9060bbcbe4c398fd`), device
`Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` on every leg. Arm B is the same wheel with
`MLX_OMARCHY_GDN_PREFILL_CHUNKED=1` (the 64-token chunks). Gate: default-ON at >= +3.0%.

## Why

Profile (diagnostics wheel, not valid for timing; shipped chunking): the GDN prefill scan is 15.8% of GPU time at
N=8192 and 14.8% at N=2048. It ran as pass 0 (a serial prefix scan, grid 128 x 1, snapshots of the state at every
64-token boundary, 2.50 ms at T = 1024) followed by pass 1 (grid 128 x 16, replays each chunk from its snapshot
and writes the outputs, 2.67 ms). The pass-1 shader with one chunk is the plain single-workgroup scan with
outputs; it was not chosen because, with the previous per-token form, it cost about as much as the two passes.
After the hoisted-products change (#2544) the output chain runs alongside the state chain, so the single scan
costs 3.20 ms against 5.17 ms for pass 0 plus pass 1 (T = 1024, real captured inputs), and 3.14 ms against
5.08 ms for the 1008-row chunk.

## The change

`primitives.cpp`: the chunk size passed to the scan is T by default, so `chunks == 1`: pass 0 is skipped (the
existing single-chunk path), no snapshots are written, and pass 1 restores from the initial state and writes the
outputs and the final state. The per-token arithmetic is the same code, so outputs are bit-identical (below).
`MLX_OMARCHY_GDN_PREFILL_CHUNKED=1` restores the 64-token chunks.

## Raw bench (`run_gdn_scan_bench.sh`, `gdn_prefill_bench.c`, `gdn-scan-bench.log`)

Real inputs captured from the model run (`capture_gdn_inputs.py`: first 1024-token chunk with zero initial state,
and a second-chunk layer with nonzero state, 1008 tokens), the hoisted-products shader pinned to 16-lane subgroups
as the backend does, bf16 outputs and final state compared bit for bit with the 64-token-chunk baseline, us:

| inputs | chunk | pass 0 | pass 1 | total | bits |
|---|---|---|---|---|---|
| T=1024 | 64 (previous) | 2501 | 2665 | 5166 | baseline |
| T=1024 | 1024 (new) | 0 | 3196 | 3196 | identical |
| T=1024 | 512 | 2350 | 3123 | 5473 | identical (+ snapshots) |
| T=1024 | 256 | 2411 | 3113 | 5524 | identical (+ snapshots) |
| T=1008, nonzero state | 64 (previous) | 2468 | 2616 | 5084 | baseline |
| T=1008, nonzero state | 1008 (new) | 0 | 3144 | 3144 | identical |
| T=1008, nonzero state | 512 / 256 | 2337 / 2369 | 3078 / 3050 | 5414 / 5419 | identical |

## Strict ABBA (`abba.sh`, `pf-abba.log`)

| N | B (chunks of 64, median of 6) | A (single pass, median of 6) | delta | ids |
|---|---|---|---|---|
| 512 | 955.04 | 998.08 | +4.51% | identical |
| 2048 | 1326.89 | 1403.73 | +5.79% | identical |
| 4096 | 1369.17 | 1453.14 | +6.13% | identical |

## Caveats

- Only Qwen3.8-9B-4Bit (32 value heads, Dk = Dv = 128) was measured end to end. The single pass runs one
  workgroup group per head (128 workgroups here); a model with many more heads than the machine can hold
  resident would want the chunked scan back, which the env switch provides.
- The single scan's time is linear in T (about 3.1 us per token); at T = 1024 and 1008 it is below the chunked
  pair, and the chunked pair only gains parallelism for very many heads.
