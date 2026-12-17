# Arc Pro B60 (BMG G21) prefill: ragged-row qmm calls (prompt tail chunk) take the Intel tile builds, bit-identical, +6.27% at N=256, +5.57% at N=512, +3.60% at N=1024, +1.52% at N=2048

Prefill of Qwen3.8-9B-4Bit on the Intel Arc Pro B60, on top of the Xe16 attention tiles (#2549): the 1..15-row
tail chunk of a prompt (a prompt of 16k tokens always ends in a 15-row chunk before the last-token step) used
to run every q4 projection on `QmmPrefillCoopmat16XeBF16`, a 16x32 tile with scalar-load staging. Those calls now
take the large-tile Intel shader family (a new 16x64 build below 64 rows, the 128x128 / 256x128 builds above).
**N=256 546.37 -> 580.62 tok/s (+6.27%), N=512 896.18 -> 946.12 (+5.57%), N=1024 1154.57 -> 1196.17 (+3.60%),
N=2048 1251.94 -> 1270.93 (+1.52%)** in a strict interleaved ABBA (1 warmup + B A A B x3 = 13 legs per N), one
release wheel built from the PR's code tree (installed `libmlx.so` checked by hash against the wheel),
`ids_sha256_16` identical on every leg of every N (`9fcb56722ac71581`, `4938cba0a457972c`, `be0581a4bd92ccbb`,
`c3f56a0529a0f6fa`), device `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)` on every leg. Arm B is the same wheel
with `MLX_OMARCHY_QMM_INTEL_RAGGED=0`. Gate: default-ON at >= +3.0% (met for N <= 1024; the tail is a fixed cost,
so the share shrinks with prompt length and N=2048 is +1.52%, no regression at any N).

## Profile first (diagnostics wheel, not valid for timing)

Fresh profile of main plus #2549 with the shipped chunking (cap 1024, 16-row tail alignment): N=2048 GPU busy
1592 ms: qmm T256 56%, GDN prefill 15%, then `QmmPrefillCoopmat16XeBF16` 98 ms (6.2%, 243 dispatches, 0.2 to
0.54 ms each); at N=512 the same 243 dispatches are 97 ms of 583 ms (16.7%). The count and the time are the same
at both lengths: one pass over every q4 weight at a row count the Intel route's m % 16 gate rejects. (The profile
inflates short dispatches about 2x against the raw bench; the ABBA is the timing claim.)

## The change

The Intel route (`QmmPrefillIntelBF16*`) was gated on `matrix_m % 16 == 0` because the 8-row direct-A loads of
the 16/32-row builds misalign on a ragged tile. The large-tile shader (`qmm_intel_bf16_big.comp`, #2542)
stages activations with 16-byte loads of clamped rows and masks the stores of rows past `matrix_m`, so it
serves any row count. `intel_qmm_ragged_tile()` (pure, unit-tested) picks 256x128 from 192 rows and 128x128 from
64 rows (both for N >= 256, the `intel_qmm_tile` rule), and a new S16 build of the same shader (`-DSG_M=1
-DSG_N=4 -DBPS=2 -DNB=1`: a 16x64 tile, 128 lanes, 10240 bytes of shared memory) below that and for narrow N.
The aligned-row paths are unchanged. Device limits gate each build; if S16 cannot run, the previous route stays.

## Raw bench (`run_ragged_bench.sh`, `qmm_tile_bench.c`, `ragged-bench.log`)

Same random Q4 operands, every output bit compared with `QmmPrefillCoopmat16XeBF16`, us per dispatch
(Xe / S16 / 128x128 / 256x128):

| M x N x K | Xe | S16 | 128x128 | 256x128 | bits |
|---|---|---|---|---|---|
| 15 x 4096 x 4096 | 259 | 119 | 268 | 345 | identical |
| 15 x 8192 x 4096 | 340 | 177 | 386 | 665 | identical |
| 15 x 12288 x 4096 | 412 | 290 | 557 | 869 | identical |
| 15 x 4096 x 12288 | 844 | 362 | 775 | 1057 | identical |
| 15 x 32 x 4096 | 241 | 101 | 179 | 217 | identical |
| 7 x 4096 x 4096 | 219 | 118 | 275 | 350 | identical |
| 31 x 12288 x 4096 | 822 | 528 | 561 | 871 | identical |
| 47 x 4096 x 4096 | 388 | 281 | 264 | 345 | identical |
| 100 x 4096 x 4096 | 965 | 531 | 262 | 336 | identical |
| 1023 x 4096 x 4096 | 6761 | 4258 | 1143 | 1097 | identical |

## Strict ABBA (`abba.sh`, `pf-abba.log`)

| N | B (previous route, median of 6) | A (new, median of 6) | delta | ids |
|---|---|---|---|---|
| 256 | 546.37 | 580.62 | +6.27% | identical |
| 512 | 896.18 | 946.12 | +5.57% | identical |
| 1024 | 1154.57 | 1196.17 | +3.60% | identical |
| 2048 | 1251.94 | 1270.93 | +1.52% | identical |

## Caveats and dropped experiments

- The ABBA wheel was built before the rebase onto #2549; the rebase only merged adjacent additions (enum, shader
  list, selector header) and refreshed pins.
- The gain is the tail pass only: about 50 ms of fixed cost per prompt, so it scales with 1/N. Only
  Qwen3.8-9B-4Bit was measured end to end.
- The small-row kernels are still latency-bound (about 1.5 us per 64-wide K group per workgroup). Removing one
  piece at a time in the S16 build (15 x 4096 x 4096: 119 us): no matmads 92 us, no dequant stores 78 us, no
  global loads 98 us, no activation stores 111 us, none of the four 42 us.
- Dropped: prefetching two or four K groups ahead (same or slower: 130 to 220 us), and a column-major packed
  weight tile with 16-byte shared stores (S16 114 us, 4% faster; the 128x128 and 256x128 builds 20% to 56%
  slower, from bank conflicts and column-major loads).
- `MLX_OMARCHY_QMM_INTEL_RAGGED=0` restores the previous route.
