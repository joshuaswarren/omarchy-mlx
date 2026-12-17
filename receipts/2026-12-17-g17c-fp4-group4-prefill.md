# G17C nvfp4 prefill gather: grouped W2 route at few rows per expert

Date: 2026-12-17. Machine: M5 Max (G17C B1), Honeykrisp AGX, Omarchy Linux.
Model: Inkling-2-Mini-4bit. Legs ran on the M5 Max test machine.

## Why

On main (`5994386f6b`) the sorted nvfp4 MoE gathers at 4 to 8 rows per expert
ran near 120 GB/s of weights, on every route that was tried (the M5 Max
memory-bandwidth figure used as the reference in these receipts is 573 GB/s, a
spec number that these legs did not re-measure):

- Step 64 (4 rows per expert): the per-row `GatherQmmNvfp4W2R4S8BF16` kernel
  re-reads each expert's weights once per row (36,864 workgroups per gate_up).
- Step 128 (8 rows per expert): `GatherQmmTileFpCoopmat8BF16`, about 3.1 ms per
  gate_up for 369 MB of weights (119 GB/s). The V2 tile and the non-tile route
  tie or lose there (crossover legs below).

The grouped W2 kernels (`GatherQmmExpertGroup4` + `GatherQmmNvfp4W2Group4BF16`)
read and dequantize each expert's weights once for a group of up to 4 rows, in
the same right-nested FMA order, and are 0-ULP to `GatherQmmNvfp4W2R4S8BF16`.
They were gated to 16 to 128 rows (decode and verify batches).

## Change

`fp4_g4_prefill` in `primitives.cpp`: sorted nvfp4 gathers with more than 128
rows and at most `gather_qmm_fp4_group4_prefill_max_rows_per_expert` average
rows per expert (G17C: 8, elsewhere 0) run the same two kernels in slices of 128
rows. Each slice has its own group table and a shifted index and output window.
The route is taken before the coopmat16 and coopmat8 tiles, so the gate carries
every guard of the group4 block (the `MLX_OMARCHY_GATHER_QMM_FP4_GROUP4=0` and
`FP4_LUT=0` kill switches, subgroup and shared-memory capabilities, alignment):
when the grouped route declines, the tiles still run. No shader changes.
`MLX_OMARCHY_GATHER_QMM_FP4_GROUP4_PREFILL_RPE=<n>` pins the ceiling on any
part (0 off).

## Micro, 512 sorted rows over 128 experts, K = N = 2304 (gate_up) and K = 1152 (down)

Median of 20 synchronized calls, A B B A in separate processes. Output bitwise
identical in all four legs of each projection.

| Projection | grouped | per-row (`RPE=0`) | ratio | weight GB/s (grouped / per-row) |
|---|---|---|---|---|
| gate_up | 1299.4 us | 1927.0 us | 0.674 | 294.1 / 198.3 |
| down | 911.6 us | 1282.2 us | 0.711 | 209.6 / 149.1 |

## Prefill, one wheel, 2048-token prompt, 64 generated tokens, A B B A x2

| Step | A | B | A tok/s | B tok/s | B / A | 2048-prompt ids A / B | haiku decode ids |
|---|---|---|---|---|---|---|---|
| 64 | `RPE=0` (per-row) | default | 219.98 | 272.26 | 1.2377 | `62957d6959444357` / same | `f310dfc6130b8d54` |
| 128 | default before this change (coopmat8 tile) | `RPE=8` | 318.87 | 346.91 | 1.0879 | `ec44480c149eac42` / `dad98b321b63c87a` | `f310dfc6130b8d54` |
| 256 | default | `RPE=8` | 511.04 | 514.12 | 1.0060 | `ab11aef4911c8dd2` / same | - |

- Step 64: every default leg above every `RPE=0` leg, ids unchanged (the grouped
  kernel is bit-identical to the per-row kernel it replaces).
- Step 128: the route changes from the coopmat8 tile to the W2 order, so the
  2048-prompt ids shift. `dad98b321b63c87a` is the id sequence the per-row W2
  route produced at this step in the crossover leg. Haiku decode ids are
  unchanged because decode does not take this route.
- Step 256 is a null control: `RPE=8` does not engage at 16 rows per expert, and
  the 0.6 percent difference is noise.
- Allocator peak at step 64 grew by 89 MB. The cause was not isolated (one
  group table is a few KiB after allocator rounding, so the slice tables alone
  do not obviously account for it). The first step-64 cycle overlapped a
  disk-cleanup scan; medians use the middle two legs.

## Crossover legs behind the ceiling (same wheel, A B C C B A x2)

Step 128: coopmat8 (default) 318.78 tok/s, V2 M64K64 tile (`COOPMAT16=1`)
319.41 (1.002x), non-tile per-row route (`FP_COOPMAT8=0`) 261.39 (0.820x).
Step 64: per-row W2R4S8 (default then) 223.3 to 224.7, coopmat8 forced 208.7
(0.93x), V2 tile forced 200.1 (0.89x).

## Not measured

Real routing is not uniform; the rows-per-expert average is a proxy for run
length. Ceilings between 8 and 16 rows per expert (the tile wins at 16), and
group sizes above 4.
