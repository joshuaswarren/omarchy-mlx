# G17C nvfp4 V2 gather tile: 64-row build with K = 64

Date: 2026-12-17. Machine: M5 Max (G17C B1), Honeykrisp AGX, Omarchy Linux.
Model: Inkling-2-Mini-4bit. Legs ran on the M5 Max test machine.

## Shader stats (AGX shaderdb)

| Build | instrs | ALU | GPRs | uniforms | spills | threads per core | workgroups per core | shared |
|---|---|---|---|---|---|---|---|---|
| `...V2M64K32BF16` | 1543 | 1224 | 175 | 194 | 0 | 576 | 2 | 25 KB class |
| `...V2M64K64BF16` | 1988 | 1575 | 175 | 218 | 0 | 576 | 2 | 32000 B |

Same registers and occupancy, so the larger shared allocation costs nothing.
Half the barriers per K tile, uvec4 weight loads, same K accumulation order per cell.

## gate_up micro, 2048 sorted rows, 128 experts, K = N = 2304

Median host time of 20 synchronized calls, separate processes:

- M64K32 (default before this change): 4130.6 us (min 4051).
- M64K64 (`MLX_OMARCHY_GATHER_QMM_FP_TILE_K=64`): 3490.5 us (min 3374.5), 0.845x.
- Bitwise compare: identical, 0 of 4,718,592 elements differ.

Chain from the original 128-row tile: 5172, 4213, 3491 us.

## Prefill, one wheel (`a48dda43e9d7300c`), A default (K32) vs B `FP_TILE_K=64`

A B B A twice per step. Haiku decode ids `f310dfc6130b8d54`, 2048-prompt ids
unchanged (`ab11aef4911c8dd2`), allocator peak within 0.07 GB.

| Step | A tok/s | B tok/s | B / A |
|---|---|---|---|
| 256 | 455.77 | 504.90 | 1.108 |
| 512 | 647.25 | 704.38 | 1.088 |

Step 512 legs were clean (sd 6.4 and 4.9). Step 256 was noisy: both arms dipped
in their middle legs (A 465.4 / 442.3 / 446.2 / 465.4, B 503.1 / 483.7 / 506.7 /
512.3) while something external loaded the box for about a minute (bench decode
read 68 to 71 instead of 74). B beats A in every paired leg by 8 to 10 percent,
so the direction holds; read the size at 256 as about 1.10.

Against main wheel `2bdb0706` the whole stack (#2534, #2536, #2538, this change)
is about 505 vs 364.62 tok/s at step 256 (1.38x) and 704.38 vs 556.66 at step
512 (1.265x).

Legs: per-run directories `arms-s256-20261217-030019`, `arms-s512-20261217-030304` and
`k64-2026*` under `<scratch>` on the M5 test machine (not in this repo).
