# G17C nvfp4 V2 gather tile: 64-row build

Date: 2026-12-17. Machine: M5 Max (G17C B1), Honeykrisp AGX, Omarchy Linux.
Model: Inkling-2-Mini-4bit. Legs ran on the M5 Max test machine; Coreglass doctor
reported Honeykrisp AGX live, capture `AGX_MESA_DEBUG=shaderdb`.

## Shader stats (AGX shaderdb, one micro per kernel, Mesa shader cache off)

| Build | instrs | ALU | GPRs | uniforms | spills | threads per core | workgroups per core |
|---|---|---|---|---|---|---|---|
| `GatherQmmTileNvfp4Coopmat16V2M128K32BF16` | 2533 | 1998 (78.7%) | 239 | 210 | 0 | 384 | 1 |
| `GatherQmmTileNvfp4Coopmat16V2M64K32BF16` | 1543 | 1224 | 175 | 194 | 0 | 576 | 2 |

The workgroup is 256 lanes in both; the 64-row build has 2 x 2 accumulator blocks
per subgroup instead of 2 x 4. Same K accumulation order per output cell.

## gate_up micro, 2048 sorted rows, 128 experts, K = N = 2304

Median host time of 20 synchronized calls, separate processes:

- M128: 5172 us (min 5056). Production gate_up at step 256 is 5354 us.
- M64: 4213 us (min 4072), 0.815x.
- Bitwise compare of the two outputs: identical, 0 of 4,718,592 elements differ.

## Prefill, one wheel (`9eeb351d5e1e4702`), A no pin vs B `MLX_OMARCHY_GATHER_QMM_FP_TILE_M=64`

A B B A twice per step, all legs clean:

| Step | A tok/s | B tok/s | B / A | 2048-prompt ids | alloc |
|---|---|---|---|---|---|
| 256 | 370.48 | 418.75 | 1.130 | equal (`ab11aef4911c8dd2`) | +0.06 GB |
| 512 | 557.03 | 597.39 | 1.072 | equal | +0.02 GB |

Haiku decode ids `f310dfc6130b8d54` under the pin.

Legs: per-run directories `arms-s256-20261217-023013`, `arms-s512-20261217-023320` and
`m64-20261217-023011` under `<scratch>` on the M5 test machine (not in this repo).
