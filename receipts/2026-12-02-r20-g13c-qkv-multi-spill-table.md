# R20: G13C QKV MULTI spill table (AGX compiler statistics, plain vs 3M upfront)

Row DEC-05 leg / CARD-QUEUE R20. Question: does `QmmVecQ4MultiSubgroupBF16R2S8W2`
(DEC-05's 98 GB/s QKV kernel, gx=384 plain vs the current G13C default
`R2S16W2UpfrontFast3M`, gx=192) over-spill on AGX, and which kernel carries the
worst register pressure? Method captures the AGX compiler's own statistics for
every compute pipeline a Qwen3-4B greedy decode compiles, on both arms.

## Method

- Host: jw16 (16-inch Apple M1 Max, G13C), Omarchy Linux, kernel
  `7.1.12-2-20261103.2-lab-ARCH`, Vulkan ICD `/usr/lib/libvulkan_asahi.so`
  (Aurora/Honeykrisp Mesa driver). Wheel
  `mlx_omarchy-0.32.4.dev202612021133+diag.9a521a9` (scripts/build-wheel.sh
  --diagnostics at origin/main `9a521a9`), model
  `mlx-community/Qwen3-4B-4bit`, prompt 15 tokens, 4 generated.
- The debug environment is **`AGX_MESA_DEBUG`** on this driver. `AGX_DEBUG`
  (the name DEC-06's receipt tried) does not exist in the library; the
  option list comes from `AGX_MESA_DEBUG=help`: `shaders` (NIR+AIR dump),
  `shaderdb` (statistics), `spill` (force spilling), among others.
- **`MESA_SHADER_CACHE_DISABLE=true` is mandatory.** With the disk shader
  cache warm the driver skips recompilation and the statistics never print;
  every earlier no-dump observation (DEC-06's `AGX_DEBUG=shaderdb` note and
  this session's first attempts) was the cache, not a missing feature.
- Arm A (G13C default, `R2S16W2UpfrontFast3M`): no extra env.
- Arm B (plain Fast3w): `MLX_OMARCHY_MULTI_R2S16=0`.
- Statistics lines: `grep "CS shader"` on stderr. 21 pipelines compile per
  decode; the tables below are the deduplicated sets (20 unique each).

## Result: no over-spill anywhere

**Spills and scratch are 0:0 for every pipeline in both arms.** The
over-spill hypothesis for the gx=384 QKV kernel is refuted at the compiler
level: `R2S8W2Fast3w` and `R2S16W2UpfrontFast3M` both sit at 63 gprs with
zero spills and zero scratch. The named over-spill kernel does not exist in
the decode set; the highest register pressure anywhere is 95 gprs (a
single-weight 5-loop kernel), still 0 spills.

## Spill table — Arm A (default `R2S16W2UpfrontFast3M`, gx=192)

Deduplicated statistics, sorted by instruction count (21 compiles, 20
unique; the QKV multi pipeline compiles twice — two pipeline objects, one
stats line each, identical):

| instrs | alu | ic | code | gprs | uniforms | loops | spills | scratch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2823 | 2610 | 1308 | 21050 | 67 | 432 | 3 | 0 | 0 |
| 2201 | 1727 | 456 | 16736 | 77 | 488 | 9 | 0 | 0 |
| 1976 | 2082 | 934 | 14120 | 53 | 282 | 1 | 0 | 0 |
| 945 | 702 | 340 | 6356 | 61 | 266 | 3 | 0 | 0 |
| 870 | 799 | 300 | 6162 | 63 | 246 | 3 | 0 | 0 |
| 724 | 462 | 462 | 5232 | 45 | 264 | 6 | 0 | 0 |
| 598 | 388 | 320 | 4274 | 95 | 152 | 5 | 0 | 0 |
| 519 | 333 | 84 | 3894 | 71 | 132 | 0 | 0 | 0 |
| 483 | 492 | 148 | 3278 | 67 | 120 | 1 | 0 | 0 |
| 250 | 232 | 120 | 1836 | 41 | 48 | 1 | 0 | 0 |
| 212 | 102 | 4 | 1656 | 15 | 35 | 0 | 0 | 0 |
| 286 | 300 | 100 | 2088 | 63 | 98 | 2 | 0 | 0 |
| 263 | 147 | 18 | 1876 | 25 | 72 | 0 | 0 | 0 |
| 103 | 59 | 52 | 818 | 23 | 54 | 2 | 0 | 0 |
| 70 | 46 | 34 | 608 | 23 | 50 | 2 | 0 | 0 |
| 69 | 52 | 44 | 628 | 21 | 74 | 2 | 0 | 0 |
| 54 | 38 | 14 | 496 | 17 | 54 | 1 | 0 | 0 |
| 17 | 9 | 4 | 118 | 7 | 28 | 1 | 0 | 0 |

The two 870-instr/63-gprs compiles are the QKV multi pipelines on this arm
(they disappear when the plain arm is forced, replaced by the 990-instr
line below). The 95-gprs line is the highest-pressure kernel in the decode.

## Spill table — Arm B (plain `R2S8W2Fast3w`, gx=384, `MLX_OMARCHY_MULTI_R2S16=0`)

Identical to Arm A except the QKV line(s):

| instrs | alu | ic | code | gprs | uniforms | loops | spills | scratch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 990 | 883 | 320 | 6970 | 63 | 322 | 3 | 0 | 0 |

Plain Fast3w compiles once (20 unique lines): +120 instrs, +84 alu, +76
uniforms over the R2S16 line, same 63 gprs, same 0 spills. The extra
uniforms are the plain arm's per-member addressing surface; register
pressure is identical.

## Reading

- The 98 GB/s QKV deficit is not a spilling problem: neither the shipped
  G13C arm nor the plain arm allocates scratch, and the AGX register
  allocator holds both at 63 gprs. DEC-44's finding stands — the residual
  gap is work distribution (WG count, member scheduling), not register
  pressure, and not descriptor-induced spills.
- 63 gprs at SLOTS_PER_GROUP=8/16 x 32 threads keeps occupancy at the
  device's thread ceiling (1024 threads/WG reported); a 200+ GB/s lift has
  to come from the memory schedule (the R2S16 direction) or from removing
  the member-selection branches in the k-walk, not from fixing spills.
- The 95-gprs 598-instr kernel (5 loops) is the highest-pressure decode
  kernel and also does not spill; it is not part of the QKV multi family.

## Not checked

- The per-instruction AGX disassembly: Mesa's `shaders` flag dumps NIR and
  AIR (the pre-encoding IRs), not encoded AGX; no encoded-ISA counter is
  reachable from this driver build (DEC-06 reached the same wall with
  `AGX_DEBUG=shaderdb` — the env name was wrong there, but the dump is
  NIR/AIR even when it fires).
- G14C (M2 Max) equivalents: this table is G13C only.
