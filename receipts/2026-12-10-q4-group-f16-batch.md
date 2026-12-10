# Hardware Receipt: Affine Q4 group-32 (`2 <= M <= 8`) and group-128 (`1 <= M <= 8`) FP16 Small-Batch GEMV + Strided-x Bypass (PR #2054)

Date: 2026-12-10
Hardware: 16-inch MacBook Pro (Apple M1 Max G13C C0) + Thunderbolt Intel Arc Pro B60 (BMG G21), Linux aarch64
Drivers:
- Apple M1 Max (G13C C0): `Mesa 26.3.0-devel, Borealis, derived from Honeykrisp`
- Intel(R) Arc(tm) Pro B60 Graphics (BMG G21): `Mesa 26.3.1-arch1.3`

## Wheel Identities

- **Baseline (`origin/main` post-#2044 `6eac3ef6ebe`)**:
  `mlx_omarchy-0.32.4.dev202612100324+6eac3ef6e-cp314-cp314-linux_aarch64.whl`
  (sha256: `8f383705e830d26471285e57187cbdcab39f17e6046f6334ec82b42b63700b7f`, installed in `/var/tmp/wFW-q8batch/venv-base`)
- **ABBA Candidate (`7a5eac008`, pre-B60-cap full 144-case sweep)**:
  `mlx-omarchy 0.32.4.dev202612100322+7a5eac008` (installed in `/var/tmp/wFW-q8batch/venv-new`)
- **Recorded Runtime Parity Build (`1e2416afa`, with non-Apple `M <= 5` cap)**:
  `mlx_omarchy-0.32.4.dev202612100329+1e2416afa-cp314-cp314-linux_aarch64.whl`
  (sha256: `08d5165c9f2179ca157953ab25081256879988de701c3974ba8e973be5b9e10c`, installed in `/var/tmp/wFW-q8batch/venv-new`)
  Note: the live runtime trace below was recorded at `1e2416afa` (covering `r=2..8`/`1..8` on M1 Max, `r=2..5`/`1..5` on B60, `strided_m4`, `b=2..8`, `off`, and `sg64`). Subsequent commits on this PR added only the `strided_m5`/`strided_m6` boundary test harness expansion, hardware-identity `is_apple` check, subprocess timeout, and additive post-`#2067` enum/registration rebase; the Q4 g32/g128 FP16 shader (`qmm_vec_q4_group_batch.comp`) and dispatch logic in `primitives.cpp` are unchanged from `1e2416afa`.

## Recorded Runtime Parity & Dispatch Trace (`1e2416afa`, `verified=match`)
### Apple M1 Max (G13C C0)
Command:
```bash
/var/tmp/wFW-q8batch/venv-new/bin/python3 tests/test_qmm_vec_q4_group_f16_batch.py --require-runtime
```
Output:
```text
Ran 5 tests in 2.681s -> OK
provenance: mlx-omarchy 0.32.4.dev202612100329+1e2416afa mx=0.32.4.dev202612100329+1e2416afa verified=match
PASS QmmVecQ4G{32,128}Batch*F16 runtime parity (G32=1352..1358(r=2..8,strided_m4=1354,off=589,sg64=323), G128=1359..1366(r=1..8,strided_m4=1362,b=2..8,off=1029,sg64=323))
```

### Intel Arc Pro B60 (BMG G21)
Command:
```bash
MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json \
/var/tmp/wFW-q8batch/venv-new/bin/python3 tests/test_qmm_vec_q4_group_f16_batch.py --require-runtime
```
Output:
```text
Ran 5 tests in 3.276s -> OK
provenance: mlx-omarchy 0.32.4.dev202612100329+1e2416afa mx=0.32.4.dev202612100329+1e2416afa verified=match
PASS QmmVecQ4G{32,128}Batch*F16 runtime parity (G32=1352..1358(r=2..5,strided_m4=1354,off=323,sg64=323), G128=1359..1366(r=1..5,strided_m4=1362,b=2..8,off=323,sg64=323))
```

## Matched 2-Build DVFS ABBA (`6eac3ef6e` vs `7a5eac008`, 6 alternating legs `B,N,N,B,B,N` = 3 pairs)

Methodology: 6 alternating subprocess legs (`base, new, new, base, base, new`) comparing `/var/tmp/wFW-q8batch/venv-base/bin/python3` (`0.32.4.dev202612100324+6eac3ef6e`) against `/var/tmp/wFW-q8batch/venv-new/bin/python3` (`0.32.4.dev202612100322+7a5eac008`), 3 warmups + 5 × 10-iteration medians per shape across `(2304, 3072)` and `(4096, 4096)`.

### Apple M1 Max (G13C C0) — 72/72 median wins, 72/72 3/3 wins
```text
Device: Apple M1 Max (G13C C0) | base=0.32.4.dev202612100324+6eac3ef6e vs new=0.32.4.dev202612100322+7a5eac008
  G32_rows      : 14/14 wins (14/14 3/3) | min=1.97x med=2.72x max=3.81x
      G32_rows_2304x3072_M2           : base=  743.2us new=  254.5us -> 2.92x (3/3)
      G32_rows_2304x3072_M4           : base=  685.7us new=  278.5us -> 2.46x (3/3)
      G32_rows_2304x3072_M8           : base=  689.5us new=  349.3us -> 1.97x (3/3)
      G32_rows_4096x4096_M2           : base=  838.8us new=  220.2us -> 3.81x (3/3)
      G32_rows_4096x4096_M4           : base=  836.0us new=  245.0us -> 3.41x (3/3)
      G32_rows_4096x4096_M8           : base=  862.9us new=  331.3us -> 2.61x (3/3)
  G32_strided   : 14/14 wins (14/14 3/3) | min=1.93x med=2.66x max=3.52x
      G32_strided_2304x3072_M2        : base=  698.3us new=  245.2us -> 2.85x (3/3)
      G32_strided_2304x3072_M4        : base=  682.0us new=  283.2us -> 2.41x (3/3)
      G32_strided_2304x3072_M8        : base=  681.7us new=  353.3us -> 1.93x (3/3)
      G32_strided_4096x4096_M2        : base=  841.5us new=  239.3us -> 3.52x (3/3)
      G32_strided_4096x4096_M4        : base=  844.1us new=  261.8us -> 3.22x (3/3)
      G32_strided_4096x4096_M8        : base=  882.2us new=  350.5us -> 2.52x (3/3)
  G128_m1       :  2/ 2 wins ( 2/ 2 3/3) | min=1.32x med=1.65x max=1.99x
      G128_m1_2304x3072_M1            : base=  298.8us new=  227.2us -> 1.32x (3/3)
      G128_m1_4096x4096_M1            : base=  433.9us new=  218.2us -> 1.99x (3/3)
  G128_rows     : 14/14 wins (14/14 3/3) | min=1.78x med=2.38x max=3.41x
      G128_rows_2304x3072_M2          : base=  627.7us new=  246.7us -> 2.54x (3/3)
      G128_rows_2304x3072_M4          : base=  630.3us new=  281.6us -> 2.24x (3/3)
      G128_rows_2304x3072_M8          : base=  637.6us new=  357.4us -> 1.78x (3/3)
      G128_rows_4096x4096_M2          : base=  790.6us new=  232.1us -> 3.41x (3/3)
      G128_rows_4096x4096_M4          : base=  791.4us new=  262.2us -> 3.02x (3/3)
      G128_rows_4096x4096_M8          : base=  809.9us new=  377.9us -> 2.14x (3/3)
  G128_strided  : 14/14 wins (14/14 3/3) | min=1.74x med=2.18x max=3.21x
      G128_strided_2304x3072_M2       : base=  634.5us new=  256.1us -> 2.48x (3/3)
      G128_strided_2304x3072_M4       : base=  636.3us new=  290.4us -> 2.19x (3/3)
      G128_strided_2304x3072_M8       : base=  677.3us new=  359.4us -> 1.88x (3/3)
      G128_strided_4096x4096_M2       : base=  800.4us new=  249.1us -> 3.21x (3/3)
      G128_strided_4096x4096_M4       : base=  798.8us new=  300.1us -> 2.66x (3/3)
      G128_strided_4096x4096_M8       : base=  799.8us new=  459.6us -> 1.74x (3/3)
  G128_batch    : 14/14 wins (14/14 3/3) | min=1.73x med=2.97x max=3.92x
      G128_batch_2304x3072_M2         : base=  432.8us new=  250.3us -> 1.73x (3/3)
      G128_batch_2304x3072_M4         : base=  736.4us new=  283.2us -> 2.60x (3/3)
      G128_batch_2304x3072_M8         : base= 1136.6us new=  354.9us -> 3.20x (3/3)
      G128_batch_4096x4096_M2         : base=  684.9us new=  290.8us -> 2.35x (3/3)
      G128_batch_4096x4096_M4         : base= 1199.4us new=  382.4us -> 3.14x (3/3)
      G128_batch_4096x4096_M8         : base= 2215.4us new=  564.7us -> 3.92x (3/3)
```

### Intel Arc Pro B60 (BMG G21) — 48/48 admitted median & 3/3 wins (`M >= 6` rows/strided excluded via `!is_apple_driver_id` cap)
```text
Device: Intel(R) Arc(tm) Pro B60 Graphics (BMG G21) | base=0.32.4.dev202612100324+6eac3ef6e vs new=0.32.4.dev202612100322+7a5eac008
  G32_rows      : M=2..5 -> 8/8 3/3 wins (M=6..8 excluded: 0.70x-0.92x on 2304x3072)
      G32_rows_2304x3072_M2           : base=  719.9us new=  405.2us -> 1.78x (3/3)
      G32_rows_2304x3072_M4           : base=  735.8us new=  570.7us -> 1.29x (3/3)
      G32_rows_4096x4096_M2           : base= 1077.4us new=  453.5us -> 2.38x (3/3)
      G32_rows_4096x4096_M4           : base= 1072.7us new=  631.8us -> 1.70x (3/3)
  G32_strided   : M=2..5 -> 8/8 3/3 wins (M=6..8 excluded: 0.71x-0.99x on 2304x3072)
      G32_strided_2304x3072_M2        : base=  816.9us new=  436.0us -> 1.87x (3/3)
      G32_strided_2304x3072_M4        : base=  811.5us new=  581.6us -> 1.40x (3/3)
      G32_strided_4096x4096_M2        : base= 1166.1us new=  449.0us -> 2.60x (3/3)
      G32_strided_4096x4096_M4        : base= 1112.2us new=  587.2us -> 1.89x (3/3)
  G128_m1       : 2/2 3/3 wins | min=1.34x med=1.47x max=1.60x
      G128_m1_2304x3072_M1            : base=  494.8us new=  369.6us -> 1.34x (3/3)
      G128_m1_4096x4096_M1            : base=  613.0us new=  383.5us -> 1.60x (3/3)
  G128_rows     : M=2..5 -> 8/8 3/3 wins (M=6..8 excluded: 0.71x-0.88x on 2304x3072)
      G128_rows_2304x3072_M2          : base=  734.9us new=  400.8us -> 1.83x (3/3)
      G128_rows_2304x3072_M4          : base=  729.7us new=  609.3us -> 1.20x (3/3)
      G128_rows_4096x4096_M2          : base= 1092.6us new=  433.5us -> 2.52x (3/3)
      G128_rows_4096x4096_M4          : base= 1051.1us new=  612.8us -> 1.72x (3/3)
  G128_strided  : M=2..5 -> 8/8 3/3 wins (M=6..8 excluded: 0.74x-0.89x on 2304x3072)
      G128_strided_2304x3072_M2       : base=  791.3us new=  440.0us -> 1.80x (3/3)
      G128_strided_2304x3072_M4       : base=  805.3us new=  582.4us -> 1.38x (3/3)
      G128_strided_4096x4096_M2       : base= 1167.8us new=  431.1us -> 2.71x (3/3)
      G128_strided_4096x4096_M4       : base= 1140.7us new=  589.0us -> 1.94x (3/3)
  G128_batch    : 14/14 3/3 wins | min=1.05x med=1.54x max=1.94x
      G128_batch_2304x3072_M2         : base=  586.2us new=  429.6us -> 1.36x (3/3)
      G128_batch_2304x3072_M4         : base=  757.8us new=  569.3us -> 1.33x (3/3)
      G128_batch_2304x3072_M8         : base= 1093.5us new= 1044.5us -> 1.05x (3/3)
      G128_batch_4096x4096_M2         : base=  823.4us new=  430.5us -> 1.91x (3/3)
      G128_batch_4096x4096_M4         : base= 1152.6us new=  593.2us -> 1.94x (3/3)
      G128_batch_4096x4096_M8         : base= 1903.9us new= 1115.2us -> 1.71x (3/3)
```

Combined admitted dual-GPU total: **120/120 (100%) median and 3/3 pair wins**, zero regressions.
