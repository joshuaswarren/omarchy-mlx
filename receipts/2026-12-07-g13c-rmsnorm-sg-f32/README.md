# FastRmsNormF32Sg — zero-barrier subgroup-32 float32 RMSNorm

Date: 2026-12-07 (UTC). Lane w94. Branch `w94/rmsnorm-f32-sg`.

Adds `fast_rms_norm_f32_sg.comp`: 4x subgroup-32 per 128-thread
workgroup, 4 rows/WG, no shared memory, no `barrier()`. The scalar
`fast_norm.comp` RMS path pays ~10 barriers/row and re-reads the input
for the apply pass; this kernel mirrors its 256-lane sum-of-squares
tree in registers (8 virtual lanes/physical lane, vt = lane + 32k) and
register-caches rows up to 512 wide so one load feeds stats and apply.

## Environment

- source: `w94/rmsnorm-f32-sg` head; measured build stamped
  `0.32.4.dev202612060628+d5fd1f6f3`
- loaded `libmlx.so` sha256 `9a7e910806afb5ca2e6520271001c80e8f84395509257154c3f022719608d075`,
  `mlx.core` ext sha256 `20314432a2768d737a87538e43224c2faa22d1a07558eeec4b864236a7af2250`
- `mx.__version__` `0.32.4.dev202612060628+d5fd1f6f3` (built from the
  worktree, version stamp matches source commit)
- kernel `7.3.0-2-20261110.1-lab-ARCH`
- device: Apple M1 Max (G13C C0), Borealis, Mesa 26.3.0-devel
  (git-a47a8a6766), api 1.4.363, ICD
  `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`

## Admission gate

`MLX_OMARCHY_NORM_F32_SG`: unset or non-`0` uses the measured gate;
`=0` restores scalar `FastRmsNormF32`; exact `=2` force-admits every
shape (measurement escape hatch). Measured gate:

- `row_length <= 500` (register cache = 14-16 floats/lane; width 512
  fills all 16 and breaks even at best)
- `output_size >= 1024` (512-row grids lose at narrow widths)
- no row ceiling: the forced arm wins through 131072 rows
- subgroup_size == 32 or admitted-32 max-wg >= 128, ops BASIC|SHUFFLE
- only when the kernel is still scalar `FastRmsNormF32` (Sg128 at
  width 128 and Vec4 at mult-16 widths >= 256 win first)

## Bit-identity

Cross-process npz dump compare (`~/rms32_dump.py`, `~/rms32_cmp.py`),
scalar arm `VEC4=0 SG=0` vs gate arm `SG=1` and forced arm `SG=2`,
12 shapes rows{131..32768} x widths{64..1024}, vector + weightless:

- gate vs scalar: **0 / 18,874,940 differing elements**
- forced vs scalar: **0 / 18,874,940 differing elements**

Norm-path probes during bring-up: `x=ones,w=ones` and one-hot `x` were
bit-identical; `sq` (broadcast sum-of-squares) is bit-identical on
every row of every shape. The three divergences found and fixed:

1. Register tree temps need `precise` — the scalar kernel's
   shared-memory adds cannot be reassociated but register-local ones
   can (non-cached path, widths >512).
2. `value * norm * weight` was reassociated to `value * (norm *
   weight)` by the driver; `precise float scaled` pins `(x*n)*w`.
3. `precise` upstream decontracted scalar's `sq*rcp(rl)+eps` ffma into
   fmul+fadd (two roundings vs one) — explicit
   `fma(subgroupShuffle(sq,0), inv_len, eps)` restores the contracted
   form (whole-row -1ulp norms, ~12% of rows).

## Dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH`, gate arm (`VEC4=0 SG=1`):

- `16385x300` -> kernel 1189 `FastRmsNormF32Sg`, gx=4097 (4 rows/WG;
  past the old 16384 ceiling, now admitted)
- `2048x512`  -> kernel 232 `FastRmsNormF32`, gx=2048 (width >500)
- `512x300`   -> kernel 232 `FastRmsNormF32`, gx=512 (below floor)
- `2048x300`  -> kernel 1189 `FastRmsNormF32Sg`, gx=512

## ABBA (quiescent GPU, idle-guard ticket)

Interleaved max-of-3 GB/s, `=0` scalar vs `=1` gate vs `=2` forced,
40 timed iterations after 15 warmup, min-of-40 per rep; GB/s = (x
read + out written) / t. Run under idle-guard `quiet-host` (runnable
< 0.5 settle; the background serving workload paused). Run audit:
`FOREIGN-GPU-USED count=0`, zero CPU delta on every fd holder (an
idle model-serving process held an fd but submitted nothing).

v1 sweep (admitted widths <= 512, rows 512..16384):

| shape | scalar | gate | delta | forced | forced-d |
|---|---:|---:|---:|---:|---:|
| 8192x64 | 8.1 | 11.5 | +43% | 11.8 | +46% |
| 8192x96 | 12.2 | 17.3 | +43% | 17.2 | +42% |
| 8192x192 | 27.2 | 36.8 | +35% | 33.9 | +24% |
| 8192x224 | 27.3 | 42.3 | +55% | 38.8 | +42% |
| 8192x272 | 32.0 | 45.1 | +41% | 45.7 | +43% |
| 8192x300 | 40.0 | 54.8 | +37% | 49.6 | +24% |
| 8192x500 | 65.5 | 76.9 | +17% | 75.7 | +16% |
| 2048x96 | 5.9 | 6.8 | +16% | 6.8 | +16% |
| 2048x500 | 29.3 | 33.8 | +15% | 32.1 | +9% |
| 512x96 | 3.3 | 2.9 | -12% | 2.9 | -11% |
| 512x512 | 13.4 | 13.4 | +0% | 13.8 | +3% |
| 16384x512 | 161.9 | 140.1 | -13% | 140.4 | -13% |
| 256x224 | 3.6 | 3.9 | +7%* | 3.4 | -7% |
| 32768x224 | 96.2 | 96.8 | +1% | 134.6 | +40% |
| 32768x500 | 185.2 | 185.8 | +0% | 206.5 | +11% |
| 32768x512 | 193.3 | 194.1 | +0% | 207.5 | +7% |
| 65536x300 | 139.5 | 139.9 | +0% | 188.6 | +35% |
| 131072x224 | 148.5 | 149.5 | +1% | 171.6 | +16% |

*256x224 below the row floor: the gate arm ran scalar (the +7% is
min-of-40 noise); its forced arm loses -7%.

v2 boundary sweep (floor probes, 512-col row scan, deep grids):

| shape | scalar | gate | delta | forced | forced-d |
|---|---:|---:|---:|---:|---:|
| 8192x384 | 50.8 | 62.0 | +22% | 57.1 | +12% |
| 8192x512 | 97.3 | 93.9 | -3% | 93.1 | -4% |
| 4096x512 | 47.3 | 50.0 | +6% | 50.0 | +6% |
| 16384x224 | 63.8 | 83.0 | +30% | 82.2 | +29% |
| 16384x300 | 80.8 | 99.7 | +23% | 97.6 | +21% |
| 16384x384 | 88.7 | 107.2 | +21% | 107.8 | +22% |
| 16384x500 | 128.5 | 147.4 | +15% | 147.2 | +15% |
| 32768x96 | 44.0 | 44.1 | +0% | 66.4 | +51% |
| 65536x224 | 112.0 | 111.9 | -0% | 151.7 | +35% |
| 131072x300 | 183.1 | 182.3 | -0% | 191.8 | +5% |
| 1024x96 | 5.3 | 5.5 | +3% | 5.4 | +2% |
| 1536x192 | 14.3 | 14.7 | +3% | 14.8 | +4% |
| 1024x224 | 9.8 | 10.2 | +4% | 10.6 | +8% |
| 2048x64 | 4.2 | 4.8 | +15% | 4.8 | +15% |
| 1024x512 | 19.3 | 18.6 | -3% | 18.7 | -3% |
| 512x224 | 5.6 | 5.6 | -0% | 5.7 | +2% |

Gate rationale from the two sweeps: widths <= 500 win everywhere
(+15..55% in-grid); width 512 fills all 16 cache registers and goes
-3%..-13% past ~1K rows; rows <1024 lose or break even; deep grids
keep winning (forced +5..+51% through 131072 rows) so no row ceiling.

## Doctest

`FastRmsNormF32Sg is bit-identical to FastRmsNormF32 across widths` in
`overlay/tests/omarchy/test_sdpa_norm_regression.cpp`: 9 widths x 2
row counts through the sg kernel plus gate pins at {1023 -> scalar,
16385 -> sg}. `omarchy_fast_regression_tests`:
2 Sg cases 154/154 assertions; full binary 7/7 cases, 301/301
assertions on the receipt build.
