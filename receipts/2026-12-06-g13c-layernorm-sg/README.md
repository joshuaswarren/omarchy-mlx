# Apple M1 Max (G13C): FastLayerNorm{F32,F16,BF16}Sg — zero-barrier subgroup-32 LayerNorm

## Summary

Adds `fast_layer_norm_sg.comp` (three dtype variants): a 128-thread
workgroup = 4 x subgroup-32, 4 rows per workgroup, zero shared memory,
zero barriers, replacing the 256-thread `fast_norm.comp -DLAYER_NORM=1`
path (~17 barrier() per row: two shared-mem reduction trees for sum and
sum-of-squares) at the shapes where the sg layout wins.

The scalar kernel's 256 virtual threads map onto 32 physical lanes (8
virtual lanes each, `vt = lane + 32*k`); tree strides 128/64/32 fold in
registers with the scalar kernel's exact operand pairing and
`subgroupShuffleXor(16,8,4,2,1)` covers strides 16..1 — bit-identical
by construction for both statistics. Rows up to 512 elements are cached
in registers (`cache[8][2]` per stat pass), so the scalar kernel's
three input passes (sum, sumsq, apply) become one load pass.

Bit-exactness required matching three pieces of the scalar kernel's
codegen, verified via per-row stats dumps from both kernels:

- `precise float` on every register-tree intermediate — the unpinned
  straight-line tree let the driver reassociate the adds (the sibling
  `fast_norm_gated_sg128.comp` does the same).
- `local_sq = fma(value, value, local_sq)` — the scalar kernel's
  `local_sq += value * value` compiles to a fused multiply-add.
- `sum * (1.0 / row_length)` written as the reciprocal multiply — the
  scalar kernel's `sum / row_length` compiles as rcp-mul for both the
  mean and the mean-of-squares division.
- The apply pass `(v - mu) * norm * weight + bias` stays contracted as
  `fma(centered * norm, weight, bias)`; `precise` on it regresses bf16.

Admission in `LayerNorm::eval_gpu`: `row_length <= 512` AND
`output_size >= 512` AND `output_size <= 16384` AND
`storage_buffer_16bit_access` for the 16-bit variants AND subgroup-32
(native or `pin32_wg >= 128`) AND `BASIC|SHUFFLE` subgroup ops.
`MLX_OMARCHY_LAYERNORM_SG=0` restores `fast_norm.comp`.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), deviceID 0x6001, deviceUUID
  85590052-6545-5131-7ee3-ec4cac275e70
- Vulkan api 1.4.363, driverName Borealis, driverInfo
  `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (system `asahi_icd.aarch64.json`; packaged Honeykrisp ICD admits no
  device on this host)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit
- Source commit: `88350954a` on branch `w94/layernorm-sg`, rebased onto
  `a3922bdf` (main, post-#1839)
- Build: dev-built `libmlx.so` + `core.cpython-314` extension via
  incremental `cmake --build .work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core`
  after rsyncing the overlay delta into `.work/mlx` (glslc); loaded
  with `PYTHONPATH=.work/mlx/build/lib.linux-aarch64-cpython-314`
  `LD_LIBRARY_PATH=.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core`
- Python: `3.14.10` (system omarchy venv interpreter)
- `scripts/mlx_provenance.py` output for the loaded build (verbatim):

```json
{
  "dist": "mlx-omarchy",
  "verified": "no-metadata",
  "mismatch": "no mlx-omarchy distribution metadata: mlx appears to be a source install, so installed-binary provenance cannot be checked here. Record the source commit instead.",
  "files": [],
  "dist_version": null,
  "mx_version": "0.32.4.dev202612052121+6d50a472c",
  "version_match": null
}
```

The `+6d50a472c` stamp is the commit `.work/mlx` was prepared at; the
loaded `libmlx.so`/`core` extension is the incremental dev build with
the `88350954a` overlay rsynced in (the sg kernel's live dispatch at
`kernel=1157` below proves the loaded code is the new build).

## Backend dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH=1`, `mx.fast.layer_norm` on (8192, 384)
bf16 — an admitted shape dispatches the sg kernel (`kernel=1157`,
`FastLayerNormBF16Sg` in this build's enum; values shift on rebase):

```
[rtmod] DISPATCH kernel=1157 count=3145728 gx=2048 gy=1 gz=1
```

`gx=2048` = 8192 rows / 4 rows per workgroup. Excluded shapes —
(32768,384) over the row gate, (8192,1024) over the width gate,
(131,128) under the row floor — all dispatch `kernel=235`
(`FastLayerNormBF16`) with `gx=rows` (scalar: one 256-thread workgroup
per row).

## Bit-identity

- Cross-process `MLX_OMARCHY_LAYERNORM_SG=0` vs default, seeded inputs,
  raw-bit dump/compare across {f32,bf16,f16} x {8192x384, 16384x256,
  997x512, 513x96, 8192x128, 131x64, 4096x320, 2048x192, 512x256,
  16385x384}: **0 differing elements in 43,432,096 compared across 30
  arrays** — all bit-exact, including tail rows and gate-boundary
  shapes.
- Per-stat dumps (debug write of mu / mean_square / variance / norm
  into columns 0-3 from both kernels): all four statistics bit-exact
  on every probed row. This is how the codegen mismatches above were
  isolated: an FMA-contracted `local_sq` accumulation and two
  reciprocal-multiply divisions in the scalar kernel.
- Doctest `FastLayerNormSg is bit-identical to FastLayerNorm across
  dtypes and widths` in `overlay/tests/omarchy/test_sdpa_norm_regression.cpp`:
  env-off vs env-on element-wise compare over {f32,bf16,f16} x widths
  {64,96,128,192,320,384,512,1024} x rows {997,4097}, plus gate pins at
  rows 511 and 16385. **245/245 assertions pass on this hardware.**

## Quiescent interleaved ABBA (max-of-3, GB/s, `=0` scalar vs `=1` gate vs `=2` forced, same build)

Measured under an idle-guard ticket on the lab M1 Max host (16-inch,
G13C) with the `quiet-host` marker: the background serving workload
paused for the window, the
supervisor's settle gate required runnable < 0.5 before starting, and
the run's own audit found **zero concurrent Vulkan work** — the only
non-compositor fd holder was an idle model-serving process whose CPU delta
stayed 0 jiffies across the whole run (`FOREIGN-GPU-USED count=0`). A
first sweep under `flock` beside bursty Vulkan serving traffic inflated
every delta (e.g. 8192x384 bf16 read +90% there, +9% here); those
numbers were discarded. Script: `~/ln_abba.py` on the measured host —
three arms per shape interleaved rep-wise, 40 timed iterations after a
15-iteration warmup, min-of-40 per rep, max-of-3 reps, GB/s = (x read +
out written) / time.

**Gate delta** = `=1` (default admission) vs scalar — what shipping
actually does. **Forced delta** = `=2` vs scalar — what the sg kernel
costs/wins with the gate bypassed; shown where the gate matters.

Admitted shapes (f32 at ≤256 lanes, bf16/f16 at ≤384 lanes, 512-16384
rows — every measured point inside the final gate wins):

| shape | dtype | scalar | gate | delta | forced | forced-delta |
|---|---|---:|---:|---:|---:|---:|
| 8192x128 | bf16 | 8.8 | **11.3** | **+28%** | 10.2 | +16% |
| 8192x256 | bf16 | 19.9 | **20.4** | **+2%** | 20.2 | +1% |
| 8192x384 | bf16 | 21.9 | **24.0** | **+9%** | 26.9 | +23% |
| 16384x256 | bf16 | 34.2 | **41.0** | **+20%** | 41.1 | +20% |
| 16384x384 | bf16 | 46.8 | **53.1** | **+13%** | 53.0 | +13% |
| 8192x128 | f32 | 18.7 | **23.9** | **+28%** | 23.9 | +28% |
| 8192x256 | f32 | 37.0 | **42.6** | **+15%** | 42.6 | +15% |
| 16384x256 | f32 | 75.5 | **93.7** | **+24%** | 84.6 | +12% |
| 8192x128 | f16 | 7.9 | **10.2** | **+29%** | 10.2 | +29% |
| 8192x256 | f16 | 18.4 | **20.8** | **+13%** | 21.1 | +15% |
| 8192x384 | f16 | 31.6 | **33.6** | **+6%** | 33.4 | +6% |
| 16384x256 | f16 | 37.6 | **42.9** | **+14%** | 42.7 | +13% |
| 16384x384 | f16 | 52.6 | **55.7** | **+6%** | 55.8 | +6% |

Excluded shapes — measured by the forced arm; the gate keeps scalar on
every one of these:

| shape | dtype | scalar | forced | forced-delta | why excluded |
|---|---|---:|---:|---:|---|
| 8192x384 | f32 | 62.5 | 63.0 | +1% | f32 width gate ≤256 (gate arm dispatched the old gate at -6%) |
| 8192x512 | f32 | 89.7 | 78.6 | -12% | f32 width gate |
| 8192x512 | bf16 | 36.4 | 38.5 | +6% | 512-lane forfeited small win |
| 8192x512 | f16 | 40.2 | 42.8 | +6% | 512-lane forfeited small win |
| 16384x512 | bf16 | 72.1 | 71.0 | -1% | 512-lane even |
| 16384x512 | f32 | 155.0 | 113.5 | -27% | f32 width gate |
| 16384x512 | f16 | 80.4 | 75.9 | -6% | 512-lane loss |
| 16384x384 | f32 | 124.7 | 115.2 | -8% | f32 width gate |
| 512x512 | bf16 | 6.5 | 5.6 | -15% | 512-lane loss (small grid) |
| 512x512 | f32 | 11.6 | 10.8 | -7% | width+small grid |
| 512x512 | f16 | 6.2 | 6.1 | -1% | width gate |
| 256x384 | bf16 | 2.7 | 2.2 | -18% | row floor |
| 256x384 | f32 | 5.2 | 4.3 | -17% | row floor |
| 256x384 | f16 | 3.4 | 2.8 | -16% | row floor |
| 32768x256 | bf16 | 50.9 | 64.0 | +26% | row ceiling — forfeited win, follow-up sweep candidate |
| 32768x256 | f32 | 111.2 | 123.6 | +11% | row ceiling — forfeited win |
| 32768x256 | f16 | 57.0 | 64.1 | +12% | row ceiling — forfeited win |
| 32768x512 | bf16 | 88.8 | 93.8 | +6% | width+rows |
| 32768x512 | f32 | 184.6 | 135.3 | -27% | width+rows |
| 32768x512 | f16 | 97.6 | 95.5 | -2% | width+rows |
| 65536x384 | bf16 | 78.9 | 85.7 | +9% | row ceiling — forfeited win |
| 65536x384 | f32 | 168.7 | 150.5 | -11% | width+rows |
| 65536x384 | f16 | 87.6 | 91.2 | +4% | row ceiling — forfeited win |
| 131072x512 | bf16 | 105.4 | 101.8 | -3% | width+rows |
| 131072x512 | f32 | 228.9 | 151.3 | -34% | width+rows |
| 131072x512 | f16 | 120.8 | 105.0 | -13% | width+rows |
| 8192x1024 | bf16 | 87.8 | 55.0 | -37% | width gate |
| 8192x1024 | f32 | 147.2 | 94.9 | -36% | width gate |
| 8192x1024 | f16 | 101.7 | 60.2 | -41% | width gate |
| 2048x2048 | bf16 | 48.8 | 31.4 | -36% | width gate |
| 2048x2048 | f32 | 87.0 | 62.0 | -29% | width gate |
| 2048x2048 | f16 | 61.2 | 40.3 | -34% | width gate |
| 131x128 | bf16 | 0.4 | 0.4 | -18% | row floor |
| 131x128 | f32 | 0.9 | 0.7 | -20% | row floor |
| 131x128 | f16 | 0.5 | 0.5 | -4% | row floor |

Gate rationale, from the quiescent table: at row_length > 512 the
register cache does not fit and each workgroup streams four separate
row regions through three input passes — scalar wins by ~2x there, and
the width gate never admits it. At exactly 512 lanes the batch streams
trade even or lose (+7%..-14%), so only ≤384 lanes stay admitted for
bf16/f16. f32's twice-per-element bandwidth makes the scalar kernel
DRAM-efficient sooner: it wins only through 256 lanes and loses at
384/512 (-6%..-27%). Above ~16K rows the batching advantage flips to
scalar — though the forced arm shows residual wins at 32K x 256
(+11%..+26%) and 65K x 384 bf16 (+9%); widening the row ceiling for
narrow rows is a follow-up measurement, not shipped here. Below 512
rows the grid is too small to fill the device, hence the floor.

## Exact command

The quiescent ABBA ran under an idle-guard ticket (10-minute cap,
`quiet-host` marker → background serving workload paused, settle gate
runnable < 0.5, whole-host `/tmp/m1-gpu.lock` serialization against
other lanes' tickets):

```bash
export PYTHONPATH=$PWD/.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=$PWD/.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core
python3 ~/ln_abba.py   # all three arms interleaved rep-wise in-process
```

`ln_abba.py` sets `MLX_OMARCHY_LAYERNORM_SG` per arm (`0` scalar / `1`
default gate / `2` forced), 40 timed iterations after a 15-iteration
warmup around `mx.eval`, min-of-40 per rep, max-of-3 reps, GB/s =
(x read once for cache-bound accounting + output written) / time. It
prints a `/dev/dri/render*` fd-holder audit plus each holder's
CPU-jiffies delta and its established client-connection count — the
quiescence evidence above. Bit-identity: `~/ln_dump.py` writes `.npz`
dumps per arm; compared with `numpy.array_equal` on raw bits.

Measured on the `1d2ebc4b5`-equivalent build (the branch was later
rebased onto main twice — enum-tail positions moved, kernel/gate code
semantics unchanged; the tightened gate itself is the change the
measurement motivated).

## Doctest

```bash
cd .work/build-doctest
cmake --build . --target omarchy_fast_regression_tests -j8
flock /tmp/m1-gpu.lock ./tests/omarchy/omarchy_fast_regression_tests \
  -tc "*FastLayerNormSg*"
```

Result on the tightened gate: `FastLayerNormSg` 98/98 assertions
pass on hardware (run on the `faf2d93af`-equivalent build; the rms32
case in the same binary is unrelated work).

## Timing and thermal procedure

All measurements back-to-back in one evening on the same host, GPU
serialized through `flock /tmp/m1-gpu.lock`; ambient ~24C, no
throttling observed (repeated runs stable within noise; the bursty
sibling process accounts for the max-of-3 choice rather than medians).
The device was not reopened between arms; each arm is a fresh process.

## Caveats

- An env-var typo (`MLX_OMARCHY_LAYERSNORM_SG`, extra S) made every
  env toggle dead code for part of the development session; all
  numbers here were re-measured after the fix and use the corrected
  name. `omarchy::env_str` re-reads at each eval boundary, so the
  doctest's in-process toggling is valid and the cross-process dumps
  are belt-and-suspenders.
- Numbers are against this host's in-flight main; the scalar kernel
  itself is not the bottleneck at every LayerNorm callsite (decode
  norms go through fused RopeNorm/sg128 paths). The win lands on
  standalone `mx.fast.layer_norm` and unfused callsites at the
  admitted shapes.
