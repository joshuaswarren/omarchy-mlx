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
  {64,96,128,192,320,384,512,1024} x rows {512,997}, plus gate pins at
  rows 511 and 16385. **245/245 assertions pass on this hardware.**

## Interleaved ABBA (max-of-3, GB/s, `=0` scalar vs default gate, same build)

GPU shared with a sibling lane's bursty Vulkan llama-server; numbers
are max-of-3 interleaved pairs under `flock /tmp/m1-gpu.lock`.

Admitted shapes:

| shape | dtype | scalar | sg | delta |
|---|---|---:|---:|---:|
| 8192x384 | bf16 | 20.2 | **38.5** | **+90%** |
| 8192x128 | bf16 | 7.4 | **10.1** | **+36%** |
| 8192x256 | bf16 | 14.1 | **17.7** | **+26%** |
| 16384x256 | bf16 | 19.3 | **21.7** | **+12%** |
| 8192x512 | bf16 | 25.1 | **27.2** | **+8%** |
| 16384x384 | bf16 | 46.9 | 46.5 | -1% |
| 8192x128 | f32 | 16.0 | **21.1** | **+32%** |
| 8192x256 | f32 | 31.6 | **37.1** | **+17%** |
| 16384x384 | f32 | 87.6 | 85.7 | -2% |
| 8192x512 | f32 | 56.0 | 53.5 | -4% |
| 8192x128 | f16 | 8.0 | **10.2** | **+27%** |
| 16384x384 | f16 | 42.5 | **46.3** | **+9%** |
| 8192x256 | f16 | 15.9 | **18.1** | **+14%** |
| 8192x512 | f16 | 27.8 | 27.2 | -2% |

Excluded by the measured gate:

| shape | dtype | scalar | sg (forced) | delta |
|---|---|---:|---:|---:|
| 32768x512 | bf16 | 84.2 | 78.5 | -7% |
| 131072x512 | bf16 | 104.2 | 101.3 | -3% |
| 32768x512 | f32 | 185.3 | 136.0 | -27% |
| 8192x1024 | bf16 | 63.0 | 63.5 | +1% |
| 2048x2048 | bf16 | 37.6 | 37.4 | -1% |
| 8192x1024 | f32 | 137.2 | 102.1 | -26% |

At row_length > 512 the register cache does not fit and each workgroup
streams four separate row regions through three input passes — scalar
wins or ties everywhere there; the width gate never admits it. Above
~16K rows the batching advantage flips to scalar (the -7%..-27%
excluded rows), hence the `output_size <= 16384` row gate; below 512
rows the grid is too small to fill the device, hence the floor.

## Exact command

Per arm (separate process, alternating arms under the GPU lock):

```bash
export PYTHONPATH=$PWD/.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=$PWD/.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core
exec 9>/tmp/m1-gpu.lock && flock 9
# arm A: MLX_OMARCHY_LAYERNORM_SG=0 python3 ~/ln_verify.py
# arm B: (default gate)      python3 ~/ln_verify.py
```

Timing: 200 timed iterations after a 20-iteration warmup, wall-clock
around `mx.eval`, GB/s = bytes moved (x read once for cache-bound
accounting + output written) / time; the scalar baseline runs the same
harness with `MLX_OMARCHY_LAYERNORM_SG=0`. Bit-identity:
`~/ln_dump.py` writes `.npz` dumps per arm; compared with
`numpy.array_equal` on raw bits.

## Doctest

```bash
cd .work/build-doctest
cmake --build . --target omarchy_fast_regression_tests -j8
flock /tmp/m1-gpu.lock ./tests/omarchy/omarchy_fast_regression_tests \
  -tc "*FastLayerNormSg*"
```

Result: 6 cases matched, 245/245 assertions pass, `Status: SUCCESS!`.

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
