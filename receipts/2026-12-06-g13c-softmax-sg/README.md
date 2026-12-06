# Apple M1 Max (G13C): FastSoftmax{F32,F16,BF16}Sg — zero-barrier subgroup-32 last-axis softmax

## Summary

Adds `fast_softmax_sg.comp` (three dtype variants): a 128-thread
workgroup = 4 x subgroup-32, 4 rows per workgroup, zero shared memory,
zero barriers, replacing the 256-thread `softmax_suffix.comp` path
(~16 barrier() per row: max tree + exp-sum tree) at the shapes where
the sg layout wins.

The scalar kernel's 256 virtual threads map onto 32 physical lanes (8
virtual lanes each, `vt = lane + 32*k`); tree strides 128/64/32 fold in
registers with the scalar kernel's exact operand pairing and
`subgroupShuffleXor(16,8,4,2,1)` covers strides 16..1 — bit-identical
by construction for the max and the exp-sum. Rows up to 512 elements
are cached in registers after one load (`cache[8][2]`), turning the
kernel's three input passes into one. The sink broadcast uses a
single-lane load + `subgroupShuffle(v, 0)` (the subgroup form of the
scalar kernel's thread-0 + shared + barrier G18G guard), and the sink
term lands in physical lane 0's k=0 accumulator — the same tree slot
as the scalar kernel's thread 0.

Admission in `dispatch_softmax` (shared by `Softmax` and the SDPA
score normalization): `row_length <= 512` AND `output_size >= 512`
AND (`dtype != f32` OR `row_length <= 384`) AND
`storage_buffer_16bit_access` for the 16-bit variants AND subgroup-32
(native or `pin32_wg >= 128`) AND `BASIC|SHUFFLE` subgroup ops.
`MLX_OMARCHY_SOFTMAX_SG=0` restores `softmax_suffix.comp`.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), deviceID 0x6001, deviceUUID
  85590052-6545-5131-7ee3-ec4cac275e70
- Vulkan api 1.4.363, driverName Borealis, driverInfo
  `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (system `asahi_icd.aarch64.json`; packaged Honeykrisp ICD admits no
  device on this host)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit
- Source commit: `1468a9025` on branch `w94/softmax-sg`, base
  `891a9d0c4` (main at work start)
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
the `1468a9025` overlay rsynced in (the sg kernel's live dispatch at
`kernel=1157` below proves the loaded code is the new build).

## Backend dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH=1`, `mx.fast.scaled_dot_product_attention`
with (1,4,600,64) f32 tensors and kv_len 256 — the SDPA score
normalization dispatches the sg kernel (`kernel=1157`,
`FastSoftmaxF32Sg` in this build's enum; values shift on rebase):

```
[rtmod] DISPATCH kernel=1157 count=614400 gx=600 gy=1 gz=1
```

`gx=600` = 2400 rows / 4 rows per workgroup. `MLX_OMARCHY_SOFTMAX_SG=0`
dispatches `kernel=33` (`SoftmaxF32`) with `gx=2400`.

## Bit-identity

- Cross-process `SG=0` vs `SG=1`, seeded inputs, raw-bit dump/compare
  across {f32,bf16,f16} x {8192x1024, 32768x512, 2048x128, 997x384,
  513x96, 8192x4096, 65536x256, 131x64}: **24/24 arrays bit-exact**.
- `mx.fast.scaled_dot_product_attention` with additive causal masks
  (300x600 and 600x256): **bit-exact** both cases.
- An earlier 0/24 "diff" was an unseeded-input bug in the dump harness
  (`mx.random.normal` differs per process), not a kernel bug —
  re-dumped with `np.random.seed`ed inputs.

## Interleaved ABBA (medians, GB/s, `=0` vs `=1`, same build)

| shape | dtype | scalar | sg | delta |
|---|---|---:|---:|---:|
| 524288x512 | bf16 | 172.2 | **200.8** | **+17%** |
| 262144x512 | bf16 | 168.4 | **193.4** | **+15%** |
| 524288x256 | bf16 | 103.0 | **142.2** | **+38%** |
| 1048576x128 | bf16 | 55.1 | **94.6** | **+72%** |
| 524288x384 | bf16 | 24.2 | **25.3** | **+5%** |
| 32768x512 | bf16 | 127.8 | **164.0** | **+28%** |
| 65536x256 | bf16 | 85.6 | **124.2** | **+45%** |
| 131072x384 | bf16 | 127.6 | **156.8** | **+23%** |
| 2048x128 | bf16 | 7.4 | **8.3** | **+12%** |
| 4096x256 | bf16 | 24.6 | **29.2** | **+19%** |
| 524288x256 | f32 | 145.0 | **170.0** | **+17%** |
| 1048576x128 | f32 | 76.1 | **118.3** | **+55%** |
| 524288x384 | f32 | 194.2 | **201.6** | **+4%** |
| 131072x384 | f32 | 178.0 | **184.2** | **+3%** |
| 32768x512 | f32 | 165.4 | **170.2** | **+3%** |
| 65536x256 | f32 | 113.1 | **143.0** | **+26%** |
| 2048x128 | f32 | 9.5 | **10.8** | **+14%** |

Excluded by the measured gate:

| shape | dtype | scalar | sg (forced) | delta |
|---|---|---:|---:|---:|
| 8192x1024 | bf16 | 135.4 | 93.1 | -31% |
| 8192x2048 | bf16 | 196.3 | 92.7 | -53% |
| 8192x4096 | bf16 | 201.2 | 97.1 | -52% |
| 8192x8192 | bf16 | 230.8 | 104.1 | -55% |
| 8192x4096 | f32 | 154.9 | 114.1 | -26% |
| 8192x8192 | f32 | 167.8 | 122.2 | -27% |
| 524288x512 | f32 | 238.4 | 228.6 | -4% |
| 256x512 | bf16 | 4.2 | 3.8 | -10% |

At row_length > 512 the uncached 4-rows-per-workgroup variant re-reads
each row three times and each workgroup streams four separate row
regions — scalar wins everywhere there; the gate never admits it.
f32 at 512-wide flips sign between ~32K-row and ~256K-row grids (+3%
vs -4%), so f32 caps at 384 where it wins at every measured grid.

## Exact command

Per arm (separate process, alternating arms under the GPU lock):

```bash
export PYTHONPATH=$PWD/.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=$PWD/.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core
exec 9>/tmp/m1-gpu.lock && flock 9
MLX_OMARCHY_SOFTMAX_SG={0,1} python3 sm_verify.py
```

`sm_verify.py`: `x = mx.random.normal((rows,cols)).astype(dtype)`,
`mx.eval(x)`, 3 warmup + 15-20 timed evals of `mx.softmax(x, axis=-1)`,
prints `rows*cols*bytes_factor/t` (f32: 8 = 4r+4w bytes; 16-bit:
6 = 2r+2w+2r ... the input is read up to 3x but bytes_factor counts
the logical read+write only, same convention for both arms).

## Timing and thermal procedure

- Interleaved ABBA x3, fresh process per arm, GPU lock held;
  no other GPU work on the unit during measured arms.
- Sub-second per shape; no sustained thermal load. CPU thermal zones
  45-60 C, flat across arms (no GPU zone on this driver).

## Device reopen result

Clean across ~30 process open/close cycles (dump arms + ABBA arms):
zero Vulkan errors; same-arm results identical across launches.

## Verification

- Doctest `FastSoftmaxSg is bit-identical to softmax_suffix across
  dtypes` in `tests/omarchy/test_primitives.cpp`: f32/bf16/f16 x
  {997x384, 513x96, 2048x128, 4096x512, 8192x1024}, f32 readback
  bit-compare (injective for the 16-bit dtypes) + kernel-selection
  pins at admitted and excluded shapes. Passed on G13C hardware:
  30/30 assertions.
- Shader compiles under `glslc`.

## Notes

- `dispatch_softmax` also serves SDPA score normalization, so the
  prefill attention path benefits directly whenever kv_len <= 512
  (16-bit) or <= 384 (f32 scores; typical fused SDPA does not call
  this path, but the shared one does — kernel=1157 traced live).
- First-pass sg (no register cache) regressed ~everywhere; the
  `cache[8][2]` row cache is what makes the design win. The uncached
  path stays in the shader for the env-forced escape hatch.
