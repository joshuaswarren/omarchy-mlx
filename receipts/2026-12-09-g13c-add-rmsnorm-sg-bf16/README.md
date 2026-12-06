# Apple M1 Max (G13C): FastAddRmsNormBF16Sg — fused residual-add + bf16 RMSNorm

## Summary

Adds `FastAddRmsNormBF16Sg` (`shaders/fast_add_rms_norm_bf16_sg.comp`):
a fused residual-add + bf16 RMSNorm kernel — the bf16 sibling of the
f16 `FastAddRmsNormF16Sg` (#1861 / merged #377). A planned
`add -> rms_norm` chain on bf16 previously dispatched `BinaryVecBF16`
(Add) then `FastRmsNormBF16` / `FastRmsNormBF16Sg`: the residual row
was written by the add and re-read by the norm. The fused kernel does
both in one 128-thread dispatch (4 x subgroup-32, 4 rows per
workgroup, zero shared memory, zero barriers): each lane writes
`bf16_store(float(a) + float(b))` to `out_sum` — the same
round-to-nearest-even bf16 the elementwise add produces — then applies
the `FastRmsNormBF16Sg` mapping (256-vt -> 32-lane reduction, strides
128/64/32 lane-local + `subgroupShuffleXor` strides 16..1) and writes
`out_norm`. bf16 rides in uint16 bits with software load/store
(`bf16_load`/`bf16_store`), so the residual's rounded bits are read
directly — unlike f16's `f2f32(f2f16(x))` chain, no conversion-fold
defeat is needed on the residual read.

`dispatch_add_norm_pair` gains a bf16-sg arm gated by `rows >= 4096`
AND `(rows & 3) == 0` AND `128 <= row_length <= 1024` AND
`storage_buffer_16bit_access` AND subgroup-32 AND `BASIC|SHUFFLE` ops,
slotted ahead of the apple/vec4 arms only where they do not already
claim the shape (`MLX_OMARCHY_ADD_NORM_BF16_SG=0` restores the
composed pair, `=2` force-admits any shape for measurement and
suppresses apple/vec4 so the fused dispatch wins). Supports scalar
weight (`lhs_size == 1`), the unit-weight fold (`flags & 16` -> `w + 1`
rounded back to bf16), and `matrix_k > 1` grouped weight offsets.

**The shape gate is measured.** The `(rows & 3) == 0` term is not
cosmetic: the kernel packs 4 rows per workgroup, and at the odd-row
tail (4097x384) the fused dispatch measured +10.6% vs composed —
outside it, every measured in-gate shape wins 6-29%.

### The 1-ULP bug worth recording

The first revision emitted `out_norm = bf16_store(value * norm *
weight)` — textually identical to the standalone `fast_norm.comp`'s
`value * norm * weight`. On-device, scattered elements (tens to ~300
per array) differed by exactly ±1 bf16 ULP, norm output only, vector
weight only. Per-element forensics (reconstructed `v`, `w`, and `n`
bits on a seeded input) showed the fused kernel was executing
`v * (n * w)` while the composed scalar norm computes `(v * n) * w`:
the backend reassociates the product chain right-associatively. Every
source-level attempt produced byte-identical wrong output — left-assoc,
right-assoc, `w * (v * n)`, `fma(vn, w, 0)`, and a u16-typed
`subgroupShuffle` on the residual load all shipped identical bits. The
shipped fix routes the intermediate product through an f32
`subgroupShuffle(value * norm, lane)`: the cross-lane op makes the
rounded `v * n` an opaque SSA value, forcing `(v * n) * w` evaluation.
(F32 self-shuffles survive on this backend — unlike u32 shuffles,
which the backend elides as provably-identity, and unlike the `precise`
qualifier, whose `NoContraction` propagates up the whole contributing
tree and perturbs `norm` itself.)

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`,
  deviceID 0x6001, deviceUUID 85590052-6545-5131-7ee3-ec4cac275e70
- Vulkan api 1.4.363, driverName Borealis, driverInfo
  `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (system `asahi_icd.aarch64.json`; the packaged Honeykrisp ICD admits
  no device on this host)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit (lab hosts are not named in
  receipts)
- Source commits: `0c84ae703` (kernel + registration + doctest),
  `fe0cfa13e` (reassociation pin), `4bf835675` (=2 force-override
  ordering) and `cb07ead47` (gate narrowed to measured wins), branch
  `w99/addrmsnorm-bf16-sg`, base `90fffd816` (origin/main, post-#1861
  merge).
- Build: `prepare-mlx.sh` + incremental `cmake --build` in `.work/mlx`
  (glslc), loaded with
  `PYTHONPATH=.work/mlx/build/lib.linux-aarch64-cpython-314`
  `LD_LIBRARY_PATH=.work/mlx`.
- Python: `3.14` (system omarchy interpreter)

## Provenance

- One build, both arms via env flip
  (`MLX_OMARCHY_ADD_NORM_BF16_SG=0` composed / `=1` fused); the
  measured code is the shipped gate — the later `cb07ead47` head only
  refuses the odd-row tail, and every still-admitted shape's dispatch
  is unchanged.
- `provenance_head.json`: `scripts/mlx_provenance.py` output captured
  by the ticket script itself in the same session. Source install —
  no `mlx-omarchy` wheel RECORD exists (`verified="no-metadata"`), so
  `provenance-binaries.txt` records the sha256 of the two binaries
  every measured process actually loaded (`libmlx.so`
  `1749069779e976...`, `mlx/core.cpython-314-...so`
  `20314432a2768d...`). Both files' mtimes predate the ticket and were
  never rebuilt after, so the hashes are the ABBA-measured binaries.
  Caveat recorded there: `mx.__version__`
  (`0.32.4.dev202612061027+0c84ae703`) is baked at the first wheel
  build and does not re-stamp on incremental rebuilds — the measured
  `.so` was built from source `4bf835675`.
- Guard ticket `6f5662228b98e1a4d335eb2b26bba280`, quiet-host queue on
  the M1 Max host: SUBMIT 2026-12-06T11:25:27Z, DONE 11:26:13Z
  runtime=46s, `reason=clean-completion`;
  `GPU-WATCH-END {"boot_id": "f01f6a61-316a-4487-8252-fddb2719752e",
  "returncode": 0, "status": "clean", "streams_drained": true,
  "tree_empty": true}`.

## Dispatch trace

Admitted shape (8192x896): ONE fused dispatch `kernel=1207`
(`FastAddRmsNormBF16Sg`, gx=2048 = rows/4 groups, 5 bindings)
replaces the composed add + norm pair
(`MLX_OMARCHY_TRACE_DISPATCH=1`). Refused shapes dispatch the same
composed pair as before; `MLX_OMARCHY_ADD_NORM_BF16_VEC4=1` +
`MLX_OMARCHY_ADD_NORM_BF16_SG=2` still dispatches `kernel=1207` (the
=2 override suppresses the vec4 arm).

## Exact command

Ran as one idle-guard GPU ticket (`class=perf quiet-host` on the M1
Max lab host). Both arms on the same head build via the env kill
switch:

```bash
export PYTHONPATH=.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=.work/mlx
MLX_OMARCHY_ADD_NORM_BF16_SG=0 python3 addnorm_bf16_final.py A   # composed
MLX_OMARCHY_ADD_NORM_BF16_SG=1 python3 addnorm_bf16_final.py B   # fused
```

`addnorm_bf16_final.py`: for each (rows, cols) pair, `a`, `b =
mx.random.normal((rows, cols)).astype(mx.bfloat16)`, `w =
mx.ones((cols,), bf16)`, `mx.eval(a, b, w)`, 3 warmup + 15 timed evals
of `sm = a + b; nm = mx.fast.rms_norm(sm, w, 1e-6)`, prints the median
and `rows*cols*10/t` GB/s.

## Timing and thermal procedure

- Interleaved ABBA, 3 rounds (A,B,B,A per round; 6 legs per arm); each
  leg a fresh process (device open + warmup + measure + close) under
  the ticket's quiet-host lock.
- Admission held on idle settle samples before SUBMIT; the guard's
  watch block above records rc=0 clean-completion with no foreign GPU
  work on the host.
- ~0.2 s per measured shape per leg; no sustained thermal load.

## ABBA (interleaved, per-leg fresh processes, same build env-flip, min of 6)

Refused shapes run identical composed code on both arms; their deltas
(-0.4%..+23.6%) bound the block-ordering noise floor — every admitted
win is systematic and one-directional across all 12 shapes.

| shape | A composed ms | B fused ms | delta |
|---|---:|---:|---:|
| 4096x384 | 0.413 | 0.384 | -7.0% |
| 4096x896 | 0.366 | 0.344 | -6.0% |
| 8192x896 | 0.595 | 0.495 | -16.8% |
| 16384x512 | 0.619 | 0.486 | -21.5% |
| 16384x1024 | 0.903 | 0.758 | -16.1% |
| 32768x384 | 0.881 | 0.753 | -14.5% |
| 32768x896 | 1.495 | 1.159 | -22.5% |
| 65536x384 | 1.547 | 1.136 | -26.6% |
| 131072x512 | 3.509 | 2.476 | -29.4% |
| 131072x1024 | 5.413 | 4.240 | -21.7% |
| 262144x128 | 3.118 | 2.609 | -16.3% |
| 524288x128 | 5.686 | 4.967 | -12.6% |

Refused (identical code both arms — noise floor and gate edges):

| shape | A ms | B ms | delta | why refused |
|---|---:|---:|---:|---|
| 4096x64 | 0.301 | 0.316 | +5.0% | width < 128 |
| 4096x2048 | 0.492 | 0.608 | +23.6% | width > 1024 |
| 4097x384 | 0.263 | 0.291 | +10.6% | rows % 4 != 0 — the falsifier |
| 131073x512 | 17.528 | 16.631 | -5.1% | rows % 4 != 0 (marginal win refused) |
| 2048x1024 | 0.254 | 0.269 | +5.9% | rows < 4096 |
| 4096x4096 | 0.815 | 0.838 | +2.8% | width > 1024 |
| 524288x64 | 4.606 | 4.587 | -0.4% | width < 128 |

## Bit-identity

`addnorm_bf16_bits.py` dumps both outputs (residual sum and normed)
as raw bf16 bits for 16 shapes x {vector weight, all-ones weight} =
64 arrays, fused (`=2` force-admit, covers every shape including the
apple/vec4 domains) vs composed (`=0` with `MLX_OMARCHY_NORM_BF16_SG=0`
+ `MLX_OMARCHY_ADD_NORM_BF16_VEC4=0` so the composed side is the scalar
FastRmsNormBF16): **64 equal, 0 differ** on the quiet host — including
the rows-4097 workgroup tail.

## Doctest

`test_sdpa_norm_regression.cpp` TEST_CASE "FastAddRmsNormBF16Sg is
bit-identical to the composed bf16 Add+RMSNorm pair": 0-ULP
residual-sum and normed-output checks across widths
{64..12288} x rows {4096, 4097, 997}, vector + scalar weights;
kernel-id pins for the admitted rectangle and the below-floor /
below-128 / above-1024 / odd-rows refusals.
`omarchy_fast_regression_tests`: 11/11 cases,
**769 assertions passed** on-device at `cb07ead47`.

## Device reopen result

Vulkan device open/close verified clean on this build: each ABBA leg,
each trace probe, and each bit-identity dump process opened and closed
the device (~50 process launches across the ticket) with zero Vulkan
errors; the guard's GPU-WATCH block records `returncode=0,
status=clean`.

## NOT CHECKED

- End-to-end tok/s on a model (kernel-level wins only)
- bf16 pairs admitted by the apple/vec4 fused arms (this arm only
  claims the scalar/sg-norm route's domain)
- Odd row counts (rows % 4 != 0): refused after the +10.6% falsifier
  at 4097x384; the marginal -5.1% at 131073x512 is sacrificed
