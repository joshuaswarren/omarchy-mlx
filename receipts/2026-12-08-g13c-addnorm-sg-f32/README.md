# FastAddRmsNormF32Sg — fused residual Add + RMSNorm (float32)

Date: 2026-12-08 (UTC). Lane w94. Branch `w94/addnorm-f32-sg`.

Adds `fast_add_rms_norm_f32_sg.comp` and folds the
`BinaryVec(Add) -> fast::RMSNorm` pair for float32 (the
`EagerFusionScope` add-norm fold previously covered bf16 only): 4x
subgroup-32 per 128-thread workgroup, 4 rows/WG, no shared memory, no
`barrier()`. One dispatch computes `h = x + r`, stores `h` to the
residual output, and normalizes `h` with the proven FastRmsNormF32Sg
register-tree recipe. Rows up to 512 elements cache `h` in registers
so the `x`/`r` loads feed stats, residual store, and apply in one
pass; wider rows recompute `h` for the apply pass (the =2 force arm).

## Environment

- source: `w94/addnorm-f32-sg` head; measured build stamped
  `0.32.4.dev202612060628+d5fd1f6f3` (worktree HEAD plus this change's
  overlay diff)
- loaded `libmlx.so` sha256 `7b6d596c43bc224ab5dc0a508f7a07c71cd06507ad49d454ecfd35e1c70338f5`,
  `mlx.core` ext sha256 `20314432a2768d737a87538e43224c2faa22d1a07558eeec4b864236a7af2250`
- kernel `7.3.0-2-20261110.1-lab-ARCH`
- device: Apple M1 Max (G13C C0), Borealis, Mesa 26.3.0-devel
  (git-a47a8a6766), api 1.4.363, ICD
  `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`

Build provenance: the ABBA arms and bit-identity dumps run on ONE
build — `libmlx.so` sha256 above, `mx.__version__`
`0.32.4.dev202612060628+d5fd1f6f3` equals the worktree HEAD commit
(d5fd1f6f3) plus this change's uncommitted overlay diff at measure
time (now committed as the PR head). The arms differ by env dispatch
toggles (`MLX_OMARCHY_ADD_NORM_FUSE`, `MLX_OMARCHY_ADD_NORM_F32_SG`,
`MLX_OMARCHY_NORM_F32_VEC4`), not by binary, so the distinct-stamp A/B
rule does not apply; the single stamp is asserted against the source
commit here.

## Admission gate

`MLX_OMARCHY_ADD_NORM_F32_SG`: unset or non-`0` uses the measured
gate; `=0` refuses the fold (the composed add + norm run); exact `=2`
force-admits every shape (measurement escape hatch). Measured gate:

- `row_length <= 500` (register cache; past it the strided variant
  gains ~0-3% over the composed path, not enough to admit)
- `output_size >= 512` rows (grids of 32-64 rows are latency-bound:
  the 4-rows-per-WG packing loses -19..-21% to the composed add +
  per-row scalar norm)
- no row ceiling: deep grids win through 131072 rows (+41%)
- subgroup_size == 32 or admitted-32 max-wg >= 128, ops BASIC|SHUFFLE

## Bit-identity

Cross-process npz dump compare, composed arm `ADD_NORM_FUSE=0
VEC4=0` (add + scalar `FastRmsNormF32`) vs gate arm `SG=1` and
forced arm `SG=2`, 12 shapes rows{131..131072} x widths{64..1024},
residual + norm outputs, vector + weightless:

- gate vs composed: **0 / 37,749,880 differing elements**
- forced vs composed: **0 / 37,749,880 differing elements**
- post-gate fresh-lib spot check (511/512-row boundary, strided
  768-wide force arm): **0 / 8,052,136 differing elements**

The kernel reproduces the composed chain's exact bits: `h = x + r` is
a single f32 rounding (the standalone Add's form); the stats path
reuses the scalar norm's 256-virtual-thread tree folded in registers
with `precise` temps and the same operand pairing; the mean+eps runs
as explicit `fma(sq, inv_len, eps)` so upstream `precise` cannot
decontract it into two roundings; `precise float scaled` pins the
`(h*norm)*w` operand order against driver reassociation.

## Dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH` on the gated build:

- `511x300`  -> BinaryVec Add (kernel 727, gx=599) + `FastRmsNormF32`
  (kernel 233, gx=511): below the row floor, fold refused
- `512x300`  -> `FastAddRmsNormF32Sg` (kernel 1204, gx=128 = 512/4)
- `64x300`   -> Add + `FastRmsNormF32` (gx=64): below the floor
- `2048x768` default -> composed (width > 500); `=2` -> fused,
  gx=512 = 2048/4 (strided force arm)

## ABBA (quiescent GPU, idle-guard ticket)

Interleaved max-of-3 GB/s, `FUSE=0` composed vs `SG=1` gate vs
`SG=2` forced, 40 timed iterations after 15 warmup, min-of-40 per
rep; GB/s = 4-array essential traffic (x,r reads + res,norm writes)
/ t on both arms. Run under idle-guard `quiet-host` (runnable < 0.5
settle). Run audit: `FOREIGN-GPU-USED count=0`, zero CPU delta on
every fd holder.

| shape | composed | fused | delta | forced | forced-d |
|---|---:|---:|---:|---:|---:|
| 1x224 | 0.0 | 0.0 | -7% | 0.0 | -10% |
| 1x2048 | 0.2 | 0.2 | -6% | 0.1 | -42% |
| 8x300 | 0.2 | 0.2 | -3% | 0.2 | -6% |
| 32x224 | 0.7 | 0.6 | -19% | 0.6 | -19% |
| 64x500 | 3.1 | 2.4 | -21% | 2.4 | -21% |
| 512x96 | 3.8 | 3.9 | +3% | 4.2 | +10% |
| 512x224 | 8.4 | 9.0 | +7% | 9.0 | +6% |
| 1024x300 | 21.2 | 22.9 | +8% | 22.1 | +4% |
| 2048x64 | 8.7 | 9.0 | +4% | 9.0 | +4% |
| 2048x500 | 54.2 | 58.7 | +8% | 58.0 | +7% |
| 4096x300 | 55.7 | 58.1 | +4% | 58.9 | +6% |
| 8192x224 | 63.9 | 71.9 | +12% | 71.7 | +12% |
| 8192x500 | 130.3 | 148.2 | +14% | 148.8 | +14% |
| 16384x384 | 165.7 | 211.1 | +27% | 209.6 | +27% |
| 32768x224 | 159.7 | 222.1 | +39% | 220.0 | +38% |
| 4096x768 | 110.0 | 116.1 | +6% | 111.8 | +2% |
| 2048x1024 | 84.9 | 85.0 | +0% | 87.9 | +3% |
| 131072x300 | 223.2 | 314.7 | +41% | 314.9 | +41% |

Rows <=64 lose (-3..-21%): tiny grids are dispatch-latency-bound and
the fused kernel's 4-rows/WG packing cuts occupancy. Rows >=512 all
win (+3..+41%), scaling with grid depth — one dispatch replaces two
and skips the residual re-read. The `=1` arm at 768/1024 widths runs
the composed path (gate refuses); its forced arm shows the strided
kernel is a wash there (+2..+3%), so width <=500 stands.

## Doctest

`FastAddRmsNormF32Sg is bit-identical to composed Add+RMSNorm across
widths` in `overlay/tests/omarchy/test_sdpa_norm_regression.cpp`: 9
widths x rows {512, 1024}, residual + norm exact-equal vs the
`ADD_NORM_FUSE=0` scalar chain, gate pins {768-wide refused,
511-row refused}. `omarchy_fast_regression_tests`: 9/9 cases,
456/456 assertions on the receipt build.

## Reproduce

On the measurement host, under `/tmp/m1-gpu.lock`:

```sh
# doctest (build-doctest ninja tree)
cd <worktree>/.work/build-doctest &&
  ./tests/omarchy/omarchy_fast_regression_tests \
  --test-case='*FastAddRmsNormF32Sg*'

# bit-identity spot check (gate boundary + strided force arm)
cd <worktree>/.work/mlx &&
  PYTHONPATH=$PWD/python MLX_OMARCHY_NORM_F32_VEC4=0 \
  python3 ~/w94_addnorm_bitexact.py

# ABBA (quiet-host ticket payload)
cd <worktree>/.work/mlx &&
  PYTHONPATH=$PWD/python python3 ~/addnorm_abba.py

# device reopen (fresh process opens GPU; matmul + 4-bit
# quantized_matmul vs the CPU stream)
PYTHONPATH=$PWD/python python3 ~/w94_reopen.py
```

`addnorm_abba.py` prints per-shape GB/s for the `FUSE=0` composed,
`SG=1` gate, and `SG=2` forced arms interleaved max-of-3, plus the
GPU-fd / CPU-jiffies quiescence audit; `w94_addnorm_bitexact.py`
compares the fused and composed outputs elementwise (the full
37.75M-element dump used the same compare in npz form).

## Device reopen

Fresh-process reopen after the timing runs: `device: Device(gpu, 0)`,
`device_name: Apple M1 Max (G13C C0)`, matmul max|gpu-cpu|=0.00e+00,
4-bit qmm max|gpu-cpu|=1.34e-05, `REOPEN_OK`. No device reset or
kernel GPU-timeout line during any run (`GPU-TIMEOUTS delta=0`).
