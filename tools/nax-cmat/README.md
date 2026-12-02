# nax-cmat — M5 NAX cooperative-matrix bit-correctness kit

Proves the G17C (M5 Max) neural-accelerator matrix ops (`iGeMM16x16x16` /
`fGeMM16x16x16`) bit-correct against a CPU reference through
`VK_KHR_cooperative_matrix`.

## What runs where

On the M5 lab host, from this directory:

```
./run-m5.sh build    # glslc + g++ are already installed there
./run-m5.sh props    # list advertised cooperative-matrix shapes/types
./run-m5.sh i8       # 16x16x16 SINT8 -> SINT32, exact compare, PASS/FAIL
./run-m5.sh u8       # 16x16x16 UINT8 x UINT8 -> SINT32
./run-m5.sh u8u      # 16x16x16 UINT8 x UINT8 -> UINT32
./run-m5.sh s8u8     # 16x16x16 SINT8 x UINT8 -> SINT32
./run-m5.sh u8s8     # 16x16x16 UINT8 x SINT8 -> SINT32
./run-m5.sh bf16     # 16x16x16 BF16 -> F32, exact compare, PASS/FAIL
./run-m5.sh f16      # 16x16x16 F16 -> F32, exact compare, PASS/FAIL
./run-m5.sh f32      # 16x16x16 F32 -> F32, exact compare, PASS/FAIL
./run-m5.sh f32x8    # 8x8x8 F32 -> F32, the second advertised geometry
./run-m5.sh fp8      # 16x16x16 E4M3 -> F32, exact compare, PASS/FAIL
./run-m5.sh e5m2     # 16x16x16 E5M2 -> F32, exact compare, PASS/FAIL
./run-m5.sh sweep    # one leg per advertised coopmat row, PASS/FAIL/SKIP
```

`sweep` reads the props table and runs a leg for every row it can express —
including shapes and type combos no named mode covers (arbitrary M/N/K,
mixed operand types, extra geometries). It emits a `nax_gen_<spec>.comp`
per row, compiles it with glslc (fp8 rows go through a bf16 base +
`mk-fp8-spv.py` retarget, same recipe as the committed fp8 legs), and runs
`./naxcmat <spv> gen MxNxK aenc benc cenc`. Rows the harness cannot express
(non-subgroup scope, 64-bit operands, non-32-bit accumulators, mixed fp8)
print SKIP with the reason, and sat=1 rows print the shared-proof NOTE —
so the sweep output is a complete account of the advertised table.
`./run-m5.sh sweep --list` classifies without running, and
`./sweep.py --list --props-file <captured-props-log>` classifies a saved
props dump with no GPU at all — the leg plan can be reviewed host-side
before any hardware time is spent. `./run-m5.sh selftest` runs four
synthetic props tables through the classifier and diffs the verdict
lines — the offline regression check for the classification rules.

After a batch, `./run-m5.sh receipt run.log` folds the captured log into
the receipt's results section — a per-leg verdict table plus the `device:`
provenance line, ready to paste under a receipts/ heading.

Any leg can run K-chained over 4 tiles with a second argument
(`./run-m5.sh i8 k4`): the same source compiled at `-DKT=4` loops four
`coopMatMulAdd` accumulations (A row-major 16x64, B col-major
64x16; 8x32x8 for `f32x8`), proving the accumulator chains across calls — the property the
real prefill/decode kernels rely on. `_k4` SPIR-Vs are built by
`run-m5.sh build`; the fp8/e5m2 k4 modules are regenerated from
`nax_bf16_k4.spv` by `mk-fp8-spv.py` (the same retarget recipe the
committed e5m2 leg used: Float8EXT caps, `OpTypeFloat 8` + encoding
operand, ArrayStride 1).

The u8/mixed-sign legs exercise the per-operand signedness select bits
(f12 for A, f23 for B) and the unsigned-accumulator row. All four come
from one source, `nax_mix.comp`, compiled with `-DATYPE/-DBTYPE/-DCTYPE`.
The harness reference runs on the encoded bytes — it decodes the staged
buffer at each operand's true element width — so negative inputs that
wrap in u8 modes are compared against the wrapped values the hardware
sees, and s16/u16/s32/u32 rows compare against the full-width value. The `sat=1` advertised rows share this proof: GLSL cooperative
matrix cannot request saturating accumulation, and non-overflowing
inputs produce identical results either way.

`ICD=/path/to/icd.json ./run-m5.sh i8` side-loads a staged driver build
without installing it — the same pattern `cmat-counts-m5.sh` used.
`./run-m5.sh <mode> k4` runs the K-chained variant of the same leg.

## Expected outcome by driver

- mesa-aurora `d4ad4a4dce6` (deployed, Nov 15): has `fGeMM16x16x16`
  (fp16/bf16 16x16 path) but NOT `iGeMM16x16x16`. `props` should show
  no SINT8/UINT8 16x16 shapes; `bf16`/`f16` should pass,
  `i8` should fail to
  create the pipeline or device (no SINT8 coopmat property).
- Any build containing aurora-silicon PR #1275 (`3d2be912860`, merged
  Nov 27) + #1313 (`1d8d5f16035`): `i8`, `bf16`, `f16` and all four u8/mixed-sign
  modes must print PASS; `f32` must print PASS wherever props shows a
  16x16x16 f32 row, and `f32x8` wherever props shows an 8x8x8 f32 row.
- A build also carrying the fp8 coopmat rows (aurora-wip `e087c101e38`,
  side-loaded via `ICD=.../asahi_icd.json`): `props` shows the
  FLOAT8_E4M3/E5M2 16x16x16 -> F32 rows and both `fp8` (e4m3)
  and `e5m2` must print PASS.

`nax_fp8.spv` and `nax_e5m2.spv` are committed prebuilt: the lab
glslc predates `GL_EXT_shader_explicit_arithmetic_types_float8`, so the
SPVs were generated from `nax_bf16.spv` by retargeting the component
type (Float8E4M3EXT / Float8E5M2EXT), capabilities and array strides.
`nax_fp8.comp` and `nax_e5m2.comp` are the equivalent GLSL for
reference; they need glslang >= 17 to compile.

## Encoding reference

`AGX3_MN_iGeMM16x16x16` is emitted by `agx3_matrix_encode_gemm16` in
`src/asahi/compiler/agx3_matrix_core.c` (upstream `3d2be912860`):

- 16x16x16 native SINT8/UINT8 x SINT8/UINT8 -> SINT32/UINT32 accumulate
- per-operand signedness select bits f12 (A) / f23 (B)
- A and B packed 8 bytes/lane, 4-half-register alignment
- C/D 32-bit accumulators, 16-half-register alignment
- f40 = signed 32-bit saturating accumulation

Hardware-verified upstream on M5 Max J775c/G17C: vkpeak int8 matrix
0 -> 125.6 TOPS after #1275.
