# 2026-12-02 — M5 NAX cooperative-matrix decode + proof kit

Task: find the G17 neural-accelerator matrix instructions, expose them in
Honeykrisp as cooperative-matrix ops behind a switch, and prove one int8
and one bf16 matmul bit-correct on the M5. Owner w98, review w7J.

## Encoding (decoded)

The M5 matrix engine instruction is `AGX3_MN_iGeMM16x16x16` (int8) /
`fGeMM16x16x16` (fp16/bf16), encoded by `agx3_matrix_encode_gemm16` in
`src/asahi/compiler/agx3_matrix_core.c`.

Provenance: already implemented and hardware-verified upstream —
aurora-silicon mesa PR #1275 (merged ~Nov 27, commit `3d2be912860`),
plus `1d8d5f16035` (pack_32_4x8 int8 cmat, #1313). Upstream measured
125.6 TOPS int8 on M5 Max J775c/G17C (vkpeak). Fields:

- native 16x16x16 tile; operands SINT8/UINT8 -> SINT32/UINT32 accumulate
- signedness select bits: f12 (A operand), f23 (B operand)
- A/B packed 8 bytes per lane, 4-half-register alignment
- C/D 32-bit accumulators, 16-half-register alignment
- f40: signed 32-bit saturating accumulation
- exposed via VK_KHR_cooperative_matrix + NV flexible dimensions;
  SINT8/UINT8 x SINT32/UINT32 property rows (saturating + non-saturating,
  all four signedness combinations) in `hk_physical_device.c`

## Deployed-driver audit (read-only)

- Device: Apple M5 Max (G17C), Omarchy Linux 7.3.0-k114c
- Installed: `mesa-aurora 1:26.3.0_devel.202611150611.d4ad4a4dce6-1`
  (Nov 15 build) — source at that commit already has `fGeMM16x16x16`
  and the M5 `native_agx3` paths, but NOT `iGeMM16x16x16` (predates #1275)
- Staged scratch builds on the host (`w9c-mesa-counts-m5`, `w7b-mesa-*`)
  are Nov 17 / Sep 11 lineage — also pre-iGeMM
- Switch: `HK_COOPMAT_GEN15` (mesa-1 PR #24) gates gen-15 chips only;
  G17C is already ungated upstream. An M5-specific switch is trivially
  the same pattern if wanted, but exposure is not the gap — the
  deployed driver predates the instruction entirely

## Proof kit

`tools/nax-cmat/`: `naxcmat` (Vulkan runner, compiles on the M5's
headers — fallbacks for pre-1.4 headers included) + `nax_i8.comp` /
`nax_bf16.comp` (16x16x16 coopmat tiles, deterministic small-integer
inputs exactly representable in s8 and bf16) + `run-m5.sh`.

Beyond the named legs, the kit carries a `gen` harness mode
(`./naxcmat <spv> gen MxNxK aenc benc cenc [kt]`) covering every
operand/accumulator encoding the props table can advertise
(s8/u8/s16/u16/s32/u32/f16/bf16/f32 operands into s32/u32/f32
accumulators), a `sweep` step that classifies every advertised
coopmat row and runs or explains each (`./run-m5.sh sweep`, or
`./sweep.py --list --props-file <log>` for a zero-GPU leg-plan
preview), and a `receipt` step folding a captured batch log into the
per-leg verdict table below.

Both shaders compile clean under `glslc --target-env=vulkan1.3`
(glslang 16.6.0); the harness builds and correctly detects "no
cooperative matrix" on llvmpipe.

## Blocker for the on-hardware run

The lab-host policy allows this lane only read-only single commands on
the M5 (cat/ls/find/ps/df/journalctl). Compiling and running the proof,
or building/side-loading a driver containing #1275, all need
`LANE=w7C M5_WORD=<n>` or a queue row. The kit above is built to run
end-to-end under a single w7C session:

1. on the deployed driver: `./run-m5.sh build && ./run-m5.sh props &&
   ./run-m5.sh bf16` — documents the shipped baseline (expected: no
   SINT8 shapes; bf16 16x16x16 pass if the Nov-15 build exposes it)
2. after any driver rebuild that carries `3d2be912860`: `./run-m5.sh
   i8` and `bf16` against the staged ICD via `ICD=...`, then
   `./run-m5.sh sweep` for the full advertised-table account and
   `./run-m5.sh receipt run.log` for the verdict table

Deliverable status: encoding decoded + kit staged + exact blocker
named. The remaining step is one write-gated run on the M5.
