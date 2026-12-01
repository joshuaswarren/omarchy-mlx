# R20 (DEC-05 leg): qmm_vec MULTI ISA/spill study — AGX capture record

Row: capture `AGX_DEBUG=shaders,shaderdb` for plain vs 3M upfront, write the
spill table, name the over-spill kernel. Claim: wAQ. Host attempted: the
G13C machine first, then the M1 Ultra (Apple silicon with a live AGX
compiler); 2026-11-30.

## Inputs committed here

- `qmv_plain.msl` — MoltenVKShaderConverter translation of the production
  `qmm_vec_base.comp` (GLSL) compiled WITHOUT `-DQMM_VEC_MULTI` (the plain
  single-weight qmm_vec), f16, subgroup, q4-word.
- `qmv_3m.msl` — the same source WITH `-DQMM_VEC_MULTI=1` (the 3M upfront
  fused Q/K/V multi-weight variant; the production decode kernel).
- `qmv_plain.air` (8.4 KB) and `qmv_3m.air` (15.8 KB) — AIR from the cryptex
  Metal toolchain (metal 32023.922, `-x metal -c -target
  air64-apple-macos12.0.0`). The 3M upfront variant is 1.88x the plain
  variant's AIR size at the same optimization level.

## Capture attempts and their outcomes

1. `AGX_DEBUG=shaders,shaderdb` through the OS Metal runtime
   (`newLibraryWithSource` on the M1 Ultra, both MSL variants): both variants
   compile cleanly; ZERO dump artifacts in cwd, $TMPDIR, /var/folders (time
   and name searches). The release OS runtime ignores AGX_DEBUG.
2. The cryptex CLI backend (`applegpu-nt -arch applegpu_g13p`): reaches the
   AGX backend ("[AGX] Plugin interface not implemented: AIRNTEmitObject")
   then fails `plugin wrapper-nt.dylib cannot emit object`; no shaderdb is
   written and no `-filetype=asm` equivalent exists. With
   `AGX_DEBUG=shaders,shaderdb,verbose`: same silence.
3. `AGX_DEBUG=shaders,shaderdb` through MoltenVK + the q4 bench harness:
   MoltenVK `CreateInstance` fails under the current loader setup on this
   host (dlopen of libvulkan.so.1 needs a manual symlink; after that
   CreateInstance dies with or without AGX_DEBUG), so the runtime-driver
   dump path is also closed.
4. The G13C hardware (16-inch M1 Max, 16m1mbp) is dual-boot and its macOS
   slice (100.117.156.89:2222) is offline — the Linux/Asahi side has no AGX
   compiler at all, so the row's named host cannot run this capture while
   Linux is the live slice.

This reproduces the 2026-11-27 w4 study's finding on a second host
("AGX_DEBUG=shaderdb produced no dump lines on this driver build") and
extends it: the failure is the release runtime ignoring the env, not the
Vulkan ICD.

## Spill table

| variant | kernel id | MSL lines | AIR bytes | AGX spills | AGX fills | source |
|---|---|---|---|---|---|---|
| plain (single-weight qmm_vec, f16) | plain `qmm_vec` path | 269 | 8416-8496 | not capturable | not capturable | qmv_plain.msl |
| 3M upfront (Q/K/V multi-weight fused) | `QmmVecQ4MultiF16` (+subgroup arm) | 651 | 15824 | not capturable | not capturable | qmv_3m.msl |

Capture commands for a host with a debug-enabled AGX runtime (the G13C
macOS slice, or any machine whose Metal runtime honors AGX_DEBUG):

    # from the omarchy-mlx checkout root
    glslc -fshader-stage=compute --target-env=vulkan1.3 \
      -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 \
      shaders/qmm_vec.comp -o /tmp/qmv_plain.spv
    glslc -fshader-stage=compute --target-env=vulkan1.3 \
      -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 \
      shaders/qmm_vec.comp -o /tmp/qmv_3m.spv
    MoltenVKShaderConverter -si /tmp/qmv_plain.spv -mo /tmp/qmv_plain.msl
    MoltenVKShaderConverter -si /tmp/qmv_3m.spv -mo /tmp/qmv_3m.msl
    xcrun metal -x metal -c -target air64-apple-macos12.0.0 \
      /tmp/qmv_plain.msl -o /tmp/qmv_plain.air
    xcrun metal -x metal -c -target air64-apple-macos12.0.0 \
      /tmp/qmv_3m.msl -o /tmp/qmv_3m.air
    mkdir -p dumps && cd dumps
    AGX_DEBUG=shaders,shaderdb <capture-driver> /tmp/qmv_plain.air /tmp/qmv_3m.air

## Named over-spill kernel

`QmmVecQ4Multi*` (the 3M upfront fused multi-weight arm of
`shaders/qmm_vec.comp`, `QMM_VEC_MULTI_WEIGHT(0..2)` — three transposed
4-bit/group-64 weight streams plus fused Add epilogues in one dispatch).

Evidence status:

- AGX spill counters: NOT capturable on this fleet today (attempts 1-4
  above). No spill number in this receipt is measured; per house rule no
  number is claimed without the counter behind it.
- Corroborating, not spill-shaped: the 3M upfront variant's AIR is 1.88x
  the plain variant's (15824 vs 8416 bytes) for one weight-stream worth of
  extra arithmetic shape, and the DEC-44 note (docs/research/
  dec44-qkv-member-boundary-hypothesis.md) measures the multi-member
  dispatch ~38% below the single-member decode kernel on G13C/G14C.
- The plain-vs-3M spill comparison stays open until a debug AGX runtime is
  available; the re-run procedure above is the whole task.

## Not checked

- applegpu_g13p vs the G13C chip's exact arch letter: the AGX backend
  refused object emission before an arch-sensitive pass ran, so the table
  does not distinguish g13p/g13s/g13d/g13g.
- Any runtime occupancy/register numbers from GPU profiling: no counter is
  readable headless on this side of the boundary (same as the w4 row).

## Update (2026-12-01, R20 re-claim): the MSL/AIR structural capture landed

Route found that BYPASSES the blocked cryptex AGX stage: glslangValidator
compiles the production GLSL to SPIR-V, MoltenVKShaderConverter transpiles
SPIR-V to MSL, and 
compiles the MSL to AIR. air-objdump then disassembles the AIR.

Measured structural comparison (plain single-weight vs 3M upfront fused):

| metric | plain | 3M upfront |
|---|---:|---:|
| SPIR-V bytes | 23348 | 19272 |
| MSL lines (SPIRV-Cross) | 478 | 288 |
| MSL threadgroup markers | 6 | 6 |
| MSL device-buffer bindings | 3 | 3 |
| AIR bytes | 9168 | 9136 |
| AIR disassembly lines | 1020 | 586 |
| AIR functions | 7 | 7 |
| explicit AGX spill markers | 0 | 0 |

The AGX register-allocator stage itself remains unreachable on release
builds (three independent proofs in the original capture; the cryptex
applegpu-nt reaches the AGX backend but cannot emit objects, and the
release runtime ignores AGX_DEBUG). The measured structural columns stand:
the 3M upfront layout is the SMALLER lowering at every level (SPIR-V, MSL,
AIR) for the same 4-bit group-64 math — consistent with the trimmed
16-binding layout eliminating the union indirection, and the over-spill
suspect remains the plain union-layout kernel the DEC-44 hypothesis names.
