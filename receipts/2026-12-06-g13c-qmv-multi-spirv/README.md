# DEC-05 R20 leg: qmm_vec MULTI member-dispatch op table (SPIR-V static proxy)

## Scope and honest limitation

This is a SPIR-V static op-count proxy, not AGX ISA. The live capture path
(AGX_DEBUG=shaders,shaderdb) produces zero output on the release Borealis
driver - the env hook is absent/renamed in the aurora sources (asked of Main
2026-12-05, still open). Two honest limits on what these numbers show:

1. SPIR-V op counts are an upper-bound proxy: unfolder ops become real ISA
   work, but backend register allocation and spill traffic are not visible
   here.
2. The four member bodies sit on mutually exclusive runtime branches
   (`which` is a push-constant value), so their temporaries need not be
   simultaneously live. What the counts DO establish is the per-build
   code-size and addressable-state scale the backend must handle; they do
   not by themselves prove spills. Live AGX ISA or backend register stats
   are still needed for that step.

## Method

    glslangValidator --target-env vulkan1.2 [defines below] -S comp shaders/qmm_vec.comp
    spirv-dis build.spv | grep -oE 'Op[A-Za-z]+' | sort | uniq -c | sort -rn

Tools: glslang 11:12.0.0, SPIRV-Tools v2026.4. Measured on the 3ac04ff-era
tree; the MULTI region is unchanged by later PRs.

## The table

Plain build `qmm_vec_q4_multi_bf16` (CMakeLists.txt:510) vs the row's
kernel `QmmVecQ4MultiSubgroupBF16R2S8W2`, whose build is
`qmm_vec_q4_multi_subgroup_bf16_r2s8w2` (CMakeLists.txt:522; USE_SUBGROUP +
ROWS_PER_SLOT=2 + SLOTS_PER_GROUP=8 + QMM_W2 + QMM_VEC_NO_SWIGLU).

| op | plain multi | R2S8W2 |
|---|---|---|
| total | 6,461 | 6,096 |
| OpLoad | 1,270 | 1,198 |
| OpStore | 542 | 498 |
| OpVariable | 430 | 366 |
| OpAccessChain | 306 | 382 |
| OpBitcast | 476 | 310 |
| OpBranch | 147 | 316 |
| OpBranchConditional | 77 | 117 |
| OpIAdd | 255 | 265 |
| OpBitwiseAnd | 323 | 233 |
| OpFAdd | 202 | 132 |
| OpFSub | 144 | 96 |

For scale, the single-member plain `qmm_vec_q4_bf16` build compiles to
1,252 total ops.

## What this shows and what it does not

Both MULTI builds carry ~5x the single-member build's op count: the four
runtime-selected copies of the Q4_TOK_ROWS loop body (one per QKV member,
plus the 4-way store/add epilogue chains) survive into SPIR-V because
`which` is a runtime push-constant value. Code size and addressable state
of that scale are consistent with the gx=384 QKV 98 GB/s reading (vs
single-member gx=160 at 159 GB/s), and are the motivation for the
member-specialization direction below. Whether the backend actually
spills - and how much - is NOT established by these counts and needs live
AGX ISA or backend register stats.

## The fix direction (DEC-05 plan, banked in lane-state)

-DQMM_MULTI_MEMBER=0..3 per-member builds make `which` constexpr; the
dead three bodies fold away and each build carries one live copy. The
host dispatch already knows the member split, so member-specialized
kernels are bit-identical by construction. Estimated ~2-3 h to land with
tests.
