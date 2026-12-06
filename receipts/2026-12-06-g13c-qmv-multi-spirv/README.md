# DEC-05 R20 leg: qmm_vec MULTI member-dispatch op table (SPIR-V static proxy)

## Scope and honest limitation

This is a SPIR-V static op-count proxy, not AGX ISA. The live capture path
(AGX_DEBUG=shaders,shaderdb) produces zero output on the release Borealis
driver - the env hook is absent/renamed in the aurora sources (asked of Main
2026-12-05, unanswered at time of writing). SPIR-V op counts are the honest
upper-bound proxy: every SPIR-V op the compiler cannot fold becomes real
ISA work, and member-copies inflate register pressure which is the spill
mechanism this row targets.

## Method

    glslangValidator --target-env vulkan1.2 -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1 \
      [-DQMM_VEC_MULTI=1] [-DQMM_MULTI_3W=1] -S comp shaders/qmm_vec.comp
    spirv-dis build.spv | grep -oE 'Op[A-Za-z]+' | sort | uniq -c | sort -rn

Tools: glslang 11:12.0.0, SPIRV-Tools v2026.4. Measured on the 3ac04ff-era
tree (w7g/coopmat16 base); the MULTI region is unchanged by later PRs.

## The table

| op | plain | multi (R2S8W2) | multi 3M |
|---|---|---|---|
| total | 1,252 | 6,461 | 6,436 |
| OpLoad | 232 | 1,270 | 1,261 |
| OpStore | 96 | 542 | 539 |
| OpVariable | 84 | 430 | 430 |
| OpBitcast | 77 | 476 | 476 |
| OpAccessChain | 60 | 306 | 306 |
| OpIAdd | 52 | 255 | 251 |
| OpBitwiseAnd | 51 | 323 | 323 |
| OpFAdd | 33 | 202 | 202 |
| OpFSub | 24 | 144 | 144 |
| OpExtInst | 21 | 123 | 123 |

## The named over-spill kernel

QmmVecQ4MultiSubgroupBF16R2S8W2 (build qmm_vec_q4_multi_bf16,
CMakeLists.txt line 476). The MULTI build carries ~5.2x the plain build's
op count (6,461 vs 1,252) with OpLoad/OpStore at ~5.5x - four
runtime-selected copies of the entire Q4_TOK_ROWS loop body (one per QKV
member, plus the 4-way store/add/KV epilogue chains) survive into SPIR-V
because `which` is a runtime push-constant value. At this op count per
loop iteration the compiler must spill working sets across the four
bodies; that is the mechanism holding gx=384 QKV to 98 GB/s while
single-member gx=160 reaches 159 GB/s.

## The fix direction (DEC-05 plan, banked in lane-state)

-DQMM_MULTI_MEMBER=0..3 per-member builds make `which` constexpr; the
dead three bodies fold away and each build carries one live copy. The
host dispatch already knows the member split, so member-specialized
kernels are bit-identical by construction. Estimated ~2-3 h to land with
tests.
