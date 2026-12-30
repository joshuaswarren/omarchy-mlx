#!/usr/bin/env bash
# jwm1, CPU only: build SPIR-V arms, mutants and the harness under ~/scratch/j5-swiglu.
set -euo pipefail
cd ~/scratch/j5-swiglu
S=shaders/qmm_vec.comp
mkdir -p spv mut
cp shaders/*.h shaders/*.glsl mut/ 2>/dev/null || true
python3 - <<'PY'
s = open('shaders/qmm_vec.comp').read()
def mut(name, a, b, count):
    assert s.count(a) == count, (name, s.count(a))
    open(f'mut/{name}.comp', 'w').write(s.replace(a, b))
# Wrong on purpose: position 8 keeps exponent bit 0x01 of 143 instead of 142 (value off by a factor of two).
mut('badexp', '#define Q4_HALF(p) ((p) | (158u << 23u))\n#define Q4_FNIB(q, shift) \\\n  (uintBitsToFloat((q) & (((150u - (shift)) << 23u) | (0xfu << (shift)))) - \\\n',
    '#define Q4_HALF(p) ((p) | (159u << 23u))\n#define Q4_FNIB(q, shift) \\\n  (uintBitsToFloat((q) & (((150u - (shift) + ((shift) == 8u ? 1u : 0u)) << 23u) | (0xfu << (shift)))) - \\\n', 1)
# Wrong on purpose, small: the up chain of the SwiGLU adds its four products in reverse order (same products, other rounding).
mut('order_sw', '''    dot_u[r] += fma(x3, Q4_FNIB(pu, 12u), \\
        fma(x2, Q4_FNIB(pu, 8u), \\
            fma(x1, Q4_FNIB(pu, 4u), \\
                x0 * Q4_FNIB(pu, 0u)))); \\''', '''    dot_u[r] += fma(x0, Q4_FNIB(pu, 0u), \\
        fma(x1, Q4_FNIB(pu, 4u), \\
            fma(x2, Q4_FNIB(pu, 8u), \\
                x3 * Q4_FNIB(pu, 12u)))); \\''', 1)
mut('order_word', '''    dot[r] += fma(x3, Q4_FNIB(p, 12u), \\
        fma(x2, Q4_FNIB(p, 8u), \\
            fma(x1, Q4_FNIB(p, 4u), \\
                x0 * Q4_FNIB(p, 0u)))); \\''', '''    dot[r] += fma(x0, Q4_FNIB(p, 0u), \\
        fma(x1, Q4_FNIB(p, 4u), \\
            fma(x2, Q4_FNIB(p, 8u), \\
                x3 * Q4_FNIB(p, 12u)))); \\''', 1)
PY
BASE="-O --target-env=vulkan1.3 -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1"
SW="-DQMM_VEC_SWIGLU=1 -DQMM_W2=1 -DQMM_FAST_ONLY=1 -DROWS_PER_SLOT=2"
LM="-DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_WORD_BATCH1=1"
b() { local out=$1 src=$2; shift 2; glslc $BASE "$@" "$src" -o "spv/$out.spv"; spirv-val --target-env vulkan1.3 "spv/$out.spv"; }
for g in 8 19; do
  b sw$g.stock $S $SW -DSLOTS_PER_GROUP=$g
  b sw$g.or $S $SW -DSLOTS_PER_GROUP=$g -DQMM_NIB_OR=1
  b sw$g.badexp mut/badexp.comp $SW -DSLOTS_PER_GROUP=$g -DQMM_NIB_OR=1
  b sw$g.order mut/order_sw.comp $SW -DSLOTS_PER_GROUP=$g -DQMM_NIB_OR=1
done
b lm.stock $S $LM
b lm.or $S $LM -DQMM_NIB_OR=1
b lm.badexp mut/badexp.comp $LM -DQMM_NIB_OR=1
b lm.order mut/order_word.comp $LM -DQMM_NIB_OR=1
cc -O2 -Wall -o sw_bench sw_bench.c -lvulkan -lm
sha256sum spv/*.spv sw_bench sw_bench.c sw_run.sh > SHA256SUMS
cat SHA256SUMS
