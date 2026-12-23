#!/usr/bin/env python3
"""Scratch copies of the kernels with the in-subgroup shuffles done through shared memory, for 16-lane llvmpipe."""
import re
import subprocess

Q = "-DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DQMM_VEC_RESNORM=1 -DQMM_W2=1".split()
F = "-DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_VEC4=1 -DQMM_RESNORM_D5120=1".split()
SRC = {"t32m": ("shaders/qmm_vec.comp", ["-DSLOTS_PER_GROUP=32", "-DQMM_Q4_MIDSB=1"]),
       "t16m": ("shaders/qmm_vec.comp", ["-DSLOTS_PER_GROUP=16", "-DQMM_Q4_MIDSB=1"]),
       "bad_lane": ("bad_lane.comp", ["-DSLOTS_PER_GROUP=32", "-DQMM_W2_UPFRONT=1"]),
       "bad_tree": ("bad_tree.comp", ["-DSLOTS_PER_GROUP=32", "-DQMM_W2_UPFRONT=1"]),
       "bad_mean": ("bad_mean.comp", ["-DSLOTS_PER_GROUP=32", "-DQMM_W2_UPFRONT=1"])}
for name, (path, flags) in SRC.items():
    s = open(path).read()
    s, n = re.subn(r"total_sq \+= subgroupShuffleXor\(total_sq, (\d+)u\);",
                   r"s_emu[lane] = total_sq; barrier(); total_sq += s_emu[lane ^ \1u]; barrier();", s)
    assert n == 5, (name, n)
    a = "shared uvec4 s_resnorm_row[640u];"
    assert s.count(a) == 1, name
    s = s.replace(a, a + "\nshared float s_emu[1024u];")
    out = f"shaders/emu_{name}.comp"
    open(out, "w").write(s)
    subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", *Q, *flags, *F, out, "-o", f"spv/emu_{name}.spv"], check=True)
print("built", len(SRC))
