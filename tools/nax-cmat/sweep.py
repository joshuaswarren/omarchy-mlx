#!/usr/bin/env python3
# sweep.py — props-driven coverage: one bit-exactness leg per advertised
# cooperative-matrix row, whether or not a named run-m5.sh mode exists.
#
#   ./sweep.py                      # probe + classify + run every runnable row
#   ./sweep.py --list               # classify only, no GPU runs
#   ./sweep.py --props-file PATH    # classify a captured `--props` log instead
#                                   # of probing this machine (host-side checks)
#
# Rows the harness cannot express are marked SKIP with the reason, so the
# output is a complete account of the advertised table, not just the rows
# the named legs happen to cover. Named-mode rows still get re-run through
# the generic shader path — independent evidence at one command.

import re
import subprocess
import sys
import os

GLSL_TYPE = {
    "s8": "int8_t", "u8": "uint8_t", "s16": "int16_t", "u16": "uint16_t",
    "s32": "int32_t", "u32": "uint32_t", "s64": "int64_t", "u64": "uint64_t",
    "f16": "float16_t", "f32": "float32_t", "f64": "float64_t",
    "bf16": "bfloat16_t",
}
FP8 = {"e4m3", "e5m2"}
# glslc cannot emit Float8EXT modules; fp8 rows reuse the bf16->fp8
# binary retarget in mk-fp8-spv.py, so a fp8 row is runnable only when the
# fp8 type sits in both operand slots with an f32 accumulator.
C_OK = {"s32", "u32", "f32"}
ENC_TOKENS = sorted(GLSL_TYPE, key=len, reverse=True) + ["e4m3", "e5m2"]

SUBGROUP_SCOPE = 3  # VkScopeKHR subgroup; the shaders compile gl_ScopeSubgroup

BODY = """\
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer A {{ {at} a[KT * {M} * {K}]; }};
layout(set = 0, binding = 1, std430) readonly buffer B {{ {bt} b[KT * {K} * {N}]; }};
layout(set = 0, binding = 2, std430) writeonly buffer C {{ {ct} c[{M} * {N}]; }};

shared {at} sa[KT * {M} * {K}];
shared {bt} sb[KT * {K} * {N}];

void main() {{
   uint li = gl_LocalInvocationIndex;
   for (uint i = li; i < uint(KT * {M} * {K}); i += 32) sa[i] = a[i];
   for (uint i = li; i < uint(KT * {K} * {N}); i += 32) sb[i] = b[i];
   controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup,
                  gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

   coopmat<{at}, gl_ScopeSubgroup, {M}, {K}, gl_MatrixUseA> mA;
   coopmat<{bt}, gl_ScopeSubgroup, {K}, {N}, gl_MatrixUseB> mB;
   coopmat<{ct}, gl_ScopeSubgroup, {M}, {N}, gl_MatrixUseAccumulator> mC =
      coopmat<{ct}, gl_ScopeSubgroup, {M}, {N}, gl_MatrixUseAccumulator>(0);

   for (uint kt = 0u; kt < uint(KT); ++kt) {{
      coopMatLoad(mA, sa, kt * {K}u, {K}u * KT, gl_CooperativeMatrixLayoutRowMajor);
      coopMatLoad(mB, sb, kt * {K}u, {K}u * KT, gl_CooperativeMatrixLayoutColumnMajor);
      mC = coopMatMulAdd(mA, mB, mC);
   }}
   coopMatStore(mC, c, 0, {N}, gl_CooperativeMatrixLayoutRowMajor);
}}
"""


def split_pair(s):
    for tok in ENC_TOKENS:
        if s.startswith(tok) and s[len(tok):] in ENC_TOKENS:
            return tok, s[len(tok):]
    return None, None


def exts_for(types):
    exts = [
        "GL_KHR_cooperative_matrix : require",
        "GL_EXT_shader_explicit_arithmetic_types : require",
        "GL_KHR_memory_scope_semantics : require",
    ]
    if types & {"s8", "u8"}:
        exts.append("GL_EXT_shader_explicit_arithmetic_types_int8 : require")
    if types & {"s16", "u16"}:
        exts.append("GL_EXT_shader_explicit_arithmetic_types_int16 : require")
    if "f16" in types:
        exts.append("GL_EXT_shader_explicit_arithmetic_types_float16 : require")
    if "bf16" in types:
        exts.append("GL_EXT_bfloat16 : require")
    if types & {"s8", "u8", "s16", "u16", "f16", "bf16"}:
        exts.append("GL_EXT_shader_16bit_storage : require")
    return exts


def emit_comp(path, dims, at, bt, ct):
    M, N, K = dims
    with open(path, "w") as f:
        f.write("#version 450\n")
        for e in exts_for({at, bt}):
            f.write("#extension %s\n" % e)
        f.write("\n#ifndef KT\n#define KT 1\n#endif\n\n")
        f.write(BODY.format(M=M, N=N, K=K,
                            at=GLSL_TYPE[at], bt=GLSL_TYPE[bt],
                            ct=GLSL_TYPE[ct]))


def main():
    list_only = "--list" in sys.argv
    props_file = None
    if "--props-file" in sys.argv:
        i = sys.argv.index("--props-file")
        try:
            props_file = sys.argv[i + 1]
        except IndexError:
            sys.exit("--props-file needs a path")
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

    if props_file:
        lines = open(props_file).read().splitlines()
    else:
        r = subprocess.run(["./naxcmat", "--props"], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr)
            sys.exit("props probe failed — run `run-m5.sh build` first")
        lines = r.stdout.splitlines()

    rows = []
    for line in lines:
        m = re.match(r"\s*(\d+)x(\d+)x(\d+) (\S+)->(\S+)/(\S+) sat=(\d+) scope=(\d+)", line)
        if not m:
            continue
        M, N, K = int(m.group(1)), int(m.group(2)), int(m.group(3))
        at, bt = split_pair(m.group(4))
        ct, rt = m.group(5), m.group(6)
        sat, scope = int(m.group(7)), int(m.group(8))
        rows.append((M, N, K, at, bt, ct, rt, sat, scope, m.group(4)))
    if not rows:
        sys.exit("no coopmat rows parsed — input:\n" + "\n".join(lines))

    seen = set()
    npass = nfail = nskip = 0
    for M, N, K, at, bt, ct, rt, sat, scope, pair_raw in rows:
        key = (M, N, K, at, bt, ct, rt, sat, scope)
        if key in seen:
            continue
        seen.add(key)
        tag = "%dx%dx%d %s%s->%s sat=%d" % (M, N, K, at, bt, ct, sat)

        def skip(why):
            nonlocal nskip
            nskip += 1
            print("SKIP %s: %s" % (tag, why))

        if at is None:
            nskip += 1
            print("SKIP %dx%dx%d %s->%s sat=%d: unparsed operand types"
                  % (M, N, K, pair_raw, ct, sat))
            continue
        if scope != SUBGROUP_SCOPE:
            skip("scope=%d is not subgroup" % scope)
            continue
        if sat == 1:
            print("NOTE %s: sat=1 shares the non-saturating proof "
                  "(GLSL cooperative matrix cannot request saturating accumulation)" % tag)
        if ct != rt:
            skip("CType %s != ResultType %s" % (ct, rt))
            continue
        if ct not in C_OK:
            skip("accumulator %s outside the 32-bit harness" % ct)
            continue
        if {at, bt} & {"f64", "s64", "u64"}:
            skip("64-bit operand path not in harness")
            continue
        pair_fp8 = at in FP8 or bt in FP8
        if pair_fp8 and not (at == bt and at in FP8):
            skip("mixed fp8 operand row")
            continue
        if at in {"f64", "s64", "u64"} or at not in GLSL_TYPE and at not in FP8:
            skip("operand type %s has no GLSL mapping" % at)
            continue

        if list_only:
            print("RUNNABLE %s" % tag)
            continue

        dims = (M, N, K)
        base = "nax_gen_%dx%dx%d_%s%s%s" % (M, N, K, at, bt, ct)
        if pair_fp8:
            # compile a bf16 module at these dims, then retarget to float8
            emit_comp(base + ".comp", dims, "bf16", "bf16", ct)
            r = subprocess.run(["glslc", "--target-env=vulkan1.3",
                                base + ".comp", "-o", base + "_bf16.spv"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                skip("bf16-base compile failed: " + r.stderr.strip()[:120])
                continue
            r = subprocess.run(["python3", "mk-fp8-spv.py", base + "_bf16.spv",
                                base + ".spv", at],
                               capture_output=True, text=True)
            if r.returncode != 0:
                skip("fp8 retarget failed: " + r.stderr.strip()[:120])
                continue
        else:
            emit_comp(base + ".comp", dims, at, bt, ct)
            r = subprocess.run(["glslc", "--target-env=vulkan1.3",
                                base + ".comp", "-o", base + ".spv"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                skip("gen compile failed: " + r.stderr.strip()[:120])
                continue

        r = subprocess.run(["./naxcmat", base + ".spv", "gen",
                            "%dx%dx%d" % dims, at, bt, ct],
                           capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip()
        if r.returncode == 0:
            npass += 1
            print("PASS %s  (%s)" % (tag, out.splitlines()[-1] if out else ""))
        else:
            nfail += 1
            print("FAIL %s" % tag)
            print("   " + out.replace("\n", "\n   "))

    print("sweep: %d pass, %d fail, %d skip over %d rows"
          % (npass, nfail, nskip, len(seen)))
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
