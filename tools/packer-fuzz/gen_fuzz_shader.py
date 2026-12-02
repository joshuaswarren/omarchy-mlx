#!/usr/bin/env python3
# Seeded random small-compute-shader generator for the AGX3 packer fuzz loop.
# Grammar is weighted toward the shapes that produced the #662 packer reject:
# i64/u64 compare-and-select lowering (icmpsel on 16-bit register halves),
# sign-fixup ifs shared across helpers, and pack/unpack idioms.
#
# Fixed interface (deliberately, so the probe's descriptor layout is static):
#   binding 0 = readonly uint ina.v[]   (inputs, unpacked to whatever types)
#   binding 1 = writeonly uint o[]      (results)
#
# usage: gen_fuzz_shader.py SEED > shader.comp

import random
import sys

import os

# FUZZ_NO64=1 restricts to 32-bit types — control group: anything refusing in
# that mode is a NEW class (the known #662 class only covers 64-bit selects).
INT_TYPES = ["int", "uint"] if os.environ.get("FUZZ_NO64") else \
            ["int64_t", "uint64_t", "int", "uint"]
BINOPS = {
    "int64_t": ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"],
    "uint64_t": ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"],
    "int": ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"],
    "uint": ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"],
}
CMPS = ["<", ">", "<=", ">=", "==", "!="]


def lit(rng, ty):
    if ty == "int64_t":
        return f"int64_t({rng.choice([-2, -1, 0, 1, 3, 7, 63, 4096, -4096])}l)"
    if ty == "uint64_t":
        return f"uint64_t({rng.choice([0, 1, 3, 7, 63, 4096])}ul)"
    if ty == "int":
        return str(rng.choice([-3, -1, 0, 1, 2, 5, 17, 128]))
    return f"{rng.choice([0, 1, 2, 5, 17, 128])}u"


def shift_amt(rng, ty):
    w = 64 if "64" in ty else 32
    return str(rng.randint(0, w - 1))


def expr(rng, ty, vars_, depth):
    """Random expression tree of type `ty` over `vars_`."""
    opts = ["var", "var", "var", "lit", "binop", "binop", "cmp_sel", "unop", "call"]
    if depth <= 0:
        opts = ["var", "var", "lit"]
    kind = rng.choice(opts)
    if kind == "var" and vars_:
        return rng.choice(vars_)
    if kind == "lit" or (kind == "var" and not vars_):
        return lit(rng, ty)
    if kind == "binop":
        op = rng.choice(BINOPS[ty])
        a = expr(rng, ty, vars_, depth - 1)
        if op in ("<<", ">>"):
            return f"({a} {op} {shift_amt(rng, ty)})"
        b = expr(rng, ty, vars_, depth - 1)
        # guard div/mod against compile-time zero only; runtime zero is UB-free
        # enough for a compile-only probe but keep a nonzero literal bias anyway
        return f"({a} {op} {b})" if op not in "/%" else f"({a} {op} ({b} | {lit(rng, ty).replace('0', '1')}))"
    if kind == "cmp_sel":
        # the #662 trigger shape: comparison feeding a select of register values
        cty = rng.choice(INT_TYPES)
        cv = [v for v in vars_] or []
        l = expr(rng, cty, cv, 0)
        r = expr(rng, cty, cv, 0)
        c = f"({l} {rng.choice(CMPS)} {r})"
        a = expr(rng, ty, vars_, depth - 1)
        b = expr(rng, ty, vars_, depth - 1)
        return f"({c} ? {a} : {b})"
    if kind == "unop":
        a = expr(rng, ty, vars_, depth - 1)
        return f"({rng.choice(['-', '~', '+'])}{a})" if ty != "uint64_t" and ty != "uint" else f"(~{a})"
    # call: deferred — main() wires helpers; inside expressions keep it simple
    return rng.choice(vars_) if vars_ else lit(rng, ty)


def gen_helper(rng, fid, n_helpers):
    ty = rng.choice(INT_TYPES)
    nargs = rng.randint(1, 3)
    args = [f"a{k}" for k in range(nargs)]
    decls = [f"{ty} {a}" for a in args]
    body = []
    locals_ = list(args)
    # 1-4 statement-level expressions, some inside ifs
    for s in range(rng.randint(1, 4)):
        v = f"t{fid}_{s}"
        e = expr(rng, ty, locals_, rng.randint(1, 3))
        if rng.random() < 0.45:
            cty = rng.choice(INT_TYPES)
            cond = f"({expr(rng, cty, [a for a in locals_], 0)} {rng.choice(CMPS)} {expr(rng, cty, locals_, 0)})"
            body.append(f"  {ty} {v} = {e};")
            body.append(f"  if {cond} {{ {v} = {expr(rng, ty, locals_ + [v], 2)}; }}")
        else:
            body.append(f"  {ty} {v} = {e};")
        locals_.append(v)
    ret = expr(rng, ty, locals_, 2)
    body.append(f"  return {ret};")
    sig = ", ".join(decls)
    return ty, args, f"{ty} fn{fid}({sig}) {{\n" + "\n".join(body) + "\n}\n"


def gen(seed):
    rng = random.Random(seed)
    n_helpers = rng.choices([1, 2, 3, 4], weights=[3, 4, 3, 2])[0]
    helpers = []
    sigs = []
    for fid in range(n_helpers):
        ty, args, src = gen_helper(rng, fid, n_helpers)
        helpers.append(src)
        sigs.append((ty, len(args)))

    # inputs: pull K words from ina, build typed locals for the calls
    lines = [
        "#version 460",
        "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require",
        "layout(local_size_x = 32) in;",
        "layout(set = 0, binding = 0, std430) readonly buffer InA { uint v[]; } ina;",
        "layout(set = 0, binding = 1, std430) writeonly buffer Out { uint o[]; };",
        "",
    ] + helpers + [
        "void main() {",
        "  uint i = gl_GlobalInvocationID.x;",
        "  uint acc = ina.v[i] & 0xffffu;",
    ]
    word = 0
    for fid, (ty, nargs) in enumerate(sigs):
        call_args = []
        for k in range(nargs):
            w0, w1 = word, word + 1
            word += 2
            if ty == "int64_t":
                call_args.append(f"packInt2x32(ivec2(int(ina.v[{w0}]), int(ina.v[{w1}])))")
            elif ty == "uint64_t":
                call_args.append(f"uvec2(ina.v[{w0}], ina.v[{w1}]).x | (uint64_t(ina.v[{w1}]) << 32)")
            elif ty == "int":
                call_args.append(f"int(ina.v[{w0}])")
            else:
                call_args.append(f"ina.v[{w0}]")
        call = f"fn{fid}({', '.join(call_args)})"
        if ty == "int64_t" or ty == "uint64_t":
            lines.append(f"  acc ^= uint({call} & {'int64_t(0xffffffff)' if ty == 'int64_t' else 'uint64_t(0xffffffff)'});")
            lines.append(f"  acc ^= uint(({call} >> {'32' if '64' in ty else '16'}) & {'int64_t(0xffffffff)' if ty == 'int64_t' else 'uint64_t(0xffffffff)'});")
        else:
            lines.append(f"  acc ^= uint({call});")
    lines += ["  o[i] = acc;", "}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sys.stdout.write(gen(seed))
