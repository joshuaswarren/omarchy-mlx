#!/usr/bin/env python3
"""Retarget a bf16 NAX coopmat .spv to a float8 component type.

The lab glslc (<17) has no GL_EXT_shader_explicit_arithmetic_types_float8,
so nax_fp8/nax_e5m2 SPIR-V is produced by patching the bf16 module the same
way the committed nax_e5m2.spv was made: same instruction stream, the
OpTypeFloat component declaration retargeted to Float8E4M3EXT or
Float8E5M2EXT. coopMat element types reference that type id, so every
cooperative-matrix type follows automatically.

  mk-fp8-spv.py <in_bf16.spv> <out.spv> <e4m3|e5m2>

Transforms (operand numbers from SPIRV-Headers):
  OpCapability: drop {Float16=9, BFloat16TypeKHR=5116,
                      BFloat16CooperativeMatrixKHR=5118},
                add {Float8TypeEXT=4212, Float8CooperativeMatrixEXT=4213}
  OpExtension:  "SPV_KHR_bfloat16" -> "SPV_EXT_shader_float8"
  OpTypeFloat:  width 16 -> 8, encoding -> 4214 (e4m3) or 4215 (e5m2)
  OpDecorate:   ArrayStride literal 2 -> 1 (fp8 elements are 1 byte)
"""
import struct
import sys

DROP_CAPS = {9, 5116, 5118}
ADD_CAPS = (4212, 4213)
ENC = {"e4m3": 4214, "e5m2": 4215}


def lit_str(words):
    b = b"".join(struct.pack("<I", w) for w in words)
    return b.split(b"\0", 1)[0].decode()


def str_lit(s):
    b = s.encode() + b"\0"
    b += b"\0" * (-len(b) % 4)
    return list(struct.unpack(f"<{len(b)//4}I", b))


def main():
    inp, outp, enc = sys.argv[1], sys.argv[2], sys.argv[3]
    data = open(inp, "rb").read()
    w = list(struct.unpack(f"<{len(data)//4}I", data))
    assert w[0] == 0x07230203, "not a SPIR-V module"

    out = w[:5]
    caps_added = False
    i = 5
    while i < len(w):
        wc, op = w[i] >> 16, w[i] & 0xFFFF
        ins = w[i:i + wc]
        if op == 17:  # OpCapability
            if ins[1] in DROP_CAPS:
                if not caps_added:
                    for c in ADD_CAPS:
                        out += [2 << 16 | 17, c]
                    caps_added = True
                i += wc
                continue
        elif op == 10:  # OpExtension
            if lit_str(ins[1:]) == "SPV_KHR_bfloat16":
                ins = ins[:1] + str_lit("SPV_EXT_shader_float8")
                ins[0] = len(ins) << 16 | op
        elif op == 22 and ins[2] == 16:  # OpTypeFloat, width 16
            ins = [4 << 16 | 22, ins[1], 8, ENC[enc]]
        elif op == 71 and len(ins) == 4 and ins[2] == 6 and ins[3] == 2:
            ins = ins[:3] + [1]  # ArrayStride 2 -> 1
        elif op in (0,):
            raise SystemExit(f"bad instruction at word {i}")
        out += ins
        i += wc
    assert caps_added, "no bf16 capabilities found to retarget"
    open(outp, "wb").write(b"".join(struct.pack("<I", x) for x in out))
    print(f"{outp}: {len(w)} -> {len(out)} words ({enc})")


if __name__ == "__main__":
    main()
