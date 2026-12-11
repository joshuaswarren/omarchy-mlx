#!/usr/bin/env python3
"""Float-op sequences of one NIR shader in an AGX_MESA_DEBUG=shaders dump.

usage: nir_ops.py DUMP START_LINE [DUMP2 START_LINE2]
Prints the fadd/fmul/ffma/fdiv/frcp/frsq ops of the NIR between START_LINE and the next shader, with SSA numbers
renamed in order of first appearance, so two compiles of one kernel compare line by line. With a second dump and
line, prints whether the two sequences match and the first difference. Exit 1 on a difference.
"""
import re
import sys

OP = re.compile(r"%(\d+) = (fadd|fmul|ffma|fdiv|frcp|frsq|fneg|fabs|fmax|fmin)\b(.*)")


def ops(path, start):
    lines = open(path, errors="replace").read().splitlines()[start - 1:]
    out, names = [], {}
    for i, line in enumerate(lines):
        if i > 0 and line.startswith("shader: MESA_SHADER_COMPUTE"):
            break
        m = OP.search(line)
        if not m:
            continue
        if re.match(r"^\s*\d+ = ", line):
            break

        def ren(mm):
            k = mm.group(1)
            names.setdefault(k, f"v{len(names)}")
            return names[k]

        body = re.sub(r"%(\d+)", ren, f"%{m.group(1)} = {m.group(2)}{m.group(3)}")
        body = re.sub(r"\s*//.*$", "", body)
        out.append(body.strip())
    return out


a = ops(sys.argv[1], int(sys.argv[2]))
if len(sys.argv) < 5:
    print("\n".join(a))
    sys.exit(0)
b = ops(sys.argv[3], int(sys.argv[4]))
print(f"ops: {len(a)} vs {len(b)}")
for i, (x, y) in enumerate(zip(a, b)):
    if x != y:
        print(f"first difference at op {i}:\n  {x}\n  {y}")
        sys.exit(1)
if len(a) != len(b):
    print("lengths differ")
    sys.exit(1)
print("same float ops")
