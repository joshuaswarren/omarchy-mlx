#!/usr/bin/env python3
"""Grid sizes of the kernels one Inkling-2-Mini decode token dispatches.

usage: grid_census.py COMPUTE_H

Runs decode_steady.py's trace child (MLX_OMARCHY_TRACE_DISPATCH=1, 8 warm tokens, 4 traced tokens) on the chat
prompt and prints, per kernel and grid, the dispatches per token and the workgroups per dispatch, largest total
workgroup count first. Kernel names come from the ComputeKernel enum in COMPUTE_H.
"""
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DISPATCH = re.compile(r"DISPATCH kernel=(\d+) count=\d+ gx=(\d+) gy=(\d+) gz=(\d+)")
COUNT = 4


def kernel_names(path):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    body = src[src.index("enum class ComputeKernel"):]
    body = body[body.index("{") + 1: body.index("};")]
    body = re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", body), flags=re.DOTALL)
    names, index = {}, 0
    for item in body.split(","):
        name, _, value = item.strip().partition("=")
        if not name.strip():
            continue
        if value.strip():
            index = int(value.strip(), 0)
        names[index] = name.strip()
        index += 1
    return names


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    names = kernel_names(sys.argv[1])
    sys.path.insert(0, HERE)
    import decode_steady

    tok = decode_steady.load(decode_steady.REPO, lazy=True)[1]
    ids = decode_steady.prompt_ids(tok, decode_steady.PROMPTS["chat"])
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
    r = subprocess.run([sys.executable, os.path.join(HERE, "decode_steady.py"), "--trace-child", "--warm", "8",
                        "--count", str(COUNT), "--ids", json.dumps(ids)],
                       env=env, capture_output=True, text=True, timeout=300, check=False)
    window = decode_steady.marked_window(r, "MARK-DECODE-START", "MARK-DECODE-END")
    grids = collections.Counter((int(k), int(x), int(y), int(z)) for k, x, y, z in DISPATCH.findall(window))
    rows = sorted(grids.items(), key=lambda kv: -(kv[1] * kv[0][1] * kv[0][2] * kv[0][3]))
    print("dispatches/token | workgroups/dispatch (gx x gy x gz) | workgroups/token | kernel")
    for (k, x, y, z), c in rows:
        print(f"{c / COUNT:6.1f} | {x * y * z:6d} ({x} x {y} x {z}) | {c / COUNT * x * y * z:9.0f} | {names.get(k, k)}")
    print(f"total {sum(grids.values()) / COUNT:.1f} dispatches per token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
