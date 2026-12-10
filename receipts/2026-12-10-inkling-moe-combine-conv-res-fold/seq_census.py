#!/usr/bin/env python3
"""Dispatch order of one Inkling-2-Mini decode token.

usage: seq_census.py COMPUTE_H

Runs decode_steady.py's trace child (MLX_OMARCHY_TRACE_DISPATCH=1, 8 warm tokens, 2 traced tokens) on the chat
prompt. Prints the first traced token's dispatches in order (kernel name and grid), then the adjacent kernel pairs
of that token by count. Kernel names come from the ComputeKernel enum in COMPUTE_H.
"""
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DISPATCH = re.compile(r"DISPATCH kernel=(\d+) count=\d+ gx=(\d+) gy=(\d+) gz=(\d+)")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    sys.path.insert(0, HERE)
    import decode_steady
    from grid_census import kernel_names

    names = kernel_names(sys.argv[1])
    tok = decode_steady.load(decode_steady.REPO, lazy=True)[1]
    ids = decode_steady.prompt_ids(tok, decode_steady.PROMPTS["chat"])
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
    r = subprocess.run([sys.executable, os.path.join(HERE, "decode_steady.py"), "--trace-child", "--warm", "8",
                        "--count", "2", "--ids", json.dumps(ids)],
                       env=env, capture_output=True, text=True, timeout=300, check=False)
    window = decode_steady.marked_window(r, "MARK-DECODE-START", "MARK-DECODE-END")
    seq = [(int(k), int(x) * int(y) * int(z)) for k, x, y, z in DISPATCH.findall(window)]
    per_token = len(seq) // 2
    first = seq[:per_token]
    for i, (k, wgs) in enumerate(first):
        print(f"{i:5d} {wgs:6d} {names.get(k, k)}")
    pairs = collections.Counter((names.get(a[0], a[0]), names.get(b[0], b[0])) for a, b in zip(first, first[1:]))
    print("== adjacent pairs")
    for (a, b), c in pairs.most_common(40):
        print(f"{c:5d} {a} -> {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
