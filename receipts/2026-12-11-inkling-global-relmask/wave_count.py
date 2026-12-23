#!/usr/bin/env python3
"""Waves, recorded nodes and dispatches per Inkling-2-Mini decode token, from MLX_OMARCHY_WAVE_DIAG.

usage: wave_count.py [--tokens N] [--kernel ID]...

Runs decode_steady.py's trace child (8 warm tokens, N traced tokens, chat prompt) with MLX_OMARCHY_WAVE_DIAG=1 and
MLX_OMARCHY_TRACE_DISPATCH=1, and prints one JSON line: per decode token the flushes, the nodes and waves summed over
those flushes, the dispatches, and the dispatches of each kernel id given with --kernel.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = re.compile(r"^\[wave-diag\] nodes=(\d+) waves=(\d+) ", re.MULTILINE)
DISPATCH = re.compile(r"DISPATCH kernel=(\d+) ")


def main():
    tokens, kernels = 16, []
    args = sys.argv[1:]
    while args:
        if len(args) < 2:
            sys.exit(__doc__)
        flag, val, args = args[0], args[1], args[2:]
        if flag == "--tokens":
            tokens = int(val)
        elif flag == "--kernel":
            kernels.append(int(val))
        else:
            sys.exit(f"unknown flag {flag}")
    sys.path.insert(0, HERE)
    import decode_steady

    tok = decode_steady.load(decode_steady.REPO, lazy=True)[1]
    ids = decode_steady.prompt_ids(tok, decode_steady.PROMPTS["chat"])
    env = dict(os.environ, MLX_OMARCHY_WAVE_DIAG="1", MLX_OMARCHY_TRACE_DISPATCH="1")
    r = subprocess.run([sys.executable, os.path.join(HERE, "decode_steady.py"), "--trace-child", "--warm", "8",
                        "--count", str(tokens), "--ids", json.dumps(ids)],
                       env=env, capture_output=True, text=True, timeout=600, check=False)
    window = decode_steady.marked_window(r, "MARK-DECODE-START", "MARK-DECODE-END")
    diag = [(int(n), int(w)) for n, w in DIAG.findall(window)]
    if not diag:
        sys.exit("no [wave-diag] lines between the decode markers")
    ks = [int(k) for k in DISPATCH.findall(window)]
    out = {"tokens": tokens, "flushes": len(diag) / tokens, "nodes": sum(n for n, _ in diag) / tokens,
           "waves": sum(w for _, w in diag) / tokens, "dispatches": len(ks) / tokens}
    for k in kernels:
        out[f"kernel_{k}"] = ks.count(k) / tokens
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
