#!/usr/bin/env python3
"""Kernels that the Wave 8B batch calls and their N == 1 calls dispatch.

usage: mg_trace.py COMPUTE_H

Runs a child with MLX_OMARCHY_TRACE_DISPATCH=1 and the batch selectors unset. For each case of
tests/test_wave8b_mg_router_batch8.py the child evaluates the batch call and the first token's N == 1 call between
stderr markers (inputs are evaluated first). Prints the kernels of each call, named from the ComputeKernel enum in
COMPUTE_H.
"""
import collections
import os
import re
import subprocess
import sys

DISPATCH = re.compile(r"DISPATCH kernel=(\d+) ")
MARK = re.compile(r"^MARK-(BEGIN|END) (\S+)$", re.MULTILINE)
SELECTORS = ("MLX_OMARCHY_MG_POST_BATCH", "MLX_OMARCHY_MG_PREDOWN", "MLX_OMARCHY_MOE_ROUTER_BATCH")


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


def child():
    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(2026)

    def traced(label, fn, *inputs):
        mx.eval(*inputs)
        print(f"MARK-BEGIN {label}", file=sys.stderr, flush=True)
        out = fn(*inputs)
        mx.eval(out)
        print(f"MARK-END {label}", file=sys.stderr, flush=True)

    def gate_inputs(n, d, strided, a, b):
        if strided:
            h = mx.array(rng.standard_normal((1, n, 3, d)).astype(np.float32))[..., a, :]
            m = mx.array(rng.standard_normal((1, n, 3, d)).astype(np.float32))[..., b, :]
        else:
            h = mx.array(rng.standard_normal((1, n, d)).astype(np.float32))
            m = mx.array(rng.standard_normal((1, n, d)).astype(np.float32))
        return h, m

    post = mx.fast.inkling_message_gate_post
    for name, n, d, r, strided in [("post_N2_2304", 2, 2304, 64, False), ("post_N5_2304", 5, 2304, 64, True),
                                   ("post_N6_2304", 6, 2304, 64, False), ("post_N7_unaligned", 7, 259, 67, True),
                                   ("post_N8_2304", 8, 2304, 64, True)]:
        st = mx.array(rng.standard_normal((1, n, r)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        wf = mx.array(rng.standard_normal((d, r)).astype(np.float32) * 0.1)
        wm = mx.array(rng.standard_normal((d, r)).astype(np.float32) * 0.1)
        h, m = gate_inputs(n, d, strided, 1, 2)
        traced(f"{name}:batch", post, st, wf, wm, h, m)
        traced(f"{name}:single", post, st[:, 0:1], wf, wm, h[:, 0:1], m[:, 0:1])

    pre = mx.fast.inkling_message_gate_pre_down
    for name, n, d, r, strided in [("pre_N2_2304", 2, 2304, 64, False), ("pre_N5_2304", 5, 2304, 64, True),
                                   ("pre_N7_unaligned", 7, 259, 64, True), ("pre_N8_2304", 8, 2304, 64, False)]:
        h, m = gate_inputs(n, d, strided, 0, 1)
        w = mx.array(rng.standard_normal((r, 2 * d)).astype(np.float32) * 0.05).astype(mx.bfloat16)
        traced(f"{name}:batch", lambda a, b, c: pre(a, b, c, 1e-6), h, m, w)
        traced(f"{name}:single", lambda a, b, c: pre(a, b, c, 1e-6), h[:, 0:1], m[:, 0:1], w)

    router = mx.fast.inkling_moe_router
    for name, n, e, d in [("rtr_N2_128", 2, 128, 2304), ("rtr_N5_128", 5, 128, 2304),
                          ("rtr_N7_unaligned", 7, 67, 259), ("rtr_N8_128", 8, 128, 2304)]:
        x = mx.array(rng.standard_normal((1, n, d)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        w = mx.array(rng.standard_normal((e, d)).astype(np.float32) * 0.05)
        bias = mx.array(rng.standard_normal((e,)).astype(np.float32) * 0.05)
        traced(f"{name}:batch", lambda a, b, c: router(a, b, c, 8, 8.0), x, w, bias)
        traced(f"{name}:single", lambda a, b, c: router(a, b, c, 8, 8.0), x[:, 0:1], w, bias)


def main():
    if sys.argv[1:] == ["--child"]:
        child()
        return 0
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    names = kernel_names(sys.argv[1])
    env = {k: v for k, v in os.environ.items() if k not in SELECTORS}
    env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
    r = subprocess.run([sys.executable, __file__, "--child"], env=env, capture_output=True, text=True, timeout=300,
                       check=False)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        return 1
    marks = list(MARK.finditer(r.stderr))
    if not marks or len(marks) % 2:
        print("unpaired markers")
        return 1
    for begin, end in zip(marks[::2], marks[1::2]):
        if begin.group(1) != "BEGIN" or end.group(1) != "END" or begin.group(2) != end.group(2):
            print(f"bad marker pair {begin.group(0)} {end.group(0)}")
            return 1
        ids = collections.Counter(int(k) for k in DISPATCH.findall(r.stderr[begin.end():end.start()]))
        kernels = ", ".join(f"{names.get(k, k)} x{c}" for k, c in sorted(ids.items()))
        print(f"{begin.group(2)}: {kernels or 'no dispatch'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
