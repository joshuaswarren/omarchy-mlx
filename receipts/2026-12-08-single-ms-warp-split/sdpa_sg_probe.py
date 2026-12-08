#!/usr/bin/env python3
"""wFK: decode SDPA probe for the single-ms and split-ms kernels.

For fixed seeded Inkling-shaped inputs (24 query heads, 8 KV heads, head dim
128, bf16, additive bf16 mask and sinks, one query row), print per key count
the sha256 of the output, the median op latency over 300 synchronous evals,
and the kernel ids one call dispatches (MLX_OMARCHY_TRACE_DISPATCH in a child
process). Two builds that print the same hashes compute the same bits.
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

H, KVH, D = 24, 8, 128
K_LENS = (40, 128, 200, 256, 300, 1024)
DISPATCH = re.compile(r"DISPATCH kernel=(\d+) count=\d+")


def inputs(k_len):
    rng = np.random.default_rng(20261208 + k_len)

    def bf16(shape, scale=1.0):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16)

    arrs = (bf16((1, H, 1, D)), bf16((1, KVH, k_len, D)), bf16((1, KVH, k_len, D)),
            bf16((1, H, 1, k_len), 2.0), bf16((H,)))
    mx.eval(*arrs)
    return arrs


def attend(q, k, v, mask, sinks):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=mask, sinks=sinks)


def child():
    for k_len in K_LENS:
        arrs = inputs(k_len)
        print(f"MARK-START {k_len}", file=sys.stderr, flush=True)
        mx.eval(attend(*arrs))
        print(f"MARK-END {k_len}", file=sys.stderr, flush=True)


def kernels_per_case():
    env = dict(os.environ, MLX_OMARCHY_TRACE_DISPATCH="1")
    r = subprocess.run([sys.executable, __file__, "--child"], env=env, capture_output=True,
                       text=True, timeout=600, check=False)
    if r.returncode != 0:
        sys.exit(f"trace child failed: rc={r.returncode}\n{r.stderr[-800:]}")
    out = {}
    for k_len in K_LENS:
        i = r.stderr.find(f"MARK-START {k_len}\n")
        j = r.stderr.find(f"MARK-END {k_len}\n")
        if i < 0 or j < i:
            sys.exit(f"trace child wrote no window for k_len={k_len}")
        out[k_len] = [int(m.group(1)) for m in DISPATCH.finditer(r.stderr[i:j])]
    return out


def main():
    if sys.argv[1:] == ["--child"]:
        child()
        return
    kernels = kernels_per_case()
    rows = {}
    for k_len in K_LENS:
        arrs = inputs(k_len)
        out = attend(*arrs)
        mx.eval(out)
        sha = hashlib.sha256(np.array(out.astype(mx.float32)).tobytes()).hexdigest()[:16]
        for _ in range(20):
            mx.eval(attend(*arrs))
        times = []
        for _ in range(300):
            t0 = time.perf_counter()
            mx.eval(attend(*arrs))
            times.append((time.perf_counter() - t0) * 1e6)
        q = statistics.quantiles(times, n=10)
        rows[k_len] = {"sha": sha, "median_us": round(statistics.median(times), 1),
                       "p10_us": round(q[0], 1), "p90_us": round(q[-1], 1), "kernels": kernels[k_len]}
        print(f"k_len={k_len} sha={sha} median_us={rows[k_len]['median_us']} "
              f"p10_us={rows[k_len]['p10_us']} p90_us={rows[k_len]['p90_us']} kernels={kernels[k_len]}",
              flush=True)
    print("JSON " + json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    main()
