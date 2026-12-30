#!/usr/bin/env python3
"""Split-K decode attention, 16 query / 2 KV heads, width 256, bf16: time SPLIT_SHARE 1, 2, 4, 8 in one process.

usage: share_bench.py OUT.ndjson BLOCKS KEYS[,KEYS...]
Each block runs 1 S S 1 for every S in 1 2 4 8 (S = 1 is the null arm). A leg is one evaluation of a chain of CALLS
attention calls, where each output is the next query, as in decode. Outputs are compared byte for byte with share 1.
"""
import json
import os
import statistics
import sys
import time

import mlx.core as mx

HQ, HKV, D, CALLS, WARMUP = 16, 2, 256, 40, 3
SHARE = "MLX_OMARCHY_SDPA_SPLIT_SHARE"
os.environ["MLX_OMARCHY_SDPA_DECODE_SPLIT"] = "1"
out_path, blocks, key_counts = sys.argv[1], int(sys.argv[2]), [int(k) for k in sys.argv[3].split(",")]


def chain(share, q, ks, vs):
    os.environ[SHARE] = str(share)
    for k, v in zip(ks, vs):
        q = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)
    start = time.perf_counter()
    mx.eval(q)
    return (time.perf_counter() - start) / CALLS * 1e6, bytes(memoryview(q.astype(mx.float32)))


with open(out_path, "w") as out:
    def log(**row):
        line = json.dumps(row)
        print(line, flush=True)
        out.write(line + "\n")

    log(event="start", mlx=mx.__version__, gpu=mx.device_info(mx.gpu), calls=CALLS, blocks=blocks)
    for keys in key_counts:
        mx.random.seed(18301)
        ks = [mx.random.normal((1, HKV, keys, D), dtype=mx.bfloat16) for _ in range(CALLS)]
        vs = [mx.random.normal((1, HKV, keys, D), dtype=mx.bfloat16) for _ in range(CALLS)]
        q0 = mx.random.normal((1, HQ, 1, D), dtype=mx.bfloat16)
        mx.eval(ks, vs, q0)
        reference = chain(1, q0, ks, vs)[1]
        for share in (1, 2, 4, 8):
            for _ in range(WARMUP):
                chain(share, q0, ks, vs)
        ratios = {share: [] for share in (1, 2, 4, 8)}
        times = {share: [] for share in (1, 2, 4, 8)}
        for block in range(blocks):
            for share in (1, 2, 4, 8):
                legs = [chain(arm, q0, ks, vs) for arm in (1, share, share, 1)]
                assert all(bits == reference for _, bits in legs), f"bits differ: keys {keys} share {share}"
                a, b = legs[0][0] + legs[3][0], legs[1][0] + legs[2][0]
                ratios[share].append(a / b)
                times[share].append(b / 2)
                log(event="block", keys=keys, block=block, share=share, legs_us=[round(us, 2) for us, _ in legs])
        for share in (1, 2, 4, 8):
            log(event="summary", keys=keys, share=share, median_us=round(statistics.median(times[share]), 2),
                speedup=round(statistics.median(ratios[share]), 4), worst=round(min(ratios[share]), 4),
                best=round(max(ratios[share]), 4), bits="identical")
        del ks, vs
    log(event="done")
