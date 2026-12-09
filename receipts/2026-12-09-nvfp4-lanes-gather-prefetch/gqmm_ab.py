#!/usr/bin/env python3
"""Wall-clock A/B of the nvfp4 expert gather with an environment variable off and on.

Builds 16 synthetic nvfp4 experts on Inkling-2-Mini shapes (gate_up 2304 x 2304 and down 2304 x 1152, group 16,
per-expert global scale) and times chains of 64 dependent gathers in one eval for k = 1 and 8 experts (each gather's
input is the first expert's output row of the previous one, cut to the input width). Arms alternate in each of 8
rounds; prints the median microseconds per gather and the ratio on/off, and checks that both arms give the same
output bits.
"""
import os
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

E = 16
CHAIN = 64
ROUNDS = 8


def experts(rows, cols, seed):
    rng = np.random.default_rng(seed)
    w = mx.array((rng.standard_normal((E, rows, cols)) * 0.02).astype(np.float32))
    gs = mx.max(mx.abs(w), axis=(-2, -1)).astype(mx.float32)
    qs = [mx.quantize(w[e], 16, 4, mode="nvfp4", global_scale=gs[e]) for e in range(E)]
    wq = mx.stack([q[0] for q in qs])
    sc = mx.stack([q[1] for q in qs])
    mx.eval(wq, sc, gs)
    return wq, sc, gs


def chain(wq, sc, gs, lhs, rhs, x0):
    cols = x0.shape[-1]
    x = x0
    for _ in range(CHAIN):
        out = mx.gather_qmm(x, wq, sc, None, lhs_indices=lhs, rhs_indices=rhs, transpose=True, group_size=16,
                            bits=4, mode="nvfp4", global_scale=gs)
        x = out[:, :, 0:1, :, :cols]
    return x


def main():
    flag = sys.argv[1]
    rng = np.random.default_rng(5)
    for name, (rows, cols) in {"gate_up": (2304, 2304), "down": (2304, 1152)}.items():
        wq, sc, gs = experts(rows, cols, 3)
        x0 = mx.array(rng.standard_normal((1, 1, 1, 1, cols)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x0)
        for k in (1, 8):
            lhs = mx.zeros((1, 1, k), dtype=mx.uint32)
            rhs = mx.array(rng.permutation(E)[:k].astype(np.uint32)).reshape(1, 1, k)
            times = {"off": [], "on": []}
            outs = {}
            for r in range(ROUNDS + 1):
                for arm in (("off", "on") if r % 2 == 0 else ("on", "off")):
                    if arm == "on":
                        os.environ[flag] = "1"
                    else:
                        os.environ.pop(flag, None)
                    t0 = time.perf_counter()
                    y = chain(wq, sc, gs, lhs, rhs, x0)
                    mx.eval(y)
                    dt = time.perf_counter() - t0
                    if r > 0:
                        times[arm].append(dt / CHAIN * 1e6)
                    outs[arm] = np.array(y.astype(mx.float32))
            os.environ.pop(flag, None)
            off, on = statistics.median(times["off"]), statistics.median(times["on"])
            same = np.array_equal(outs["off"].view(np.uint32), outs["on"].view(np.uint32))
            print(f"{name} k={k}: off {off:.1f} us/gather, on {on:.1f} us/gather, on/off {on / off:.4f}, "
                  f"same bits {same}", flush=True)


if __name__ == "__main__":
    main()
