#!/usr/bin/env python3
"""Wall-clock comparison of the nvfp4 expert gather across values of one environment variable.

usage: [GQMM_KS=1,8] gqmm_arms.py NAME VALUE [VALUE ...]

Builds 16 synthetic nvfp4 experts on Inkling-2-Mini shapes (gate_up 2304 x 2304 and down 2304 x 1152, group 16,
per-expert global scale) and times chains of 64 dependent gathers in one eval for each k in GQMM_KS (default 1 and
8 experts; each gather's input is the first expert's output row of the previous one, cut to the input width). Arm
"off" leaves NAME unset; each other arm sets NAME=VALUE. The arm order rotates over 8 rounds after one warm round.
Prints the median microseconds per gather per arm, the ratio to "off", and whether each arm gives the same output
bits as "off".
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
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    name, values = sys.argv[1], sys.argv[2:]
    arms = ["off"] + values
    rng = np.random.default_rng(5)
    bad = 0
    for label, (rows, cols) in {"gate_up": (2304, 2304), "down": (2304, 1152)}.items():
        wq, sc, gs = experts(rows, cols, 3)
        x0 = mx.array(rng.standard_normal((1, 1, 1, 1, cols)).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x0)
        for k in [int(v) for v in os.environ.get("GQMM_KS", "1,8").split(",")]:
            lhs = mx.zeros((1, 1, k), dtype=mx.uint32)
            rhs = mx.array(rng.permutation(E)[:k].astype(np.uint32)).reshape(1, 1, k)
            times = {a: [] for a in arms}
            outs = {}
            for r in range(ROUNDS + 1):
                for a in arms[r % len(arms):] + arms[:r % len(arms)]:
                    if a == "off":
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = a
                    t0 = time.perf_counter()
                    y = chain(wq, sc, gs, lhs, rhs, x0)
                    mx.eval(y)
                    dt = time.perf_counter() - t0
                    if r > 0:
                        times[a].append(dt / CHAIN * 1e6)
                    outs[a] = np.array(y.astype(mx.float32))
            os.environ.pop(name, None)
            base = statistics.median(times["off"])
            parts = [f"off {base:.1f}"]
            for a in values:
                t = statistics.median(times[a])
                same = np.array_equal(outs["off"].view(np.uint32), outs[a].view(np.uint32))
                bad += 0 if same else 1
                parts.append(f"{a} {t:.1f} ({t / base:.4f}, same bits {same})")
            print(f"{label} k={k} us/gather: " + ", ".join(parts), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
