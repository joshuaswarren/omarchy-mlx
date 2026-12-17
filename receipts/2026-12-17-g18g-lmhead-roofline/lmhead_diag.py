#!/usr/bin/env python3
"""Why does the lm_head GEMV plateau at ~60 GB/s on G18G?

Three measurements with the default kernel route, one JSON line each:
  nsweep : M=1 affine-q4 g64 GEMV at K=4096 for several N (GB/s vs N)
  split  : the N=151936 head as 8 GEMV calls on contiguous row slices
  read   : a plain sum over a uint32 buffer of the head's size and of 50 MB
"""
import json
import statistics
import time

import mlx.core as mx

K, G = 4096, 64


def quantized_head(n, seed):
    mx.random.seed(seed)
    rows = 18992
    parts = []
    for start in range(0, n, rows):
        r = min(rows, n - start)
        q = mx.quantize((mx.random.normal((r, K)) * 0.02).astype(mx.bfloat16), group_size=G, bits=4)
        mx.eval(*q)
        parts.append(q)
    w, s, b = (mx.concatenate([p[i] for p in parts], axis=0) for i in range(3))
    mx.eval(w, s, b)
    return w, s, b


def timed(fn, iters=60, warmup=10):
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        mx.eval(fn())
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), min(ts)


def emit(kind, label, nbytes, med, mn, **extra):
    print(json.dumps({"kind": kind, "label": label, "bytes": nbytes, "median_ms": round(med, 4),
                      "min_ms": round(mn, 4), "gbps_median": round(nbytes / med / 1e6, 2), **extra}), flush=True)


def main():
    x = (mx.random.normal((1, K)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    for n in (12288, 24576, 49152, 98304, 151936):
        w, s, b = quantized_head(n, 7)
        f = lambda: mx.quantized_matmul(x, w, s, b, transpose=True, group_size=G, bits=4)
        med, mn = timed(f)
        emit("nsweep", f"N={n}", w.nbytes + s.nbytes + b.nbytes, med, mn)
        if n == 151936:
            nb = w.nbytes + s.nbytes + b.nbytes
            step = n // 8
            sl = [(w[i:i + step], s[i:i + step], b[i:i + step]) for i in range(0, n, step)]
            g = lambda: [mx.quantized_matmul(x, ww, ss, bb, transpose=True, group_size=G, bits=4) for ww, ss, bb in sl]
            med, mn = timed(g)
            emit("split", "8x18992", nb, med, mn)
        del w, s, b
    for mb in (350, 50):
        n_words = mb * 1024 * 1024 // 4
        a = mx.random.randint(0, 1 << 20, (n_words,), dtype=mx.uint32)
        mx.eval(a)
        med, mn = timed(lambda: mx.sum(a))
        emit("read", f"sum_u32_{mb}MB", a.nbytes, med, mn)
        del a


if __name__ == "__main__":
    main()
