"""Per-dispatch floors on the B60: tiny qmm shapes and a trivial elementwise op.

If a near-empty qmm costs ~the fitted 29us intercept, the floor is dispatch +
barrier overhead (not fixable inside the kernel). If it is much lower, the
intercept is kernel ramp/tail (fixable by structure).
"""
import statistics
import time

import mlx.core as mx

GROUP, BITS = 64, 4


def timed(fn, reps=9):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def qmm_floor(K, N, count=512):
    wq = mx.random.randint(0, 2**31 - 1, (N, K // 8), dtype=mx.uint32)
    sc = (mx.random.uniform(shape=(N, K // GROUP)) * 0.02).astype(mx.bfloat16)
    bi = (mx.random.uniform(shape=(N, K // GROUP)) * 0.02).astype(mx.bfloat16)
    x = mx.random.normal((1, K)).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, x)
    per = wq.nbytes + sc.nbytes + bi.nbytes

    def run():
        mx.eval([mx.quantized_matmul(x, wq, sc, bi, transpose=True,
                                     group_size=GROUP, bits=BITS)
                 for _ in range(count)])

    t = timed(run) / count
    print(f"qmm floor K={K:6d} N={N:6d} {per/1e6:8.3f}MB  {t*1e6:7.2f}us/op "
          f"(ideal@431GB/s {per/431e9*1e6:6.2f}us)")


def eltwise_floor(count=512):
    a = mx.random.normal((1024,)).astype(mx.bfloat16)
    mx.eval(a)

    def run():
        mx.eval([a + 1 for _ in range(count)])

    t = timed(run) / count
    print(f"eltwise add 1K elems            {t*1e6:7.2f}us/op")


def chained(K, N, depth=64):
    """Dependent chain (real decode is dependent): y = qmm(y) needs K==N."""
    assert K == N
    wq = mx.random.randint(0, 2**31 - 1, (N, K // 8), dtype=mx.uint32)
    sc = (mx.random.uniform(shape=(N, K // GROUP)) * 1e-4).astype(mx.bfloat16)
    bi = mx.zeros((N, K // GROUP), dtype=mx.bfloat16)
    x = mx.random.normal((1, K)).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, x)
    per = wq.nbytes + sc.nbytes + bi.nbytes

    def run():
        y = x
        for _ in range(depth):
            y = mx.quantized_matmul(y, wq, sc, bi, transpose=True,
                                    group_size=GROUP, bits=BITS)
        mx.eval(y)

    t = timed(run) / depth
    print(f"DEPENDENT chain K=N={K:5d} {per/1e6:8.3f}MB {t*1e6:7.2f}us/op "
          f"(ideal@431GB/s {per/431e9*1e6:6.2f}us)")


if __name__ == "__main__":
    print("device:", mx.device_info().get("device_name"))
    eltwise_floor()
    for K, N in ((4096, 64), (4096, 256), (4096, 1024), (4096, 4096)):
        qmm_floor(K, N)
    chained(4096, 4096)
