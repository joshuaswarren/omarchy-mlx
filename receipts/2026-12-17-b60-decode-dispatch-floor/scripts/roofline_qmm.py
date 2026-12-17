"""B60 decode roofline: achievable read bandwidth vs quantized_matmul (M=1, 4-bit, g64).

Distinct weight copies are cycled so the working set far exceeds cache; many
independent ops are queued per eval so per-eval overhead is amortised.
"""
import statistics
import sys
import time

import mlx.core as mx

GROUP, BITS = 64, 4
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def timed(fn, reps=REPS):
    fn()  # warm (pipeline compile)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts)


def dev():
    print("device:", mx.device_info().get("device_name", mx.device_info()))


def bw_probe():
    # 1 GiB bf16 read-mostly probes
    n = (1 << 30) // 4
    a = mx.random.randint(0, 2**31 - 1, (n,), dtype=mx.uint32)  # incompressible
    mx.eval(a)
    for name, fn, rd, wr in (
        ("sum u32", lambda: mx.eval(mx.sum(a)), 1 << 30, 0),
        ("max u32", lambda: mx.eval(mx.max(a)), 1 << 30, 0),
        ("copy(a+1)", lambda: mx.eval(a + 1), 1 << 30, 1 << 30),
    ):
        med, best = timed(fn)
        print(f"probe {name:10s} median {rd + wr:>12d}B/{med*1e3:7.2f}ms = "
              f"{(rd + wr) / med / 1e9:6.1f} GB/s  (best {(rd + wr) / best / 1e9:6.1f})")


def qmm_case(label, K, N, total_bytes=1_600_000_000):
    wq = mx.random.randint(0, 2**31 - 1, (N, K // 8), dtype=mx.uint32)
    sc = (mx.random.uniform(shape=(N, K // GROUP)) * 0.02).astype(mx.bfloat16)
    bi = (mx.random.uniform(shape=(N, K // GROUP)) * 0.02).astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    per = wq.nbytes + sc.nbytes + bi.nbytes
    copies = max(8, total_bytes // per)
    ws = [(wq + 0, sc + 0, bi + 0) for _ in range(copies)]
    mx.eval([t for tup in ws for t in tup])
    x = mx.random.normal((1, K)).astype(mx.bfloat16)
    mx.eval(x)

    def run():
        outs = [mx.quantized_matmul(x, a, b, c, transpose=True,
                                    group_size=GROUP, bits=BITS)
                for (a, b, c) in ws]
        mx.eval(outs)

    med, best = timed(run)
    t_op = med / copies
    gbs = per / t_op / 1e9
    print(f"qmm {label:14s} K={K:6d} N={N:6d} bytes/op={per/1e6:8.1f}MB "
          f"copies={copies:4d} {t_op*1e6:8.1f}us/op = {gbs:6.1f} GB/s "
          f"(best {per / (best / copies) / 1e9:6.1f})")


if __name__ == "__main__":
    dev()
    bw_probe()
    for label, K, N in (
        ("mlp gate/up", 4096, 12288),
        ("mlp down", 12288, 4096),
        ("attn out/o", 4096, 4096),
        ("gdn qkv", 4096, 8192),
        ("kv proj", 4096, 1024),
        ("lm_head", 4096, 248320),
    ):
        qmm_case(label, K, N)
