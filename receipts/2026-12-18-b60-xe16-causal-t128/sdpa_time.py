import time

import mlx.core as mx

SHAPES = [
    (32, 8, 512, 512, 128),
    (32, 8, 1024, 1024, 128),
    (32, 8, 1024, 2048, 128),
    (32, 8, 1024, 4096, 128),
    (32, 8, 1024, 8192, 128),
]
for hq, hk, ql, kl, d in SHAPES:
    q = mx.random.normal((1, hq, ql, d)).astype(mx.bfloat16)
    k = mx.random.normal((1, hk, kl, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, hk, kl, d)).astype(mx.bfloat16)
    mx.eval(q, k, v)
    ts = []
    for i in range(120):
        t = time.perf_counter()
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5, mask="causal")
        mx.eval(o)
        ts.append((time.perf_counter() - t) * 1000)
    ts = sorted(ts[60:])
    print(f"q={ql} k={kl} median_ms={ts[len(ts) // 2]:.2f}")
