import os, time, mlx.core as mx
mx.random.seed(1)
for L in [int(x) for x in os.environ.get("LS", "512,1023,2047,2048,4095,4096,8192").split(",")]:
    q = mx.random.normal((1, 32, L, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 8, L, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 8, L, 128)).astype(mx.bfloat16)
    sc = 128**-0.5
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal").astype(mx.float32)
    qf = q.astype(mx.float32)
    kf = mx.repeat(k.astype(mx.float32), 4, axis=1)
    vf = mx.repeat(v.astype(mx.float32), 4, axis=1)
    errs = []
    if L <= 4096:
        for h0 in range(0, 32, 8):
            s = (qf[:, h0:h0+8] @ kf[:, h0:h0+8].transpose(0, 1, 3, 2)) * sc
            m = mx.triu(mx.full((L, L), -mx.inf), k=1)
            p = mx.softmax(s + m, axis=-1)
            ref = p @ vf[:, h0:h0+8]
            d = mx.abs(o[:, h0:h0+8] - ref)
            errs.append((d.max().item(), d.mean().item()))
    f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal")
    for _ in range(3):
        mx.eval(f())
    mx.synchronize()
    reps = 10 if L <= 4096 else 5
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(f())
    mx.synchronize()
    ms = (time.perf_counter() - t0) / reps * 1e3
    me = f"{max(e[0] for e in errs):.3e}" if errs else "-"
    ae = f"{sum(e[1] for e in errs)/len(errs):.3e}" if errs else "-"
    print(f"L={L} max_err={me} mean_err={ae} ms={ms:.2f} TF={4*L*L*128*32/2/ms/1e9:.2f}", flush=True)
