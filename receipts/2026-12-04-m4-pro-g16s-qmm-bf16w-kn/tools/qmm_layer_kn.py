# Layer-sum Q4 quantized_matmul benchmark comparing [N, K] two-pass, one-pass fused,
# and [K, N] two-pass (DequantQ4BF16T + NN dense) across Qwen3-8B projection shapes.
import os
import time
import mlx.core as mx


def bench(fn, warmup=2, reps=8):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


shapes = [
    (4096, 4096, 2),
    (4096, 12288, 2),
    (12288, 4096, 1),
    (4096, 1024, 2),
]
rows_list = [
    int(x)
    for x in os.environ.get("ROWS", "512,576,768,1023,1152,1280,1408,1536,2048").split(",")
]

qws = []
for K, N, mult in shapes:
    w = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    qws.append((K, N, mult, wq, sc, bi))

for M in rows_list:
    xs = []
    for K, N, mult, wq, sc, bi in qws:
        x = mx.random.normal((M, K)).astype(mx.bfloat16)
        mx.eval(x)
        xs.append(x)
    out = {}
    for arm, env in [
        ("nk", {"MLX_OMARCHY_QMM_BF16W_KN": "0", "MLX_OMARCHY_QMM_FUSED_Q4": "0"}),
        ("fused", {"MLX_OMARCHY_QMM_BF16W_KN": "0", "MLX_OMARCHY_QMM_FUSED_Q4": "1"}),
        ("kn", {"MLX_OMARCHY_QMM_BF16W_KN": "1", "MLX_OMARCHY_QMM_FUSED_Q4": "0"}),
    ]:
        for k_env, v_env in env.items():
            os.environ[k_env] = v_env
        tot = sum(
            bench(
                lambda x=x, wq=wq, sc=sc, bi=bi: mx.quantized_matmul(
                    x, wq, sc, bi, transpose=True, group_size=64, bits=4
                ),
                reps=8 if M <= 1408 else 6,
            )
            * mult
            for x, (K, N, mult, wq, sc, bi) in zip(xs, qws)
        )
        out[arm] = tot
    print(f"M={M:4d} nk={out['nk']:6.2f} fused={out['fused']:6.2f} kn={out['kn']:6.2f} ms", flush=True)
