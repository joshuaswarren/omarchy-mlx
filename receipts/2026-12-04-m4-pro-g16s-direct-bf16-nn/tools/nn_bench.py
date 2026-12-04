# Dense bfloat16 NN (a @ b) benchmark for M4 Pro (G16S) direct cooperative-matrix variants.
# Compares MLX_OMARCHY_DIRECT_MATMUL=0 (MatmulDirectBF16Nn) against unset (MatmulDirectBF16NnK6S8).
import os
import time
import mlx.core as mx


def bench(fn, warmup=3, reps=10):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


shapes = [
    (4096, 1024, 2),
    (4096, 4096, 2),
    (4096, 12288, 2),
    (12288, 4096, 1),
]
rows_list = [int(x) for x in os.environ.get("ROWS", "512,768,1023,2048").split(",")]

for M in rows_list:
    mats = []
    for K, N, mult in shapes:
        a = (mx.random.normal((M, K)) * 0.05).astype(mx.bfloat16)
        b = (mx.random.normal((K, N)) * 0.05).astype(mx.bfloat16)
        mx.eval(a, b)
        mats.append((K, N, mult, a, b))
    for pass_idx, arm in enumerate(["0", "1", "1", "0"]):
        os.environ["MLX_OMARCHY_DIRECT_MATMUL"] = arm
        tot = 0.0
        per = []
        refs = []
        for K, N, mult, a, b in mats:
            ms = bench(lambda a=a, b=b: a @ b, reps=10 if M <= 1024 else 6)
            per.append(f"{ms:.2f}")
            tot += ms * mult
            if pass_idx in (0, 1):
                out = a @ b
                mx.eval(out)
                refs.append(out)
        if pass_idx == 0:
            base_refs = refs
            eq_str = ""
        elif pass_idx == 1:
            eq = all(bool(mx.array_equal(r, br)) for r, br in zip(refs, base_refs))
            eq_str = f" bit_equal={eq}"
        else:
            eq_str = ""
        label = "base" if arm == "0" else "k6s8"
        print(f"M={M:4d} arm={label:4s} layer={tot:6.2f}ms per=[{' '.join(per)}]{eq_str}", flush=True)
