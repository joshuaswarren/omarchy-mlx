# Per-layer bf16 dequantize time (Qwen3-8B projection shapes, q/k/v/o/gate/up/
# down) with the scalar and the vectorized kernel, plus a bit-equality check.
# MLX_OMARCHY_DEQUANT_VEC is read at dispatch time, so both arms run in one
# process on the same weights.
import os, time
import mlx.core as mx

SHAPES = [(4096, 4096, 2), (4096, 12288, 2), (12288, 4096, 1), (4096, 1024, 2)]

def timed(f, n=20):
    for _ in range(3):
        mx.eval(f())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    mx.synchronize()
    return (time.perf_counter() - t0) / n * 1e3

mx.random.seed(3)
weights = []
for k, n, mult in SHAPES:
    w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    wq, s, b = mx.quantize(w, group_size=64, bits=4)
    mx.eval(wq, s, b)
    weights.append((wq, s, b, mult))

def deq(wq, s, b):
    return mx.dequantize(wq, s, b, group_size=64, bits=4)

for rep in range(2):
    for arm in ("0", "1"):
        os.environ["MLX_OMARCHY_DEQUANT_VEC"] = arm
        ms = sum(timed(lambda: deq(wq, s, b)) * m for wq, s, b, m in weights)
        print(f"rep={rep} DEQUANT_VEC={arm} layer={ms:.2f}ms")

equal = True
for wq, s, b, _ in weights:
    os.environ["MLX_OMARCHY_DEQUANT_VEC"] = "0"
    y0 = deq(wq, s, b).view(mx.uint16)
    mx.eval(y0)
    os.environ["MLX_OMARCHY_DEQUANT_VEC"] = "1"
    y1 = deq(wq, s, b).view(mx.uint16)
    mx.eval(y1)
    equal = equal and mx.array_equal(y0, y1).item()
print(f"bit_equal={equal}")
