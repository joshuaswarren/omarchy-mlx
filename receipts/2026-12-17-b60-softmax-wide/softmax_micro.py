import time
import mlx.core as mx
x = (mx.random.normal((32 * 1024, 2032)) * 3).astype(mx.bfloat16)
mx.eval(x)
for i in range(6):
    t = time.perf_counter()
    y = mx.softmax(x, axis=-1)
    mx.eval(y)
    print(i, round((time.perf_counter() - t) * 1000, 2), "ms")
