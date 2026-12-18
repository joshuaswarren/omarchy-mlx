import mlx.core as mx

a = mx.random.normal((256, 256)).astype(mx.bfloat16)
b = mx.random.normal((256, 256)).astype(mx.bfloat16)
mx.eval(a @ b)
