import mlx.core as mx

print("device:", mx.default_device(), flush=True)
info = getattr(mx, "device_info", None)
if info:
    d = info()
    print("device_name:", d.get("device_name") or d.get("architecture"), flush=True)
mx.random.seed(1)
a = mx.random.normal((64, 256))
b = mx.random.normal((256, 128))
g = a @ b
mx.eval(g)
print("matmul finite:", bool(mx.all(mx.isfinite(g)).item()), "shape:", tuple(g.shape), flush=True)
print("REOPEN_OK", flush=True)
