import sys, time
import mlx.core as mx
from mlx_lm import load

model, tok = load(sys.argv[1])
layer = model.model.layers[0]
sa, mlp = layer.self_attn, layer.mlp

def bench(fn, n=30):
    fn()  # warm
    t0 = time.perf_counter()
    for _ in range(n):
        out = fn()
        mx.eval(out)
    return (time.perf_counter() - t0) / n * 1000

x = mx.zeros((1, 1, 2560))
xo = mx.zeros((1, 1, 4096))
xd = mx.zeros((1, 1, 9728))

results = {}
results["q_proj 2560->4096"] = bench(lambda: sa.q_proj(x))
results["k_proj 2560->1024"] = bench(lambda: sa.k_proj(x))
results["v_proj 2560->1024"] = bench(lambda: sa.v_proj(x))
results["o_proj 4096->2560"] = bench(lambda: sa.o_proj(xo))
results["gate_proj 2560->9728"] = bench(lambda: mlp.gate_proj(x))
results["up_proj 2560->9728"] = bench(lambda: mlp.up_proj(x))
results["down_proj 9728->2560"] = bench(lambda: mlp.down_proj(xd))
# norms
results["ln_pair"] = bench(lambda: layer.input_layernorm(x))

for k, v in sorted(results.items(), key=lambda kv: -kv[1]):
    print(f"{k}: {v:.3f} ms")
per_layer = (results["q_proj 2560->4096"] + results["k_proj 2560->1024"] +
             results["v_proj 2560->1024"] + results["o_proj 4096->2560"] +
             results["gate_proj 2560->9728"] + results["up_proj 2560->9728"] +
             results["down_proj 9728->2560"])
print(f"per-layer GEMV sum: {per_layer:.3f} ms")
mlp = results["gate_proj 2560->9728"] + results["up_proj 2560->9728"] + results["down_proj 9728->2560"]
attn = results["q_proj 2560->4096"] + results["k_proj 2560->1024"] + results["v_proj 2560->1024"] + results["o_proj 4096->2560"]
print(f"MLP share: {mlp:.3f} ms ({mlp/per_layer*100:.0f}%)  ATTN share: {attn:.3f} ms ({attn/per_layer*100:.0f}%)")
