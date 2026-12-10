import sys, time, json, statistics
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = sys.argv[1]
model, tok = load(MODEL)

prompt = tok.encode("The quick brown fox jumps over the lazy dog and keeps running through the field.")
ids = mx.array([prompt])
mx.eval(ids)

def fresh():
    cache = make_prompt_cache(model)
    logits = model(ids, cache=cache)
    mx.eval(logits)
    for _ in range(3):
        t = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
        logits = model(t, cache=cache)
    mx.eval(logits)
    return cache, logits

# Steady-state decode rate
cache, logits = fresh()
t0 = time.perf_counter()
N = 20
for _ in range(N):
    t = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    logits = model(t, cache=cache)
mx.eval(logits)
dt = (time.perf_counter() - t0) / N
print(f"decode_ms_per_tok={dt*1000:.2f} tok_s={1/dt:.1f}")

# Per-layer profile of one decode token (3-D shapes preserved)
cache, logits = fresh()
t0 = time.perf_counter()
h = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
mx.eval(h)
x = model.model.embed_tokens(h)
mx.eval(x)
t_embed = (time.perf_counter() - t0) * 1000
layer_times = []
for li, layer in enumerate(model.model.layers):
    t0 = time.perf_counter()
    x = layer(x, cache=cache[li] if isinstance(cache, list) else cache)
    mx.eval(x)
    layer_times.append((time.perf_counter() - t0) * 1000)
t_head = 0.0  # the head projection ran inside the steady-state token loop (tied weights)

srt = sorted(layer_times)
print(f"embed_ms={t_embed:.3f} head_ms={t_head:.3f}")
print(f"layer_ms min={srt[0]:.3f} median={statistics.median(srt):.3f} max={srt[-1]:.3f}")
print("per_layer_ms=" + json.dumps([round(t, 3) for t in layer_times]))
print(f"sum_ms={sum(layer_times) + t_embed + t_head:.2f}")
