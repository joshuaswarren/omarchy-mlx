"""Teacher-forced decode logits per arm. R = explicit f32 attention (reference); S = split-K; O = online."""
import argparse, os, json, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--ctx", type=int); ap.add_argument("--dir"); ap.add_argument("--arm"); ap.add_argument("--tokens", type=int, default=64)
a = ap.parse_args()
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import load_prompt_cache
from mlx_lm.models import qwen3
if a.arm == "R":
    def ref(q, k, v, cache, scale, mask, sinks=None):
        q, k, v = (t.astype(mx.float32) for t in (q, k, v)); r = q.shape[1] // k.shape[1]
        k = mx.repeat(k, r, axis=1); v = mx.repeat(v, r, axis=1)
        s = (q @ k.transpose(0, 1, 3, 2)) * scale
        return (mx.softmax(s, axis=-1, precise=True) @ v).astype(mx.bfloat16)
    qwen3.scaled_dot_product_attention = ref
model, _ = load(a.model)
c, meta = load_prompt_cache(f"{a.dir}/cache-{a.ctx}.safetensors", return_metadata=True); mx.eval([s.state for s in c])
P = f"{a.dir}/path-{a.ctx}.json"; path = None if a.arm == "R" else json.load(open(P))
y = int(meta["next"]); out = []; toks = []
for i in range(a.tokens):
    lg = model(mx.array([[y]]), cache=c)[:, -1, :].astype(mx.float32); n = np.array(lg)[0]; out.append(n)
    y = int(n.argmax()) if path is None else path[i]; toks.append(y)
if path is None: json.dump(toks, open(P, "w"))
np.save(f"{a.dir}/lg-{a.ctx}-{a.arm}.npy", np.stack(out))
