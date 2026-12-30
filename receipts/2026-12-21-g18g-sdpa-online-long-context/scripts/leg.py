"""One process, one job. prep: prefill CTX tokens and save the KV cache. leg: decode from that cache."""
import argparse, hashlib, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["prep", "leg"])
ap.add_argument("--model", required=True); ap.add_argument("--ctx", type=int, required=True)
ap.add_argument("--dir", required=True); ap.add_argument("--text"); ap.add_argument("--arm", default="")
ap.add_argument("--tokens", type=int, default=64); ap.add_argument("--skip", type=int, default=8)
a = ap.parse_args()
import mlx.core as mx, numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, save_prompt_cache, load_prompt_cache
model, tok = load(a.model)
f = os.path.join(a.dir, f"cache-{a.ctx}.safetensors")
if a.mode == "prep":
    ids = tok.encode(open(a.text).read())
    while len(ids) < a.ctx + 1: ids = ids + ids
    ids = ids[: a.ctx + 1]
    c = make_prompt_cache(model); t0 = time.monotonic()
    y = mx.array(ids[: a.ctx])[None]
    for i in range(0, a.ctx, 256):
        model(y[:, i:i + 256], cache=c); mx.eval([s.state for s in c]); mx.clear_cache()
    dt = time.monotonic() - t0
    save_prompt_cache(f, c, {"next": str(ids[a.ctx])})
    print(json.dumps({"prep": a.ctx, "prefill_s": round(dt, 3), "tps": round(a.ctx / dt, 1)})); sys.exit()
c, meta = load_prompt_cache(f, return_metadata=True)
mx.eval([s.state for s in c])
y = mx.array([[int(meta["next"])]]); ids = []; ts = []; h = hashlib.sha256()
last = None
for _ in range(a.tokens):
    lg = model(y, cache=c)[:, -1, :]
    y = mx.argmax(lg, axis=-1)[:, None]
    ids.append(int(y.item())); ts.append(time.monotonic_ns()); last = lg
final = np.array(last.astype(mx.float32)); h.update(final.tobytes())
g = np.diff(np.array(ts))[a.skip:] / 1e6
print(json.dumps({"ctx": a.ctx, "arm": a.arm, "ms_med": round(float(np.median(g)), 4), "ms_mean": round(float(g.mean()), 4),
  "n": int(g.size), "ids": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16], "logits": h.hexdigest()[:16],
  "env": {k: v for k, v in os.environ.items() if k.startswith("MLX_OMARCHY")}, "dev": mx.device_info()["device_name"]}), flush=True)
