import sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

ctx = int(sys.argv[1])
assert len(sys.argv) > 2, "usage: w73-m2-kv-rss.py CTX MODEL_PATH"
model, tok = load(sys.argv[2])

def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024.0
    return -1

def kv_bytes(cache):
    n = 0
    caches = cache if isinstance(cache, list) else [cache]
    for c in caches:
        ks = getattr(c, "keys", None)
        vs = getattr(c, "values", None)
        if ks is not None and vs is not None:
            n += ks.nbytes + vs.nbytes
    return n

base = rss_mb()
cache = make_prompt_cache(model, max_kv_size=None)
prompt = tok.encode("word " * (ctx - 8))
ids = mx.array([prompt])
logits = model(ids, cache=cache)
mx.eval(logits)
for _ in range(4):
    t = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    logits = model(t, cache=cache)
mx.eval(logits)
kv = kv_bytes(cache)
print(f"ctx={ctx} rss_after_load_mb={base:.1f} rss_steady_mb={rss_mb():.1f} "
      f"kv_bytes={kv} kv_per_token={kv/max(1,cache[0].offset if hasattr(cache[0],'offset') else ctx):.0f} "
      f"kv_tokens={(cache[0].offset if hasattr(cache[0],'offset') else ctx)}")
