import resource
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

def hwm_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def rss_mb():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 1024.0

def cache_nbytes(cache):
    total = 0
    for c in cache:
        if hasattr(c, "keys") and c.keys is not None:
            total += c.keys.nbytes + c.values.nbytes
        elif hasattr(c, "state") and c.state is not None:
            for s in (c.state if isinstance(c.state, (list, tuple)) else (c.state,)):
                if hasattr(s, "nbytes"):
                    total += s.nbytes
    return total

model, tok = load("mlx-community/Qwen3-4B-Instruct-2507-4bit")
mx.eval(model(mx.array([[1] * 8], dtype=mx.int32)))
mx.synchronize()
base_hwm, base_rss = hwm_mb(), rss_mb()
print(f"BASE model-resident: peak={base_hwm:.0f} MiB rss={base_rss:.0f} MiB", flush=True)

for ctx in (512, 2048, 8192):
    cache = make_prompt_cache(model)
    # chunked prefill: keep each dispatch small so logits/activations stay bounded
    off = 0
    step = min(ctx, 512)
    while off < ctx:
        n = min(step, ctx - off)
        logits = model(mx.array([[7] * n], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        off += n
    mx.synchronize()
    kv = cache_nbytes(cache)
    hwm, rss = hwm_mb(), rss_mb()
    print(f"CTX {ctx}: kv-bytes={kv} ({kv/1048576:.1f} MiB, {kv/ctx:.0f} B/tok) "
          f"peak={hwm:.0f} MiB rss={rss:.0f} MiB delta-peak={hwm-base_hwm:.0f} MiB", flush=True)
    del cache
    mx.clear_cache()
