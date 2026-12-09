import resource, sys
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def vmrss_mb():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 1024.0
    return -1

model, tok = load("mlx-community/Qwen3-4B-Instruct-2507-4bit")
mx.eval(model(mx.array([[1] * 8], dtype=mx.int32)))
mx.synchronize()
base_hwm, base_rss = rss_mb(), vmrss_mb()
print(f"BASE model-resident: peak={base_hwm:.0f} MiB rss={base_rss:.0f} MiB", flush=True)

for ctx in (512, 2048, 8192):
    cache = make_prompt_cache(model)
    logits = model(mx.array([[7] * ctx], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    mx.synchronize()
    hwm, rss = rss_mb(), vmrss_mb()
    print(f"CTX {ctx}: peak={hwm:.0f} MiB rss={rss:.0f} MiB delta-peak={hwm-base_hwm:.0f} MiB delta-rss={rss-base_rss:.0f} MiB", flush=True)
