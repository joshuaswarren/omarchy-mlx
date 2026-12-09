import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

print("device:", mx.default_device(), flush=True)
model, tok = load("mlx-community/Qwen3-4B-Instruct-2507-4bit")
cache = make_prompt_cache(model)
logits = model(mx.array([[7] * 32], dtype=mx.int32), cache=cache)
mx.eval(logits)
mx.synchronize()
print("TRACE_PREFILL_OK ctx=32 logits=", tuple(logits.shape), flush=True)
