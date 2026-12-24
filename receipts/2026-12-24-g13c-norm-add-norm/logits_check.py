"""Gemma-4: raw logits of every step, switch 0 against default, on real chat text.

The tokens of arm A are fed to both arms, so every step compares like with like. Control: arm A again with one
post-attention norm weight moved by one bf16 step must give other logits, or the comparison sees nothing.
"""
import hashlib
import os
import sys

FLAG = "MLX_OMARCHY_NORM_ADD_NORM"
os.environ[FLAG] = "0"
import mlx.core as mx
import mlx_lm
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

model, tok = mlx_lm.load(sys.argv[1])
steps = int(sys.argv[2])
print("mlx", mx.__version__, "device", mx.device_info().get("device_name"))


def words(x):
    assert x.dtype in (mx.bfloat16, mx.float32), x.dtype
    return np.array(mx.view(x, mx.uint16 if x.dtype == mx.bfloat16 else mx.uint32))


def run(ids, arm, forced=None):
    os.environ.pop(FLAG, None)
    if arm == "A":
        os.environ[FLAG] = "0"
    cache = make_prompt_cache(model)
    x, out, rows = mx.array(ids)[None], [], []
    for i in range(steps):
        logits = model(x, cache=cache)[0, -1]
        mx.eval(logits)
        rows.append(words(logits))
        t = forced[i] if forced else int(mx.argmax(logits).item())
        out.append(t)
        x = mx.array([[t]])
    return out, rows


def differ(a, b):
    return sum(int((p != q).sum()) for p, q in zip(a, b)), sum(bool((p != q).any()) for p, q in zip(a, b))


bad = 0
for p in open(sys.argv[3]).read().splitlines():
    ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
    out, a = run(ids, "A")
    _, b = run(ids, "B", out)
    _, b2 = run(ids, "B", out)
    n, s = differ(a, b)
    n2, s2 = differ(a, b2)
    bad += n + n2
    print(f"prompt {len(ids)} tokens, {steps} steps, {len(set(out))} different tokens, {sum(r.size for r in a)} logit words: "
          f"default differs in {n} words, again {n2} | own choice of default equal: {run(ids, 'B')[0] == out} "
          f"| sha {hashlib.sha256(b''.join(r.tobytes() for r in a)).hexdigest()[:16]}")
    print("   text:", repr(tok.decode(out))[:300])

layer = [m for n, m in model.named_modules() if n.endswith("layers.10.post_attention_layernorm")][0]
w = words(layer.weight).copy()
w[7] += 1
keep, layer.weight = layer.weight, mx.view(mx.array(w), layer.weight.dtype)
mx.eval(layer.weight)
_, c = run(ids, "A", out)
n, s = differ(a, c)
layer.weight = keep
print(f"control, one weight moved by one step: {n} words differ in {s} of {steps} steps")
print("LOGITS", "PASS" if not bad and n else "FAIL")
sys.exit(0 if not bad and n else 1)
