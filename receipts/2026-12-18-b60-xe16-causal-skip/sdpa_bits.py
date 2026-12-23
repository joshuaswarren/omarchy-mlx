"""Hash causal bf16 SDPA outputs; compare across env arms (run once per arm)."""

import hashlib
import sys

import mlx.core as mx
import numpy as np

CASES = [
    # (heads_q, heads_kv, q_len, k_len, head_dim)
    (32, 8, 512, 512, 128),
    (32, 8, 1024, 1024, 128),
    (32, 8, 1024, 2048, 128),
    (32, 8, 1024, 4096, 128),
    (32, 8, 777, 1801, 128),
    (32, 8, 1000, 1000, 128),
    (16, 8, 300, 2300, 128),
    (32, 8, 129, 129, 128),
    (32, 8, 2048, 2048, 128),
]
mx.random.seed(7)
h = hashlib.sha256()
for hq, hk, ql, kl, d in CASES:
    q = (mx.random.normal((1, hq, ql, d)) * 2).astype(mx.bfloat16)
    k = (mx.random.normal((1, hk, kl, d)) * 2).astype(mx.bfloat16)
    v = mx.random.normal((1, hk, kl, d)).astype(mx.bfloat16)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5, mask="causal")
    mx.eval(o)
    f = o.astype(mx.float32)
    raw = np.array(f).tobytes()
    dig = hashlib.sha256(raw).hexdigest()[:16]
    h.update(raw)
    print(f"case hq={hq} hk={hk} q={ql} k={kl} d={d} sha16={dig} nan={bool(mx.any(mx.isnan(f)).item())}")
print("ALL", h.hexdigest()[:16])
sys.stdout.flush()
