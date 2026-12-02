"""Fused inkling_relative_attention vs the composed float32 reference.

Correctness: MLX_OMARCHY_INKLING_REL_ATTN=1 (fused when the device advertises
bf16 16x16x16 coopmat) against =0 (the composed fallback, op for op the mlx-lm
_attention_reference). Timing: median wall ms of each route at Inkling-2-Mini
prefill shapes (Hq 24, Hkv 8, D 128, R 1024, window 1024 or 0).
"""

import json
import os
import statistics
import sys
import time

import mlx.core as mx


def make(L, S, Hq=24, Hkv=8, R=1024, seed=0, strided_q=False):
    mx.random.seed(seed)
    D = 128
    if strided_q:
        q = (mx.random.normal((1, L, Hq, D)) * 0.3).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    else:
        q = (mx.random.normal((1, Hq, L, D)) * 0.3).astype(mx.bfloat16)
    k = (mx.random.normal((1, Hkv, S, D)) * 0.3).astype(mx.bfloat16)
    v = mx.random.normal((1, Hkv, S, D)).astype(mx.bfloat16)
    rel = (mx.random.normal((1, L, Hq, R)) * 2.0).astype(mx.bfloat16)
    sinks = (mx.random.normal((1, L, Hq)) * 2.0).astype(mx.bfloat16)
    mx.eval(q, k, v, rel, sinks)
    return q, k, v, rel, sinks


def run(args, window, key_start, env):
    os.environ["MLX_OMARCHY_INKLING_REL_ATTN"] = env
    out = mx.fast.inkling_relative_attention(
        *args, scale=128 ** -0.5, window=window, key_start=key_start
    )
    mx.eval(out)
    return out


def timed(args, window, key_start, env, reps):
    ts = []
    for _ in range(reps + 1):
        mx.synchronize()
        t0 = time.perf_counter()
        run(args, window, key_start, env)
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts[1:])


def python_reference(q, k, v, rel, sinks, window, key_start):
    """mlx-lm inkling2 `_attention_reference`, verbatim, as the model calls it."""
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    R = rel.shape[-1]
    end = S - key_start
    query_positions = mx.arange(L) + (end - L)
    key_positions = mx.arange(S) + (end - S)
    distance = query_positions[..., :, None] - key_positions[..., None, :]
    visible = (distance >= 0) & (key_positions[..., None, :] >= 0)
    if window:
        visible = visible & (distance < window)
    bias = mx.take_along_axis(
        rel.transpose(0, 2, 1, 3),
        mx.broadcast_to(mx.clip(distance, 0, R - 1), (B, Hq, L, S)),
        axis=-1,
    )
    bias = mx.where(distance < R, bias.astype(mx.float32), 0.0)
    attention_mask = mx.where(visible, bias, -mx.inf).reshape(B, Hkv, -1, L, S)
    query = q.astype(mx.float32).reshape(B, Hkv, -1, L, D)
    key = k.astype(mx.float32)[:, :, None]
    attn_weights = (query @ key.swapaxes(-1, -2)) * (D ** -0.5) + attention_mask
    s = sinks.astype(mx.float32).transpose(0, 2, 1).reshape(B, Hkv, -1, L, 1)
    combined_logits = mx.concatenate([attn_weights, s], axis=-1)
    attn_weights = mx.softmax(combined_logits, axis=-1)[..., :S]
    attn_output = attn_weights.astype(v.dtype) @ v[:, :, None]
    return attn_output.reshape(B, Hq, L, D).transpose(0, 2, 1, 3)



def main():
    print("mlx", mx.__version__, mx.default_device(), flush=True)
    rows = []
    checks = [
        (40, 40, 0, 0, False, 32, 24, 8),
        (100, 130, 48, 10, True, 64, 24, 8),
        (17, 17, 0, 0, False, 1024, 24, 8),
        (33, 33, 0, 0, False, 128, 8, 8),     # rep 1
        (33, 50, 0, 3, True, 128, 8, 4),      # rep 2
        (48, 80, 32, 5, True, 256, 16, 4),    # rep 4
        (402, 402, 1024, 0, True, 1024, 24, 8),
        (1643, 1643, 1024, 0, True, 1024, 24, 8),
        (1643, 1643, 0, 0, True, 1024, 24, 8),
        (600, 2100, 1024, 0, True, 1024, 24, 8),
    ]
    ok = True
    for i, (L, S, window, ks, strided, R, Hq, Hkv) in enumerate(checks):
        args = make(L, S, Hq=Hq, Hkv=Hkv, R=R, seed=i, strided_q=strided)
        ref = run(args, window, ks, "0").astype(mx.float32)
        fused = run(args, window, ks, "1").astype(mx.float32)
        diff = fused - ref
        rel_l2 = (mx.sqrt(mx.sum(diff * diff)) / mx.sqrt(mx.sum(ref * ref))).item()
        max_abs = mx.max(mx.abs(diff)).item()
        exact = bool(mx.array_equal(fused, ref).item())
        pyref = python_reference(*args, window, ks).astype(mx.float32)
        fallback_is_reference = bool(mx.array_equal(ref, pyref).item())
        good = rel_l2 <= 5e-3 and max_abs <= 2e-2 and fallback_is_reference
        ok &= good
        row = dict(L=L, S=S, Hq=Hq, Hkv=Hkv, window=window, key_start=ks, R=R, strided_q=strided,
                   rel_l2=rel_l2, max_abs=max_abs, bit_exact=exact,
                   fallback_is_reference=fallback_is_reference, pass_=good)
        if L >= 400 and "--bench" in sys.argv:
            row["ref_ms"] = timed(args, window, ks, "0", 5)
            row["fused_ms"] = timed(args, window, ks, "1", 5)
            row["speedup"] = row["ref_ms"] / row["fused_ms"]
        print(json.dumps(row), flush=True)
        rows.append(row)
    print("ALL_PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
