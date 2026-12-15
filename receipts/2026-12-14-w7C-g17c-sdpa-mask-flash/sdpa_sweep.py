"""w7C: before defaulting the boolean-mask flash prefill on for G17C, time it against the composed route on the masked
head_dim-256 bf16 shapes other models send, not only Qwen4's sparse block mask: dense padding masks (batched prompts),
bool causal, sliding window. Median of 5 warm calls each; outputs compared against the composed route."""
import os
import statistics
import time

import mlx.core as mx

H, HKV, D = 16, 8, 256
print("mlx", mx.__version__, mx.__file__, flush=True)
print("device", mx.device_info().get("device_name"), flush=True)


def qkv(B, Lq, K, seed=3):
    mx.random.seed(seed)
    q = mx.random.normal((B, H, Lq, D)).astype(mx.bfloat16)
    k = mx.random.normal((B, HKV, K, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, HKV, K, D)).astype(mx.bfloat16)
    return q, k, v


def causal(Lq, K):
    return mx.arange(K)[None, :] <= (K - Lq + mx.arange(Lq))[:, None]


def masks(B, Lq, K):
    c = causal(Lq, K)
    pad = mx.arange(K)[None, None, None, :] >= mx.array([0, 37] * (B // 2) + [0] * (B % 2))[:, None, None, None]
    window = c & (mx.arange(K)[None, :] > (K - Lq + mx.arange(Lq))[:, None] - 1024)
    return {"causal+pad": c[None, None] & pad, "window1024": mx.broadcast_to(window[None, None], (B, 1, Lq, K))}


def timed(q, k, v, mask, flash):
    if flash:
        os.environ["MLX_OMARCHY_SDPA_FLASH_STEEL_MASK"] = "1"
    else:
        os.environ.pop("MLX_OMARCHY_SDPA_FLASH_STEEL_MASK", None)
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=mask)
    mx.eval(out)  # warm: pipeline creation
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=mask)
        mx.eval(out)
        ts.append(time.perf_counter() - t0)
    return out, statistics.median(ts)


print("| shape | mask | density | composed ms | flash ms | speedup | max abs diff | mean abs diff |", flush=True)
for B, Lq, K in ((2, 64, 64), (2, 512, 512), (2, 2048, 2048), (2, 512, 4608), (1, 2048, 2048), (1, 2048, 8192)):
    q, k, v = qkv(B, Lq, K)
    for name, mask in masks(B, Lq, K).items():
        mx.eval(mask)
        dens = mx.mean(mx.broadcast_to(mask, (B, 1, Lq, K)).astype(mx.float32)).item()
        try:
            base, tb = timed(q, k, v, mask, False)
            fl, tf = timed(q, k, v, mask, True)
            # Rows with no key at all (left padding) are filler both routes define differently (composed: mean of v
            # under the finite floor; flash: zeros); mlx-lm never reads them. Compare the rows that have a key.
            live = mx.broadcast_to(mx.any(mx.broadcast_to(mask, (B, 1, Lq, K)), axis=-1, keepdims=True), base.shape)
            d = mx.where(live, mx.abs(base.astype(mx.float32) - fl.astype(mx.float32)), 0.0)
            empty = (B * Lq) - mx.sum(mx.any(mx.broadcast_to(mask, (B, 1, Lq, K)), axis=-1)).item()
            print(f"| B={B} Lq={Lq} K={K} | {name} | {dens:.3f} | {tb * 1e3:.2f} | {tf * 1e3:.2f} | {tb / tf:.2f}x | "
                  f"{mx.max(d).item():.2e} | {mx.sum(d).item() / max(1, mx.sum(live).item()):.2e} |"
                  + (f" {empty} empty rows" if empty else ""), flush=True)
        except ValueError as e:
            print(f"| B={B} Lq={Lq} K={K} | {name} | {dens:.3f} | ERR {str(e)[:100]} |", flush=True)
    del q, k, v
    mx.clear_cache()
