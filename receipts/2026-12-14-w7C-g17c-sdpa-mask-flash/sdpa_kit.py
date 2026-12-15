"""w7C: on the M5 (G17C), does the boolean-mask flash prefill route (SdpaMaskFlashCoopmatBF16SteelHd256, forced with
MLX_OMARCHY_SDPA_FLASH_STEEL_MASK=1) take Qwen4's masked prefill call where the composed route refuses, and does it agree
with the composed route where both run? Runs against an unpacked aarch64 wheel on PYTHONPATH; nothing is installed.
Qwen4 shape: 16 query heads, 2 kv heads, head dim 256, 2048-row prefill chunk, bool mask [B, 1, S, K]."""
import os
import time

import mlx.core as mx

H, HKV, D, S = 16, 2, 256, 2048
print("mlx", mx.__version__, mx.__file__, flush=True)
print("device", mx.device_info().get("device_name"), flush=True)


def inputs(B, K, seed=7):
    """Causal block selection like the indexer: 512 blocks of 4 keys per query (2048-token budget), always the most
    recent 64 blocks, the rest random among the visible blocks; plus the first 4 keys."""
    mx.random.seed(seed)
    q = mx.random.normal((B, H, S, D)).astype(mx.bfloat16)
    k = mx.random.normal((B, HKV, K, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, HKV, K, D)).astype(mx.bfloat16)
    pos = mx.arange(K - S, K)[:, None]  # absolute position of each query row
    blk = mx.arange(K)[None, :] // 4
    visible = mx.arange(K)[None, :] <= pos
    recent = blk >= (pos // 4 - 63)
    picked = mx.random.uniform(shape=(B, 1, S, (K + 3) // 4)) < (448 / ((K - S // 2) / 4))
    picked = mx.repeat(picked, 4, axis=-1)[..., :K]
    mask = visible & (recent | picked | (mx.arange(K)[None, :] < 4))
    return q, k, v, mask


def sdpa(q, k, v, mask, steel, reps=2):
    if steel is None:
        os.environ.pop("MLX_OMARCHY_SDPA_FLASH_STEEL_MASK", None)
    else:
        os.environ["MLX_OMARCHY_SDPA_FLASH_STEEL_MASK"] = steel
    times, out = [], None
    try:
        for _ in range(reps):  # first call includes pipeline creation; report the last
            t0 = time.time()
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=mask)
            mx.eval(out)
            times.append(time.time() - t0)
        return out, times, None
    except ValueError as e:
        return None, times, str(e)[:170]


def show(label, t, e):
    return f"{label} " + ("OK %.3fs (first %.2fs)" % (t[-1], t[0]) if e is None else "ERR " + e)


for B, K in ((1, 8192), (2, 4096), (1, 16384), (2, 8192), (1, 32768)):
    q, k, v, mask = inputs(B, K)
    mx.eval(q, k, v, mask)
    density = mx.mean(mask.astype(mx.float32)).item()
    base, tb, eb = sdpa(q, k, v, mask, None)
    flash, tf, ef = sdpa(q, k, v, mask, "1")
    line = f"B={B} K={K} density={density:.3f}: {show('default', tb, eb)} | {show('flash', tf, ef)}"
    if base is not None and flash is not None:
        d = mx.abs(base.astype(mx.float32) - flash.astype(mx.float32))
        ref = mx.abs(base.astype(mx.float32))
        line += f" | max|diff| {mx.max(d).item():.3e} mean {mx.mean(d).item():.3e} (mean|out| {mx.mean(ref).item():.3e})"
    if flash is not None:
        line += f" | flash finite {bool(mx.all(mx.isfinite(flash.astype(mx.float32))).item())}"
    print(line, flush=True)
    del q, k, v, mask, base, flash
    mx.clear_cache()
