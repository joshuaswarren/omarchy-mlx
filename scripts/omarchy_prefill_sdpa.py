# SPDX-License-Identifier: MIT
"""Chunked prefill attention with a measured tile-size autotuner (mlx-omarchy).

``mlx_lm.models.base.scaled_dot_product_attention`` hands every dense
attention call to ``mx.fast.scaled_dot_product_attention`` in one shot. On
backends without a fused flash kernel for the given shapes, the composed
fallback materializes ``B*H*L*S`` f32 score/mask/probs buffers: a 32Kx32K
prefill at 16 heads asks for ~64 GiB of transient activation, so long
prefill collapses into swap or dies at dispatch. This module computes the
identical attention one query tile and one key tile at a time with an
online softmax, so the live score peak is ``B*H*Cq*Ckv`` plus the output
accumulator — roughly 1% of the monolithic form at 32K.

``sdpa_prefill(queries, keys, values, scale=..., mask=..., sinks=...)`` is
the opt-in serving route the base.py patch calls with a KV cache when the
dense score buffer would exceed ``CHUNK_MIN_BYTES``. Enable it with
``MLX_OMARCHY_PREFILL_CHUNK=1``. It returns None for shapes the upstream call
should keep (decode rows, unsupported masks, quantized caches — those are
handled before this route anyway). ``chunked_attention`` is the primitive.
``resolve_tiles`` picks ``(q_tile, kv_tile)`` from, in order:
``MLX_OMARCHY_PREFILL_QTILE`` / ``MLX_OMARCHY_PREFILL_KVTILE`` env
overrides, the best measured pair in a per-device JSON cache
(``MLX_OMARCHY_PREFILL_TILE_CACHE`` overrides its path), or a byte-budget
heuristic. ``autotune`` runs the measured grid; the bench script drives
it. Only ``chunked_attention`` needs mlx; the tile and cache helpers are
pure Python so they stay testable without it.
"""

import copy
import json
import os
import time
from pathlib import Path

try:
    import mlx.core as mx
except ImportError:  # tile/cache helpers run without mlx (Linux CI)
    mx = None


def _require_mlx():
    if mx is None:
        raise RuntimeError("mlx is required for chunked attention")
    return mx


# Dense score-buffer bytes past which the patched helper routes a call to
# the chunked path. 256 MiB of f32 scores == L*S ~ 8.4M at one head, ~4.6K
# x 4.6K at 16 heads — the point where the monolithic live set starts to
# hurt on 8-16 GiB unified memory.
CHUNK_MIN_BYTES = 256 * 1024**2

# Heuristic tile pick: aim for a score tile under this many bytes so the
# score/mask/probs triplet stays a small fraction of unified memory.
TILE_TARGET_BYTES = 32 * 1024**2

Q_TILES = (128, 256, 512, 1024, 2048)
KV_TILES = (512, 1024, 2048, 4096, 8192)

CACHE_PATH = Path.home() / ".cache" / "omarchy-mlx" / "prefill_tiles.json"


def reference_window(q, k, v, cache, scale, mask, affine):
    """Match single-token ring order across prompt chunks and verification.

    Opt-in diagnostic for a single, unpadded, zero-prefix rotating cache.
    Validate the complete visible span before dropping a mask. Keep at
    most one reordered row of attention operands live at a time.
    """
    from mlx_lm.models.cache import RotatingKVCache, RotatingQuantizedKVCache

    if type(cache) not in (RotatingKVCache, RotatingQuantizedKVCache):
        return None
    if cache.keep or q.shape[0] != 1 or not isinstance(cache.offset, int):
        return None
    packed = type(cache) is RotatingQuantizedKVCache
    if packed and cache.bits not in (4, 8):
        return None
    width = cache.max_size
    rows = q.shape[-2]
    cols = (k[0] if packed else k).shape[-2]
    start = cache.offset - rows
    if width < 1 or start < 0 or rows < 1 or cols != min(width - 1, start) + rows:
        return None
    if rows == 1:
        if mask is not None:
            return None
    elif isinstance(mask, str):
        if mask != "causal" or cols > width:
            return None
    elif isinstance(mask, mx.array) and mask.dtype == mx.bool_ and mask.shape == (rows, cols):
        keys = mx.arange(cols)
        for i in range(rows):
            end = cols - rows + i + 1
            visible = (keys < end) & (keys >= end - width)
            if not mx.array_equal(mask[i], visible).item():
                return None
    else:
        return None

    def view(data, lo, hi, shift):
        def order(x):
            block = x[..., lo:hi, :]
            return mx.roll(block, shift, axis=-2) if shift else block

        return tuple(order(x) for x in data) if packed else order(data)

    results = []
    for i in range(rows):
        hi = cols - rows + i + 1
        lo = max(0, hi - width)
        # A concatenated window is chronological. A one-token write
        # returns physical storage, whose next slot is the live cursor.
        shift = 0
        if hi >= width:
            shift = (start + i + 1 - (cache._idx if rows == 1 else 0)) % width
        qi = q[..., i : i + 1, :]
        ki, vi = view(k, lo, hi, shift), view(v, lo, hi, shift)
        if packed:
            out = affine(qi, ki, vi, scale=scale, mask=None,
                         group_size=cache.group_size, bits=cache.bits)
        else:
            out = mx.fast.scaled_dot_product_attention(qi, ki, vi, scale=scale)
        mx.eval(out)
        results.append(out)
    return results[0] if rows == 1 else mx.concatenate(results, axis=-2)


def _env_int(name):
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _bucket(n):
    """Tile-cache key bucket: next power of two >= n, floor 256."""
    return 256 if n <= 256 else 1 << (n - 1).bit_length()


# The resolved label is cached only on success — a transient device_info
# failure must not pin "unknown" for the life of the process (and tests can
# reset the module global).
_DEVICE_LABEL = None


def _device_label():
    global _DEVICE_LABEL
    if _DEVICE_LABEL is not None:
        return _DEVICE_LABEL
    try:
        info = _require_mlx().device_info()
    except Exception:
        return "unknown"
    _DEVICE_LABEL = str(info.get("device_name", "unknown")).replace(" ", "_")
    return _DEVICE_LABEL


def _cache_file():
    return Path(os.environ.get("MLX_OMARCHY_PREFILL_TILE_CACHE", str(CACHE_PATH)))


# resolve_tiles runs once per chunked attention call (every layer of every
# prefill step), so the tile cache is read once per (path, ctime, ino, size)
# change instead of once per call — ino/ctime join the stamp because a
# same-size rewrite inside a coarse mtime tick would otherwise serve stale
# data. record_tile refreshes the memo after a successful write.
_TILE_CACHE_MEMO = {}


def _tile_stamp(stat):
    return (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_size)


def load_tile_cache():
    path = _cache_file()
    try:
        stat = path.stat()
    except (OSError, ValueError):
        _TILE_CACHE_MEMO.pop(path, None)
        return {}
    stamp = _tile_stamp(stat)
    hit = _TILE_CACHE_MEMO.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        data = json.loads(path.read_text())
    except Exception:
        data = {}
    _TILE_CACHE_MEMO[path] = (stamp, data)
    return data


def record_tile(key, q_tile, kv_tile, ms):
    """Persist a measured (q_tile, kv_tile) -> ms pair; cache keeps the best."""
    # Mutate a copy, not the memoized dict: if the write fails the memo must
    # still match what is on disk, not this unsaved state.
    cache = copy.deepcopy(load_tile_cache())
    slot = cache.setdefault(key, {"entries": {}})
    entries = slot.setdefault("entries", {})
    prev = entries.get(f"{q_tile}x{kv_tile}")
    if prev is None or ms < prev:
        entries[f"{q_tile}x{kv_tile}"] = ms
    best = min(entries, key=entries.get)
    slot["best"] = [int(x) for x in best.split("x")]
    path = _cache_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=1, sort_keys=True))
    except OSError:
        pass
    else:
        # Disk now holds exactly `cache`; refresh the memo with the
        # post-write stamp so the next read/mutation sees this state.
        try:
            _TILE_CACHE_MEMO[path] = (_tile_stamp(path.stat()), cache)
        except OSError:
            _TILE_CACHE_MEMO.pop(path, None)
    return slot["best"]


def tile_key(device, dtype_name, b, hq, d, l, s):
    return f"{device}|{dtype_name}|b{b}h{hq}d{d}|l{_bucket(l)}s{_bucket(s)}"


def heuristic_tiles(b, hq, l, s, bytes_per_score=4):
    """A tile pair under TILE_TARGET_BYTES without a measured cache entry.

    kv_tile is capped first (KV reads dominate bandwidth); q_tile then
    fills the byte budget, floor 64 rows so the loop stays batched.
    """
    kv_tile = min(_bucket(s), 4096, max(512, s))
    q_tile = max(64, min(_bucket(l), TILE_TARGET_BYTES // (b * hq * kv_tile * bytes_per_score)))
    while q_tile < 128 and kv_tile > 512:
        kv_tile //= 2
        q_tile = max(64, min(_bucket(l), TILE_TARGET_BYTES // (b * hq * kv_tile * bytes_per_score)))
    return min(q_tile, l), min(kv_tile, s)


def resolve_tiles(b, hq, d, l, s, dtype_name, device=None):
    """(q_tile, kv_tile) from env override, measured cache, or heuristic."""
    q_env, kv_env = (
        _env_int("MLX_OMARCHY_PREFILL_QTILE"),
        _env_int("MLX_OMARCHY_PREFILL_KVTILE"),
    )
    if q_env and kv_env:
        return min(q_env, l), min(kv_env, s)
    key = tile_key(device or _device_label(), dtype_name, b, hq, d, l, s)
    entry = load_tile_cache().get(key)
    if entry and "best" in entry:
        q_tile, kv_tile = entry["best"]
        return min(q_tile, l), min(kv_tile, s)
    return heuristic_tiles(b, hq, l, s)


def estimate_score_bytes(b, hq, l, s, bytes_per_score=4):
    """Peak dense score-buffer estimate — what the monolithic call holds."""
    return b * hq * l * s * bytes_per_score


def estimate_tile_bytes(b, hq, q_tile, kv_tile, bytes_per_score=4):
    """Peak per-tile score buffer for the chunked call."""
    return b * hq * q_tile * kv_tile * bytes_per_score


def _merge_tile(acc, m, l, scores, vt):
    """Online-softmax merge of one score tile into (acc, m, l).

    `scores` is the scaled logit tile (…, r, c), `vt` the matching value
    tile (…, c, Dv). A row whose every logit is -inf contributes nothing:
    the running max is replaced by 0 only while every entry is -inf, so
    exp(-inf - 0) = 0 instead of exp(-inf - -inf) = nan.
    """
    tmax = mx.max(scores, axis=-1, keepdims=True)
    m_new = tmax if m is None else mx.maximum(m, tmax)
    safe = mx.where(m_new > -mx.inf, m_new, mx.zeros_like(m_new))
    p = mx.exp(scores - safe)
    denom = p.sum(axis=-1, keepdims=True)
    if acc is None:
        return p @ vt, m_new, denom
    carry = mx.exp(m - safe)
    return acc * carry + p @ vt, m_new, l * carry + denom


def chunked_attention(queries, keys, values, scale, mask=None, sinks=None,
                      q_tile=512, kv_tile=2048):
    """mx.fast.scaled_dot_product_attention's dense contract, computed in
    bounded memory: query tiles of q_tile rows against key tiles of
    kv_tile columns, merged with an online softmax in f32.

    mask accepts None (full attention), "causal" (S >= L, key j visible to
    query i when j <= (S - L) + i), a bool keep-mask, or an additive float
    mask broadcastable to (B, Hq, L, S). sinks accepts (B, Hq, L): one
    unscaled extra logit per query row, merged like an extra key column
    whose value is zero — the same denominator term the fused primitive
    adds. Returns (B, Hq, L, Dv) in queries' dtype.
    """
    _require_mlx()
    q, k, v = queries, keys, values
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    G = Hq // Hkv
    Dv = v.shape[-1]
    causal = isinstance(mask, str)
    if causal and mask != "causal":
        raise ValueError(f"unsupported mask {mask!r}")
    if causal and S < L:
        raise ValueError("chunked causal attention requires at least as many keys as queries")
    if Hq % Hkv != 0:
        raise ValueError(f"query heads {Hq} must be a multiple of key heads {Hkv}")
    kv_off = S - L  # causal origin for continuation prefills

    def mask_addend(r0, r1, c0, c1):
        """(…, r, c) additive tile mask, or None for a fully visible tile."""
        if causal:
            if c1 - 1 <= kv_off + r0:
                return None  # every query row sees this whole key tile
            i = mx.arange(r0, r1)[:, None]
            j = mx.arange(c0, c1)[None, :]
            return mx.where(j <= kv_off + i, 0.0, -mx.inf)
        if mask is None:
            return None
        tile = mask[..., r0:r1, c0:c1]
        if tile.dtype == mx.bool_:
            tile = mx.where(tile, 0.0, -mx.inf)
        if tile.ndim == 3:
            tile = tile[:, None] if G == 1 else tile[:, None, None]
        if G > 1 and tile.ndim == 4:
            # (B, M, r, c) -> (B, M', 1, r, c): M in {1, Hkv} broadcasts,
            # M == Hq splits into the kv/group pair.
            m_head = tile.shape[1]
            if m_head == 1 or m_head == Hkv:
                tile = tile[:, :, None]
            else:
                tile = tile.reshape(tile.shape[0], Hkv, G, r1 - r0, c1 - c0)
        return tile.astype(mx.float32)

    def score_tile(qt, kt, r0, r1, c0, c1):
        kt = kt.astype(mx.float32).swapaxes(-1, -2)
        if G > 1:
            scores = qt.reshape(B, Hkv, G, r1 - r0, D) @ kt[:, :, None]
        else:
            scores = qt @ kt
        scores = scores * scale
        add = mask_addend(r0, r1, c0, c1)
        if add is not None:
            scores = scores + add
        return scores

    outs = []
    for r0 in range(0, L, q_tile):
        r1 = min(L, r0 + q_tile)
        # Widen Q and K before the dot product: casting the logits after a
        # float16 matmul cannot recover a value that already overflowed.
        qt = q[:, :, r0:r1].astype(mx.float32)
        acc = m = l = None
        for c0 in range(0, S, kv_tile):
            c1 = min(S, c0 + kv_tile)
            if causal and c0 > kv_off + r1 - 1:
                break  # every later key column is masked for this tile
            scores = score_tile(qt, k[:, :, c0:c1], r0, r1, c0, c1)
            vt = v[:, :, c0:c1]
            if G > 1:
                vt = vt[:, :, None]
            acc, m, l = _merge_tile(acc, m, l, scores, vt)
        if sinks is not None:
            sink_tile = sinks[:, :, r0:r1]
            if G > 1:
                sink_tile = sink_tile.reshape(B, Hkv, G, r1 - r0, 1)
            else:
                sink_tile = sink_tile[..., None]
            zero_v = mx.zeros(sink_tile.shape[:-2] + (1, Dv), mx.float32)
            acc, m, l = _merge_tile(acc, m, l, sink_tile.astype(mx.float32), zero_v)
        # Only a zero denominator denotes an empty row; don't hide a NaN
        # from a visible score by treating it as an empty attention row.
        out = mx.where(l == 0, 0.0, acc / l)
        if G > 1:
            out = out.reshape(B, Hq, r1 - r0, Dv)
        outs.append(out)
        # Free this tile's intermediates before building the next graph.
        mx.eval(acc, m, l)
    return mx.concatenate(outs, axis=2).astype(q.dtype)


def sdpa_prefill(queries, keys, values, scale, mask=None, sinks=None,
                 min_bytes=CHUNK_MIN_BYTES):
    """The opt-in chunked call when the dense score buffer would exceed
    `min_bytes`, else None so the upstream route keeps it."""
    _require_mlx()
    if os.environ.get("MLX_OMARCHY_PREFILL_CHUNK") != "1":
        return None
    B, Hq, L, D = queries.shape
    Hkv, S = keys.shape[1], keys.shape[2]
    causal = isinstance(mask, str) and mask == "causal"
    # With S < L the leading queries see no key at all; leave those calls
    # to the upstream primitive instead of starting an empty online merge.
    if L <= 1 or S == 0 or Hq % Hkv != 0 or (causal and S < L):
        return None
    if keys.dtype != queries.dtype or values.dtype != keys.dtype:
        return None
    if estimate_score_bytes(B, Hq, L, S) < min_bytes:
        return None
    if mask is not None and not causal:
        if not isinstance(mask, mx.array) or mask.ndim < 2 or mask.ndim > 4:
            return None
        if mask.shape[-2:] != (L, S):
            return None
        if mask.ndim == 3 and mask.shape[0] not in (1, B):
            return None
        if mask.ndim == 4 and (mask.shape[0] not in (1, B)
                               or mask.shape[1] not in (1, Hkv, Hq)):
            return None
    if sinks is not None and sinks.shape != (B, Hq, L):
        return None
    q_tile, kv_tile = resolve_tiles(
        B, Hq, D, L, S, str(queries.dtype).rsplit(".", 1)[-1])
    return chunked_attention(
        queries, keys, values, scale, mask=mask, sinks=sinks,
        q_tile=q_tile, kv_tile=kv_tile)


def autotune(queries, keys, values, scale, mask="causal", sinks=None,
             q_tiles=Q_TILES, kv_tiles=KV_TILES, reps=3, device=None):
    """Measure every candidate tile pair on a representative call and
    record the fastest in the tile cache. Returns {key, best, entries}."""
    _require_mlx()
    B, Hq, L, D = queries.shape
    S = keys.shape[2]
    entries = {}
    for q_tile in q_tiles:
        if q_tile > 2 * L:
            continue
        for kv_tile in kv_tiles:
            if kv_tile > 2 * S:
                continue
            mx.eval(chunked_attention(queries, keys, values, scale, mask=mask,
                                      sinks=sinks, q_tile=q_tile, kv_tile=kv_tile))
            t0 = time.perf_counter()
            for _ in range(reps):
                out = chunked_attention(queries, keys, values, scale, mask=mask,
                                        sinks=sinks, q_tile=q_tile, kv_tile=kv_tile)
            mx.eval(out)
            entries[f"{q_tile}x{kv_tile}"] = round(
                (time.perf_counter() - t0) / reps * 1000, 3)
    best = min(entries, key=entries.get)
    q_tile, kv_tile = (int(x) for x in best.split("x"))
    key = tile_key(device or _device_label(), str(queries.dtype).rsplit(".", 1)[-1],
                   B, Hq, D, L, S)
    record_tile(key, q_tile, kv_tile, entries[best])
    return {"key": key, "best": [q_tile, kv_tile], "entries": entries}
