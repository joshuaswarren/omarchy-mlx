# KVQSA sparse-global-attention prototype tests (#15733).
#
# The sparse path is an *approximation* — it changes which keys participate.
# What must be exact:
#   * the packed K/V store and gathered rows (same codes the dense path
#     reads, dequantized identically -> bit-identical rows),
#   * the r=4 block index (sums/counts match a reference over raw K),
#   * full-coverage fallback (selection == whole cache -> dense path,
#     bit-identical to FractionalQ4KVCache.update_and_fetch),
#   * state/trim/filter round-trips.

import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

REPO = Path(__file__).resolve().parents[1]
for path in (REPO / "serve",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mlx_omarchy_muse.kvqsa import (  # noqa: E402
    KVQSAConfig,
    KVQSACache,
    PENDING_BLOCKS,
    _n_blocks,
)
from mlx_omarchy_muse.muse_glimmer import FractionalQ4KVCache  # noqa: E402


def _cfg(**kw):
    base = dict(block_ratio=4, pin_recent=32, route_heads=2,
                sparse_tokens=8, max_sparse_prompt=8, enabled=True)
    base.update(kw)
    return KVQSAConfig(**base)


def _npf(x):
    """mlx or numpy array -> float32 numpy (bfloat16 has no PEP 3118 buffer)."""
    if isinstance(x, np.ndarray):
        return np.asarray(x, np.float32)
    return np.asarray(x.astype(mx.float32))


def _keys(rng, B=1, H=2, T=1, D=32, dtype=mx.bfloat16):
    return mx.array(
        rng.normal(0, 0.5, size=(B, H, T, D)).astype(np.float32), dtype)


def _feed(cache, keys, values=None):
    """Store one chunk through the Attention-facing entry point."""
    if values is None:
        values = keys
    B, H, L, D = keys.shape
    queries = mx.zeros((B, H * 4, L, D), keys.dtype)
    return cache.store_and_select(keys, values, queries, D**-0.5, None)


def _ref_block_sums(raw_keys, r):
    """Reference r-block sums/counts from raw K [B,H,T,D] (numpy)."""
    B, H, T, D = raw_keys.shape
    nb = _n_blocks(T, r)
    x = _npf(raw_keys)
    sums = np.zeros((B, H, nb, D), np.float32)
    cnts = np.zeros((B, H, nb), np.float32)
    for b in range(nb):
        lo, hi = b * r, min((b + 1) * r, T)
        sums[:, :, b] = x[:, :, lo:hi].sum(axis=2)
        cnts[:, :, b] = hi - lo
    return sums, cnts


def _index_sums(cache):
    """Materialize (sums, fills) over valid blocks from sealed+pending."""
    r = cache.kvqsa.block_ratio
    T = cache.offset
    nb = _n_blocks(T, r)
    S = cache._sealed_blocks
    parts_s, parts_f = [], []
    if S:
        parts_s.append(_npf(cache._blk_sealed[:, :, :min(S, nb)]))
        parts_f.append(_npf(cache._blk_sealed_fill[:, :, :min(S, nb)]))
    p = min(nb - S, PENDING_BLOCKS)
    if p > 0:
        parts_s.append(_npf(cache._blk_pend[:, :, :p]))
        parts_f.append(_npf(cache._blk_pend_fill[:, :, :p]))
    sums = np.concatenate(parts_s, axis=2) if len(parts_s) > 1 else parts_s[0]
    fills = np.concatenate(parts_f, axis=2) if len(parts_f) > 1 else parts_f[0]
    return sums, fills


def test_block_index_matches_reference_across_seal_boundary():
    # 300 tokens = crosses the 256-token (64-block) seal boundary plus a
    # partial tail, in mixed chunk sizes.
    rng = np.random.default_rng(7)
    cache = KVQSACache(_cfg())
    raws = []
    for T in (100, 1, 1, 98, 50, 50):
        k = _keys(rng, T=T)
        raws.append(_npf(k))
        _feed(cache, k)
    assert cache.offset == 300
    assert cache._sealed_blocks == 64  # 256 tokens sealed, 44 pending-side

    sums, fills = _index_sums(cache)
    # Reference sums come from the dequantized store (the block index's
    # source of truth), not the pre-quantization inputs.
    kd_all = _npf(cache._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd_all, 4)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)


def test_block_keys_match_reference_mean():
    rng = np.random.default_rng(11)
    cache = KVQSACache(_cfg())
    k = _keys(rng, T=40)
    _feed(cache, k)
    sums, fills = _index_sums(cache)
    kd_all = _npf(cache._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd_all, 4)
    got = sums / np.maximum(fills[..., None], 1.0)
    exp = exp_sums / np.maximum(exp_fills[..., None], 1.0)
    np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-4)


def test_gathered_rows_bit_identical_to_dense():
    rng = np.random.default_rng(3)
    cache = KVQSACache(_cfg(pin_recent=16, sparse_tokens=8))
    dense = FractionalQ4KVCache()
    for T in (40, 1, 1, 30):
        k, v = _keys(rng, T=T), _keys(rng, T=T)
        _feed(cache, k, v)
        dense.update_and_fetch(k, v)
    assert cache.offset == dense.offset == 72

    B, H, L, D = 1, 8, 1, 32
    queries = mx.array(rng.normal(0, 1, (B, H, L, D)).astype(np.float32),
                       mx.bfloat16)
    # One more decode step through the sparse path.
    k_new, v_new = _keys(rng, T=1), _keys(rng, T=1)
    k_sel, v_sel, mask = cache.store_and_select(
        k_new, v_new, queries, D**-0.5, None)
    kd, vd = dense.update_and_fetch(k_new, v_new)
    # Every gathered row must be bit-identical to some dense-cache row
    # (Q4 rows repeat rarely; exact-equality membership is a strict check).
    kd_np = _npf(kd)
    ksel_np = _npf(k_sel)
    vsel_np = _npf(v_sel)
    vd_np = _npf(vd)

    def row_key(row):
        return row.tobytes()

    dense_k = {row_key(kd_np[0, h, t])
               for h in range(kd_np.shape[1]) for t in range(kd_np.shape[2])}
    dense_v = {row_key(vd_np[0, h, t])
               for h in range(vd_np.shape[1]) for t in range(vd_np.shape[2])}
    for h in range(ksel_np.shape[1]):
        for t in range(ksel_np.shape[2]):
            assert row_key(ksel_np[0, h, t]) in dense_k
            assert row_key(vsel_np[0, h, t]) in dense_v
    assert mask is None  # L == 1 sparse path needs no mask


def test_selection_covers_pin_and_respects_budget():
    rng = np.random.default_rng(5)
    cfg = _cfg(pin_recent=24, sparse_tokens=8, block_ratio=4)
    cache = KVQSACache(cfg)
    for _ in range(3):
        _feed(cache, _keys(rng, T=40))
    assert cache.offset == 120
    B, H, L, D = 1, 8, 1, 32
    queries = mx.array(rng.normal(0, 1, (B, H, L, D)).astype(np.float32),
                       mx.bfloat16)
    k_sel, v_sel, mask = cache.store_and_select(
        _keys(rng, T=1), _keys(rng, T=1), queries, D**-0.5, None)
    pin_start = cache.offset - 1 - cfg.pin_recent
    T_sel = k_sel.shape[2]
    # Pinned tail (last pin_recent tokens) is always gathered.
    assert T_sel >= min(cfg.pin_recent, cache.offset - 1)
    # Routed region contributes at most sparse_tokens worth of blocks
    # (block-granular, so allow one block of slack).
    routed = T_sel - min(cfg.pin_recent, cache.offset - 1)
    assert routed <= cfg.sparse_tokens + cfg.block_ratio


def test_full_coverage_falls_back_to_dense_bit_identical():
    rng = np.random.default_rng(9)
    cfg = _cfg(pin_recent=10_000, sparse_tokens=10_000)
    cache = KVQSACache(cfg)
    dense = FractionalQ4KVCache()
    for T in (30, 10, 1):
        k, v = _keys(rng, T=T), _keys(rng, T=T)
        out = cache.store_and_select(k, v, mx.zeros((1, 8, T, 32)),
                                     32**-0.5, "causal")
        kd, vd = dense.update_and_fetch(k, v)
        np.testing.assert_array_equal(_npf(out[0]), _npf(kd))
        np.testing.assert_array_equal(_npf(out[1]), _npf(vd))
        assert out[2] == "causal"  # dense fallback keeps caller mask


def test_sparse_path_mask_is_causal_over_gathered_positions():
    rng = np.random.default_rng(13)
    cfg = _cfg(pin_recent=16, sparse_tokens=8, max_sparse_prompt=8)
    cache = KVQSACache(cfg)
    for _ in range(4):
        _feed(cache, _keys(rng, T=30))
    # offset = 121 after _feed? _feed stores T=30 x4 = 120; add decode chunk
    # of L=4 to exercise the L>1 mask path.
    B, H, L, D = 1, 8, 4, 32
    queries = mx.array(rng.normal(0, 1, (B, H, L, D)).astype(np.float32),
                       mx.bfloat16)
    k_new = _keys(rng, T=L)
    k_sel, v_sel, mask = cache.store_and_select(
        k_new, k_new, queries, D**-0.5, None)
    assert mask is not None and mask.shape == (L, k_sel.shape[2])
    mask_np = np.asarray(mask)
    # Gathered positions are sorted ascending, so causality is a prefix
    # mask: each row is True* then False*, and every row attends >= 1 key.
    for i in range(L):
        row = mask_np[i].astype(np.int8)
        assert row.any()
        assert len(np.flatnonzero(np.diff(row))) <= 1
        assert (np.diff(row) <= 0).all()


def test_state_roundtrip_preserves_index_and_selection():
    rng = np.random.default_rng(21)
    cache = KVQSACache(_cfg())
    for T in (70, 1, 60):
        _feed(cache, _keys(rng, T=T))
    st = cache.state
    clone = KVQSACache.from_state(st)
    assert clone.offset == cache.offset
    assert clone._sealed_blocks == cache._sealed_blocks
    s1, f1 = _index_sums(cache)
    s2, f2 = _index_sums(clone)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(f1, f2)
    # state setter path too
    cache2 = KVQSACache(_cfg())
    cache2.state = st
    s3, _ = _index_sums(cache2)
    np.testing.assert_array_equal(s1, s3)


def test_trim_repairs_block_index():
    rng = np.random.default_rng(31)
    cache = KVQSACache(_cfg())
    raws = []
    for T in (80, 40, 30):
        k = _keys(rng, T=T)
        raws.append(_npf(k))
        _feed(cache, k)
    assert cache.offset == 150
    cache.trim(20)  # drop the tail -> offset 130
    assert cache.offset == 130
    sums, fills = _index_sums(cache)
    kd_all = _npf(cache._fetch(mx.float32, mx.float32)[0])[:, :, :130]
    exp_sums, exp_fills = _ref_block_sums(kd_all, 4)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)


def test_filter_and_extract_slice_block_index():
    rng = np.random.default_rng(41)
    cache = KVQSACache(_cfg())
    k = mx.concatenate([_keys(rng, T=30), _keys(rng, T=30)], axis=0)  # B=2
    _feed(cache, k)
    sub = cache.extract(1)
    assert sub.offset == cache.offset
    s1, _ = _index_sums(cache)
    s2, _ = _index_sums(sub)
    np.testing.assert_allclose(s2, s1[1:2], rtol=1e-5, atol=1e-4)


def test_extract_and_filter_keep_geometry_for_next_append():
    """Batch-56b: extract() took _geom from the parent and filter() never
    updated it, so the next append after either raised a geometry error."""
    rng = np.random.default_rng(51)
    cache = KVQSACache(_cfg())
    k = mx.concatenate([_keys(rng, T=30), _keys(rng, T=30)], axis=0)  # B=2
    _feed(cache, k)

    sub = cache.extract(1)
    assert sub._geom is not None and sub._geom[0] == 1
    _feed(sub, _keys(rng, T=1))  # must not raise; B=1 matches _geom
    kd = _npf(sub._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd, 4)
    sums, fills = _index_sums(sub)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)

    cache.filter([0])
    assert cache._geom is not None and cache._geom[0] == 1
    _feed(cache, _keys(rng, T=1))
    kd = _npf(cache._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd, 4)
    sums, fills = _index_sums(cache)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)


def test_merge_preserves_pending_block_index():
    """Batch-56b: merge() gated the whole block index on _blk_sealed, so
    batches under 256 tokens (index entirely in the pending window)
    merged with no index at all."""
    rng = np.random.default_rng(57)
    a, b = KVQSACache(_cfg()), KVQSACache(_cfg())
    _feed(a, _keys(rng, T=100))
    _feed(b, _keys(rng, T=100))
    assert a._blk_sealed is None and a.offset == 100  # all pending

    merged = KVQSACache.merge([a, b])
    assert merged.offset == 100 and merged._blk_pend is not None
    kd = _npf(merged._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd, 4)
    sums, fills = _index_sums(merged)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)

    # The merged index keeps accumulating correctly.
    _feed(merged, _keys(rng, B=2, T=1))
    kd = _npf(merged._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd, 4)
    sums, fills = _index_sums(merged)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)


def test_pin_boundary_snaps_to_block_grid():
    """Batch-56b: pin_start % block_ratio != 0 left the straddling block's
    below-pin members outside both the routed set and the pinned tail."""
    rng = np.random.default_rng(61)
    # offset 40 after the decode store -> pin_start 27, mid-block (r=4).
    cfg = _cfg(pin_recent=13, sparse_tokens=4, block_ratio=4,
               max_sparse_prompt=8)
    cache = KVQSACache(cfg)
    _feed(cache, _keys(rng, T=39))
    B, H, L, D = 1, 8, 1, 32
    queries = mx.array(rng.normal(0, 1, (B, H, L, D)).astype(np.float32),
                       mx.bfloat16)
    k_sel, _, _ = cache.store_and_select(
        _keys(rng, T=1), _keys(rng, T=1), queries, D**-0.5, None)
    assert cache.offset == 40 and cache._last_sel is not None
    sel = set(int(i) for i in np.asarray(cache._last_sel))
    # The pin boundary snaps to the block grid: 27 -> 24, so positions
    # 24..39 are always gathered. Before the fix, 24..26 were unreachable.
    assert set(range(24, 40)) <= sel
    assert max(sel) == 39 and min(sel) >= 0
    assert k_sel.shape[2] == len(sel)


def test_env_config(monkeypatch):
    monkeypatch.delenv("MLX_OMARCHY_KVQSA", raising=False)
    assert KVQSAConfig.from_env() is None
    monkeypatch.setenv("MLX_OMARCHY_KVQSA", "1")
    monkeypatch.setenv("MLX_OMARCHY_KVQSA_PIN_RECENT", "4096")
    cfg = KVQSAConfig.from_env()
    assert cfg is not None and cfg.pin_recent == 4096
    assert cfg.block_ratio == 4 and cfg.sparse_tokens == 1024
    for flag in ("0", "off", "false", "dense"):
        monkeypatch.setenv("MLX_OMARCHY_KVQSA", flag)
        assert KVQSAConfig.from_env() is None


def test_prefill_shape_still_routes_on_decode():
    # A long "prefill" (L > max_sparse_prompt) must take the dense path but
    # still maintain the block index for later decode steps.
    rng = np.random.default_rng(51)
    cfg = _cfg(max_sparse_prompt=8)
    cache = KVQSACache(cfg)
    dense = FractionalQ4KVCache()
    # T=200 keeps the routed region (pin_start..0) larger than the
    # sparse_tokens budget after the block-aligned pin snap, so decode
    # still takes the sparse path.
    k = _keys(rng, T=200)
    v = _keys(rng, T=200)
    queries = mx.zeros((1, 8, 200, 32), mx.bfloat16)
    out = cache.store_and_select(k, v, queries, 32**-0.5, "causal")
    kd, vd = dense.update_and_fetch(k, v)
    np.testing.assert_array_equal(_npf(out[0]), _npf(kd))
    assert out[2] == "causal"
    # Block index was maintained during prefill.
    sums, fills = _index_sums(cache)
    kd_all = _npf(cache._fetch(mx.float32, mx.float32)[0])
    exp_sums, exp_fills = _ref_block_sums(kd_all, 4)
    np.testing.assert_allclose(sums, exp_sums, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(fills, exp_fills)
    # And a decode step now routes sparsely.
    k2 = _keys(rng, T=1)
    q1 = mx.array(rng.normal(0, 1, (1, 8, 1, 32)).astype(np.float32),
                  mx.bfloat16)
    k_sel, _, _ = cache.store_and_select(k2, k2, q1, 32**-0.5, None)
    assert k_sel.shape[2] < cache.offset
