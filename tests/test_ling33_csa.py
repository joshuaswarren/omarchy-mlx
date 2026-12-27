# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Ling-3.3-flash chunked sparse attention (``omarchy_mlx.ling33_csa``).

Selection semantics are checked against a literal NumPy port of the upstream
dense ``BailingCSAIndexer.forward`` (HF revision dc830a57), and the attention
module is checked for full-prefill / chunked-prefill / single-token-decode
parity on a micro model, including rows that cross the dense<->sparse
threshold between runs.  The micro cache implements exactly the MLX-LM
KVCache surface this module consumes (``.offset`` plus rank-4
``.update_and_fetch``), so the tests exercise the real cache contract without
requiring mlx-lm itself.

Everything imports lazily: without ``mlx`` (or NumPy) installed the tests
skip instead of failing collection.
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
ling = pytest.importorskip("omarchy_mlx.ling33_csa")

BUDGET = 3
RATIO = 4
THRESHOLD = (BUDGET + 1) * RATIO  # 16: totals below this run dense causal


def _model(**over):
    mx.random.seed(11)
    args = type("Args", (), dict(
        hidden_size=64,
        num_attention_heads=8,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        qk_head_dim=16,
        rope_theta=10000.0,
        rope_interleave=False,
        rope_scaling=None,
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        use_qkv_bias=False,
        gated_attention_proj_granularity_type="head_wise",
        index_compress_ratio=RATIO,
        index_topk=BUDGET * RATIO,
        index_n_heads=4,
        index_head_dim=8,
        index_weighted_pooling=True,
        index_k_norm_type="LayerNorm",
        index_k_norm_eps=1e-6,
        indexer_rope_interleave=True,
        initializer_range=0.02,
    ))()
    for key, value in over.items():
        setattr(args, key, value)
    return ling.CSAAttention(args), args


class _FakeCache:
    """Minimal MLX-LM KVCache: Python-int offset, rank-4 update_and_fetch."""

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        assert keys.ndim == 4 and values.ndim == 4
        self.keys = keys if self.keys is None else mx.concatenate([self.keys, keys], axis=2)
        self.values = values if self.values is None else mx.concatenate([self.values, values], axis=2)
        self.offset += keys.shape[2]
        return self.keys, self.values


# ---------------------------------------------------------------------------
# Oracle: literal dense port of upstream BailingCSAIndexer.forward for the
# contiguous causal case (float32, like the torch reference).
# ---------------------------------------------------------------------------

def _np_softmax(t, axis=-1):
    e = np.exp(t - t.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _np_rotate_leading(x, cos, sin, rotary_dim, interleave):
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    if interleave:
        half = rot.shape[-1] // 2
        pc, ps = cos[..., :half], sin[..., :half]
        even, odd = rot[..., 0::2], rot[..., 1::2]
        rot = np.stack([even * pc - odd * ps, odd * pc + even * ps], axis=-1).reshape(rot.shape)
    else:
        half = rot.shape[-1] // 2
        rot = rot * cos + np.concatenate([-rot[..., half:], rot[..., :half]], axis=-1) * sin
    return np.concatenate([rot, rest], axis=-1)


def _np_norm(x, mod, kind):
    if kind == "LayerNorm":
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        out = (x - mu) / np.sqrt(var + np.asarray(mod.eps, np.float32))
        return out * np.asarray(mod.weight, np.float32) + np.asarray(mod.bias, np.float32)
    rms = np.sqrt((x * x).mean(-1, keepdims=True) + np.asarray(mod.eps, np.float32))
    return x / rms * np.asarray(mod.weight, np.float32)


def _np_pool(feats, mod, cfg):
    """Upstream ``_pool``: weighted pooling -> k_norm -> block-first RoPE."""
    r, d, dim = cfg.index_compress_ratio, cfg.qk_rope_head_dim, cfg.index_head_dim
    blocks = feats.reshape(-1, r, feats.shape[-1])
    cos_b, sin_b = blocks[:, 0, :d], blocks[:, 0, d : 2 * d]
    raw = blocks[..., 2 * d : 2 * d + dim]
    if mod.wk_gate is None:
        pooled = raw.astype(np.float32).mean(axis=1)
    else:
        logits = blocks[..., 2 * d + dim :].astype(np.float32)
        logits = logits + np.asarray(mod.wk_gate_ape, np.float32)
        pooled = (raw.astype(np.float32) * _np_softmax(logits, axis=1)).sum(axis=1)
    keys = _np_norm(pooled.astype(raw.dtype), mod.k_norm, cfg.index_k_norm_type)
    out = _np_rotate_leading(
        keys[None, None], cos_b[None, None], sin_b[None, None], d, cfg.indexer_rope_interleave
    )
    return out[0, 0]


def _oracle_selection(mod, cfg, x, q_lora, cos, sin, features):
    xw = np.asarray(x, np.float32)
    qlw = np.asarray(q_lora, np.float32)
    fw = np.asarray(features, np.float32)
    cw = np.asarray(cos, np.float32)
    sw = np.asarray(sin, np.float32)
    batch, length = xw.shape[:2]
    total = fw.shape[2]
    r = cfg.index_compress_ratio
    budget = cfg.index_topk // r
    heads, dim = cfg.index_n_heads, cfg.index_head_dim

    positions = np.arange(total)
    causal = positions[None, :] <= positions[-length:, None]
    visible = np.broadcast_to(causal, (batch, length, total)).copy()
    assert visible[:, :, 0].all()  # contiguous: anchor is token 0 for every row
    if total < (budget + 1) * r:
        return visible

    queries = qlw @ np.asarray(mod.wq_b.weight, np.float32).T
    queries = queries.reshape(batch, length, heads, dim).transpose(0, 2, 1, 3)
    queries = _np_rotate_leading(
        queries, cw[None, None], sw[None, None], cfg.qk_rope_head_dim, cfg.indexer_rope_interleave
    )
    weights = (xw @ np.asarray(mod.weights_proj.weight, np.float32).T).astype(np.float32)

    count = total // r
    stop = count * r
    keys_blk = np.stack([_np_pool(fw[b, 0, :stop], mod, cfg) for b in range(batch)])
    selected = visible.copy()
    for b in range(batch):
        start = int(np.argmax(visible[b].astype(np.int32), axis=-1)[0])  # 0 here
        if (total - start) // r <= budget:
            continue
        scores = np.einsum(
            "hqd,kd->qhk", queries[b].astype(np.float32), keys_blk[b].astype(np.float32)
        )
        scores = np.maximum(scores, 0.0)
        scores = (scores * weights[b, :, :, None]).sum(axis=1)  # [length, count]
        tokens = visible[b, :, start:stop].reshape(length, count, r)
        complete = tokens.all(-1)
        scores = np.where(complete, scores, -np.inf)
        top = np.argsort(-scores, axis=-1, kind="stable")[:, :budget]
        keep = ~complete
        keep[np.arange(length)[:, None], top] = True
        selected[b, :, start:stop] = (tokens & keep[:, :, None]).reshape(length, stop)
    return selected


def _prepare(model, args, x, offset=0):
    """q_lora / cos / sin / features exactly as the module derives them."""
    pos = mx.arange(offset, offset + x.shape[1], dtype=mx.float32)
    cos, sin = ling._cos_sin(args.rope_theta, args.qk_rope_head_dim, pos, x.dtype)
    q_lora = model.q_a_layernorm(model.q_a_proj(x))
    return q_lora, cos, sin, model.indexer.cache_features(x, cos, sin)


# ---------------------------------------------------------------------------
# Selection vs oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("norm_type", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("total", [15, 16, 17, 24, 33])
def test_selection_matches_dense_oracle(norm_type, total):
    model, args = _model(index_k_norm_type=norm_type)
    x = mx.random.normal((1, total, args.hidden_size))
    q_lora, cos, sin, feats = _prepare(model, args, x)
    sel = model.indexer(x, q_lora, cos, sin, feats, total)
    want = _oracle_selection(model.indexer, args, x, q_lora, cos, sin, feats)
    if total < THRESHOLD:
        assert sel is None  # short path: dense causal, no selection
        assert np.array_equal(want, np.tri(total, dtype=bool)[None])
        return
    got = np.asarray(model.indexer.selection_mask(sel, total))
    assert np.array_equal(got, want)
    # Bounded geometry: every row keeps at most budget*ratio + ratio tokens
    # and never fewer than the picked complete blocks' worth.  A complete
    # current block that loses the top-k drops even the row's own last token;
    # an incomplete one is always kept.
    per_row = got.sum(axis=-1)
    assert per_row.max() <= BUDGET * RATIO + RATIO
    assert per_row.min() >= 1


def test_selection_decode_matches_oracle():
    """T=1 decode rows selected against features accumulated through calls."""
    model, args = _model()
    feats = None
    offset = 0
    for chunk in (15, 1, 1):
        x = mx.random.normal((1, chunk, args.hidden_size))
        _, cos, sin, f = _prepare(model, args, x, offset=offset)
        feats = f if feats is None else mx.concatenate([feats, f], axis=2)
        if chunk == 1:
            x_last, cos_last, sin_last, ql_last = x, cos, sin, model.q_a_layernorm(
                model.q_a_proj(x)
            )
        offset += chunk
    total = offset
    assert total == THRESHOLD + 1
    sel = model.indexer(x_last, ql_last, cos_last, sin_last, feats, total)
    want = _oracle_selection(model.indexer, args, x_last, ql_last, cos_last, sin_last, feats)
    got = np.asarray(model.indexer.selection_mask(sel, total))
    assert np.array_equal(got, want)
    # The decode row keeps exactly the selected blocks plus its visible tail.
    assert got.shape == (1, 1, total)
    assert got[0, 0, total - 1]


# ---------------------------------------------------------------------------
# Full / chunk / decode parity on the attention module
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gran", ["head_wise", "element_wise", None])
@pytest.mark.parametrize("rope_il,idx_il", [(True, True), (False, False), (True, False)])
def test_full_chunk_decode_parity(gran, rope_il, idx_il):
    model, args = _model(
        rope_interleave=rope_il,
        indexer_rope_interleave=idx_il,
        gated_attention_proj_granularity_type=gran,
    )
    x = mx.random.normal((1, 24, args.hidden_size))
    full = np.asarray(model(x))

    cache = _FakeCache()
    parts = []
    for a, b in ((0, 7), (7, 16), (16, 24)):  # totals 7 / 16 / 24 straddle THRESHOLD
        parts.append(np.asarray(model(x[:, a:b], cache)))
    chunked = np.concatenate(parts, axis=1)

    cache = _FakeCache()
    parts = []
    for t in range(24):
        parts.append(np.asarray(model(x[:, t : t + 1], cache)))
    dec = np.concatenate(parts, axis=1)

    np.testing.assert_allclose(full, chunked, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(full, dec, atol=1e-4, rtol=1e-4)


def test_gathered_attention_matches_dense_mask_with_partial_tails():
    model, args = _model()
    rng = np.random.default_rng(29)
    total, offset, length = 21, 17, 4
    width = args.kv_lora_rank + args.qk_rope_head_dim
    q = rng.normal(size=(2, args.num_attention_heads, length, width)).astype(np.float32)
    k = rng.normal(size=(2, total, width)).astype(np.float32)
    sel = np.array([
        [[0, 1, 2]] * length,
        [[1, 2, 3]] * length,
    ], dtype=np.int32)
    got = np.asarray(model._attend_sparse(
        mx.array(q), mx.array(k), mx.array(sel), total, offset, length
    ))
    # At position 19 the current block is complete but deliberately absent
    # from the picks. Positions 17, 18 and 20 retain their visible partials.
    keep = np.zeros((2, length, total), dtype=bool)
    for b in range(2):
        for row, pos in enumerate(range(offset, total)):
            for block in sel[b, row]:
                keep[b, row, block * RATIO:(block + 1) * RATIO] = True
            if (pos + 1) % RATIO:
                keep[b, row, pos // RATIO * RATIO:pos + 1] = True
    logits = np.einsum("bhqd,bkd->bhqk", q, k) * model.scale
    probs = _np_softmax(np.where(keep[:, None], logits, -np.inf))
    want = np.einsum("bhqk,bkr->bqhr", probs, k[..., :args.kv_lora_rank])
    np.testing.assert_allclose(got, want, atol=2e-5, rtol=2e-5)


def test_row_chunked_sparse_parity():
    """One long sparse call split into internal row chunks stays exact."""
    model, args = _model()
    model.row_chunk = 8
    model.indexer.row_chunk = 8
    x = mx.random.normal((1, 24, args.hidden_size))
    full = np.asarray(model(x))
    cache = _FakeCache()
    parts = [np.asarray(model(x[:, a:b], cache)) for a, b in ((0, 9), (9, 24))]
    np.testing.assert_allclose(
        full, np.concatenate(parts, axis=1), atol=1e-4, rtol=1e-4
    )


def test_batch_broadcast_parity():
    """B=2 batched runs (full, chunked through one cache) match per-sample."""
    model, args = _model()
    x = mx.random.normal((2, 24, args.hidden_size))
    batched = np.asarray(model(x))
    single = np.concatenate(
        [np.asarray(model(x[i : i + 1])) for i in range(2)], axis=0
    )
    np.testing.assert_allclose(batched, single, atol=1e-4, rtol=1e-4)
    cache = _FakeCache()
    parts = [
        np.asarray(model(x[:, a:b], cache)) for a, b in ((0, 7), (7, 16), (16, 24))
    ]
    chunked = np.concatenate(parts, axis=1)
    np.testing.assert_allclose(batched, chunked, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Checkpoint-name retention
# ---------------------------------------------------------------------------

def _param_names(module):
    names = set()

    def walk(params, prefix=""):
        for key, value in params.items():
            if isinstance(value, dict):
                walk(value, prefix + key + ".")
            else:
                names.add(prefix + key)

    walk(module.parameters())
    return names


def test_checkpoint_parameter_names():
    model, _ = _model()
    assert _param_names(model) == {
        "q_a_proj.weight",
        "q_a_layernorm.weight",
        "q_b_proj.weight",
        "kv_a_proj_with_mqa.weight",
        "kv_a_layernorm.weight",
        "indexer.wq_b.weight",
        "indexer.wk.weight",
        "indexer.weights_proj.weight",
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
        "indexer.wk_gate.weight",
        "indexer.wk_gate_ape",
        "w_kc",
        "w_vc",
        "g_proj.weight",
        "dense.weight",
    }


def test_checkpoint_parameter_names_variants():
    model, _ = _model(gated_attention_proj_granularity_type=None)
    names = _param_names(model)
    assert "g_proj.weight" not in names
    assert "dense.weight" in names

    model, _ = _model(index_weighted_pooling=False)
    names = _param_names(model)
    assert "indexer.wk_gate.weight" not in names
    assert "indexer.wk_gate_ape" not in names
    assert "indexer.wk.weight" in names

    model, _ = _model(index_compress_ratio=1)  # no indexer: kv_b_proj path
    names = _param_names(model)
    assert not any(name.startswith("indexer.") for name in names)
    assert "w_kc" not in names and "w_vc" not in names
    assert names == {
        "q_a_proj.weight",
        "q_a_layernorm.weight",
        "q_b_proj.weight",
        "kv_a_proj_with_mqa.weight",
        "kv_a_layernorm.weight",
        "kv_b_proj.weight",
        "g_proj.weight",
        "dense.weight",
    }
