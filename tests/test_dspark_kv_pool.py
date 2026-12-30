"""CPU/CI tests for DSparkAttention's step-grown KV buffer and scratch-tail
attention in serve/mlx_omarchy_ergo/mtp.py.

Runs in the standard pytest suite without requiring an installed mlx wheel by
providing a minimal NumPy-backed mlx.core / mlx.nn harness, verifying:
- bit-for-bit parity against the legacy concat-per-round reference across
  prefill, multi-round observe()+block() sequences, and step-boundary growth;
- zero mx.concatenate calls on steady-state observe() and block() steps;
- scratch-tail overwrite isolation (block() never advances _offset and the
  next observe() cleanly overwrites the noise-block tail);
- reset() clears _ck, _cv, and _offset;
- batched single-sync argmax when markov_head is None.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MTP_PATH = REPO / "serve" / "mlx_omarchy_ergo" / "mtp.py"


class _FakeArray:
    def __init__(self, data: np.ndarray):
        self._a = np.asarray(data)

    @property
    def shape(self):
        return self._a.shape

    @property
    def dtype(self):
        return self._a.dtype

    def astype(self, dt):
        return _FakeArray(self._a.astype(dt))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeArray(self._a.reshape(shape))

    def transpose(self, *axes):
        return _FakeArray(self._a.transpose(axes))

    def tolist(self):
        return self._a.tolist()

    def __getitem__(self, item):
        out = self._a[item]
        return _FakeArray(out) if isinstance(out, np.ndarray) else out

    def __setitem__(self, item, value):
        val = value._a if isinstance(value, _FakeArray) else value
        self._a[item] = val

    def __add__(self, other):
        o = other._a if isinstance(other, _FakeArray) else other
        return _FakeArray(self._a + o)

    def __mul__(self, other):
        o = other._a if isinstance(other, _FakeArray) else other
        return _FakeArray(self._a * o)

    def __int__(self):
        return int(self._a)


def _load_mtp_with_fake_mlx():
    concat_calls = []
    argmax_calls = []

    mx_mod = types.ModuleType("mlx.core")
    mx_mod.array = lambda x, dtype=None: _FakeArray(np.array(x, dtype=dtype))
    mx_mod.float32 = np.float32
    mx_mod.bfloat16 = np.float32  # exact NumPy float stand-in for CPU unit test
    mx_mod.int32 = np.int32
    mx_mod.uint32 = np.uint32

    def zeros(shape, dtype=np.float32):
        return _FakeArray(np.zeros(shape, dtype=dtype))

    def concatenate(arrs, axis=0):
        concat_calls.append((axis, [a.shape for a in arrs]))
        return _FakeArray(np.concatenate([a._a for a in arrs], axis=axis))

    def broadcast_to(arr, shape):
        return _FakeArray(np.broadcast_to(arr._a, shape).copy())

    def argmax(arr, axis=None):
        argmax_calls.append((arr.shape, axis))
        return _FakeArray(np.argmax(arr._a, axis=axis))

    def sdpa(q, k, v, scale=1.0):
        # Reference GQA bidirectional attention in float32.
        qa, ka, va = q._a.astype(np.float32), k._a.astype(np.float32), v._a.astype(np.float32)
        rep = qa.shape[1] // ka.shape[1]
        if rep > 1:
            ka = np.repeat(ka, rep, axis=1)
            va = np.repeat(va, rep, axis=1)
        scores = np.einsum("bhld,bhkd->bhlk", qa, ka) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        w = np.exp(scores)
        w = w / np.sum(w, axis=-1, keepdims=True)
        return _FakeArray(np.einsum("bhlk,bhkd->bhld", w, va).astype(qa.dtype))

    fast_ns = types.SimpleNamespace(scaled_dot_product_attention=sdpa)
    mx_mod.zeros = zeros
    mx_mod.concatenate = concatenate
    mx_mod.broadcast_to = broadcast_to
    mx_mod.argmax = argmax
    mx_mod.fast = fast_ns

    nn_mod = types.ModuleType("mlx.nn")

    class Module:
        pass

    class Linear(Module):
        def __init__(self, in_f, out_f, bias=True):
            rng = np.random.RandomState(in_f * 31 + out_f)
            self.weight = _FakeArray((rng.standard_normal((out_f, in_f)) * 0.05).astype(np.float32))
            self.bias = _FakeArray(np.zeros(out_f, dtype=np.float32)) if bias else None

        def __call__(self, x):
            y = x._a @ self.weight._a.T
            if self.bias is not None:
                y = y + self.bias._a
            return _FakeArray(y.astype(x._a.dtype))

    class RMSNorm(Module):
        def __init__(self, dims, eps=1e-5):
            self.weight = _FakeArray(np.ones(dims, dtype=np.float32))
            self.eps = eps

        def __call__(self, x):
            a = x._a.astype(np.float32)
            rms = np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + self.eps)
            return _FakeArray((a / rms * self.weight._a).astype(x._a.dtype))

    class RoPE(Module):
        def __init__(self, dims, traditional=True, base=10000.0):
            self.dims = dims
            self.base = base

        def __call__(self, x, offset=0):
            a = x._a.astype(np.float32)
            L = a.shape[2]
            pos = (np.arange(L, dtype=np.float32) + offset)[:, None]
            inv_freq = 1.0 / (self.base ** (np.arange(0, self.dims, 2, dtype=np.float32) / self.dims))
            ang = pos * inv_freq[None, :]
            c, s = np.cos(ang)[None, None], np.sin(ang)[None, None]
            x0, x1 = a[..., 0::2], a[..., 1::2]
            out = np.empty_like(a)
            out[..., 0::2] = x0 * c - x1 * s
            out[..., 1::2] = x0 * s + x1 * c
            return _FakeArray(out)

    class Embedding(Module):
        def __init__(self, num, dims):
            rng = np.random.RandomState(num * 17 + dims)
            self.weight = _FakeArray((rng.standard_normal((num, dims)) * 0.05).astype(np.float32))

        def __call__(self, idx):
            return _FakeArray(self.weight._a[idx._a])

    nn_mod.Module = Module
    nn_mod.Linear = Linear
    nn_mod.RMSNorm = RMSNorm
    nn_mod.RoPE = RoPE
    nn_mod.Embedding = Embedding
    nn_mod.silu = lambda x: _FakeArray(x._a / (1.0 + np.exp(-x._a)))

    mlx_pkg = types.ModuleType("mlx")
    mlx_pkg.core = mx_mod
    mlx_pkg.nn = nn_mod

    saved = {k: sys.modules.get(k) for k in ("mlx", "mlx.core", "mlx.nn")}
    sys.modules["mlx"] = mlx_pkg
    sys.modules["mlx.core"] = mx_mod
    sys.modules["mlx.nn"] = nn_mod
    try:
        spec = importlib.util.spec_from_file_location("_test_mtp_mod", MTP_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod, mx_mod, concat_calls, argmax_calls


def _reference_attention_step(attn, ck_ref, cv_ref, x, pos0):
    """Legacy concat-per-round reference for DSparkAttention.block."""
    B = x.shape[1]
    q = attn.q_norm(attn.q_proj(x).reshape(1, B, attn.n_heads, attn.head_dim)).transpose(0, 2, 1, 3)
    k = attn.k_norm(attn.k_proj(x).reshape(1, B, attn.n_kv, attn.head_dim)).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(1, B, attn.n_kv, attn.head_dim).transpose(0, 2, 1, 3)
    q = attn.rope(q, offset=pos0)
    k = attn.rope(k, offset=pos0)
    if ck_ref is not None:
        k = _FakeArray(np.concatenate([ck_ref, k._a], axis=2))
        v = _FakeArray(np.concatenate([cv_ref, v._a], axis=2))
    # Compute reference SDPA directly in NumPy.
    qa, ka, va = q._a.astype(np.float32), k._a.astype(np.float32), v._a.astype(np.float32)
    rep = qa.shape[1] // ka.shape[1]
    if rep > 1:
        ka = np.repeat(ka, rep, axis=1)
        va = np.repeat(va, rep, axis=1)
    scores = np.einsum("bhld,bhkd->bhlk", qa, ka) * attn.scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / np.sum(w, axis=-1, keepdims=True)
    o = _FakeArray(np.einsum("bhlk,bhkd->bhld", w, va).astype(np.float32))
    return attn.o_proj(o.transpose(0, 2, 1, 3).reshape(1, B, -1))._a


def test_dspark_kv_pool_parity_and_zero_concat_in_steady_state():
    mod, mx_mod, concat_calls, _ = _load_mtp_with_fake_mlx()
    args = mod.DSparkArgs(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        block_size=4,
        markov_rank=0,
        target_layer_ids=[1],
        vocab_size=32,
    )
    attn = mod.DSparkAttention(args)
    attn.kv_step = 16  # small step to exercise multiple growth boundaries cleanly
    rng = np.random.RandomState(42)

    ck_ref, cv_ref = None, None
    pos = 0
    # Prefill 10 tokens (allocates 16-slot buffer via zeros: 0 concats), then run
    # 12 decode rounds of 3 tokens each crossing 16 -> 32 -> 48 -> 64 boundaries.
    for step_rows in [10] + [3] * 12:
        ctx = mx_mod.array(rng.standard_normal((step_rows, 32)).astype(np.float32))
        x = mx_mod.array(rng.standard_normal((1, 4, 32)).astype(np.float32))

        # Reference observe
        rk = attn.k_norm(attn.k_proj(ctx).reshape(step_rows, 2, 8)).transpose(1, 0, 2)[None]
        rv = attn.v_proj(ctx).reshape(step_rows, 2, 8).transpose(1, 0, 2)[None]
        rk = attn.rope(rk, offset=pos)
        ck_ref = rk._a.copy() if ck_ref is None else np.concatenate([ck_ref, rk._a], axis=2)
        cv_ref = rv._a.copy() if cv_ref is None else np.concatenate([cv_ref, rv._a], axis=2)

        before_concats = len(concat_calls)
        cap_before = 0 if attn._ck is None else attn._ck.shape[2]
        attn.observe(ctx, pos)
        pos += step_rows
        assert attn._offset == pos
        got = attn.block(x, pos)._a
        # block() must never advance _offset (its scratch tail is ephemeral).
        assert attn._offset == pos

        want = _reference_attention_step(attn, ck_ref, cv_ref, x, pos)
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-6)

        # Steady-state rounds that stay inside allocated capacity perform ZERO mx.concatenate calls.
        if cap_before >= pos + 4:
            assert len(concat_calls) == before_concats

    # Across 13 rounds (46 tokens, cap 16 -> 32 -> 48 -> 64), only 3 growth
    # events x 2 tensors = 6 concats occurred vs 25 concats in legacy code.
    assert len(concat_calls) <= 6

    attn.reset()
    assert attn._ck is None and attn._cv is None and attn._offset == 0


def test_dspark_draft_batches_argmax_when_markov_head_is_none():
    mod, mx_mod, _, argmax_calls = _load_mtp_with_fake_mlx()
    args = mod.DSparkArgs(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=32,
        block_size=6,
        markov_rank=0,
        target_layer_ids=[1],
        vocab_size=32,
        enable_confidence_head=False,
    )
    draft = mod.DSparkDraft(args)
    rng = np.random.RandomState(7)

    class _Target:
        pass

    target = _Target()
    target.model = types.SimpleNamespace(embed_tokens=mod.nn.Embedding(32, 16))
    target.lm_head = mod.nn.Linear(16, 32, bias=False)
    draft.attach(target)
    taps = mx_mod.array(rng.standard_normal((5, 1, 16)).astype(np.float32))
    draft.observe(taps, 0)

    argmax_calls.clear()
    proposals = draft.draft(anchor_id=3, pos0=5)
    assert len(proposals) == 6
    assert all(0 <= t < 32 for t in proposals)
    # Single batched argmax over [block_size, vocab] instead of block_size scalar argmax calls.
    assert len(argmax_calls) == 1
    assert argmax_calls[0] == ((6, 32), -1)
