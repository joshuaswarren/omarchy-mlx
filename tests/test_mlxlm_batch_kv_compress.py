# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression & exact greedy-64 parity tests for mlx-lm-batch-kv-compress.patch.

Covers the three 32K/4 generation_failed fixes in patches/mlx-lm-0.32/:
1. BatchQuantizedKVCache (Q4/Q8 continuous batching + Qwen4 _omarchy_indexer
   preservation + mixed KVCache/QuantizedKVCache merge/extend).
2. Batch-aware chunked prefill & auto-tiled dense/quantized SDPA keeping
   monolithic score buffers below Vulkan's 2 GiB maxStorageBufferRange.
3. Graceful memory- and active-token-bounded admission in BatchGenerator plus
   mlx_lm.server batching support for --kv-bits 4/8 and --max-active-tokens.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched

REPO = pathlib.Path(__file__).resolve().parent.parent
PATCH_032 = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-batch-kv-compress.patch"
APPLY_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"


def test_patch_registered_before_sealkv_prokv():
    assert PATCH_032.is_file(), f"missing {PATCH_032}"
    text = APPLY_SCRIPT.read_text(encoding="utf-8")
    series = re.findall(r"^\s+(mlx-lm-[^\s]+\.patch)\s*$", text, re.MULTILINE)
    assert "mlx-lm-batch-kv-compress.patch" in series
    idx_new = series.index("mlx-lm-batch-kv-compress.patch")
    # The precision patch uses the batch cache types introduced here.
    assert series[idx_new + 1 : idx_new + 4] == [
        "mlx-lm-kv-precision-boundary.patch",
        "mlx-lm-immediate-kv.patch",
        "mlx-lm-sealkv-prokv.patch",
    ]
    # Verify twin-sync passes with this 0.32-only patch.
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "ci" / "mlx_lm_twin_sync.py"), "check"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.fixture(scope="module")
def patched_032_site(tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("mlxlm-032-batch-kv"), "0.32.0")


_PROV_SNIPPET = r"""
import subprocess as _sp
from mlx_provenance import native_provenance, provenance_line
_p = native_provenance(upstream_cpu=True)
assert _p["verified"] == "match"
try:
    print(provenance_line(_p), flush=True)
except _sp.TimeoutExpired:
    _f = " ".join(f"{x['path']}={x['sha256'][:12]}" for x in _p["files"])
    print(f"mlx={_p['mx_version']} verified={_p['verified']} {_f}", flush=True)
"""


def test_batch_quantized_kv_cache_lifecycle(patched_032_site):
    _run_patched(
        r"""
import sys, types
pkg = types.ModuleType('mlx_lm'); pkg.__path__ = [sys.argv[1]]; sys.modules['mlx_lm'] = pkg
""" + _PROV_SNIPPET + r"""

import mlx.core as mx
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchQuantizedKVCache,
    CacheList,
    KVCache,
    QuantizedKVCache,
)

mx.random.seed(7)
for bits in (8, 4):
    # Empty nbytes must be 0 without raising AttributeError.
    q0 = QuantizedKVCache(group_size=64, bits=bits)
    assert q0.nbytes == 0 and q0.size() == 0 and q0.empty()
    bq0 = BatchQuantizedKVCache([0, 0], group_size=64, bits=bits)
    assert bq0.nbytes == 0 and bq0.size() == 0 and bq0.empty()

    # Reserve presize allocates once across multiple chunks.
    bq = BatchQuantizedKVCache([0, 0], group_size=64, bits=bits)
    bq.reserve = 512
    k1 = mx.random.normal((2, 2, 16, 128)).astype(mx.bfloat16)
    v1 = mx.random.normal((2, 2, 16, 128)).astype(mx.bfloat16)
    bq.update_and_fetch(k1, v1)
    assert bq.keys[0].shape[2] == 512
    assert bq.size() == 16
    assert bq.make_mask(1) is None  # unpadded decode stays maskless

    # Compare memory footprint vs BF16 BatchKVCache at identical capacity.
    bf = BatchKVCache([0, 0])
    bf.reserve = 512
    bf.update_and_fetch(k1, v1)
    ratio = bf.nbytes / bq.nbytes
    if bits == 8:
        assert ratio > 1.75, f"expected ~1.88x Q8 compression, got {ratio:.2f}x"
    else:
        assert ratio > 3.0, f"expected ~3.2x Q4 compression, got {ratio:.2f}x"

    # Right-pad -> finalize -> extract -> merge roundtrip matches single-seq QuantizedKVCache.
    k_a = mx.random.normal((1, 2, 12, 128)).astype(mx.bfloat16)
    v_a = mx.random.normal((1, 2, 12, 128)).astype(mx.bfloat16)
    k_b = mx.random.normal((1, 2, 7, 128)).astype(mx.bfloat16)
    v_b = mx.random.normal((1, 2, 7, 128)).astype(mx.bfloat16)
    qa = QuantizedKVCache(group_size=64, bits=bits)
    qa.update_and_fetch(k_a, v_a)
    qb = QuantizedKVCache(group_size=64, bits=bits)
    qb.update_and_fetch(k_b, v_b)

    # Pad B on the right to length 12, run through BatchQuantizedKVCache, finalize.
    k_b_pad = mx.concatenate([k_b, mx.zeros((1, 2, 5, 128), dtype=mx.bfloat16)], axis=2)
    v_b_pad = mx.concatenate([v_b, mx.zeros((1, 2, 5, 128), dtype=mx.bfloat16)], axis=2)
    bq_rp = BatchQuantizedKVCache([0, 0], group_size=64, bits=bits)
    bq_rp.prepare(lengths=[12, 7], right_padding=[0, 5])
    bq_rp.update_and_fetch(mx.concatenate([k_a, k_b_pad], axis=0), mx.concatenate([v_a, v_b_pad], axis=0))
    bq_rp.finalize()
    assert bq_rp.left_padding_list == [0, 5]
    assert bq_rp.offset_list == [12, 7]
    assert bq_rp.make_mask(1) is not None  # padded decode keeps causal mask

    ex_a = bq_rp.extract(0)
    ex_b = bq_rp.extract(1)
    assert isinstance(ex_a, QuantizedKVCache) and ex_a.offset == 12
    assert isinstance(ex_b, QuantizedKVCache) and ex_b.offset == 7
    for j in range(3):
        assert mx.array_equal(ex_a.keys[j], qa.keys[j][..., :12, :]).item()
        assert mx.array_equal(ex_b.keys[j], qb.keys[j][..., :7, :]).item()
        assert mx.array_equal(ex_b.values[j], qb.values[j][..., :7, :]).item()

    # Filter drops row 0 and strips row 1's 5 left-padding tokens.
    bq_rp.filter([1])
    assert bq_rp.left_padding_list == [0]
    assert bq_rp.size() == 7
    assert bq_rp.offset_list == [7]

    # Mixed merge: KVCache + QuantizedKVCache (in either order) produces BatchQuantizedKVCache.
    kc = KVCache()
    kc.update_and_fetch(k_a, v_a)
    m1 = KVCache.merge([kc, qb])
    m2 = QuantizedKVCache.merge([qb, kc])
    assert isinstance(m1, BatchQuantizedKVCache) and m1.bits == bits and m1.size() == 12
    assert isinstance(m2, BatchQuantizedKVCache) and m2.bits == bits and m2.size() == 12

    # Mixed extend: BatchKVCache extended by BatchQuantizedKVCache inside CacheList.
    bk_plain = BatchKVCache([0])
    bk_plain.update_and_fetch(k_a, v_a)
    idx_plain = BatchKVCache([0])
    idx_plain._omarchy_indexer = True
    idx_plain.update_and_fetch(k_a[:, :1], v_a[:, :1])
    cl_a = CacheList(bk_plain, idx_plain)

    bq_other = BatchQuantizedKVCache([0], group_size=64, bits=bits)
    bq_other.update_and_fetch(k_b, v_b)
    idx_other = BatchKVCache([0])
    idx_other._omarchy_indexer = True
    idx_other.update_and_fetch(k_b[:, :1], v_b[:, :1])
    cl_b = CacheList(bq_other, idx_other)

    cl_a.extend(cl_b)
    assert isinstance(cl_a[0], BatchQuantizedKVCache)
    assert isinstance(cl_a[1], BatchKVCache) and getattr(cl_a[1], "_omarchy_indexer", False)
    assert cl_a[0].offset_list == [12, 7]
    # to_quantized on CacheList leaves _omarchy_indexer unquantized.
    cl_q = cl_a.to_quantized(group_size=64, bits=bits)
    assert isinstance(cl_q[1], BatchKVCache) and getattr(cl_q[1], "_omarchy_indexer", False)
""",
        patched_032_site,
    )


def test_auto_chunked_dense_and_quantized_sdpa_parity(patched_032_site):
    _run_patched(
        r"""
import os, sys, types
pkg = types.ModuleType('mlx_lm'); pkg.__path__ = [sys.argv[1]]; sys.modules['mlx_lm'] = pkg
""" + _PROV_SNIPPET + r"""

import mlx.core as mx
from mlx_lm.models import base
from mlx_lm.models.cache import BatchKVCache

mx.random.seed(123)
B, Hq, Hkv, L, S, D = 4, 8, 2, 20, 44, 128
scale = D ** -0.5

for dt, tol in ((mx.float32, 1e-4), (mx.bfloat16, 2.5e-2)):
    q = mx.random.normal((B, Hq, L, D)).astype(dt) * 0.5
    k = mx.random.normal((B, Hkv, S, D)).astype(dt) * 0.5
    v = mx.random.normal((B, Hkv, S, D)).astype(dt) * 0.5
    # 4D bool QSA-style mask (including an all-masked padded row in batch 3 row 0)
    kv_off = S - L
    i_idx = mx.arange(L)[:, None]
    j_idx = mx.arange(S)[None, :]
    bool_mask = mx.broadcast_to(j_idx <= kv_off + i_idx, (B, 1, L, S))
    # Mask out first 4 key positions for row 1 to mimic left padding.
    pad_ok = mx.arange(S)[None, None, None, :] >= mx.array([0, 4, 2, 0])[:, None, None, None]
    bool_mask = bool_mask & pad_ok
    add_mask = mx.where(bool_mask, mx.array(0.0, dtype=dt), mx.array(-1e4, dtype=dt))

    # 1) Dense auto-chunked SDPA parity (cache present, low auto-chunk threshold)
    cache = BatchKVCache([0] * B)
    for mask in (None, "causal", bool_mask, add_mask):
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "0"
        ref = base.scaled_dot_product_attention(q, k, v, cache=cache, scale=scale, mask=mask)
        os.environ.pop("MLX_OMARCHY_PREFILL_CHUNK", None)
        os.environ["MLX_OMARCHY_SDPA_AUTO_CHUNK_BYTES"] = "4096"
        os.environ["MLX_OMARCHY_PREFILL_QTILE"] = "7"
        os.environ["MLX_OMARCHY_PREFILL_KVTILE"] = "13"
        got = base.scaled_dot_product_attention(q, k, v, cache=cache, scale=scale, mask=mask)
        mx.eval(ref, got)
        err = mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()
        assert err <= tol, f"dense dt={dt} mask={type(mask).__name__} err={err} > {tol}"

    # 2) Quantized tiled SDPA parity for Q8 and Q4
    for bits in (8, 4):
        qk = mx.quantize(k, group_size=64, bits=bits)
        qv = mx.quantize(v, group_size=64, bits=bits)
        for mask in (None, "causal", bool_mask, add_mask):
            os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "0"
            ref = base.quantized_scaled_dot_product_attention(
                q, qk, qv, scale=scale, mask=mask, group_size=64, bits=bits
            )
            os.environ.pop("MLX_OMARCHY_PREFILL_CHUNK", None)
            os.environ["MLX_OMARCHY_SDPA_AUTO_CHUNK_BYTES"] = "4096"
            os.environ["MLX_OMARCHY_PREFILL_QTILE"] = "7"
            os.environ["MLX_OMARCHY_PREFILL_KVTILE"] = "13"
            got = base.quantized_scaled_dot_product_attention(
                q, qk, qv, scale=scale, mask=mask, group_size=64, bits=bits
            )
            mx.eval(ref, got)
            err = mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()
            assert err <= tol, f"q{bits} dt={dt} mask={type(mask).__name__} err={err} > {tol}"

    # 3) All-masked padded query row produces finite 0 (never NaN) in tiled Q-SDPA.
    all_false = mx.zeros((B, 1, L, S), dtype=mx.bool_)
    qk = mx.quantize(k, group_size=64, bits=8)
    qv = mx.quantize(v, group_size=64, bits=8)
    os.environ["MLX_OMARCHY_SDPA_AUTO_CHUNK_BYTES"] = "4096"
    got_zero = base.quantized_scaled_dot_product_attention(
        q, qk, qv, scale=scale, mask=all_false, group_size=64, bits=8
    )
    mx.eval(got_zero)
    assert mx.all(mx.isfinite(got_zero)).item()
    assert mx.max(mx.abs(got_zero)).item() == 0.0
""",
        patched_032_site,
    )


def test_exact_greedy_64_parity_dense_and_qwen4_hybrid(patched_032_site):
    _run_patched(
        r"""
import os, sys, types
from types import SimpleNamespace
pkg = types.ModuleType('mlx_lm'); pkg.__path__ = [sys.argv[1]]; sys.modules['mlx_lm'] = pkg
""" + _PROV_SNIPPET + r"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import BatchGenerator, generate_step
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchQuantizedKVCache,
    CacheList,
    KVCache,
    LRUPromptCache,
    QuantizedKVCache,
)


class TinyAttentionBlock(nn.Module):
    def __init__(self, d=64, hq=4, hkv=2, hd=64):
        super().__init__()
        self.hq, self.hkv, self.hd = hq, hkv, hd
        self.scale = hd ** -0.5
        self.norm1 = nn.RMSNorm(d)
        self.q_proj = nn.Linear(d, hq * hd, bias=False)
        self.k_proj = nn.Linear(d, hkv * hd, bias=False)
        self.v_proj = nn.Linear(d, hkv * hd, bias=False)
        self.o_proj = nn.Linear(hq * hd, d, bias=False)
        self.rope = nn.RoPE(hd)
        self.norm2 = nn.RMSNorm(d)
        self.w1 = nn.Linear(d, d * 2, bias=False)
        self.w2 = nn.Linear(d * 2, d, bias=False)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, L, self.hq, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, self.hkv, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, self.hkv, self.hd).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        q, k = self.rope(q, offset=off), self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        x = x + self.o_proj(out)
        return x + self.w2(nn.silu(self.w1(self.norm2(x))))


class TinyGQAModel(nn.Module):
    def __init__(self, vocab=96, d=64, n_layers=2, hq=4, hkv=2, hd=64):
        super().__init__()
        self.args = SimpleNamespace(
            num_hidden_layers=n_layers,
            num_attention_heads=hq,
            num_key_value_heads=hkv,
            head_dim=hd,
            hidden_size=d,
            vocab_size=vocab,
        )
        self.embed = nn.Embedding(vocab, d)
        self.layers = [TinyAttentionBlock(d, hq, hkv, hd) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def __call__(self, x, cache=None):
        h = self.embed(x)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask=mask, cache=c)
        return self.lm_head(self.norm(h))


class TinyQwen4HybridModel(nn.Module):
    # Mimics qwen4_exp: layer 0 = ArraysCache linear recurrent layer,
    # layer 1 = CacheList(KVCache(), KVCache()) with _omarchy_indexer=True
    # and 4D bool QSA selection mask.

    def __init__(self, vocab=96, d=64, hq=4, hkv=2, hd=64, idx_dim=32):
        super().__init__()
        self.args = SimpleNamespace(
            text=SimpleNamespace(
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],
                num_attention_heads=hq,
                num_key_value_heads=hkv,
                head_dim=hd,
                hidden_size=d,
                vocab_size=vocab,
                indexer_head_dim=idx_dim,
                indexer_kv_heads=1,
            )
        )
        self.embed = nn.Embedding(vocab, d)
        self.lin_proj = nn.Linear(d, d, bias=False)
        self.lin_norm = nn.RMSNorm(d)
        self.attn = TinyAttentionBlock(d, hq, hkv, hd)
        self.idx_proj = nn.Linear(d, idx_dim, bias=False)
        self.norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.layers = [self.lin_proj, self.attn]

    def make_cache(self):
        return [ArraysCache(2), CacheList(KVCache(), KVCache())]

    def __call__(self, x, cache=None):
        B, S = x.shape
        h = self.embed(x)
        if cache is None:
            cache = [None, None]
        lin_cache, attn_cl = cache[0], cache[1]
        # Layer 0: simple masked EMA recurrent state using ArraysCache(2)
        ssm_mask = create_ssm_mask(h, lin_cache)
        u = self.lin_proj(self.lin_norm(h))
        if ssm_mask is not None:
            u = mx.where(ssm_mask[..., None], u, 0.0)
        state = lin_cache[0] if (lin_cache is not None and lin_cache[0] is not None) else mx.zeros((B, u.shape[-1]), dtype=u.dtype)
        outs = []
        for t in range(S):
            if ssm_mask is not None:
                m_t = ssm_mask[:, t : t + 1]
                next_state = 0.85 * state + 0.15 * u[:, t, :]
                state = mx.where(m_t, next_state, state)
            else:
                state = 0.85 * state + 0.15 * u[:, t, :]
            outs.append(state[:, None, :])
        if lin_cache is not None:
            lin_cache[0] = state
            lin_cache[1] = mx.zeros((B, 1), dtype=u.dtype)
        h = h + 0.25 * mx.concatenate(outs, axis=1)

        # Layer 1: attention KV cache + unquantized _omarchy_indexer cache
        kv_cache = attn_cl[0] if attn_cl is not None else None
        idx_cache = attn_cl[1] if attn_cl is not None else None
        mask = create_attention_mask(h, kv_cache)
        if idx_cache is not None:
            idx_cache._omarchy_indexer = True
            ik = self.idx_proj(h)[:, None, :, :]
            keys_all = idx_cache.update_and_fetch(ik, ik)[0]
            n = keys_all.shape[2]
            # Write directly to idx_cache.values just like QSAIndexer._update_cache!
            idx_cache.values[..., n - S : n, :] = keys_all[..., n - S : n, :] * 0.5
            # When context exceeds 16 tokens, build a 4D bool causal/left-pad mask
            # (mimicking Qwen4 QSA _key_mask) to exercise 4D bool masks in both
            # dense and quantized SDPA.
            if n > 16 and isinstance(mask, str):
                q_i = mx.arange(n - S, n)[:, None]
                k_j = mx.arange(n)[None, :]
                mask = mx.broadcast_to(k_j <= q_i, (B, 1, S, n))
        h = self.attn(h, mask=mask, cache=kv_cache)
        return self.lm_head(self.norm(h))


def greedy_single(model, prompt, max_tokens=64, prefill_step_size=16, kv_bits=None, quantized_kv_start=0):
    out = []
    for tok, _ in generate_step(
        mx.array(prompt, dtype=mx.uint32),
        model,
        max_tokens=max_tokens,
        prefill_step_size=prefill_step_size,
        kv_bits=kv_bits,
        kv_group_size=64,
        quantized_kv_start=quantized_kv_start,
    ):
        out.append(int(tok))
    return out


def greedy_batch(model, prompts, max_tokens=64, prefill_step_size=16, kv_bits=None,
                 quantized_kv_start=0, max_active_tokens=None, caches=None):
    gen = BatchGenerator(
        model,
        max_tokens=max_tokens,
        completion_batch_size=4,
        prefill_batch_size=4,
        prefill_step_size=prefill_step_size,
        kv_bits=kv_bits,
        kv_group_size=64,
        quantized_kv_start=quantized_kv_start,
        max_active_tokens=max_active_tokens,
    )
    uids = gen.insert(prompts, max_tokens=[max_tokens] * len(prompts), caches=caches)
    tokens_by_uid = {u: [] for u in uids}
    final_caches = {}
    max_concurrent = 0
    try:
        while True:
            pr, gr = gen.next()
            cur_active = len(gen._prompt_batch) + len(gen._generation_batch)
            if cur_active > max_concurrent:
                max_concurrent = cur_active
            for r in gr:
                tokens_by_uid[r.uid].append(int(r.token))
                if r.finish_reason is not None:
                    final_caches[r.uid] = r.prompt_cache
            if not pr and not gr:
                break
    finally:
        gen.close()
    return [tokens_by_uid[u] for u in uids], [final_caches[u] for u in uids], max_concurrent


mx.random.seed(42)
model = TinyGQAModel()
mx.eval(model.parameters())

prompts = [
    [(i * 7 + 3) % 90 + 1 for i in range(19)],
    [(i * 11 + 5) % 90 + 1 for i in range(31)],
    [(i * 13 + 7) % 90 + 1 for i in range(47)],
    [(i * 17 + 9) % 90 + 1 for i in range(63)],
]

# 1) BF16 exact greedy-64 parity with chunked prefill + graceful concurrency cap
ref_bf16 = [greedy_single(model, pr, 64, prefill_step_size=16) for pr in prompts]
got_bf16, _, max_conc = greedy_batch(
    model, prompts, 64, prefill_step_size=16, max_active_tokens=180
)
assert max_conc < 4, f"expected graceful cap < 4 concurrent, got {max_conc}"
for idx in range(4):
    assert len(got_bf16[idx]) == 64
    assert got_bf16[idx] == ref_bf16[idx], f"BF16 seq {idx} mismatch"

# 2) Q8 and Q4 exact greedy-64 parity (equal-step chunking, quantized_kv_start=0)
# Note: when prompt_len <= prefill_step_size, both single and batched quantize
# after the prompt's prefill pass at the exact same token boundary!
for bits in (8, 4):
    ref_q = [
        greedy_single(model, pr, 64, prefill_step_size=64, kv_bits=bits, quantized_kv_start=0)
        for pr in prompts
    ]
    got_q, caches_q, _ = greedy_batch(
        model, prompts, 64, prefill_step_size=64, kv_bits=bits, quantized_kv_start=0
    )
    for idx in range(4):
        assert len(got_q[idx]) == 64
        assert got_q[idx] == ref_q[idx], f"Q{bits} seq {idx} mismatch"
        assert all(isinstance(c, QuantizedKVCache) and c.bits == bits for c in caches_q[idx])

# 3) Mid-stream quantization (quantized_kv_start=40) + LRUPromptCache extract & re-merge
got_mid, caches_mid, _ = greedy_batch(
    model, prompts, 64, prefill_step_size=16, kv_bits=8, quantized_kv_start=40
)
for idx in range(4):
    assert len(got_mid[idx]) == 64
    assert all(isinstance(c, QuantizedKVCache) and c.bits == 8 for c in caches_mid[idx])

lru = LRUPromptCache(max_size=8)
lru.insert_cache("m", prompts[0] + got_mid[0], caches_mid[0])
hit_cache, rest = lru.fetch_nearest_cache("m", prompts[0] + [1, 2, 3])
assert hit_cache is not None and len(rest) == 3
assert all(isinstance(c, QuantizedKVCache) for c in hit_cache)
# Re-merge an LRU quantized hit alongside a fresh unquantized request!
got_reuse, _, _ = greedy_batch(
    model,
    [rest, prompts[1]],
    16,
    prefill_step_size=16,
    kv_bits=8,
    quantized_kv_start=0,
    caches=[hit_cache, None],
)
assert all(len(seq) == 16 for seq in got_reuse)

# 4) Qwen4-shaped hybrid model exact greedy-64 parity under Q8 and Q4
mx.random.seed(99)
hybrid = TinyQwen4HybridModel()
mx.eval(hybrid.parameters())

for bits in (8, 4):
    ref_h = [
        greedy_single(hybrid, pr, 64, prefill_step_size=64, kv_bits=bits, quantized_kv_start=0)
        for pr in prompts
    ]
    got_h, caches_h, _ = greedy_batch(
        hybrid, prompts, 64, prefill_step_size=64, kv_bits=bits, quantized_kv_start=0
    )
    for idx in range(4):
        assert len(got_h[idx]) == 64
        assert got_h[idx] == ref_h[idx], f"Qwen4-hybrid Q{bits} seq {idx} mismatch"
        assert isinstance(caches_h[idx][0], ArraysCache)
        cl = caches_h[idx][1]
        assert isinstance(cl, CacheList)
        assert isinstance(cl[0], QuantizedKVCache) and cl[0].bits == bits
        assert isinstance(cl[1], KVCache) and getattr(cl[1], "_omarchy_indexer", False)
""",
        patched_032_site,
    )


def test_32k4_budget_prefill_step_admission_and_server_contract(patched_032_site):
    _run_patched(
        r"""
import os, sys, types
from types import SimpleNamespace
pkg = types.ModuleType('mlx_lm'); pkg.__path__ = [sys.argv[1]]; sys.modules['mlx_lm'] = pkg
""" + _PROV_SNIPPET + r"""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import (
    BatchGenerator,
    _omarchy_admit_count,
    _omarchy_batch_prefill_step,
    _omarchy_model_kv_bytes_per_token,
)
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.server import ResponseGenerator

# 1) Qwen4-35B-A3B geometry KV bytes/token compression check
qwen4_stub = SimpleNamespace(
    args=SimpleNamespace(
        text=SimpleNamespace(
            num_hidden_layers=40,
            layer_types=(
                ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10
            ),
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            hidden_size=2048,
            indexer_head_dim=128,
            indexer_kv_heads=1,
        )
    )
)
b_bf16 = _omarchy_model_kv_bytes_per_token(qwen4_stub, kv_bits=None)
b_q8 = _omarchy_model_kv_bytes_per_token(qwen4_stub, kv_bits=8, kv_group_size=64)
b_q4 = _omarchy_model_kv_bytes_per_token(qwen4_stub, kv_bits=4, kv_group_size=64)
# 10 full-attn layers: BF16 attn=2*2*256*2=2048 B + idx=2*1*128*2=512 B => 25600 B/tok
assert b_bf16 == 25600, b_bf16
# Q8 attn=2*2*(256+4*4)=1088 B + idx=512 B => 16000 B/tok (1.60x total, 1.88x attn)
assert b_q8 == 16000, b_q8
# Q4 attn=2*2*(128+4*4)=576 B + idx=512 B => 10880 B/tok (2.35x total, 3.56x attn)
assert b_q4 == 10880, b_q4

# 2) 32K/4 chunked prefill bounds score matrix strictly under Vulkan 2 GiB range
step_32k4 = _omarchy_batch_prefill_step(
    requested=2048,
    batch_size=4,
    context_tokens=32768,
    headroom_bytes=20 * (1 << 30),
    score_heads=16,
    max_score_bytes=1 << 30,
)
assert step_32k4 <= 64, f"32K/4 step {step_32k4} too large"
assert 4 * 16 * step_32k4 * 32768 * 4 <= (1 << 30)

# 3) Graceful concurrency cap on 4 x 32K requests under tight KV budget
# Budget = 2.0 GiB: BF16 32K/req ~ 0.85 GiB -> admits 2, queues 2 (no OOM/generation_failed!)
# Q4 32K/req ~ 0.36 GiB -> admits all 4 concurrently!
req_32k = [32768 + 512] * 4
budget_2gib = 2 * (1 << 30)
n_bf16 = _omarchy_admit_count(
    max_new=4, active_count=0, active_committed_tokens=0, active_unallocated_tokens=0,
    pending_tokens=req_32k, kv_bytes_per_token=b_bf16, kv_budget_bytes=budget_2gib,
)
n_q4 = _omarchy_admit_count(
    max_new=4, active_count=0, active_committed_tokens=0, active_unallocated_tokens=0,
    pending_tokens=req_32k, kv_bytes_per_token=b_q4, kv_budget_bytes=budget_2gib,
)
assert n_bf16 == 2, f"expected 2 BF16 admitted under 2 GiB, got {n_bf16}"
assert n_q4 == 4, f"expected 4 Q4 admitted under 2 GiB, got {n_q4}"

# When 2 BF16 sequences are active, 0 more are admitted until one retires.
assert _omarchy_admit_count(
    max_new=2, active_count=2, active_committed_tokens=2 * (32768 + 512),
    active_unallocated_tokens=0, pending_tokens=req_32k[:2],
    kv_bytes_per_token=b_bf16, kv_budget_bytes=budget_2gib,
) == 0

# Deadlock-free guarantee: even if 1 request exceeds budget, idle server admits 1.
assert _omarchy_admit_count(
    max_new=4, active_count=0, active_committed_tokens=0, active_unallocated_tokens=0,
    pending_tokens=[131072], kv_bytes_per_token=b_bf16, kv_budget_bytes=budget_2gib,
) == 1

# 4) Server batching contract: kv_bits in (None, 4, 8) stays batchable; unsupported width falls back.
rg = ResponseGenerator.__new__(ResponseGenerator)
rg.model_provider = SimpleNamespace(
    is_batchable=True,
    cli_args=SimpleNamespace(kv_bits=None),
)
req_args = SimpleNamespace(seed=None)
assert rg._is_batchable(req_args) is True
rg.model_provider.cli_args.kv_bits = 8
assert rg._is_batchable(req_args) is True
rg.model_provider.cli_args.kv_bits = 4
assert rg._is_batchable(req_args) is True
rg.model_provider.cli_args.kv_bits = 2
assert rg._is_batchable(req_args) is False
# Env fallback when CLI kv_bits is None
rg.model_provider.cli_args.kv_bits = None
os.environ["MLX_OMARCHY_KV_BITS"] = "8"
assert rg._effective_kv_bits() == 8 and rg._is_batchable(req_args) is True
os.environ.pop("MLX_OMARCHY_KV_BITS", None)
# Seeded request still routes single-sequence
assert rg._is_batchable(SimpleNamespace(seed=123)) is False

# 5) End-to-end simulated OOM guard: prove BatchGenerator + chunked prefill + Q4 KV
# + graceful cap stays strictly within a tight simulated Vulkan score+KV limit across
# 4 concurrent requests where unchunked/unbounded stock would blow the ceiling.
class GuardedModel(nn.Module):
    def __init__(self, score_ceiling_bytes, kv_ceiling_bytes):
        super().__init__()
        self.score_ceiling = score_ceiling_bytes
        self.kv_ceiling = kv_ceiling_bytes
        self.args = SimpleNamespace(
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            hidden_size=64,
            vocab_size=64,
        )
        self.embed = nn.Embedding(64, 64)
        self.q = nn.Linear(64, 8 * 64, bias=False)
        self.k = nn.Linear(64, 2 * 64, bias=False)
        self.v = nn.Linear(64, 2 * 64, bias=False)
        self.o = nn.Linear(8 * 64, 64, bias=False)
        self.head = nn.Linear(64, 64, bias=False)
        self.layers = [self.o]
        self.peak_step_tokens = 0
        self.peak_kv_bytes = 0

    def __call__(self, x, cache=None):
        B, L = x.shape
        self.peak_step_tokens = max(self.peak_step_tokens, B * L)
        h = self.embed(x)
        c = cache[0] if cache else None
        mask = create_attention_mask(h, c) if c is not None else "causal"
        q = self.q(h).reshape(B, L, 8, 64).transpose(0, 2, 1, 3)
        k = self.k(h).reshape(B, L, 2, 64).transpose(0, 2, 1, 3)
        v = self.v(h).reshape(B, L, 2, 64).transpose(0, 2, 1, 3)
        if c is not None:
            k, v = c.update_and_fetch(k, v)
            self.peak_kv_bytes = max(self.peak_kv_bytes, c.nbytes)
            if c.nbytes > self.kv_ceiling:
                raise RuntimeError("simulated KV OOM -> generation_failed")
        S = k[0].shape[2] if isinstance(k, (tuple, list)) else k.shape[2]
        if L > 1 and B * 8 * L * S * 4 > self.score_ceiling:
            raise RuntimeError("simulated refuse_unbindable_scores -> generation_failed")
        out = scaled_dot_product_attention(q, k, v, cache=c, scale=64 ** -0.5, mask=mask)
        return self.head(self.o(out.transpose(0, 2, 1, 3).reshape(B, L, -1)))

mx.random.seed(7)
# 4 prompts x 128 tokens in bf16:
# - Unchunked B=4,L=128,S=128 f32 scores = 4*8*128*128*4 = 2 MiB > 512 KiB ceiling.
# - Uncapped B=4 bf16 KV (step=256) = 2*4*2*256*64*2 = 512 KiB > 320 KiB ceiling.
# With chunked prefill + Q4 KV + graceful concurrency cap (max_active_tokens=300),
# at most 2 sequences run concurrently (chunk 1 <= 256 KiB, compressed Q4 KV <= 80 KiB)
# and per-step score matrix stays <= 512 KiB, so all 4 requests complete cleanly!
os.environ["MLX_OMARCHY_SDPA_AUTO_CHUNK_BYTES"] = str(512 * 1024)
guarded = GuardedModel(score_ceiling_bytes=512 * 1024, kv_ceiling_bytes=320 * 1024)
guarded.set_dtype(mx.bfloat16)
mx.eval(guarded.parameters())

prompts_4 = [[(i * 3 + r) % 60 + 1 for i in range(128)] for r in range(4)]
gen = BatchGenerator(
    guarded,
    max_tokens=16,
    completion_batch_size=4,
    prefill_batch_size=4,
    prefill_step_size=2048,
    kv_bits=4,
    kv_group_size=64,
    quantized_kv_start=0,
    max_active_tokens=300,
)
uids = gen.insert(prompts_4, max_tokens=[16] * 4)
done = {u: [] for u in uids}
final_kv_bytes = []
try:
    while True:
        pr, gr = gen.next()
        for r in gr:
            done[r.uid].append(int(r.token))
            if r.finish_reason is not None:
                final_kv_bytes.append(r.prompt_cache[0].nbytes)
        if not pr and not gr:
            break
finally:
    gen.close()

assert all(len(done[u]) == 16 for u in uids), "all 4 requests must finish without generation_failed"
assert guarded.peak_step_tokens <= 128, f"expected chunked prefill, got peak_step_tokens={guarded.peak_step_tokens}"
# Extracted Q4 KV per 144-token sequence is ~2*2*144*(32+4) = 20.7 KiB vs 73.7 KiB bf16 (>3.5x smaller).
assert max(final_kv_bytes) < 32 * 1024, f"expected Q4 compressed KV, got {final_kv_bytes}"
""",
        patched_032_site,
    )
