# SPDX-License-Identifier: Apache-2.0
# Copyright 2025 Antgroup and The HuggingFace Inc. team.
# MLX port; modified by mlx-omarchy contributors.
"""Chunked sparse attention (CSA) for Ling-3.3-flash: MLX port of the
``BailingCSAIndexer`` indexer and the CSA branch of
``BailingMoeV3MultiLatentAttention`` (HF revision dc830a57 of
``modeling_bailing_moe_v3_3.py``, text-only).

Contract
--------
``CSAAttention(args)`` mirrors the upstream layer with the checkpoint
attribute names (``q_a_proj``, ``kv_a_proj_with_mqa``, ``indexer.wk_gate_ape``,
``w_kc``, ``w_vc``, ``dense``, ...).  ``__call__(x, cache=None)`` consumes
``[B, T, hidden]`` and returns ``[B, T, hidden]``.  ``cache`` is an MLX-LM
style KV cache exposing ``.offset`` and ``.update_and_fetch(keys, values)``:
the main latent key ``[B, 1, T, kv_lora_rank + qk_rope_head_dim]`` and the
indexer feature record ``[B, 1, T, 2 * rope + index_head_dim + index_head_dim]``
(cos, sin, raw ``wk``, ``wk_gate``) are stored as the key/value pair so a
single cache serves both the attention and the selection.

Geometry
--------
Upstream compresses ``ratio`` consecutive tokens into one indexer key
(learned softmax-weighted pooling, LayerNorm, leading-channel RoPE at the
block's first position) and keeps, per query row, the ``index_topk // ratio``
best-scoring complete blocks plus every token the row may still legally see
outside those blocks (the trailing incomplete tail and the row's own partial
block).  Sequences shorter than ``(budget + 1) * ratio`` tokens skip the
indexer entirely and run dense causal attention ("short path"); longer ones
use the selection ("long path").

The long path never materialises a ``[B, H, T, total]`` score tensor.  Each
row's kept-token set is bounded: at most ``budget * ratio`` block tokens plus
``ratio`` partial/tail slots, so exact attention runs on gathered
``[B, chunk, K, D]`` key/value slices (softmax over exactly the visible kept
set - identical to upstream's min-masked dense softmax).  Rows are processed
in chunks capped by both ``row_chunk`` and an 8M-element fp32 budget per step
(scores and gathered keys), so materialisations stay bounded at any context
length; scoring, top-k and gathering are all single device ops per chunk with
no per-token host round-trips.

Deviations from the torch reference (all no-ops on contiguous text):
* Contiguous causal geometry only: every row's anchor is the first visible
  token, which for unpadded text is position 0, so the per-anchor batch loop
  of upstream collapses into batched device ops.  Left padding, packed
  segments and the block-diagonal masks they imply are not supported.
* Top-k uses ``argpartition`` + a descending re-sort; an exact score tie
  straddling the ``budget``-th boundary can select a different block than
  ``torch.topk`` does.  A measure-zero event for real weights, which the
  oracle tests rely on.
* ``rope_scaling`` must be ``None``/``default`` (the shipped config); the
  yarn ``mscale_all_dim`` rescaling of the attention scale is still applied.
* ``attention_dropout`` is stored but never applied (inference module).
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "DEFAULT_ROW_CHUNK",
    "CSAAttention",
    "CSAIndexer",
    "RMSNorm",
    "yarn_get_mscale",
]

DEFAULT_ROW_CHUNK = 256

# Per-step fp32 materialisation budget (elements).  Both hot loops derive
# their row-chunk from it per call: indexer scores [B, chunk, H, count] and
# the sparse gather's [B, chunk, K, kv+rope] keys.
_SCORE_BUDGET_ELEMENTS = 8 * 1024 * 1024

_F32_MIN = mx.finfo(mx.float32).min


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """Upstream ``yarn_get_mscale`` used for the attention-scale rescaling."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _rotate_pairs(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Interleaved RoPE: one frequency per adjacent channel pair."""
    half = x.shape[-1] // 2
    pairs = x.reshape(*x.shape[:-1], half, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    pair_cos, pair_sin = cos[..., :half], sin[..., :half]
    rotated = mx.stack(
        [even * pair_cos - odd * pair_sin, odd * pair_cos + even * pair_sin],
        axis=-1,
    )
    return rotated.reshape(x.shape)


def _apply_rot(
    x: mx.array,
    cos: mx.array,
    sin: mx.array,
    rotary_dim: int,
    interleave: bool,
) -> mx.array:
    """Rotate the leading ``rotary_dim`` channels of ``x``.

    ``cos``/``sin`` broadcast against ``x``'s trailing shape, e.g. ``x`` is
    ``[B, H, S, D]`` with ``cos`` ``[B, 1, S, rotary_dim]`` or ``[1, S,
    rotary_dim]``.
    """
    rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
    if interleave:
        rot = _rotate_pairs(rot, cos, sin)
    else:
        rot = rot * cos + rotate_half(rot) * sin
    return mx.concatenate([rot, rest], axis=-1)


def _cos_sin(
    theta: float,
    rope_dim: int,
    positions: mx.array,
    dtype,
    attention_scaling: float = 1.0,
):
    """Upstream default RoPE tables: ``cos/sin`` of ``cat(freqs, freqs)``."""
    inv_freq = 1.0 / (
        theta ** (mx.arange(0, rope_dim, 2, dtype=mx.float32) / rope_dim)
    )
    freqs = positions[:, None].astype(mx.float32) * inv_freq[None, :]
    emb = mx.concatenate([freqs, freqs], axis=-1)
    return (
        (emb.cos() * attention_scaling).astype(dtype),
        (emb.sin() * attention_scaling).astype(dtype),
    )


class RMSNorm(nn.Module):
    """``BailingMoeV3RMSNorm``: weight * (x / rms), fp32 statistics."""

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class CSAIndexer(nn.Module):
    """Token-selection indexer (``BailingCSAIndexer``), contiguous causal.

    ``__call__(x, q_lora, cos, sin, features, total)`` returns the kept
    block ids per query row, ``[B, T, budget]`` int32, or ``None`` when the
    sequence is short enough that every visible token stays in the budget
    (dense causal attention).  ``selection_mask`` materialises the dense
    boolean keep mask of a selection; it is a semantics bridge for tests and
    debugging, not part of the fast attention path.
    """

    def __init__(self, args, row_chunk: int = DEFAULT_ROW_CHUNK):
        super().__init__()
        self.ratio = args.index_compress_ratio
        self.budget = args.index_topk // self.ratio
        self.heads = args.index_n_heads
        self.dim = args.index_head_dim
        self.rotary_dim = args.qk_rope_head_dim
        self.interleave = args.indexer_rope_interleave
        self.row_chunk = row_chunk
        self.wq_b = nn.Linear(
            args.q_lora_rank or args.hidden_size, self.heads * self.dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.dim, bias=False)
        self.weights_proj = nn.Linear(args.hidden_size, self.heads, bias=False)
        eps = args.index_k_norm_eps or args.rms_norm_eps
        if args.index_k_norm_type == "LayerNorm":
            self.k_norm = nn.LayerNorm(self.dim, eps=eps)
        else:
            self.k_norm = RMSNorm(self.dim, eps=eps)
        self.wk_gate = None
        self.wk_gate_ape = None
        if args.index_weighted_pooling:
            self.wk_gate = nn.Linear(args.hidden_size, self.dim, bias=False)
            self.wk_gate_ape = mx.zeros((self.ratio, self.dim))

    def cache_features(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        """Per-token feature record ``[B, 1, T, 2*rotary_dim + 2*dim]``.

        Stored raw (un-pooled) in the KV cache so the trailing unfinished
        block can be re-pooled on every call, exactly like upstream storing
        ``cache_features`` output through ``Cache.update``.
        """
        batch = x.shape[0]
        cos_b = mx.broadcast_to(cos, (batch, cos.shape[-2], cos.shape[-1]))
        sin_b = mx.broadcast_to(sin, (batch, sin.shape[-2], sin.shape[-1]))
        fields = [cos_b, sin_b, self.wk(x)]
        if self.wk_gate is not None:
            fields.append(self.wk_gate(x))
        return mx.concatenate(fields, axis=-1)[:, None]

    def _pool(self, features: mx.array, count: int) -> mx.array:
        """Pool the ``count`` complete blocks of ``features`` -> ``[B, count, dim]``."""
        r, d = self.ratio, self.rotary_dim
        batch = features.shape[0]
        blocks = features[:, 0, : count * r].reshape(batch, count, r, -1)
        cos_blk = blocks[:, :, 0, :d]
        sin_blk = blocks[:, :, 0, d : 2 * d]
        raw = blocks[..., 2 * d : 2 * d + self.dim]
        if self.wk_gate is None:
            pooled = raw.astype(mx.float32).mean(axis=2)
        else:
            logits = blocks[..., 2 * d + self.dim :].astype(mx.float32) + self.wk_gate_ape.astype(
                mx.float32
            )
            pooled = (raw.astype(mx.float32) * mx.softmax(logits, axis=2)).sum(axis=2)
        keys = self.k_norm(pooled.astype(raw.dtype))
        return _apply_rot(keys, cos_blk, sin_blk, self.rotary_dim, self.interleave)

    def __call__(
        self,
        x: mx.array,
        q_lora: mx.array,
        cos: mx.array,
        sin: mx.array,
        features: mx.array,
        total: int,
    ):
        batch, length = x.shape[:2]
        r = self.ratio
        if total < (self.budget + 1) * r:
            return None

        count = total // r  # single anchor: first visible token == 0
        queries = self.wq_b(q_lora).reshape(batch, length, self.heads, self.dim)
        queries = queries.transpose(0, 2, 1, 3)
        queries = _apply_rot(
            queries, cos[None], sin[None], self.rotary_dim, self.interleave
        )
        weights = self.weights_proj(x).astype(mx.float32)  # [B, T, H]
        keys_blk = self._pool(features, count).astype(mx.float32)

        ends = mx.arange(1, count + 1, dtype=mx.int32) * r
        step = max(
            1,
            min(
                self.row_chunk,
                _SCORE_BUDGET_ELEMENTS // (batch * self.heads * count),
            ),
        )
        picked = []
        for s in range(0, length, step):
            e = min(s + step, length)
            q_c = queries[:, :, s:e].astype(mx.float32)
            scores = mx.einsum("bhqd,bkd->bqhk", q_c, keys_blk)  # [B, chunk, H, count]
            scores = mx.maximum(scores, 0.0)
            scores = (scores * weights[:, s:e, :, None]).sum(axis=2)  # [B, chunk, count]
            qpos = (total - length + s) + mx.arange(e - s, dtype=mx.int32)
            complete = ends[None, :] <= (qpos + 1)[:, None]  # [chunk, count]
            scores = mx.where(complete[None, :, :], scores, -mx.inf)
            part = mx.argpartition(-scores, self.budget - 1, axis=-1)[
                ..., : self.budget
            ]
            order = mx.argsort(mx.take_along_axis(-scores, part, axis=-1), axis=-1)
            picked.append(mx.take_along_axis(part, order, axis=-1))
        return mx.concatenate(picked, axis=1)

    def selection_mask(self, sel: mx.array, total: int) -> mx.array:
        """Dense boolean keep ``[B, T, total]`` of a sparse ``sel``."""
        if sel is None:
            raise ValueError("selection_mask needs a sparse selection, not None")
        ids = sel
        length = ids.shape[1]
        r = self.ratio
        qpos = (total - length) + mx.arange(length, dtype=mx.int32)
        keys = mx.arange(total, dtype=mx.int32)
        past = keys[None, None, :] <= qpos[None, :, None]  # [1, T, total]
        early = qpos < self.budget * r
        blk_of_key = keys // r
        picked = mx.any(
            blk_of_key[None, None, :, None] == ids[:, :, None, :], axis=-1
        )  # [B, T, total]
        cur = blk_of_key[None, None, :] == (qpos // r)[None, :, None]
        partial = ((qpos + 1) % r != 0)[None, :, None] & cur
        keep = past & (picked | partial)
        return mx.where(early[None, :, None], past, keep)


class CSAAttention(nn.Module):
    """Latent MLA with chunked-sparse token selection (Ling-3.3-flash).

    ``args`` exposes the original text-config names (``hidden_size``,
    ``num_attention_heads``, ``q_lora_rank``, ``kv_lora_rank``,
    ``qk_nope_head_dim``, ``qk_rope_head_dim``, ``qk_head_dim``,
    ``v_head_dim``, ``rope_theta``, ``rope_interleave``, ``rope_scaling``,
    ``rms_norm_eps``, ``use_qkv_bias``, ``attention_dropout``,
    ``gated_attention_proj_granularity_type``, ``index_*``, ...).
    """

    def __init__(self, args, row_chunk: int = DEFAULT_ROW_CHUNK):
        super().__init__()
        self.row_chunk = row_chunk
        self.hidden_size = args.hidden_size
        self.num_heads = args.num_attention_heads
        self.q_lora_rank = args.q_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = args.qk_head_dim
        self.kv_lora_rank = args.kv_lora_rank
        self.v_head_dim = args.v_head_dim
        self.rope_theta = args.rope_theta
        self.rope_interleave = args.rope_interleave
        self.attention_dropout = args.attention_dropout
        self.is_causal = True
        self.num_key_value_groups = 1

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=args.use_qkv_bias,
            )
        else:
            self.q_a_proj = nn.Linear(
                self.hidden_size, self.q_lora_rank, bias=args.use_qkv_bias
            )
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, args.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=args.use_qkv_bias,
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, args.rms_norm_eps)

        self.indexer = None
        if args.index_compress_ratio > 1:
            self.indexer = CSAIndexer(args, row_chunk=row_chunk)
            self.w_kc = (
                mx.random.normal(
                    (self.num_heads, self.qk_nope_head_dim, self.kv_lora_rank)
                )
                * args.initializer_range
            )
            self.w_vc = (
                mx.random.normal(
                    (self.num_heads, self.kv_lora_rank, self.v_head_dim)
                )
                * args.initializer_range
            )
        else:
            self.kv_b_proj = nn.Linear(
                self.kv_lora_rank,
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                bias=False,
            )

        self.g_proj = None
        granularity = args.gated_attention_proj_granularity_type
        self.gate_granularity = granularity
        if granularity == "head_wise":
            self.g_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        elif granularity == "element_wise":
            self.g_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.v_head_dim, bias=False
            )
        elif granularity is not None:
            raise ValueError(f"unknown gated_attention_proj granularity {granularity!r}")

        self.dense = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=args.use_qkv_bias,
        )

        self.scale = self.qk_head_dim ** -0.5
        rope_scaling = getattr(args, "rope_scaling", None)
        if rope_scaling is not None:
            rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
            if rope_type not in (None, "default"):
                raise NotImplementedError(
                    f"rope_scaling rope_type {rope_type!r} is not supported"
                )
            mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)
            factor = rope_scaling.get("factor", 1.0)
            if mscale_all_dim:
                mscale = yarn_get_mscale(factor, mscale_all_dim)
                self.scale = self.scale * mscale * mscale

    def _attend_dense(self, query, key, value):
        out = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=self.scale, mask="causal"
        )
        return out.transpose(0, 2, 1, 3)  # [B, T, H, v]

    def _attend_sparse(self, query, key, sel, total, offset, length):
        """Exact attention over each row's bounded kept-token set.

        ``query`` is ``[B, H, T, kv+rope]``; ``key`` the cached latent key
        ``[B, 1, total, kv+rope]`` (head axis squeezed); ``sel`` the indexer's
        kept block ids ``[B, T, budget]``.
        """
        r = self.indexer.ratio
        budget = self.indexer.budget
        slots_a = budget * r
        slots_b = r
        batch = sel.shape[0]
        step = max(
            1,
            min(
                self.row_chunk,
                _SCORE_BUDGET_ELEMENTS
                // (
                    batch
                    * (slots_a + slots_b)
                    * (self.kv_lora_rank + self.qk_rope_head_dim)
                ),
            ),
        )
        key_rows = key.reshape(batch * total, -1)
        batch_base = (mx.arange(batch, dtype=mx.int32) * total)[:, None, None]
        outs = []
        for s in range(0, length, step):
            e = min(s + step, length)
            q_c = query[:, :, s:e]
            qpos = (offset + s) + mx.arange(e - s, dtype=mx.int32)

            # Block slots: picked blocks for late rows, a plain identity
            # arange for early rows (they keep every visible token, all of
            # which lies below budget*ratio).
            ids = sel[:, s:e]
            blk_tok = (
                ids[:, :, :, None] * r + mx.arange(r, dtype=mx.int32)
            ).reshape(ids.shape[0], e - s, slots_a)
            identity = mx.arange(slots_a, dtype=mx.int32)
            early = qpos < slots_a
            tok_a = mx.where(
                early[None, :, None], identity[None, None, :], blk_tok
            )
            mask_a = tok_a <= qpos[None, :, None]

            # Partial/tail slots: the row's own current block prefix, and the
            # trailing tail once past it.  A COMPLETE current block (the row
            # sits on its last token) competes in the top-k like any other
            # block: it is kept only when picked, and then deduplicated
            # against the block slots.  Early rows drop these slots (identity
            # already covers them).
            cur0 = (qpos // r) * r
            avail = (qpos + 1) - cur0  # in [1, r]
            slot = mx.arange(slots_b, dtype=mx.int32)
            tok_b = mx.minimum(
                cur0[None, :, None] + slot[None, None, :], total - 1
            )  # [1, chunk, slots_b]
            # For late rows there are at least budget complete blocks,
            # so top-k cannot contain an incomplete block. Complete blocks
            # are already represented by the selected block slots.
            mask_b = (
                (slot[None, None, :] < avail[None, :, None])
                & ((avail < r) & ~early)[None, :, None]
            )
            tail_shape = (batch, e - s, slots_b)
            tok = mx.concatenate([tok_a, mx.broadcast_to(tok_b, tail_shape)], axis=-1)
            msk = mx.concatenate([mask_a, mx.broadcast_to(mask_b, tail_shape)], axis=-1)
            key_g = mx.take(key_rows, batch_base + tok, axis=0)
            scores = (
                mx.einsum("bhqd,bqkd->bhqk", q_c.astype(mx.float32), key_g.astype(mx.float32))
                * self.scale
            )
            scores = mx.where(msk[:, None, :, :], scores, _F32_MIN)
            weights = mx.softmax(scores, axis=-1).astype(q_c.dtype)
            outs.append(
                mx.einsum(
                    "bhqk,bqkd->bhqd", weights, key_g[..., : self.kv_lora_rank]
                )
            )
        ctx = mx.concatenate(outs, axis=2)  # [B, H, T, kv]
        return ctx.transpose(0, 2, 1, 3)

    def __call__(self, x: mx.array, cache=None) -> mx.array:
        batch, length = x.shape[:2]
        offset = cache.offset if cache is not None else 0

        if self.q_lora_rank is None:
            q_lora = x
            q_states = self.q_proj(x)
        else:
            q_lora = self.q_a_layernorm(self.q_a_proj(x))
            q_states = self.q_b_proj(q_lora)
        q_states = q_states.reshape(
            batch, length, self.num_heads, self.qk_head_dim
        ).transpose(0, 2, 1, 3)
        q_pass = q_states[..., : self.qk_nope_head_dim]
        q_rot = q_states[..., self.qk_nope_head_dim :]

        compressed = self.kv_a_proj_with_mqa(x)
        k_pass = compressed[..., : self.kv_lora_rank]
        k_rot = compressed[..., self.kv_lora_rank :].reshape(
            batch, 1, length, self.qk_rope_head_dim
        )
        latent = self.kv_a_layernorm(k_pass)

        positions = mx.arange(offset, offset + length, dtype=mx.float32)
        cos, sin = _cos_sin(
            self.rope_theta, self.qk_rope_head_dim, positions, x.dtype
        )
        cos_b, sin_b = cos[None], sin[None]
        q_rot = _apply_rot(
            q_rot, cos_b, sin_b, self.qk_rope_head_dim, self.rope_interleave
        )
        k_rot = _apply_rot(
            k_rot, cos_b, sin_b, self.qk_rope_head_dim, self.rope_interleave
        )

        if self.indexer is not None:
            q_pass = mx.einsum("bhqd,hdr->bhqr", q_pass, self.w_kc)
            query = mx.concatenate([q_pass, q_rot], axis=-1)
            key = mx.concatenate([latent[:, None], k_rot], axis=-1)
            features = self.indexer.cache_features(x, cos, sin)
            if cache is not None:
                key, features = cache.update_and_fetch(key, features)
            total = key.shape[2]
            sel = self.indexer(x, q_lora, cos, sin, features, total)
            if sel is None:
                attn = self._attend_dense(
                    query, key, key[..., : self.kv_lora_rank]
                )
            else:
                attn = self._attend_sparse(
                    query, key[:, 0], sel, total, offset, length
                )
            attn = mx.einsum("bqhr,hrd->bqhd", attn, self.w_vc)
        else:
            kv = self.kv_b_proj(latent).reshape(
                batch,
                length,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            )
            kv = kv.transpose(0, 2, 1, 3)
            k_pass_h = kv[..., : self.qk_nope_head_dim]
            value = kv[..., self.qk_nope_head_dim :]
            key = mx.concatenate(
                [k_pass_h, mx.broadcast_to(
                    k_rot, (batch, self.num_heads, length, self.qk_rope_head_dim)
                )],
                axis=-1,
            )
            if cache is not None:
                key, value = cache.update_and_fetch(key, value)
            query = mx.concatenate([q_pass, q_rot], axis=-1)
            attn = self._attend_dense(query, key, value)

        if self.g_proj is not None:
            gate = mx.sigmoid(self.g_proj(x).astype(mx.float32)).astype(x.dtype)
            if self.gate_granularity == "head_wise":
                attn = attn * gate[:, :, :, None]
            else:
                attn = attn * gate.reshape(
                    batch, length, self.num_heads, self.v_head_dim
                )
        attn = attn.reshape(batch, length, self.num_heads * self.v_head_dim)
        return self.dense(attn)
