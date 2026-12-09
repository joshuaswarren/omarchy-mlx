# Copyright © 2026 Apple Inc.

"""DSpark multi-token-prediction draft head for Inkling 2.

Loads the checkpoint's ``mtp.safetensors`` head and runs draft + verify:
the target exposes residual taps entering the loop visits in
``mtp_config.target_layer_ids``, the draft mixes them per layer into a
cached context KV ring and proposes up to ``block_size - 1`` tokens left
to right with a Markov RNN head, and the target verifies the block in
one pass.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import BaseModelArgs


def _greedy_sampler(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


__all__ = [
    "Inkling2MTP",
    "MTPArgs",
    "load_mtp",
    "mtp_generate_step",
]


@dataclass
class MTPArgs(BaseModelArgs):
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    q_bias: bool
    o_bias: bool
    local_layer_ids: list[int]
    sliding_window_size: int
    block_size: int
    markov_rank: int
    markov_head_type: str
    target_layer_ids: list[int]
    max_position_embeddings: int = 1048576


def _mix_rmsnorm(targets: mx.array, alpha: mx.array, weight: mx.array, eps: float):
    """RMSNorm over the alpha-weighted mixture of tap features.

    ``targets`` is (rows, taps, hidden); mirrors sglang's mix_rmsnorm.
    """
    mixed = (
        targets.astype(mx.float32) * alpha.astype(mx.float32)[None, :, None]
    ).sum(1)
    inv_rms = mx.rsqrt((mixed * mixed).mean(-1, keepdims=True) + eps)
    return mixed * inv_rms * weight.astype(mx.float32)


def _rope(x: mx.array, positions: mx.array, theta: float) -> mx.array:
    """NeoX-style rotary embedding at explicit absolute positions.

    ``x`` is (B, seq, heads, head_dim); ``positions`` is (seq,).
    """
    d = x.shape[-1]
    half = d // 2
    freqs = theta ** (-mx.arange(0, half, dtype=mx.float32) * 2.0 / d)
    angles = positions.astype(mx.float32)[:, None] * freqs[None, :]
    cos = mx.cos(angles)[None, :, None]
    sin = mx.sin(angles)[None, :, None]
    out_dtype = x.dtype
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = mx.concatenate(
        [
            x1 * cos - x2 * sin,
            x2 * cos + x1 * sin,
        ],
        axis=-1,
    )
    return out.astype(out_dtype)


def _rope_contiguous(x_bhld: mx.array, start_pos: int, theta: float) -> mx.array:
    """Fused NeoX RoPE for contiguous positions ``start_pos .. start_pos + L - 1``."""
    return mx.fast.rope(
        x_bhld,
        dims=x_bhld.shape[-1],
        traditional=False,
        base=theta,
        scale=1.0,
        offset=int(start_pos),
    )


class MTPAttention(nn.Module):
    def __init__(self, args: MTPArgs, layer_id: int):
        super().__init__()
        hidden = args.hidden_size
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.rope_theta = args.rope_theta
        self.local = layer_id in args.local_layer_ids
        q, kv = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(hidden, q, bias=args.q_bias)
        self.k_proj = nn.Linear(hidden, kv, bias=args.q_bias)
        self.v_proj = nn.Linear(hidden, kv, bias=args.q_bias)
        self.o_proj = nn.Linear(q, hidden, bias=args.o_bias)
        self.k_proj_ctx = nn.Linear(hidden, kv, bias=False)
        self.v_proj_ctx = nn.Linear(hidden, kv, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm_ctx = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)

    def project_ctx(
        self,
        ctx: mx.array,
        ctx_positions: mx.array | None = None,
        *,
        start_pos: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project context rows ``(C, H)`` into RoPE'd ``(1, nkv, C, hd)`` K, V."""
        C = ctx.shape[0]
        nkv, hd = self.num_kv_heads, self.head_dim
        k_ctx = self.k_norm_ctx(self.k_proj_ctx(ctx).reshape(1, C, nkv, hd))
        v_ctx = self.v_proj_ctx(ctx).reshape(1, C, nkv, hd).transpose(0, 2, 1, 3)
        if start_pos is not None:
            k_ctx = _rope_contiguous(
                k_ctx.transpose(0, 2, 1, 3), start_pos, self.rope_theta
            )
        else:
            k_ctx = _rope(k_ctx, ctx_positions, self.rope_theta).transpose(0, 2, 1, 3)
        return k_ctx, v_ctx

    def __call__(
        self,
        x: mx.array,
        ctx: mx.array | None = None,
        ctx_positions: mx.array | None = None,
        blk_positions: mx.array | None = None,
        window: int | None = None,
        *,
        cached_kv: tuple[mx.array, mx.array] | None = None,
        ctx_len: int | None = None,
        return_kv: bool = False,
        mask: mx.array | str | None = None,
        anchor_pos: int | None = None,
    ):
        """``x`` (B, L, H) is the block; ``cached_kv`` or ``ctx`` is the context prefix."""
        B, L = x.shape[0], x.shape[1]
        nh, nkv, hd = self.num_heads, self.num_kv_heads, self.head_dim
        q = self.q_norm(self.q_proj(x).reshape(B, L, nh, hd)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, nkv, hd)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, nkv, hd).transpose(0, 2, 1, 3)
        if anchor_pos is not None:
            q = _rope_contiguous(q, anchor_pos, self.rope_theta)
            k = _rope_contiguous(k, anchor_pos, self.rope_theta)
        else:
            q = _rope(q.transpose(0, 2, 1, 3), blk_positions, self.rope_theta).transpose(
                0, 2, 1, 3
            )
            k = _rope(k.transpose(0, 2, 1, 3), blk_positions, self.rope_theta).transpose(
                0, 2, 1, 3
            )
        updated_kv = cached_kv
        if cached_kv is not None:
            k_ctx, v_ctx = cached_kv
            if (
                ctx_len is not None
                and B == 1
                and k_ctx is not None
                and k_ctx.shape[2] >= ctx_len + L
            ):
                C = ctx_len
                k_ctx[:, :, C : C + L, :] = k
                v_ctx[:, :, C : C + L, :] = v
                keys = k_ctx[:, :, : C + L, :]
                values = v_ctx[:, :, : C + L, :]
                updated_kv = (k_ctx, v_ctx)
            elif k_ctx is None:
                C = 0
                keys, values = k, v
            else:
                if ctx_len is not None and k_ctx.shape[2] != ctx_len:
                    k_ctx = k_ctx[:, :, :ctx_len, :]
                    v_ctx = v_ctx[:, :, :ctx_len, :]
                C = k_ctx.shape[2]
                if B > 1 and k_ctx.shape[0] == 1:
                    k_ctx = mx.broadcast_to(k_ctx, (B, nkv, C, hd))
                    v_ctx = mx.broadcast_to(v_ctx, (B, nkv, C, hd))
                keys = mx.concatenate([k_ctx, k], axis=2)
                values = mx.concatenate([v_ctx, v], axis=2)
        else:
            k_ctx, v_ctx = self.project_ctx(ctx, ctx_positions)
            C = ctx.shape[0]
            if B > 1 and k_ctx.shape[0] == 1:
                k_ctx = mx.broadcast_to(k_ctx, (B, nkv, C, hd))
                v_ctx = mx.broadcast_to(v_ctx, (B, nkv, C, hd))
            keys = mx.concatenate([k_ctx, k], axis=2)
            values = mx.concatenate([v_ctx, v], axis=2)
        if mask is None:
            if window is not None and self.local:
                # Block row i attends all context plus block rows 0..i.
                allowed = mx.concatenate(
                    [
                        mx.ones((L, C), mx.bool_),
                        mx.tril(mx.ones((L, L), mx.bool_)),
                    ],
                    axis=1,
                )
                if blk_positions is None:
                    blk_positions = anchor_pos + mx.arange(L, dtype=mx.int32)
                ctx_rel = blk_positions[:, None] - ctx_positions[None, :]
                allowed[:, :C] &= (ctx_rel >= 0) & (ctx_rel < window)
                mask = mx.where(
                    allowed[None, None],
                    mx.array(0.0, x.dtype),
                    mx.array(-mx.inf, x.dtype),
                )
            else:
                mask = "causal"
        out = mx.fast.scaled_dot_product_attention(
            q,
            keys,
            values,
            scale=hd**-0.5,
            mask=mask,
        )
        proj_out = self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, nh * hd))
        if return_kv:
            return proj_out, updated_kv
        return proj_out


class MTPMLP(nn.Module):
    def __init__(self, args: MTPArgs):
        super().__init__()
        h, i = args.hidden_size, args.intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MTPDecoderLayer(nn.Module):
    def __init__(self, args: MTPArgs, layer_id: int):
        super().__init__()
        self.self_attn = MTPAttention(args, layer_id)
        self.mlp = MTPMLP(args)
        self.input_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.dflare_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        x,
        ctx=None,
        ctx_positions=None,
        blk_positions=None,
        window=None,
        *,
        cached_kv=None,
        ctx_len=None,
        return_kv=False,
        mask=None,
        anchor_pos=None,
    ):
        attn_res = self.self_attn(
            self.input_layernorm(x),
            ctx,
            ctx_positions,
            blk_positions,
            window,
            cached_kv=cached_kv,
            ctx_len=ctx_len,
            return_kv=return_kv,
            mask=mask,
            anchor_pos=anchor_pos,
        )
        if return_kv:
            attn_out, updated_kv = attn_res
            x = x + attn_out
            return x + self.mlp(self.post_attention_layernorm(x)), updated_kv
        x = x + attn_res
        return x + self.mlp(self.post_attention_layernorm(x))


class MarkovHead(nn.Module):
    def __init__(self, vocab_size: int, args: MTPArgs):
        super().__init__()
        rank, hidden = args.markov_rank, args.hidden_size
        self.markov_rank = rank
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.rnn_proj = nn.Linear(2 * rank + 2 * hidden, 3 * rank)
        self.hidden_out = nn.Linear(rank, hidden)
        self.dflare_norm = nn.RMSNorm(hidden, eps=args.rms_norm_eps)

    def step(self, state, prev_token, hidden, f_rnn):
        z = mx.concatenate(
            [state, self.markov_w1(prev_token), hidden, f_rnn], axis=-1
        )
        gate, cand, out = mx.split(self.rnn_proj(z).astype(mx.float32), 3, axis=-1)
        gate = mx.sigmoid(gate)
        state = gate * state + (1.0 - gate) * mx.tanh(cand)
        return state, mx.tanh(out)

    def precompute_hf(
        self, h: mx.array, f_rnn: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Precompute ``h @ W_h.T + f_rnn @ W_f.T + bias`` once per draft block."""
        r2 = 2 * self.markov_rank
        hidden = f_rnn.shape[-1]
        w = self.rnn_proj.weight
        w_se = w[:, :r2]
        w_h = w[:, r2 : r2 + hidden]
        w_f = w[:, r2 + hidden :]
        hf = (h.astype(w.dtype) @ w_h.T).astype(mx.float32)
        f_term = (f_rnn.astype(w.dtype) @ w_f.T).astype(mx.float32)
        if "bias" in self.rnn_proj:
            f_term = f_term + self.rnn_proj.bias.astype(mx.float32)
        return w_se.T, hf + f_term[:, None, :]

    def step_precomputed(self, state, prev_token, w_se_t, hf_s):
        z_se = mx.concatenate(
            [state, self.markov_w1(prev_token).astype(mx.float32)], axis=-1
        )
        proj = (z_se.astype(w_se_t.dtype) @ w_se_t).astype(mx.float32) + hf_s
        gate, cand, out = mx.split(proj, 3, axis=-1)
        gate = mx.sigmoid(gate)
        state = gate * state + (1.0 - gate) * mx.tanh(cand)
        return state, mx.tanh(out)


class Inkling2MTP(nn.Module):
    """The DSpark draft head; attaches to a loaded Inkling2 ``Model``."""

    is_inkling2_mtp = True

    def __init__(self, args: MTPArgs, vocab_size: int):
        super().__init__()
        self.args = args
        self.block_size = args.block_size
        self.gamma = args.block_size - 1
        self.layers = [
            MTPDecoderLayer(args, i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.markov_head = MarkovHead(vocab_size, args)
        self.fuse_weight = mx.zeros(
            (args.num_hidden_layers + 1, len(args.target_layer_ids))
        )
        self.mask_embed = mx.zeros((args.hidden_size,))
        # Runtime state, not checkpoint tensors.
        self._fuse_alpha = None
        self._fold_weight = None
        self._fold_bias = None
        self._fold_q = None
        self._fold_mode = "bf16"
        self._lm_head = None
        self._embed = None
        self._mup = None
        self._softcap = None
        self._vocab_limit = None
        self._ctx_k = None
        self._ctx_v = None
        self._ctx_pos = None
        self._ctx_len = 0
        self._ctx_start_pos = None
        self._f_rnn = None

    def attach(
        self,
        model,
        text_args,
        *,
        fold_dtype: str | None = None,
        quant_bits: int | None = None,
    ):
        """Bind the target's normed embedding and lm_head; fold the head."""
        language_model = model.model.language_model
        self._embed = language_model.embed
        self._lm_head = model.lm_head
        self._mup = getattr(text_args, "logits_mup_width_multiplier", None)
        self._softcap = text_args.final_logit_softcapping or None
        self._vocab_limit = text_args.unpadded_vocab_size
        self._fuse_alpha = mx.softmax(self.fuse_weight.astype(mx.float32), -1)

        head_w = self._lm_head_weight()
        limit = self._vocab_limit or head_w.shape[0]
        head_w = head_w[:limit]
        proj = self.markov_head.hidden_out.weight.astype(mx.float32)
        head_b = self.markov_head.hidden_out.bias.astype(mx.float32)
        fold_w, fold_b = [], []
        for start in range(0, head_w.shape[0], 8192):
            head = head_w[start : start + 8192]
            fold_w.append(head @ proj)
            fold_b.append(head @ head_b)
        fw = mx.concatenate(fold_w)
        fb = mx.concatenate(fold_b)
        if self._mup:
            fw = fw / self._mup
            fb = fb / self._mup

        mode = (
            fold_dtype
            if fold_dtype is not None
            else os.environ.get("MLX_OMARCHY_MTP_FOLD_DTYPE", "q4")
        ).strip().lower()
        rank = fw.shape[-1]
        if mode in ("q8", "q4") and rank % 64 != 0:
            mode = "bf16"
        self._fold_bias = fb.astype(mx.float32)
        self._fold_q = None
        if mode == "f32":
            self._fold_mode = "f32"
            self._fold_weight = fw.astype(mx.float32)
        elif mode == "q8":
            self._fold_mode = "q8"
            self._fold_weight = fw.astype(mx.bfloat16)
            self._fold_q = mx.quantize(self._fold_weight, group_size=64, bits=8)
        elif mode == "q4":
            self._fold_mode = "q4"
            self._fold_weight = fw.astype(mx.bfloat16)
            self._fold_q = mx.quantize(self._fold_weight, group_size=64, bits=4)
        else:
            self._fold_mode = "bf16"
            self._fold_weight = fw.astype(mx.bfloat16)

        if quant_bits is None:
            env_q = os.environ.get("MLX_OMARCHY_MTP_QUANT_BITS", "").strip()
            if env_q in ("0", "4", "8"):
                quant_bits = int(env_q)
            else:
                # Default 4-bit quantization for the MTP draft transformer layers
                # (523.7 MB BF16 -> ~138 MB Q4) when the draft head is quantized;
                # target verify preserves exact greedy tokens. Opt out via
                # MLX_OMARCHY_MTP_QUANT_BITS=0.
                quant_bits = 4 if mode in ("q4", "q8") else 0
        if quant_bits in (4, 8) and self.args.hidden_size % 64 == 0:
            for layer in self.layers:
                nn.quantize(
                    layer,
                    group_size=64,
                    bits=quant_bits,
                    class_predicate=lambda _p, m: isinstance(m, nn.Linear)
                    and m.weight.shape[-1] % 64 == 0,
                )

    def _lm_head_weight(self) -> mx.array:
        head = self._lm_head
        if hasattr(head, "scales"):
            return mx.dequantize(
                head.weight,
                head.scales,
                head.biases,
                group_size=head.group_size,
                bits=head.bits,
                dtype=mx.float32,
            )
        return head.weight.astype(mx.float32)

    # -- context ring ------------------------------------------------------

    def reset(self):
        self._ctx_k = [None] * len(self.layers)
        self._ctx_v = [None] * len(self.layers)
        self._ctx_pos = None
        self._ctx_len = 0
        self._ctx_start_pos = None
        self._f_rnn = None

    def observe(
        self,
        taps: mx.array,
        positions: mx.array,
        *,
        start_pos: int | None = None,
    ):
        """Append committed positions' tap vectors (rows, 4, H) to the KV ring."""
        if self._ctx_k is None:
            self.reset()
        n = int(taps.shape[0])
        if n == 0:
            return
        dtype = self.mask_embed.dtype
        window = self.args.sliding_window_size
        eps = self.args.rms_norm_eps

        cur = self._ctx_len
        new_len = cur + n
        step = 256
        slack = self.gamma + 1
        max_cap = window + slack
        for i, layer in enumerate(self.layers):
            ctx = _mix_rmsnorm(
                taps, self._fuse_alpha[i], layer.dflare_norm.weight, eps
            ).astype(dtype)
            k_new, v_new = layer.self_attn.project_ctx(
                ctx, positions, start_pos=start_pos
            )
            if new_len <= window:
                need = new_len + slack
                if self._ctx_k[i] is None or need > self._ctx_k[i].shape[2]:
                    cap = min(max_cap, ((need + step - 1) // step) * step)
                    nkv, hd = k_new.shape[1], k_new.shape[3]
                    buf_k = mx.zeros((1, nkv, cap, hd), dtype=k_new.dtype)
                    buf_v = mx.zeros((1, nkv, cap, hd), dtype=v_new.dtype)
                    if cur > 0:
                        buf_k[:, :, :cur, :] = self._ctx_k[i][:, :, :cur, :]
                        buf_v[:, :, :cur, :] = self._ctx_v[i][:, :, :cur, :]
                    self._ctx_k[i] = buf_k
                    self._ctx_v[i] = buf_v
                self._ctx_k[i][:, :, cur:new_len, :] = k_new
                self._ctx_v[i][:, :, cur:new_len, :] = v_new
            else:
                nkv, hd = k_new.shape[1], k_new.shape[3]
                buf_k = mx.zeros((1, nkv, max_cap, hd), dtype=k_new.dtype)
                buf_v = mx.zeros((1, nkv, max_cap, hd), dtype=v_new.dtype)
                if n >= window:
                    buf_k[:, :, :window, :] = k_new[:, :, -window:, :]
                    buf_v[:, :, :window, :] = v_new[:, :, -window:, :]
                else:
                    drop = new_len - window
                    keep_old = cur - drop
                    buf_k[:, :, :keep_old, :] = self._ctx_k[i][:, :, drop:cur, :]
                    buf_v[:, :, :keep_old, :] = self._ctx_v[i][:, :, drop:cur, :]
                    buf_k[:, :, keep_old:window, :] = k_new
                    buf_v[:, :, keep_old:window, :] = v_new
                self._ctx_k[i] = buf_k
                self._ctx_v[i] = buf_v

        if self._ctx_pos is None:
            self._ctx_pos = positions
            self._ctx_start_pos = start_pos
        else:
            self._ctx_pos = mx.concatenate([self._ctx_pos, positions])
            if (
                self._ctx_start_pos is None
                or start_pos is None
                or start_pos != self._ctx_start_pos + self._ctx_len
            ):
                self._ctx_start_pos = None
        new_len = self._ctx_len + n
        if new_len > window:
            drop = new_len - window
            self._ctx_pos = self._ctx_pos[-window:]
            if self._ctx_start_pos is not None:
                self._ctx_start_pos += drop
            self._ctx_len = window
        else:
            self._ctx_len = new_len

    def stage_f_rnn(self, last_commit_taps: mx.array):
        """``last_commit_taps`` (4, H): the last committed row's features."""
        self._f_rnn = _mix_rmsnorm(
            last_commit_taps[None],
            self._fuse_alpha[-1],
            self.markov_head.dflare_norm.weight,
            self.args.rms_norm_eps,
        )[0].astype(self.mask_embed.dtype)

    # -- draft -------------------------------------------------------------

    def _fold_delta(self, latent: mx.array) -> mx.array:
        if self._fold_mode == "f32":
            return latent @ self._fold_weight.T
        if self._fold_mode == "bf16":
            return (latent.astype(mx.bfloat16) @ self._fold_weight.T).astype(
                mx.float32
            )
        bits = 8 if self._fold_mode == "q8" else 4
        return mx.quantized_matmul(
            latent.astype(mx.bfloat16),
            *self._fold_q,
            transpose=True,
            group_size=64,
            bits=bits,
        ).astype(mx.float32)

    def draft(
        self,
        anchor: int,
        anchor_pos: int,
        min_p: float | None = None,
        num_draft: int | None = None,
    ) -> list[int]:
        """Propose up to ``gamma`` tokens after the anchor; returns the proposals.

        ``min_p`` (Ollama draftProposalMinP) restricts each proposal to
        candidates within that fraction of the step's top probability;
        None keeps the plain greedy argmax.
        """
        return self.draft_tokens(anchor, anchor_pos, min_p, num_draft).tolist()

    def draft_tokens(
        self,
        anchor: int,
        anchor_pos: int,
        min_p: float | None = None,
        num_draft: int | None = None,
    ) -> mx.array:
        """``draft`` without the host read: a lazy uint32 array of the proposals,
        so the verify pass can consume them in the same GPU submission."""
        gamma = self.gamma if num_draft is None else min(int(num_draft), self.gamma)
        if gamma <= 0:
            return mx.array([], mx.uint32)
        block = gamma + 1
        anchor_embed = self._embed(mx.array([[anchor]], dtype=mx.uint32))
        mask_rows = mx.broadcast_to(
            self.mask_embed[None, None], (1, block - 1, self.args.hidden_size)
        ).astype(anchor_embed.dtype)
        x = mx.concatenate([anchor_embed, mask_rows], axis=1)

        C = self._ctx_len
        window = self.args.sliding_window_size
        global_mask = "causal"

        need_local_clip = True
        if self._ctx_start_pos is not None:
            newest_blk_pos = anchor_pos + block - 1
            need_local_clip = (newest_blk_pos - self._ctx_start_pos) >= window
        if need_local_clip and any(layer.self_attn.local for layer in self.layers):
            tril = mx.tril(mx.ones((block, block), mx.bool_))
            blk_pos = anchor_pos + mx.arange(block, dtype=mx.int32)
            ctx_rel = blk_pos[:, None] - self._ctx_pos[None, :]
            local_ctx = (ctx_rel >= 0) & (ctx_rel < window)
            local_allowed = mx.concatenate([local_ctx, tril], axis=1)
            local_mask = mx.where(
                local_allowed[None, None],
                mx.array(0.0, x.dtype),
                mx.array(-mx.inf, x.dtype),
            )
        else:
            local_mask = global_mask

        for i, layer in enumerate(self.layers):
            mask = local_mask if layer.self_attn.local else global_mask
            k_buf, v_buf = self._ctx_k[i], self._ctx_v[i]
            self._ctx_k[i] = None
            self._ctx_v[i] = None
            x, (self._ctx_k[i], self._ctx_v[i]) = layer(
                x,
                cached_kv=(k_buf, v_buf),
                ctx_len=C,
                return_kv=True,
                mask=mask,
                anchor_pos=anchor_pos,
            )

        h = self.norm(x)[:, 1:]
        if self._mup:
            h = h / self._mup
        limit = self._vocab_limit or self._fold_bias.shape[0]
        base = self._lm_head(h)[..., :limit].astype(mx.float32)

        state = mx.zeros((1, self.markov_head.markov_rank), mx.float32)
        f_rnn = self._f_rnn[None].astype(mx.float32)
        prev = mx.array([anchor], mx.uint32)
        log_min_p = mx.log(mx.array(min_p, mx.float32)) if min_p is not None else None
        use_precomp = isinstance(self.markov_head.rnn_proj, nn.Linear)
        if use_precomp:
            w_se_t, hf_proj = self.markov_head.precompute_hf(h, f_rnn)
        prevs = []
        for s in range(gamma):
            if use_precomp:
                state, latent = self.markov_head.step_precomputed(
                    state, prev, w_se_t, hf_proj[:, s]
                )
            else:
                state, latent = self.markov_head.step(
                    state, prev, h[:, s].astype(mx.float32), f_rnn
                )
            logits = base[:, s] + self._fold_delta(latent) + self._fold_bias
            # tanh(x/c)*c is strictly monotonic for c > 0, so greedy argmax
            # (min_p is None) is invariant without applying softcap.
            if log_min_p is not None:
                if self._softcap is not None:
                    logits = mx.tanh(logits / self._softcap) * self._softcap
                top = mx.max(logits)
                logits = mx.where(logits >= top + log_min_p, logits, -mx.inf)
            prev = mx.argmax(logits, axis=-1).astype(mx.uint32)
            prevs.append(prev)
        return mx.concatenate(prevs, axis=0)


def _set_conv_capture(cache, on: bool):
    for entry in cache:
        entry[1].mtp_capture = on


def _rewind_conv_states(cache, keep: int):
    """Restore conv states as if only ``keep`` of the step's rows committed."""
    for entry in cache:
        conv = entry[1]
        windows = getattr(conv, "mtp_windows", None)
        conv.mtp_capture = False
        conv.mtp_windows = None
        if windows is None:
            continue
        for i, window in enumerate(windows):
            if window is None or conv[i] is None:
                continue
            n_state = conv[i].shape[1]
            if isinstance(window, tuple):
                prev_state, x_in = window
                L = x_in.shape[1]
                if keep == L:
                    continue
                if keep == 0:
                    conv[i] = prev_state
                elif keep >= n_state:
                    conv[i] = x_in[:, keep - n_state : keep]
                else:
                    conv[i] = mx.concatenate(
                        [prev_state[:, keep:], x_in[:, :keep]], axis=1
                    )
            else:
                conv[i] = window[:, keep : keep + n_state]


def _rewind_kv_cache(model_cache, rejected: int):
    """Rewind both KVCache and RotatingKVCache by ``rejected`` uncommitted rows.

    When RotatingKVCache has grown past ``max_size``, ``trim()`` alone leaves
    ``_idx < offset`` without truncating ``keys``/``values``, which triggers a
    ring rotation on the next ``_update_concat`` and places rejected rows at
    the front of the window. Slicing off the rejected tail keeps strict
    temporal order and leaves the cache clean for both verify and subsequent
    plain decode calls.
    """
    if rejected <= 0:
        return
    for entry in model_cache:
        kv = entry[0]
        if (
            hasattr(kv, "max_size")
            and hasattr(kv, "_idx")
            and kv.keys is not None
            and kv.offset > kv.max_size
        ):
            if isinstance(kv.keys, tuple):
                kv.keys = tuple(x[..., :-rejected, :] for x in kv.keys)
                kv.values = tuple(x[..., :-rejected, :] for x in kv.values)
                kv._idx = kv.keys[0].shape[2]
            else:
                kv.keys = kv.keys[..., :-rejected, :]
                kv.values = kv.values[..., :-rejected, :]
                kv._idx = kv.keys.shape[2]
            kv.offset -= rejected
        else:
            kv.trim(rejected)


def _call_draft(
    mtp: Inkling2MTP,
    anchor: int,
    anchor_pos: int,
    num_draft: int,
    min_p: float | None,
) -> mx.array:
    if getattr(mtp.draft, "__func__", None) is Inkling2MTP.draft:
        return mtp.draft_tokens(anchor, anchor_pos, min_p=min_p, num_draft=num_draft)
    return mx.array(list(mtp.draft(anchor, anchor_pos))[:num_draft], mx.uint32)


class _DraftLength:
    """Per-round draft length from timed rounds and accepted drafts; 0 asks for plain decode.

    ``p[i]`` is a running estimate of P(draft i accepted | drafts before it
    accepted). A round drafting ``k`` returns ``1 + sum_j prod_{i<j} p[i]``
    tokens on average. Its cost in plain decode steps is ``FIXED + ROW * k``
    until plain steps are timed; after that it is a least-squares line through
    the timed rounds' wall times, anchored by the same two points. Each round
    drafts the ``k`` with the most tokens per step.

    With ``gate`` on, decode alternates plain stretches and runs of rounds.
    ``choose`` returns 0 for a stretch; the caller runs ``stretch()`` plain
    steps, and the round after them starts a run. A run ends once it has
    MIN_RUN timed rounds and its latest WINDOW rounds return fewer tokens per
    plain step than one. The stretch doubles after a run that ended at once and
    restarts at its minimum after a longer one. Greedy output does not depend
    on any of this: every proposal is checked by the verify pass, and plain
    steps are plain decode.
    """

    # shortcut: the anchor line is the 16-inch M1 Max fit over 8 prompts (round
    # = 1.60 + 0.366 k plain steps); timed rounds outweigh it after a few rounds.
    FIXED = 1.6
    ROW = 0.37
    WINDOW = 8
    MIN_RUN = 2
    PRIOR = 0.7
    ALPHA = 0.25
    DECAY = 0.9
    STRETCH_MIN = 8
    STRETCH_MAX = 64

    def __init__(self, max_draft: int, gate: bool = True):
        self.p = [self.PRIOR] * max_draft
        self.gate = gate
        self.plain_ms = None
        self._sums = [0.0] * 5  # decayed n, k, k^2, ms, k*ms of timed rounds
        self._anchor = None
        self._stretch = self.STRETCH_MIN
        self._probe = False
        self._probing = False
        self._missed = False  # the round that started the run accepted no draft
        self._run = deque(maxlen=self.WINDOW)  # (tokens, ms) of the run's latest timed rounds

    def _cost(self, k: int) -> float:
        if self._anchor is None:
            return self.FIXED + self.ROW * k
        n, s1, s2, t0, t1 = (a + b for a, b in zip(self._sums, self._anchor))
        slope = (n * t1 - s1 * t0) / (n * s2 - s1 * s1)
        return ((t0 - slope * s1) / n + slope * k) / self.plain_ms

    def choose(self, limit: int) -> int:
        if self.gate and self.plain_ms is None:
            return 0
        best_k, best, expect, run = 1, -1.0, 1.0, 1.0
        for k in range(1, min(limit, len(self.p)) + 1):
            run *= self.p[k - 1]
            expect += run
            rate = expect / self._cost(k)
            if rate > best:
                best_k, best = k, rate
        if not self.gate:
            return best_k
        if self._probe:
            self._probe = False
            self._probing = True
            self._run.clear()
            return best_k
        if self._missed:
            self._missed = False
            return 0
        if len(self._run) < self.MIN_RUN or self._run_rate() >= 1.0:
            return best_k
        if len(self._run) > self.MIN_RUN:
            self._stretch = self.STRETCH_MIN
        return 0

    def _run_rate(self) -> float:
        """Tokens per plain step over the run's latest timed rounds."""
        return sum(t for t, _ in self._run) * self.plain_ms / sum(ms for _, ms in self._run)

    def stretch(self) -> int:
        """Plain steps to run now; the round after them drafts to re-measure."""
        n = self._stretch
        self._stretch = min(2 * n, self.STRETCH_MAX)
        self._probe = True
        return n

    def time_plain(self, ms: float):
        """Wall time of one pipelined plain step."""
        if self.plain_ms is None:
            points = [(k, (self.FIXED + self.ROW * k) * ms) for k in (1, MAX_VERIFY_ROWS - 1)]
            self._anchor = [2.0, sum(k for k, _ in points), sum(k * k for k, _ in points),
                            sum(t for _, t in points), sum(k * t for k, t in points)]
            self.plain_ms = ms
        else:
            self.plain_ms += self.ALPHA * (ms - self.plain_ms)

    def time_round(self, k: int, ms: float, tokens: int):
        """Wall time of one round that drafted ``k`` and emitted ``tokens``.

        The round that starts a run also pays for leaving plain decode (the
        draft context takes in the whole stretch), so it is not a sample of what
        a round costs; when it accepts no draft, the run ends with it.
        """
        if self._probing:
            self._probing = False
            self._missed = tokens <= 1
            return
        self._sums = [self.DECAY * s + v for s, v in zip(self._sums, (1.0, k, k * k, ms, k * ms))]
        self._run.append((tokens, ms))

    def update(self, drafted: int, accepted: int):
        for i in range(min(accepted + 1, drafted)):
            hit = 1.0 if i < accepted else 0.0
            self.p[i] += self.ALPHA * (hit - self.p[i])
        # All accepted: position ``drafted`` was never tried; move it up so a
        # run of easy text can grow the draft again.
        if accepted == drafted < len(self.p):
            self.p[drafted] += self.ALPHA * (1.0 - self.p[drafted])


# The decode SDPA routes give every row of a verify round the bits of that
# token decoded alone for up to 8 rows (q_len <= 8); a longer round would not.
MAX_VERIFY_ROWS = 8


def mtp_generate_step(
    prompt: mx.array,
    model,
    stream=None,
    *,
    max_tokens: int = 256,
    sampler=None,
    logits_processors=None,
    prompt_cache=None,
    prefill_step_size: Optional[int] = None,
    draft_min_p: float | None = None,
    num_draft_tokens: int | None = None,
    **kwargs,
) -> Generator[Tuple[int, mx.array, bool], None, None]:
    """Draft + verify generator for an Inkling2 model with an MTP head.

    Yields ``(token, logprobs, from_draft)`` like ``speculative_generate_step``,
    the token as a Python int: indexing a yielded array would put an eval
    behind the plain step already in flight and serialize plain decode.
    With a greedy sampler the emitted tokens are identical to ``generate_step``'s
    for the same arguments: the prompt is prefilled the way ``generate_step``
    prefills it, and a verify round has at most ``MAX_VERIFY_ROWS`` rows. When a
    round would return fewer tokens per second than plain decode, the generator
    decodes plain steps instead (``_DraftLength``).
    """
    mtp = model.mtp
    sampler = sampler or _greedy_sampler
    is_greedy = sampler is _greedy_sampler
    tap_visits = set(mtp.args.target_layer_ids[:-1])
    max_draft = min(
        MAX_VERIFY_ROWS - 1,
        mtp.gamma
        if num_draft_tokens is None
        else max(1, min(int(num_draft_tokens), mtp.gamma)),
    )
    # MLX_OMARCHY_MTP_ADAPT=0 restores the fixed max_draft every round.
    # MLX_OMARCHY_MTP_GATE=0 keeps the adaptive length but never decodes plain.
    draft_len = (
        _DraftLength(max_draft, os.environ.get("MLX_OMARCHY_MTP_GATE", "1") != "0")
        if os.environ.get("MLX_OMARCHY_MTP_ADAPT", "1") != "0"
        else None
    )

    y = prompt.astype(mx.uint32)
    model_cache = prompt_cache if prompt_cache is not None else model.make_cache()

    ctx = mx.stream(stream) if stream is not None else mx.stream(mx.default_device())
    with ctx:
        mtp.reset()
        capture = {"tap_visits": tap_visits}

        def _run(tokens):
            capture["taps"] = []
            logits = model(tokens[None], cache=model_cache, capture=capture)
            taps = mx.concatenate(
                [t[:, :, None, :] for t in capture["taps"] + [capture["out"]]],
                axis=2,
            )[0]  # (rows, 4, H)
            return logits, taps

        # Prefill as generate_step does: prompt[:-1] in its chunk schedule,
        # then the last prompt token as a one-row step, so the cache and the
        # first logits carry plain decode's bits. Taps of every committed
        # position go into the draft context KV ring (kept to the sliding
        # window).
        # mlx_lm/__init__.py rebinds mlx_lm.generate to the generate function; the
        # chunk-size helpers live on the module.
        generate = importlib.import_module("mlx_lm.generate")
        # Plain steps take generate_step's route, its greedy head included, so
        # they carry plain decode's bits.
        head = generate._greedy_head(model) if is_greedy and hasattr(generate, "_greedy_head") else None

        def _plain(tokens):
            capture["taps"] = []
            if head is not None:
                hidden = head.body(tokens[None], cache=model_cache, capture=capture)
                tok, lp = head(hidden[:, -1, :])
            else:
                logits = model(tokens[None], cache=model_cache, capture=capture)
                raw = logits[0, -1].astype(mx.float32)
                lp = raw - mx.logsumexp(raw, -1, keepdims=True)
                tok = sampler(lp[None])
            taps = mx.concatenate(
                [t[:, :, None, :] for t in capture["taps"] + [capture["out"]]],
                axis=2,
            )[0]
            return tok.reshape(1).astype(mx.uint32), lp, taps

        auto = reserved = False
        if hasattr(generate, "_omarchy_prefill_step"):
            auto = prefill_step_size is None
            step = generate._omarchy_prefill_step(
                prefill_step_size,
                y.size
                + max((getattr(c, "offset", 0) for c in model_cache), default=0),
                generate._omarchy_prefill_headroom_bytes(),
            )
            reserved = generate._omarchy_reserve_kv(
                model_cache, y.size, max_tokens, None
            )
        else:
            step = prefill_step_size or 2048
        rest = y
        pos0 = 0
        while rest.size > 1:
            n = min(step, rest.size - 1)
            _, taps = _run(rest[:n])
            mtp.observe(
                taps, pos0 + mx.arange(n, dtype=mx.int32), start_pos=pos0
            )
            mx.eval([c.state for c in model_cache], mtp._ctx_k, mtp._ctx_v)
            mx.clear_cache()
            rest = rest[n:]
            pos0 += n
            if auto and reserved:
                auto = False
                step = generate._omarchy_rechoose_step(step, model_cache, rest.size)
        logits, taps = _run(rest)
        mtp.observe(taps, pos0 + mx.arange(1, dtype=mx.int32), start_pos=pos0)

        raw_last = logits[0, -1].astype(mx.float32)
        logprobs = raw_last - mx.logsumexp(raw_last, -1, keepdims=True)
        if is_greedy:
            anchor = int(mx.argmax(logits[0, -1], axis=-1).item())
        else:
            anchor_arr = sampler(logprobs[None])[0]
            anchor = int(anchor_arr.item()) if hasattr(anchor_arr, "item") else int(anchor_arr)
        mtp.stage_f_rnn(taps[-1])
        anchor_pos = int(y.size)
        yield anchor, logprobs, False

        ntoks = 1
        # Early first-batch flush around synchronous MTP verify rounds so the
        # GPU starts layer 0 while the host encodes the rest of the graph
        # (restored on exit; honors any explicit MLX_OMARCHY_BATCH_FIRST).
        _bf_set = "MLX_OMARCHY_BATCH_FIRST" not in os.environ
        if _bf_set:
            os.environ["MLX_OMARCHY_BATCH_FIRST"] = "64"
        try:
            while ntoks < max_tokens:
                num_draft = min(max_tokens - ntoks, max_draft)
                if draft_len is not None:
                    num_draft = draft_len.choose(num_draft)
                if num_draft == 0:
                    # Pipelined plain decode, as generate_step runs it; the taps of
                    # every fed row go to the draft context afterwards.
                    n_plain = min(draft_len.stretch(), max_tokens - ntoks)
                    if _bf_set:
                        os.environ.pop("MLX_OMARCHY_BATCH_FIRST", None)
                    fed = []
                    tok, lp, tp = _plain(mx.array([anchor], mx.uint32))
                    mx.async_eval(tok)
                    for i in range(n_plain):
                        nxt = _plain(tok) if i + 1 < n_plain else None
                        if nxt is not None:
                            mx.async_eval(nxt[0])
                        anchor = int(tok.item())
                        if i == 0:
                            t_plain = time.perf_counter()
                        fed.append(tp)
                        yield anchor, lp, False
                        ntoks += 1
                        if nxt is not None:
                            tok, lp, tp = nxt
                    if n_plain > 1:
                        draft_len.time_plain((time.perf_counter() - t_plain) * 1e3 / (n_plain - 1))
                    if _bf_set:
                        os.environ["MLX_OMARCHY_BATCH_FIRST"] = "64"
                    taps = mx.concatenate(fed)
                    mtp.observe(
                        taps,
                        anchor_pos + mx.arange(n_plain, dtype=mx.int32),
                        start_pos=anchor_pos,
                    )
                    mtp.stage_f_rnn(taps[-1])
                    anchor_pos += n_plain
                    continue
                t_round, n_before = time.perf_counter(), ntoks
                draft_arr = _call_draft(mtp, anchor, anchor_pos, num_draft, draft_min_p)
                num_draft = draft_arr.size
                # The GPU runs the draft while the host builds the verify graph;
                # one host read below covers both.
                mx.async_eval(draft_arr)
                verify = mx.concatenate([mx.array([anchor], mx.uint32), draft_arr])
                _set_conv_capture(model_cache, True)
                logits, taps = _run(verify)
                _set_conv_capture(model_cache, False)
                rows = num_draft + 1
                raw_rows = logits[0, :rows].astype(mx.float32)
                logprobs = raw_rows - mx.logsumexp(raw_rows, -1, keepdims=True)
                if is_greedy:
                    toks_arr = mx.argmax(logits[0, :rows], axis=-1)
                    mx.eval(toks_arr, draft_arr)
                    toks = toks_arr.tolist()
                else:
                    toks = [int(sampler(r[None])[0].item()) for r in logprobs]
                drafts = draft_arr.tolist()
                n = 0
                while n < num_draft and toks[n] == drafts[n]:
                    yield toks[n], logprobs[n], True
                    ntoks += 1
                    n += 1
                    if ntoks >= max_tokens:
                        break
                if ntoks < max_tokens:
                    yield toks[n], logprobs[n], False
                    ntoks += 1
                keep = n + 1
                if draft_len is not None:
                    draft_len.update(num_draft, n)
                _rewind_kv_cache(model_cache, num_draft - n)
                _rewind_conv_states(model_cache, keep)
                mtp.observe(
                    taps[:keep],
                    anchor_pos + mx.arange(keep, dtype=mx.int32),
                    start_pos=anchor_pos,
                )
                mtp.stage_f_rnn(taps[keep - 1])
                anchor, anchor_pos = toks[n], anchor_pos + keep
                if draft_len is not None:
                    draft_len.time_round(num_draft, (time.perf_counter() - t_round) * 1e3, ntoks - n_before)
        finally:
            if _bf_set:
                os.environ.pop("MLX_OMARCHY_BATCH_FIRST", None)
            _set_conv_capture(model_cache, False)


def load_mtp(model, model_path) -> Optional[Inkling2MTP]:
    """Load ``mtp.safetensors`` beside the target weights and attach it."""
    model_path = Path(model_path)
    head_path = model_path / "mtp.safetensors"
    config_path = model_path / "config.json"
    if not head_path.exists() or not config_path.exists():
        return None
    config = json.loads(config_path.read_text())
    mtp_config = config.get("mtp_config")
    if not mtp_config:
        return None
    args = MTPArgs.from_dict(mtp_config)
    mtp = Inkling2MTP(args, model.args.text.vocab_size)
    weights = mx.load(str(head_path))
    mtp.load_weights(list(weights.items()), strict=True)
    mtp.attach(model, model.args.text)
    model.mtp = mtp
    return mtp
