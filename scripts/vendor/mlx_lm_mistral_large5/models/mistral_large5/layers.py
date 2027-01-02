# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 portable layers for mlx-lm.

Exact math, portable mlx.core ops only. Reference implementations mirror
jundot/omlx `omlx/patches/mistral_large5` (Apache-2.0); its Metal kernels,
MTP, kv-affine8 packing, compaction and expert offload paths are intentionally
absent — the two-device prototype shards the switch rows itself.
"""

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.switch_layers import SwitchLinear

from .config import MistralLarge5LayerSpec, TextArgs


def clamped_relu2(x: mx.array, clamp_scale: float) -> mx.array:
    """Mistral Large 5 tanh-clamped squared ReLU."""
    xf = x.astype(mx.float32)
    clamped = clamp_scale * mx.tanh(xf / clamp_scale)
    relu = mx.maximum(clamped, 0)
    return (relu * relu).astype(x.dtype)


def rms_norm_gated(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Mamba2-style grouped RMSNorm with SiLU gating before normalization."""
    orig_dtype = x.dtype
    xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
    shape = xf.shape
    xg = xf.reshape(*shape[:-1], -1, weight.shape[-1])
    var = mx.mean(xg * xg, axis=-1, keepdims=True)
    normed = (xg * mx.rsqrt(var + eps)).reshape(shape)
    return (normed * weight.astype(mx.float32)).astype(orig_dtype)


def wide_read(streams: mx.array, read_logit: mx.array) -> mx.array:
    """Mix wide residual streams into one model-width tensor."""
    factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
    mix = mx.sum(
        streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
        axis=-2,
    )
    return mix.astype(streams.dtype)


def wide_write(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    """Retention-discounted wide residual stream write."""
    write_w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
    retention = 1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))
    out = (
        streams.astype(mx.float32) * retention[None, None, :, None]
        + update.astype(mx.float32)[:, :, None, :] * write_w[None, None, :, None]
    )
    return out.astype(streams.dtype)


class RMSNormGated(nn.Module):
    """Grouped RMSNorm over fixed-size groups, SiLU-gated input."""

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = mx.ones((hidden_size,))
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        orig_dtype = x.dtype
        xf = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        shape = xf.shape
        xg = xf.reshape(*shape[:-1], -1, self.group_size)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + self.eps)).reshape(shape)
        return (normed * self.weight.astype(mx.float32)).astype(orig_dtype)


class WideResidualReadout(nn.Module):
    """Read the wide residual streams down to model width."""

    def __init__(self, num_residuals: int) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def read_normed(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        mix = wide_read(streams, self.read_logit)
        return mx.fast.rms_norm(mix, norm.weight, norm.eps)


class WideResidualConnection(WideResidualReadout):
    """Wide residual stream reader plus retention-discounted writer."""

    def __init__(self, num_residuals: int, max_forget: float) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = mx.zeros((num_residuals,), dtype=mx.float32)
        self.retention_logit = mx.zeros((num_residuals,), dtype=mx.float32)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return wide_write(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


def gdp_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Gated DeltaProduct recurrence (serial reference path).

    q: [B,T,Hk,Dk]; k: [B,T,Hk,steps,Dk]; v: [B,T,Hv,steps,Dv];
    g: [B,T,Hv] decay; beta: [B,T,Hv,steps].
    """
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    io_dtype = q.dtype
    scale = head_k**-0.5

    if state is None:
        s = mx.zeros((batch, n_heads, v.shape[-1], head_k), dtype=mx.float32)
    else:
        s = state.astype(mx.float32)

    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)

    q_f = q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * scale
    k_f = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)

    outs = []
    for t in range(seq_len):
        s_prev = s
        s = s * g_f[:, t, :, None, None]
        for m in range(h_steps):
            km = k_f[:, t, :, m, :]
            vm = v_f[:, t, :, m, :]
            bm = beta_f[:, t, :, m]
            pred = mx.sum(s * km[:, :, None, :], axis=-1)
            delta = bm[:, :, None] * (vm - pred)
            s = s + delta[:, :, :, None] * km[:, :, None, :]
        qt = q_f[:, t, :, :]
        yt = mx.sum(s * qt[:, :, None, :], axis=-1)
        if mask is not None:
            mt = mask[:, t].astype(mx.bool_)[:, None, None]
            s = mx.where(mt[:, :, :, None], s, s_prev)
            yt = mx.where(mt, yt, mx.zeros_like(yt))
        outs.append(yt)

    return mx.stack(outs, axis=1).astype(io_dtype), s


def gdp_gates(
    decay: mx.array,
    beta_logits: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    lower_bound: float | None,
) -> tuple[mx.array, mx.array]:
    """Per-head decay factor and Householder betas from the raw gate projections."""
    log_decay = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(
        decay.astype(mx.float32) + dt_bias.astype(mx.float32)
    )
    if lower_bound is not None:
        log_decay = mx.maximum(log_decay, lower_bound)
    return mx.exp(log_decay), mx.sigmoid(beta_logits.astype(mx.float32))


class GDPAttention(nn.Module):
    """Gated DeltaProduct linear-attention mixer (short conv + gated recurrence)."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_k_heads = args.linear_num_key_heads
        self.num_v_heads = args.linear_num_value_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.num_householder = args.linear_num_householder
        self.decay_lower_bound = args.linear_decay_lower_bound

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim

        self.wqkv_gate = nn.Linear(
            self.hidden_size, self.conv_dim + self.output_dim, bias=False
        )
        self.w_decay_beta = nn.Linear(
            self.hidden_size,
            self.num_v_heads * (1 + self.num_householder),
            bias=False,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.o_norm = RMSNormGated(
            self.output_dim, group_size=self.head_v_dim, eps=args.rms_norm_eps
        )
        self.o_proj = nn.Linear(self.output_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        batch, seq_len, _ = x.shape

        qkv_gate = self.wqkv_gate(x)
        mixed_qkv = qkv_gate[..., : self.conv_dim]
        gate = qkv_gate[..., self.conv_dim :]

        decay_beta = self.w_decay_beta(x)
        decay = decay_beta[..., : self.num_v_heads]
        beta_logits = decay_beta[..., self.num_v_heads :].reshape(
            batch, seq_len, self.num_v_heads, self.num_householder
        )

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype
            )

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, seq_len)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                state = conv_input[:, -n_keep:, :]
                cache[0] = mx.contiguous(state) if seq_len > 8 else state
        mixed_qkv = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(mixed_qkv, [self.q_dim, self.q_dim + self.k_dim], axis=-1)
        q = q.reshape(batch, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(
            batch, seq_len, self.num_k_heads, self.num_householder, self.head_k_dim
        )
        v = v.reshape(
            batch, seq_len, self.num_v_heads, self.num_householder, self.head_v_dim
        )

        g, beta = gdp_gates(
            decay, beta_logits, self.A_log, self.dt_bias, self.decay_lower_bound
        )

        state = cache[1] if cache is not None else None
        out, new_state = gdp_recurrence(q, k, v, g, beta, state=state, mask=mask)
        if cache is not None:
            cache[1] = new_state
            cache.advance(seq_len)

        out = out.reshape(batch, seq_len, self.output_dim)
        out = self.o_norm(out, gate)
        return self.o_proj(out)


class MistralLarge5Indexer(nn.Module):
    """NoPE DSA lightning indexer (heads of dim 128, top-k over KV positions)."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.weights_scale = (self.head_dim**-0.5) * (self.n_heads**-0.5)

        self.q_input_norm = nn.LayerNorm(args.hidden_size, eps=args.indexer_norm_eps)
        self.wq_b = nn.Linear(args.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.indexer_norm_eps)

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        w_chunk: mx.array,
        q_offset: int,
        mask_chunk: Any | None,
    ) -> mx.array:
        batch, lc, _, head_dim = q_chunk.shape
        kv_len = k.shape[2]

        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2)).astype(mx.float32)
        scores = mx.sum(
            mx.maximum(dots, 0.0) * w_chunk.transpose(0, 2, 1)[..., None],
            axis=1,
        )

        q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        causal_allowed = k_pos <= q_pos
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        scores = mx.where(causal_allowed, scores, neg_inf)

        if isinstance(mask_chunk, mx.array):
            if mask_chunk.dtype == mx.bool_:
                scores = mx.where(mask_chunk.squeeze(1), scores, neg_inf)
            else:
                scores = scores + mask_chunk.squeeze(1).astype(mx.float32)
        return scores

    def _select_topk(self, scores: mx.array) -> mx.array:
        return mx.argpartition(-scores, kth=self.index_topk - 1, axis=-1)[
            ..., : self.index_topk
        ].astype(mx.int32)

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> mx.array | None:
        batch, q_len, _ = x.shape
        q = self.wq_b(self.q_input_norm(x)).reshape(
            batch, q_len, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.wk(x))
        k = k.reshape(batch, 1, q_len, self.head_dim)
        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale

        if cache is not None:
            k, _ = cache.update_and_fetch(
                k, mx.zeros((batch, 1, q_len, 0), dtype=k.dtype)
            )

        kv_len = k.shape[2]
        if self.index_topk >= kv_len:
            return None

        offset = kv_len - q_len
        scores = self._score_chunk(q, k, weights, offset, mask)
        return self._select_topk(scores)


class SparseMQAAttention(nn.Module):
    """NoPE multi-query attention with optional DSA top-k sparse selection."""

    def __init__(self, args: TextArgs, spec: MistralLarge5LayerSpec) -> None:
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.v_head_dim = args.v_head_dim or args.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.k_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim
        self.scale = self.head_dim**-0.5

        self.qkv_proj = nn.Linear(
            self.hidden_size, self.q_size + self.k_size + self.v_size, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, self.hidden_size, bias=False
        )

        topk = args.index_topk
        self.has_indexer = bool(spec.has_indexer and topk is not None)
        if self.has_indexer:
            self.indexer: MistralLarge5Indexer | None = MistralLarge5Indexer(args)
        else:
            self.indexer = None

    def _sparse_mqa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        topk_idx: mx.array,
        mask: Any | None,
    ) -> mx.array:
        kv_len = keys.shape[2]
        q_len = queries.shape[2]

        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos
        if isinstance(mask, mx.array) and mask.ndim == 4:
            valid = valid & mx.take_along_axis(mask[:, 0], topk_idx, axis=-1)

        idx_1 = topk_idx[:, 0, :]
        k_sel = mx.take_along_axis(keys.squeeze(1), idx_1[:, :, None], axis=1)[
            :, None, :, :
        ]
        v_sel = mx.take_along_axis(values.squeeze(1), idx_1[:, :, None], axis=1)[
            :, None, :, :
        ]
        sel_mask = valid[:, None, :, :]
        return mx.fast.scaled_dot_product_attention(
            queries, k_sel, v_sel, scale=self.scale, mask=sel_mask
        )

    def _full_attention(
        self, queries: mx.array, keys: mx.array, values: mx.array, mask: Any | None
    ) -> mx.array:
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, q_len, _ = x.shape

        qkv = self.qkv_proj(x)
        queries, keys, values = mx.split(
            qkv, [self.q_size, self.q_size + self.k_size], axis=-1
        )
        queries = queries.reshape(batch, q_len, self.num_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        keys = keys.reshape(batch, q_len, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(
            batch, q_len, self.num_kv_heads, self.v_head_dim
        ).transpose(0, 2, 1, 3)

        kv_cache = cache[0] if (cache is not None and self.indexer is not None) else cache
        idx_cache = cache[1] if (cache is not None and self.indexer is not None) else None

        if kv_cache is not None:
            keys, values = kv_cache.update_and_fetch(keys, values)

        topk_idx = shared_topk_idx
        if self.indexer is not None:
            topk_idx = self.indexer(x, mask=mask, cache=idx_cache)

        if q_len == 1:
            if topk_idx is not None:
                output = self._sparse_mqa(queries, keys, values, topk_idx, mask)
            else:
                output = self._full_attention(queries, keys, values, mask)
        elif topk_idx is None or keys.shape[2] - q_len < topk_idx.shape[-1]:
            output = self._full_attention(queries, keys, values, mask)
        else:
            # Exact portable sparse prefill: one query row at a time once the
            # cache exceeds the top-k window. Short prompts never enter here
            # because the indexer returns None while kv_len <= index_topk.
            rows = []
            for i in range(q_len):
                row_mask = (
                    mask[:, :, i : i + 1, :] if isinstance(mask, mx.array) else None
                )
                if keys.shape[2] - q_len + i + 1 <= topk_idx.shape[-1]:
                    rows.append(
                        self._full_attention(
                            queries[:, :, i : i + 1], keys, values, row_mask
                        )
                    )
                else:
                    rows.append(
                        self._sparse_mqa(
                            queries[:, :, i : i + 1],
                            keys,
                            values,
                            topk_idx[:, i : i + 1],
                            row_mask,
                        )
                    )
            output = mx.concatenate(rows, axis=2)

        output = output.transpose(0, 2, 1, 3).reshape(
            batch, q_len, self.num_heads * self.v_head_dim
        )
        return self.o_proj(output), topk_idx


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated feed-forward network with tanh-clamped squared ReLU."""

    def __init__(self, hidden_size: int, intermediate_size: int, clamp_scale: float) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = clamped_relu2(self.w1(x), self.clamp_scale)
        return self.w2(h)


class SwitchClampedReLU2MLP(nn.Module):
    """Non-gated switched expert MLP with clamped squared-ReLU activation.

    Two-phase contract, so the G25 RoutedSwitch can wrap it transparently:
    __call__(x, indices) returns one output column per picked expert.
    """

    def __init__(
        self, input_dims: int, hidden_dims: int, num_experts: int, clamp_scale: float
    ) -> None:
        super().__init__()
        self.clamp_scale = clamp_scale
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        h = self.w1(x, indices)
        h = clamped_relu2(h, self.clamp_scale)
        y = self.w2(h, indices)
        return y.squeeze(-2)


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed and shared experts."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.hidden_size = args.hidden_size
        self.latent_size = args.moe_latent_size
        self.num_experts = args.n_routed_experts
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = float(args.routed_scaling_factor)
        self.scoring_func = args.scoring_func
        self.norm_topk_prob = args.norm_topk_prob
        self.router_bias_space = args.router_bias_space

        self.shortcut_wide_residual = WideResidualReadout(args.num_residual_streams)
        self.shortcut_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        if args.use_load_balancing_bias:
            self.router_biases: mx.array | None = mx.zeros(
                (self.num_experts,), dtype=mx.float32
            )
        else:
            self.router_biases = None

        self.routed_expert_down_proj = nn.Linear(
            args.hidden_size, self.latent_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(self.latent_size, eps=args.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(
            self.latent_size, args.hidden_size, bias=False
        )
        self.switch_mlp = SwitchClampedReLU2MLP(
            self.latent_size,
            args.moe_intermediate_size,
            self.num_experts,
            args.activation_tanh_clamp_scale,
        )
        self.shared_experts = ClampedReLU2FeedForward(
            args.hidden_size,
            args.moe_intermediate_size * args.n_shared_experts,
            args.activation_tanh_clamp_scale,
        )

    def _route(self, router_input: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.gate(router_input).astype(mx.float32)
        if self.scoring_func == "sigmoid":
            scores = mx.sigmoid(logits)
        else:
            scores = mx.softmax(logits, axis=-1)
        if self.router_biases is None:
            keys = -scores
        elif self.router_bias_space == "logit":
            keys = logits + self.router_biases.astype(mx.float32)
        else:
            keys = scores + self.router_biases.astype(mx.float32)
        inds = mx.argpartition(keys, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = mx.take_along_axis(scores, inds, axis=-1)
        if self.norm_topk_prob:
            weights = weights / mx.maximum(
                mx.sum(weights, axis=-1, keepdims=True), 1e-20
            )
        return inds, weights * self.routed_scaling_factor

    def __call__(self, ffn_input: mx.array, shortcut_input: mx.array) -> mx.array:
        inds, weights = self._route(shortcut_input)
        z = self.routed_expert_down_proj(shortcut_input)
        outs = self.switch_mlp(z, inds)
        mixed = mx.sum(
            outs * weights[..., None].astype(outs.dtype),
            axis=-2,
        )
        routed_out = self.routed_expert_up_proj(self.routed_expert_norm(mixed))
        shared_out = self.shared_experts(ffn_input)
        return routed_out + shared_out
