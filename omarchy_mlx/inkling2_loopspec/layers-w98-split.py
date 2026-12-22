# Copyright © 2026 Apple Inc.

import math
import os
from functools import partial
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import sum_gradients

from mlx_lm.kernels.expert_routing import expert_routing
from mlx_lm.layers.moe import SwitchLinear, _gather_sort, _scatter_unsort
from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache
from mlx_lm.models.inkling2.config import TextArgs
from mlx_lm.models.inkling2.kernels import depth_attention, relative_attention

__all__ = [
    "Attention",
    "BlockAttentionResidual",
    "DecoderLayer",
    "DynamicShortConvolution",
    "Experts",
    "FullAttention",
    "FullDecoderLayer",
    "L2Clip",
    "MessageGate",
    "MessageInput",
    "RelativeLogits",
    "ScaledL2Clip",
    "ShortConvolution",
    "SlidingAttention",
    "SlidingDecoderLayer",
    "SoftcappedSwiGLU",
    "SparseMoeBlock",
    "TopKRouter",
    "unweighted_rms_norm",
]


_ROUTER_SCORE_EPS = 1e-20


def _use_kernels() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


_LAST_NORMED: list[mx.array | None] = [None, None]


def unweighted_rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


def _rms_norm_cast(ln: nn.RMSNorm, x: mx.array, dtype: mx.Dtype) -> mx.array:
    if (
        dtype == mx.bfloat16
        and x.dtype == mx.float32
        and ln.weight is not None
        and ln.weight.dtype == mx.bfloat16
        and hasattr(mx.fast, "inkling_rms_norm_cast")
    ):
        return mx.fast.inkling_rms_norm_cast(x, ln.weight, ln.eps)
    return ln(x).astype(dtype)


@partial(mx.compile, shapeless=True)
def _l2_clip(hidden_states: mx.array, scale: mx.array, threshold: float) -> mx.array:
    states = hidden_states.astype(mx.float32) * scale
    norm = mx.sqrt((states * states).sum(axis=-1, keepdims=True))
    scaled = states * mx.minimum(threshold / (norm + 1e-6), 1.0)
    return scaled.astype(hidden_states.dtype)


@partial(mx.compile, shapeless=True)
def _softcapped_swiglu(
    gate: mx.array, up: mx.array, gate_softcap: float, up_softcap: float
) -> mx.array:
    input_dtype = gate.dtype
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    gate_capped = mx.tanh(gate / gate_softcap) * gate_softcap
    up_capped = mx.tanh(up / up_softcap) * up_softcap
    return (gate_capped * mx.sigmoid(gate) * up_capped).astype(input_dtype)


class L2Clip(nn.Module):
    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold

    def __call__(self, hidden_states: mx.array, tau: float = 1.0) -> mx.array:
        if hasattr(mx.fast, "inkling_l2_clip"):
            return mx.fast.inkling_l2_clip(hidden_states, None, self.threshold, tau)
        out = _l2_clip(hidden_states, 1.0, self.threshold)
        if tau != 1.0:
            out = (out.astype(mx.float32) * tau).astype(out.dtype)
        return out


class ScaledL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.scale = mx.ones((num_heads, head_dim))

    def __call__(self, hidden_states: mx.array, tau: float = 1.0) -> mx.array:
        if hasattr(mx.fast, "inkling_l2_clip"):
            return mx.fast.inkling_l2_clip(
                hidden_states, self.scale, self.threshold, tau
            )
        out = _l2_clip(hidden_states, self.scale, self.threshold)
        if tau != 1.0:
            out = (out.astype(mx.float32) * tau).astype(out.dtype)
        return out


class RelativeLogits(nn.Module):
    def __init__(self, d_rel: int, rel_extent: int):
        super().__init__()
        self.proj = mx.zeros((d_rel, rel_extent))

    def __call__(self, relative_states: mx.array) -> mx.array:
        proj = (
            self.proj
            if self.proj.dtype == relative_states.dtype
            else self.proj.astype(relative_states.dtype)
        )
        return relative_states @ proj


def _conv_input(
    hidden_states: mx.array,
    conv_state: mx.array | None,
    conv_mask: mx.array | None,
    kernel_size: int,
) -> mx.array:
    if conv_mask is not None:
        hidden_states = mx.where(conv_mask[..., None], hidden_states, 0)
    if conv_state is None:
        shape = (*hidden_states.shape[:-2], kernel_size - 1, hidden_states.shape[-1])
        conv_state = mx.zeros(shape, hidden_states.dtype)
    return mx.concatenate([conv_state, hidden_states], axis=-2)


def _conv_state(window: mx.array, lengths: mx.array | None, n: int) -> mx.array:
    lead, L, D = window.shape[:-2], window.shape[-2], window.shape[-1]
    if lengths is None:
        pos = mx.arange(L - n, L).reshape((1,) * len(lead) + (n, 1))
    else:
        ends = mx.clip(mx.asarray(lengths), 0, L - n)
        if ends.shape != lead:
            if ends.size == int(math.prod(lead)):
                ends = ends.reshape(lead)
            else:
                ends = mx.broadcast_to(ends, lead)
        pos = (ends[..., None] + mx.arange(n))[..., None]
    # A gather copies, so the state does not keep the input in memory.
    pos = mx.broadcast_to(pos, (*lead, n, D))
    return mx.take_along_axis(window, pos, axis=-2)


class ShortConvolution(nn.Module):
    def __init__(self, dims: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(dims, dims, kernel_size, groups=dims, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        conv_state: mx.array | None,
        conv_mask: mx.array | None,
        *,
        mtp_capture: bool = False,
    ) -> tuple[mx.array, mx.array | tuple]:
        K = self.kernel_size
        if (
            conv_mask is None
            and conv_state is not None
            and hidden_states.ndim == 3
            and conv_state.ndim == 3
            and 1 <= hidden_states.shape[1] <= 16
            and conv_state.shape[1] == K - 1
            and hidden_states.dtype == mx.bfloat16
            and conv_state.dtype == mx.bfloat16
            and self.conv1d.weight.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_short_conv")
        ):
            out, new_state = mx.fast.inkling_short_conv(
                conv_state, hidden_states, self.conv1d.weight, 1.0 / math.sqrt(K + 1)
            )
            if mtp_capture:
                return out, (conv_state, hidden_states, new_state)
            return out, new_state
        residual = hidden_states.astype(mx.float32)
        window = _conv_input(hidden_states, conv_state, conv_mask, K)
        # As the reference, the conv runs in the weight dtype.
        lead = window.shape[:-2]
        flat = window.reshape(-1, *window.shape[-2:])
        out = self.conv1d(flat.astype(self.conv1d.weight.dtype))
        out = out.reshape(*lead, *out.shape[-2:])
        out = (out.astype(mx.float32) + residual) / math.sqrt(K + 1)
        return out.astype(hidden_states.dtype), window


class DynamicShortConvolution(nn.Module):
    def __init__(self, dims: int, input_dims: int, num_heads: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.static_weight = mx.zeros((kernel_size, dims))
        self.weight_proj = nn.Linear(input_dims, num_heads * kernel_size, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        dynamic_input: mx.array,
        conv_state: mx.array | None,
        conv_mask: mx.array | None,
        *,
        mtp_capture: bool = False,
    ) -> tuple[mx.array, mx.array | tuple]:
        K, H = self.kernel_size, self.num_heads
        if (
            conv_mask is None
            and conv_state is not None
            and hidden_states.ndim == 3
            and conv_state.ndim == 3
            and 1 <= hidden_states.shape[1] <= 16
            and conv_state.shape[1] == K - 1
            and hidden_states.dtype == mx.bfloat16
            and conv_state.dtype == mx.bfloat16
            and self.static_weight.dtype in (mx.bfloat16, mx.float32)
            and hasattr(mx.fast, "inkling_dyn_short_conv")
        ):
            dyn_w = self.weight_proj(dynamic_input)
            if dyn_w.dtype == mx.bfloat16:
                out, new_state = mx.fast.inkling_dyn_short_conv(
                    conv_state,
                    hidden_states,
                    dyn_w,
                    self.static_weight,
                    H,
                    1.0 / math.sqrt(2 * K + 1),
                )
                if mtp_capture:
                    return out, (conv_state, hidden_states, new_state)
                return out, new_state
        lead = hidden_states.shape[:-2]
        L, C = hidden_states.shape[-2:]
        B = int(math.prod(lead))
        flat_dyn = dynamic_input.reshape(B, L, dynamic_input.shape[-1])
        dynamic_weights = self.weight_proj(flat_dyn).astype(mx.float32)
        dynamic_weights = dynamic_weights.reshape(B, L, H, 1, K)
        static_weights = self.static_weight.astype(mx.float32).T.reshape(H, -1, K)
        weights = static_weights + dynamic_weights

        window = _conv_input(hidden_states, conv_state, conv_mask, K)
        flat_window = window.reshape(B, *window.shape[-2:])
        windows = mx.stack(
            [flat_window[:, K - 1 - lag : K - 1 - lag + L] for lag in range(K)],
            axis=-1,
        )
        windows = windows.reshape(B, L, H, -1, K)
        out = (windows * weights).sum(axis=-1).reshape(*lead, L, C)
        out = (out + hidden_states.astype(mx.float32)) / math.sqrt(2 * K + 1)
        return out.astype(hidden_states.dtype), window


def _positions(offset, length: int) -> mx.array:
    pos = mx.arange(length)
    if isinstance(offset, mx.array):
        return offset[:, None] + pos
    return pos + offset


def _key_positions(cache: Any, num_keys: int, num_queries: int, end) -> mx.array:
    k = mx.arange(num_keys)
    if num_queries == 1 and isinstance(cache, (RotatingKVCache, BatchRotatingKVCache)):
        # A decode step writes in place, so the keys can be rotated.
        k = (k - cache._idx) % num_keys
    if isinstance(end, mx.array):
        return (end - num_keys)[:, None] + k
    return k + (end - num_keys)


def _attention_reference(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    position_bias: mx.array,
    sinks: mx.array,
    *,
    scale: float,
    window: int,
    query_positions: mx.array,
    key_positions: mx.array,
) -> mx.array:
    B, Hq, L, D = query.shape
    Hkv, S = key.shape[1], key.shape[2]
    R = position_bias.shape[-1]
    distance = query_positions[..., :, None] - key_positions[..., None, :]
    visible = (distance >= 0) & (key_positions[..., None, :] >= 0)
    if window:
        visible = visible & (distance < window)
    if distance.ndim == 3:
        distance, visible = distance[:, None], visible[:, None]
    bias = mx.take_along_axis(
        position_bias.transpose(0, 2, 1, 3),
        mx.broadcast_to(mx.clip(distance, 0, R - 1), (B, Hq, L, S)),
        axis=-1,
    )
    bias = mx.where(distance < R, bias.astype(mx.float32), 0.0)
    attention_mask = mx.where(visible, bias, -mx.inf).reshape(B, Hkv, -1, L, S)

    query = query.astype(mx.float32).reshape(B, Hkv, -1, L, D)
    key = key.astype(mx.float32)[:, :, None]
    attn_weights = (query @ key.swapaxes(-1, -2)) * scale + attention_mask
    sinks = sinks.astype(mx.float32).transpose(0, 2, 1).reshape(B, Hkv, -1, L, 1)
    combined_logits = mx.concatenate([attn_weights, sinks], axis=-1)
    attn_weights = mx.softmax(combined_logits, axis=-1)[..., :S]
    attn_output = attn_weights.astype(value.dtype) @ value[:, :, None]
    return attn_output.reshape(B, Hq, L, D).transpose(0, 2, 1, 3)


class Attention(nn.Module):
    def __init__(self, args: TextArgs, *, sliding: bool):
        super().__init__()
        if sliding:
            self.num_heads = args.swa_num_attention_heads
            self.num_key_value_heads = args.swa_num_key_value_heads
            self.head_dim = args.swa_head_dim
            self.sliding_window = args.sliding_window_size
            rel_extent = args.sliding_window_size
        else:
            self.num_heads = args.num_attention_heads
            self.num_key_value_heads = args.num_key_value_heads
            self.head_dim = args.head_dim
            self.sliding_window = 0
            rel_extent = args.rel_extent
        self.scaling = self.head_dim**-0.5

        dim = args.hidden_size
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(dim, q_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.r_proj = nn.Linear(dim, self.num_heads * args.d_rel, bias=False)
        self.o_proj = nn.Linear(q_dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, q_dim, bias=False)
        self.sink_proj = nn.Linear(dim, self.num_heads, bias=False)
        self.rel_logits_proj = RelativeLogits(args.d_rel, rel_extent)
        self.q_l2_clip = ScaledL2Clip(
            self.num_heads, self.head_dim, args.qk_l2_clip_threshold
        )
        self.k_l2_clip = L2Clip(args.qk_l2_clip_threshold)
        self.rel_l2_clip = ScaledL2Clip(
            self.num_heads, args.d_rel, args.rel_l2_clip_threshold
        )
        self.eps = args.rms_norm_eps

    def _ensure_packed_qkvrg(self):
        if self.training or os.environ.get("MLX_OMARCHY_INKLING_FUSED_QKV", "1") == "0":
            return None, None
        projs = (
            self.q_proj,
            self.r_proj,
            self.gate_proj,
            self.sink_proj,
            self.k_proj,
            self.v_proj,
        )
        if not all(
            isinstance(p, nn.QuantizedLinear)
            and p.bits == 4
            and p.group_size == 64
            and getattr(p, "mode", "affine") == "affine"
            and getattr(p, "bias", None) is None
            and p.weight.ndim == 2
            for p in projs
        ):
            return None, None
        sig = tuple((id(p.weight), id(p.scales), id(p.biases)) for p in projs)
        if getattr(self, "_packed_qkvrg_sig", None) == sig:
            return self._packed_qkvrg, self._packed_qrgs
        if (
            len({(p.weight.dtype, p.scales.dtype, p.biases.dtype) for p in projs}) != 1
            or len({(p.weight.shape[1], p.scales.shape[1], p.biases.shape[1]) for p in projs}) != 1
        ):
            return None, None
        w = mx.concatenate([p.weight for p in projs], axis=0)
        s = mx.concatenate([p.scales for p in projs], axis=0)
        b = mx.concatenate([p.biases for p in projs], axis=0)
        mx.eval(w, s, b)
        offs = [0]
        for p in projs:
            offs.append(offs[-1] + p.weight.shape[0])
        for i, p in enumerate(projs):
            p.weight = w[offs[i] : offs[i + 1]]
            p.scales = s[offs[i] : offs[i + 1]]
            p.biases = b[offs[i] : offs[i + 1]]
        self._packed_qkvrg = (w, s, b, tuple(offs))
        self._packed_qrgs = (
            w[: offs[4]],
            s[: offs[4]],
            b[: offs[4]],
            tuple(offs[:5]),
        )
        self._packed_qkvrg_sig = tuple(
            (id(p.weight), id(p.scales), id(p.biases)) for p in projs
        )
        return self._packed_qkvrg, self._packed_qrgs

    def _attend(
        self,
        hidden_states: mx.array,
        query_states: mx.array,
        key_states: mx.array,
        value_states: mx.array,
        relative_states: mx.array,
        cache: Any | None,
        tau: mx.array | None = None,
        *,
        gate: mx.array | None = None,
        sinks: mx.array | None = None,
        normed: bool = False,
        qkv_transposed: bool = False,
        rel_raw: mx.array | None = None,
    ) -> mx.array:
        B, L, _ = hidden_states.shape
        if gate is None:
            gate = self.gate_proj(hidden_states)
        if sinks is None:
            sinks = self.sink_proj(hidden_states)

        if not qkv_transposed:
            query_states = query_states.reshape(B, L, self.num_heads, -1)
            key_states = key_states.reshape(B, L, self.num_key_value_heads, -1)
            value_states = value_states.reshape(B, L, self.num_key_value_heads, -1)
        relative_states = relative_states.reshape(B, L, self.num_heads, -1)
        tau_scalar = tau if isinstance(tau, float) else 1.0
        rel_tau = 1.0
        if normed:
            # The caller ran inkling_qkvr_conv_norm, which applies these norms.
            pass
        elif (
            hasattr(mx.fast, "inkling_qkvr_norm")
            and query_states.dtype == mx.bfloat16
            and key_states.dtype == mx.bfloat16
            and value_states.dtype == mx.bfloat16
            and relative_states.dtype == mx.bfloat16
            and self.q_l2_clip.scale.dtype == mx.bfloat16
            and self.rel_l2_clip.scale.dtype == mx.bfloat16
        ):
            # The rel-logits mask normalizes this raw r itself, so it does not
            # wait for the head norm; a scalar tau rounds as the norm rounds it.
            if (
                rel_raw is None
                and (tau is None or isinstance(tau, float))
                and os.environ.get("MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM", "1") != "0"
            ):
                rel_raw, rel_tau = relative_states, tau_scalar
            want_tqkv = (B == 1 and L > 1)
            try:
                (
                    query_states,
                    key_states,
                    value_states,
                    relative_states,
                ) = mx.fast.inkling_qkvr_norm(
                    query_states,
                    self.q_l2_clip.scale,
                    key_states,
                    value_states,
                    relative_states,
                    self.rel_l2_clip.scale,
                    self.q_l2_clip.threshold,
                    self.rel_l2_clip.threshold,
                    tau_scalar,
                    self.eps,
                    want_tqkv,
                )
                qkv_transposed = want_tqkv
            except TypeError:
                (
                    query_states,
                    key_states,
                    value_states,
                    relative_states,
                ) = mx.fast.inkling_qkvr_norm(
                    query_states,
                    self.q_l2_clip.scale,
                    key_states,
                    value_states,
                    relative_states,
                    self.rel_l2_clip.scale,
                    self.q_l2_clip.threshold,
                    self.rel_l2_clip.threshold,
                    tau_scalar,
                    self.eps,
                )
        else:
            query_states = self.q_l2_clip(query_states, tau=tau_scalar)
            key_states = self.k_l2_clip(key_states)
            value_states = unweighted_rms_norm(
                value_states.astype(mx.float32), self.eps
            ).astype(value_states.dtype)
            relative_states = self.rel_l2_clip(relative_states, tau=tau_scalar)
        if tau is not None and not isinstance(tau, float):
            q_tau = tau.reshape(1, 1, L, 1) if qkv_transposed else tau
            query_states = (query_states.astype(mx.float32) * q_tau).astype(
                query_states.dtype
            )
            relative_states = (relative_states.astype(mx.float32) * tau).astype(
                relative_states.dtype
            )
        use_rel_logits_mask = (
            1 <= L <= 16
            and B == 1
            and query_states.dtype == mx.bfloat16
            and relative_states.dtype == mx.bfloat16
            and self.rel_logits_proj.proj.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_rel_logits_mask")
        )
        position_bias = (
            None if use_rel_logits_mask else self.rel_logits_proj(relative_states)
        )

        if not qkv_transposed:
            query_states = query_states.transpose(0, 2, 1, 3)
            key_states = key_states.transpose(0, 2, 1, 3)
            value_states = value_states.transpose(0, 2, 1, 3)
        if cache is not None:
            if (
                L > 1
                and isinstance(cache, RotatingKVCache)
                and isinstance(cache.keys, mx.array)
                and cache.offset == cache._idx
                and cache._idx + L <= cache.max_size
            ):
                if cache._idx + L > cache.keys.shape[2]:
                    grow = min(max(cache.step, L), cache.max_size - cache.keys.shape[2])
                    b_c, h_c, _, dk_c = key_states.shape
                    dv_c = value_states.shape[3]
                    cache.keys = mx.concatenate(
                        [cache.keys, mx.zeros((b_c, h_c, grow, dk_c), key_states.dtype)],
                        axis=2,
                    )
                    cache.values = mx.concatenate(
                        [cache.values, mx.zeros((b_c, h_c, grow, dv_c), value_states.dtype)],
                        axis=2,
                    )
                cache.keys[..., cache._idx : cache._idx + L, :] = key_states
                cache.values[..., cache._idx : cache._idx + L, :] = value_states
                cache.offset += L
                cache._idx += L
                if hasattr(cache, "keys_and_values"):
                    key_states, value_states = cache.keys_and_values()
                elif cache.offset < cache.max_size:
                    key_states = cache.keys[..., : cache.offset, :]
                    value_states = cache.values[..., : cache.offset, :]
                else:
                    key_states, value_states = cache.keys, cache.values
            else:
                key_states, value_states = cache.update_and_fetch(key_states, value_states)
        attn_output = self._attention(
            query_states,
            key_states,
            value_states,
            position_bias,
            sinks,
            cache,
            relative_states=relative_states if use_rel_logits_mask else None,
            rel_raw=rel_raw if use_rel_logits_mask else None,
            rel_tau=rel_tau,
        )

        if (
            attn_output.dtype == mx.bfloat16
            and gate.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_gated_mul")
        ):
            attn_output = mx.fast.inkling_gated_mul(
                attn_output, gate.reshape(attn_output.shape)
            ).reshape(B, L, -1)
            return self.o_proj(attn_output)
        attn_output = attn_output.reshape(B, L, -1).astype(mx.float32)
        attn_output = attn_output * mx.sigmoid(gate.astype(mx.float32))
        return self.o_proj(attn_output.astype(gate.dtype))

    def _attend_rows(
        self,
        hidden_states: mx.array,
        query_states: mx.array,
        rows_meta: list,
        relative_states: mx.array,
        *,
        rel_raw: mx.array | None = None,
        gate: mx.array | None = None,
        sinks: mx.array | None = None,
    ) -> mx.array:
        # Batched counterpart of the normed L == 1 _attend path: rows are
        # grouped by post-update k_len so one batched
        # scaled_dot_product_attention serves each group (the SDPA_ROWS
        # kernels, MLX_OMARCHY_SDPA_SINGLE_MS_ROWS=1). The rel-logits mask
        # and the cache update stay per row and every stacked operand is
        # value-identical to the per-row path, so the result is
        # bit-identical to running _attend row by row. rows_meta[i] holds
        # (kk, vv, S, end, rot_idx, is_rot) captured when the caller ran
        # update_and_fetch in-loop: later rows may advance a shared cache,
        # so these must not be re-read from the cache object here.
        G = hidden_states.shape[0]
        if gate is None:
            gate = self.gate_proj(hidden_states)
        if sinks is None:
            sinks = self.sink_proj(hidden_states)
        q = query_states.reshape(G, 1, self.num_heads, -1).transpose(
            0, 2, 1, 3
        )
        rel_in = rel_raw if rel_raw is not None else relative_states
        use_mask_norm = (
            rel_raw is not None
            and hasattr(mx.fast, "inkling_rel_logits_mask_norm")
        )
        S_max = max(m[2] for m in rows_meta)
        rows_kv: list = [None] * G
        masks: list = [None] * G
        for i in range(G):
            kk, vv, S, end, rot_idx, is_rot = rows_meta[i]
            rows_kv[i] = (kk, vv)
            if use_mask_norm:
                masks[i] = mx.fast.inkling_rel_logits_mask_norm(
                    rel_in[i].reshape(1, self.num_heads, -1),
                    self.rel_l2_clip.scale,
                    self.rel_logits_proj.proj,
                    self.rel_l2_clip.threshold,
                    1.0,
                    end - 1,
                    end,
                    rot_idx,
                    S,
                    self.sliding_window,
                    is_rot,
                )
            else:
                masks[i] = mx.fast.inkling_rel_logits_mask(
                    relative_states[i].reshape(1, self.num_heads, -1),
                    self.rel_logits_proj.proj,
                    end - 1,
                    end,
                    rot_idx,
                    S,
                    self.sliding_window,
                    is_rot,
                )
            if S < S_max:
                pad = S_max - S
                kk = mx.concatenate(
                    [
                        kk,
                        mx.zeros(
                            (1, kk.shape[1], pad, kk.shape[3]),
                            dtype=kk.dtype,
                        ),
                    ],
                    axis=2,
                )
                vv = mx.concatenate(
                    [
                        vv,
                        mx.zeros(
                            (1, vv.shape[1], pad, vv.shape[3]),
                            dtype=vv.dtype,
                        ),
                    ],
                    axis=2,
                )
                masks[i] = mx.concatenate(
                    [
                        masks[i],
                        mx.full(
                            masks[i].shape[:-1] + (pad,),
                            float("-inf"),
                            dtype=masks[i].dtype,
                        ),
                    ],
                    axis=-1,
                )
                rows_kv[i] = (kk, vv)
        kk = mx.concatenate([rows_kv[i][0] for i in range(G)], axis=0)
        vv = mx.concatenate([rows_kv[i][1] for i in range(G)], axis=0)
        mm = mx.concatenate(masks, axis=0)
        ss = mx.stack([sinks[i, 0] for i in range(G)])
        if ss.dtype != q.dtype:
            ss = ss.astype(q.dtype)
        attn_output = mx.fast.scaled_dot_product_attention(
            q, kk, vv, scale=self.scaling, mask=mm, sinks=ss
        ).transpose(0, 2, 1, 3)
        if (
            attn_output.dtype == mx.bfloat16
            and gate.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_gated_mul")
        ):
            attn_output = mx.fast.inkling_gated_mul(
                attn_output, gate.reshape(attn_output.shape)
            ).reshape(G, 1, -1)
            return self.o_proj(attn_output)
        attn_output = attn_output.reshape(G, 1, -1).astype(mx.float32)
        attn_output = attn_output * mx.sigmoid(gate.astype(mx.float32))
        return self.o_proj(attn_output.astype(gate.dtype))

    def _attention(
        self, query, key, value, position_bias, sinks, cache, relative_states=None,
        rel_raw=None, rel_tau=1.0,
    ) -> mx.array:
        B, _, L, _ = query.shape
        if isinstance(key, (tuple, list)):
            S = key[0].shape[2]
            end = cache.offset if cache is not None else L
            group_size = getattr(cache, "group_size", 64)
            bits = getattr(cache, "bits", 8)
            if (
                1 <= L <= 8
                and B == 1
                and bits == 8
                and group_size == 64
                and query.shape[-1] == 128
                and hasattr(mx.fast, "quantized_sdpa_decode")
            ):
                if (
                    relative_states is not None
                    and not self.training
                    and not isinstance(end, mx.array)
                    and query.dtype == mx.bfloat16
                    and relative_states.dtype == mx.bfloat16
                    and self.rel_logits_proj.proj.dtype == mx.bfloat16
                    and hasattr(mx.fast, "inkling_rel_logits_mask")
                ):
                    is_rot = (L == 1) and isinstance(
                        cache, (RotatingKVCache, BatchRotatingKVCache)
                    )
                    rot_idx = int(cache._idx) if is_rot else 0
                    mask = mx.fast.inkling_rel_logits_mask(
                        relative_states.squeeze(0),
                        self.rel_logits_proj.proj,
                        int(end) - L,
                        int(end),
                        rot_idx,
                        S,
                        self.sliding_window,
                        is_rot,
                    )
                    sink_in = (sinks[0, 0] if L == 1 else sinks[0]).astype(query.dtype)
                else:
                    query_positions = _positions(end - L, L)
                    key_positions = _key_positions(cache, S, L, end)
                    if position_bias is None:
                        position_bias = self.rel_logits_proj(relative_states)
                    R = position_bias.shape[-1]
                    if L == 1:
                        distance = query_positions.reshape(1) - key_positions.reshape(S)
                        bias = mx.take(
                            position_bias[0, 0], mx.clip(distance, 0, R - 1), axis=-1
                        )
                        bias = mx.where(distance < R, bias, mx.zeros_like(bias))
                        visible = (distance >= 0) & (key_positions.reshape(S) >= 0)
                        if self.sliding_window:
                            visible = visible & (distance < self.sliding_window)
                        mask = mx.where(visible, bias, -mx.inf).astype(query.dtype)[
                            None, :, None, :
                        ]
                        sink_in = sinks[0, 0].astype(query.dtype)
                    else:
                        qpos = query_positions.reshape(L, 1)
                        kpos = key_positions.reshape(1, S)
                        distance = qpos - kpos
                        Hq = query.shape[1]
                        idx = mx.broadcast_to(
                            mx.clip(distance[:, None, :], 0, R - 1), (L, Hq, S)
                        )
                        bias = mx.take_along_axis(position_bias[0], idx, axis=-1)
                        bias = mx.where(distance[:, None, :] < R, bias, mx.zeros_like(bias))
                        visible = (distance >= 0) & (kpos >= 0)
                        if self.sliding_window:
                            visible = visible & (distance < self.sliding_window)
                        mask = (
                            mx.where(visible[:, None, :], bias, -mx.inf)
                            .astype(query.dtype)
                            .transpose(1, 0, 2)[None]
                        )
                        sink_in = sinks[0].astype(query.dtype)
                attn_output = mx.fast.quantized_sdpa_decode(
                    query,
                    key[0],
                    key[1],
                    key[2],
                    value[0],
                    value[1],
                    value[2],
                    scale=self.scaling,
                    group_size=group_size,
                    bits=bits,
                    mask=mask,
                    sinks=sink_in,
                )
                return attn_output.transpose(0, 2, 1, 3)
            key = mx.dequantize(*key, group_size=group_size, bits=bits)
            value = mx.dequantize(*value, group_size=group_size, bits=bits)
        S = key.shape[2]
        end = cache.offset if cache is not None else L
        bf16 = query.dtype == key.dtype == value.dtype == mx.bfloat16
        if (
            relative_states is not None
            and 1 <= L <= 16
            and B == 1
            and not self.training
            and not isinstance(end, mx.array)
            and bf16
            and hasattr(mx.fast, "inkling_rel_logits_mask")
        ):
            is_rot = (L == 1) and isinstance(
                cache, (RotatingKVCache, BatchRotatingKVCache)
            )
            rot_idx = int(cache._idx) if is_rot else 0
            if rel_raw is not None and hasattr(mx.fast, "inkling_rel_logits_mask_norm"):
                # rel_raw is r before the head norm and rel_tau the norm's
                # scalar tau. The mask normalizes r itself, so it does not
                # wait for that norm.
                mask = mx.fast.inkling_rel_logits_mask_norm(
                    rel_raw.squeeze(0),
                    self.rel_l2_clip.scale,
                    self.rel_logits_proj.proj,
                    self.rel_l2_clip.threshold,
                    rel_tau,
                    int(end) - L,
                    int(end),
                    rot_idx,
                    S,
                    self.sliding_window,
                    is_rot,
                )
            else:
                mask = mx.fast.inkling_rel_logits_mask(
                    relative_states.squeeze(0),
                    self.rel_logits_proj.proj,
                    int(end) - L,
                    int(end),
                    rot_idx,
                    S,
                    self.sliding_window,
                    is_rot,
                )
            sink_in = sinks[0, 0] if L == 1 else sinks[0]
            if sink_in.dtype != query.dtype:
                sink_in = sink_in.astype(query.dtype)
            attn_output = mx.fast.scaled_dot_product_attention(
                query,
                key,
                value,
                scale=self.scaling,
                mask=mask,
                sinks=sink_in,
            )
            return attn_output.transpose(0, 2, 1, 3)
        if position_bias is None:
            position_bias = self.rel_logits_proj(relative_states)
        if L > 1 and not self.training and _use_kernels() and bf16:
            key_start = mx.broadcast_to(S - end, (B,))
            return relative_attention(
                query,
                key,
                value,
                position_bias,
                sinks,
                scale=self.scaling,
                window=self.sliding_window,
                key_start=key_start,
            )
        if (
            B == 1
            and L > 16
            and not self.training
            and bf16
            and not isinstance(end, mx.array)
            and position_bias.dtype == mx.bfloat16
            and sinks.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_relative_attention")
        ):
            # Fused Vulkan twin of relative_attention; parts without the
            # fused route compute _attention_reference inside the op.
            return mx.fast.inkling_relative_attention(
                query,
                key,
                value,
                position_bias,
                sinks,
                scale=self.scaling,
                window=self.sliding_window,
                key_start=max(S - int(end), 0),
            )

        if (
            1 <= L <= 16
            and B == 1
            and not isinstance(end, mx.array)
            and bf16
            and position_bias.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_rel_mask")
        ):
            is_rot = isinstance(cache, (RotatingKVCache, BatchRotatingKVCache))
            rot_idx = int(cache._idx) if is_rot else 0
            pb_in = position_bias[0, 0] if L == 1 else position_bias[0]
            mask = mx.fast.inkling_rel_mask(
                pb_in,
                int(end) - L,
                int(end),
                rot_idx,
                S,
                self.sliding_window,
                is_rot,
            )
            sink_vec = sinks[0, 0] if L == 1 else sinks[0]
            if sink_vec.dtype != query.dtype:
                sink_vec = sink_vec.astype(query.dtype)
            attn_output = mx.fast.scaled_dot_product_attention(
                query,
                key,
                value,
                scale=self.scaling,
                mask=mask,
                sinks=sink_vec,
            )
            return attn_output.transpose(0, 2, 1, 3)

        query_positions = _positions(end - L, L)
        key_positions = _key_positions(cache, S, L, end)
        if L == 1 and B == 1:
            # The fused attention takes the sinks of one row.
            distance = query_positions.reshape(1) - key_positions.reshape(S)
            R = position_bias.shape[-1]
            bias = mx.take(position_bias[0, 0], mx.clip(distance, 0, R - 1), axis=-1)
            bias = mx.where(distance < R, bias, mx.zeros_like(bias))
            visible = (distance >= 0) & (key_positions.reshape(S) >= 0)
            if self.sliding_window:
                visible = visible & (distance < self.sliding_window)
            mask = mx.where(visible, bias, -mx.inf).astype(query.dtype)
            attn_output = mx.fast.scaled_dot_product_attention(
                query,
                key,
                value,
                scale=self.scaling,
                mask=mask[None, :, None, :],
                sinks=sinks[0, 0].astype(query.dtype),
            )
            return attn_output.transpose(0, 2, 1, 3)

        if B == 1 and 1 < L <= 16 and not self.training and bf16:
            import os

            if os.environ.get("MLX_OMARCHY_INKLING2_MTP_ROW_SDPA", "1") != "0":
                # Per-row fused SDPA matches L == 1 online-softmax rounding
                # bit-for-bit during speculative verification (L = 2..16).
                R = position_bias.shape[-1]
                Hq = query.shape[1]
                qpos = query_positions.reshape(L, 1)
                kpos = key_positions.reshape(1, S)
                distance = qpos - kpos
                idx = mx.broadcast_to(
                    mx.clip(distance[:, None, :], 0, R - 1), (L, Hq, S)
                )
                bias = mx.take_along_axis(position_bias[0], idx, axis=-1)
                bias = mx.where(distance[:, None, :] < R, bias, mx.zeros_like(bias))
                visible = (distance >= 0) & (kpos >= 0)
                if self.sliding_window:
                    visible = visible & (distance < self.sliding_window)
                mask = mx.where(visible[:, None, :], bias, -mx.inf).astype(query.dtype)
                rows = [
                    mx.fast.scaled_dot_product_attention(
                        query[:, :, i : i + 1, :],
                        key,
                        value,
                        scale=self.scaling,
                        mask=mask[i][None, :, None, :],
                        sinks=sinks[0, i].astype(query.dtype),
                    )
                    for i in range(L)
                ]
                return mx.concatenate(rows, axis=2).transpose(0, 2, 1, 3)

        return _attention_reference(
            query,
            key,
            value,
            position_bias,
            sinks,
            scale=self.scaling,
            window=self.sliding_window,
            query_positions=query_positions,
            key_positions=key_positions,
        )


class SlidingAttention(Attention):
    def __init__(self, args: TextArgs):
        super().__init__(args, sliding=True)
        dims = self.num_key_value_heads * self.head_dim
        self.k_sconv = ShortConvolution(dims, args.sconv_kernel_size)
        self.v_sconv = ShortConvolution(dims, args.sconv_kernel_size)

    def __call__(
        self,
        hidden_states: mx.array,
        key_hidden_states: mx.array,
        value_hidden_states: mx.array,
        *,
        cache: Any | None,
        conv_states: list,
        conv_mask: mx.array | None,
    ) -> mx.array:
        kv_cache = cache[0] if cache is not None else None
        mtp_cap = cache is not None and getattr(cache[1], "mtp_capture", False)
        if hidden_states.shape[0] == 1 and hidden_states.shape[1] <= 8:
            packed_all, packed_qrgs = self._ensure_packed_qkvrg()
            if (
                packed_all is not None
                and hidden_states is key_hidden_states
                and hidden_states is value_hidden_states
            ):
                w, s, b, offs = packed_all
                fused = mx.quantized_matmul(
                    hidden_states, w, scales=s, biases=b, transpose=True, group_size=64, bits=4
                )
                return self._conv_attend(
                    hidden_states,
                    fused[..., offs[0] : offs[1]],
                    fused[..., offs[4] : offs[5]],
                    fused[..., offs[5] : offs[6]],
                    fused[..., offs[1] : offs[2]],
                    kv_cache,
                    conv_states,
                    conv_mask,
                    mtp_cap,
                    gate=fused[..., offs[2] : offs[3]],
                    sinks=fused[..., offs[3] : offs[4]],
                )
            if packed_qrgs is not None:
                w, s, b, offs = packed_qrgs
                qrgs = mx.quantized_matmul(
                    hidden_states, w, scales=s, biases=b, transpose=True, group_size=64, bits=4
                )
                return self._conv_attend(
                    hidden_states,
                    qrgs[..., offs[0] : offs[1]],
                    self.k_proj(key_hidden_states),
                    self.v_proj(value_hidden_states),
                    qrgs[..., offs[1] : offs[2]],
                    kv_cache,
                    conv_states,
                    conv_mask,
                    mtp_cap,
                    gate=qrgs[..., offs[2] : offs[3]],
                    sinks=qrgs[..., offs[3] : offs[4]],
                )
        return self._conv_attend(
            hidden_states,
            self.q_proj(hidden_states),
            self.k_proj(key_hidden_states),
            self.v_proj(value_hidden_states),
            self.r_proj(hidden_states),
            kv_cache,
            conv_states,
            conv_mask,
            mtp_cap,
        )

    def _conv_sdpa_decode(
        self, q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, cache, K, kwargs
    ):
        """This decode token's gated attention output straight from the raw
        projections and the cache rows before it, or None where
        mx.fast.inkling_conv_sdpa_decode does not apply."""
        gate = kwargs.get("gate")
        sinks = kwargs.get("sinks")
        if (
            q4.shape[1] != 1
            or gate is None
            or sinks is None
            or not hasattr(mx.fast, "inkling_conv_sdpa_decode")
            or os.environ.get("MLX_OMARCHY_INKLING_CONV_SDPA", "1") == "0"
            or type(cache) is not RotatingKVCache
            or not isinstance(cache.keys, mx.array)
            or not 1 <= cache.offset <= 255
            or cache.offset != cache._idx
            or cache.offset + 1 > cache.max_size
        ):
            return None
        if any(
            a.dtype != mx.bfloat16
            for a in (cache.keys, cache.values, gate, sinks, self.rel_logits_proj.proj)
        ):
            return None
        return mx.fast.inkling_conv_sdpa_decode(
            q4,
            self.q_l2_clip.scale,
            k4,
            v4,
            r4,
            self.rel_l2_clip.scale,
            k_state,
            k_weight,
            v_state,
            v_weight,
            cache.keys[..., : cache.offset, :],
            cache.values[..., : cache.offset, :],
            self.rel_logits_proj.proj,
            sinks.reshape(-1),
            gate,
            self.q_l2_clip.threshold,
            self.rel_l2_clip.threshold,
            1.0 / math.sqrt(K + 1),
            self.eps,
            self.scaling,
            self.sliding_window,
        )

    def _conv_attend(
        self,
        hidden_states: mx.array,
        query_states: mx.array,
        key_raw: mx.array,
        value_raw: mx.array,
        relative_states: mx.array,
        kv_cache: Any | None,
        conv_states: list,
        conv_mask: mx.array | None,
        mtp_cap: bool,
        **kwargs,
    ) -> mx.array:
        k_state, v_state = conv_states[0], conv_states[1]
        K = self.k_sconv.kernel_size
        k_weight = self.k_sconv.conv1d.weight
        v_weight = self.v_sconv.conv1d.weight
        # Decode and MTP verify (B == 1, 1 <= L <= 16): fold the K and V short
        # convs into the head-norm kernel instead of two extra dispatches.
        if (
            hidden_states.shape[0] == 1
            and 1 <= hidden_states.shape[1] <= 16
            and K == 4
            and conv_mask is None
            and k_state is not None
            and v_state is not None
            and k_state.shape == (1, K - 1, key_raw.shape[-1])
            and v_state.shape == k_state.shape
            and all(
                a.dtype == mx.bfloat16
                for a in (
                    query_states,
                    key_raw,
                    value_raw,
                    relative_states,
                    k_state,
                    v_state,
                    k_weight,
                    v_weight,
                    self.q_l2_clip.scale,
                    self.rel_l2_clip.scale,
                )
            )
            and hasattr(mx.fast, "inkling_qkvr_conv_norm")
            and os.environ.get("MLX_OMARCHY_INKLING_KV_CONV_NORM", "1") != "0"
        ):
            L = hidden_states.shape[1]
            q4 = query_states.reshape(1, L, self.num_heads, -1)
            k4 = key_raw.reshape(1, L, self.num_key_value_heads, -1)
            v4 = value_raw.reshape(1, L, self.num_key_value_heads, -1)
            r4 = relative_states.reshape(1, L, self.num_heads, -1)
            want_tqkv = L > 1
            # A decode token with a short cache: one kernel computes its
            # attention from the raw projections and the cache rows before it,
            # so it does not wait for the head norm, which still writes this
            # token's cache row and the conv states.
            attn = None
            if not mtp_cap:
                attn = self._conv_sdpa_decode(
                    q4, k4, v4, r4, k_state, k_weight, v_state, v_weight, kv_cache, K, kwargs
                )
            try:
                q, k, v, r, k_new, v_new = mx.fast.inkling_qkvr_conv_norm(
                    q4,
                    self.q_l2_clip.scale,
                    k4,
                    v4,
                    r4,
                    self.rel_l2_clip.scale,
                    k_state,
                    k_weight,
                    v_state,
                    v_weight,
                    self.q_l2_clip.threshold,
                    self.rel_l2_clip.threshold,
                    1.0 / math.sqrt(K + 1),
                    1.0,
                    self.eps,
                    want_tqkv,
                )
                used_tqkv = want_tqkv
            except TypeError:
                q, k, v, r, k_new, v_new = mx.fast.inkling_qkvr_conv_norm(
                    q4,
                    self.q_l2_clip.scale,
                    k4,
                    v4,
                    r4,
                    self.rel_l2_clip.scale,
                    k_state,
                    k_weight,
                    v_state,
                    v_weight,
                    self.q_l2_clip.threshold,
                    self.rel_l2_clip.threshold,
                    1.0 / math.sqrt(K + 1),
                    1.0,
                    self.eps,
                )
                used_tqkv = False
            # The MTP capture keeps what ShortConvolution keeps for a rollback.
            conv_states[0] = (k_state, key_raw, k_new) if mtp_cap else k_new
            conv_states[1] = (v_state, value_raw, v_new) if mtp_cap else v_new
            if attn is not None:
                kv_cache.update_and_fetch(k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3))
                return self.o_proj(attn)
            return self._attend(
                hidden_states,
                q,
                k,
                v,
                r,
                kv_cache,
                normed=True,
                qkv_transposed=used_tqkv,
                rel_raw=r4,
                **kwargs,
            )
        key_states, conv_states[0] = self.k_sconv(
            key_raw, k_state, conv_mask, mtp_capture=mtp_cap
        )
        value_states, conv_states[1] = self.v_sconv(
            value_raw, v_state, conv_mask, mtp_capture=mtp_cap
        )
        return self._attend(
            hidden_states,
            query_states,
            key_states,
            value_states,
            relative_states,
            kv_cache,
            **kwargs,
        )


class FullAttention(Attention):
    def __init__(self, args: TextArgs):
        super().__init__(args, sliding=False)
        dims = self.num_key_value_heads * self.head_dim
        conv_args = (args.hidden_size, self.num_key_value_heads, args.sconv_kernel_size)
        self.k_sconv = DynamicShortConvolution(dims, *conv_args)
        self.v_sconv = DynamicShortConvolution(dims, *conv_args)
        self.log_scaling_n_floor = args.log_scaling_n_floor
        self.log_scaling_alpha = args.log_scaling_alpha

    def __call__(
        self,
        hidden_states: mx.array,
        key_hidden_states: mx.array,
        value_hidden_states: mx.array,
        *,
        cache: Any | None,
        conv_states: list,
        conv_mask: mx.array | None,
    ) -> mx.array:
        kv_cache = cache[0] if cache is not None else None
        mtp_cap = cache is not None and getattr(cache[1], "mtp_capture", False)
        key_states, conv_states[0] = self.k_sconv(
            self.k_proj(key_hidden_states),
            key_hidden_states,
            conv_states[0],
            conv_mask,
            mtp_capture=mtp_cap,
        )
        value_states, conv_states[1] = self.v_sconv(
            self.v_proj(value_hidden_states),
            value_hidden_states,
            conv_states[1],
            conv_mask,
            mtp_capture=mtp_cap,
        )

        offset = kv_cache.offset if kv_cache is not None else 0
        seq_len = hidden_states.shape[1]
        if not isinstance(offset, mx.array) and (offset + seq_len) <= self.log_scaling_n_floor:
            tau = 1.0
        elif seq_len == 1 and not isinstance(offset, mx.array):
            tau = 1.0 + self.log_scaling_alpha * math.log(
                max((offset + 1) / self.log_scaling_n_floor, 1.0)
            )
        else:
            position_ids = _positions(offset, seq_len).astype(mx.float32)
            tau = (
                1.0
                + self.log_scaling_alpha
                * mx.log(mx.maximum((position_ids + 1) / self.log_scaling_n_floor, 1.0))
            )[..., None, None]
        if hidden_states.shape[0] == 1 and seq_len <= 8:
            _, packed_qrgs = self._ensure_packed_qkvrg()
            if packed_qrgs is not None:
                w, s, b, offs = packed_qrgs
                qrgs = mx.quantized_matmul(
                    hidden_states, w, scales=s, biases=b, transpose=True, group_size=64, bits=4
                )
                return self._attend(
                    hidden_states,
                    qrgs[..., offs[0] : offs[1]],
                    key_states,
                    value_states,
                    qrgs[..., offs[1] : offs[2]],
                    kv_cache,
                    tau=tau,
                    gate=qrgs[..., offs[2] : offs[3]],
                    sinks=qrgs[..., offs[3] : offs[4]],
                )
        return self._attend(
            hidden_states,
            self.q_proj(hidden_states),
            key_states,
            value_states,
            self.r_proj(hidden_states),
            kv_cache,
            tau=tau,
        )


class SoftcappedSwiGLU(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.gate_softcap = args.mlp_gate_softcap
        self.up_softcap = args.mlp_up_softcap

    def __call__(self, gate: mx.array, up: mx.array) -> mx.array:
        return _softcapped_swiglu(gate, up, self.gate_softcap, self.up_softcap)


class Experts(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        dims, hidden = args.hidden_size, args.intermediate_size
        num_experts = args.n_routed_experts
        # The rows alternate between gate and up, as in the checkpoint.
        self.gate_up_proj = SwitchLinear(dims, 2 * hidden, num_experts, bias=False)
        self.down_proj = SwitchLinear(hidden, dims, num_experts, bias=False)
        self.act_fn = SoftcappedSwiGLU(args)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 128
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        gate_up = self.gate_up_proj(x, idx, sorted_indices=do_sort)
        if gate_up.dtype == mx.bfloat16 and hasattr(
            mx.fast, "inkling_swiglu_interleaved"
        ):
            x = mx.fast.inkling_swiglu_interleaved(
                gate_up, self.act_fn.gate_softcap, self.act_fn.up_softcap
            )
        else:
            x = self.act_fn(gate_up[..., 0::2], gate_up[..., 1::2])
        x = self.down_proj(x, idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


class TopKRouter(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = args.route_scale
        num_experts, dims = args.n_routed_experts, args.hidden_size
        self.weight = mx.zeros((num_experts, dims), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((num_experts,), dtype=mx.float32)

    def __call__(self, hidden_states: mx.array) -> tuple[mx.array, mx.array]:
        if (
            not self.training
            and not _use_kernels()
            and hidden_states.dtype == mx.bfloat16
            and self.weight.dtype == mx.float32
            and self.e_score_correction_bias.dtype == mx.float32
            and hasattr(mx.fast, "inkling_moe_router")
        ):
            indices, weights = mx.fast.inkling_moe_router(
                hidden_states,
                self.weight,
                self.e_score_correction_bias,
                self.top_k,
                self.routed_scaling_factor,
                _ROUTER_SCORE_EPS,
            )
            return mx.stop_gradient(indices), weights
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        if not self.training and _use_kernels():
            return expert_routing(
                logits,
                self.e_score_correction_bias,
                top_k=self.top_k,
                multiplier=1.0,
                score_eps=_ROUTER_SCORE_EPS,
                route_scale=self.routed_scaling_factor,
            )
        scores = mx.sigmoid(logits)
        biased = scores + self.e_score_correction_bias
        k = self.top_k
        indices = mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS)
        return indices, weights * self.routed_scaling_factor


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.gate = TopKRouter(args)
        self.experts = Experts(args)
        self.sharding_group = None

    def __call__(self, hidden_states: mx.array) -> mx.array:
        group = self.sharding_group
        if group is not None:
            hidden_states = sum_gradients(group)(hidden_states)
        selected_experts, routing_weights = self.gate(hidden_states)
        expert_states = self.experts(hidden_states, selected_experts)
        if (
            group is None
            and expert_states.dtype == mx.bfloat16
            and routing_weights.dtype == mx.float32
            and hidden_states.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_moe_combine")
        ):
            return mx.fast.inkling_moe_combine(expert_states, routing_weights)
        expert_states = expert_states.astype(mx.float32) * routing_weights[..., None]
        final_hidden_states = expert_states.sum(axis=-2)
        if group is not None:
            final_hidden_states = mx.distributed.all_sum(
                final_hidden_states, group=group
            )
        return final_hidden_states.astype(hidden_states.dtype)


class BlockAttentionResidual(nn.Module):
    def __init__(self, dims: int, num_queries: int = 1):
        super().__init__()
        shape = (dims,) if num_queries == 1 else (num_queries, dims)
        self.query = mx.zeros(shape, dtype=mx.float32)

    def __call__(
        self,
        block_states: mx.array,
        partial_block_states: mx.array,
        *,
        norm_weight: mx.array | None = None,
        norm_eps: float = 1e-6,
    ) -> mx.array:
        dims = partial_block_states.shape[-1]
        q = self.query.reshape(-1, dims)
        if (
            norm_weight is not None
            and not self.training
            and not _use_kernels()
            and block_states.dtype == mx.float32
            and partial_block_states.dtype == mx.float32
            and q.dtype == mx.float32
            and hasattr(mx.fast, "depth_attention_norm")
        ):
            return mx.fast.depth_attention_norm(
                block_states,
                partial_block_states,
                q,
                norm_weight,
                dims**-0.5,
                norm_eps,
            )
        out = _depth_attention(
            block_states,
            partial_block_states,
            q,
            use_kernel=not self.training,
        )
        if norm_weight is not None:
            # The passed weight is a static RMSNorm parameter; cast it once
            # per identity instead of per call (~2304-elem CastBF16F32 each).
            nw = self._norm_weight_f32(norm_weight)
            if nw.ndim == 1:
                return mx.fast.rms_norm(out, nw, norm_eps).astype(mx.bfloat16)
            return (unweighted_rms_norm(out, norm_eps) * nw).astype(mx.bfloat16)
        return out

    def _norm_weight_f32(self, norm_weight: mx.array) -> mx.array:
        cache = self.__dict__.get("_nw_f32")
        if cache is None or cache[0] is not norm_weight:
            nw_c = norm_weight.astype(mx.float32)
            mx.eval(nw_c)
            cache = (norm_weight, nw_c)
            self.__dict__["_nw_f32"] = cache
        return cache[1]

    def forward_stacked(
        self,
        block_states_list: list,
        partial_block_states: mx.array,
        *,
        norm_weight: mx.array | None = None,
        norm_eps: float = 1e-6,
    ) -> mx.array:
        """One depth-attention call over same-shaped per-row banks.

        The kernel's blocks arg is (K, N, D) — already per-row-bank
        aware — so stacking banks along dim 1 with the already-stacked
        partial rows is exactly equivalent to the per-row calls
        (measured bitwise-equal on jw16)."""
        blocks_all = _concat_banks(block_states_list)
        dims = partial_block_states.shape[-1]
        q = self.query.reshape(-1, dims)
        if (
            norm_weight is not None
            and not self.training
            and not _use_kernels()
            and blocks_all.dtype == mx.float32
            and partial_block_states.dtype == mx.float32
            and q.dtype == mx.float32
            and hasattr(mx.fast, "depth_attention_norm")
        ):
            return mx.fast.depth_attention_norm(
                blocks_all,
                partial_block_states,
                q,
                norm_weight,
                dims**-0.5,
                norm_eps,
            )
        out = _depth_attention(
            blocks_all,
            partial_block_states,
            q,
            use_kernel=not self.training,
        )
        if norm_weight is not None:
            nw = self._norm_weight_f32(norm_weight)
            if nw.ndim == 1:
                return mx.fast.rms_norm(out, nw, norm_eps).astype(mx.bfloat16)
            return (unweighted_rms_norm(out, norm_eps) * nw).astype(mx.bfloat16)
        return out


_BANK_STACK_CACHE: dict = {}


def _concat_banks(bs_list: list, axis: int = 1) -> mx.array:
    """Memoized bank concat. mx arrays are immutable, and the cache
    entry keeps the source arrays alive so no id can recycle while
    its key exists. Saves the per-call CopyGeneralU128 chain (~1
    dispatch per input) on every layer-step where the row group is
    unchanged."""
    key = (axis, *map(id, bs_list))
    ent = _BANK_STACK_CACHE.get(key)
    if ent is None:
        if len(_BANK_STACK_CACHE) >= 64:
            _BANK_STACK_CACHE.pop(next(iter(_BANK_STACK_CACHE)))
        ent = (mx.concatenate(bs_list, axis=axis), bs_list)
        _BANK_STACK_CACHE[key] = ent
    return ent[0]


def _banks_stackable(bs_list: list, partial_block_states: mx.array) -> bool:
    """Every row bank non-None, same shape, and its per-row row-dim multiplies
    out to the stacked partial's row count — the condition for one
    (K, N, D) blocks arg to equal the per-row calls."""
    n = len(bs_list)
    if n <= 1:
        return False
    first = bs_list[0]
    return (
        all(
            bs is not None and bs.ndim >= 3 and bs.shape == first.shape
            for bs in bs_list
        )
        and (first.size // (first.shape[0] * first.shape[-1]))
        * n
        * first.shape[-1]
        == partial_block_states.size
    )


def _depth_attention(
    block_states: mx.array,
    partial_block_states: mx.array,
    query: mx.array,
    use_kernel: bool,
) -> mx.array:
    query = query.astype(mx.float32)
    scale = partial_block_states.shape[-1] ** -0.5
    if use_kernel and _use_kernels():
        return depth_attention(block_states, partial_block_states, query, scale=scale)
    if use_kernel and hasattr(mx.fast, "depth_attention"):
        return mx.fast.depth_attention(block_states, partial_block_states, query, scale)
    stacked_states = mx.concatenate([block_states, partial_block_states[None]])
    stacked_states = mx.moveaxis(stacked_states, 0, -2)
    weights = mx.softmax((stacked_states @ query.T) * scale, axis=-2, precise=True)
    return weights.swapaxes(-1, -2) @ stacked_states


class MessageGate(nn.Module):
    def __init__(self, dims: int, rank: int):
        super().__init__()
        self.down_proj = nn.Linear(2 * dims, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, dims, bias=False)
        self.message_gate_proj = nn.Linear(rank, dims, bias=False)

    def __call__(
        self, hidden_states: mx.array, message: mx.array, dtype: mx.Dtype
    ) -> mx.array:
        if (
            dtype == mx.bfloat16
            and hidden_states.dtype == mx.float32
            and message.dtype == mx.float32
            and isinstance(self.forget_gate_proj, nn.Linear)
            and isinstance(self.message_gate_proj, nn.Linear)
            and self.forget_gate_proj.weight.dtype == mx.float32
            and self.message_gate_proj.weight.dtype == mx.float32
            and hasattr(mx.fast, "inkling_message_gate_pre")
            and hasattr(mx.fast, "inkling_message_gate_post")
        ):
            if (
                isinstance(self.down_proj, nn.Linear)
                and self.down_proj.weight.dtype == mx.bfloat16
                and hasattr(mx.fast, "inkling_message_gate_pre_down")
            ):
                states = mx.fast.inkling_message_gate_pre_down(
                    hidden_states, message, self._gate_pre_down_weight(), 1e-6
                )
            else:
                states = mx.fast.inkling_message_gate_pre(hidden_states, message, 1e-6)
                states = self.down_proj(states)
            if states.dtype == mx.bfloat16:
                wf, wm = self._gate_post_weights()
                return mx.fast.inkling_message_gate_post(
                    states, wf, wm, hidden_states, message
                )
            states = states.astype(mx.float32)
            forget_gate = mx.tanh(self.forget_gate_proj(states))
            message_gate = mx.tanh(self.message_gate_proj(states))
            return (1 - forget_gate) * hidden_states + message_gate * message
        states = mx.concatenate(
            [unweighted_rms_norm(hidden_states), unweighted_rms_norm(message)],
            axis=-1,
        )
        states = self.down_proj(states.astype(dtype))
        states = states.astype(mx.float32)
        forget_gate = mx.tanh(self.forget_gate_proj(states))
        message_gate = mx.tanh(self.message_gate_proj(states))
        return (1 - forget_gate) * hidden_states + message_gate * message

    def _fast_norm_ok(
        self, hidden_states: mx.array, message: mx.array, ln: nn.RMSNorm, dtype: mx.Dtype
    ) -> bool:
        return (
            dtype == mx.bfloat16
            and hidden_states.dtype == mx.float32
            and message.dtype == mx.float32
            and ln.weight is not None
            and ln.weight.dtype == mx.bfloat16
            and isinstance(self.forget_gate_proj, nn.Linear)
            and isinstance(self.message_gate_proj, nn.Linear)
            and self.forget_gate_proj.weight.dtype == mx.float32
            and self.message_gate_proj.weight.dtype == mx.float32
            and hasattr(mx.fast, "inkling_message_gate_pre")
            and hasattr(mx.fast, "inkling_message_gate_post_norm")
        )

    def _gate_pre_down_weight(self):
        # Same per-call repack as _gate_post_weights for the fused
        # pre_down weight arg (64,4608 bf16 -> ~295k-elem copies).
        w = self.down_proj.weight
        cache = self.__dict__.get("_gate_pre_down_wmat")
        if cache is None or cache[0] is not w:
            w_c = mx.contiguous(w)
            mx.eval(w_c)
            cache = (w, w_c)
            self.__dict__["_gate_pre_down_wmat"] = cache
        return cache[1]

    def _gate_post_weights(self):
        # The loaded checkpoint leaves these weights non-row-contiguous and
        # the fused post kernels materialize a fresh copy on every call
        # (~2x147k-elem CopyGeneralF32 dispatches each). Keep one contiguous
        # materialization per module, keyed on weight identity so a swapped
        # parameter invalidates it. Stored on __dict__ so the cache never
        # registers as a parameter.
        wf = self.forget_gate_proj.weight
        wm = self.message_gate_proj.weight
        cache = self.__dict__.get("_gate_post_wmat")
        if cache is None or cache[0] is not wf or cache[1] is not wm:
            wf_c, wm_c = mx.contiguous(wf), mx.contiguous(wm)
            mx.eval(wf_c, wm_c)
            cache = (wf, wm, wf_c, wm_c)
            self.__dict__["_gate_post_wmat"] = cache
        return cache[2], cache[3]

    def forward_norm(
        self, hidden_states: mx.array, message: mx.array, ln: nn.RMSNorm, dtype: mx.Dtype
    ) -> mx.array:
        if self._fast_norm_ok(hidden_states, message, ln, dtype):
            if (
                isinstance(self.down_proj, nn.Linear)
                and self.down_proj.weight.dtype == mx.bfloat16
                and hasattr(mx.fast, "inkling_message_gate_pre_down")
            ):
                states = mx.fast.inkling_message_gate_pre_down(
                    hidden_states, message, self._gate_pre_down_weight(), 1e-6
                )
            else:
                states = mx.fast.inkling_message_gate_pre(hidden_states, message, 1e-6)
                states = self.down_proj(states)
            if states.dtype == mx.bfloat16:
                wf, wm = self._gate_post_weights()
                return mx.fast.inkling_message_gate_post_norm(
                    states,
                    wf,
                    wm,
                    hidden_states,
                    message,
                    ln.weight,
                    ln.eps,
                )
        return _rms_norm_cast(ln, self(hidden_states, message, dtype), dtype)

    def forward_norm_stacked(
        self, hidden_states: mx.array, message: mx.array, ln: nn.RMSNorm, dtype: mx.Dtype
    ) -> mx.array:
        # The fused pre_down/post_norm kernels flatten leading dims into N
        # and keep per-row workgroup semantics, so a stacked [B,...] call is
        # bit-identical to B per-row calls (verified on GPU). The unfused
        # fp32 Linear fallback is NOT bit-stable across batch, and rows with
        # S > 1 pair h N=B*S against m N=B, so both stay per row.
        B = hidden_states.shape[0]
        if (
            1 < B <= 8
            # Batch4R64Vec2Sg32 / PostBatchSg32F32 only dispatch for N <= 8;
            # larger N falls to the generic kernel whose per-row math is NOT
            # bit-identical to the N == 1 vec2 kernel (measured B=9 fails).
            and os.environ.get("MLX_OMARCHY_MG_POST_BATCH", "1") != "0"
            and hidden_states.size == message.size
            and self._fast_norm_ok(hidden_states, message, ln, dtype)
            and isinstance(self.down_proj, nn.Linear)
            and self.down_proj.weight.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_message_gate_pre_down")
        ):
            return self.forward_norm(hidden_states, message, ln, dtype)
        if B == 1:
            return self.forward_norm(hidden_states, message, ln, dtype)
        return mx.concatenate(
            [
                self.forward_norm(
                    hidden_states[k : k + 1], message[k : k + 1], ln, dtype
                )
                for k in range(B)
            ],
            axis=0,
        )


class MessageInput(nn.Module):
    def __init__(self, dims: int, num_looped_layers: int):
        super().__init__()
        # The query, key, value and mlp queries of each looped layer.
        self.query = mx.zeros((num_looped_layers, 4, dims), mx.float32)

    def __call__(self, bank: tuple, loop_layer_idx: int) -> mx.array:
        q = self.query[loop_layer_idx : loop_layer_idx + 1].squeeze(0)
        return _depth_attention(*bank, q, use_kernel=not self.training)

    def forward_stacked(self, banks: list, loop_layer_idx: int) -> list:
        """One depth_attention call over same-shaped per-row banks.

        The kernel's blocks arg is (K, N, D) — already per-row-bank
        aware — so stacking the banks along dim 1 is exactly equivalent
        to the per-row calls (measured bitwise-equal on jw16). Returns
        one message tensor per bank, in order."""
        blocks_all = _concat_banks([b[0] for b in banks])
        partial_all = _concat_banks([b[1] for b in banks], axis=0)
        q = self.query[loop_layer_idx : loop_layer_idx + 1].squeeze(0)
        out = _depth_attention(
            blocks_all, partial_all, q, use_kernel=not self.training
        )
        n = banks[0][1].shape[0]
        return [out[k * n : (k + 1) * n] for k in range(len(banks))]


class DecoderLayer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int, *, num_queries: int):
        super().__init__()
        dims = args.hidden_size
        self.is_block_boundary = layer_idx % args.n_layers_per_attn_res_block == 0
        self.attention_input = (
            BlockAttentionResidual(dims, num_queries) if layer_idx > 0 else None
        )
        self.mlp_input = BlockAttentionResidual(dims)
        self.mlp = SparseMoeBlock(args)
        self.post_attention_layernorm = nn.RMSNorm(dims, eps=args.rms_norm_eps)
        kernel_size = args.sconv_kernel_size
        self.post_attention_convolution = ShortConvolution(dims, kernel_size)
        self.post_mlp_convolution = ShortConvolution(dims, kernel_size)
        if layer_idx in args.loop_core:
            rank = args.loop_config["gate_rank"]
            self.q_message_gate = MessageGate(dims, rank)
            self.k_message_gate = MessageGate(dims, rank)
            self.v_message_gate = MessageGate(dims, rank)
            self.mlp_message_gate = MessageGate(dims, rank)

    def _mix_messages(self, states: tuple, messages: mx.array, dtype) -> tuple:
        q_states, k_states, v_states = states
        return (
            self.q_message_gate(q_states, messages[..., 0, :], dtype),
            self.k_message_gate(k_states, messages[..., 1, :], dtype),
            self.v_message_gate(v_states, messages[..., 2, :], dtype),
        )

    def _iter_call(
        self,
        hidden_states: mx.array,
        block_states: mx.array | None,
        *,
        cache: Any | None = None,
        conv_mask: mx.array | None = None,
        messages: mx.array | None = None,
    ):
        """The layer body, suspended at the MoE boundary (see loopspec.py)."""
        dtype = hidden_states.dtype
        conv = cache[1] if cache is not None else None
        conv_states = list(conv.cache) if conv is not None else [None] * 4
        block_residual = hidden_states
        if _LAST_NORMED[0] is block_residual and _LAST_NORMED[1] is not None:
            normed_residual = _LAST_NORMED[1]
        else:
            normed_residual = unweighted_rms_norm(block_residual.astype(mx.float32))

        mtp_cap = conv is not None and getattr(conv, "mtp_capture", False)
        attention_inputs = None
        attention_pre_normed = False
        if self.attention_input is not None:
            if messages is None and dtype == mx.bfloat16:
                nw, neps = self._attention_norm_params()
                attention_inputs = self.attention_input(
                    block_states, normed_residual, norm_weight=nw, norm_eps=neps
                )
                attention_pre_normed = True
            else:
                attention_inputs = self.attention_input(block_states, normed_residual)
        hidden_states = self._self_attention(
            hidden_states,
            attention_inputs,
            cache,
            conv_states,
            conv_mask,
            messages,
            pre_normed=attention_pre_normed,
        )
        if (
            conv_mask is None
            and conv_states[2] is not None
            and hidden_states.ndim == 3
            and conv_states[2].ndim == 3
            and 1 <= hidden_states.shape[1] <= 16
            and conv_states[2].shape[1] == self.post_attention_convolution.kernel_size - 1
            and hidden_states.dtype == mx.bfloat16
            and conv_states[2].dtype == mx.bfloat16
            and block_residual.dtype == mx.bfloat16
            and self.post_attention_convolution.conv1d.weight.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_post_attn_conv_norm")
        ):
            prev_c2 = conv_states[2]
            residual, normed_states, conv_states[2] = (
                mx.fast.inkling_post_attn_conv_norm(
                    prev_c2,
                    hidden_states,
                    self.post_attention_convolution.conv1d.weight,
                    block_residual,
                    1.0 / math.sqrt(self.post_attention_convolution.kernel_size + 1),
                    1e-6,
                    not self.is_block_boundary,
                )
            )
            if mtp_cap:
                conv_states[2] = (prev_c2, hidden_states, conv_states[2])
            if self.is_block_boundary:
                block = normed_residual[None]
                if block_states is None:
                    block_states = block
                else:
                    block_states = mx.concatenate([block_states, block])
        else:
            hidden_states, conv_states[2] = self.post_attention_convolution(
                hidden_states, conv_states[2], conv_mask, mtp_capture=mtp_cap
            )
            residual = hidden_states = hidden_states.astype(mx.float32)
            if self.is_block_boundary:
                block = normed_residual[None]
                if block_states is None:
                    block_states = block
                else:
                    block_states = mx.concatenate([block_states, block])
            else:
                residual = hidden_states = (
                    block_residual.astype(mx.float32) + hidden_states
                )
            normed_states = unweighted_rms_norm(hidden_states)

        if messages is None and dtype == mx.bfloat16:
            mlp_in = self.mlp_input(
                block_states,
                normed_states,
                norm_weight=self.post_attention_layernorm.weight,
                norm_eps=self.post_attention_layernorm.eps,
            )[..., 0, :]
        elif messages is not None:
            hidden_states = self.mlp_input(block_states, normed_states)[..., 0, :]
            mlp_in = self.mlp_message_gate.forward_norm(
                hidden_states,
                messages[..., 3, :],
                self.post_attention_layernorm,
                dtype,
            )
        else:
            hidden_states = self.mlp_input(block_states, normed_states)[..., 0, :]
            mlp_in = _rms_norm_cast(
                self.post_attention_layernorm, hidden_states, dtype
            )
        mlp_out = yield mlp_in
        hidden_states = mlp_out
        fused_mlp_out = (
            conv_mask is None
            and conv_states[3] is not None
            and hidden_states.ndim == 3
            and conv_states[3].ndim == 3
            and 1 <= hidden_states.shape[1] <= 16
            and conv_states[3].shape[1] == self.post_mlp_convolution.kernel_size - 1
            and hidden_states.dtype == mx.bfloat16
            and conv_states[3].dtype == mx.bfloat16
            and residual.dtype == mx.float32
            and self.post_mlp_convolution.conv1d.weight.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_post_mlp_conv_res")
        )
        next_normed = None
        if fused_mlp_out:
            prev_c3 = conv_states[3]
            mlp_conv_in = hidden_states
            hidden_states, conv_states[3], next_normed = (
                mx.fast.inkling_post_mlp_conv_res(
                    prev_c3,
                    mlp_conv_in,
                    self.post_mlp_convolution.conv1d.weight,
                    residual,
                    1.0 / math.sqrt(self.post_mlp_convolution.kernel_size + 1),
                    1e-6,
                )
            )
            if mtp_cap:
                conv_states[3] = (prev_c3, mlp_conv_in, conv_states[3])
        else:
            hidden_states, conv_states[3] = self.post_mlp_convolution(
                hidden_states, conv_states[3], conv_mask, mtp_capture=mtp_cap
            )

        if conv is not None:
            if mtp_cap:
                conv.mtp_windows = [
                    (w[0], w[1]) if isinstance(w, tuple) else w
                    for w in conv_states
                ]
            n = self.post_mlp_convolution.kernel_size - 1
            for i, window in enumerate(conv_states):
                if isinstance(window, tuple):
                    conv[i] = window[2]
                elif conv.lengths is None and window.shape[-2] == n:
                    conv[i] = window
                else:
                    conv[i] = _conv_state(window, conv.lengths, n)
            conv.advance(block_residual.shape[-2])
        if fused_mlp_out:
            _LAST_NORMED[0] = hidden_states
            _LAST_NORMED[1] = next_normed
            return hidden_states, block_states
        _LAST_NORMED[0] = None
        _LAST_NORMED[1] = None
        hidden_states = residual + hidden_states.astype(mx.float32)
        return hidden_states.astype(dtype), block_states

    def _iter_call_rows(self, specs: list[dict], on_next=None, on_send=None):
        """One suspended layer pass for several rows at once.

        ``specs`` carries one dict per row: ``hidden`` (the row's
        ``hidden_states``), ``block_states``, ``cache`` (the row's visit
        entry), ``messages``, and ``normed`` (the row's saved
        ``_LAST_NORMED`` pair, or ``None``). Callers must have filtered out
        rows needing the serial path: ``conv_mask``, ``mtp_capture`` caches
        and mixed ``messages`` presence go through :meth:`_iter_call`
        instead. ``messages`` must be uniformly ``None`` or non-``None``
        across specs.

        Every row-independent projection, norm and fused conv runs once on
        the stacked batch; cache-mutating pieces (KV append, conv window
        writeback, the decode SDPA) stay per-row in row order, so the result
        is bit-identical to calling :meth:`_iter_call` on each spec in turn.
        ``on_next(k)`` / ``on_send(k)`` fire immediately before row ``k``'s
        per-row attention and per-row conv writeback, for callers that
        snapshot cache state between rows.

        Yields the stacked ``mlp_in``; ``send`` the stacked ``mlp_out``. The
        return value is a list of ``(hidden, block_states, normed)`` per row,
        where ``normed`` is what a serial pass would leave in
        ``_LAST_NORMED``.
        """
        B = len(specs)
        dtype = specs[0]["hidden"].dtype
        block_residual = mx.concatenate([s["hidden"] for s in specs], axis=0)
        # NOTE: do not reuse s["normed"][1] here. It is the fused kernel's
        # next_normed computed on the *stacked* [B,1,D] residual, which is not
        # bitwise-equal to a per-row unweighted_rms_norm. Serial _iter_call's
        # reuse hits only the last-sent row via the _LAST_NORMED global and is
        # computed on [1,1,D]; reusing the batched value silently diverges.
        # The cast and rms_norm are row-local — one stacked call is
        # bitwise-equal to the per-row calls (verified at B<=8 on jw16)
        # and saves B-1 CastBF16F32 + B-1 norm dispatches per layer-step.
        normed_residual = unweighted_rms_norm(block_residual.astype(mx.float32))
        convs = [s["cache"][1] for s in specs]
        conv_states_rows = [list(c.cache) for c in convs]
        kvs = [s["cache"][0] for s in specs]
        S = block_residual.shape[1]
        mtp_caps = [getattr(c, "mtp_capture", False) for c in convs]

        attention_inputs = None
        attention_pre_normed = False
        if self.attention_input is not None:
            _bs = [s["block_states"] for s in specs]
            _stacked_banks = _banks_stackable(_bs, normed_residual)
            if all(s["messages"] is None for s in specs) and dtype == mx.bfloat16:
                nw, neps = self._attention_norm_params()
                attention_inputs = (
                    self.attention_input.forward_stacked(
                        _bs, normed_residual, norm_weight=nw, norm_eps=neps
                    )
                    if _stacked_banks
                    else mx.concatenate(
                        [
                            self.attention_input(
                                s["block_states"],
                                normed_residual[k : k + 1],
                                norm_weight=nw,
                                norm_eps=neps,
                            )
                            for k, s in enumerate(specs)
                        ],
                        axis=0,
                    )
                )
                attention_pre_normed = True
            else:
                attention_inputs = (
                    self.attention_input.forward_stacked(_bs, normed_residual)
                    if _stacked_banks
                    else mx.concatenate(
                        [
                            self.attention_input(
                                s["block_states"], normed_residual[k : k + 1]
                            )
                            for k, s in enumerate(specs)
                        ],
                        axis=0,
                    )
                )

        # --- stacked _self_attention: input-side projections batch, the
        # cache-bound halves stay per row ---------------------------------
        have_messages = specs[0]["messages"] is not None
        if isinstance(self, SlidingDecoderLayer):
            hidden = (
                block_residual
                if attention_inputs is None
                else attention_inputs[..., 0, :]
            )
            if attention_pre_normed:
                q_in = k_in = v_in = hidden
            elif not have_messages:
                q_in = k_in = v_in = _rms_norm_cast(
                    self.input_layernorm, hidden, dtype
                )
            else:
                # The fused gate kernels are bit-stable across batch; the
                # unfused fp32 fallback is not, so forward_norm_stacked
                # decides per gate (dtype matches serial: the layer-input
                # dtype, taken before the ai slice).
                mdtype = dtype
                m_all = mx.concatenate([s["messages"] for s in specs], axis=0)
                q_in = self.q_message_gate.forward_norm_stacked(
                    hidden, m_all[..., 0, :], self.input_layernorm, mdtype
                )
                k_in = self.k_message_gate.forward_norm_stacked(
                    hidden, m_all[..., 1, :], self.input_layernorm, mdtype
                )
                v_in = self.v_message_gate.forward_norm_stacked(
                    hidden, m_all[..., 2, :], self.input_layernorm, mdtype
                )
            attn = self.self_attn
            packed_all, packed_qrgs = attn._ensure_packed_qkvrg()
            packed = False
            if (
                packed_all is not None
                and q_in is k_in
                and k_in is v_in
                and S <= 8
            ):
                packed = True
                w, s_, b_, offs = packed_all
                fused = mx.quantized_matmul(
                    q_in,
                    w,
                    scales=s_,
                    biases=b_,
                    transpose=True,
                    group_size=64,
                    bits=4,
                )
                parts = [fused[..., offs[i] : offs[i + 1]] for i in range(6)]
            elif packed_qrgs is not None and S <= 8:
                packed = True
                w, s_, b_, offs = packed_qrgs
                qrgs = mx.quantized_matmul(
                    q_in,
                    w,
                    scales=s_,
                    biases=b_,
                    transpose=True,
                    group_size=64,
                    bits=4,
                )
                parts = [
                    qrgs[..., offs[0] : offs[1]],
                    qrgs[..., offs[1] : offs[2]],
                    qrgs[..., offs[2] : offs[3]],
                    qrgs[..., offs[3] : offs[4]],
                    attn.k_proj(k_in),
                    attn.v_proj(v_in),
                ]
            else:
                parts = [
                    attn.q_proj(q_in),
                    attn.r_proj(q_in),
                    attn.gate_proj(q_in),
                    attn.sink_proj(q_in),
                    attn.k_proj(k_in),
                    attn.v_proj(v_in),
                ]
            # Decode rows (S == 1) with uniform [1, 3, C] conv windows run the
            # fused qkvr+conv+norm kernel once on the stacked [B, 1, H, D]
            # batch in row mode; the sdpa, KV write-back and o_proj stay per
            # row in row order, so the result is bit-identical to the per-row
            # loop below.
            batched_conv = (
                S == 1
                and B > 1
                and attn.k_sconv.kernel_size == 4
                and not any(mtp_caps)
                and hasattr(mx.fast, "inkling_qkvr_conv_norm")
                and os.environ.get("MLX_OMARCHY_INKLING_KV_CONV_NORM", "1")
                != "0"
                and all(
                    a.dtype == mx.bfloat16
                    for a in (
                        parts[0],
                        parts[1],
                        parts[4],
                        parts[5],
                        attn.k_sconv.conv1d.weight,
                        attn.v_sconv.conv1d.weight,
                        attn.q_l2_clip.scale,
                        attn.rel_l2_clip.scale,
                    )
                )
                and all(
                    cs[0] is not None
                    and cs[1] is not None
                    and cs[0].shape == (1, 3, parts[4].shape[-1])
                    and cs[1].shape == cs[0].shape
                    and cs[0].dtype == mx.bfloat16
                    and cs[1].dtype == mx.bfloat16
                    for cs in conv_states_rows
                )
            )
            # SDPA_ROWS: when the wheel's row-batch decode kernel is opted
            # in (MLX_OMARCHY_SDPA_SINGLE_MS_ROWS=1), rows that fall out of
            # the fused conv_sdpa fast path run one batched sdpa per k_len
            # group instead of a per-row dispatch — bit-identical output.
            sdpa_rows_ok = (
                batched_conv
                and hasattr(mx.fast, "inkling_rel_logits_mask")
                and os.environ.get("MLX_OMARCHY_SDPA_SINGLE_MS_ROWS")
                == "1"
            )
            if batched_conv:
                K = attn.k_sconv.kernel_size
                k_weight = attn.k_sconv.conv1d.weight
                v_weight = attn.v_sconv.conv1d.weight
                q4 = parts[0].reshape(B, 1, attn.num_heads, -1)
                k4 = parts[4].reshape(B, 1, attn.num_key_value_heads, -1)
                v4 = parts[5].reshape(B, 1, attn.num_key_value_heads, -1)
                r4 = parts[1].reshape(B, 1, attn.num_heads, -1)
                k_st = mx.concatenate(
                    [cs[0] for cs in conv_states_rows], axis=0
                )
                v_st = mx.concatenate(
                    [cs[1] for cs in conv_states_rows], axis=0
                )
                try:
                    q_b, k_b, v_b, r_b, k_new, v_new = (
                        mx.fast.inkling_qkvr_conv_norm(
                            q4,
                            attn.q_l2_clip.scale,
                            k4,
                            v4,
                            r4,
                            attn.rel_l2_clip.scale,
                            k_st,
                            k_weight,
                            v_st,
                            v_weight,
                            attn.q_l2_clip.threshold,
                            attn.rel_l2_clip.threshold,
                            1.0 / math.sqrt(K + 1),
                            1.0,
                            attn.eps,
                            False,
                        )
                    )
                except TypeError:
                    q_b, k_b, v_b, r_b, k_new, v_new = (
                        mx.fast.inkling_qkvr_conv_norm(
                            q4,
                            attn.q_l2_clip.scale,
                            k4,
                            v4,
                            r4,
                            attn.rel_l2_clip.scale,
                            k_st,
                            k_weight,
                            v_st,
                            v_weight,
                            attn.q_l2_clip.threshold,
                            attn.rel_l2_clip.threshold,
                            1.0 / math.sqrt(K + 1),
                            1.0,
                            attn.eps,
                        )
                    )
                outs = [None] * B
                deferred = []
                deferred_meta = []
                for k in range(B):
                    if on_next is not None:
                        on_next(k)
                    # parts[2]/parts[3] are the stacked gate/sink
                    # projections in every branch (packed or not), so the
                    # fused conv_sdpa arm may use them unconditionally:
                    # o_proj(fused) is bit-identical to _attend.
                    kwargs = {
                        "gate": parts[2][k : k + 1],
                        "sinks": parts[3][k : k + 1],
                    }
                    attn_row = attn._conv_sdpa_decode(
                        q4[k : k + 1],
                        k4[k : k + 1],
                        v4[k : k + 1],
                        r4[k : k + 1],
                        conv_states_rows[k][0],
                        k_weight,
                        conv_states_rows[k][1],
                        v_weight,
                        kvs[k],
                        K,
                        kwargs,
                    )
                    conv_states_rows[k][0] = k_new[k : k + 1]
                    conv_states_rows[k][1] = v_new[k : k + 1]
                    if attn_row is not None:
                        kvs[k].update_and_fetch(
                            k_b[k : k + 1].transpose(0, 2, 1, 3),
                            v_b[k : k + 1].transpose(0, 2, 1, 3),
                        )
                        outs[k] = attn.o_proj(attn_row)
                    elif sdpa_rows_ok and kvs[k] is not None:
                        kk_k, vv_k = kvs[k].update_and_fetch(
                            k_b[k : k + 1].transpose(0, 2, 1, 3),
                            v_b[k : k + 1].transpose(0, 2, 1, 3),
                        )
                        is_rot_k = isinstance(
                            kvs[k], (RotatingKVCache, BatchRotatingKVCache)
                        )
                        deferred.append(k)
                        deferred_meta.append(
                            (
                                kk_k,
                                vv_k,
                                kk_k.shape[2],
                                int(kvs[k].offset),
                                int(kvs[k]._idx) if is_rot_k else 0,
                                is_rot_k,
                            )
                        )
                    else:
                        outs[k] = (
                            attn._attend(
                                q_in[k : k + 1],
                                q_b[k : k + 1],
                                k_b[k : k + 1],
                                v_b[k : k + 1],
                                r_b[k : k + 1],
                                kvs[k],
                                normed=True,
                                qkv_transposed=False,
                                rel_raw=r4[k : k + 1],
                                **kwargs,
                            )
                        )
                if deferred:
                    out_b = attn._attend_rows(
                        mx.concatenate(
                            [q_in[k : k + 1] for k in deferred], axis=0
                        ),
                        mx.concatenate(
                            [q_b[k : k + 1] for k in deferred], axis=0
                        ),
                        deferred_meta,
                        mx.concatenate(
                            [r_b[k : k + 1] for k in deferred], axis=0
                        ),
                        rel_raw=mx.concatenate(
                            [r4[k : k + 1] for k in deferred], axis=0
                        ),
                        gate=mx.concatenate(
                            [parts[2][k : k + 1] for k in deferred], axis=0
                        ),
                        sinks=mx.concatenate(
                            [parts[3][k : k + 1] for k in deferred], axis=0
                        ),
                    )
                    for j, k in enumerate(deferred):
                        outs[k] = out_b[j : j + 1]
            else:
                outs = []
                for k in range(B):
                    if on_next is not None:
                        on_next(k)
                    kwargs = (
                        {
                            "gate": parts[2][k : k + 1],
                            "sinks": parts[3][k : k + 1],
                        }
                        if packed
                        else {}
                    )
                    outs.append(
                        attn._conv_attend(
                            q_in[k : k + 1],
                            parts[0][k : k + 1],
                            parts[4][k : k + 1],
                            parts[5][k : k + 1],
                            parts[1][k : k + 1],
                            kvs[k],
                            conv_states_rows[k],
                            None,
                            mtp_caps[k],
                            **kwargs,
                        )
                    )
            hidden_states = outs[0] if B == 1 else mx.concatenate(outs, axis=0)
        else:
            # FullDecoderLayer / FullAttention.
            if attention_inputs is None:
                q_in = k_in = v_in = block_residual
            else:
                q_in = attention_inputs[..., 0, :]
                k_in = attention_inputs[..., 1, :]
                v_in = attention_inputs[..., 2, :]
            if not attention_pre_normed:
                if have_messages:
                    mdtype = dtype
                    m_all = mx.concatenate([s["messages"] for s in specs], axis=0)
                    q_in = self.q_message_gate.forward_norm_stacked(
                        q_in, m_all[..., 0, :],
                        self.q_input_layernorm, mdtype,
                    )
                    k_in = self.k_message_gate.forward_norm_stacked(
                        k_in, m_all[..., 1, :],
                        self.k_input_layernorm, mdtype,
                    )
                    v_in = self.v_message_gate.forward_norm_stacked(
                        v_in, m_all[..., 2, :],
                        self.v_input_layernorm, mdtype,
                    )
                else:
                    q_in = _rms_norm_cast(self.q_input_layernorm, q_in, dtype)
                    k_in = _rms_norm_cast(self.k_input_layernorm, k_in, dtype)
                    v_in = _rms_norm_cast(self.v_input_layernorm, v_in, dtype)
            attn = self.self_attn
            _, packed_qrgs = attn._ensure_packed_qkvrg()
            packed = packed_qrgs is not None and S <= 8
            outs = []
            if packed:
                w, s_, b_, offs = packed_qrgs
                qrgs = mx.quantized_matmul(
                    q_in,
                    w,
                    scales=s_,
                    biases=b_,
                    transpose=True,
                    group_size=64,
                    bits=4,
                )
                parts = [qrgs[..., offs[i] : offs[i + 1]] for i in range(4)]
            else:
                parts = [attn.q_proj(q_in), attn.r_proj(q_in)]
            # k/v projections run once over the stacked rows (one weight
            # stream); k_sconv/v_sconv stay per row for their conv windows.
            k_raw = attn.k_proj(k_in)
            v_raw = attn.v_proj(v_in)
            for k in range(B):
                if on_next is not None:
                    on_next(k)
                key_states, conv_states_rows[k][0] = attn.k_sconv(
                    k_raw[k : k + 1],
                    k_in[k : k + 1],
                    conv_states_rows[k][0],
                    None,
                    mtp_capture=mtp_caps[k],
                )
                value_states, conv_states_rows[k][1] = attn.v_sconv(
                    v_raw[k : k + 1],
                    v_in[k : k + 1],
                    conv_states_rows[k][1],
                    None,
                    mtp_capture=mtp_caps[k],
                )
                offset = kvs[k].offset if kvs[k] is not None else 0
                if not isinstance(offset, mx.array) and (
                    offset + S
                ) <= attn.log_scaling_n_floor:
                    tau = 1.0
                elif S == 1 and not isinstance(offset, mx.array):
                    tau = 1.0 + attn.log_scaling_alpha * math.log(
                        max((offset + 1) / attn.log_scaling_n_floor, 1.0)
                    )
                else:
                    position_ids = _positions(offset, S).astype(mx.float32)
                    tau = (
                        1.0
                        + attn.log_scaling_alpha
                        * mx.log(
                            mx.maximum(
                                (position_ids + 1) / attn.log_scaling_n_floor, 1.0
                            )
                        )
                    )[..., None, None]
                if packed:
                    outs.append(
                        attn._attend(
                            q_in[k : k + 1],
                            parts[0][k : k + 1],
                            key_states,
                            value_states,
                            parts[1][k : k + 1],
                            kvs[k],
                            tau=tau,
                            gate=parts[2][k : k + 1],
                            sinks=parts[3][k : k + 1],
                        )
                    )
                else:
                    outs.append(
                        attn._attend(
                            q_in[k : k + 1],
                            parts[0][k : k + 1],
                            key_states,
                            value_states,
                            parts[1][k : k + 1],
                            kvs[k],
                            tau=tau,
                        )
                    )
            hidden_states = outs[0] if B == 1 else mx.concatenate(outs, axis=0)

        # --- post-attention conv + norm (stacked fused kernel when armed) --
        fused_attn_out = (
            all(cs[2] is not None for cs in conv_states_rows)
            and hidden_states.ndim == 3
            and conv_states_rows[0][2].ndim == 3
            and 1 <= hidden_states.shape[1] <= 16
            and conv_states_rows[0][2].shape[1]
            == self.post_attention_convolution.kernel_size - 1
            and hidden_states.dtype == mx.bfloat16
            and all(cs[2].dtype == mx.bfloat16 for cs in conv_states_rows)
            and block_residual.dtype == mx.bfloat16
            and self.post_attention_convolution.conv1d.weight.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_post_attn_conv_norm")
        )
        block_states = [s["block_states"] for s in specs]
        if fused_attn_out:
            prev_c2s = [cs[2] for cs in conv_states_rows]
            if (
                B > 1
                and not any(mtp_caps)
                and all(
                    c.ndim == 3 and c.shape == prev_c2s[0].shape
                    for c in prev_c2s
                )
            ):
                # The kernel is B-native (batch/row strides in the host
                # dispatch) and measured bitwise-equal to the per-row calls
                # at B<=8 on jw16 — one stacked call replaces B dispatches
                # plus the two output concats.
                st_all = mx.concatenate(prev_c2s, axis=0)
                residual, normed_states, nst = (
                    mx.fast.inkling_post_attn_conv_norm(
                        st_all,
                        hidden_states,
                        self.post_attention_convolution.conv1d.weight,
                        block_residual,
                        1.0
                        / math.sqrt(
                            self.post_attention_convolution.kernel_size + 1
                        ),
                        1e-6,
                        not self.is_block_boundary,
                    )
                )
                for k in range(B):
                    conv_states_rows[k][2] = nst[k : k + 1]
            else:
                res_rows, ns_rows = [], []
                for k in range(B):
                    prev_c2 = conv_states_rows[k][2]
                    r_k, ns_k, new_c2 = mx.fast.inkling_post_attn_conv_norm(
                        prev_c2,
                        hidden_states[k : k + 1],
                        self.post_attention_convolution.conv1d.weight,
                        block_residual[k : k + 1],
                        1.0 / math.sqrt(self.post_attention_convolution.kernel_size + 1),
                        1e-6,
                        not self.is_block_boundary,
                    )
                    conv_states_rows[k][2] = (
                        (prev_c2, hidden_states[k : k + 1], new_c2)
                        if mtp_caps[k]
                        else new_c2
                    )
                    res_rows.append(r_k)
                    ns_rows.append(ns_k)
                residual = mx.concatenate(res_rows, axis=0)
                normed_states = mx.concatenate(ns_rows, axis=0)
            if self.is_block_boundary:
                for k in range(B):
                    block = normed_residual[k : k + 1][None]
                    block_states[k] = (
                        block
                        if block_states[k] is None
                        else mx.concatenate([block_states[k], block])
                    )
        else:
            normed_rows_ = []
            residual_rows = []
            for k in range(B):
                h_k, conv_states_rows[k][2] = self.post_attention_convolution(
                    hidden_states[k : k + 1],
                    conv_states_rows[k][2],
                    None,
                    mtp_capture=mtp_caps[k],
                )
                if self.is_block_boundary:
                    block = normed_residual[k : k + 1][None]
                    block_states[k] = (
                        block
                        if block_states[k] is None
                        else mx.concatenate([block_states[k], block])
                    )
                    residual_rows.append(h_k.astype(mx.float32))
                else:
                    residual_rows.append(
                        block_residual[k : k + 1].astype(mx.float32)
                        + h_k.astype(mx.float32)
                    )
                normed_rows_.append(unweighted_rms_norm(residual_rows[-1]))
            residual = mx.concatenate(residual_rows, axis=0)
            normed_states = mx.concatenate(normed_rows_, axis=0)

        # --- mlp_in -------------------------------------------------------
        _stacked_mlp = _banks_stackable(block_states, normed_states)
        if specs[0]["messages"] is None and dtype == mx.bfloat16:
            mlp_in = (
                self.mlp_input.forward_stacked(
                    block_states,
                    normed_states,
                    norm_weight=self.post_attention_layernorm.weight,
                    norm_eps=self.post_attention_layernorm.eps,
                )[..., 0, :]
                if _stacked_mlp
                else mx.concatenate(
                    [
                        self.mlp_input(
                            block_states[k],
                            normed_states[k : k + 1],
                            norm_weight=self.post_attention_layernorm.weight,
                            norm_eps=self.post_attention_layernorm.eps,
                        )[..., 0, :]
                        for k in range(B)
                    ],
                    axis=0,
                )
            )
        elif have_messages:
            h_st = (
                self.mlp_input.forward_stacked(block_states, normed_states)[
                    ..., 0, :
                ]
                if _stacked_mlp
                else mx.concatenate(
                    [
                        self.mlp_input(
                            block_states[k], normed_states[k : k + 1]
                        )[..., 0, :]
                        for k in range(B)
                    ],
                    axis=0,
                )
            )
            m_st = mx.concatenate([s["messages"][..., 3, :] for s in specs], axis=0)
            mlp_in = self.mlp_message_gate.forward_norm_stacked(
                h_st, m_st, self.post_attention_layernorm, dtype
            )
        else:
            hidden_states = (
                self.mlp_input.forward_stacked(block_states, normed_states)[
                    ..., 0, :
                ]
                if _stacked_mlp
                else mx.concatenate(
                    [
                        self.mlp_input(
                            block_states[k], normed_states[k : k + 1]
                        )[..., 0, :]
                        for k in range(B)
                    ],
                    axis=0,
                )
            )
            mlp_in = _rms_norm_cast(
                self.post_attention_layernorm, hidden_states, dtype
            )

        mlp_out = yield mlp_in

        # --- post-mlp -----------------------------------------------------
        hidden_states = mlp_out
        fused_mlp_out = (
            all(cs[3] is not None for cs in conv_states_rows)
            and hidden_states.ndim == 3
            and conv_states_rows[0][3].ndim == 3
            and 1 <= hidden_states.shape[1] <= 16
            and conv_states_rows[0][3].shape[1]
            == self.post_mlp_convolution.kernel_size - 1
            and hidden_states.dtype == mx.bfloat16
            and all(cs[3].dtype == mx.bfloat16 for cs in conv_states_rows)
            and residual.dtype == mx.float32
            and self.post_mlp_convolution.conv1d.weight.dtype == mx.bfloat16
            and hasattr(mx.fast, "inkling_post_mlp_conv_res")
        )
        next_normed = None
        if fused_mlp_out:
            prev_c3s = [cs[3] for cs in conv_states_rows]
            if (
                B > 1
                and not any(mtp_caps)
                and all(
                    c.ndim == 3 and c.shape == prev_c3s[0].shape
                    for c in prev_c3s
                )
            ):
                # Same B-native batching as post_attn_conv_norm — bitwise
                # verified at B<=8 on jw16.
                st_all = mx.concatenate(prev_c3s, axis=0)
                hidden_states, nst, next_normed = (
                    mx.fast.inkling_post_mlp_conv_res(
                        st_all,
                        hidden_states,
                        self.post_mlp_convolution.conv1d.weight,
                        residual,
                        1.0
                        / math.sqrt(
                            self.post_mlp_convolution.kernel_size + 1
                        ),
                        1e-6,
                    )
                )
                for k in range(B):
                    conv_states_rows[k][3] = nst[k : k + 1]
            else:
                hs_rows, nn_rows = [], []
                for k in range(B):
                    prev_c3 = conv_states_rows[k][3]
                    h_k, new_c3, nn_k = mx.fast.inkling_post_mlp_conv_res(
                        prev_c3,
                        hidden_states[k : k + 1],
                        self.post_mlp_convolution.conv1d.weight,
                        residual[k : k + 1],
                        1.0 / math.sqrt(self.post_mlp_convolution.kernel_size + 1),
                        1e-6,
                    )
                    conv_states_rows[k][3] = (
                        (prev_c3, hidden_states[k : k + 1], new_c3)
                        if mtp_caps[k]
                        else new_c3
                    )
                    hs_rows.append(h_k)
                    nn_rows.append(nn_k)
                hidden_states = mx.concatenate(hs_rows, axis=0)
                next_normed = mx.concatenate(nn_rows, axis=0)
        else:
            hs_rows = []
            for k in range(B):
                h_k, conv_states_rows[k][3] = self.post_mlp_convolution(
                    hidden_states[k : k + 1],
                    conv_states_rows[k][3],
                    None,
                    mtp_capture=mtp_caps[k],
                )
                hs_rows.append(h_k)
            hidden_states = mx.concatenate(hs_rows, axis=0)

        n = self.post_mlp_convolution.kernel_size - 1
        for k, conv in enumerate(convs):
            if on_send is not None:
                on_send(k)
            if mtp_caps[k]:
                conv.mtp_windows = [
                    (w[0], w[1]) if isinstance(w, tuple) else w
                    for w in conv_states_rows[k]
                ]
            for i, window in enumerate(conv_states_rows[k]):
                if isinstance(window, tuple):
                    conv[i] = window[2]
                elif conv.lengths is None and window.shape[-2] == n:
                    conv[i] = window
                else:
                    conv[i] = _conv_state(window, conv.lengths, n)
            conv.advance(block_residual.shape[-2])

        result = []
        if fused_mlp_out:
            hidden_out = hidden_states
            for k in range(B):
                h_k = hidden_out[k : k + 1]
                normed_k = [h_k, next_normed[k : k + 1]]
                result.append((h_k, block_states[k], normed_k))
        else:
            hidden_out = (residual + hidden_states.astype(mx.float32)).astype(dtype)
            for k in range(B):
                result.append((hidden_out[k : k + 1], block_states[k], [None, None]))
        return result

    def __call__(
        self,
        hidden_states: mx.array,
        block_states: mx.array | None,
        *,
        cache: Any | None = None,
        conv_mask: mx.array | None = None,
        messages: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        gen = self._iter_call(
            hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages
        )
        mlp_in = next(gen)
        try:
            gen.send(self.mlp(mlp_in))
        except StopIteration as stop:
            return stop.value
        raise RuntimeError("layer generator finished without returning")


class SlidingDecoderLayer(DecoderLayer):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__(args, layer_idx, num_queries=1)
        self.self_attn = SlidingAttention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def _attention_norm_params(self):
        return self.input_layernorm.weight, self.input_layernorm.eps

    def _self_attention(
        self,
        hidden_states,
        attention_inputs,
        cache,
        conv_states,
        conv_mask,
        messages,
        pre_normed: bool = False,
    ):
        dtype = hidden_states.dtype
        if attention_inputs is not None:
            hidden_states = attention_inputs[..., 0, :]
        if pre_normed:
            states = (hidden_states,) * 3
        elif messages is None:
            states = (_rms_norm_cast(self.input_layernorm, hidden_states, dtype),) * 3
        else:
            states = (
                self.q_message_gate.forward_norm(
                    hidden_states, messages[..., 0, :], self.input_layernorm, dtype
                ),
                self.k_message_gate.forward_norm(
                    hidden_states, messages[..., 1, :], self.input_layernorm, dtype
                ),
                self.v_message_gate.forward_norm(
                    hidden_states, messages[..., 2, :], self.input_layernorm, dtype
                ),
            )
        return self.self_attn(
            *states,
            cache=cache,
            conv_states=conv_states,
            conv_mask=conv_mask,
        )


class FullDecoderLayer(DecoderLayer):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__(args, layer_idx, num_queries=3)
        self.self_attn = FullAttention(args)
        eps = args.rms_norm_eps
        self.q_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.k_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.v_input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)

    def _attention_norm_params(self):
        stacked = getattr(self, "_qkv_norm_weight_cache", None)
        qw = self.q_input_layernorm.weight
        kw = self.k_input_layernorm.weight
        vw = self.v_input_layernorm.weight
        if stacked is None or getattr(self, "_qkv_norm_ids", None) != (id(qw), id(kw), id(vw)):
            stacked = mx.stack([qw, kw, vw], axis=0)
            mx.eval(stacked)
            self._qkv_norm_weight_cache = stacked
            self._qkv_norm_ids = (id(qw), id(kw), id(vw))
        return stacked, self.q_input_layernorm.eps

    def _self_attention(
        self,
        hidden_states,
        attention_inputs,
        cache,
        conv_states,
        conv_mask,
        messages,
        pre_normed: bool = False,
    ):
        dtype = hidden_states.dtype
        if attention_inputs is None:
            query_states = key_states = value_states = hidden_states
        else:
            query_states, key_states, value_states = (
                attention_inputs[..., i, :] for i in range(3)
            )
        if pre_normed:
            return self.self_attn(
                query_states,
                key_states,
                value_states,
                cache=cache,
                conv_states=conv_states,
                conv_mask=conv_mask,
            )
        if messages is not None:
            q_in = self.q_message_gate.forward_norm(
                query_states, messages[..., 0, :], self.q_input_layernorm, dtype
            )
            k_in = self.k_message_gate.forward_norm(
                key_states, messages[..., 1, :], self.k_input_layernorm, dtype
            )
            v_in = self.v_message_gate.forward_norm(
                value_states, messages[..., 2, :], self.v_input_layernorm, dtype
            )
        else:
            q_in = _rms_norm_cast(self.q_input_layernorm, query_states, dtype)
            k_in = _rms_norm_cast(self.k_input_layernorm, key_states, dtype)
            v_in = _rms_norm_cast(self.v_input_layernorm, value_states, dtype)
        return self.self_attn(
            q_in,
            k_in,
            v_in,
            cache=cache,
            conv_states=conv_states,
            conv_mask=conv_mask,
        )
