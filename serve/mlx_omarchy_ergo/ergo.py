# Amazon Ergo (model_type "ergo") for mlx-lm. Written from transformers models/ergo/modeling_ergo.py
# (Apache-2.0) and the released checkpoint layout of Amazon-FMR/Ergo, Ergo-mxfp8 and Ergo-bf16.

import os
import weakref
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.nn.layers.distributed import shard_inplace, shard_linear, sum_gradients

from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.pipeline import PipelineMixin
from mlx_lm.models.switch_layers import SwitchLinear, SwitchMLP

_ROUTER_NORM_EPS = 1e-20
# Vulkan maxStorageBufferRange on Apple Silicon Linux (Honeykrisp/Asahi) is 2 GiB - 1.
# Ergo's F32 embed_tokens (8 GiB) and BF16 lm_head (4 GiB) both exceed this single-binding cap.
_MAX_GPU_BINDING_BYTES = (1 << 31) - 1


def _max_binding_bytes() -> int:
    raw = os.environ.get("MLX_ERGO_MAX_BINDING_BYTES")
    if raw and raw.strip().isdigit() and int(raw.strip()) > 0:
        return int(raw.strip())
    # Only Vulkan (Honeykrisp/Borealis) has the 2 GiB - 1 maxStorageBufferRange binding cap;
    # Metal and CUDA bind multi-GiB weight buffers natively without chunking overhead.
    if hasattr(mx, "metal") and mx.metal.is_available():
        return 1 << 62
    if hasattr(mx, "cuda") and mx.cuda.is_available():
        return 1 << 62
    return _MAX_GPU_BINDING_BYTES


def _detach_slice(w: mx.array, lo: int, hi: int) -> mx.array:
    """Copy w[lo:hi] into a standalone buffer via CPU so Vulkan never binds the >2 GiB parent."""
    sub = w[lo:hi]
    if w.dtype == mx.bfloat16:
        return mx.array(np.array(sub.view(mx.uint16), copy=True)).view(mx.bfloat16)
    return mx.array(np.array(sub, copy=True))


class _ChunkedEmbedding(nn.Module):
    """Vocab-chunked embedding keeping every weight buffer <= max_bytes on the accelerator."""

    def __init__(self, embedding: nn.Embedding, max_bytes: int):
        super().__init__()
        w = embedding.weight
        self.dtype = w.dtype
        row_bytes = max(1, w.nbytes // w.shape[0])
        self.chunk_rows = max(1, (max_bytes // 2) // row_bytes)
        self.slices = [_detach_slice(w, lo, min(lo + self.chunk_rows, w.shape[0]))
                       for lo in range(0, w.shape[0], self.chunk_rows)]
        mx.eval(*self.slices)

    def __call__(self, inputs: mx.array) -> mx.array:
        c = self.chunk_rows
        out = mx.zeros((*inputs.shape, self.slices[0].shape[1]), dtype=self.dtype)
        for i, s in enumerate(self.slices):
            in_chunk = (inputs >= i * c) & (inputs < i * c + s.shape[0])
            gathered = mx.take(s, mx.where(in_chunk, inputs - i * c, 0), axis=0)
            out = mx.where(in_chunk[..., None], gathered, out)
        return out


class _ChunkedLinear(nn.Module):
    """Vocab-chunked Linear keeping every weight buffer <= max_bytes (for >2 GiB lm_head on Vulkan)."""

    def __init__(self, linear: nn.Linear, max_bytes: int):
        super().__init__()
        w = linear.weight
        self.dtype = w.dtype
        row_bytes = max(1, w.nbytes // w.shape[0])
        # Target half of max_bytes per chunk (e.g. <= 1 GiB) for comfortable headroom.
        chunk_rows = max(1, (max_bytes // 2) // row_bytes)
        self.slices = [_detach_slice(w, lo, min(lo + chunk_rows, w.shape[0]))
                       for lo in range(0, w.shape[0], chunk_rows)]
        mx.eval(*self.slices)

    def __call__(self, x: mx.array) -> mx.array:
        xb = x.astype(self.dtype)
        return mx.concatenate([xb @ s.T for s in self.slices], axis=-1)


def _switch_input_dtype(smlp: nn.Module, fallback: Optional[mx.Dtype] = None) -> Optional[mx.Dtype]:
    """Match activation dtype to floating scales (e.g. float16 for Q3 g64 subgroup kernels)."""
    fc1 = getattr(smlp, "fc1", None)
    if fc1 is not None and "scales" in fc1:
        sd = fc1["scales"].dtype
        if mx.issubdtype(sd, mx.floating):
            return sd
    return fallback


def _switch_mlp_exceeds(smlp: SwitchMLP, max_bytes: int) -> bool:
    return smlp.fc1.weight.nbytes > max_bytes or smlp.fc2.weight.nbytes > max_bytes


class _SwitchLinearBank(nn.Module):
    """Detached expert slice of a SwitchLinear or QuantizedSwitchLinear keeping buffers <= max_bytes."""

    def __init__(self, src: nn.Module, lo: int, hi: int):
        super().__init__()
        self.weight = _detach_slice(src["weight"], lo, hi)
        self.is_quantized = "scales" in src
        if self.is_quantized:
            self.scales = _detach_slice(src["scales"], lo, hi)
            self.biases = _detach_slice(src["biases"], lo, hi) if src.get("biases") is not None else None
            gs = getattr(src, "global_scale", None)
            self.global_scale = _detach_slice(gs, lo, hi) if gs is not None and gs.ndim >= 1 and gs.shape[0] == src["weight"].shape[0] else gs
            self.group_size = src.group_size
            self.bits = src.bits
            self.mode = src.mode
        if "bias" in src:
            self.bias = _detach_slice(src["bias"], lo, hi)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        sorted_indices: bool = False,
        lhs_indices: Optional[mx.array] = None,
    ) -> mx.array:
        if self.is_quantized:
            kwargs = dict(
                rhs_indices=indices,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                sorted_indices=sorted_indices,
            )
            if lhs_indices is not None:
                kwargs["lhs_indices"] = lhs_indices
            if self.global_scale is not None:
                kwargs["global_scale"] = self.global_scale
            out = mx.gather_qmm(x, self.weight, self.scales, self.biases, **kwargs)
        else:
            kwargs = dict(rhs_indices=indices, sorted_indices=sorted_indices)
            if lhs_indices is not None:
                kwargs["lhs_indices"] = lhs_indices
            out = mx.gather_mm(x, self.weight.swapaxes(-1, -2), **kwargs)
        if "bias" in self:
            out = out + mx.expand_dims(self["bias"][indices], -2)
        return out


class _ChunkedSwitchMLP(nn.Module):
    """Expert-banked SwitchMLP keeping every expert weight buffer <= max_bytes (for >2 GiB MoE on Vulkan)."""

    def __init__(self, smlp: SwitchMLP, max_bytes: int):
        super().__init__()
        num_experts = smlp.fc1.weight.shape[0]
        per_exp = max(1, max(smlp.fc1.weight.nbytes, smlp.fc2.weight.nbytes) // num_experts)
        # Keep each bank <= (max_bytes + 1) // 2 (<= 1 GiB at 2 GiB - 1 cap): MLX Vulkan's power-of-2
        # buffer allocator pools >1 GiB tensors into a 2 GiB VkBuffer, exceeding maxStorageBufferRange by 1 byte.
        chunk = max(1, min(num_experts, ((max_bytes + 1) // 2) // per_exp))
        if chunk * per_exp > max_bytes:
            chunk = max(1, max_bytes // per_exp)
        self.chunk_experts = chunk
        self.activation = smlp.activation
        self.input_dtype = _switch_input_dtype(smlp, None)
        self.fc1_banks = [_SwitchLinearBank(smlp.fc1, lo, min(lo + chunk, num_experts))
                          for lo in range(0, num_experts, chunk)]
        self.fc2_banks = [_SwitchLinearBank(smlp.fc2, lo, min(lo + chunk, num_experts))
                          for lo in range(0, num_experts, chunk)]
        mx.eval(*[b.parameters() for b in self.fc1_banks], *[b.parameters() for b in self.fc2_banks])

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        if self.input_dtype is not None and x.dtype != self.input_dtype:
            x = x.astype(self.input_dtype)
        indices = mx.stop_gradient(indices)
        d = x.shape[-1]
        if indices.size == 0:
            return mx.zeros((*indices.shape, d), dtype=x.dtype)
        k = indices.shape[-1]
        c = self.chunk_experts

        # Decode and small-batch speculative-verify fast path: bucket & sort the active slots
        # on CPU (~2 us for <= 128 slots) and pass lhs_indices directly to each hit bank,
        # avoiding GPU argsorts and the k-fold activation scatter copy.
        if indices.size <= 128 and (x.size == d or x.size == (indices.size // k) * d):
            mx.eval(indices)
            flat = indices.reshape(-1).tolist()
            n_tok = x.size // d
            multi = n_tok > 1
            buckets: Dict[int, List[tuple]] = {}
            for slot, e in enumerate(flat):
                b = e // c
                buckets.setdefault(b, []).append((slot, e - b * c))
            x_in = x.reshape(n_tok, 1, d)
            ys = []
            slots: List[int] = []
            for b, pairs in buckets.items():
                if multi and len(pairs) > 1:
                    pairs.sort(key=lambda p: p[1])
                loc = mx.array([p[1] for p in pairs], dtype=mx.uint32)
                lhs_idx = mx.array([p[0] // k for p in pairs], dtype=mx.uint32) if multi else None
                h = self.activation(self.fc1_banks[b](x_in, loc, sorted_indices=multi, lhs_indices=lhs_idx))
                ys.append(self.fc2_banks[b](h, loc, sorted_indices=multi))
                slots.extend(p[0] for p in pairs)
            total_slots = len(flat)
            if len(ys) == 1 and slots == list(range(total_slots)):
                return ys[0].reshape(*indices.shape, d)
            cat = ys[0] if len(ys) == 1 else mx.concatenate(ys, axis=0)
            inv = [0] * total_slots
            for pos, slot in enumerate(slots):
                inv[slot] = pos
            return mx.take(cat, mx.array(inv, dtype=mx.uint32), axis=0).reshape(*indices.shape, d)

        # Multi-token / prefill path: sort by expert once so each bank is a contiguous sorted slice.
        x_flat = mx.expand_dims(x, (-2, -3)).flatten(0, -3)
        idx_flat = indices.flatten()
        order = mx.argsort(idx_flat)
        inv_order = mx.argsort(order)
        idx_sorted = idx_flat[order]
        x_sorted = x_flat[order // k]
        mx.eval(idx_sorted)
        n_banks = len(self.fc1_banks)
        edges = np.searchsorted(np.array(idx_sorted), [b * c for b in range(n_banks + 1)])
        ys = []
        for b in range(n_banks):
            s0, s1 = int(edges[b]), int(edges[b + 1])
            if s0 == s1:
                continue
            loc = (idx_sorted[s0:s1] - (b * c)).astype(mx.uint32)
            h = self.activation(self.fc1_banks[b](x_sorted[s0:s1], loc, sorted_indices=True))
            ys.append(self.fc2_banks[b](h, loc, sorted_indices=True))
        return mx.concatenate(ys, axis=0)[inv_order].reshape(*indices.shape, d)


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "ergo"
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    local_attention_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: Optional[float] = None
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    moe_routing_method: str = "sigmoid_topk"
    moe_expert_output_rms_norm: bool = True
    moe_latent_size: int = 0

    def __post_init__(self):
        if self.moe_routing_method != "sigmoid_topk":
            raise ValueError(f"Ergo: unsupported moe_routing_method {self.moe_routing_method!r}")
        if not self.moe_expert_output_rms_norm or self.moe_latent_size:
            raise ValueError("Ergo: only the released expert layout is supported (output RMSNorm, no latent)")

    def is_sliding(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_attention_every_n_layers != 0


def _relu2(x):
    return mx.square(nn.relu(x))


def _branch_dtype(linear) -> mx.Dtype:
    # Branches run in the dtype of their weights; quantized weights keep bfloat16 activations.
    dtype = linear.weight.dtype
    return dtype if mx.issubdtype(dtype, mx.floating) else mx.bfloat16


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.eps = args.rms_norm_eps
        self.scale = self.head_dim**-0.5
        self.is_sliding = args.is_sliding(layer_idx)
        # Global layers use no position embedding; sliding layers use GPT-J (interleaved) RoPE.
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=args.rope_theta) if self.is_sliding else None
        self.qk_scale = (
            args.global_attention_scale**0.5
            if not self.is_sliding and args.global_attention_scale is not None
            else None
        )
        qkv = (self.n_heads + 2 * self.n_kv_heads) * self.head_dim
        self.qkv_proj = nn.Linear(args.hidden_size, qkv, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, args.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=self.eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=self.eps)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        qkv = self.qkv_proj(x).reshape(B, L, -1, self.head_dim)
        q, k, v = mx.split(qkv, [self.n_heads, self.n_heads + self.n_kv_heads], axis=2)
        q = self.q_norm(q).astype(x.dtype).transpose(0, 2, 1, 3)
        k = self.k_norm(k).astype(x.dtype).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        if self.rope is not None:
            offset = cache.offset if cache is not None else 0
            # transformers rotates in float32 and rounds once; a bf16 rope rounds each intermediate on CPU and Vulkan.
            q = self.rope(q.astype(mx.float32), offset=offset).astype(x.dtype)
            k = self.rope(k.astype(mx.float32), offset=offset).astype(x.dtype)
        if self.qk_scale is not None:
            q = q * self.qk_scale
            k = k * self.qk_scale

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, dims: int, hidden: int):
        super().__init__()
        self.up_proj = nn.Linear(dims, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dims, bias=False)

    def __call__(self, x):
        return self.down_proj(_relu2(self.up_proj(x)))


class SharedExpert(MLP):
    def __init__(self, args: ModelArgs):
        super().__init__(args.hidden_size, args.shared_intermediate_size)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x):
        return self.norm(super().__call__(x)).astype(x.dtype)


class Router(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.routed_scaling_factor = args.moe_routed_scaling_factor
        self.weight = mx.zeros((args.num_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.num_experts,), dtype=mx.float32)

    def __call__(self, x):
        src = getattr(self, "_w32_src", None)
        if src is None or src[0] is not self.weight or src[1] != x.dtype:
            object.__setattr__(self, "_w32_src", (self.weight, x.dtype))
            object.__setattr__(self, "_w32", self.weight.astype(x.dtype).astype(mx.float32))
        logits = x.astype(mx.float32) @ self._w32.T
        scores = mx.sigmoid(logits)
        # The bias only steers the expert choice; the weights use the raw scores.
        choice = scores + self.e_score_correction_bias
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(choice, kth=-k, axis=-1)[..., -k:])
        weights = mx.take_along_axis(scores, inds, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_NORM_EPS) * self.routed_scaling_factor
        return inds, weights.astype(x.dtype).astype(mx.float32)


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.eps = args.rms_norm_eps
        self.gate = Router(args)
        self.switch_mlp = SwitchMLP(
            args.hidden_size, args.moe_intermediate_size, args.num_experts, activation=_relu2
        )
        self.expert_norm = mx.ones((args.num_experts, args.hidden_size), dtype=mx.float32)
        self.shared_experts = SharedExpert(args)
        self.sharding_group = None

    def __call__(self, x):
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        inds, weights = self.gate(x)
        smlp = self.switch_mlp
        if isinstance(smlp, SwitchMLP) and _switch_mlp_exceeds(smlp, _max_binding_bytes()):
            smlp = _ChunkedSwitchMLP(smlp, _max_binding_bytes())
            self.switch_mlp = smlp
        sw_dtype = _switch_input_dtype(smlp, x.dtype) if isinstance(smlp, SwitchMLP) else x.dtype
        y = smlp(x.astype(sw_dtype) if sw_dtype != x.dtype else x, inds)
        if self.sharding_group is not None:
            # The per-expert norm needs the full output of every expert.
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        # Every route gets its own expert's learned RMSNorm scale before the weighted sum.
        if x.dtype == mx.bfloat16 and hasattr(mx.fast, "ergo_moe_combine"):
            y = mx.fast.ergo_moe_combine(y, self.expert_norm, inds, weights, self.eps)
        else:
            y = mx.fast.rms_norm(y.astype(mx.float32), None, self.eps) * self.expert_norm[inds]
            y = (y.astype(x.dtype) * weights[..., None]).sum(axis=-2).astype(x.dtype)
        return y + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = (
            MLP(args.hidden_size, args.first_dense_intermediate_size)
            if layer_idx < args.num_dense_blocks
            else MoE(args)
        )
        eps = args.rms_norm_eps
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        # sanitize() folds the branch gate sigmoid(w) of each residual gate into these norm weights.
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.post_feedforward_layernorm = nn.RMSNorm(args.hidden_size, eps=eps)
        self.attention_residual_scale = mx.ones((args.hidden_size,), dtype=mx.float32)
        self.feedforward_residual_scale = mx.ones((args.hidden_size,), dtype=mx.float32)

    def __call__(self, x, mask=None, cache=None):
        # The residual stream stays float32; each branch runs in its weights' dtype.
        dtype = _branch_dtype(self.self_attn.o_proj)
        h = self.self_attn(self.input_layernorm(x).astype(dtype), mask, cache)
        if (
            dtype == mx.bfloat16
            and x.dtype == mx.float32
            and self.post_attention_layernorm.eps == self.pre_feedforward_layernorm.eps
            and hasattr(mx.fast, "ergo_post_res_norm")
        ):
            x, mlp_in = mx.fast.ergo_post_res_norm(
                h,
                x,
                self.post_attention_layernorm.weight,
                self.attention_residual_scale,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.eps,
            )
            h = self.mlp(mlp_in)
            return mx.fast.ergo_post_res_norm(
                h,
                x,
                self.post_feedforward_layernorm.weight,
                self.feedforward_residual_scale,
                None,
                self.post_feedforward_layernorm.eps,
            )[0]
        x = self.post_attention_layernorm(h.astype(mx.float32)) + self.attention_residual_scale * x
        h = self.mlp(self.pre_feedforward_layernorm(x).astype(dtype))
        return self.post_feedforward_layernorm(h.astype(mx.float32)) + self.feedforward_residual_scale * x


class _NoEmbed(nn.Module):
    """Stands in for the embedding on a pipeline rank that receives its hidden state: only the shape and dtype count."""

    def __init__(self, dims: int):
        super().__init__()
        self._dims = dims

    def __call__(self, x):
        return mx.zeros((*x.shape, self._dims), mx.float32)


class _NoHead(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.weight = mx.zeros((vocab, 1), mx.uint8)  # keeps weight.shape[0] for a token-sharing swap

    def __call__(self, x):
        raise RuntimeError("lm_head was pruned: only pipeline rank 0 computes logits")


class _NoNorm(nn.Module):
    """Parameter-free final norm stand-in for pipeline ranks != 0 (avoids fetching shard 0/1)."""

    def __call__(self, x):
        return x


class ErgoModel(PipelineMixin, nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self._owner = None
        self._skip_all_gather = False
        # DSpark MTP tap capture (armed by mtp.load_mtp on every rank for lockstep).
        self._mtp_capture = None
        self._mtp_preds = None
        self._mtp_tap_ids = ()
        self._mtp_tap_slots = {}

    def pipeline(self, group, *rest):
        """The mlx-lm split (looked up late: omarchy-cluster replaces it), then, with MLX_OMARCHY_PIPELINE_PRUNE=1, drop the
        tensors a rank never reads: the 8.6 GB float32 embedding on every rank but the first stage (rank size-1), and the
        final norm + 4.3 GB lm_head on every rank but 0. Because ranks != 0 no longer compute logits, skip the redundant
        hidden-state all_gather (N * L * 32 KB per step) unless MLX_OMARCHY_PIPELINE_GATHER=1 is explicitly set."""
        PipelineMixin.pipeline(self, group, *rest)
        rank, size = self.pipeline_rank, self.pipeline_size
        if size == 1 or os.environ.get("MLX_OMARCHY_PIPELINE_PRUNE") != "1":
            self._skip_all_gather = False
            return
        self._skip_all_gather = os.environ.get("MLX_OMARCHY_PIPELINE_GATHER") != "1"
        if rank != size - 1:
            # The DSpark draft head runs on rank 0 and needs the target embedding for anchor/MASK rows.
            try:
                keep_mtp = int(os.environ.get("OMARCHY_MTP_DRAFT_TOKENS", "0") or 0) > 0
            except ValueError:
                keep_mtp = False
            if not (rank == 0 and keep_mtp):
                self.embed_tokens = _NoEmbed(self.args.hidden_size)
        owner = self._owner() if self._owner is not None else None
        if rank != 0:
            self.norm = _NoNorm()
            if owner is not None:
                owner.lm_head = _NoHead(self.args.vocab_size)

    def _masks(self, h, layers, cache):
        made = {}
        for layer, c in zip(layers, cache):
            sliding = layer.self_attn.is_sliding
            if sliding not in made:
                window = self.args.local_attention_window if sliding else None
                made[sliding] = create_attention_mask(h, c, window_size=window)
            if len(made) == 2:
                break
        return made

    def __call__(self, inputs, cache=None, input_embeddings=None):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            emb = self.embed_tokens
            if isinstance(emb, nn.Embedding) and emb.weight.nbytes > _max_binding_bytes():
                emb = _ChunkedEmbedding(emb, _max_binding_bytes())
                self.embed_tokens = emb
            h = emb(inputs)
        h = h.astype(mx.float32)

        layers = self.pipeline_layers
        if cache is None:
            cache = [None] * len(layers)
        masks = self._masks(h, layers, cache)

        rank, size = self.pipeline_rank, self.pipeline_size
        if rank < size - 1:
            h = mx.distributed.recv_like(h, rank + 1)

        capture = self._mtp_capture
        # Tap capture is batch-1 only: a batched forward would put more than
        # one row into each tap slot and corrupt the draft's context ring.
        armed = capture is not None and h.shape[0] == 1
        taps = [] if armed else None
        for i, (layer, c) in enumerate(zip(layers, cache)):
            h = layer(h, masks[layer.self_attn.is_sliding], c)
            if taps is not None:
                slot = self._mtp_tap_slots.get(getattr(self, "start_idx", 0) + i)
                if slot is not None:
                    taps.append((slot, h[0]))

        if rank != 0:
            h = mx.distributed.send(h, (rank - 1) % size)
            if cache[-1] is not None:
                cache[-1].keys = mx.depends(cache[-1].keys, h)
        if size > 1 and not getattr(self, "_skip_all_gather", False):
            h = mx.distributed.all_gather(h)[: h.shape[0]]

        out = self.norm(h)
        if armed:
            # One packed [rows, taps+1, hidden] buffer: tap slots per owned layer, last slot = normed out (rank 0 only).
            # Every slot has exactly one non-zero writer, so the all_sum is a gather: bf16 on the wire only
            # rounds the owner's own values, and the draft head consumes taps in bf16 anyway. The dtype must
            # be uniform across the ring — honor omarchy-cluster's negotiated wire flag, else the env opt-in.
            tap_bf16 = getattr(mx.distributed, "_omarchy_wire_bf16", False) or os.environ.get(
                "MLX_OMARCHY_MTP_TAP_BF16", ""
            ) == "1"
            dtype = mx.bfloat16 if tap_bf16 else mx.float32
            packed = mx.zeros(
                (h.shape[-2], len(self._mtp_tap_ids) + 1, self.args.hidden_size), dtype
            )
            for slot, t in taps:
                packed[:, slot] = t.astype(dtype)
            if rank == 0:
                packed[:, -1] = out[0].astype(dtype)
            if size > 1:
                packed = mx.distributed.all_sum(packed)
                # Order the tap collective strictly behind this forward's hop
                # ops: a follower's pack depends only on the pre-send taps, so
                # an eager submit could queue the all_sum ahead of the send on
                # the ring comm stream — rank 0 blocked in recv while the
                # follower blocks in all_sum deadlocks the ring. depends forces
                # the send to resolve first, and async_eval(h) puts the hop on
                # the stream now rather than at the next _sync.
                packed = mx.depends(packed, h)
                mx.async_eval(h)
            # Submit the pack now: it rides the stream right after this forward's hops instead of waiting
            # for the next round's _sync, so the collective overlaps the leader's sample/broadcast work.
            # Every rank appends — the shim's sync still evaluates it in lockstep (followers discard the
            # values; rank 0 observes them).
            mx.async_eval(packed)
            capture.append(packed)
        return out


_LAYER_RENAMES = {
    "attention.wqkv.weight": "self_attn.qkv_proj.weight",
    "attention.wo.weight": "self_attn.o_proj.weight",
    "attention.q_norm.weight": "self_attn.q_norm.weight",
    "attention.k_norm.weight": "self_attn.k_norm.weight",
    "attention_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "feed_forward.up.weight": "mlp.up_proj.weight",
    "feed_forward.down.weight": "mlp.down_proj.weight",
    "feed_forward.router_bias": "mlp.gate.e_score_correction_bias",
    "feed_forward.expert_output_norm.scale": "mlp.expert_norm",
    "feed_forward.shared_expert_output_norm.scale": "mlp.shared_experts.norm.weight",
}
# Stored as (in_features, out_features).
_TRANSPOSED = {
    "feed_forward.gate_kernel": "mlp.gate.weight",
    "feed_forward.shared_up_proj": "mlp.shared_experts.up_proj.weight",
    "feed_forward.shared_down_proj": "mlp.shared_experts.down_proj.weight",
}
_EXPERTS = {"feed_forward.up_proj": "mlp.switch_mlp.fc1", "feed_forward.down_proj": "mlp.switch_mlp.fc2"}
_GATES = {"attention": "post_attention", "feedforward": "post_ffn"}
_GATES_NORM = {"attention": "post_attention_layernorm", "feedforward": "post_feedforward_layernorm"}


def _residual_gate(norm_weight, gate_weight):
    """Fold out = sigmoid(w) * norm(h) + sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2) * residual."""
    w = gate_weight.astype(mx.float32)
    branch = mx.sigmoid(w)
    residual = mx.sqrt(1.0 + branch) * mx.exp(-0.5 * mx.logaddexp(w, mx.zeros_like(w)))
    return norm_weight.astype(mx.float32) * branch, residual


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = ErgoModel(args)
        self.model._owner = weakref.ref(self)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def load_mtp(self, model_path):
        """Attach the DSpark MTP draft head staged under ``<model_path>/mtp/`` (or dspark/mtp.safetensors)."""
        # This module is registered as ``mlx_lm.models.ergo`` by mlx_omarchy_ergo.register(),
        # so a sibling package import does not resolve — load mtp.py by path.
        import importlib.util
        from pathlib import Path

        mtp_path = Path(__file__).with_name("mtp.py")
        spec = importlib.util.spec_from_file_location("mlx_omarchy_ergo.mtp", mtp_path)
        _mtp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mtp)
        return _mtp.load_mtp(self, model_path)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        out = self.model(inputs, cache, input_embeddings)
        head = self.lm_head  # omarchy-cluster swaps in a plain function on ranks != 0
        if isinstance(head, nn.Linear) and "bias" not in head and head.weight.nbytes > _max_binding_bytes():
            head = _ChunkedLinear(head, _max_binding_bytes())
            self.lm_head = head
        logits = head(out.astype(_branch_dtype(head)) if hasattr(head, "weight") else out)
        # MTP shim accept-accounting (Workbook #187): stash each row's greedy
        # argmax so the draft shim reads the target's own predictions instead
        # of re-running lm_head on the captured hidden states. Rank 0 only —
        # the packed tap's last slot is rank-0 hidden too — and one entry per
        # armed forward keeps _mtp_preds aligned with _mtp_capture.
        pred_sink = getattr(self.model, "_mtp_preds", None)
        if (
            pred_sink is not None
            and out.shape[0] == 1
            and getattr(self.model, "pipeline_rank", 0) == 0
        ):
            if logits.shape[1] == out.shape[1]:
                pred_sink.append(mx.argmax(logits[0], axis=-1))
            else:
                pred_sink.append(mx.array([], dtype=mx.int32))
        return logits

    def sanitize(self, weights: Dict[str, Any]) -> Dict[str, Any]:
        """Map the native checkpoint names to this class. Already-converted (mlx_lm.convert) weights pass through."""
        out = {}
        gates = {}
        packed = set()
        for key, value in weights.items():
            if key.startswith(("model.", "lm_head.")):
                out[key] = value
                if ".switch_mlp." in key and key.endswith(".scales") and value.dtype == mx.uint8:
                    packed.add(key.removesuffix(".scales"))  # an already-converted MXFP4/MXFP8 expert
                continue
            if key == "tok_embeddings.weight":
                out["model.embed_tokens.weight"] = value
                continue
            if key == "norm.weight":
                out["model.norm.weight"] = value
                continue
            if key == "output.weight":
                out["lm_head.weight"] = value
                continue
            if not key.startswith("layers."):
                raise KeyError(f"Ergo: unknown checkpoint tensor {key}")
            _, idx, rest = key.split(".", 2)
            prefix = f"model.layers.{idx}."
            if rest in _LAYER_RENAMES:
                out[prefix + _LAYER_RENAMES[rest]] = value
            elif rest in _TRANSPOSED:
                out[prefix + _TRANSPOSED[rest]] = value.T
            elif rest.removesuffix("_scale") in _EXPERTS:
                target = prefix + _EXPERTS[rest.removesuffix("_scale")]
                if rest.endswith("_scale"):
                    out[target + ".scales"] = value  # E8M0 block scales, one per 32 inputs
                elif f"{key}_scale" in weights:
                    # MXFP4 (uint8, two codes per byte) or MXFP8 (one E4M3 byte per code), [experts, out, in]
                    out[target + ".weight"] = value.view(mx.uint8).view(mx.uint32)
                    packed.add(target)
                else:
                    out[target + ".weight"] = value.swapaxes(1, 2)  # bf16 experts are [experts, in, out]
            else:
                for branch, stem in _GATES.items():
                    if rest in (f"{stem}_norm.weight", f"{stem}_residual.scale"):
                        gates.setdefault((idx, branch), {})[rest.split(".")[0].rsplit("_", 1)[1]] = value
                        break
                else:
                    raise KeyError(f"Ergo: unknown checkpoint tensor {key}")
        for (idx, branch), parts in gates.items():
            if len(parts) != 2:
                raise KeyError(f"Ergo: layer {idx} {branch} gate needs both its norm and residual tensors")
            norm, residual = _residual_gate(parts["norm"], parts["residual"])
            out[f"model.layers.{idx}.{_GATES_NORM[branch]}.weight"] = norm
            out[f"model.layers.{idx}.{branch}_residual_scale"] = residual
        self._quantize_packed_experts(out, packed)
        return out

    def _quantize_packed_experts(self, weights, packed):
        """Turn each expert module that arrives packed (MXFP4 or MXFP8, block 32) into its quantized form, so the load
        does not depend on the mlx-lm version knowing the checkpoint's quant_method (mlx-lm 0.31 has no mxfp8)."""

        def params(path, module):
            if path not in packed or not isinstance(module, SwitchLinear):
                return False
            bits = weights[f"{path}.weight"].shape[-1] // weights[f"{path}.scales"].shape[-1]  # uint32 words per 32-code block
            if bits not in (4, 8):
                return False  # not MX block-32 (nvfp4 is block 16): leave it to config["quantization"]
            return {"group_size": 32, "bits": bits, "mode": "mxfp4" if bits == 4 else "mxfp8"}

        nn.quantize(self, class_predicate=params)

    def shard(self, group: Optional[mx.distributed.Group] = None):
        group = group or mx.distributed.init()
        N = group.size()
        for layer in self.model.layers:
            attn = layer.self_attn
            # The fused qkv rows are [q heads | k heads | v heads]; shard each block.
            attn.qkv_proj = shard_linear(
                attn.qkv_proj,
                "all-to-sharded",
                segments=[attn.n_heads * attn.head_dim, (attn.n_heads + attn.n_kv_heads) * attn.head_dim],
                group=group,
            )
            attn.o_proj = shard_linear(attn.o_proj, "sharded-to-all", group=group)
            attn.n_heads //= N
            attn.n_kv_heads //= N
            mlp = layer.mlp
            if isinstance(mlp, MoE):
                # Experts shard their intermediate dimension; the router and the shared expert stay replicated.
                mlp.sharding_group = group
                shard_inplace(mlp.switch_mlp.fc1, "all-to-sharded", group=group)
                shard_inplace(mlp.switch_mlp.fc2, "sharded-to-all", group=group)
            else:
                mlp.up_proj = shard_linear(mlp.up_proj, "all-to-sharded", group=group)
                mlp.down_proj = shard_linear(mlp.down_proj, "sharded-to-all", group=group)

    @property
    def layers(self):
        return self.model.pipeline_layers

    @property
    def head_dim(self):
        return self.args.head_dim

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

    @property
    def cast_predicate(self):
        # Norms, residual scales, the router bias, the expert norms and the embedding stay float32.
        def predicate(key):
            return not (
                "norm" in key
                or "residual_scale" in key
                or "e_score_correction_bias" in key
                or key.endswith("expert_norm")
                or "embed_tokens" in key
            )

        return predicate

    def make_cache(self) -> List[Any]:
        return [
            RotatingKVCache(max_size=self.args.local_attention_window, keep=0)
            if layer.self_attn.is_sliding
            else KVCache()
            for layer in self.layers
        ]

