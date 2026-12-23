"""NemoChonk (mistralai/NemoChonk-Nano-95B-A7B-Preview) architecture support.

Config-only: ``params.json`` parsing and validation, the hybrid layer layout,
the megatron tensor-name contract, MXFP4 routed-expert readiness, and the three
attention primitives this architecture needs - MQA (``n_kv_heads == 1``), NoPE
(no rotary embedding anywhere) and DSA top-k sparse attention.

Nothing here reads weights. The tensor-name contract was derived from the
released checkpoint's ``consolidated.safetensors.index.json`` (name map only).
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import mlx.core as mx
except ImportError:  # config + name contract need no mlx (Linux CI has none)
    mx = None


def _require_mlx():
    if mx is None:
        raise RuntimeError("mlx is required for the attention primitives")
    return mx

# hybrid_layer_pattern character -> layer kind, verified against the released
# checkpoint: 'E' slots carry no tensors at all.
LAYER_KIND = {"M": "gdp", "*": "dsa", "-": "dense", "E": "absent"}

_ATTN_CONNECTION = (
    "attention_connection.reader.read_logit",
    "attention_connection.writer.discount.retention_logit",
    "attention_connection.writer.write_logit",
)
_FFN_CONNECTION = (
    "ffn_connection.reader.read_logit",
    "ffn_connection.writer.discount.retention_logit",
    "ffn_connection.writer.write_logit",
)

GDP_TENSORS = (
    "attention.decay.A_log",
    "attention.decay.dt_bias",
    "attention.k_conv1d.weight",
    "attention.o_norm.weight",
    "attention.q_conv1d.weight",
    "attention.v_conv1d.weight",
    "attention.w_beta.weight",
    "attention.w_decay.weight",
    "attention.wk.weight",
    "attention.wo.weight",
    "attention.wo_gate.weight",
    "attention.wq.weight",
    "attention.wv.weight",
    *_ATTN_CONNECTION,
    "attention_norm.weight",
)
DSA_TENSORS = (
    "attention.indexer.k_norm.bias",
    "attention.indexer.k_norm.weight",
    "attention.indexer.q_input_norm.bias",
    "attention.indexer.q_input_norm.weight",
    "attention.indexer.weights_proj.weight",
    "attention.indexer.wk.weight",
    "attention.indexer.wq_b.qscale_weight",
    "attention.indexer.wq_b.weight",
    "attention.wk.qscale_weight",
    "attention.wk.weight",
    "attention.wo.qscale_weight",
    "attention.wo.weight",
    "attention.wq.qscale_weight",
    "attention.wq.weight",
    "attention.wv.qscale_weight",
    "attention.wv.weight",
    *_ATTN_CONNECTION,
    "attention_norm.weight",
)
MOE_TENSORS = (
    *_FFN_CONNECTION,
    "ffn_norm.weight",
    "gate.weight",
    "routed_expert_down_proj.weight",
    "routed_expert_norm.weight",
    "routed_expert_up_proj.weight",
    "router_biases",
    "shared_experts.w1.qscale_weight",
    "shared_experts.w1.weight",
    "shared_experts.w2.qscale_weight",
    "shared_experts.w2.weight",
    "shortcut_moe_pre_norm.weight",
    "shortcut_moe_reader.read_logit",
)
DENSE_TENSORS = (
    "ffn.ffn.w1.qscale_weight",
    "ffn.ffn.w1.weight",
    "ffn.ffn.w2.qscale_weight",
    "ffn.ffn.w2.weight",
    *_FFN_CONNECTION,
    "ffn_norm.weight",
)
GLOBAL_TENSORS = (
    "tok_embeddings.weight",
    "norm.weight",
    "output.weight",
    "wide_residual_readout.read_logit",
)


@dataclass(frozen=True)
class DSAConfig:
    """DeepSeek-style sparse attention indexer settings."""

    topk: int
    n_heads: int
    head_dim: int
    rope_head_dim: int
    match_nope: bool
    norm_eps: float
    sharing: tuple[str, ...]
    fp8_indexer: bool
    fp8_kv_cache: bool
    ssmax_scaling: bool = False

    @property
    def full_layers(self) -> tuple[int, ...]:
        return tuple(i for i, s in enumerate(self.sharing) if s == "full")


@dataclass(frozen=True)
class MoEConfig:
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    expert_hidden_dim: int
    routed_scale: float
    renorm_strategy: str
    use_load_balancing_bias: bool
    experts_fake_quant: str | None
    expert_latent_dim: int | None = None


@dataclass(frozen=True)
class NemoChonkArgs:
    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    rope_theta: float
    norm_eps: float
    vocab_size: int
    tied_embeddings: bool
    max_position_embeddings: int
    nope: str | None
    ffn_type: str
    squared_relu_tanh_clamp_scale: float | None
    unemb_logits_in_fp32: bool
    hybrid_layer_pattern: str
    layer_naming_convention: str
    dsa: DSAConfig
    moe: MoEConfig
    quantization: Mapping[str, Any]
    converted: Mapping[str, Any]

    # ---- parsing -------------------------------------------------------
    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NemoChonkArgs:
        dsa = d.get("dsa") or {}
        moe = d.get("moe") or {}
        return cls(
            dim=d["dim"],
            n_layers=d["n_layers"],
            head_dim=d["head_dim"],
            hidden_dim=d["hidden_dim"],
            n_heads=d["n_heads"],
            n_kv_heads=d["n_kv_heads"],
            rope_theta=float(d.get("rope_theta", 10000.0)),
            norm_eps=float(d.get("norm_eps", 1e-5)),
            vocab_size=d["vocab_size"],
            tied_embeddings=bool(d.get("tied_embeddings", False)),
            max_position_embeddings=int(d.get("max_position_embeddings", 0)),
            nope=d.get("nope"),
            ffn_type=d.get("ffn_type", ""),
            squared_relu_tanh_clamp_scale=d.get("squared_relu_tanh_clamp_scale"),
            unemb_logits_in_fp32=bool(d.get("unemb_logits_in_fp32", False)),
            hybrid_layer_pattern=d.get("hybrid_layer_pattern", ""),
            layer_naming_convention=d.get("layer_naming_convention", ""),
            dsa=DSAConfig(
                topk=int(dsa.get("topk", 0)),
                n_heads=int(dsa.get("n_heads", 0)),
                head_dim=int(dsa.get("head_dim", 0)),
                rope_head_dim=int(dsa.get("rope_head_dim", 0)),
                match_nope=bool(dsa.get("match_nope", False)),
                norm_eps=float(dsa.get("norm_eps", 1e-6)),
                sharing=tuple(dsa.get("sharing", "").split(",")) if dsa.get("sharing") else (),
                fp8_indexer=bool(dsa.get("fp8_indexer", False)),
                fp8_kv_cache=bool(dsa.get("fp8_kv_cache", False)),
                ssmax_scaling=bool(dsa.get("ssmax_scaling", False)),
            ),
            moe=MoEConfig(
                num_experts=int(moe.get("num_experts", 0)),
                num_experts_per_tok=int(moe.get("num_experts_per_tok", 0)),
                num_shared_experts=int(moe.get("num_shared_experts", 0)),
                expert_hidden_dim=int(moe.get("expert_hidden_dim", 0)),
                routed_scale=float(moe.get("routed_scale", 1.0)),
                renorm_strategy=str(moe.get("renorm_strategy", "")),
                use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", False)),
                experts_fake_quant=moe.get("experts_fake_quant"),
                expert_latent_dim=moe.get("expert_latent_dim"),
            ),
            quantization=d.get("quantization") or {},
            converted=d.get("converted") or {},
        )

    @classmethod
    def from_params_file(cls, path: str | Path) -> NemoChonkArgs:
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---- architecture facts --------------------------------------------
    @property
    def is_mqa(self) -> bool:
        return self.n_kv_heads == 1

    @property
    def kv_repeat(self) -> int:
        return self.n_heads // self.n_kv_heads if self.n_kv_heads else 0

    @property
    def is_nope(self) -> bool:
        return self.nope == "nope"

    def layer_kinds(self) -> dict[int, str]:
        return {i: LAYER_KIND[c] for i, c in enumerate(self.hybrid_layer_pattern)}

    def present_layers(self) -> tuple[int, ...]:
        return tuple(i for i, k in self.layer_kinds().items() if k != "absent")

    def dsa_layers(self) -> tuple[int, ...]:
        return tuple(i for i, k in self.layer_kinds().items() if k == "dsa")

    def validate(self) -> None:
        if len(self.hybrid_layer_pattern) != self.n_layers:
            raise ValueError(
                f"hybrid_layer_pattern has {len(self.hybrid_layer_pattern)} slots, "
                f"n_layers is {self.n_layers}")
        if self.dsa.sharing and len(self.dsa.sharing) != self.n_layers:
            raise ValueError(
                f"dsa.sharing has {len(self.dsa.sharing)} slots, "
                f"n_layers is {self.n_layers}")
        star = tuple(i for i, c in enumerate(self.hybrid_layer_pattern) if c == "*")
        if self.dsa.sharing and star != self.dsa.full_layers:
            raise ValueError(
                f"dsa full-sharing layers {self.dsa.full_layers} do not match the "
                f"pattern's '*' slots {star}")
        if not self.n_kv_heads or self.n_heads % self.n_kv_heads:
            raise ValueError(
                f"n_heads {self.n_heads} not divisible by n_kv_heads {self.n_kv_heads}")
        if self.layer_naming_convention != "megatron":
            raise NotImplementedError(
                f"tensor-name contract is only verified for megatron naming, "
                f"got {self.layer_naming_convention!r}")
        if self.moe.num_experts_per_tok > self.moe.num_experts:
            raise ValueError("num_experts_per_tok exceeds num_experts")

    # ---- checkpoint contract -------------------------------------------
    def expected_tensor_names(self, layer: int, *, has_moe: bool) -> tuple[str, ...]:
        """Names the released megatron checkpoint carries for one layer.

        ``has_moe`` is not derivable from params.json - the pattern marks layer
        *kind* only - so callers pass it (see ``moe_layers_from_weight_names``).
        """
        kind = self.layer_kinds().get(layer)
        if kind is None or kind == "absent":
            raise ValueError(f"layer {layer} has no tensors (pattern slot absent)")
        if kind == "dense":
            rel: tuple[str, ...] = DENSE_TENSORS
        elif kind == "gdp":
            rel = GDP_TENSORS + (MOE_TENSORS if has_moe else ())
        else:  # dsa
            rel = DSA_TENSORS + (MOE_TENSORS if has_moe else ())
        experts: tuple[str, ...] = ()
        if has_moe:
            experts = tuple(
                f"experts.{e}.w{w}.{s}"
                for e in range(self.moe.num_experts)
                for w in (1, 2)
                for s in ("weight", "weight_scale"))
        return tuple(f"layers.{layer}.{r}" for r in (*rel, *experts))

    def mxfp4_readiness(self) -> dict[str, Any]:
        """What the config promises about MXFP4 routed experts."""
        q = self.quantization
        routed = self.moe.experts_fake_quant == "mxfp4"
        packed = bool(self.converted.get("PackMxfp4RoutedExperts"))
        return {
            "routed_experts_mxfp4": routed,
            "packed_experts": packed,
            "expert_scales": "ue8m0" if q.get("use_ue8m0_for_qscales") else "fp32",
            "block_size_in": q.get("block_size_in"),
            "indexer_fp8": self.dsa.fp8_indexer,
            "kv_cache_fp8": self.dsa.fp8_kv_cache,
            "ready": routed and packed,
        }


def moe_layers_from_weight_names(names: Iterable[str]) -> tuple[int, ...]:
    """Layer indices that carry routed-expert tensors, from a weight-name map."""
    layers = set()
    for n in names:
        if ".experts." not in n or not n.startswith("layers."):
            continue
        head = n.split(".", 2)[1]
        if head.isdigit():
            layers.add(int(head))
    return tuple(sorted(layers))


# ---- attention primitives ------------------------------------------------

def mqa_broadcast(kv: mx.array, n_heads: int) -> mx.array:
    """Repeat the single KV head across query heads (MQA, n_kv_heads == 1)."""
    _require_mlx()
    if kv.shape[-3] != 1:
        raise ValueError(f"expected a single KV head, got {kv.shape[-3]}")
    return mx.repeat(kv, n_heads, axis=-3)


def nope_rotary(x: mx.array, args: NemoChonkArgs) -> mx.array:
    """NoPE: this architecture applies no rotary embedding, so x is returned."""
    _require_mlx()
    if not args.is_nope:
        raise NotImplementedError("rotary is not part of the NemoChonk config")
    return x


def dsa_topk_indices(scores: mx.array, topk: int) -> mx.array:
    """Per-query top-k key indices from (..., n_q, n_k) scores."""
    _require_mlx()
    k = min(topk, scores.shape[-1])
    return mx.argpartition(-scores, kth=k - 1, axis=-1)[..., :k]


def dsa_sparse_attention(q: mx.array, k: mx.array, v: mx.array, topk: int,
                         *, scale: float | None = None) -> mx.array:
    """Mass-preserving sparse attention: softmax over the selected keys only.

    q (..., n_q, d), k/v (..., n_k, d) -> (..., n_q, d). The dropped keys
    contribute nothing, so the selected weights still sum to 1.
    """
    _require_mlx()
    sc = q.shape[-1] ** -0.5 if scale is None else scale
    scores = (q * sc) @ mx.swapaxes(k, -1, -2)
    idx = dsa_topk_indices(scores, topk)
    sel = mx.take_along_axis(scores, idx, axis=-1)
    w = mx.softmax(sel.astype(mx.float32), axis=-1)
    vs = mx.take(v, idx, axis=-2)
    return (w[..., None] * vs).sum(axis=-2)


def dsa_indexer_scores(q_idx: mx.array, k_idx: mx.array,
                       args: NemoChonkArgs) -> mx.array:
    """Indexer scores are position-free: rope_head_dim is 0 (match_nope)."""
    _require_mlx()
    if args.dsa.rope_head_dim != 0:
        raise ValueError(
            f"indexer carries rope_head_dim={args.dsa.rope_head_dim}; "
            "the position-free path does not apply")
    return (q_idx * args.dsa.head_dim ** -0.5) @ mx.swapaxes(k_idx, -1, -2)
