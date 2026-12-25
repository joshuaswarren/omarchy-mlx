"""Hy4.1-Flash (tencent/Hy4.1-flash, ``model_type: hy_v4_flash``) architecture support.

Config-only: the DFly2.1 ``config.json`` contract — the nested ``text_config``
parse and validation, the ``deepseek_sparse_attention``/``sliding_attention``
and dense/sparse layer tables, gated-MLA head geometry, the compressed-indexer
contract, 4-stream iHC metadata, the LatentMoE router contract, the DFly2.1
draft metadata, and the Engram table spec (layers 2/12/22/32) that feeds
``overlay/mlx/backend/omarchy/engram_hash.h``'s ``EngramHashSpec::init``.

Nothing here reads weights. The tensor-name contract was derived from the
released checkpoint's TensorFold family check
(tensorfold-atc ``zig/src/families/hy4_flash/weights.zig``, name map only),
and the validation rules from ``zig/src/families/hy4_flash/config.zig``
re-scoped to the released ``tencent/Hy4.1-flash`` config.json.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

DEEPSEEK_SPARSE_ATTENTION = "deepseek_sparse_attention"
SLIDING_ATTENTION = "sliding_attention"
ATTENTION_KINDS = (DEEPSEEK_SPARSE_ATTENTION, SLIDING_ATTENTION)
DENSE_MLP = "dense"
SPARSE_MLP = "sparse"
MLP_KINDS = (DENSE_MLP, SPARSE_MLP)

MODEL_TYPE = "hy_v4_flash"
TEXT_ARCHITECTURE = "HYV4FlashForCausalLM"

# EngramHashSpec::init derives layer_seed as ple_seed + 10007 * layer_index and
# head_vocab_sizes as the nth_prime_after chain starting at
# ngram_vocab_size_base - 1, skipping layer_index * ngram_heads primes. Hy4's
# checkpoint ships the same chain verbatim as engram_layer_head_vocab_sizes:
# each engram layer consumes (max_ngram_size - 1) * n_head_per_ngram
# consecutive primes, orders first then heads, layers in engram_layer_ids
# order. layer_index there is the engram-layer ordinal (0..3), NOT the
# one-based transformer layer id.
PLE_LAYER_PRIME = 10007


def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v == 2:
        return True
    if v % 2 == 0:
        return False
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def _int(d: Mapping[str, Any], key: str, default: int | None = None) -> int:
    v = d.get(key, default)
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError(f"hy_v4_flash: {key} must be an integer, got {v!r}")
    return v


def _float(d: Mapping[str, Any], key: str, default: float | None = None) -> float:
    v = d.get(key, default)
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        raise ValueError(f"hy_v4_flash: {key} must be a number, got {v!r}")
    try:
        return float(v)
    except OverflowError:
        # a JSON whole number has no size limit: past the float range float()
        # raises OverflowError, which is not this module's named refusal
        raise ValueError(f"hy_v4_flash: {key} must be a number, got {v!r}") from None


def _bool(d: Mapping[str, Any], key: str, default: bool | None = None) -> bool:
    v = d.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"hy_v4_flash: {key} must be true or false, got {v!r}")
    return v


def _str(d: Mapping[str, Any], key: str, default: str | None = None) -> str:
    v = d.get(key, default)
    if not isinstance(v, str):
        raise ValueError(f"hy_v4_flash: {key} must be a string, got {v!r}")
    return v


def _int_list(d: Mapping[str, Any], key: str) -> tuple[int, ...]:
    v = d.get(key)
    if not isinstance(v, list) or any(not isinstance(i, int) or isinstance(i, bool) for i in v):
        raise ValueError(f"hy_v4_flash: {key} must be a list of integers")
    return tuple(v)


def _str_list(d: Mapping[str, Any], key: str) -> tuple[str, ...]:
    v = d.get(key)
    if not isinstance(v, list) or any(not isinstance(i, str) for i in v):
        raise ValueError(f"hy_v4_flash: {key} must be a list of strings")
    return tuple(v)


@dataclass(frozen=True)
class RopeParameters:
    rope_theta: float
    rope_type: str
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], which: str) -> "RopeParameters":
        v = d.get("rope_parameters", {}).get(which)
        if not isinstance(v, Mapping):
            raise ValueError(f"hy_v4_flash: rope_parameters.{which} missing")
        section = v.get("mrope_section")
        if not (isinstance(section, list) and len(section) == 3
                and all(isinstance(i, int) for i in section)):
            raise ValueError(f"hy_v4_flash: rope_parameters.{which}.mrope_section must be 3 ints")
        return cls(
            rope_theta=_float(v, "rope_theta"),
            rope_type=_str(v, "rope_type"),
            mrope_section=tuple(section),
            mrope_interleaved=_bool(v, "mrope_interleaved"),
        )


@dataclass(frozen=True)
class HeadShape:
    """Per-layer attention geometry (non_rotary = nope dims, rotary = rope dims)."""
    heads: int
    non_rotary: int
    rotary: int
    value: int

    @property
    def query_rows(self) -> int:
        return self.heads * (self.non_rotary + self.rotary)

    @property
    def kv_rows(self) -> int:
        return self.heads * (self.non_rotary + self.value)


@dataclass(frozen=True)
class EngramSpec:
    """One engram layer's EngramHashSpec::init arguments (engram_hash.h)."""
    vocab_size: int
    ngram_size: int
    ngram_heads: int
    heads_per_ngram: int
    ple_seed: int
    layer_index: int  # engram-layer ordinal, not the transformer layer id
    ngram_vocab_size_base: int


@dataclass(frozen=True)
class Hy4TextConfig:
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    q_lora_rank: int
    kv_lora_rank: int
    num_attention_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    swa_num_attention_heads: int
    swa_qk_nope_head_dim: int
    swa_qk_rope_head_dim: int
    swa_v_head_dim: int
    sliding_window: int
    compressed_indexer_compress_ratio: int
    compressed_indexer_num_attention_heads: int
    compressed_indexer_head_dim: int
    compressed_indexer_group_topk: int
    compressed_indexer_candidate_topk: int
    n_routed_experts: int
    num_experts_per_tok: int
    n_shared_experts: int
    first_k_dense_replace: int
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    moe_router_use_sigmoid: bool
    moe_router_enable_expert_bias: bool
    swiglu_limit: float
    routed_scaling_factor: float
    gated_mla: bool
    gating_type: str
    enable_ihc: bool
    hc_mult: int
    hc_eps: float
    hc_magnitude: float
    rms_norm_eps: float
    rope_parameters: Mapping[str, RopeParameters]
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    indexer_types: tuple[str, ...]
    engram_layer_ids: tuple[int, ...]
    engram_max_ngram_size: int
    engram_n_head_per_ngram: int
    engram_n_embed_per_ngram: int
    engram_pad_id: int
    engram_seed: int
    engram_vocab_size: tuple[int, ...]
    engram_fp8_embedding: bool
    engram_layer_head_vocab_sizes: Mapping[str, tuple[tuple[int, ...], ...]]
    pad_token_id: int
    eos_token_id: int
    bos_token_id: int
    learnable_sink: bool
    sandwich_norm: bool
    qk_norm: bool
    attention_bias: bool
    tie_word_embeddings: bool
    use_mla: bool
    use_dsa: bool
    use_compressed_indexer: bool

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Hy4TextConfig":
        if not isinstance(d, Mapping):
            raise ValueError("hy_v4_flash: text_config must be an object")
        vocab: dict[str, tuple[tuple[int, ...], ...]] = {}
        raw_vocab = d.get("engram_layer_head_vocab_sizes")
        if not isinstance(raw_vocab, Mapping):
            raise ValueError("hy_v4_flash: engram_layer_head_vocab_sizes must be an object")
        for layer_key, orders in raw_vocab.items():
            if not isinstance(orders, list):
                raise ValueError(f"hy_v4_flash: engram_layer_head_vocab_sizes[{layer_key!r}] must be a list")
            vocab[str(layer_key)] = tuple(
                tuple(int(p) for p in heads) for heads in orders)
        return cls(
            hidden_size=_int(d, "hidden_size"),
            intermediate_size=_int(d, "intermediate_size"),
            moe_intermediate_size=_int(d, "moe_intermediate_size"),
            routed_expert_hidden_size=_int(d, "routed_expert_hidden_size"),
            num_hidden_layers=_int(d, "num_hidden_layers"),
            vocab_size=_int(d, "vocab_size"),
            max_position_embeddings=_int(d, "max_position_embeddings"),
            q_lora_rank=_int(d, "q_lora_rank"),
            kv_lora_rank=_int(d, "kv_lora_rank"),
            num_attention_heads=_int(d, "num_attention_heads"),
            qk_nope_head_dim=_int(d, "qk_nope_head_dim"),
            qk_rope_head_dim=_int(d, "qk_rope_head_dim"),
            v_head_dim=_int(d, "v_head_dim"),
            swa_num_attention_heads=_int(d, "swa_num_attention_heads"),
            swa_qk_nope_head_dim=_int(d, "swa_qk_nope_head_dim"),
            swa_qk_rope_head_dim=_int(d, "swa_qk_rope_head_dim"),
            swa_v_head_dim=_int(d, "swa_v_head_dim"),
            sliding_window=_int(d, "sliding_window"),
            compressed_indexer_compress_ratio=_int(d, "compressed_indexer_compress_ratio"),
            compressed_indexer_num_attention_heads=_int(d, "compressed_indexer_num_attention_heads"),
            compressed_indexer_head_dim=_int(d, "compressed_indexer_head_dim"),
            compressed_indexer_group_topk=_int(d, "compressed_indexer_group_topk"),
            compressed_indexer_candidate_topk=_int(d, "compressed_indexer_candidate_topk"),
            n_routed_experts=_int(d, "n_routed_experts"),
            num_experts_per_tok=_int(d, "num_experts_per_tok"),
            n_shared_experts=_int(d, "n_shared_experts"),
            first_k_dense_replace=_int(d, "first_k_dense_replace"),
            n_group=_int(d, "n_group"),
            topk_group=_int(d, "topk_group"),
            norm_topk_prob=_bool(d, "norm_topk_prob"),
            moe_router_use_sigmoid=_bool(d, "moe_router_use_sigmoid"),
            moe_router_enable_expert_bias=_bool(d, "moe_router_enable_expert_bias"),
            swiglu_limit=_float(d, "swiglu_limit"),
            routed_scaling_factor=_float(d, "routed_scaling_factor"),
            gated_mla=_bool(d, "gated_mla"),
            gating_type=_str(d, "gating_type"),
            enable_ihc=_bool(d, "enable_ihc"),
            hc_mult=_int(d, "hc_mult"),
            hc_eps=_float(d, "hc_eps"),
            hc_magnitude=_float(d, "hc_magnitude"),
            rms_norm_eps=_float(d, "rms_norm_eps"),
            rope_parameters={
                SLIDING_ATTENTION: RopeParameters.from_dict(d, SLIDING_ATTENTION),
                DEEPSEEK_SPARSE_ATTENTION: RopeParameters.from_dict(d, DEEPSEEK_SPARSE_ATTENTION),
            },
            layer_types=_str_list(d, "layer_types"),
            mlp_layer_types=_str_list(d, "mlp_layer_types"),
            indexer_types=_str_list(d, "indexer_types"),
            engram_layer_ids=_int_list(d, "engram_layer_ids"),
            engram_max_ngram_size=_int(d, "engram_max_ngram_size"),
            engram_n_head_per_ngram=_int(d, "engram_n_head_per_ngram"),
            engram_n_embed_per_ngram=_int(d, "engram_n_embed_per_ngram"),
            engram_pad_id=_int(d, "engram_pad_id"),
            engram_seed=_int(d, "engram_seed"),
            engram_vocab_size=_int_list(d, "engram_vocab_size"),
            engram_fp8_embedding=_bool(d, "engram_fp8_embedding"),
            engram_layer_head_vocab_sizes=vocab,
            pad_token_id=_int(d, "pad_token_id"),
            eos_token_id=_int(d, "eos_token_id"),
            bos_token_id=_int(d, "bos_token_id"),
            learnable_sink=_bool(d, "learnable_sink"),
            sandwich_norm=_bool(d, "sandwich_norm"),
            qk_norm=_bool(d, "qk_norm"),
            attention_bias=_bool(d, "attention_bias"),
            tie_word_embeddings=_bool(d, "tie_word_embeddings"),
            use_mla=_bool(d, "use_mla"),
            use_dsa=_bool(d, "use_dsa"),
            use_compressed_indexer=_bool(d, "use_compressed_indexer"),
        )

    # ---- layer layout ----------------------------------------------------

    def head_shape(self, layer: int) -> HeadShape:
        kind = self.layer_types[layer]
        if kind == SLIDING_ATTENTION:
            return HeadShape(self.swa_num_attention_heads, self.swa_qk_nope_head_dim,
                             self.swa_qk_rope_head_dim, self.swa_v_head_dim)
        return HeadShape(self.num_attention_heads, self.qk_nope_head_dim,
                         self.qk_rope_head_dim, self.v_head_dim)

    def dsa_layers(self) -> tuple[int, ...]:
        """Zero-based indices of the deepseek_sparse_attention layers."""
        return tuple(i for i, k in enumerate(self.layer_types) if k == DEEPSEEK_SPARSE_ATTENTION)

    def dense_mlp_layers(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.mlp_layer_types) if k == DENSE_MLP)

    def is_engram_layer(self, layer: int) -> bool:
        """layer is a zero-based index; engram_layer_ids are one-based."""
        return (layer + 1) in self.engram_layer_ids

    # ---- engram spec (engram_hash.h EngramHashSpec::init contract) ---------

    def engram_ordinal(self, layer_id: int) -> int:
        """One-based layer id -> zero-based position in engram_layer_ids."""
        try:
            return self.engram_layer_ids.index(layer_id)
        except ValueError:
            raise ValueError(f"hy_v4_flash: layer {layer_id} is not an engram layer") from None

    def engram_spec(self, layer_id: int) -> EngramSpec:
        ngram_heads = (self.engram_max_ngram_size - 1) * self.engram_n_head_per_ngram
        return EngramSpec(
            vocab_size=self.vocab_size,
            ngram_size=self.engram_max_ngram_size,
            ngram_heads=ngram_heads,
            heads_per_ngram=self.engram_n_head_per_ngram,
            ple_seed=self.engram_seed,
            layer_index=self.engram_ordinal(layer_id),
            ngram_vocab_size_base=self.engram_vocab_size[0],
        )

    def expected_engram_head_vocab_sizes(self, layer_id: int) -> tuple[int, ...]:
        """The nth_prime_after chain EngramHashSpec::init produces for this layer."""
        spec = self.engram_spec(layer_id)
        p = spec.ngram_vocab_size_base - 1 if spec.ngram_vocab_size_base > 0 else 0
        skip = spec.layer_index * spec.ngram_heads
        if skip:
            p = nth_prime_after(p, skip)
        out = []
        for _ in range(spec.ngram_heads):
            p = nth_prime_after(p, 1)
            out.append(p)
        return tuple(out)

    def published_engram_head_vocab_sizes(self, layer_id: int) -> tuple[tuple[int, ...], ...]:
        key = str(layer_id)
        if key not in self.engram_layer_head_vocab_sizes:
            raise ValueError(f"hy_v4_flash: no published engram vocab table for layer {layer_id}")
        return self.engram_layer_head_vocab_sizes[key]

    def engram_rows(self, layer_id: int) -> int:
        """Total table rows (sum of per-head prime vocab sizes) for one engram layer."""
        return sum(sum(heads) for heads in self.published_engram_head_vocab_sizes(layer_id))

    def engram_head_width(self) -> int:
        return self.engram_n_embed_per_ngram // self.engram_n_head_per_ngram

    def validate_engram_vocab_tables(self) -> None:
        """The checkpoint's published per-head primes must equal the chain
        EngramHashSpec::init derives (engram_hash.h): (orders-1)*heads_per_ngram
        consecutive nth_prime_after values per layer, chained across
        engram_layer_ids order."""
        for layer_id in self.engram_layer_ids:
            published = self.published_engram_head_vocab_sizes(layer_id)
            if len(published) != self.engram_max_ngram_size - 1:
                raise ValueError(
                    f"hy_v4_flash: engram layer {layer_id} publishes {len(published)} "
                    f"orders, expected {self.engram_max_ngram_size - 1}")
            for heads in published:
                if len(heads) != self.engram_n_head_per_ngram:
                    raise ValueError(
                        f"hy_v4_flash: engram layer {layer_id} publishes "
                        f"{len(heads)} heads, expected {self.engram_n_head_per_ngram}")
                if any(not is_prime(p) for p in heads):
                    raise ValueError(
                        f"hy_v4_flash: engram layer {layer_id} publishes a non-prime head vocab")
            derived = self.expected_engram_head_vocab_sizes(layer_id)
            flat = tuple(p for heads in published for p in heads)
            if flat != derived:
                raise ValueError(
                    f"hy_v4_flash: engram layer {layer_id} published vocab table does "
                    f"not match the nth_prime_after chain (ordinal "
                    f"{self.engram_ordinal(layer_id)} from base "
                    f"{self.engram_vocab_size[0]})")


@dataclass(frozen=True)
class Hy4VisionConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    out_hidden_size: int
    patch_size: int
    spatial_merge_size: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Hy4VisionConfig":
        if not isinstance(d, Mapping):
            raise ValueError("hy_v4_flash: vision_config must be an object")
        return cls(
            hidden_size=_int(d, "hidden_size"),
            num_hidden_layers=_int(d, "num_hidden_layers"),
            num_attention_heads=_int(d, "num_attention_heads"),
            out_hidden_size=_int(d, "out_hidden_size"),
            patch_size=_int(d, "patch_size"),
            spatial_merge_size=_int(d, "spatial_merge_size"),
        )


@dataclass(frozen=True)
class Hy4DflyConfig:
    """DFly2.1 draft metadata (top-level dfly_* keys of the released config)."""
    num_hidden_layers: int
    block_size: int
    intermediate_size: int
    mlp_type: str
    target_index_topk: int
    target_index_layer: tuple[int, ...]
    target_kv_layers: tuple[int, ...]
    mask_token_id: int
    mtp_fusion: str
    use_mtp_fuse012: bool
    enable_ihc: bool
    enable_hidden_correction: bool
    hidden_correction_intermediate_size: int | None
    enable_logit_correction: bool
    logit_correction_rank: int | None
    logit_correction_intermediate_size: int | None
    logit_correction_num_slots: int | None
    enable_confidence_head: bool
    confidence_head_with_lc: bool
    enable_lm_head_fp32: bool
    has_own_lm_head: bool
    attn_causal: bool
    attn_post_proj_norm: bool
    sample_from_anchor: bool
    rms_norm_eps: float
    context_local_window: int | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Hy4DflyConfig":
        def opt_int(key: str) -> int | None:
            v = d.get(key)
            if v is None:
                return None
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"hy_v4_flash: {key} must be an integer or null, got {v!r}")
            return v
        return cls(
            num_hidden_layers=_int(d, "dfly_num_hidden_layers"),
            block_size=_int(d, "dfly_block_size"),
            intermediate_size=_int(d, "dfly_intermediate_size"),
            mlp_type=_str(d, "dfly_mlp_type"),
            target_index_topk=_int(d, "dfly_target_index_topk"),
            target_index_layer=_int_list(d, "dfly_target_index_layer"),
            target_kv_layers=_int_list(d, "dfly_target_kv_layers"),
            mask_token_id=_int(d, "dfly_mask_token_id"),
            mtp_fusion=_str(d, "dfly_mtp_fusion"),
            use_mtp_fuse012=_bool(d, "dfly_use_mtp_fuse012"),
            enable_ihc=_bool(d, "dfly_enable_ihc"),
            enable_hidden_correction=_bool(d, "dfly_enable_hidden_correction"),
            hidden_correction_intermediate_size=opt_int("dfly_hidden_correction_intermediate_size"),
            enable_logit_correction=_bool(d, "dfly_enable_logit_correction"),
            logit_correction_rank=opt_int("dfly_logit_correction_rank"),
            logit_correction_intermediate_size=opt_int("dfly_logit_correction_intermediate_size"),
            logit_correction_num_slots=opt_int("dfly_logit_correction_num_slots"),
            enable_confidence_head=_bool(d, "dfly_enable_confidence_head"),
            confidence_head_with_lc=_bool(d, "dfly_confidence_head_with_lc"),
            enable_lm_head_fp32=_bool(d, "dfly_enable_lm_head_fp32"),
            has_own_lm_head=_bool(d, "dfly_has_own_lm_head"),
            attn_causal=_bool(d, "dfly_attn_causal"),
            attn_post_proj_norm=_bool(d, "dfly_attn_post_proj_norm"),
            sample_from_anchor=_bool(d, "dfly_sample_from_anchor"),
            rms_norm_eps=_float(d, "dfly_rms_norm_eps"),
            context_local_window=opt_int("dfly_context_local_window"),
        )


@dataclass(frozen=True)
class Hy4FlashConfig:
    model_type: str
    architectures: tuple[str, ...]
    text_config: Hy4TextConfig
    vision_config: Hy4VisionConfig
    dfly: Hy4DflyConfig
    image_token_id: int
    video_token_id: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Hy4FlashConfig":
        if not isinstance(d, Mapping):
            raise ValueError("hy_v4_flash: config must be an object")
        return cls(
            model_type=_str(d, "model_type"),
            architectures=_str_list(d, "architectures"),
            text_config=Hy4TextConfig.from_dict(d.get("text_config")),
            vision_config=Hy4VisionConfig.from_dict(d.get("vision_config")),
            dfly=Hy4DflyConfig.from_dict(d),
            image_token_id=_int(d, "image_token_id"),
            video_token_id=_int(d, "video_token_id"),
        )

    @classmethod
    def from_config_file(cls, path: str | Path) -> "Hy4FlashConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---- validation -------------------------------------------------------

    def validate(self) -> None:
        if self.model_type != MODEL_TYPE:
            raise ValueError(f"hy_v4_flash: model_type {self.model_type!r} is not {MODEL_TYPE!r}")
        if TEXT_ARCHITECTURE not in self.architectures and \
                f"{TEXT_ARCHITECTURE[:-len('ForCausalLM')]}ForConditionalGeneration" not in self.architectures:
            raise ValueError(f"hy_v4_flash: architectures {self.architectures!r} name another family")
        t = self.text_config
        if (t.num_hidden_layers == 0 or t.hidden_size == 0 or t.vocab_size == 0 or
                len(t.layer_types) != t.num_hidden_layers or
                len(t.mlp_layer_types) != t.num_hidden_layers or
                len(t.indexer_types) != t.num_hidden_layers or
                t.q_lora_rank == 0 or t.kv_lora_rank == 0 or t.sliding_window == 0 or
                not t.enable_ihc or t.hc_mult == 0):
            raise ValueError("hy_v4_flash: bad trunk geometry")
        if any(k not in ATTENTION_KINDS for k in t.layer_types):
            raise ValueError("hy_v4_flash: unknown entry in layer_types")
        if any(k != "full" for k in t.indexer_types):
            raise ValueError("hy_v4_flash: indexer_types other than 'full' are not in the contract")
        if any(k not in MLP_KINDS for k in t.mlp_layer_types):
            raise ValueError("hy_v4_flash: unknown entry in mlp_layer_types")
        if (not t.use_mla or not t.use_dsa or not t.use_compressed_indexer or
                not t.gated_mla or t.gating_type != "elementwise" or
                not t.learnable_sink or not t.sandwich_norm or not t.qk_norm or
                t.attention_bias or t.tie_word_embeddings):
            raise ValueError("hy_v4_flash: the released flags do not hold")
        if t.num_experts_per_tok == 0 or t.num_experts_per_tok > t.n_routed_experts or \
                t.routed_expert_hidden_size == 0 or t.moe_intermediate_size == 0 or \
                t.n_group != 1 or t.topk_group != 1 or not t.norm_topk_prob or \
                not t.moe_router_use_sigmoid or not t.moe_router_enable_expert_bias or \
                not math.isfinite(t.swiglu_limit) or t.swiglu_limit <= 0 or \
                not math.isfinite(t.routed_scaling_factor) or t.routed_scaling_factor <= 0:
            raise ValueError("hy_v4_flash: bad expert geometry")
        if (t.compressed_indexer_compress_ratio == 0 or
                t.compressed_indexer_group_topk == 0 or
                t.compressed_indexer_head_dim == 0 or
                t.compressed_indexer_num_attention_heads == 0 or
                t.compressed_indexer_compress_ratio * t.compressed_indexer_group_topk
                != t.compressed_indexer_candidate_topk):
            raise ValueError("hy_v4_flash: bad sparse-indexer geometry")
        if t.first_k_dense_replace > t.num_hidden_layers or \
                any(k != DENSE_MLP for k in t.mlp_layer_types[:t.first_k_dense_replace]) or \
                any(k != SPARSE_MLP for k in t.mlp_layer_types[t.first_k_dense_replace:]):
            raise ValueError("hy_v4_flash: mlp_layer_types disagree with first_k_dense_replace")
        if (t.engram_max_ngram_size < 2 or t.engram_n_head_per_ngram == 0 or
                t.engram_n_embed_per_ngram == 0 or
                t.engram_n_embed_per_ngram % t.engram_n_head_per_ngram != 0 or
                t.engram_pad_id >= t.vocab_size or len(t.engram_vocab_size) == 0):
            raise ValueError("hy_v4_flash: bad engram geometry")
        previous = 0
        for layer_id in t.engram_layer_ids:
            if layer_id <= previous or layer_id > t.num_hidden_layers:
                raise ValueError("hy_v4_flash: engram_layer_ids must increase, one-based")
            previous = layer_id
        t.validate_engram_vocab_tables()
        if self.vision_config.out_hidden_size != t.hidden_size:
            raise ValueError("hy_v4_flash: vision out_hidden_size != text hidden_size")
        d = self.dfly
        if (d.num_hidden_layers == 0 or
                len(d.target_kv_layers) != d.num_hidden_layers or
                len(d.target_index_layer) != d.num_hidden_layers or
                d.target_index_topk != t.compressed_indexer_candidate_topk or
                d.mask_token_id >= t.vocab_size or
                d.intermediate_size == 0):
            raise ValueError("hy_v4_flash: bad draft geometry")
        for index_layer, kv_layer in zip(d.target_index_layer, d.target_kv_layers):
            if index_layer >= t.num_hidden_layers or kv_layer >= t.num_hidden_layers:
                raise ValueError("hy_v4_flash: dfly target layer out of range")
            if t.layer_types[index_layer] != DEEPSEEK_SPARSE_ATTENTION:
                raise ValueError("hy_v4_flash: dfly index source is not a DSA layer")

    # ---- checkpoint tensor-name contract ---------------------------------

    def global_weight_names(self) -> tuple[str, ...]:
        return (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
            "model.hc_head.hc_head_fn",
            "model.hc_head.hc_head_base",
            "model.hc_head.hc_head_scale",
        )

    def layer_weight_names(self, layer: int) -> tuple[str, ...]:
        """Required names for one zero-based trunk layer (logical bf16/affine
        views; quant containers add .scales/.biases per the affine contract)."""
        t = self.text_config
        p = f"model.layers.{layer}."
        names = [
            p + "input_layernorm.weight",
            p + "post_attention_layernorm.weight",
            p + "self_attn.post_proj_norm.weight",
            p + "self_attn.q_a_layernorm.weight",
            p + "self_attn.kv_a_layernorm.weight",
            p + "self_attn.q_a_proj.weight",
            p + "self_attn.q_b_proj.weight",
            p + "self_attn.kv_a_proj_with_mqa.weight",
            p + "self_attn.kv_b_proj.weight",
            p + "self_attn.linear_gate.weight",
            p + "self_attn.o_proj.weight",
            p + "self_attn.learnable_sink_param",
        ]
        for hc in ("hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."):
            names += [p + hc + "hc_fn", p + hc + "hc_base", p + hc + "hc_scale"]
        if t.layer_types[layer] == DEEPSEEK_SPARSE_ATTENTION:
            base = p + "self_attn.compressed_indexer."
            names += [
                base + "token_key_projection.weight",
                base + "query_projection.weight",
                base + "head_weight_projection.weight",
                base + "key_value_projection.weight",
                base + "key_gate_projection.weight",
                base + "intra_group_ape",
                base + "key_norm.weight",
                base + "token_key_norm.weight",
            ]
        if t.mlp_layer_types[layer] == SPARSE_MLP:
            names += [
                p + "mlp.gate.weight",
                p + "mlp.gate.e_score_correction_bias",
                p + "mlp.routed_expert_down_proj.weight",
                p + "mlp.routed_expert_up_proj.weight",
                # The packed expert banks ship without the .weight suffix.
                p + "mlp.experts.gate_up_proj",
                p + "mlp.experts.down_proj",
                p + "mlp.shared_experts.gate_proj.weight",
                p + "mlp.shared_experts.up_proj.weight",
                p + "mlp.shared_experts.down_proj.weight",
                p + "mlp.combine_output_norm.weight",
            ]
        else:
            names += [
                p + "mlp.gate_proj.weight",
                p + "mlp.up_proj.weight",
                p + "mlp.down_proj.weight",
                p + "mlp.post_fc2_norm.weight",
            ]
        if t.is_engram_layer(layer):
            n_heads = (t.engram_max_ngram_size - 1) * t.engram_n_head_per_ngram
            names += [
                p + "engram_layer.multi_head_embedding.embedding.weight",
                p + "engram_layer.lookup_table",
                p + "engram_layer.value_proj.weight",
                p + "engram_layer.value_proj.bias",
                p + "engram_layer.unified_pre_gamma",
            ]
            names += [p + f"engram_layer.lookup_per_head_norms.{h}.weight"
                      for h in range(n_heads)]
            for stream in range(t.hc_mult):
                names += [
                    p + f"engram_layer.key_projs.{stream}.weight",
                    p + f"engram_layer.key_projs.{stream}.bias",
                    p + f"engram_layer.norm_key.{stream}.weight",
                    p + f"engram_layer.norm_query.{stream}.weight",
                    p + f"engram_layer.unified_per_hc_scales.{stream}",
                ]
        return tuple(names)

    def dfly_weight_names(self) -> tuple[str, ...]:
        root = "model.dfly_layers."
        names = [
            root + "final_norm.weight",
            root + "confidence_head.proj.weight",
            root + "confidence_head.proj.bias",
            root + "mtp_fusion.enorm.weight",
            root + "mtp_fusion.hnorm.weight",
            root + "mtp_fusion.gate",
            root + "mtp_fusion.gate1",
            root + "mtp_fusion.gate2",
            root + "mtp_fusion.eh_proj.weight",
        ]
        if self.dfly.enable_logit_correction:
            names += [
                root + "logit_correction.embed_norm.weight",
                root + "logit_correction.hidden_norm.weight",
                root + "logit_correction.gate_proj.weight",
                root + "logit_correction.up_proj.weight",
                root + "logit_correction.down_proj.weight",
                root + "logit_correction.out_proj.weight",
                root + "logit_correction.slot_scale",
            ]
        if self.dfly.enable_hidden_correction:
            names += [
                root + "hidden_correction.embed_norm.weight",
                root + "hidden_correction.hidden_norm.weight",
                root + "hidden_correction.gate_proj.weight",
                root + "hidden_correction.up_proj.weight",
                root + "hidden_correction.down_proj.weight",
            ]
        for i in range(self.dfly.num_hidden_layers):
            layer = f"{root}{i}."
            names += [
                layer + "input_layernorm.weight",
                layer + "post_attention_layernorm.weight",
                layer + "self_attn.post_proj_norm.weight",
                layer + "self_attn.q_a_layernorm.weight",
                layer + "self_attn.kv_a_layernorm.weight",
                layer + "self_attn.learnable_sink_param",
                layer + "self_attn.q_a_proj.weight",
                layer + "self_attn.q_b_proj.weight",
                layer + "self_attn.kv_a_proj_with_mqa.weight",
                layer + "self_attn.kv_b_proj.weight",
                layer + "self_attn.linear_gate.weight",
                layer + "self_attn.o_proj.weight",
                layer + "mlp.gate_proj.weight",
                layer + "mlp.up_proj.weight",
                layer + "mlp.down_proj.weight",
            ]
        return tuple(names)
