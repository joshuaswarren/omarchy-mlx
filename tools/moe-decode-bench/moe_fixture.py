#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Sparse MoE fixture for the live decode benchmark.

A tiny decoder-only language model whose feed-forward blocks are sparse
mixture-of-experts: ``experts`` routed experts (32 by default), ``top_k``
per token (4), run through ``mlx_lm.models.switch_layers.SwitchGLU``
(``mx.gather_mm`` with per-token expert indices) - the same code path the
served MoE checkpoints take. Weights are seeded random, so the fixture is
a stand-in for a real checkpoint: it exercises the decode machinery (KV
cache, routing, expert gather, sampling) on the accelerator with no
download.

The tokenizer is byte-level (one id per byte plus four special ids), so
any UTF-8 text encodes and the chat template needs no Jinja. ``mlx`` and
``mlx_lm`` are imported lazily: this module imports clean on a machine
with neither, which is what the offline self-test and unit tests do.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from collections.abc import Sequence
from typing import Any, Optional

TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
UNK_ID = 259
BYTE_VOCAB = 256
VOCAB_SIZE = BYTE_VOCAB + 4  # bytes + bos/eos/pad/unk


@dataclass(frozen=True)
class FixtureConfig:
    """Shape of the synthetic sparse-MoE model.

    ``experts`` and ``top_k`` define the sparse block; the rest define the
    smallest transformer around it that still runs the production decode
    path (RoPE attention with a KV cache, RMSNorm pre-norm, tied-free
    lm_head).
    """

    experts: int = 32
    top_k: int = 4
    layers: int = 2
    dim: int = 128
    heads: int = 4
    kv_heads: int = 2
    ffn: int = 256
    seed: int = 0
    vocab: int = VOCAB_SIZE
    rope_theta: float = 10000.0

    def validate(self) -> None:
        """Refuse shapes that cannot build (fail closed, by name)."""
        for name in ("experts", "top_k", "layers", "dim", "heads", "kv_heads",
                     "ffn", "vocab"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(f"FixtureConfig.{name} must be a positive int, got {v!r}")
        if self.seed < 0 or isinstance(self.seed, bool):
            raise ValueError(f"FixtureConfig.seed must be >= 0, got {self.seed!r}")
        if self.top_k > self.experts:
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed experts ({self.experts})")
        if self.dim % self.heads:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by heads ({self.heads})")
        if self.heads % self.kv_heads:
            raise ValueError(
                f"heads ({self.heads}) must be divisible by kv_heads ({self.kv_heads})")
        if self.dim % self.kv_heads:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by kv_heads ({self.kv_heads})")
        if self.vocab < VOCAB_SIZE:
            raise ValueError(
                f"vocab ({self.vocab}) must be at least VOCAB_SIZE ({VOCAB_SIZE})")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def n_params(self) -> int:
        """Parameter count of the built model (dense-equivalent)."""
        d, f, e, n = self.dim, self.ffn, self.experts, self.layers
        attn = 2 * d * d + 2 * d * (self.dim // self.heads * self.kv_heads)
        experts = e * 3 * d * f
        gate = d * e
        norms = 4 * d
        return self.vocab * d + n * (attn + experts + gate + norms) + d + d * self.vocab


class ByteTokenizer:
    """Byte-level tokenizer with a fixed chat template.

    ``encode`` is UTF-8 bytes; ``decode`` is the inverse with replacement
    for partial multi-byte sequences (a streaming decoder sees those).
    ``apply_chat_template`` renders system/user/tool messages and the
    offered tools as plain text the scripted tool-call leg can prompt.
    """

    vocab_size = VOCAB_SIZE
    bos_token_id = BOS_ID
    eos_token_id = EOS_ID
    pad_token_id = PAD_ID

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        return ([BOS_ID] + ids) if add_special_tokens else ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(int(i) for i in ids if 0 <= int(i) < BYTE_VOCAB) \
            if skip_special_tokens else bytes(int(i) & 0xFF for i in ids)
        return raw.decode("utf-8", errors="replace")

    @staticmethod
    def render_tools(tools: Sequence[dict[str, Any]]) -> str:
        lines = []
        for t in tools:
            fn = t.get("function", t)
            lines.append(json.dumps({"name": fn.get("name"),
                                     "description": fn.get("description", ""),
                                     "parameters": fn.get("parameters", {})},
                                    sort_keys=True))
        return "\n".join(lines)

    def apply_chat_template(self, messages: Sequence[dict[str, Any]],
                            tools: Optional[Sequence[dict[str, Any]]] = None,
                            add_generation_prompt: bool = True,
                            **_: Any) -> str:
        out: list[str] = []
        system = [m for m in messages if m.get("role") == "system"]
        sys_text = "\n".join(str(m.get("content", "")) for m in system)
        if tools:
            sys_text = (sys_text + "\n\n" if sys_text else "") + \
                "Available tools:\n" + self.render_tools(tools)
        if sys_text:
            out.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")
        for m in messages:
            if m.get("role") == "system":
                continue
            role = m.get("role", "user")
            content = m.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, sort_keys=True)
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)


def tool_call_text(name: str, arguments: dict[str, Any]) -> str:
    """Hermes/Qwen-style tool-call body the scripted leg emits."""
    body = json.dumps({"name": name, "arguments": arguments}, sort_keys=True)
    return f"{TOOL_CALL_START}\n{body}\n{TOOL_CALL_END}"


# ---------------------------------------------------------------------------
# Tool-call validation (pure Python; mirrors the production parser contract)
# ---------------------------------------------------------------------------

def parse_tool_call(text: str) -> Optional[dict[str, Any]]:
    """Extract exactly one ``<tool_call>`` JSON body from ``text``.

    Returns the parsed dict or ``None`` when the text has zero or more
    than one complete tool-call block, or the body is not a JSON object.
    """
    starts = text.count(TOOL_CALL_START)
    ends = text.count(TOOL_CALL_END)
    if starts != 1 or ends != 1:
        return None
    i = text.index(TOOL_CALL_START) + len(TOOL_CALL_START)
    j = text.index(TOOL_CALL_END)
    if j < i:
        return None
    body = text[i:j].strip()
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _check_type(value: Any, typ: str) -> bool:
    if typ == "string":
        return isinstance(value, str)
    if typ in ("integer",):
        return isinstance(value, int) and not isinstance(value, bool)
    if typ in ("number",):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if typ == "boolean":
        return isinstance(value, bool)
    if typ == "array":
        return isinstance(value, list)
    if typ == "object":
        return isinstance(value, dict)
    if typ == "null":
        return value is None
    return True  # unknown type keyword: accept


def validate_tool_call(parsed: Any, tools: Sequence[dict[str, Any]]) -> list[str]:
    """Return the list of violations (empty list = pass).

    A call passes when its name is one of the offered tools, ``arguments``
    is an object, every ``required`` property is present, each present
    property matches its declared ``type`` and ``enum``, and no undeclared
    property is sent (additionalProperties is false by default here).
    """
    if not isinstance(parsed, dict):
        return ["not an object"]
    errors: list[str] = []
    if "name" not in parsed or not isinstance(parsed["name"], str):
        errors.append("missing name")
    args = parsed.get("arguments", None)
    if not isinstance(args, dict):
        errors.append("arguments is not an object")
        args = {}
    offered = {}
    for t in tools:
        fn = t.get("function", t)
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            offered[fn["name"]] = fn.get("parameters") or {}
    name = parsed.get("name")
    if isinstance(name, str) and name not in offered:
        errors.append(f"unknown tool {name!r}")
        return errors
    schema = offered.get(name, {}) if isinstance(name, str) else {}
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    required = schema.get("required", []) if isinstance(schema, dict) else []
    for req in required or []:
        if req not in args:
            errors.append(f"missing required argument {req!r}")
    for key, value in args.items():
        if key not in props:
            errors.append(f"undeclared argument {key!r}")
            continue
        spec = props[key] or {}
        typ = spec.get("type")
        if typ and not _check_type(value, typ):
            errors.append(f"argument {key!r} expected {typ}, got {type(value).__name__}")
        enum = spec.get("enum")
        if isinstance(enum, list) and value not in enum:
            errors.append(f"argument {key!r} not in enum")
    return errors


# ---------------------------------------------------------------------------
# Tool cases: the scripted tool-call leg runs each as a live decode
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCase:
    """One tool-call prompt: offered tools, user turn, expected call."""
    name: str
    arguments: dict[str, Any]
    tools: list[dict[str, Any]] = field(default_factory=list)
    user_text: str = ""


def default_tool_cases() -> list[ToolCase]:
    """Four cases covering required args, typed args, enums, and nesting."""
    weather = {"type": "function", "name": "get_weather",
               "description": "Current weather for a city.",
               "parameters": {"type": "object", "properties": {
                   "city": {"type": "string"},
                   "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city", "units"]}}
    timer = {"type": "function", "name": "set_timer",
             "description": "Start a timer.",
             "parameters": {"type": "object", "properties": {
                 "seconds": {"type": "integer"},
                 "label": {"type": "string"}},
                 "required": ["seconds"]}}
    search = {"type": "function", "name": "search_documents",
              "description": "Search documents with a filter.",
              "parameters": {"type": "object", "properties": {
                  "query": {"type": "string"},
                  "max_results": {"type": "integer"},
                  "tags": {"type": "array", "items": {"type": "string"}},
                  "strict": {"type": "boolean"}},
                  "required": ["query", "max_results"]}}
    return [
        ToolCase("get_weather", {"city": "Paris", "units": "celsius"},
                 [weather, timer, search], "What is the weather in Paris in celsius?"),
        ToolCase("set_timer", {"seconds": 90, "label": "tea"},
                 [weather, timer, search], "Set a 90 second timer called tea."),
        ToolCase("search_documents", {"query": "moe routing", "max_results": 5,
                                      "tags": ["mlx", "bench"], "strict": True},
                 [weather, timer, search], "Find up to 5 documents about moe routing."),
        ToolCase("get_weather", {"city": "Reykjavík", "units": "fahrenheit"},
                 [weather, timer, search], "Weather in Reykjavík in fahrenheit?"),
    ]


# ---------------------------------------------------------------------------
# Model construction (lazy mlx / mlx_lm imports)
# ---------------------------------------------------------------------------

def build_model(cfg: FixtureConfig):
    """Build the seeded sparse-MoE model. Imports mlx and mlx_lm here."""
    cfg.validate()
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.models.switch_layers import SwitchGLU

    mx.random.seed(cfg.seed)

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = cfg.heads
            self.n_kv_heads = cfg.kv_heads
            self.head_dim = cfg.head_dim
            self.scale = self.head_dim ** -0.5
            self.q_proj = nn.Linear(cfg.dim, cfg.heads * cfg.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, bias=False)
            self.o_proj = nn.Linear(cfg.heads * cfg.head_dim, cfg.dim, bias=False)
            self.rope = nn.RoPE(self.head_dim, traditional=True, base=cfg.rope_theta)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            q = self.q_proj(x).reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            if cache is not None:
                q = self.rope(q, offset=cache.offset)
                k = self.rope(k, offset=cache.offset)
                k, v = cache.update_and_fetch(k, v)
            else:
                q = self.rope(q)
                k = self.rope(k)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class SparseMoeBlock(nn.Module):
        """Top-k routed experts through the production SwitchGLU path."""

        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(cfg.dim, cfg.experts, bias=False)
            self.switch_mlp = SwitchGLU(cfg.dim, cfg.ffn, cfg.experts)
            self.top_k = cfg.top_k

        def __call__(self, x):
            gates = self.gate(x)
            k = self.top_k
            inds = mx.stop_gradient(
                mx.argpartition(-gates, kth=k - 1, axis=-1)[..., :k])
            scores = mx.softmax(mx.take_along_axis(gates, inds, axis=-1),
                                axis=-1, precise=True)
            y = self.switch_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.block_sparse_moe = SparseMoeBlock()
            self.input_layernorm = nn.RMSNorm(cfg.dim, eps=1e-5)
            self.post_attention_layernorm = nn.RMSNorm(cfg.dim, eps=1e-5)

        def __call__(self, x, mask, cache):
            h = x + self.self_attn(self.input_layernorm(x), mask=mask,
                                   cache=cache[0] if isinstance(cache, list) else None)
            return h + self.block_sparse_moe(self.post_attention_layernorm(h))

    class SparseMoEModel(nn.Module):
        """mlx_lm-compatible: ``__call__([B, T]) -> logits [B, T, V]``."""

        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(cfg.vocab, cfg.dim)
            self.layers = [Layer() for _ in range(cfg.layers)]
            self.norm = nn.RMSNorm(cfg.dim, eps=1e-5)
            self.lm_head = nn.Linear(cfg.dim, cfg.vocab, bias=False)

        def make_prompt_cache(self):
            from mlx_lm.models.cache import KVCache
            return [KVCache() for _ in self.layers]

        def __call__(self, inputs, cache=None, **_):
            h = self.embed_tokens(inputs)
            L = h.shape[1]
            mask = "causal" if L > 1 else None
            for i, layer in enumerate(self.layers):
                h = layer(h, mask, None if cache is None else [cache[i]])
            return self.lm_head(self.norm(h))

    model = SparseMoEModel()
    mx.random.seed(cfg.seed)
    return model


def scripted_logits_processor(script: Sequence[int], prompt_len: int,
                              vocab: int = VOCAB_SIZE, bias: float = 1e4):
    """A ``generate_step`` logits processor that pins the argmax to ``script``.

    ``generate_step`` calls its logits processors once per generated token
    with ``(tokens, logits)``, where ``tokens`` is the last prompt token
    followed by the tokens generated so far (the prefill loop consumes
    the rest of the prompt first). The processor therefore counts its own
    calls: call ``n`` selects ``script[n]``. While ``n`` is inside
    ``script`` the scripted id gets ``+bias``; past the end the logits
    pass through untouched. ``prompt_len`` is kept in the signature for
    callers that record it. The full MoE forward still runs for every
    step; only the selection is constrained.
    """
    import mlx.core as mx

    table = mx.zeros((len(script), vocab))
    if len(script):
        table[mx.arange(len(script)), mx.array(list(script), dtype=mx.int32)] = bias
    script_len = len(script)
    pos = -1

    def _processor(tokens, logits):
        nonlocal pos
        pos += 1
        if 0 <= pos < script_len:
            return logits + table[pos]
        return logits

    return _processor


def fixture_identity(cfg: FixtureConfig) -> dict[str, Any]:
    """Public description of the fixture recorded in the receipt."""
    cfg.validate()
    return {"kind": "sparse-moe-fixture", **cfg.as_dict(),
            "n_params": cfg.n_params, "tokenizer": "byte-level",
            "attention": "rope-gqa-kv-cache", "experts_impl": "mlx_lm SwitchGLU/gather_mm"}
