"""DSpark block-diffusion draft head (Amazon-FMR/Ergo-dspark) plus the
``stream_generate(draft_model=...)`` shim omarchy-cluster's rank.py needs.

Semantics ported from the released reference implementation
(``dflash.py``/``dspark.py``/``markov_head.py``, SpecForge/DeepSpec lineage):
an ``[anchor | MASK x (block_size-1)]`` noise block attends bidirectionally
over fused target-hidden context K/V, and the "vanilla" markov head adds a
learned bigram bias conditioned on the previous (in-block teacher-forced)
token. Proposals are served to the stock mlx_lm speculative path as peaked
logits, so every emitted token stays target-verified.

Bookkeeping: the shim reconstructs the accept count from the target's own
normed hidden states (``argmax(lm_head(out))`` equals greedy acceptance).
That is exact under greedy sampling — and this mlx_lm's speculative loop
accepts only on exact token match anyway — and degrades gracefully (lower
acceptance, never wrong output) for samplers that stray from argmax.
"""

import json
import os
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn


@dataclass
class DSparkArgs:
    hidden_size: int = 8192
    num_hidden_layers: int = 5
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 16384
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "vanilla"
    target_layer_ids: List[int] = field(default_factory=lambda: [1, 16, 31, 46, 61])
    mask_token_id: int = 4
    vocab_size: int = 262144
    sliding_window_size: int = 32768
    attention_bias: bool = False
    enable_confidence_head: bool = True
    confidence_head_with_markov: bool = True

    @classmethod
    def from_dict(cls, cfg):
        def pick(key, default=None):
            if key in cfg:
                return cfg[key]
            for sub in ("dflash_config", "dspark_config", "mtp_config"):
                sub_cfg = cfg.get(sub) or {}
                if key in sub_cfg:
                    return sub_cfg[key]
            return default

        rope = cfg.get("rope_parameters") or {}
        return cls(
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
            intermediate_size=cfg["intermediate_size"],
            rms_norm_eps=cfg.get("rms_norm_eps", 1e-5),
            rope_theta=rope.get("rope_theta", cfg.get("rope_theta", 1e4)),
            block_size=int(pick("block_size", 8)),
            markov_rank=int(pick("markov_rank", 0)),
            markov_head_type=pick("markov_head_type", "vanilla"),
            target_layer_ids=[int(i) for i in pick("target_layer_ids", [])],
            mask_token_id=int(pick("mask_token_id", 0)),
            vocab_size=cfg.get("vocab_size", cfg.get("draft_vocab_size", 0)),
            sliding_window_size=int(cfg.get("sliding_window", pick("sliding_window", 0) or 0)),
            attention_bias=cfg.get("attention_bias", False),
            enable_confidence_head=bool(pick("enable_confidence_head", True)),
            confidence_head_with_markov=bool(pick("confidence_head_with_markov", True)),
        )


class DSparkAttention(nn.Module):
    """Qwen3-style GQA attention whose K/V is ``cat(context_kv, block_kv)``.

    Context K/V rows (projected fused target-hidden taps) are appended by
    ``observe`` at their absolute rope positions and kept per layer; block
    rows are re-projected every draft call and never cached.
    """

    def __init__(self, args: DSparkArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(args.hidden_size, self.n_heads * self.head_dim, bias=args.attention_bias)
        self.k_proj = nn.Linear(args.hidden_size, self.n_kv * self.head_dim, bias=args.attention_bias)
        self.v_proj = nn.Linear(args.hidden_size, self.n_kv * self.head_dim, bias=args.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, args.hidden_size, bias=args.attention_bias)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=args.rope_theta)
        self._ck = None
        self._cv = None

    def observe(self, ctx: mx.array, pos0: int):
        """Append ``ctx`` [rows, hidden] fused features as context K/V at positions pos0..pos0+rows-1."""
        rows = ctx.shape[0]
        k = self.k_norm(self.k_proj(ctx).reshape(rows, self.n_kv, self.head_dim)).transpose(1, 0, 2)[None]
        v = self.v_proj(ctx).reshape(rows, self.n_kv, self.head_dim).transpose(1, 0, 2)[None]
        k = self.rope(k.astype(mx.float32), offset=pos0).astype(v.dtype)
        if self._ck is None:
            self._ck, self._cv = k, v
        else:
            self._ck = mx.concatenate([self._ck, k], axis=2)
            self._cv = mx.concatenate([self._cv, v], axis=2)

    def block(self, x: mx.array, pos0: int) -> mx.array:
        """Bidirectional attention for the [anchor | MASK*] noise block: every block row attends all context + all block rows."""
        B = x.shape[1]
        q = self.q_norm(self.q_proj(x).reshape(1, B, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(1, B, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(1, B, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q.astype(mx.float32), offset=pos0).astype(x.dtype)
        k = self.rope(k.astype(mx.float32), offset=pos0).astype(x.dtype)
        if self._ck is not None:
            k = mx.concatenate([self._ck, k], axis=2)
            v = mx.concatenate([self._cv, v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(1, B, -1))


class DSparkMLP(nn.Module):
    def __init__(self, args: DSparkArgs):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DSparkDecoderLayer(nn.Module):
    def __init__(self, args: DSparkArgs):
        super().__init__()
        self.self_attn = DSparkAttention(args)
        self.mlp = DSparkMLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, pos0):
        x = x + self.self_attn.block(self.input_layernorm(x), pos0)
        return x + self.mlp(self.post_attention_layernorm(x))


class VanillaMarkov(nn.Module):
    """Learned bigram bias: ``markov_w2(markov_w1[prev])`` added to draft logits."""

    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)

    def bias(self, prev_id: int) -> mx.array:
        return self.markov_w2(self.markov_w1(mx.array([prev_id], dtype=mx.int32)))[0]


class _Confidence(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1, bias=True)


class DSparkDraft(nn.Module):
    """The released DSpark draft head: fused-tap context K/V, ``block_size``
    non-causal noise rows, tied target lm_head plus vanilla markov bias."""

    def __init__(self, args: DSparkArgs):
        super().__init__()
        self.args = args
        self.block_size = args.block_size
        self.mask_token_id = args.mask_token_id
        self.target_layer_ids = list(args.target_layer_ids)
        self.fc = nn.Linear(len(self.target_layer_ids) * args.hidden_size, args.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [DSparkDecoderLayer(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.markov_head = VanillaMarkov(args.vocab_size, args.markov_rank) if args.markov_rank > 0 else None
        if args.enable_confidence_head:
            in_dim = args.hidden_size + (args.markov_rank if args.confidence_head_with_markov else 0)
            self.confidence_head = _Confidence(in_dim)
        else:
            self.confidence_head = None
        self._target = None
        self._mask_row = None

    def attach(self, target):
        """Bind the target's embedding + lm_head; precompute the MASK row."""
        self._target = weakref.ref(target)
        emb = target.model.embed_tokens
        if hasattr(emb, "slices"):  # _ChunkedEmbedding
            idx = self.mask_token_id
            for s in emb.slices:
                if idx < s.shape[0]:
                    self._mask_row = s[idx]
                    break
                idx -= s.shape[0]
            if self._mask_row is None:
                raise ValueError("mask_token_id out of range for target embedding")
        elif hasattr(emb, "weight"):
            self._mask_row = emb.weight[self.mask_token_id]
        else:
            raise ValueError("DSpark head needs a real target embedding (pruned _NoEmbed cannot supply the MASK row)")

    def reset(self):
        for layer in self.layers:
            layer.self_attn._ck = None
            layer.self_attn._cv = None

    def observe(self, taps: mx.array, pos0: int):
        """Commit target-hidden taps [rows, len(target_layer_ids), hidden] into the context K/V ring."""
        rows = taps.shape[0]
        if rows == 0:
            return
        fused = self.hidden_norm(self.fc(taps.reshape(rows, -1)))
        for layer in self.layers:
            layer.self_attn.observe(fused, pos0)

    def draft(self, anchor_id: int, pos0: int) -> List[int]:
        """Run the noise block and return ``block_size`` greedy proposals."""
        noise = mx.concatenate(
            [
                self._target().model.embed_tokens(mx.array([anchor_id], dtype=mx.int32)),
                mx.broadcast_to(self._mask_row[None], (self.block_size - 1, self.args.hidden_size)),
            ],
            axis=0,
        )
        h = noise[None].astype(mx.bfloat16)
        for layer in self.layers:
            h = layer(h, pos0)
        hidden = self.norm(h)[0]
        lm_head = self._target().lm_head
        base = lm_head(hidden)
        prev = anchor_id
        proposals = []
        for i in range(self.block_size):
            logits = base[i]
            if self.markov_head is not None:
                logits = logits + self.markov_head.bias(prev)
            t = int(mx.argmax(logits))
            proposals.append(t)
            prev = t
        return proposals

    def confidence(self, hidden: mx.array, prev_ids: mx.array) -> Optional[mx.array]:
        """Per-position accept probability (diagnostics / adaptive block length)."""
        if self.confidence_head is None:
            return None
        inp = hidden
        if self.args.confidence_head_with_markov and self.markov_head is not None:
            inp = mx.concatenate([hidden, self.markov_head.markov_w1(prev_ids)], axis=-1)
        return mx.sigmoid(self.confidence_head.proj(inp))


class ErgoMTPDraft(nn.Module):
    """``draft_model`` shim for mlx_lm's ``speculative_generate_step``.

    Serves DSpark block proposals as peaked logits through the stock
    draft contract; the target-verified acceptance loop is unchanged.

    In a pipeline ring every rank runs ``speculative_generate_step`` in
    lockstep, so the shim attaches on every rank: rank 0 holds the head
    (``head`` is a ``DSparkDraft``) and computes proposals, then pushes
    them through one ``all_sum`` per block — follower ranks contribute
    zeros and receive the same padded block, so every rank queues the
    identical draft tokens for the verify batch. ``head`` is ``None``
    on followers.
    """

    is_dspark_mtp = True

    def __init__(self, head, target, args: DSparkArgs):
        super().__init__()
        self.head = head  # DSparkDraft on pipeline rank 0, None on followers
        self.args = args
        self._mtp_target = weakref.ref(target)
        self._inner = weakref.ref(target.model)
        self._pending = deque()
        self._served = []
        self._pos = 0
        self._anchor = None
        self._prefilled = False
        self.num_draft_tokens = args.block_size
        self._world = getattr(target.model, "pipeline_size", 1)
        emb = target.model.embed_tokens
        head_ok = not type(target.lm_head).__name__.startswith("_No")
        emb_ok = isinstance(emb, (nn.Embedding,)) or type(emb).__name__ == "_ChunkedEmbedding"
        self.supports_pipeline = (emb_ok and head_ok) if head is not None else True

    @property
    def layers(self):
        return []

    def make_cache(self):
        self._reset()
        return []

    def _reset(self):
        self._pending.clear()
        self._served = []
        self._pos = 0
        self._anchor = None
        self._prefilled = False
        if self.head is not None:
            self.head.reset()
        sink = getattr(self._inner(), "_mtp_capture", None)
        if sink is not None:
            del sink[:]

    def __call__(self, tokens, cache=None):
        if not self._pending:
            self._sync(tokens)
        if self._pending:
            tok = self._pending.popleft()
            self._served.append(tok)
        elif self._anchor is not None:
            tok = self._anchor
        else:
            tok = 0
        vocab = self.args.vocab_size
        return mx.where(mx.arange(vocab, dtype=mx.int32) == tok, 30.0, -1e9).astype(mx.float32)[None, None, :]

    def _sync(self, tokens):
        served = self._served
        self._pending.clear()
        self._served = []
        sink = self._inner()._mtp_capture
        entries = list(sink)
        del sink[:]
        ids = tokens.reshape(-1)
        self._anchor = int(ids[-1])
        if self.head is not None:
            lm_head = self._mtp_target().lm_head
            for packed in entries:
                rows = packed.shape[0]
                taps = packed[:, :-1, :]
                out = packed[:, -1, :]
                if not self._prefilled:
                    self.head.observe(taps, self._pos)
                    self._pos += rows
                    continue
                toks = mx.argmax(lm_head(out).astype(mx.float32), axis=-1).tolist()
                n = 0
                while n < len(served) and n < rows and served[n] == toks[n]:
                    n += 1
                keep = min(n + 1, rows)
                self.head.observe(taps[:keep], self._pos)
                self._pos += keep
            self._prefilled = self._prefilled or self._pos > 0
            if self._pos == 0:
                # Draft-side prefill: the target has not forwarded yet, so there
                # is no context — serving the anchor can never wrongly match.
                props = []
            else:
                props = list(self.head.draft(self._anchor, self._pos))[: self.args.block_size]
        else:
            props = []
        # Broadcast the proposal block from rank 0 (all_sum: followers add zeros).
        pad = self._anchor if self._anchor is not None else 0
        block = mx.array(props + [pad] * (self.args.block_size - len(props)), mx.int32)
        if self._world > 1:
            block = mx.distributed.all_sum(block)
        for tok in block.tolist():
            self._pending.append(tok)


def _find_head(model_path: Path):
    """Locate the DSpark head: <ckpt>/mtp/ or <ckpt>/dspark/ dir, or mtp.safetensors + mtp_config in the checkpoint config."""
    for sub in ("mtp", "dspark"):
        d = model_path / sub
        if (d / "model.safetensors").is_file() and (d / "config.json").is_file():
            return json.loads((d / "config.json").read_text()), d / "model.safetensors"
    head_file = model_path / "mtp.safetensors"
    if head_file.is_file():
        cfg = json.loads((model_path / "config.json").read_text())
        mcfg = cfg.get("mtp_config") or cfg.get("dspark_config")
        if mcfg is not None:
            merged = dict(mcfg)
            for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "intermediate_size", "num_hidden_layers", "rms_norm_eps"):
                merged.setdefault(key, cfg.get(key))
            return merged, head_file
    return None, None


def load_mtp(model, model_path):
    """Stage the DSpark head onto an Ergo ``Model``.

    Runs on every rank: the capture taps are armed inside ``ErgoModel`` on
    all ranks (the packed-tap ``all_sum`` is lockstep), and the
    ``ErgoMTPDraft`` shim attaches as ``model.mtp_draft`` on all ranks so
    every rank runs ``speculative_generate_step`` in lockstep — rank 0
    holds the head weights (``model.mtp``) and computes proposals that
    the shim broadcasts; followers serve the broadcast block.
    """
    model_path = Path(model_path)
    cfg, weights_path = _find_head(model_path)
    if cfg is None or weights_path is None:
        return None
    inner = model.model
    args = DSparkArgs.from_dict(cfg)
    tap_ids = list(args.target_layer_ids)
    inner._mtp_tap_ids = tap_ids
    inner._mtp_tap_slots = {lid: i for i, lid in enumerate(tap_ids)}
    inner._mtp_capture = []
    if getattr(inner, "pipeline_rank", 0) != 0:
        draft = ErgoMTPDraft(None, model, args)
        model.mtp_draft = draft
        return draft
    head = DSparkDraft(args)
    head.load_weights(list(mx.load(str(weights_path)).items()), strict=True)
    head.attach(model)
    draft = ErgoMTPDraft(head, model, args)
    model.mtp = head
    model.mtp_draft = draft
    return draft
