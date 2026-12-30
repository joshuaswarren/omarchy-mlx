"""DSpark block-diffusion draft head (Amazon-FMR/Ergo-dspark) plus the
``stream_generate(draft_model=...)`` shim omarchy-cluster's rank.py needs.

Semantics ported from the released reference implementation
(``dflash.py``/``dspark.py``/``markov_head.py``, SpecForge/DeepSpec lineage):
an ``[anchor | MASK x (block_size-1)]`` noise block attends bidirectionally
over fused target-hidden context K/V, and the "vanilla" markov head adds a
learned bigram bias conditioned on the previous (in-block teacher-forced)
token. Proposals are served to the stock mlx_lm speculative path as peaked
logits, so every emitted token stays target-verified.

Bookkeeping: ``Model.__call__`` stores each row's argmax from the target
logits used for sampling. Reapplying ``lm_head`` to float32 tap captures
can give a different argmax near a tie. Only target verification accepts
proposals; the shim uses these predictions to advance draft context.

Proposal drafting uses the full vocabulary by default. Set
``MLX_OMARCHY_DRAFT_SHORTLIST=1`` to restrict proposals to lead rows,
special rows and a capped session tail of emitted ids (Workbook #187,
ported from danveloper/frankenstein-engine, MIT). Target verification
always uses the full vocabulary.
"""

import functools
import importlib.util
import json
import math
import os
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

_DraftShortlist = None


def _draft_shortlist_cls():
    """Load draft_shortlist.py by path — sibling package imports do not
    resolve for this module (see ergo.py load_mtp)."""
    global _DraftShortlist
    if _DraftShortlist is None:
        path = Path(__file__).with_name("draft_shortlist.py")
        spec = importlib.util.spec_from_file_location(
            "mlx_omarchy_ergo.draft_shortlist", path
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DraftShortlist = mod.DraftShortlist
    return _DraftShortlist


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

    def __post_init__(self):
        # Apple Silicon DFlash-2 verify budget is 8 rows per round; released
        # checkpoints ship block_size=16. Clamp drafts to what the verify
        # path scores in one round (Workbook #186).
        self.block_size = min(int(self.block_size), 8)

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
            markov_rank=int(pick("markov_rank", 256)),
            markov_head_type=pick("markov_head_type", "vanilla"),
            target_layer_ids=[int(i) for i in pick("target_layer_ids", [1, 16, 31, 46, 61])],
            mask_token_id=int(pick("mask_token_id", 4)),
            vocab_size=int(pick("vocab_size", pick("draft_vocab_size", 0)) or 0),
            sliding_window_size=int(cfg.get("sliding_window", pick("sliding_window", 32768))),
            attention_bias=cfg.get("attention_bias", False),
            enable_confidence_head=bool(pick("enable_confidence_head", True)),
            confidence_head_with_markov=bool(pick("confidence_head_with_markov", True)),
        )


class DSparkAttention(nn.Module):
    """Qwen3-style GQA attention whose K/V is ``cat(context_kv, block_kv)``.

    Context K/V rows (projected fused target-hidden taps) are appended by
    ``observe`` at their absolute rope positions into a pre-allocated
    step-grown buffer (``kv_step`` tokens per allocation) so neither
    ``observe`` nor ``block`` reallocates or copies the whole context cache
    on every draft round. Block rows write into the scratch tail past
    ``_offset`` and are overwritten by the next ``observe``.
    """

    KV_STEP = 256

    def __init__(self, args: DSparkArgs):
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.block_size = args.block_size
        self.kv_step = self.KV_STEP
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
        self._offset = 0

    def reset(self):
        self._ck = None
        self._cv = None
        self._offset = 0

    def _ensure_capacity(self, needed: int, dtype):
        if self._ck is not None and self._ck.shape[2] >= needed:
            return
        step = self.kv_step
        new_cap = ((needed + step - 1) // step) * step
        if self._ck is None:
            shape = (1, self.n_kv, new_cap, self.head_dim)
            self._ck = mx.zeros(shape, dtype=dtype)
            self._cv = mx.zeros(shape, dtype=dtype)
        else:
            pad = new_cap - self._ck.shape[2]
            pad_shape = (1, self.n_kv, pad, self.head_dim)
            self._ck = mx.concatenate([self._ck, mx.zeros(pad_shape, dtype=self._ck.dtype)], axis=2)
            self._cv = mx.concatenate([self._cv, mx.zeros(pad_shape, dtype=self._cv.dtype)], axis=2)

    def observe(self, ctx: mx.array, pos0: int):
        """Append ``ctx`` [rows, hidden] fused features as context K/V at positions pos0..pos0+rows-1."""
        rows = ctx.shape[0]
        if rows == 0:
            return
        k = self.k_norm(self.k_proj(ctx).reshape(rows, self.n_kv, self.head_dim)).transpose(1, 0, 2)[None]
        v = self.v_proj(ctx).reshape(rows, self.n_kv, self.head_dim).transpose(1, 0, 2)[None]
        k = self.rope(k.astype(mx.float32), offset=pos0).astype(v.dtype)
        start = self._offset
        end = start + rows
        # Reserve block_size scratch headroom past end so the next block() avoids growing/copying.
        self._ensure_capacity(end + self.block_size, v.dtype)
        self._ck[:, :, start:end, :] = k
        self._cv[:, :, start:end, :] = v
        self._offset = end

    def block(self, x: mx.array, pos0: int) -> mx.array:
        """Bidirectional attention for the [anchor | MASK*] noise block: every block row attends all context + all block rows."""
        B = x.shape[1]
        q = self.q_norm(self.q_proj(x).reshape(1, B, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(1, B, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(1, B, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q.astype(mx.float32), offset=pos0).astype(x.dtype)
        k = self.rope(k.astype(mx.float32), offset=pos0).astype(x.dtype)
        if self._offset > 0 and self._ck is not None:
            n = self._offset
            if (k.dtype == self._ck.dtype or self._ck.dtype == mx.float32) and (
                v.dtype == self._cv.dtype or self._cv.dtype == mx.float32
            ):
                self._ensure_capacity(n + B, self._ck.dtype)
                self._ck[:, :, n : n + B, :] = k.astype(self._ck.dtype) if k.dtype != self._ck.dtype else k
                self._cv[:, :, n : n + B, :] = v.astype(self._cv.dtype) if v.dtype != self._cv.dtype else v
                k = self._ck[:, :, : n + B, :]
                v = self._cv[:, :, : n + B, :]
            else:
                k = mx.concatenate([self._ck[:, :, :n, :], k], axis=2)
                v = mx.concatenate([self._cv[:, :, :n, :], v], axis=2)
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
        self._shortlist = None

    def attach(self, target):
        """Bind the target's embedding + lm_head; precompute the MASK row."""
        self._target = weakref.ref(target)
        try:
            self._shortlist = _draft_shortlist_cls()(target.lm_head, self.markov_head)
        except Exception:
            self._shortlist = None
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
            layer.self_attn.reset()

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
        target = self._target()
        sl = self._shortlist
        use_sl = sl is not None and sl.enabled
        base = sl.logits(hidden) if use_sl else target.lm_head(hidden)
        if base.shape[-1] > self.args.vocab_size:
            # Capped draft vocab: score and argmax on the first
            # ``vocab_size`` rows; those ids are already global target ids.
            base = base[..., : self.args.vocab_size]
        if self.markov_head is None:
            top = mx.argmax(base[: self.block_size], axis=-1).tolist()
            return [sl.decode(int(j)) if use_sl else int(j) for j in top]
        prev = anchor_id
        proposals = []
        for i in range(self.block_size):
            logits = base[i]
            bias = sl.markov_bias(prev) if use_sl else None
            if bias is not None:
                logits = logits + bias
            elif prev < self.args.vocab_size:
                logits = logits + self.markov_head.bias(prev)
            j = int(mx.argmax(logits))
            proposals.append(sl.decode(j) if use_sl else j)
            prev = proposals[-1]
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
        pred_sink = getattr(self._inner(), "_mtp_preds", None)
        if pred_sink is not None:
            del pred_sink[:]

    def _serve(self, tokens):
        sink = getattr(self._inner(), "_mtp_capture", None) or []
        if self._pending and (
            sink
            or (self._served and int(tokens.reshape(-1)[-1]) != self._served[-1])
        ):
            # A verify round finished since this block was drafted: either
            # the target forwarded (a new tap capture is queued — fires even
            # when the next anchor coincidentally equals the last served
            # proposal), or the caller's token is the next anchor rather
            # than the continuation of the block we served. The leftovers
            # are stale against the advanced ctx, so drop them and re-sync.
            # num_draft < block_size (adaptive EMA) is what leaves _pending
            # populated here.
            self._pending.clear()
        if not self._pending:
            self._sync(tokens)
        if self._pending:
            tok = self._pending.popleft()
            tok = self._peaked_id(tok)
            self._served.append(tok)
        elif self._anchor is not None:
            tok = self._peaked_id(self._anchor)
        else:
            tok = 0
        return tok

    def _peaked_id(self, tok):
        """The id the peaked logits argmax to for a served ``tok``: the
        token itself when it fits the (possibly capped) draft vocab, else
        0 — an out-of-range mark sets no 30.0 entry, so the row argmaxes
        to its first index. ``serve_token_ids`` must hand the loop that
        same id or the two paths propose different tokens."""
        return tok if tok < self.args.vocab_size else 0

    def __call__(self, tokens, cache=None):
        tok = self._serve(tokens)
        vocab = self.args.vocab_size
        return mx.where(mx.arange(vocab, dtype=mx.int32) == tok, 30.0, -1e9).astype(mx.float32)[None, None, :]

    def serve_token_id(self, tokens):
        """Prefill-shaped serve without the vocab-wide peaked array."""
        self._serve(tokens)

    def serve_token_ids(self, y, num_draft):
        """Serve ``num_draft`` proposal ids directly, matching the patched
        ``_draft_generate`` contract: the speculative loop only consumes the
        drafted ids, so the peaked full-vocab logits (an ``-1e9`` fill plus
        logsumexp per token) carry no information. Under greedy sampling
        ``argmax`` of the peaked row is exactly the served id — including
        the degenerate case where a served id at or above the (possibly
        capped) draft vocab marks no 30.0 entry and argmaxes to 0, which
        ``_peaked_id`` reproduces."""
        ids = []
        while len(ids) < num_draft:
            # Check for a new target capture or anchor once at block entry.
            # If this call exhausts the block, the normal sync path needs
            # the previous token to start the next one.
            tok = self._serve(y if not ids else mx.array([ids[-1]], mx.uint32))
            ids.append(tok)
            # The remaining proposals are already Python ids. There is no
            # target forward within this burst, and its continuation token
            # is exactly the id just recorded in _served.
            for _ in range(min(len(self._pending), num_draft - len(ids))):
                tok = self._peaked_id(self._pending.popleft())
                self._served.append(tok)
                ids.append(tok)
        return mx.array(ids, mx.uint32)

    def _sync(self, tokens):
        served = self._served
        self._pending.clear()
        self._served = []
        sink = self._inner()._mtp_capture
        entries = list(sink)
        del sink[:]
        pred_sink = getattr(self._inner(), "_mtp_preds", None)
        preds = list(pred_sink) if pred_sink is not None else []
        if pred_sink is not None:
            del pred_sink[:]
        ids = tokens.reshape(-1)
        self._anchor = int(ids[-1])
        if self.head is not None:
            lm_head = self._mtp_target().lm_head
            sl = self.head._shortlist
            if sl is not None and sl.enabled:
                sl.record(ids.tolist())
            for ei, packed in enumerate(entries):
                rows = packed.shape[0]
                # The pack may ride the wire in bf16 (negotiated _omarchy_wire_bf16
                # or MLX_OMARCHY_MTP_TAP_BF16): restore f32 at the consume site so
                # the draft head and lm_head see the same dtype as before.
                taps = packed[:, :-1, :].astype(mx.float32)
                if not self._prefilled:
                    self.head.observe(taps, self._pos)
                    self._pos += rows
                    continue
                p = preds[ei] if ei < len(preds) else None
                if p is not None and p.shape[0] == rows:
                    # Use the actual forward's predictions, not a float32 recomputation.
                    toks = p.tolist()
                else:
                    out = packed[:, -1, :].astype(mx.float32)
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
            # Followers hold no head, but each drained pack carries the
            # per-forward tap all_sum as a lazy op: evaluating it here keeps
            # every rank's collective sequence identical (rank 0 evaluates
            # the same packs while observing).
            for packed in entries:
                mx.eval(packed)
            props = []
        # Broadcast the proposal block from rank 0 (all_sum: followers must
        # contribute literal zeros — any pad value would be summed into the
        # received proposals).
        if self.head is not None:
            pad = self._anchor if self._anchor is not None else 0
            block = mx.array(
                [
                    self._peaked_id(int(t))
                    for t in props + [pad] * (self.args.block_size - len(props))
                ],
                mx.int32,
            )
        else:
            block = mx.zeros((self.args.block_size,), mx.int32)
        if self._world > 1:
            block = mx.distributed.all_sum(block)
        for tok in block.tolist():
            self._pending.append(tok)

    def pipeline_spec_step(
        self,
        prompt: mx.array,
        model: nn.Module,
        draft_model,  # self again — stream_generate passes draft_model positionally
        stream,
        *,
        num_draft_tokens: int = 2,
        max_tokens: int = 256,
        sampler=None,
        logits_processors=None,
        prompt_cache=None,
        prefill_step_size: int = 512,
        kv_bits=None,
        kv_group_size: int = 64,
        quantized_kv_start=None,
        expert_io=None,
    ):
        """Ring-aware ``speculative_generate_step`` for pipeline worlds > 1.

        Stock ``speculative_generate_step`` has no distributed plumbing, so
        in a pipeline ring every rank runs this mirror of it in lockstep.
        Rank 0 (``self.head is not None``) samples from its real lm_head and
        broadcasts ``[n_accept, n_emitted, emitted_ids]`` through one extra
        ``all_sum`` per verify cycle; followers replay the broadcast, so
        cache rewinds, anchors, and ``ntoks`` stay identical. A follower's
        verify forward is evaluated only through its cache states
        (recv -> layers -> send are depended into ``cache[-1].keys``); its
        swapped follow-head logits are never evaluated, so no unmatched
        token gather ever issues.
        """
        from mlx_lm.models.cache import (
            RotatingKVCache,
            can_trim_prompt_cache,
            make_prompt_cache,
            trim_prompt_cache,
        )
        from mlx_lm.sample_utils import make_sampler

        try:
            from mlx_lm.generate import (
                DEFAULT_QUANTIZED_KV_START,
                maybe_quantize_kv_cache,
            )
        except ImportError:
            from mlx_lm.models.cache import maybe_quantize_kv_cache

            DEFAULT_QUANTIZED_KV_START = 5000
        if quantized_kv_start is None:
            quantized_kv_start = DEFAULT_QUANTIZED_KV_START

        leader = self.head is not None
        draft = self
        y = prompt.astype(mx.uint32)
        prev_tokens = None

        if prompt_cache is None:
            model_cache = make_prompt_cache(model)
            draft_cache = self.make_cache()
        else:
            model_cache = prompt_cache[: len(model.layers)]
            draft_cache = prompt_cache[len(model.layers) :]
            self._reset()

        if not can_trim_prompt_cache(model_cache):
            types = {type(c).__name__ for c in model_cache if not c.is_trimmable()}
            raise ValueError(
                "Speculative decoding requires a trimmable prompt cache "
                f"(got {types})."
            )

        # Same adaptive num_draft as the patched stock step: a running EMA of the
        # accept fraction shrinks the verify batch on low-acceptance text, which
        # also shrinks that round's packed-tap all_sum. n and num_draft reach every
        # rank through the broadcast, so the EMA stays in lockstep. Default on;
        # MLX_OMARCHY_SPEC_ADAPT=0 restores the fixed num_draft_tokens behaviour.
        accept_ema = 1.0
        spec_adapt = os.environ.get("MLX_OMARCHY_SPEC_ADAPT", "1") != "0"
        # Same verify band snap as the patched stock step (Workbook #179):
        # opt-in via MLX_OMARCHY_SPEC_BAND; absent omarchy_mlx the count is
        # unchanged. num_draft is broadcast-identical on every rank.
        try:
            from omarchy_mlx.spec_band import snap_num_draft as _spec_band_snap
        except ImportError:
            _spec_band_snap = None

        greedy_sampler = make_sampler(temp=0.0)
        sampler = sampler or greedy_sampler
        # Rank-local cache contents must never change collective shapes.
        if self._world != 1 or sampler is not greedy_sampler or logits_processors:
            expert_io = None
        quantize_cache_fn = functools.partial(
            maybe_quantize_kv_cache,
            quantized_kv_start=quantized_kv_start,
            kv_group_size=kv_group_size,
            kv_bits=kv_bits,
        )

        def _process_and_sample(tokens, logits):
            if logits_processors:
                for processor in logits_processors:
                    logits = processor(tokens, logits)
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            return sampler(logprobs), logprobs

        def _step(m, cache, y, n_predict=1):
            logits = m(y[None], cache=cache)
            logits = logits[:, -n_predict:, :]
            quantize_cache_fn(cache)
            if logits_processors:
                nonlocal prev_tokens
                out_y, out_logprobs = [], []
                if n_predict > 1:
                    y = y[: -(n_predict - 1)]
                for i in range(n_predict):
                    prev_tokens = (
                        mx.concatenate([prev_tokens, y])
                        if prev_tokens is not None
                        else y
                    )
                    y, logprobs = _process_and_sample(prev_tokens, logits[:, i, :])
                    out_y.append(y)
                    out_logprobs.append(logprobs)
                return mx.concatenate(out_y, axis=0), mx.concatenate(
                    out_logprobs, axis=0
                )
            return _process_and_sample(None, logits.squeeze(0))

        def _prefill(m, cache, y):
            serve = getattr(m, "serve_token_id", None)
            while y.size > 1:
                n_to_process = min(prefill_step_size, y.size - 1)
                if serve is None:
                    m(y[:n_to_process][None], cache=cache)
                else:
                    serve(y[:n_to_process])
                quantize_cache_fn(cache)
                mx.eval([c.state for c in cache])
                y = y[n_to_process:]
                mx.clear_cache()
            return y

        def _rewind_cache(num_draft, num_accept):
            rejected = num_draft - num_accept
            if not rejected:
                return
            # Group trim skips every layer once a sliding window fills. A
            # multi-row verify leaves its uncommitted tail in temporal order.
            for kv in model_cache:
                if isinstance(kv, RotatingKVCache) and kv.offset > kv.max_size:
                    kv.keys = kv.keys[..., :-rejected, :]
                    kv.values = kv.values[..., :-rejected, :]
                    kv._idx = kv.keys.shape[2]
                    kv.offset -= rejected
                else:
                    kv.trim(rejected)
            trim_prompt_cache(draft_cache, rejected - 1)

        def _draft_generate(y, num_draft):
            if num_draft == 0:
                return mx.array([], mx.uint32)
            if logits_processors is None:
                return draft.serve_token_ids(y, num_draft)
            ys = []
            for _ in range(num_draft):
                y, _ = _step(draft, draft_cache, y)
                mx.async_eval(y)
                ys.append(y)
            return mx.concatenate(ys)

        buf_n = self.args.block_size + 3
        with mx.stream(stream):
            draft_y = _prefill(draft, draft_cache, y)
            # Discard the prefill block's leftovers: the first decode round
            # must sync against the (now-filled) target capture, not serve
            # stale anchor pads.
            draft._pending.clear()
            y = _prefill(model, model_cache, y)

            ntoks = 0
            num_draft = 0
            n = 0
            emitted = []
            try:
                while True:
                    num_draft = min(max_tokens - ntoks, num_draft_tokens)
                    if spec_adapt and num_draft > 0:
                        num_draft = max(
                            1, min(num_draft, math.ceil(num_draft_tokens * accept_ema))
                        )
                    if _spec_band_snap is not None:
                        num_draft = _spec_band_snap(
                            num_draft,
                            num_draft_tokens
                            if max_tokens < 0
                            else min(num_draft_tokens, max_tokens - ntoks),
                        )
                    draft_tokens = _draft_generate(draft_y, num_draft)
                    if expert_io is not None:
                        draft_tokens = draft_tokens[:expert_io.prefix(draft_tokens.tolist())]
                        num_draft = draft_tokens.size
                        del draft._served[num_draft:]
                    if prev_tokens is not None:
                        prev_tokens = prev_tokens[
                            : prev_tokens.size - y.size - num_draft + 1
                        ]
                    y = mx.concatenate([y, draft_tokens])
                    if leader:
                        tokens, logprobs = _step(
                            model, model_cache, y, num_draft + 1
                        )
                        mx.eval(tokens, draft_tokens)
                        draft_list = draft_tokens.tolist()
                        tok_list = tokens.tolist()
                        emitted = []
                        n = 0
                        while n < num_draft:
                            tn, dtn = tok_list[n], draft_list[n]
                            if tn != dtn:
                                break
                            n += 1
                            emitted.append((tn, logprobs[n]))
                            if ntoks + len(emitted) == max_tokens:
                                break
                        if ntoks + len(emitted) < max_tokens:
                            emitted.append((tok_list[n], logprobs[n]))
                        payload = [n, len(emitted)] + [t for t, _ in emitted]
                        buf = mx.zeros((buf_n,), mx.int32)
                        buf[: len(payload)] = mx.array(payload, mx.int32)
                    else:
                        # Forward + commit KV; the follow-head logits stay
                        # unevaluated so their token gather never issues.
                        model(y[None], cache=model_cache)
                        quantize_cache_fn(model_cache)
                        mx.eval([c.state for c in model_cache])
                        buf = mx.zeros((buf_n,), mx.int32)
                    if self._world > 1:
                        buf = mx.distributed.all_sum(buf)
                    vals = buf.tolist()
                    n, e = vals[0], vals[1]
                    if expert_io is not None:
                        expert_io.record(num_draft, n)
                    if spec_adapt and num_draft > 0:
                        accept_ema = 0.8 * accept_ema + 0.2 * (n / num_draft)
                    for i in range(e):
                        lp = emitted[i][1] if leader else mx.zeros((1,), mx.float32)
                        ntoks += 1
                        yield vals[2 + i], lp, i < n
                    if ntoks == max_tokens:
                        break

                    y = mx.array([vals[1 + e]], mx.uint32)
                    draft_y = y
                    if n == num_draft:
                        draft_y = mx.concatenate(
                            [mx.array(draft_tokens[-1:], mx.uint32), draft_y]
                        )
                    if prev_tokens is not None:
                        prev_tokens = prev_tokens[: -max(num_draft - n, 1)]
                    _rewind_cache(num_draft, n)
                    # Leftover proposals belong to the old anchor; discard so
                    # the next round syncs a fresh block on every rank.
                    draft._pending.clear()
            finally:
                _rewind_cache(num_draft, n)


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
    if args.vocab_size <= 0:
        tc = json.loads((model_path / "config.json").read_text())
        tc = tc.get("text_config", tc)
        args.vocab_size = int(tc.get("vocab_size") or 0)
    if args.vocab_size <= 0 and getattr(inner, "pipeline_rank", 0) == 0:
        emb = inner.embed_tokens
        if hasattr(emb, "slices"):
            args.vocab_size = int(sum(s.shape[0] for s in emb.slices))
        elif hasattr(emb, "weight"):
            args.vocab_size = int(emb.weight.shape[0])
    if args.vocab_size <= 0:
        raise ValueError(
            "DSpark head config lacks vocab_size and neither the target config nor its embedding can supply it"
        )
    tap_ids = list(args.target_layer_ids)
    inner._mtp_tap_ids = tap_ids
    inner._mtp_tap_slots = {lid: i for i, lid in enumerate(tap_ids)}
    inner._mtp_capture = []
    inner._mtp_preds = []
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
