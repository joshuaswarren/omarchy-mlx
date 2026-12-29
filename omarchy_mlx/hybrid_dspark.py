# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""DSpark block drafting for hybrid targets, fed by their full-attention layers.

A hybrid target interleaves recurrent layers (gated delta, KDA, linear attention) with a few
full-attention ones. The drafter of `inclusionAI/Ling-3.3-flash-dspark` reads the target's hidden
states after its last three full-attention layers only (55, 63 and 71 of 72). This module runs a
drafter that way:

* The drafter is a small trained transformer. `fc` projects the tapped rows, concatenated, into
  context keys and values; a block of `[last token, MASK, MASK, ...]` attends to them in one pass
  and proposes `block_size` tokens. The Markov head adds a bias from the previous proposed token,
  and the confidence head can cut a block short. It shares the target's embedding and output head.
* `target_layer_ids` comes from the drafter's config. A config without it gets the target's last
  three full-attention layers. A tap is the layer's output, before the target's final norm.
* The target verifies each block in one causal pass, so every emitted token is its own.

A rejected token has to leave the caches. Keys and values trim by count, a recurrent state does
not. The verification pass has already computed the right input rows of every recurrent mixer for
the accepted tokens, because no row depends on a later one. So a rejection restores the saved
states and runs only those mixers again, on those rows. No attention, MLP or MoE runs twice.

The drafter layers are the Qwen3 style ones DeepSpec and SpecForge train (`Qwen3DSparkModel`).
Ling's own drafter uses MLA and MoE layers, which are not implemented here.
"""

import contextlib
import importlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from omarchy_mlx.solospec import Round, _full_logits, _restore, _snapshot, _split

FULL_ATTENTION_TAPS = 3
# With the last token this makes 8 rows, the longest pass mlx-omarchy's mlx-lm patches keep
# bit-identical to one-token decode.
MAX_DRAFT = 7


def recurrent_mixers(trunk):
    """{layer index: its recurrent mixer} for the trunk's recurrent layers.

    Covers the mlx-lm hybrids: Qwen3-Next and Qwen3.5 (`linear_attn`), Kimi Linear (`self_attn`),
    and Ling (`attention`, on layers that are not `is_global`)."""
    mixers = {}
    for i, layer in enumerate(trunk.layers):
        if getattr(layer, "is_linear", not getattr(layer, "is_global", True)):
            mixers[i] = next(layer[n] for n in ("linear_attn", "self_attn", "attention") if n in layer)
    return mixers


def full_attention_layers(trunk):
    recurrent = recurrent_mixers(trunk)
    return [i for i in range(len(trunk.layers)) if i not in recurrent]


@dataclass
class DrafterArgs:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    block_size: int
    mask_token_id: int
    markov_rank: int
    target_layer_ids: list
    windows: list  # per drafter layer: context rows its attention sees, None for all

    @classmethod
    def from_config(cls, cfg, trunk):
        cfg = {**cfg, **(cfg.get("dflash_config") or {}), **(cfg.get("dspark_config") or {})}
        layers = cfg["num_hidden_layers"]
        if cfg.get("swa_window_size"):
            windows = [cfg["swa_window_size"]] * layers
        else:
            kinds = cfg.get("layer_types") or ["full_attention"] * layers
            windows = [cfg["sliding_window"] if k == "sliding_attention" else None for k in kinds]
        return cls(
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=layers,
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            intermediate_size=cfg["intermediate_size"],
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=(cfg.get("rope_parameters") or cfg)["rope_theta"],
            vocab_size=cfg["vocab_size"],
            block_size=cfg["block_size"],
            mask_token_id=cfg["mask_token_id"],
            markov_rank=cfg["markov_rank"],
            target_layer_ids=list(
                cfg.get("target_layer_ids") or full_attention_layers(trunk)[-FULL_ATTENTION_TAPS:]
            ),
            windows=windows,
        )


class DrafterAttention(nn.Module):
    """Block rows attend, unmasked, to the context rows and to each other. `cache` holds context
    rows only: the block writes past them and trims itself off again, so the context is not copied."""

    def __init__(self, args, window):
        super().__init__()
        heads, kv_heads, dim = args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.head_dim = dim
        self.window = window
        self.q_proj = nn.Linear(args.hidden_size, heads * dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, kv_heads * dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, kv_heads * dim, bias=False)
        self.o_proj = nn.Linear(heads * dim, args.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(dim, traditional=False, base=args.rope_theta)

    def _heads(self, x):
        return x.reshape(1, x.shape[1], -1, self.head_dim)

    def observe(self, x, cache):
        """Append rows to `cache` and return every key and value it now holds."""
        keys = self.k_norm(self._heads(self.k_proj(x))).transpose(0, 2, 1, 3)
        values = self._heads(self.v_proj(x)).transpose(0, 2, 1, 3)
        return cache.update_and_fetch(self.rope(keys, offset=cache.offset), values)

    def __call__(self, x, cache):
        rows = x.shape[1]
        queries = self.q_norm(self._heads(self.q_proj(x))).transpose(0, 2, 1, 3)
        queries = self.rope(queries, offset=cache.offset)
        keys, values = self.observe(x, cache)
        cache.trim(rows)
        if self.window is not None:
            first = max(0, keys.shape[2] - self.window - rows)
            keys, values = keys[..., first:, :], values[..., first:, :]
        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.head_dim**-0.5)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(1, rows, -1))


class DrafterMLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DrafterLayer(nn.Module):
    def __init__(self, args, window):
        super().__init__()
        self.self_attn = DrafterAttention(args, window)
        self.mlp = DrafterMLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, cache):
        x = x + self.self_attn(self.input_layernorm(x), cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class MarkovHead(nn.Module):
    """Low-rank bias on the next token's logits from the token before it."""

    def __init__(self, args):
        super().__init__()
        self.markov_w1 = nn.Embedding(args.vocab_size, args.markov_rank)
        self.markov_w2 = nn.Linear(args.markov_rank, args.vocab_size, bias=False)

    def __call__(self, previous):
        return self.markov_w2(self.markov_w1(previous))


class ConfidenceHead(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(args.hidden_size + args.markov_rank, 1)

    def __call__(self, hidden, previous):
        return mx.sigmoid(self.proj(mx.concatenate([hidden, previous], axis=-1)))[..., 0]


class Drafter(nn.Module):
    def __init__(self, args, model):
        super().__init__()
        self.args = args
        self.fc = nn.Linear(len(args.target_layer_ids) * args.hidden_size, args.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [DrafterLayer(args, window) for window in args.windows]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.markov_head = MarkovHead(args)
        self.confidence_head = ConfidenceHead(args)
        # The target's own modules. The underscore keeps them out of the drafter's parameters.
        caller, trunk = _split(model)
        self._embed = trunk["embed_tokens" if "embed_tokens" in trunk else "word_embeddings"]
        self._head = caller.get("lm_head", self._embed.as_linear)

    def make_cache(self):
        from mlx_lm.models.cache import KVCache

        return [KVCache() for _ in self.layers]

    def observe(self, taps, cache, *, ane_prefill=None, prompt_tokens=0):
        """Commit target rows: `taps` is (rows, len(target_layer_ids) * hidden_size)."""
        x = taps[None]
        projected = self.fc(x) if ane_prefill is None else ane_prefill.project(self.fc, x, prompt_tokens)
        context = self.hidden_norm(projected)
        for layer, c in zip(self.layers, cache):
            layer.self_attn.observe(context, c)

    def draft(self, token, cache, confidence=0.0):
        """Greedy proposals for the positions after `token`. With `confidence` above 0 the block
        ends before the first proposal whose predicted acceptance is below it."""
        ids = [token] + [self.args.mask_token_id] * (self.args.block_size - 1)
        x = self._embed(mx.array([ids], dtype=mx.int32))
        for layer, c in zip(self.layers, cache):
            x = layer(x, c)
        hidden = self.norm(x)[0]
        logits = self._head(hidden).astype(mx.float32)
        chain = [mx.array([token], dtype=mx.int32)]
        for row in logits[:, None]:
            chain.append(mx.argmax(row + self.markov_head(chain[-1]), axis=-1).astype(mx.int32))
        proposed = mx.concatenate(chain[1:])
        if confidence <= 0:
            return proposed.tolist()
        previous = self.markov_head.markov_w1(mx.concatenate(chain[:-1]))
        sure = self.confidence_head(hidden, previous) >= confidence
        # Read the flags with the IDs. Scanning one flag per proposal avoids
        # a separate GPU prefix product and reduction for the cut position.
        mx.eval(proposed, sure)
        tokens = proposed.tolist()
        for i, keep in enumerate(sure.tolist()):
            if not keep:
                return tokens[:i]
        return tokens


def load_drafter(path, model):
    """A drafter from a directory with `config.json` and `model.safetensors`, bound to `model`."""
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    drafter = Drafter(DrafterArgs.from_config(cfg, _split(model)[1]), model)
    # Checkpoints carry frozen copies of the target's embedding and output head.
    weights = [
        (k, v)
        for k, v in mx.load(str(path / "model.safetensors")).items()
        if not k.startswith(("embed_tokens.", "lm_head."))
    ]
    drafter.load_weights(weights, strict=True)
    mx.eval(drafter.parameters())
    return drafter


@contextlib.contextmanager
def _recording(trunk, taps, mixers):
    """While open, every trunk pass leaves its tapped layer outputs in the first dict yielded and
    each recurrent mixer's (input rows, extra keyword arguments) in the second."""
    outputs, inputs, swapped = {}, {}, []

    def swap(module, make):
        cls = type(module)
        swapped.append((module, cls))
        module.__class__ = type(cls.__name__, (cls,), {"__call__": make(cls.__call__)})

    def keep_output(i):
        def make(call):
            def run(self, *args, **kwargs):
                outputs[i] = call(self, *args, **kwargs)
                return outputs[i]

            return run

        return make

    def keep_input(i):
        def make(call):
            def run(self, x, mask=None, cache=None, **kwargs):
                # Only the outermost call: mlx-omarchy's one-row route re-enters once per row.
                inputs.setdefault(i, (x, kwargs))
                return call(self, x, mask, cache, **kwargs)

            return run

        return make

    try:
        for i in taps:
            swap(trunk.layers[i], keep_output(i))
        for i, mixer in mixers.items():
            swap(mixer, keep_input(i))
        yield outputs, inputs
    finally:
        for module, cls in reversed(swapped):
            module.__class__ = cls


def _short_pass(rows):
    """mlx-omarchy's mlx-lm patches run a short multi-row pass on the routes that reproduce
    one-token decode bit for bit. Stock mlx-lm has no such switch."""
    generate = importlib.import_module("mlx_lm.generate")
    switch = getattr(generate, "_omarchy_verify_pass", None)
    return contextlib.nullcontext() if switch is None else switch(rows)


@dataclass
class Result:
    tokens: list
    rounds: list
    terminal: object  # the stop token that ended decoding, or None
    decode_s: float  # time after the prompt


def decode(
    model,
    prompt,
    drafter,
    max_new_tokens=128,
    stops=(),
    sampler=None,
    confidence=0.0,
    max_draft=MAX_DRAFT,
    prefill_step=512,
    *,
    ane_prefill=None,
):
    """Speculative decode of one sequence. `prompt` is a list of token ids.

    `sampler` maps a 1-D logits row to a token id (default: greedy). It draws the target's token at
    every position and a proposal survives only when it equals the draw, so the output is what
    plain decode emits for the same draws.

    `ane_prefill` optionally binds a qualified resident projection to `drafter.fc`.
    Only prompt chunks can use it. The last prompt token starts the decode fence."""
    from mlx_lm.models.cache import make_prompt_cache

    caller, trunk = _split(model)
    if getattr(trunk, "loopres", None) is not None:
        raise ValueError("a LoopRes model keeps second-pass caches that a rejected draft cannot leave")
    cache = make_prompt_cache(model)
    mixers = recurrent_mixers(trunk)
    recurrent = [cache[i] for i in mixers]
    context = drafter.make_cache()
    taps = drafter.args.target_layer_ids

    with _full_logits(), _recording(trunk, taps, mixers) as (outputs, inputs), contextlib.ExitStack() as phases:

        def forward(tokens):
            inputs.clear()
            logits = caller(mx.array([tokens], dtype=mx.int32), cache)[0]
            return logits, mx.concatenate([outputs[i] for i in taps], axis=-1)[0]

        def roll_back(rows, count, saved):
            """Leave the target's caches as if only the first `count` of `rows` rows had run."""
            _restore(recurrent, saved)
            for i, mixer in mixers.items():
                x, kwargs = inputs[i]
                mixer(x[:, :count], None, cache[i], **kwargs)
            for i, c in enumerate(cache):
                if i not in mixers:
                    c.trim(rows - count)

        def verify(proposal, logits):
            """(accepted draft tokens, the target's token for the position after them)."""
            if sampler is None:
                greedy = mx.argmax(logits, axis=-1).tolist()
            for j in range(len(proposal)):
                token = greedy[j] if sampler is None else sampler(logits[j])
                if j + 1 == len(proposal) or proposal[j + 1] != token:
                    return j, token

        for start in range(0, len(prompt) - 1, prefill_step):
            _, rows = forward(prompt[start : min(start + prefill_step, len(prompt) - 1)])
            if ane_prefill is None:
                drafter.observe(rows, context)
            else:
                drafter.observe(rows, context, ane_prefill=ane_prefill, prompt_tokens=len(prompt))
            mx.eval([c.state for c in cache], [c.state for c in context])
        if ane_prefill is not None:
            phases.enter_context(ane_prefill.gate.decode())
            phases.callback(mx.synchronize)
        logits, rows = forward(prompt[-1:])
        drafter.observe(rows, context)
        _, pending = verify([None], logits)

        tokens, rounds, terminal = [], [], None
        began = time.perf_counter()
        while len(tokens) < max_new_tokens:
            if pending in stops:
                terminal = pending
                break
            room = min(max_draft, max_new_tokens - len(tokens) - 1)
            proposal = [pending]
            if room > 0:
                proposal += drafter.draft(pending, context, confidence)[:room]
            saved = _snapshot(recurrent)
            with _short_pass(len(proposal)):
                logits, rows = forward(proposal)
                accepted, pending = verify(proposal, logits)
                count = 1 + accepted
                if count < len(proposal):
                    roll_back(len(proposal), count, saved)
            drafter.observe(rows[:count], context)

            emitted = proposal[:count]
            for i, token in enumerate(emitted):
                if token in stops:
                    emitted, terminal = emitted[:i], token
                    break
            tokens += emitted
            rounds.append(Round(proposal, emitted, accepted, pending))
            if terminal is not None:
                break
    return Result(tokens, rounds, terminal, time.perf_counter() - began)
