"""SoloSpec self-speculation: a toggleable LoRA drafts a masked block, the frozen base verifies.

Implements the two-pass chain schedule of NVIDIA SoloSpec (NVlabs/SoloSpec): the draft pass runs
the base decoder with a PEFT LoRA switched on over a block of `width` positions whose queries see
the whole prefix and the whole block; the frozen base then verifies the proposal causally with the
LoRA off, so every committed token is a base-model prediction and the output is lossless. Both
speculative passes run on a boundary snapshot they roll back, and the committed tokens replay once,
so a persistent cache only ever advances over verified tokens — including hybrid layers whose
recurrent state (e.g. GatedDeltaNet in Qwen3.5) cannot be trimmed by count.

Reference: `pytorch/solospec/rollout.py` in NVlabs/SoloSpec (chain verification, prediction
carryover). The LiteTree tree schedule is not part of this module.
"""

import contextlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

TOPK_CARRY = 8


def _resolve(root, path):
    for part in path.split("."):
        root = root[int(part)] if isinstance(root, (list, tuple)) else getattr(root, part)
    return root


def _trunks(model):
    """Objects under the loaded model that may hold the PEFT path (deepest .layers first)."""
    seq = []
    for obj in (model, getattr(model, "language_model", None), getattr(model, "model", None)):
        inner = getattr(obj, "model", None)
        if inner is not None and inner is not obj:
            seq.append(inner)
        if obj is not None:
            seq.append(obj)
    seen, out = set(), []
    for obj in seq:
        if id(obj) not in seen:
            seen.add(id(obj))
            out.append(obj)
    out.sort(key=lambda o: 0 if hasattr(o, "layers") else 1)
    return out


def _resolve_parent(model, parent_path):
    path = ".".join(parent_path)
    alt = ".".join(parent_path[1:]) if len(parent_path) > 1 else path
    for root in _trunks(model):
        for candidate in (path, alt):
            try:
                return _resolve(root, candidate)
            except (AttributeError, KeyError, IndexError, TypeError):
                continue
    raise AttributeError(f"no module resolves PEFT path {path}")


class ToggleLoRA(nn.Module):
    """A linear plus a switchable `scale * x @ A^T @ B^T` delta (PEFT LoRA, inference mode)."""

    def __init__(self, inner, a, b, scale, owner):
        super().__init__()
        self.inner = inner
        self.a = a
        self.b = b
        self.scale = scale
        self.owner = owner

    def __call__(self, x):
        y = self.inner(x)
        if self.owner.enabled:
            y = y + ((x @ self.a.T) @ self.b.T * self.scale).astype(y.dtype)
        return y


class SoloSpecAdapter:
    """A loaded SoloSpec draft adapter and the o_proj/out_proj hooks it toggles."""

    def __init__(self, rank, scale, pairs, mask_token="<|fim_pad|>"):
        self.rank = rank
        self.scale = scale
        self.pairs = pairs  # module path -> {"a": A, "b": B}
        self.mask_token = mask_token
        self.hooks = []
        self.enabled = False

    @classmethod
    def load(cls, adapter_dir, mask_token="<|fim_pad|>"):
        adapter_dir = Path(adapter_dir)
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
        if cfg.get("peft_type", "LORA") != "LORA":
            raise ValueError(f"unsupported peft_type {cfg.get('peft_type')}")
        if cfg.get("use_rslora") or cfg.get("use_dora"):
            raise ValueError("rslora and DoRA adapters are not supported")
        rank = int(cfg["r"])
        scale = float(cfg["lora_alpha"]) / rank
        weights = mx.load(str(adapter_dir / "adapter_model.safetensors"))
        pairs = {}
        for key, w in weights.items():
            prefix = "base_model.model."
            if not key.startswith(prefix) or not key.endswith(".weight"):
                raise ValueError(f"unexpected adapter tensor name {key}")
            stem = key[len(prefix) : -len(".weight")]
            for kind in ("lora_A", "lora_B"):
                suffix = f".{kind}"
                if stem.endswith(suffix):
                    pairs.setdefault(stem[: -len(suffix)], {})[kind[-1].lower()] = w
                    break
            else:
                raise ValueError(f"unexpected adapter tensor kind {key}")
        for stem, pair in pairs.items():
            if "a" not in pair or "b" not in pair:
                raise ValueError(f"adapter module {stem} is missing an A or B tensor")
            if pair["a"].shape[0] != rank or pair["b"].shape[1] != rank:
                raise ValueError(f"adapter module {stem}'s rank is not {rank}")
        return cls(rank, scale, pairs, mask_token)

    def attach(self, model):
        if self.hooks:
            raise RuntimeError("adapter is already attached")
        try:
            for stem, pair in self.pairs.items():
                *parent_path, attr = stem.split(".")
                parent = _resolve_parent(model, parent_path)
                original = getattr(parent, attr)
                if not isinstance(original, (nn.Linear, nn.QuantizedLinear)):
                    raise TypeError(f"{stem} is not a linear layer")
                wrapper = ToggleLoRA(original, pair["a"], pair["b"], self.scale, self)
                setattr(parent, attr, wrapper)
                self.hooks.append((parent, attr, original))
        except Exception:
            self.detach()
            raise
        self.enabled = False
        return self

    def detach(self):
        for parent, attr, original in self.hooks:
            setattr(parent, attr, original)
        self.hooks.clear()
        self.enabled = False


@dataclass
class Round:
    proposal: list
    emitted: list
    accepted: int
    bonus: int


@dataclass
class Result:
    tokens: list
    rounds: list
    terminal: object = None


def stop_ids(model, tokenizer):
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if ids is None:
        ids = getattr(tokenizer, "eos_token_id", None)
    if isinstance(ids, int):
        return frozenset([ids])
    return frozenset(ids or ())


def _split(model):
    """(caller, trunk): caller applies lm_head; trunk owns embed_tokens and layers."""
    caller = getattr(model, "language_model", model)
    trunk = getattr(caller, "model", caller)
    return caller, trunk


def _copy_containers(state):
    """A cache state with its own lists. mlx-lm 0.32 nests the live list of ArraysCache one level
    down, and the layers replace its elements in place. The arrays are shared: a recurrent layer
    puts a new array into the slot, and KVCache writes only past the committed offset."""
    if isinstance(state, (list, tuple)):
        return [_copy_containers(x) for x in state]
    return state


def _snapshot(cache):
    """Per-layer committed state. `state` covers both KV layers (keys/values + offset, whose
    length is derived from the stored arrays) and recurrent layers' array lists.

    Supported cache shapes: any layer cache exposing a list/tuple `.state` (KVCache,
    QuantizedKVCache, ArraysCache), offset-only caches as a fallback, and None slots.
    A cache kind outside those shapes snapshots as None and is left untouched on restore —
    its speculative writes then persist, which is detectable only as a parity failure."""
    snap = []
    for c in cache:
        if c is None:
            snap.append(None)
        elif hasattr(c, "state") and isinstance(getattr(c, "state", None), (list, tuple)):
            snap.append(("state", _copy_containers(c.state)))
        elif hasattr(c, "offset"):
            snap.append(("offset", c.offset))
        else:
            snap.append(None)
    return snap


def _restore(cache, snap):
    for c, saved in zip(cache, snap):
        if saved is None:
            continue
        kind, value = saved
        if kind == "offset":
            c.offset = value
        else:
            c.state = _copy_containers(value)


@contextlib.contextmanager
def _all_visible(trunk):
    """Draft queries see the whole prefix and block: null out the trunk's causal mask."""
    mod = sys.modules[type(trunk).__module__]
    fn = getattr(mod, "create_attention_mask", None)
    if fn is None:
        yield
        return
    mod.create_attention_mask = lambda *a, **k: None
    try:
        yield
    finally:
        mod.create_attention_mask = fn


def decode(
    model,
    tokenizer,
    prefix,
    adapter: SoloSpecAdapter,
    width: int = 32,
    max_new_tokens: int = 128,
    mask_token: str = None,
    sampler=None,
    on_round=None,
):
    """Two-pass SoloSpec decode: adapter-drafted block, frozen-base causal verification.

    `prefix` is a 1-D int array of committed prompt tokens. `sampler` maps a 1-D logits row to a
    token id (default: greedy argmax). Under a sampler, verification draws the target token at each
    position and follows the proposal only when the draw matches it, so the emitted stream is what
    unsteered decoding emits for the same draws.

    Each round snapshots every layer's committed state; the draft and verify passes both run on a
    boundary they roll back, then `proposal[:count]` replays once to advance KV and recurrent
    (e.g. GatedDeltaNet) state by exactly the committed tokens. A fully-accepted round already holds
    the committed state and skips the replay.
    """
    from mlx_lm.models.cache import make_prompt_cache

    mask_token = mask_token or adapter.mask_token
    mask_id = tokenizer.convert_tokens_to_ids(mask_token)
    if tokenizer.convert_ids_to_tokens(mask_id) != mask_token:
        raise ValueError(f"the tokenizer has no {mask_token} token")
    stops = stop_ids(model, tokenizer)
    if sampler is None:
        sampler = lambda row: int(mx.argmax(row))

    caller, trunk = _split(model)
    embed = trunk.embed_tokens
    cache = make_prompt_cache(model)

    def block(pending, verifier=None, count=0):
        ids = mx.full((width, TOPK_CARRY), mask_id, dtype=mx.int32)
        w = mx.zeros((width, TOPK_CARRY), dtype=mx.float32)
        ids[0, 0] = pending
        w[:, 0] = 1.0
        carry = width - count - 1
        if verifier is not None and carry > 0:
            tail = verifier[count : width - 1].astype(mx.float32)
            tail[:, mask_id] = -mx.inf
            inds = mx.argsort(-tail, axis=-1)[:, :TOPK_CARRY]
            vals = mx.take_along_axis(tail, inds, axis=-1)
            ids[1 : 1 + carry] = inds.astype(mx.int32)
            w[1 : 1 + carry] = mx.softmax(vals, axis=-1)
        emb = embed(ids)
        return (emb * mx.expand_dims(w.astype(emb.dtype), -1)).sum(axis=-2)

    def forward(token_ids=None, embeddings=None):
        return caller(
            mx.zeros((1, 1), dtype=mx.int32) if token_ids is None else token_ids,
            cache,
            input_embeddings=embeddings,
        )[0]

    adapter.enabled = False
    tail = forward(token_ids=mx.array(prefix)[None])[-1]
    emitted_all, rounds = [], []
    pending, verifier, count = sampler(tail), None, 0
    terminal = None

    while len(emitted_all) < max_new_tokens:
        if pending in stops:
            terminal = pending
            break
        snap = _snapshot(cache)
        adapter.enabled = True
        try:
            with _all_visible(trunk):
                draft = forward(embeddings=block(pending, verifier, count)[None])
        finally:
            adapter.enabled = False
        _restore(cache, snap)
        draft = draft.astype(mx.float32)
        draft[:, mask_id] = -1e4
        proposal = mx.argmax(draft, axis=-1).tolist()
        proposal[0] = pending

        n = len(proposal)
        verifier = forward(token_ids=mx.array([proposal]))
        accepted, nxt = 0, None
        for j in range(n - 1):
            draw = sampler(verifier[j])
            if proposal[j + 1] != draw:
                nxt = draw
                break
            accepted += 1
        if nxt is None:
            nxt = sampler(verifier[accepted])
        count = 1 + accepted
        if count < n:
            _restore(cache, snap)
            forward(token_ids=mx.array([proposal[:count]]))

        remaining = max_new_tokens - len(emitted_all)
        emitted = proposal[: min(count, remaining)]
        for i, t in enumerate(emitted):
            if t in stops:
                emitted, terminal = emitted[:i], t
                break
        if terminal is None and count < remaining and nxt in stops:
            terminal = nxt
        rounds.append(Round(proposal, emitted, accepted, nxt))
        emitted_all.extend(emitted)
        if on_round is not None:
            on_round(rounds[-1])
        if terminal is not None:
            break
        pending = nxt
    return Result(emitted_all, rounds, terminal)
