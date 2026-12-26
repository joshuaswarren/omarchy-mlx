"""SoloSpec / FuseSpec self-speculation: a row-gated LoRA drafts on the frozen base, the base verifies.

Two schedules share one adapter and one lossless contract (every committed token is a prediction of
the frozen base, LoRA off):

* **Fused, single pass** (NVIDIA FuseSpec, arXiv:2612.37709, `M = 1`): one backbone pass holds the
  verification rows of the current proposal (LoRA off, `h_t = 0`, causal) and one drafting block of
  `width` query rows for the next round (LoRA on, `h_t = 1`, bidirectional inside the block). The
  block is prepared from a predicted accepted prefix `k_hat`; its rows sit at the logical positions
  `k_hat + 1 .. k_hat + width` and see the cache, the first `k_hat` verification rows and their own
  block only (Eq. 25). Query rows that overlap the current proposal start from a top-64 mixture of
  the draft's own distribution instead of the mask embedding (Eq. 16). After verification the KV
  cache is trimmed to the accepted rows, so nothing is replayed. The paper's micro-verifier,
  dynamic program and bigram head are not implemented: `k_hat` comes from draft confidence.
* **Sequential, two pass** (NVIDIA SoloSpec, NVlabs/SoloSpec `pytorch/solospec/rollout.py`): the
  adapter drafts a block, then the base verifies it, both on a boundary snapshot they roll back, and
  the committed tokens replay once. This is the only schedule for hybrid trunks: a recurrent layer
  (e.g. GatedDeltaNet in Qwen3.5) runs its rows in order and its state cannot be trimmed by count,
  so a drafting block cannot share a pass with verification rows there.

`decode` picks the fused schedule when the trunk is attention-only over plain KV caches and the
sequential one otherwise. The LiteTree tree schedule is not part of this module.
"""

import contextlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

TOPK_CARRY = 8
SOFT_TAIL_TOPK = 64
CONFIDENT = 0.5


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
    """A linear plus a switchable `scale * x @ A^T @ B^T` delta (PEFT LoRA, inference mode).

    `owner.enabled` adds the delta to every row. Otherwise `owner.draft_from = n` is the row gate
    of a fused pass: rows `n..` (the drafting block, `h_t = 1`) get the delta and rows `..n` (the
    verification rows, `h_t = 0`) are the inner layer's output, untouched."""

    def __init__(self, inner, a, b, scale, owner):
        super().__init__()
        self.inner = inner
        self.a = a
        self.b = b
        self.scale = scale
        self.owner = owner

    def _delta(self, x, dtype):
        return ((x @ self.a.T) @ self.b.T * self.scale).astype(dtype)

    def __call__(self, x):
        y = self.inner(x)
        if self.owner.enabled:
            return y + self._delta(x, y.dtype)
        n = self.owner.draft_from
        if n is not None and x.shape[-2] > n:
            drafted = y[..., n:, :] + self._delta(x[..., n:, :], y.dtype)
            y = mx.concatenate([y[..., :n, :], drafted], axis=-2)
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
        self.draft_from = None  # row gate: first drafting row of a fused pass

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
        self.draft_from = None
        return self

    def detach(self):
        for parent, attr, original in self.hooks:
            setattr(parent, attr, original)
        self.hooks.clear()
        self.enabled = False
        self.draft_from = None


@dataclass
class Round:
    proposal: list
    emitted: list
    accepted: int
    bonus: int
    prefix: int = None  # fused schedule: the prefix length k_hat the next block was drafted from


@dataclass
class Result:
    tokens: list
    rounds: list
    terminal: object = None
    schedule: str = "sequential"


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


@contextlib.contextmanager
def _full_logits():
    """The mlx-omarchy last-logits patch returns only the final row of a cached call. Both
    schedules read every row, so ask for all of them while a decode runs."""
    key = "MLX_OMARCHY_FULL_LOGITS"
    before = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = before


def fused_mask(cached, verify, block, prefix):
    """FuseSpec Eq. 25 for one drafting block: a boolean (verify + block, cached + verify + block)
    mask, True where the query row may attend to the key.

    Verification row i sees the cache and verification rows 1..i. A drafting row sees the cache,
    verification rows 1..prefix and every row of its block; it does not see the verification rows
    after `prefix`, and no verification row sees a drafting row."""
    if not 1 <= prefix <= verify:
        raise ValueError(f"prefix {prefix} is outside 1..{verify}")
    rows = verify + block
    query = mx.arange(rows)[:, None]
    key = mx.arange(cached + rows)[None] - cached  # < 0: the cache; 0..verify-1: verification rows
    causal = key <= query
    drafting = (key < prefix) | (key >= verify)
    return mx.where(query < verify, causal, drafting)


def soft_tail(embed, probs, topk=SOFT_TAIL_TOPK):
    """FuseSpec Eq. 16: one query embedding per row of `probs` (rows, vocab), the mixture of its
    `topk` most probable tokens' input embeddings weighted by their renormalised draft probability.
    The caller zeroes the mask token's probability first. No parameters; gradients stop here."""
    k = min(topk, probs.shape[-1])
    inds = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
    w = mx.take_along_axis(probs, inds, axis=-1)
    w = w / mx.maximum(w.sum(axis=-1, keepdims=True), 1e-30)
    emb = embed(inds.astype(mx.int32))
    return mx.stop_gradient((emb * mx.expand_dims(w.astype(emb.dtype), -1)).sum(axis=-2))


def block_queries(embed, mask_row, width, tail_q, verify, prefix):
    """The `width` query rows of a block drafted from `prefix`, at logical positions
    prefix+1 .. prefix+width. Positions the current proposal covers (<= `verify`) start from its
    draft distribution (`tail_q[i]` belongs to position 2 + i); the new ones start from the mask."""
    queries = mx.repeat(mask_row, width, axis=0)
    overlap = min(verify - prefix, width)
    if overlap <= 0:
        return queries
    soft = soft_tail(embed, tail_q[prefix - 1 : prefix - 1 + overlap])
    return mx.concatenate([soft.astype(queries.dtype), queries[overlap:]], axis=0)


def confident_prefix(confidence, threshold=CONFIDENT):
    """Predicted accepted length without a micro-verifier: the authoritative first token plus the
    leading draft tokens whose draft probability reaches `threshold`."""
    k = 1
    for c in confidence:
        if c < threshold:
            break
        k += 1
    return k


class _SplitRoPE:
    """Rotates rows `..rows` at the cache offset and rows `rows..` from `offset + prefix`: the
    drafting block's logical positions follow the predicted prefix, not the verification rows.

    Carries `_original` and no `dims`, the mark mlx-omarchy's attention patches read to keep a
    wrapped RoPE off their fused rope kernels."""

    def __init__(self, inner, rows, prefix):
        self._original = inner
        self.rows = rows
        self.prefix = prefix
        self.calls = 0

    def __call__(self, x, offset=0):
        self.calls += 1
        head = self._original(x[..., : self.rows, :], offset=offset)
        tail = self._original(x[..., self.rows :, :], offset=offset + self.prefix)
        return mx.concatenate([head, tail], axis=-2)


def _unfusable(trunk, cache):
    """Why this trunk cannot run the fused schedule, or None when it can.

    The fused pass needs every layer to be an attention layer whose RoPE and mask it can steer, and
    every layer cache to be a plain KVCache it can trim to the accepted rows. A recurrent layer
    (GatedDeltaNet) fails both: it consumes its rows in order, so a drafting block would run on the
    state left by the unaccepted verification rows, and its state has no per-token trim."""
    from mlx_lm.models.cache import KVCache

    if getattr(sys.modules[type(trunk).__module__], "create_attention_mask", None) is None:
        return "the trunk builds its attention mask out of reach"
    layers = getattr(trunk, "layers", None)
    if not layers or len(layers) != len(cache):
        return "the trunk's layers do not line up with its cache"
    for i, (layer, c) in enumerate(zip(layers, cache)):
        if getattr(layer, "is_linear", False) or getattr(getattr(layer, "self_attn", None), "rope", None) is None:
            return f"layer {i} is not a RoPE attention layer (hybrid or recurrent trunk)"
        if type(c) is not KVCache:
            return f"layer {i}'s cache is {type(c).__name__}, not a KVCache that trims by count"
    return None


@contextlib.contextmanager
def _fused_pass(trunk, adapter, mask, rows, prefix):
    """One fused pass: the Eq. 25 mask, split positions and the row gate, all put back after.

    Yields a callable that says, after the forward, whether the trunk asked for the mask and every
    attention layer rotated through the split RoPE. A trunk that did neither ran the block with
    its own mask or positions, and its verification rows cannot be trusted."""
    mod = sys.modules[type(trunk).__module__]
    fn = mod.create_attention_mask
    attns = [layer.self_attn for layer in trunk.layers]
    ropes = [a.rope for a in attns]
    split = [_SplitRoPE(r, rows, prefix) for r in ropes]
    asked = []

    def steered(*a, **k):
        asked.append(True)
        return mask

    mod.create_attention_mask = steered
    for a, r in zip(attns, split):
        a.rope = r
    adapter.draft_from = rows
    try:
        yield lambda: bool(asked) and all(r.calls for r in split)
    finally:
        adapter.draft_from = None
        for a, r in zip(attns, ropes):
            a.rope = r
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
    fused=None,
    prefix_policy=None,
):
    """Self-speculative decode: adapter-drafted blocks, frozen-base causal verification.

    `prefix` is a 1-D int array of committed prompt tokens. `sampler` maps a 1-D logits row to a
    token id (default: greedy argmax). Under a sampler, verification draws the target token at each
    position and follows the proposal only when the draw matches it, so the emitted stream is what
    unsteered decoding emits for the same draws.

    `fused=None` runs the single-pass fused schedule where the trunk allows it and the sequential
    two-pass schedule elsewhere (hybrid GatedDeltaNet trunks, or a trunk whose first fused pass did
    not take the mask and positions it was given). A drafter that overflows turns the verification
    rows of its pass into NaN; that pass is dropped and the rest of the decode is sequential, and
    `Result.schedule` says "sequential". `fused=False` forces the sequential schedule;
    `fused=True` raises instead of falling back. `Result.schedule` names the one used.

    Fused schedule, per round: verification rows for the proposal (first token authoritative) and
    one block of `width` drafting rows prepared from the predicted prefix `k_hat`, at most
    `2 * width` rows. `prefix_policy` gives `k_hat`: an int for a fixed prefix, or a callable from
    the list of draft probabilities of proposal tokens 2.. to a length (default
    `confident_prefix`); it is clamped to 1..len(proposal). When the accepted length reaches
    `k_hat`, the block's rows past the accepted position become the next proposal; otherwise the
    next round verifies the one authoritative token and drafts afresh. The KV cache is trimmed to
    the accepted rows after each pass and nothing replays.

    Sequential schedule, per round: snapshots every layer's committed state; the draft and verify
    passes both run on a boundary they roll back, then `proposal[:count]` replays once to advance
    KV and recurrent (e.g. GatedDeltaNet) state by exactly the committed tokens. A fully-accepted
    round already holds the committed state and skips the replay.
    """
    from mlx_lm.models.cache import make_prompt_cache

    mask_token = mask_token or adapter.mask_token
    mask_id = tokenizer.convert_tokens_to_ids(mask_token)
    if tokenizer.convert_ids_to_tokens(mask_id) != mask_token:
        raise ValueError(f"the tokenizer has no {mask_token} token")
    stops = stop_ids(model, tokenizer)
    from .spec_verify_batch import verify_greedy

    greedy = sampler is None
    if greedy:
        sampler = lambda row: int(mx.argmax(row))
    if width < 1:
        raise ValueError("width must be at least 1")

    caller, trunk = _split(model)
    embed = trunk.embed_tokens
    cache = make_prompt_cache(model)
    why_not = _unfusable(trunk, cache)
    if fused and why_not:
        raise ValueError(f"the fused schedule cannot run on this model: {why_not}")
    use_fused = why_not is None if fused is None else bool(fused)

    if prefix_policy is None:
        prefix_policy = confident_prefix
    fixed_prefix = isinstance(prefix_policy, int)

    def forward(token_ids=None, embeddings=None):
        return caller(
            mx.zeros((1, 1), dtype=mx.int32) if token_ids is None else token_ids,
            cache,
            input_embeddings=embeddings,
        )[0]

    def verify(proposal, logits, *, reject_nan=False):
        """(accepted draft tokens, first unmatched target token), or None for a bad pass."""
        if greedy:
            return verify_greedy(proposal, logits, reject_nan=reject_nan)
        if reject_nan and mx.isnan(logits).any().item():
            return None
        # User samplers may consume RNG or have side effects. Draw only until
        # the first rejection (or the bonus), in the original row order.
        accepted, nxt = 0, None
        for j in range(len(proposal) - 1):
            draw = sampler(logits[j])
            if proposal[j + 1] != draw:
                nxt = draw
                break
            accepted += 1
        if nxt is None:
            nxt = sampler(logits[accepted])
        return accepted, nxt

    emitted_all, rounds = [], []
    state = {"terminal": None, "schedule": "fused" if use_fused else "sequential"}

    def commit(proposal, accepted, nxt, k_hat=None):
        """Record a verified round. True when decoding ends here."""
        count = 1 + accepted
        remaining = max_new_tokens - len(emitted_all)
        emitted = proposal[: min(count, remaining)]
        for i, t in enumerate(emitted):
            if t in stops:
                emitted, state["terminal"] = emitted[:i], t
                break
        if state["terminal"] is None and count < remaining and nxt in stops:
            state["terminal"] = nxt
        rounds.append(Round(proposal, emitted, accepted, nxt, k_hat))
        emitted_all.extend(emitted)
        if on_round is not None:
            on_round(rounds[-1])
        return state["terminal"] is not None

    def sequential(pending):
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

        verifier, count = None, 0
        while len(emitted_all) < max_new_tokens:
            if pending in stops:
                state["terminal"] = pending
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

            verifier = forward(token_ids=mx.array([proposal]))
            accepted, nxt = verify(proposal, verifier)
            count = 1 + accepted
            if count < len(proposal):
                _restore(cache, snap)
                forward(token_ids=mx.array([proposal[:count]]))
            if commit(proposal, accepted, nxt):
                break
            pending = nxt

    def fused_rounds(pending):
        mask_row = embed(mx.array([mask_id], dtype=mx.int32))
        proposal, tail_q = [pending], None  # tail_q[i]: the draft distribution of proposal[1 + i]
        confidence = []
        while len(emitted_all) < max_new_tokens:
            if proposal[0] in stops:
                state["terminal"] = proposal[0]
                break
            n = len(proposal)
            predicted = prefix_policy if fixed_prefix else prefix_policy(confidence)
            k_hat = min(max(int(predicted), 1), n)

            queries = block_queries(embed, mask_row, width, tail_q, n, k_hat)
            rows = mx.concatenate([embed(mx.array(proposal, dtype=mx.int32)), queries], axis=0)

            cached = cache[0].offset
            snap = None if rounds else _snapshot(cache)
            with _fused_pass(trunk, adapter, fused_mask(cached, n, width, k_hat), n, k_hat) as steered:
                out = forward(embeddings=rows[None])
            if not steered():
                why = "the trunk did not use the fused mask and positions"
                if fused or rounds:
                    raise RuntimeError(f"the fused schedule cannot run on this model: {why}")
                _restore(cache, snap)
                state["schedule"] = "sequential"
                return sequential(proposal[0])
            verified = verify(proposal, out[:n], reject_nan=True)
            if verified is None:
                # The mask gives a drafting row the weight 0, and 0 * Inf or 0 * NaN is NaN: a
                # draft that overflows in this pass reaches the verification rows. A separate
                # drafting pass cannot do that, so drop every row and go on with two passes.
                if fused:
                    raise RuntimeError("the fused schedule cannot run on this model: its verification rows are NaN")
                for c in cache:
                    c.trim(n + width)
                state["schedule"] = "sequential"
                return sequential(proposal[0])
            accepted, nxt = verified
            count = 1 + accepted
            for c in cache:  # keep the accepted verification rows, drop the rest and the block
                c.trim(n + width - count)

            if commit(proposal, accepted, nxt, k_hat) or len(emitted_all) >= max_new_tokens:
                break
            # Block row r drafts logical position k_hat + 1 + r. The base's own token fills
            # position count + 1; the rows after it are the next proposal's draft tokens.
            first = count - k_hat + 1
            if k_hat <= count and first < width:
                # Only the carried rows need a distribution. Read their IDs and
                # confidences together before handing the next block to the policy.
                draft = out[n + first :].astype(mx.float32)
                draft[:, mask_id] = -mx.inf
                tail_q = mx.softmax(draft, axis=-1)
                ids = mx.argmax(tail_q, axis=-1)
                if not fixed_prefix:
                    scores = mx.max(tail_q, axis=-1)
                    mx.eval(ids, scores)
                    confidence = scores.tolist()
                proposal = [nxt] + ids.tolist()
            else:
                proposal, tail_q, confidence = [nxt], None, []

    adapter.enabled = False
    adapter.draft_from = None
    with _full_logits():
        pending = sampler(forward(token_ids=mx.array(prefix)[None])[-1])
        (fused_rounds if use_fused else sequential)(pending)
    return Result(emitted_all, rounds, state["terminal"], state["schedule"])
