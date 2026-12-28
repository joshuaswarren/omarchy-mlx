# SPDX-License-Identifier: MIT
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
"""DFlash2 suffix drafting for speculative decoding.

A small model proposes a suffix of 3–5 tokens after the verified anchor in
one call (a DFlash2 block, not a token-by-token draft forward). The target
scores ``[anchor] + drafts`` in a single forward. Draft tokens that match
the target's greedy prediction are accepted; the target's prediction at the
first mismatch is the bonus token, already paid for by that forward.
Rejected drafts are rolled back. Emitted tokens match greedy target decode.

``decode`` is the integrated loop: one target prefill, then one target
verify per suffix round. ``dflash2_generate_step`` calls ``propose_suffix``
when a ``suffix_model`` is passed (or attached to the drafter), so the
Inkling-2 DFlash2 loop uses the same proposal contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

DRAFT_MIN = 3
DRAFT_MAX = 5
# Drafters see a bounded tail. An order-n table only reads the last n tokens;
# a decoder-only small model must not rescan the whole prompt every step.
SUFFIX_CONTEXT = 512


class SuffixDrafter(Protocol):
    """Small model: one ``propose`` call returns the whole suffix block."""

    def propose(self, context: Sequence[int], k: int) -> Sequence[int]:
        """Return exactly ``k`` candidate token ids following ``context``."""


class Target(Protocol):
    """Greedy target with a cache the verify window advances.

    ``prefill`` scores ``prompt`` and returns the first generated token. That
    token is not yet fed as an input. ``verify`` feeds ``window`` (the anchor
    plus drafted suffix) and returns one greedy next-token per position.
    ``rollback(n)`` drops the last ``n`` fed tokens after a rejected tail.
    """

    def prefill(self, prompt: Sequence[int]) -> int: ...

    def verify(self, window: Sequence[int]) -> Sequence[int]: ...

    def rollback(self, n_tokens: int) -> None: ...


def clamp_draft_k(k: int) -> int:
    """Snap a requested draft count onto the 3–5 suffix contract."""
    k = int(k)
    if k < DRAFT_MIN:
        return DRAFT_MIN
    if k > DRAFT_MAX:
        return DRAFT_MAX
    return k


def propose_suffix(model: SuffixDrafter, context: Sequence[int], k: int) -> list[int]:
    """One small-model call: exactly ``k`` suffix ids, ``k`` in 3..5.

    The model is invoked once. Chaining inside ``propose`` is the drafter's
    business; the decode step does not call it per token.
    """
    k = int(k)
    if k < DRAFT_MIN or k > DRAFT_MAX:
        raise ValueError(f"DFlash2 suffix drafts are {DRAFT_MIN}-{DRAFT_MAX} tokens, got {k}")
    if not context:
        raise ValueError("suffix drafting needs a non-empty context")
    ctx = list(context)
    if len(ctx) > SUFFIX_CONTEXT:
        ctx = ctx[-SUFFIX_CONTEXT:]
    drafts = [int(tok) for tok in model.propose(ctx, k)]
    if len(drafts) != k:
        raise ValueError(f"suffix model returned {len(drafts)} tokens, expected {k}")
    if any(tok < 0 for tok in drafts):
        raise ValueError("suffix drafts must be nonnegative token ids")
    return drafts


def accept_prefix(drafts: Sequence[int], preds: Sequence[int]) -> int:
    """Longest prefix of ``drafts`` matching target predictions.

    ``preds[i]`` is the greedy token after the verify window's ``i``-th
    position (``window = [anchor] + drafts``). Comparison stops at the first
    mismatch. ``preds[n]`` is the bonus token and is not part of the count.
    """
    n = 0
    limit = min(len(drafts), len(preds))
    while n < limit and preds[n] == drafts[n]:
        n += 1
    return n


class MarkovSuffixModel:
    """Order-n Markov suffix drafter. One table lookup chain per ``propose``.

    The table stores the mode of each observed context. A deterministic
    language fitted on its own transitions drafts that language exactly, which
    is the small-model side of a lossless speculative check.
    """

    def __init__(self, order: int = 2):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = int(order)
        self._counts: dict[tuple[int, ...], dict[int, int]] = {}
        self._fallback = 0
        self.calls = 0

    def learn(self, context: Sequence[int], nxt: int) -> None:
        ctx = list(context)
        nxt = int(nxt)
        if not ctx:
            self._fallback = nxt
            return
        self._fallback = nxt
        for n in range(1, min(self.order, len(ctx)) + 1):
            key = tuple(ctx[-n:])
            bucket = self._counts.setdefault(key, {})
            bucket[nxt] = bucket.get(nxt, 0) + 1

    def fit(self, tokens: Sequence[int]) -> "MarkovSuffixModel":
        toks = [int(t) for t in tokens]
        for i in range(len(toks) - 1):
            self.learn(toks[: i + 1], toks[i + 1])
        return self

    def fit_rule(self, rule, vocab: int) -> "MarkovSuffixModel":
        """Learn ``rule(left, right) -> next`` for every order-2 pair.

        ``rule`` takes the two preceding token ids. Order-1 keys are filled
        with the same outcomes so a short context still drafts.
        """
        if self.order < 2:
            raise ValueError("fit_rule requires order >= 2")
        vocab = int(vocab)
        for left in range(vocab):
            for right in range(vocab):
                self.learn([left, right], int(rule(left, right)))
        return self

    def _predict(self, context: Sequence[int]) -> int:
        ctx = list(context)
        for n in range(min(self.order, len(ctx)), 0, -1):
            bucket = self._counts.get(tuple(ctx[-n:]))
            if bucket:
                return max(bucket.items(), key=lambda item: (item[1], -item[0]))[0]
        return self._fallback

    def propose(self, context: Sequence[int], k: int) -> list[int]:
        self.calls += 1
        ctx = list(context)
        out = []
        for _ in range(int(k)):
            tok = self._predict(ctx)
            out.append(tok)
            ctx.append(tok)
        return out


@dataclass
class DecodeStats:
    """One speculative decode. ``acceptance_rate`` is accepted/drafted tokens."""

    tokens: list[int]
    drafted: int = 0
    accepted: int = 0
    rounds: int = 0
    target_calls: int = 0
    draft_lengths: list[int] = field(default_factory=list)
    # Synthetic latency: each target prefill/verify adds ``call_cost``.
    # Wall-clock is the caller's concern; this is the decode-loop cost model
    # (one target forward per round, independent of how many suffix tokens
    # that forward verifies).
    call_cost: float = 1.0

    @property
    def acceptance_rate(self) -> float:
        if self.drafted == 0:
            return 1.0
        return self.accepted / self.drafted

    @property
    def latency(self) -> float:
        return self.target_calls * self.call_cost


def _as_token(tok: int) -> int:
    tok = int(tok)
    if tok < 0:
        raise ValueError(f"target emitted a negative token id {tok}")
    return tok


def decode_plain(
    prompt: Sequence[int],
    target: Target,
    *,
    max_tokens: int,
    eos: Optional[int] = None,
    call_cost: float = 1.0,
) -> DecodeStats:
    """Greedy decode: one target forward per emitted token."""
    max_tokens = int(max_tokens)
    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0")
    prompt = list(prompt)
    if max_tokens == 0:
        return DecodeStats(tokens=[], call_cost=call_cost)
    if not prompt:
        raise ValueError("prompt must be non-empty")
    anchor = _as_token(target.prefill(prompt))
    tokens = [anchor]
    calls = 1
    while len(tokens) < max_tokens and (eos is None or anchor != eos):
        preds = list(target.verify([anchor]))
        calls += 1
        if len(preds) != 1:
            raise ValueError(f"plain verify returned {len(preds)} preds, expected 1")
        anchor = _as_token(preds[0])
        tokens.append(anchor)
    return DecodeStats(tokens=tokens, target_calls=calls, call_cost=call_cost)


def decode(
    prompt: Sequence[int],
    target: Target,
    drafter: SuffixDrafter,
    *,
    max_tokens: int,
    k: int = 4,
    eos: Optional[int] = None,
    call_cost: float = 1.0,
) -> DecodeStats:
    """Main decode loop with DFlash2 suffix drafting.

    Prefill emits the first token. Each later step asks the small model for
    ``k`` suffix tokens (clamped to 3–5, and to the tokens still needed) and
    verifies them with one target forward. A tail shorter than 3 tokens is
    finished with plain steps so the draft contract is never a 1-token call.
    """
    max_tokens = int(max_tokens)
    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0")
    k = clamp_draft_k(k)
    prompt = list(prompt)
    stats = DecodeStats(tokens=[], call_cost=call_cost)
    if max_tokens == 0:
        return stats
    if not prompt:
        raise ValueError("prompt must be non-empty")

    anchor = _as_token(target.prefill(prompt))
    stats.target_calls += 1
    stats.tokens.append(anchor)
    # Drafter context includes emitted tokens. The target cache does not yet
    # contain ``anchor``; the next verify feeds it.
    context = prompt + [anchor]
    if eos is not None and anchor == eos:
        return stats

    while len(stats.tokens) < max_tokens:
        remain = max_tokens - len(stats.tokens)
        k_step = min(k, remain)
        if k_step < DRAFT_MIN:
            while len(stats.tokens) < max_tokens and (eos is None or stats.tokens[-1] != eos):
                preds = list(target.verify([anchor]))
                stats.target_calls += 1
                if len(preds) != 1:
                    raise ValueError(f"plain tail verify returned {len(preds)} preds, expected 1")
                anchor = _as_token(preds[0])
                stats.tokens.append(anchor)
                context.append(anchor)
            break

        drafts = propose_suffix(drafter, context, k_step)
        stats.rounds += 1
        stats.draft_lengths.append(len(drafts))
        stats.drafted += len(drafts)
        window = [anchor, *drafts]
        preds = [_as_token(p) for p in target.verify(window)]
        stats.target_calls += 1
        if len(preds) != len(window):
            raise ValueError(
                f"verify returned {len(preds)} preds for a {len(window)}-token window"
            )
        n = accept_prefix(drafts, preds)
        stats.accepted += n
        # Fed tokens kept in the target cache: the anchor, plus each accepted
        # draft we actually emit. The bonus is a prediction, not an input.
        fed_keep = 1
        for i in range(n):
            if len(stats.tokens) >= max_tokens:
                break
            tok = drafts[i]
            stats.tokens.append(tok)
            context.append(tok)
            fed_keep += 1
            if eos is not None and tok == eos:
                target.rollback(len(window) - fed_keep)
                return stats
        if len(stats.tokens) >= max_tokens:
            target.rollback(len(window) - fed_keep)
            break
        bonus = preds[n]
        stats.tokens.append(bonus)
        context.append(bonus)
        target.rollback(len(window) - fed_keep)
        anchor = bonus
        if eos is not None and bonus == eos:
            return stats

    if len(stats.tokens) > max_tokens:
        raise RuntimeError("decode emitted more tokens than max_tokens")
    return stats


def attach_suffix_model(dflash, model: SuffixDrafter) -> None:
    """Point an Inkling-2 DFlash2 drafter at a suffix model.

    ``dflash2_generate_step`` reads ``suffix_model`` from the drafter when
    the keyword is omitted, and proposes through ``propose_suffix``.
    """
    dflash.suffix_model = model
