# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Warm-hash table of pre-tokenized prompt prefixes for the serve loops.

A turn of a growing conversation re-renders the whole message history and
re-encodes the whole prompt, so prompt preparation is quadratic in the
number of turns; agents that share a system prompt pay the same encode of
its head on every request. Rendered conversation text is append-only: the
new closed render extends a previous one past the turn-close marker, so
the stored token ids of that marker-bounded prefix can be reused verbatim
and only the new suffix is encoded.

The splice is checked against token ids, never assumed. The stored ids
must END with the boundary string's own tokenization — proving the marker
covered exactly its characters at the tail of the stored render — and the
freshly encoded marker+suffix must BEGIN with those same ids, proving no
merge reached across the boundary into the new text. Both hold for the
control-token markers chat templates close turns with (Ergo's ``<ctrl100>``,
ChatML's ``<|im_end|>``): a special token is matched atomically and never
joins a merge, so ``head_ids + boundary_ids + suffix_ids`` is exactly
``encode(head + boundary + suffix)``. When either check fails — a wrong
boundary string, a template that does not end turns on a marker, an exotic
merge — the table encodes the whole text and the ids stay exact: a wrong
hint costs a miss, never a wrong token.

``tokens(text)`` also returns stored ids verbatim on an exact repeat —
agents issuing an identical prompt pay no encode at all. Entries are an
LRU dict bounded by ``capacity``; a capacity of 0 disables the table.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, List


def encode_rendered(tokenizer, text: str) -> List[int]:
    """Tokenize a rendered prompt with the string route's special-token
    policy. mlx-lm's ``stream_generate`` (0.31.3+) passes
    ``add_special_tokens=False`` when the rendered text already starts with
    ``bos_token``, so a tokenizer whose post-processor inserts BOS cannot
    produce a second one. The warm-prompt array path and its self-check must
    observe the same ids — a default ``encode`` would diverge exactly on
    those tokenizers."""
    bos = getattr(tokenizer, "bos_token", None)
    return tokenizer.encode(
        text, add_special_tokens=bos is None or not text.startswith(bos))


class WarmPrompt:
    """Pre-tokenized prompt prefixes keyed on the rendered text itself.

    ``encode`` maps a string to its token ids (``tokenizer.encode``).
    ``boundary`` is the rendered turn-close marker — a special-token string
    in the template (Ergo: ``"<ctrl100>"``, ChatML: ``"<|im_end|>"``). An
    empty or wrong boundary simply never extends.
    """

    def __init__(self, encode: Callable[[str], List[int]], boundary: str = "", capacity: int = 64):
        self._encode = encode
        self._boundary = boundary
        self._cap = capacity
        self._entries: OrderedDict[str, List[int]] = OrderedDict()
        self._b_ids: List[int] | None = None
        self.hits = 0        # exact-repeat hits: zero encode
        self.extensions = 0  # prefix-extension hits: only the suffix encoded
        self.misses = 0      # full encodes

    def boundary_ids(self) -> List[int]:
        """``encode(boundary)``, computed once (empty without a boundary)."""
        if self._b_ids is None:
            self._b_ids = self._encode(self._boundary) if self._boundary else []
        return self._b_ids

    def ends_on_boundary(self, ids: List[int]) -> bool:
        """The last ids of `ids` are the boundary's own tokenization — so an
        appended generation marker cannot merge into them."""
        b = self.boundary_ids()
        return bool(b) and len(b) <= len(ids) and ids[len(ids) - len(b):] == b

    def _extend(self, text: str) -> List[int] | None:
        """Ids of `text` reused from a stored boundary-ended prefix, or None."""
        b = self.boundary_ids()
        if not b:
            return None
        # Newest entries first: a growing conversation extends the last turn.
        for prev, prev_ids in reversed(self._entries.items()):
            if prev == text or not prev.endswith(self._boundary) or not text.startswith(prev):
                continue
            if not self.ends_on_boundary(prev_ids):
                continue  # the marker did not tokenize atomically at this tail
            tail = self._encode(self._boundary + text[len(prev):])
            if tail[:len(b)] == b:
                return prev_ids[:len(prev_ids) - len(b)] + tail
        return None

    def tokens(self, text: str) -> List[int]:
        """The ids ``encode(text)`` returns, through the warm table."""
        hit = self._entries.get(text)
        if hit is not None:
            self._entries.move_to_end(text)
            self.hits += 1
            return hit
        ids = self._extend(text) if self._boundary else None
        if ids is not None:
            self.extensions += 1
        else:
            ids = self._encode(text)
            self.misses += 1
        self._entries[text] = ids
        self._entries.move_to_end(text)
        while len(self._entries) > self._cap:
            self._entries.popitem(last=False)
        return ids


def probe_warm(tokenizer, template_kwargs=None):
    """``(WarmPrompt, generation-marker ids)`` for the chat loop, or None.

    The live template's turn-close boundary and generation prompt are split
    out by rendering one sentinel message closed and open. HF's
    ``apply_chat_template`` refuses an empty conversation, so the probe
    needs a real message; ``tokenize=False`` is required or the render is
    returned as ids and the text split fails. Any refusal or a template
    that does not compose this way returns None — the caller stays on the
    plain ``apply_chat_template`` path.
    """
    sentinel = " warm-probe"
    probe = [{"role": "user", "content": sentinel}]
    kw = dict(template_kwargs or {})
    closed = tokenizer.apply_chat_template(
        probe, add_generation_prompt=False, tokenize=False, **kw)
    gen = tokenizer.apply_chat_template(
        probe, add_generation_prompt=True, tokenize=False, **kw)
    marker = gen[len(closed):] if gen.startswith(closed) else ""
    boundary = closed.split(sentinel, 1)[1] if marker and sentinel in closed else ""
    if not (marker and boundary):
        return None
    # --chat sends apply_chat_template's ids, and that route tokenizes the
    # render with add_special_tokens=False — the table's encode must match,
    # or a BOS-inserting post-processor adds a token the real ids never had.
    enc = lambda text: tokenizer.encode(text, add_special_tokens=False)
    return WarmPrompt(enc, boundary), enc(marker)
