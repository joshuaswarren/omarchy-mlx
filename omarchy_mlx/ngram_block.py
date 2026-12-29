"""Incremental no-repeat-n-gram blocking for the decode loop (Joshua #17938, Track 3).

Repetition guards like HuggingFace's ``no_repeat_ngram_size`` ban every token
that would complete a previously-seen n-gram: after history ``h``, the banned
set is ``{ h[i+n-1] : h[i:i+n-1] == h[-(n-1):] }``. The straightforward shape
rescans the whole history on every step — O(len) per query per session, so a
batch pays ``sessions * steps * len`` element visits even though each step
changes exactly one n-gram.

``NgramBlockTable`` keeps the fanout live: ``fanout`` maps an (n-1)-gram to the
count of times each next token followed it, so ``banned()`` is one dict probe
and ``push`` adds exactly one entry. A per-session ``journal`` records which
(key, token) each push inserted, so ``pop()`` restores the exact pre-push
state — the rollback a speculative-decode partial accept needs when it drops
draft tokens.

Reference semantics, pure Python, no mlx import:

1. Parity. ``banned()`` equals ``NaiveNgramBlock.banned()`` at every step:
   a token is banned iff its count under the trailing (n-1)-gram is positive,
   which is exactly the naive rescan's answer verbatim.
2. Exact rollback. ``pop()`` decrements the journal entry its ``push`` wrote
   and nothing else — a ban only disappears when its last occurrence rolls
   back, so n-grams seen k times keep their ban until all k sources unwind.
3. Seed parity. ``seed(ids)`` indexes a prefilled prompt to the identical
   state pushes would reach — it is one ``push`` call per token, a
   convenience over the same live state, not a faster path.
4. Bounded state. ``fanout`` holds at most ``len(hist)`` keys and
   ``journal`` exactly ``len(hist)`` entries; no auxiliary growth per step.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def _check_int(name, value, minimum):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name}: expected an int >= {minimum}, got {value!r}")
    return value


def _check_token(tok):
    if not isinstance(tok, int) or isinstance(tok, bool) or tok < 0:
        raise ValueError(f"token: expected an int >= 0, got {tok!r}")
    return tok


class NaiveNgramBlock:
    """The rescan-every-step baseline: raw history, fanout rebuilt per query."""

    def __init__(self, n):
        self.n = _check_int("n", n, 2)
        self.hist = []

    def push(self, tok):
        self.hist.append(_check_token(tok))

    def pop(self):
        if not self.hist:
            raise IndexError("pop on empty history")
        self.hist.pop()

    def seed(self, ids):
        for tok in ids:
            self.push(tok)

    def banned(self):
        """Next tokens that would recreate a seen n-gram — full rescan."""
        n = self.n
        if len(self.hist) < n:
            return frozenset()
        prefix = tuple(self.hist[-(n - 1):])
        return frozenset(
            self.hist[i + n - 1]
            for i in range(len(self.hist) - n + 1)
            if tuple(self.hist[i:i + n - 1]) == prefix
        )


class NgramBlockTable:
    """Live fanout counts + rollback journal for one decode session.

    ``fanout`` maps each (n-1)-gram to ``{next token: occurrences}`` — a
    multiplicity count, not a set, so a ban survives until every occurrence
    that earned it has been pushed or unwound. ``journal`` stacks the
    (key, token) pair each ``push`` inserted so ``pop`` can unwind it.
    """

    def __init__(self, n):
        self.n = _check_int("n", n, 2)
        self.hist: List[int] = []
        # (n-1)-gram tuple -> {next token: occurrence count}
        self.fanout: Dict[Tuple[int, ...], Dict[int, int]] = {}
        # One entry per push: (key, token) or None when the push completed
        # no n-gram (history still shorter than n).
        self.journal: List[Optional[Tuple[Tuple[int, ...], int]]] = []

    def _ban_key(self):
        """The (n-1)-gram that a candidate token would complete, or None."""
        if len(self.hist) < self.n - 1:
            return None
        return tuple(self.hist[-(self.n - 1):])

    def banned(self):
        """Tokens banned as the next sample — one dict probe."""
        key = self._ban_key()
        if key is None:
            return frozenset()
        return frozenset(self.fanout.get(key, ()))

    def push(self, tok):
        """One committed token. O(1): increments one fanout count if it
        completes an n-gram, and journals it for rollback."""
        _check_token(tok)
        key = self._ban_key()
        if key is not None:
            followers = self.fanout.setdefault(key, {})
            followers[tok] = followers.get(tok, 0) + 1
            self.journal.append((key, tok))
        else:
            self.journal.append(None)
        self.hist.append(tok)

    def seed(self, ids):
        """Index a whole prompt to the identical state pushes would reach."""
        for tok in ids:
            self.push(tok)

    def pop(self):
        """Roll back the last pushed token and the fanout count it added."""
        if not self.hist:
            raise IndexError("pop on empty history")
        entry = self.journal.pop()
        self.hist.pop()
        if entry is None:
            return
        key, tok = entry
        followers = self.fanout.get(key)
        if followers is None:
            return
        left = followers.get(tok, 0) - 1
        if left > 0:
            followers[tok] = left
        else:
            followers.pop(tok, None)
            if not followers:
                del self.fanout[key]
