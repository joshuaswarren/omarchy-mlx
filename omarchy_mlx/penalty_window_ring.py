"""Sliding repetition-penalty window with an O(1) slot-lookup ring.

Repetition and frequency penalties apply over the last ``window`` tokens
of every decode session. The straightforward shape rebuilds the window's
frequency map from the raw history every step - ``Counter(hist[-W:])`` is
an O(W) slice + hash per session per token generated, and per-token
``token in hist[-W:]`` probes are a second O(W) scan. Across a multi-agent
batch that is ``sessions * steps * W`` element visits even though each step
changes only two slots: one token enters the window, one leaves.

``PenaltyWindowRing`` keeps the window in a fixed-capacity ring whose
write cursor is the only moving part, plus a per-token count table
maintained incrementally:

- ``push`` is O(1): decrement the evicted slot's count (when the ring is
  full) and increment the new token's - two dict probes, no scan;
- ``count`` / ``contains`` are O(1) dict probes against the table;
- ``frequencies`` hands the penalty loop the live map - the step pays for
  the one update, never for the window.

``NaivePenaltyWindow`` ships the rescan-every-step path as the honest
baseline: the ring and the baseline expose the same API and the tests pin
identical presence, counts and frequency maps at every step of every
session, including ring rollover, duplicate-token decays, and histories
longer than the window.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def _check_int(name: str, x: Any, minimum: int) -> int:
    if not isinstance(x, int) or isinstance(x, bool) or x < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {x!r}")
    return x


def _check_token(tok: Any) -> int:
    if not isinstance(tok, int) or isinstance(tok, bool) or tok < 0:
        raise ValueError(f"token must be an int >= 0, got {tok!r}")
    return tok


class NaivePenaltyWindow:
    """The baseline: keep the raw history, rescan the tail for every
    query - ``count``/``contains`` slice and scan the last ``window``
    tokens, ``frequencies`` rebuilds the whole map each call."""

    def __init__(self, window: int):
        self.window = _check_int("window", window, 1)
        self.hist: list[int] = []

    def push(self, tok: int) -> None:
        self.hist.append(_check_token(tok))

    def _tail(self) -> list[int]:
        return self.hist[-self.window:]

    def contains(self, tok: int) -> bool:
        return tok in self._tail()

    def count(self, tok: int) -> int:
        return self._tail().count(tok)

    def frequencies(self) -> dict[int, int]:
        return dict(Counter(self._tail()))

    def __len__(self) -> int:
        return min(len(self.hist), self.window)


class PenaltyWindowRing:
    """Ring slot table + incrementally maintained per-token counts.

    ``ring`` is the raw slot array (oldest slot is at ``pos`` once full);
    ``counts`` maps live token -> multiplicity inside the window and is
    the penalty loop's frequency source. Both are what the naive window
    derives from ``hist[-W:]`` - identical content, O(1) upkeep.
    """

    def __init__(self, window: int):
        self.window = _check_int("window", window, 1)
        self.ring: list[int] = [0] * window
        self.pos = 0
        self.size = 0
        self.counts: dict[int, int] = {}

    def push(self, tok: int) -> None:
        _check_token(tok)
        counts = self.counts
        if self.size == self.window:
            evicted = self.ring[self.pos]
            left = counts[evicted] - 1
            if left:
                counts[evicted] = left
            else:
                del counts[evicted]
        else:
            self.size += 1
        self.ring[self.pos] = tok
        self.pos = (self.pos + 1) % self.window
        counts[tok] = counts.get(tok, 0) + 1

    def contains(self, tok: int) -> bool:
        return tok in self.counts

    def count(self, tok: int) -> int:
        return self.counts.get(tok, 0)

    def frequencies(self) -> dict[int, int]:
        return dict(self.counts)

    def __len__(self) -> int:
        return self.size
