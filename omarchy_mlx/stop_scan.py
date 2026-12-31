"""Windowed stop-sequence scanning for streaming decode (Joshua #17938, Track 3).

A streaming server checks its stop strings against the response after every
decoded token. The straightforward path accumulates the text and runs
``stop in text`` per stop string per feed, so the check costs
O(accumulated_text x stops) per token — quadratic over a generation. On a
long agent response with a handful of stop phrases that is thousands of
re-scanned characters per token for work only the newest bytes can change.

Reference semantics, pure Python, no mlx import: the text is ``str`` and a
feed is one step's decoded delta (a few characters, like the detokenizer's
last segment). ``feed`` returns ``(stop_index, match_start)`` — which stop
string matched and where it begins in the accumulated text — or ``None``.

1. Overlap-window scan. A match that already ended inside previously scanned
   text would have been returned by the feed that scanned it, so any new
   match must END inside the new bytes — and must start no earlier than
   ``max_stop_len - 1`` characters back. ``StopScan`` runs ``str.find`` for
   each stop over just that tail window: O(stops x (piece + max_stop_len))
   per feed, at C speed, never revisiting old text.
2. First-match contract. ``tail.find`` returns the leftmost hit in the
   window; since no match can hide in the old region (a prior feed owned it),
   that is the leftmost match overall for the stop. When several stops first
   match in one feed the lowest list index wins, and a later feed can still
   lower the answer — identical to checking ``stops`` in order with
   ``text.find`` on every feed.
3. Zero state per stop. Beyond the accumulated ``text`` the scanner keeps
   only the longest stop length and each stop's recorded match — no
   automata, no per-character Python loop. Empty stop strings are ignored on
   construction by both implementations.
4. Parity contract. ``feed`` on ``StopScan`` returns the same
   ``(stop_index, match_start)`` or ``None`` as ``NaiveStopScan`` on every
   feed, for any segmentation of the same text — stops spanning feed
   boundaries, stops inside one character, overlapping stops, and feeds
   after a match. ``NaiveStopScan`` models the rescan-everything path and is
   the honest baseline for the benchmark.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple


def _clean(stops: Sequence[str]) -> list:
    return [s for s in stops if s]


class NaiveStopScan:
    """Rescan the accumulated text for every stop string on every feed."""

    def __init__(self, stops: Sequence[str]):
        self.stops = _clean(stops)
        self.text = ""

    def feed(self, piece: str) -> Optional[Tuple[int, int]]:
        self.text += piece
        for i, s in enumerate(self.stops):
            at = self.text.find(s)
            if at >= 0:
                return i, at
        return None


class StopScan:
    """Scan only the new bytes plus the longest-stop overlap for each stop."""

    def __init__(self, stops: Sequence[str]):
        self.stops = _clean(stops)
        self._overlap = max((len(s) for s in self.stops), default=0) - 1
        self._start: list = [None] * len(self.stops)  # first match start per stop
        self._first: Optional[Tuple[int, int]] = None  # lowest-index matched stop
        self.text = ""

    def feed(self, piece: str) -> Optional[Tuple[int, int]]:
        old_end = len(self.text)
        self.text += piece
        lo = max(0, old_end - self._overlap)
        if old_end < len(self.text):
            tail = self.text[lo:]
            for i, s in enumerate(self.stops):
                if self._start[i] is not None:
                    continue
                at = tail.find(s)
                if at >= 0:
                    self._start[i] = lo + at
                    if self._first is None or i < self._first[0]:
                        self._first = (i, self._start[i])
        return self._first
