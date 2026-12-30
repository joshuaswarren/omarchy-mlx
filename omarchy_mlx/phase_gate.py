# SPDX-License-Identifier: Apache-2.0
"""`<think>`-only phase gating for speculative decode (Workbook #260).

A reasoning model emits an open ``<think>`` tag, a thinking block, a close
``</think>`` tag, and the answer. Speculation is only worth its verify pass
inside the thinking block, so the gate opens the draft on ``<think>`` and
closes it on ``</think>``:

* ``ThinkPhaseGate`` follows the streamed token text. Tags may be split across
  tokens (a token can end in ``<`` and the next one carry ``think>``), so the
  gate keeps the pending tag prefix instead of scanning each token alone.
* ``scan_think_phase`` is the zero-sync host scan: it walks the host token
  text with no ``mx.eval`` and no device read, so it can run on the thread
  that owns the detokeniser.
* When the gate flips, the pending draft is rewound by the optimistic lag,
  ``optimistic_lag(num_draft_tokens) == num_draft_tokens + 1`` -- the verify
  row count the draft has already advanced past.
* ``fold_wo_a_into_wo_b`` is the algebraic LoRA fold for looped / Inkling2
  blocks: ``M = W_wo_a^T @ A_wo_b``.  In a looped block the same wo_a and wo_b
  weights run on every loop, so folding the pair once replaces a rank update
  per iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

PHASE_PRE = "pre"
PHASE_THINK = "think"
PHASE_POST = "post"

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class ThinkPhaseScan:
    """Result of a host-side phase scan over decoded token text."""

    phase: str
    in_think: bool
    tokens_scanned: int
    tokens_in_think: int
    tokens_outside: int
    flips: int
    saw_open: bool
    saw_close: bool

    @property
    def draft_allowed(self) -> bool:
        """Speculation runs only inside the thinking block."""
        return self.in_think


class ThinkPhaseGate:
    """Token-stream gate: ``<think>`` opens the draft, ``</think>`` closes it."""

    def __init__(self, open_tag: str = THINK_OPEN, close_tag: str = THINK_CLOSE) -> None:
        if not open_tag or not close_tag:
            raise ValueError("open_tag and close_tag must be non-empty")
        self._open_tag = open_tag
        self._close_tag = close_tag
        self._phase = PHASE_PRE
        self._tail = ""
        self._flips = 0
        self._saw_open = False
        self._saw_close = False

    @property
    def phase(self) -> str:
        """One of ``pre``, ``think``, ``post``."""
        return self._phase

    @property
    def in_think(self) -> bool:
        return self._phase == PHASE_THINK

    @property
    def draft_allowed(self) -> bool:
        """True only while the thinking block is open."""
        return self._phase == PHASE_THINK

    @property
    def flips(self) -> int:
        """Number of phase transitions seen so far."""
        return self._flips

    @property
    def saw_open(self) -> bool:
        return self._saw_open

    @property
    def saw_close(self) -> bool:
        return self._saw_close

    def reset(self) -> None:
        self._phase = PHASE_PRE
        self._tail = ""
        self._flips = 0
        self._saw_open = False
        self._saw_close = False

    def feed(self, text: str) -> str:
        """Consume one token's text and return the phase after it."""
        if not text:
            return self._phase
        buf = self._tail + text
        while buf:
            if self._phase == PHASE_PRE:
                idx = buf.find(self._open_tag)
                if idx < 0:
                    break
                self._phase = PHASE_THINK
                self._flips += 1
                self._saw_open = True
                buf = buf[idx + len(self._open_tag) :]
            elif self._phase == PHASE_THINK:
                idx = buf.find(self._close_tag)
                if idx < 0:
                    break
                self._phase = PHASE_POST
                self._flips += 1
                self._saw_close = True
                buf = buf[idx + len(self._close_tag) :]
            else:
                buf = ""
        self._tail = self._partial_tag(buf)
        return self._phase

    def _partial_tag(self, buf: str) -> str:
        """Longest suffix of ``buf`` that can still become the next tag."""
        if self._phase == PHASE_PRE:
            tag = self._open_tag
        elif self._phase == PHASE_THINK:
            tag = self._close_tag
        else:
            return ""
        for k in range(min(len(tag) - 1, len(buf)), 0, -1):
            if buf.endswith(tag[:k]):
                return buf[-k:]
        return ""


def scan_think_phase(token_texts: Iterable[str]) -> ThinkPhaseScan:
    """Zero-sync host scan: walk decoded token text and classify each token.

    Pure host work -- no ``mx.eval`` and no device array read.  A token is
    attributed to the phase it started in, so the token that carries the tag
    still counts as the phase it closed.
    """
    gate = ThinkPhaseGate()
    n = tokens_in_think = tokens_outside = 0
    for text in token_texts:
        n += 1
        if gate.in_think:
            tokens_in_think += 1
        else:
            tokens_outside += 1
        gate.feed(text)
    return ThinkPhaseScan(
        phase=gate.phase,
        in_think=gate.in_think,
        tokens_scanned=n,
        tokens_in_think=tokens_in_think,
        tokens_outside=tokens_outside,
        flips=gate.flips,
        saw_open=gate.saw_open,
        saw_close=gate.saw_close,
    )


def optimistic_lag(num_draft_tokens: int) -> int:
    """Draft tokens in flight when the gate flips: ``num_draft_tokens + 1``.

    The verify pass advances ``num_draft_tokens + 1`` rows (the drafts plus the
    bonus row), so that is how far the draft has run ahead.
    """
    n = int(num_draft_tokens)
    if n < 0:
        raise ValueError("num_draft_tokens must be >= 0")
    return n + 1


def rewind_draft(draft_tokens: Sequence, num_draft_tokens: int) -> list:
    """Drop the optimistic lag from a pending draft; return the kept prefix."""
    tokens = list(draft_tokens)
    lag = optimistic_lag(num_draft_tokens)
    keep = max(0, len(tokens) - lag)
    return tokens[:keep]


def _to_rows(matrix) -> list[list[float]]:
    rows = [[float(v) for v in row] for row in matrix]
    if not rows:
        raise ValueError("matrix must have at least one row")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("matrix rows must all have the same length")
    return rows


def _fold_wo_a_into_wo_b_ref(w_wo_a, a_wo_b) -> list[list[float]]:
    """Scalar reference of ``fold_wo_a_into_wo_b``: the ABBA bench's legacy arm."""
    rows_w = _to_rows(w_wo_a)
    rows_a = _to_rows(a_wo_b)
    k = len(rows_w)
    if len(rows_a) != k:
        raise ValueError(f"W_wo_a^T needs {k} rows in A_wo_b, got {len(rows_a)}")
    n = len(rows_w[0])
    m = len(rows_a[0])
    out = [[0.0] * m for _ in range(n)]
    for kk in range(k):
        w_row = rows_w[kk]
        a_row = rows_a[kk]
        for i in range(n):
            wv = w_row[i]
            if wv == 0.0:
                continue
            out_row = out[i]
            for j in range(m):
                out_row[j] += wv * a_row[j]
    return out


def fold_wo_a_into_wo_b(w_wo_a, a_wo_b) -> list[list[float]]:
    """Algebraic wo_a-into-wo_b LoRA fold: ``M = W_wo_a^T @ A_wo_b``.

    ``w_wo_a`` is the wo_a weight as (k, n) and ``a_wo_b`` is the wo_b LoRA A
    factor as (k, m); the folded product M is (n, m).  Both operands are
    sequences of rows; the result is plain lists of floats.

    One rank-1 update per ``k`` row in float64, accumulating in the reference
    loop's order, so the result is bit-for-bit the scalar fold's.  The scalar
    loop skips zero ``wv`` entries; with a non-finite ``A`` row ``0.0 * inf``
    would be NaN where the skip is not, so that case zeroes the dead product
    rows before adding.  ``+= 0.0`` is otherwise an exact no-op here: the
    accumulator can never become -0.0.
    """
    rows_w = _to_rows(w_wo_a)
    rows_a = _to_rows(a_wo_b)
    k = len(rows_w)
    if len(rows_a) != k:
        raise ValueError(f"W_wo_a^T needs {k} rows in A_wo_b, got {len(rows_a)}")
    n = len(rows_w[0])
    m = len(rows_a[0])
    W = np.asarray(rows_w, dtype=np.float64)
    A = np.asarray(rows_a, dtype=np.float64)
    out = np.zeros((n, m), dtype=np.float64)
    tmp = np.empty((n, m), dtype=np.float64)
    finite_a = bool(np.isfinite(A).all())
    with np.errstate(invalid="ignore"):
        for kk in range(k):
            wk = W[kk]
            np.multiply(wk[:, None], A[kk], out=tmp)
            if not finite_a:
                tmp[wk == 0.0] = 0.0
            np.add(out, tmp, out=out)
    return out.tolist()


def fold_wo_a_into_wo_b_mlx(w_wo_a, a_wo_b):
    """``M = W_wo_a^T @ A_wo_b`` over MLX arrays; lazy import, no host sync."""
    import mlx.core as mx

    return mx.matmul(mx.transpose(w_wo_a), a_wo_b)
