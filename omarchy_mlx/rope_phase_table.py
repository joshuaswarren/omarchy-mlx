"""Session RoPE phase table: decode-step rotary setup as a lookup, not a recompute
(Joshua #17938, Track 3).

Rotary position embedding needs, per decode step, the sin/cos of ``pos * inv_freq``
for the rotary half of the head dim. A serving session stepping one token at a
time recomputes that vector every step: ``dim/2`` multiplies plus ``dim``
transcendental calls per sequence per step, and a batch of sessions pays it
``batch`` times even though the phase of an absolute position is the same for
every sequence sharing the rotary config.

Reference semantics, pure Python, no mlx import: phases are Python floats in
half-split layout — a "row" is ``(sin row, cos row)`` of length ``dim/2`` —
and the parity contract is bit-identical: the table's row for position ``p``
is the same ``math.sin``/``math.cos`` evaluations the naive path performs at
that position, in the same order.

1. On-demand shared table. ``PhaseTable`` computes the row of only the
   position it is asked for — a session resuming at absolute position 32000
   pays one row's worth of transcendentals, not 32000 rows of fill — and
   keeps it; ``step()`` is a dict lookup and a tuple return, O(1) Python.
   One table serves every session sharing the rotary config — the
   multi-turn and batched-decode case — and growth is lock-guarded, so
   concurrent sessions cannot double-mint a row and shift later rows.
2. Monotonic session handle. ``session()`` returns a cursor whose ``step(n)``
   returns the phase row at its position and advances ``n`` — matching a
   decode loop that consumes one row per emitted token, with turn boundaries
   free to jump (a new turn resumes at the prior absolute position).
3. Row-sharing contract. Returned rows are the table's own row objects:
   consumers must treat them as read-only, the same contract a device-side
   ``sin``/``cos`` buffer's caller obeys.
4. ``NaiveRotary`` models the per-step recompute path — ``inv_freq`` cached at
   construction (table stakes) but every step still evaluating ``dim``
   transcendentals — as the honest baseline.
"""

import math
import threading


def _dim(value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 2 or value % 2:
        raise ValueError("rotary dim: expected an even int >= 2")
    return value


def _check(name, value, limit):
    if not isinstance(value, (int, float)) or isinstance(value, bool) \
            or not math.isfinite(value) or not (0 < value <= limit):
        raise ValueError(f"{name}: expected a finite number in (0, {limit}]")
    return value


def _inv_freq(dim, base):
    return [base ** (-2.0 * i / dim) for i in range(dim // 2)]


class NaiveRotary:
    """Per-step recompute: inv_freq cached once, sin/cos evaluated each step."""

    def __init__(self, dim, base, max_pos):
        self.dim = _dim(dim)
        self.base = _check("base", base, 1 << 30)
        self.max_pos = _check("max_pos", max_pos, 1 << 30)
        self.freqs = _inv_freq(self.dim, self.base)
        self.pos = 0
        self.evals = 0  # transcendental evaluations, for accounting

    def step(self, n=1):
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("step: expected a positive int")
        if self.pos + n > self.max_pos:
            raise OverflowError(f"position {self.pos + n} past max_pos {self.max_pos}")
        pos = self.pos
        sin = [math.sin(pos * f) for f in self.freqs]
        cos = [math.cos(pos * f) for f in self.freqs]
        self.evals += 2 * len(self.freqs)
        self.pos += n
        return sin, cos


class PhaseTable:
    """Shared lazily-grown sin/cos table for one rotary config."""

    def __init__(self, dim, base, max_pos):
        self.dim = _dim(dim)
        self.base = _check("base", base, 1 << 30)
        self.max_pos = _check("max_pos", max_pos, 1 << 30)
        self.freqs = _inv_freq(self.dim, self.base)
        self._rows = {}          # pos -> (sin row, cos row), minted on demand
        self._lock = threading.Lock()
        self.evals = 0

    def row(self, pos):
        if not isinstance(pos, int) or isinstance(pos, bool) or not (0 <= pos < self.max_pos):
            raise ValueError(f"pos: expected an int in 0..{self.max_pos - 1}")
        got = self._rows.get(pos)
        if got is None:
            # Double-checked under the lock: two sessions arriving together
            # mint one row, and a row is published whole before it is shared.
            with self._lock:
                got = self._rows.get(pos)
                if got is None:
                    sin = [math.sin(pos * f) for f in self.freqs]
                    cos = [math.cos(pos * f) for f in self.freqs]
                    got = (sin, cos)
                    self._rows[pos] = got
                    self.evals += 2 * len(self.freqs)
        return got

    def session(self, pos=0):
        """A cursor over this table for one multi-turn decode session."""
        if not isinstance(pos, int) or isinstance(pos, bool) or not (0 <= pos < self.max_pos):
            raise ValueError(f"pos: expected an int in 0..{self.max_pos - 1}")
        return _Session(self, pos)


class _Session:
    """Monotonic position cursor over a PhaseTable."""

    __slots__ = ("_table", "pos")

    def __init__(self, table, pos):
        self._table = table
        self.pos = pos

    def step(self, n=1):
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("step: expected a positive int")
        if self.pos + n > self._table.max_pos:
            raise OverflowError(f"position {self.pos + n} past max_pos {self._table.max_pos}")
        row = self._table.row(self.pos)
        self.pos += n
        return row
