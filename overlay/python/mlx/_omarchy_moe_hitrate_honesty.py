# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Multi-turn MoE expert-hit-rate honesty guard.

Workbook #341. MoE serving caches expert weights; a benchmark that
measures the cache's expert hit rate with ONE prompt replayed in a
greedy warm loop is measuring itself: the router is deterministic, so
iteration 2 hits exactly the experts iteration 1 pinned, and the loop
reports a near-perfect hit rate that says nothing about multi-turn
traffic, where each user turn routes differently and cold experts are
real. This module classifies that illusion by name and refuses to
aggregate hit rates from traffic that cannot support the claim.

The rules:

* A run whose prompts are not distinct is a ``SINGLE_PROMPT_WARM_LOOP``
  when it replays more than once — its hit rate is a self-fulfilling
  measurement and is reported as ``None`` with that reason.
* An honest multi-turn rate needs at least ``MIN_DISTINCT_TURNS``
  distinct prompts AND a turn with meaningful traffic (at least
  ``MIN_EXPERT_SLOTS`` routed expert slots), so a one-token turn cannot
  prop up an aggregate.
* Aggregation is slot-weighted (total matched / total routed), not the
  mean of per-turn rates, so a heavy turn counts proportionally.
* When the run is honest, ``honest_hit_rate`` returns the rate and the
  caller may publish it; the guard never invents a number.

Everything is pure offline computation over the benchmark's own
bookkeeping — no server, no weights, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "MIN_DISTINCT_TURNS",
    "MIN_EXPERT_SLOTS",
    "MAX_PROMPT_REPEATS",
    "SINGLE_PROMPT_WARM_LOOP",
    "TOO_FEW_DISTINCT_TURNS",
    "TURN_TOO_THIN",
    "TurnHitRate",
    "HonestRate",
    "honest_hit_rate",
]

# Below this many distinct prompts there is no "multi" to aggregate.
MIN_DISTINCT_TURNS = 3

# A turn routing fewer slots than this cannot carry an aggregate.
MIN_EXPERT_SLOTS = 64

# A prompt replayed more than this many times turns the run into a warm
# loop around that prompt no matter how many other prompts appear: the
# deterministic router keeps re-hitting exactly the experts those
# replays pinned, and the slot-weighted aggregate is mostly warm replays.
MAX_PROMPT_REPEATS = 2

SINGLE_PROMPT_WARM_LOOP = "single-prompt greedy warm loop: the router is deterministic, so replaying one prompt measures the warm loop, not the cache"
TOO_FEW_DISTINCT_TURNS = f"fewer than {MIN_DISTINCT_TURNS} distinct prompts: there is no multi-turn traffic to aggregate"
TURN_TOO_THIN = f"a turn routed fewer than {MIN_EXPERT_SLOTS} expert slots"


def _prompt_dominated_reason(turns):
    """The refusal reason when one prompt's replays dominate, else None."""
    counts = {}
    for turn in turns:
        counts[turn.prompt] = counts.get(turn.prompt, 0) + 1
    for prompt, count in counts.items():
        if count > MAX_PROMPT_REPEATS:
            return (f"prompt {prompt!r} appears {count} times (max "
                    f"{MAX_PROMPT_REPEATS}): the aggregate is mostly warm "
                    "replays of a deterministic route")
    return None


@dataclass(frozen=True)
class TurnHitRate:
    """One turn's routed expert slots. ``matched`` may exceed ``routed``
    only through a caller bug; it is refused."""

    prompt: str
    matched: int
    routed: int


@dataclass(frozen=True)
class HonestRate:
    """The published rate, or ``None`` plus the reason it is withheld."""

    rate: float | None
    reason: str | None
    turns: int


def _require_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def honest_hit_rate(turns: list[TurnHitRate]) -> HonestRate:
    """The slot-weighted multi-turn expert hit rate, or why there is none.

    Refuses (returns ``None`` plus a reason) for single-prompt greedy
    warm loops, too-few-distinct-prompt runs, and thin turns. Raises
    ``ValueError`` on malformed turns — matched > routed is a caller
    bug, not an honesty problem.
    """
    if not isinstance(turns, list):
        raise ValueError(f"turns must be a list, got {turns!r}")
    for index, turn in enumerate(turns):
        if not isinstance(turn, TurnHitRate):
            raise ValueError(f"turns[{index}] must be a TurnHitRate, got {turn!r}")
        if not isinstance(turn.prompt, str) or not turn.prompt:
            raise ValueError(f"turns[{index}].prompt must be a non-empty string")
        _require_int(turn.matched, f"turns[{index}].matched", 0)
        _require_int(turn.routed, f"turns[{index}].routed", 1)
        if turn.matched > turn.routed:
            raise ValueError(
                f"turns[{index}].matched ({turn.matched}) exceeds routed "
                f"({turn.routed}); that is a bookkeeping bug, not a hit rate")

    if not turns:
        return HonestRate(rate=None, reason=SINGLE_PROMPT_WARM_LOOP, turns=0)

    distinct = {turn.prompt for turn in turns}
    if len(distinct) < 2:
        return HonestRate(rate=None, reason=SINGLE_PROMPT_WARM_LOOP, turns=len(turns))
    if len(distinct) < MIN_DISTINCT_TURNS:
        return HonestRate(rate=None, reason=TOO_FEW_DISTINCT_TURNS, turns=len(turns))
    dominated = _prompt_dominated_reason(turns)
    if dominated is not None:
        return HonestRate(rate=None, reason=dominated, turns=len(turns))
    for index, turn in enumerate(turns):
        if turn.routed < MIN_EXPERT_SLOTS:
            return HonestRate(rate=None, reason=TURN_TOO_THIN, turns=len(turns))

    total_matched = sum(turn.matched for turn in turns)
    total_routed = sum(turn.routed for turn in turns)
    return HonestRate(rate=total_matched / total_routed, reason=None, turns=len(turns))
