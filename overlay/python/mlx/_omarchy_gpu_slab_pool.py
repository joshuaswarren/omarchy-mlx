# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Bounded 128 MiB segmented-LRU (SLRU) slab pool policy for GPU weights.

Workbook #341. Model weights and KV scratch are pinned into GPU slabs; a
pool that admits everything eventually pins the whole device and the
allocator thrashes. This module is the admission/eviction policy for one
bounded pool:

* The pool holds at most ``SLAB_POOL_LIMIT_BYTES`` (128 MiB) of slabs.
* It is segmented LRU: a newly admitted slab enters the *probationary*
  segment. A reuse (hit) of a probationary slab promotes it to the
  *protected* segment, so scan-resistant one-shot slabs age out first
  while the working set survives. One hit promotes; nothing else does.
* Eviction is all-or-nothing per request: to admit ``incoming_bytes``
  the plan evicts probationary LRU first, then protected LRU, and only
  ever evicts slabs it can actually replace — a request larger than the
  whole pool is refused by name instead of flushing the pool for zero
  benefit.
* Bytes, not slab count, are the budget. Segments hold bytes exactly;
  a promotion that would overfill the protected segment demotes the
  protected LRU tail back to probationary instead.

This module is not wired into any dispatch path yet (no in-repo
consumer imports it); it exists so the policy and its evidence live in
one reviewed place before a call site adopts it. Everything is computed
from explicit entries so admission, promotion, and eviction are fully
testable offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "SLAB_POOL_LIMIT_BYTES",
    "PROTECTED_SEGMENT_SHARE",
    "PoolRefusalError",
    "SlabEntry",
    "SlabPoolState",
    "EvictionPlan",
    "protected_limit",
    "admit_slab",
    "hit_slab",
    "evict_for",
]

SLAB_POOL_LIMIT_BYTES = 128 * 1024 * 1024

# The protected segment's share of the pool. The rest stays probationary
# so one-shot slabs always have somewhere to land.
PROTECTED_SEGMENT_SHARE = 0.5

_SEGMENTS = ("probationary", "protected")


@dataclass(frozen=True)
class SlabEntry:
    """One pinned slab. ``size_bytes`` is the pinned bytes; ``name`` is
    the slab key (model/role string)."""

    name: str
    size_bytes: int


@dataclass(frozen=True)
class EvictionPlan:
    """What must leave the pool before ``incoming`` can be admitted."""

    incoming: SlabEntry
    segment: str
    evicted: tuple[SlabEntry, ...]
    freed_bytes: int
    # The bytes that had to leave for the admission to fit; 0 when the
    # pool already had room.
    required_bytes: int

    @property
    def feasible(self) -> bool:
        return self.freed_bytes >= self.required_bytes


@dataclass
class SlabPoolState:
    """Mutable pool bookkeeping: slab entries per segment, in LRU order
    (most recent last)."""

    probationary: list[SlabEntry] = field(default_factory=list)
    protected: list[SlabEntry] = field(default_factory=list)

    def segment(self, name: str) -> list[SlabEntry]:
        if name not in _SEGMENTS:
            raise ValueError(f"segment must be one of {_SEGMENTS}, got {name!r}")
        return self.probationary if name == "probationary" else self.protected

    def total(self, name: str) -> int:
        return sum(entry.size_bytes for entry in self.segment(name))

    def used(self) -> int:
        return self.total("probationary") + self.total("protected")


def _require_entry(entry: SlabEntry, where: str) -> SlabEntry:
    if not isinstance(entry, SlabEntry):
        raise ValueError(f"{where} must be a SlabEntry, got {entry!r}")
    if not isinstance(entry.name, str) or not entry.name:
        raise ValueError(f"{where}.name must be a non-empty string")
    size = entry.size_bytes
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"{where}.size_bytes must be a positive integer, got {size!r}")
    return entry


def protected_limit(limit_bytes: int = SLAB_POOL_LIMIT_BYTES) -> int:
    """The protected segment's byte budget for a pool of ``limit_bytes``."""
    if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes < 1:
        raise ValueError(f"limit_bytes must be a positive integer, got {limit_bytes!r}")
    return int(limit_bytes * PROTECTED_SEGMENT_SHARE)


def evict_for(state: SlabPoolState, incoming: SlabEntry,
              limit_bytes: int = SLAB_POOL_LIMIT_BYTES) -> EvictionPlan:
    """The all-or-nothing eviction plan that makes room for ``incoming``.

    Probationary LRU leaves first, then protected LRU. The plan only
    evicts: segment re-balancing belongs to promotion (``hit_slab``),
    because admission always lands in probationary. Raises
    ``PoolRefusalError`` when ``incoming`` is larger than the pool —
    a doomed admission never flushes the pool for zero benefit.
    """
    _require_entry(incoming, "incoming")
    if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes < 1:
        raise ValueError(f"limit_bytes must be a positive integer, got {limit_bytes!r}")
    if incoming.size_bytes > limit_bytes:
        raise PoolRefusalError(
            f"slab {incoming.name!r} needs {incoming.size_bytes} bytes but the "
            f"pool is bounded at {limit_bytes}; refusing instead of flushing")

    target = list(state.probationary) + list(state.protected)
    evicted: list[SlabEntry] = []
    freed = 0
    # Admission lands in probationary, so no segment re balancing happens
    # here - the plan only evicts. The protected cap is enforced where
    # promotion actually happens: hit_slab.
    needed = max(0, sum(e.size_bytes for e in target)
                 + incoming.size_bytes - limit_bytes)
    while needed > 0 and target:
        victim = target.pop(0)
        evicted.append(victim)
        freed += victim.size_bytes
        needed = max(0, needed - victim.size_bytes)
    return EvictionPlan(incoming=incoming, segment="probationary",
                        evicted=tuple(evicted), freed_bytes=freed,
                        required_bytes=(max(0, sum(e.size_bytes
                                                   for e in state.probationary)
                                            + sum(e.size_bytes
                                                  for e in state.protected)
                                            + incoming.size_bytes
                                            - limit_bytes)))


def admit_slab(state: SlabPoolState, incoming: SlabEntry,
               limit_bytes: int = SLAB_POOL_LIMIT_BYTES) -> EvictionPlan:
    """Apply :func:`evict_for` to ``state`` and admit the slab.

    A name that is already pinned anywhere in the pool is REPLACED, not
    duplicated: the old entry leaves first (no eviction is planned for
    those bytes), so a re-admission never counts its bytes twice.

    Returns the executed plan (evicted slabs, possibly empty). Raises
    ``PoolRefusalError`` for a slab larger than the pool, mirroring the
    plan refusal.
    """
    # The old entry leaves only after the plan is known feasible: a refused
    # re-admission must leave the pool exactly as it was, not silently drop
    # the slab it was going to replace.
    replaced = None
    for segment in _SEGMENTS:
        entries = state.segment(segment)
        for index, entry in enumerate(entries):
            if entry.name == incoming.name:
                replaced = (segment, index, entries.pop(index))
                break
    try:
        plan = evict_for(state, incoming, limit_bytes)
    except PoolRefusalError:
        if replaced is not None:
            state.segment(replaced[0]).insert(replaced[1], replaced[2])
        raise
    if not plan.feasible:  # pragma: no cover - evict_for refuses first
        if replaced is not None:
            state.segment(replaced[0]).insert(replaced[1], replaced[2])
        raise PoolRefusalError(f"cannot admit {incoming.name!r}: plan freed "
                               f"{plan.freed_bytes} of {incoming.size_bytes}")
    for victim in plan.evicted:
        for segment in _SEGMENTS:
            entries = state.segment(segment)
            if victim in entries:
                entries.remove(victim)
                break
    state.probationary.append(incoming)
    return plan


def hit_slab(state: SlabPoolState, name: str,
             limit_bytes: int = SLAB_POOL_LIMIT_BYTES) -> str | None:
    """Record a reuse of slab ``name``; returns its new segment.

    A probationary hit promotes to protected (demoting protected LRU
    tail when the protected segment would overfill); a protected hit
    refreshes its recency. Unknown names return ``None`` — a miss is
    not an error.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes < 1:
        raise ValueError(f"limit_bytes must be a positive integer, got {limit_bytes!r}")

    for index, entry in enumerate(state.probationary):
        if entry.name == name:
            prot_cap = protected_limit(limit_bytes)
            if entry.size_bytes > prot_cap:
                # A slab larger than the whole protected segment cannot be
                # promoted without breaking "segments hold bytes exactly".
                # The hit refreshes its probationary recency instead.
                state.probationary.append(state.probationary.pop(index))
                return "probationary"
            state.probationary.pop(index)
            while (sum(e.size_bytes for e in state.protected) + entry.size_bytes
                   > prot_cap and state.protected):
                # Demoted slabs re-enter probationary at the most-recent
                # end: the untouched probationary head stays the victim.
                demoted = state.protected.pop(0)
                state.probationary.append(demoted)
            state.protected.append(entry)
            return "protected"
    for index, entry in enumerate(state.protected):
        if entry.name == name:
            state.protected.append(state.protected.pop(index))
            return "protected"
    return None


class PoolRefusalError(RuntimeError):
    """The admission is impossible under the pool bound and was refused
    instead of flushing the pool."""
